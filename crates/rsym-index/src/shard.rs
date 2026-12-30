//! Content-addressed CAS shard (`.ridx`) builder with cross-platform file-lock concurrency control,
//! zero-parse cache hits for external/sysroot crates, and streaming `HashingWriter` I/O.

use std::fs::{self, File};
use std::io::{self, IoSlice, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use rsym_mbe::{
    MacroDef, MacroRegistry, ProcMacroClient, ProcMacroKind, analyze_include_arg, discover_out_dir,
    discover_out_dir_in, discover_proc_macro_dylibs_in, include_arg_references_out_dir,
};
use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::{
    CasFileLock, DEF_FLAG_OUTLINE_MOD, DefKind, DefRecord, FILE_FLAG_INCLUDED, FILE_FLAG_MOD_RS,
    FILE_FLAG_UNATTACHED, FORMAT_VERSION, ImplRecord, ImportEdge, MmapShard, MmapWorld,
    SEMANTIC_VERSION, SHARD_MAGIC, ShardFileEntry, ShardHeader, ShardSliceView, WsFnSpan, align_up,
    canonicalize_clean, hash64_str, import_cfg_id, publish_cas_shard, read_pool_str,
    read_sig_entry_meta, unpack_kind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::discovery::DiscoveredCrate;
use crate::extract::{CrateShardBuilder, WorkspaceCrateIndex, edition_from_u16, normalize_path};
use crate::plan::{DirSig, FileSig};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Shared ephemeral macro expansion context for one `index_workspace` run.
/// Dropped (and child `proc-macro-srv` reaped) immediately after indexing finishes!
pub struct MacroExpandContext {
    pub ws_root: PathBuf,
    pub target_dir: PathBuf,
    exported_macros: OnceLock<MacroRegistry>,
    /// Captured `#[macro_export]` definitions `(crate_name, macro_name, full_src, file_path)`
    /// persisted in discardable `.rsym/plan.json` so incremental saves avoid re-scanning the workspace.
    pub exported_macro_sources: Vec<(String, String, String, PathBuf)>,
    /// Discovered proc-macro dylibs `(crate_name, dylib_path, len, mtime_sec, mtime_nsec)`
    /// persisted in `.rsym/plan.json` for zero-spawn incremental validation.
    pub pm_dylib_sigs: Vec<(String, PathBuf, u64, u64, u32)>,
    /// Deterministic BLAKE3 fingerprint of workspace exported macros + discovered proc-macro dylibs.
    /// Folded into workspace crate hashes (never external crate hashes) so macro changes invalidate
    /// workspace shards without polluting global external CAS!
    pub ws_macro_fingerprint: [u8; 32],
    /// `macro_name -> Vec<(dylib_crate_name, dylib_path, ProcMacroKind)>` discovered opportunistically from `target/`.
    pub pm_macros: FxHashMap<String, Vec<(String, PathBuf, ProcMacroKind)>>,
    /// Exact verified file signatures captured when workspace sources were pre-scanned for
    /// `#[macro_export]` definitions, so concurrent edits to exported-macro sources between
    /// macro scan and shard extraction can never be falsely stamped as fresh.
    pub(crate) ws_macro_scan_sigs: FxHashMap<PathBuf, (u64, u64, u32)>,
    pm_client: Mutex<Option<ProcMacroClient>>,
}

impl MacroExpandContext {
    pub fn empty(ws_root: PathBuf) -> Self {
        let target_dir = ws_root.join("target");
        let cell = OnceLock::new();
        let _ = cell.set(MacroRegistry::new());
        Self {
            ws_root,
            target_dir,
            exported_macros: cell,
            exported_macro_sources: Vec::new(),
            pm_dylib_sigs: Vec::new(),
            ws_macro_fingerprint: [0u8; 32],
            pm_macros: FxHashMap::default(),
            ws_macro_scan_sigs: FxHashMap::default(),
            pm_client: Mutex::new(None),
        }
    }

    /// Lazily parse and return the shared workspace + cached direct-dependency `#[macro_export]`
    /// registry. On fast `.rs`-only incremental shard patches that do not expand macros, this
    /// avoids lexing/parsing dozens of external macro definitions on every save!
    pub fn exported_macros(&self) -> &MacroRegistry {
        self.exported_macros.get_or_init(|| {
            let mut reg = MacroRegistry::new();
            for (crate_name, macro_name, full_src, _) in &self.exported_macro_sources {
                if let Some(def) =
                    MacroDef::parse(macro_name.clone(), full_src, crate_name.clone(), true)
                {
                    reg.insert(def);
                }
            }
            reg
        })
    }

    /// Reconstruct `MacroExpandContext` directly from cached `.rsym/plan.json` metadata
    /// (zero workspace file scanning, zero eager macro parsing, zero eager `proc-macro-srv` spawn!).
    /// When `allow_proc_macros` is `false`, any cached proc-macro metadata is discarded
    /// unconditionally so no `ProcMacroClient` can ever be instantiated.
    pub fn from_cached(
        ws_root: PathBuf,
        target_dir: PathBuf,
        ws_macro_fingerprint: [u8; 32],
        exported_macro_sources: Vec<(String, String, String, PathBuf)>,
        pm_dylib_sigs: Vec<(String, PathBuf, u64, u64, u32)>,
        pm_macros: FxHashMap<String, Vec<(String, PathBuf, ProcMacroKind)>>,
        allow_proc_macros: bool,
    ) -> Self {
        let (pm_dylib_sigs, pm_macros, pm_client) = if allow_proc_macros {
            let client = if pm_macros.is_empty() {
                None
            } else {
                let c = ProcMacroClient::new_in(Some(&ws_root), None, Duration::from_secs(15));
                c.is_available().then_some(c)
            };
            (pm_dylib_sigs, pm_macros, client)
        } else {
            (Vec::new(), FxHashMap::default(), None)
        };
        Self {
            ws_root,
            target_dir,
            exported_macros: OnceLock::new(),
            exported_macro_sources,
            pm_dylib_sigs,
            ws_macro_fingerprint,
            pm_macros,
            ws_macro_scan_sigs: FxHashMap::default(),
            pm_client: Mutex::new(pm_client),
        }
    }

    pub fn build(
        ws_root: PathBuf,
        target_dir: PathBuf,
        ws_crates: &[DiscoveredCrate],
        allow_proc_macros: bool,
    ) -> Self {
        Self::build_with_cache(ws_root, target_dir, None, ws_crates, allow_proc_macros)
    }

    /// Build macro expansion context with optional disk-cached external `#[macro_export]`
    /// extraction (`<shards_dir>/ext_macros/<key>.json`) for direct external dependencies
    /// of workspace crates.
    pub fn build_with_cache(
        ws_root: PathBuf,
        target_dir: PathBuf,
        shards_dir: Option<&Path>,
        ws_crates: &[DiscoveredCrate],
        allow_proc_macros: bool,
    ) -> Self {
        const MAX_EXT_MACRO_BYTES: usize = 8 * 1024;
        const MAX_EXT_MACROS_TOTAL: usize = 128;
        const MAX_EXT_MACROS_TOTAL_BYTES: usize = 256 * 1024;

        // 1. Fast pre-scan of workspace crates for `#[macro_export]` declarative macros.
        let mut exported_macros = MacroRegistry::new();
        let mut exported_macro_sources = Vec::new();
        let mut ws_macro_scan_sigs: FxHashMap<PathBuf, (u64, u64, u32)> = FxHashMap::default();
        let mut fp = blake3::Hasher::new();
        fp.update(b"rsym-ws-macro-fp-v1:");
        let mut direct_ext_dep_ids: FxHashSet<u16> = FxHashSet::default();
        let mut scan_buf: Vec<u8> = Vec::new();
        for c in ws_crates {
            if !c.is_workspace {
                continue;
            }
            for &(_, dep_id) in &c.deps {
                direct_ext_dep_ids.insert(dep_id);
            }
            for fpath in &c.files {
                let Ok(sig) = read_file_with_verified_sig(fpath, &mut scan_buf) else {
                    continue;
                };
                ws_macro_scan_sigs.insert(fpath.clone(), sig);
                let Ok(src) = std::str::from_utf8(&scan_buf) else {
                    continue;
                };
                if !src.contains("macro_export") || !src.contains("macro_rules") {
                    continue;
                }
                let mut tmp = CrateShardBuilder::new(
                    c.crate_id,
                    c.name.clone(),
                    false,
                    c.shard_kind,
                    edition_from_u16(c.edition),
                );
                tmp.extract_file(fpath, src);
                for cm in tmp.captured_macro_defs {
                    if cm.is_exported {
                        fp.update(c.name.as_bytes());
                        fp.update(b"::");
                        fp.update(cm.name.as_bytes());
                        fp.update(b"=");
                        fp.update(cm.full_src.as_bytes());
                        exported_macro_sources.push((
                            c.name.clone(),
                            cm.name.clone(),
                            cm.full_src.clone(),
                            fpath.clone(),
                        ));
                        if let Some(def) =
                            MacroDef::parse(cm.name, &cm.full_src, c.name.clone(), true)
                        {
                            exported_macros.insert(def);
                        }
                    }
                }
            }
        }

        // 1b. Cached `#[macro_export]` extraction for direct external dependencies of workspace
        //     crates so workspace item-macro calls into direct deps (e.g. `ext_crate::define!`)
        //     expand without hardcoding per-crate rules, while keeping `plan.json` tightly bounded.
        let ext_cache_dir = shards_dir.map(|d| d.join("ext_macros"));
        let mut ext_macros_added = 0usize;
        let mut ext_macros_bytes = 0usize;
        for c in ws_crates {
            if c.is_workspace
                || c.shard_kind != rsym_store::SHARD_KIND_EXTERNAL
                || !direct_ext_dep_ids.contains(&c.crate_id)
            {
                continue;
            }
            if ext_macros_added >= MAX_EXT_MACROS_TOTAL
                || ext_macros_bytes >= MAX_EXT_MACROS_TOTAL_BYTES
            {
                break;
            }
            let extracted = load_or_extract_ext_exported_macros(
                c,
                ext_cache_dir.as_deref(),
                MAX_EXT_MACRO_BYTES,
            );
            for (mname, full_src, fpath) in extracted {
                if ext_macros_added >= MAX_EXT_MACROS_TOTAL
                    || ext_macros_bytes + full_src.len() > MAX_EXT_MACROS_TOTAL_BYTES
                {
                    break;
                }
                if let Some(def) = MacroDef::parse(mname.clone(), &full_src, c.name.clone(), true) {
                    fp.update(b"ext:");
                    fp.update(c.name.as_bytes());
                    fp.update(b"::");
                    fp.update(mname.as_bytes());
                    fp.update(b"=");
                    fp.update(full_src.as_bytes());
                    ext_macros_added += 1;
                    ext_macros_bytes += full_src.len();
                    exported_macro_sources.push((c.name.clone(), mname, full_src, fpath));
                    exported_macros.insert(def);
                }
            }
        }

        // 2. Discover already-compiled proc-macro dylibs in `<ws>/target/` ONLY when the caller
        //    explicitly opted into trusted workspace proc-macro execution (`allow_proc_macros`).
        let mut pm_macros: FxHashMap<String, Vec<(String, PathBuf, ProcMacroKind)>> =
            FxHashMap::default();
        let mut pm_dylib_sigs = Vec::new();
        let mut dylibs: Vec<(String, PathBuf)> = if allow_proc_macros {
            fp.update(b"pm:enabled:");
            let mut d: Vec<(String, PathBuf)> = discover_proc_macro_dylibs_in(&target_dir)
                .into_iter()
                .collect();
            rsym_store::sort_unstable_by_cmp(&mut d, |a, b| a.0.cmp(&b.0));
            d
        } else {
            fp.update(b"pm:disabled");
            Vec::new()
        };
        for (crate_name, dylib_path) in &dylibs {
            fp.update(b"pm:");
            fp.update(crate_name.as_bytes());
            fp.update(dylib_path.to_string_lossy().as_bytes());
            let (mut dlen, mut dsec, mut dnsec) = (0u64, 0u64, 0u32);
            if let Ok(md) = fs::metadata(dylib_path) {
                dlen = md.len();
                fp.update(&dlen.to_le_bytes());
                if let Ok(mt) = md.modified()
                    && let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH)
                {
                    dsec = dur.as_secs();
                    dnsec = dur.subsec_nanos();
                    fp.update(&dsec.to_le_bytes());
                    fp.update(&dnsec.to_le_bytes());
                }
            }
            pm_dylib_sigs.push((crate_name.clone(), dylib_path.clone(), dlen, dsec, dnsec));
        }
        let ws_macro_fingerprint = *fp.finalize().as_bytes();
        let mut client_opt = if allow_proc_macros && !dylibs.is_empty() {
            let mut client = ProcMacroClient::new_in(Some(&ws_root), None, Duration::from_secs(15));
            if client.is_available() {
                for (crate_name, dylib_path) in dylibs.drain(..) {
                    if let Ok(list) = client.list_macros(&dylib_path) {
                        for (mname, kind) in list {
                            pm_macros.entry(mname).or_default().push((
                                crate_name.clone(),
                                dylib_path.clone(),
                                kind,
                            ));
                        }
                    }
                }
                // Reap immediately if we only did ListMacros and might hit disk cache for expansions.
                client.shutdown();
                Some(client)
            } else {
                None
            }
        } else {
            None
        };
        if pm_macros.is_empty() {
            client_opt = None;
        }

        let exported_cell = OnceLock::new();
        let _ = exported_cell.set(exported_macros);
        Self {
            ws_root,
            target_dir,
            exported_macros: exported_cell,
            exported_macro_sources,
            pm_dylib_sigs,
            ws_macro_fingerprint,
            pm_macros,
            ws_macro_scan_sigs,
            pm_client: Mutex::new(client_opt),
        }
    }

    pub fn find_proc_macro(
        &self,
        qualifier: Option<&str>,
        macro_name: &str,
        kind: ProcMacroKind,
    ) -> Option<&Path> {
        let entries = self.pm_macros.get(macro_name)?;
        if let Some(q) = qualifier {
            let q_norm = q.replace('-', "_");
            if let Some((_, p, _)) = entries
                .iter()
                .find(|(dc, _, k)| *k == kind && dc == &q_norm)
            {
                return Some(p.as_path());
            }
            if let Some((_, p, _)) = entries
                .iter()
                .find(|(dc, _, k)| *k == kind && dc.starts_with(&q_norm))
            {
                return Some(p.as_path());
            }
        }
        entries
            .iter()
            .find(|(_, _, k)| *k == kind)
            .map(|(_, p, _)| p.as_path())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn expand_proc_macro(
        &self,
        dylib_path: &Path,
        macro_name: &str,
        kind: ProcMacroKind,
        item_src: &str,
        attr_src: Option<&str>,
        current_dir: &Path,
        env: &[(String, String)],
    ) -> Option<String> {
        let mut guard = self.pm_client.lock().ok()?;
        let client = guard.as_mut()?;
        client
            .expand_macro_with_kind(
                dylib_path,
                macro_name,
                Some(kind),
                item_src,
                attr_src,
                Some(current_dir),
                env,
            )
            .ok()
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.pm_client.lock()
            && let Some(c) = guard.as_mut()
        {
            c.shutdown();
        }
    }
}

impl Drop for MacroExpandContext {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn load_or_extract_ext_exported_macros(
    c: &DiscoveredCrate,
    cache_dir: Option<&Path>,
    max_macro_bytes: usize,
) -> Vec<(String, String, PathBuf)> {
    let cache_path = cache_dir.map(|dir| {
        let mut h = blake3::Hasher::new();
        h.update(b"rsym-ext-macros-v2:");
        h.update(c.name.as_bytes());
        h.update(b"\0");
        h.update(c.root_dir.to_string_lossy().as_bytes());
        h.update(&c.edition.to_le_bytes());
        for f in &c.files {
            h.update(f.to_string_lossy().as_bytes());
            if let Some((len, sec, nsec)) = crate::stat_file_sig(f) {
                h.update(&len.to_le_bytes());
                h.update(&sec.to_le_bytes());
                h.update(&nsec.to_le_bytes());
            }
        }
        let hex = h.finalize().to_hex();
        dir.join(format!("{}.json", &hex[..32]))
    });

    if let Some(ref cp) = cache_path
        && let Ok(bytes) = fs::read(cp)
        && let Ok(cached) = serde_json::from_slice::<Vec<(String, String, PathBuf)>>(&bytes)
    {
        return cached;
    }

    let mut out: Vec<(String, String, PathBuf)> = Vec::new();
    let edition = edition_from_u16(c.edition);
    for fpath in &c.files {
        let Ok(src) = fs::read_to_string(fpath) else {
            continue;
        };
        if !src.contains("macro_export") || !src.contains("macro_rules") {
            continue;
        }
        let mut tmp =
            CrateShardBuilder::new(c.crate_id, c.name.clone(), false, c.shard_kind, edition);
        tmp.extract_file(fpath, &src);
        for cm in tmp.captured_macro_defs {
            if cm.is_exported
                && !cm.name.starts_with("__")
                && !matches!(
                    cm.name.as_str(),
                    "cfg_if"
                        | "cfg_select"
                        | "bitflags"
                        | "pin_project"
                        | "rustc_crates"
                        | "thread_local"
                        | "task_local"
                        | "decl_derive"
                )
                && cm.full_src.len() <= max_macro_bytes
            {
                out.push((cm.name, cm.full_src, fpath.clone()));
            }
        }
    }

    if let Some(ref cp) = cache_path
        && let Some(parent) = cp.parent()
        && fs::create_dir_all(parent).is_ok()
        && let Ok(bytes) = serde_json::to_vec(&out)
    {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = cp.with_extension(format!("json.{}.{seq}.tmp", std::process::id()));
        if fs::write(&tmp, bytes).is_ok() {
            let _ = rsym_store::atomic_replace_file(&tmp, cp);
        } else {
            let _ = fs::remove_file(&tmp);
        }
    }

    out
}

/// Per-file workspace inverted-index update emitted by `try_patch_workspace_shard` so
/// `build_world_index_incremental` preserves all unchanged files' `ws_fn_spans` & `ident_postings`
/// zero-copy from `old_world`.
#[derive(Debug)]
pub(crate) struct DirtyWsFile {
    pub local_file_idx: u16,
    pub path: String,
    pub byte_len: u32,
    pub fn_count: u16,
    pub fn_spans: Vec<WsFnSpan>,
    /// `(ident_hash, fn_idx, ctx_mask)` for this single file.
    pub ident_postings: Vec<(u64, u16, u8)>,
}

#[derive(Debug)]
pub(crate) struct WorkspaceCratePatch {
    pub num_crate_files: u16,
    pub dirty_files: Vec<DirtyWsFile>,
    /// True iff every unchanged file kept identical `local_def_id`s, identical `cfg_id`s,
    /// and no dirty file declares any outline `mod` (so unchanged files' active symbols are
    /// provably bit-for-bit identical between old and patched shards).
    pub unchanged_defs_slot_identical: bool,
}

/// Transient per-crate `include!()` and `OUT_DIR` tracking captured during `expand_crate_macros`
/// for workspace crates. Raw file bytes are dropped immediately after finalizing `crate_blake3`.
#[derive(Debug, Default)]
pub(crate) struct CrateIncludeTracking {
    /// Actually-read `include!()` files: `(canonical_path, content_bytes, verified_sig)`.
    pub included_entries: Vec<(PathBuf, Vec<u8>, FileSig)>,
    /// Unresolved relative/manifest/`OUT_DIR` `include!()` candidate paths.
    pub missing_include_files: Vec<PathBuf>,
    /// True iff the crate had any reachable `include!()` referencing `OUT_DIR`.
    pub uses_out_dir: bool,
    /// Resolved `OUT_DIR` path when `uses_out_dir` is true and an `OUT_DIR` was discovered.
    pub resolved_out_dir: Option<PathBuf>,
    /// Existing Cargo build/`OUT_DIR` directories watched ONLY when `uses_out_dir` is true.
    pub out_dir_watch_dirs: Vec<(PathBuf, DirSig)>,
    /// Non-existent Cargo build root candidates watched ONLY when `uses_out_dir` is true.
    pub missing_out_dir_roots: Vec<PathBuf>,
}

/// Compact metadata returned after building or hitting the CAS cache for one crate shard.
#[derive(Debug)]
pub struct BuiltShardMeta {
    pub crate_idx: u16,
    pub crate_name: String,
    pub shard_kind: u32,
    pub is_workspace: bool,
    pub edition: u16,
    pub root_dir_str: String,
    pub crate_blake3: [u8; 32],
    pub shard_path: PathBuf,
    pub shard_bytes: u64,
    pub cas_hit: bool,
    pub num_files: u32,
    pub num_lines: u64,
    pub num_defs: u32,
    pub num_impls: u32,
    pub num_imports: u32,
    pub features: Vec<String>,
    pub deps: Vec<(String, u16)>,
    pub rev_deps: Vec<u16>,
    /// Full workspace crate inverted index (populated on full workspace crate builds).
    pub ws_index: Option<WorkspaceCrateIndex>,
    /// Per-file partial workspace inverted-index patch (populated by per-file incremental patching).
    pub(crate) ws_index_patch: Option<WorkspaceCratePatch>,
    /// Per-file BLAKE3 hashes matching `spec.files` 1-to-1 (workspace crates only).
    pub(crate) file_hashes: Vec<[u8; 32]>,
    /// Exact `(path, (len, mtime_sec, mtime_nsec))` signatures verified around reading source
    /// contents during extraction/hashing so stamp & plan publication never record a newer mtime
    /// than what was actually extracted.
    pub(crate) extracted_file_sigs: Vec<(PathBuf, (u64, u64, u32))>,
    /// Post-link / post-include state for workspace files in this crate with real
    /// `#[macro_export] macro_rules!` tokens: `(fid, path, is_included, is_unattached, eff_cfg)`.
    pub(crate) exported_macro_files: Vec<(u16, PathBuf, bool, bool, String)>,
    /// True iff an unlinked outline `mod` declaration in this crate resolves to an existing
    /// `.rs` file on disk outside `spec.files` (requires full workspace rediscovery).
    pub(crate) has_unlinked_existing_outline_mod: bool,
    /// Actually-read `include!()` files and their verified signatures (workspace crates only).
    pub(crate) included_files: Vec<(PathBuf, (u64, u64, u32))>,
    /// Unresolved `include!()` candidate paths (workspace crates only).
    pub(crate) missing_include_files: Vec<PathBuf>,
    /// Existing Cargo build/`OUT_DIR` directories watched ONLY for crates referencing `OUT_DIR`.
    pub(crate) out_dir_watch_dirs: Vec<(PathBuf, (u64, u32))>,
    /// Non-existent Cargo build root candidates watched ONLY for crates referencing `OUT_DIR`.
    pub(crate) missing_out_dir_roots: Vec<PathBuf>,
    /// True when include tracking fields were freshly computed by full crate expansion.
    pub(crate) include_tracking_fresh: bool,
}

fn metadata_to_file_sig(path: &Path, md: &fs::Metadata) -> io::Result<(u64, u64, u32)> {
    let dur = md
        .modified()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to read mtime for {}: {e}", path.display()),
            )
        })?
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    Ok((md.len(), dur.as_secs(), dur.subsec_nanos()))
}

#[cfg(unix)]
fn metadata_same_inode(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
fn metadata_same_inode(_a: &fs::Metadata, _b: &fs::Metadata) -> bool {
    true
}

/// Read `path` into `buf` while capturing and verifying a consistent `(len, mtime_sec, mtime_nsec)`
/// signature across the read (retrying up to 6 times with small backoff if the file changes
/// concurrently on disk; zero sleep on the normal `attempt == 0` path).
pub(crate) fn read_file_with_verified_sig(
    path: &Path,
    buf: &mut Vec<u8>,
) -> io::Result<(u64, u64, u32)> {
    for attempt in 0..6u32 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis((attempt as u64).min(4) * 2));
        }
        buf.clear();
        let mut f = File::open(path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to open source file {}: {e}", path.display()),
            )
        })?;
        let md_before = f.metadata().map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to stat source file {}: {e}", path.display()),
            )
        })?;
        let sig_before = metadata_to_file_sig(path, &md_before)?;
        f.read_to_end(buf).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to read source file {}: {e}", path.display()),
            )
        })?;
        drop(f);
        let md_after = fs::metadata(path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to re-stat source file {}: {e}", path.display()),
            )
        })?;
        let sig_after = metadata_to_file_sig(path, &md_after)?;
        if sig_before == sig_after
            && buf.len() as u64 == sig_after.0
            && metadata_same_inode(&md_before, &md_after)
        {
            return Ok(sig_after);
        }
    }
    Err(io::Error::other(format!(
        "source file changed concurrently during extraction: {}",
        path.display()
    )))
}

/// Build or reuse the content-addressed `.ridx` shard for `spec`.
///
/// - External & sysroot crates: compute deterministic `crate_blake3` by streaming source bytes,
///   then check `shards_dir/<hex>.ridx` via `MmapShard::open` (zero parsing on cache hit!).
///   On miss, acquire `CasFileLock`, double-check cache (eliminating thundering herds),
///   extract, stream-write to `<hex>.<pid>.<seq>.tmp`, and atomically `fs::rename`.
/// - Workspace crates: extract in a single pass (producing `WorkspaceCrateIndex` for the function-level
///   inverted index in `world.ridx`) and atomically persist `<hex>.ridx` under `CasFileLock`.
pub fn build_or_reuse_shard(
    spec: &DiscoveredCrate,
    shards_dir: &Path,
    ws_shards_dir: &Path,
    macro_ctx: &MacroExpandContext,
    toolchain_fp: &str,
) -> io::Result<BuiltShardMeta> {
    let target_dir = if spec.is_workspace {
        ws_shards_dir
    } else {
        shards_dir
    };
    let locks_dir = target_dir.join(".locks");
    let root_dir_str = spec.root_dir.to_string_lossy().into_owned();

    if !spec.is_workspace {
        for attempt in 0..2u32 {
            // 1. Streaming BLAKE3 content hash using one reusable read buffer (propagating I/O errors
            //    and capturing verified source signatures).
            let (crate_blake3, hashed_file_sigs) = compute_crate_blake3(spec, toolchain_fp)?;
            let hex = blake3::Hash::from(crate_blake3).to_hex();
            let final_path = target_dir.join(format!("{hex}.ridx"));

            // 2. Lock-free fast-path CAS hit check!
            if let Some(hit) = try_open_cas_hit(&final_path, &crate_blake3) {
                return Ok(make_hit_meta(
                    spec,
                    root_dir_str,
                    crate_blake3,
                    final_path,
                    hit,
                    hashed_file_sigs,
                ));
            }

            // 3. Acquire advisory flock and double-check cache to prevent thundering-herd builds.
            let _lock = CasFileLock::acquire(&locks_dir, hex.as_str())?;
            if let Some(hit) = try_open_cas_hit(&final_path, &crate_blake3) {
                return Ok(make_hit_meta(
                    spec,
                    root_dir_str,
                    crate_blake3,
                    final_path,
                    hit,
                    hashed_file_sigs,
                ));
            }

            // 4. Cache miss: extract one file at a time, verifying each file signature still
            //    matches what was hashed so CAS entries never disagree with their content hash.
            let mut builder = CrateShardBuilder::new(
                spec.crate_id,
                spec.name.clone(),
                false,
                spec.shard_kind,
                edition_from_u16(spec.edition),
            );
            let mut read_buf = Vec::new();
            let mut drifted = false;
            for (file_path, (_, expected_sig)) in spec.files.iter().zip(hashed_file_sigs.iter()) {
                let sig = read_file_with_verified_sig(file_path, &mut read_buf)?;
                if sig != *expected_sig {
                    drifted = true;
                    break;
                }
                let src = String::from_utf8_lossy(&read_buf);
                builder.try_extract_file(file_path, &src)?;
            }
            drop(read_buf);
            if drifted {
                if attempt == 0 {
                    continue;
                }
                return Err(io::Error::other(format!(
                    "external crate `{}` sources changed concurrently during extraction",
                    spec.name
                )));
            }

            builder.link_module_files();
            expand_crate_macros(&mut builder, spec, macro_ctx);
            builder.check_file_id_capacity()?;
            builder.link_module_files();
            crate::world::sort_impl_records(&mut builder.impls);
            builder.impls.dedup();
            let crate_name_off = builder.str_pool.intern(&builder.crate_name);
            builder.drop_dedup_maps();

            let num_files = builder.files.len() as u32;
            let num_lines = builder.stats.lines;
            let num_defs = builder.defs.len() as u32;
            let num_impls = builder.impls.len() as u32;
            let num_imports = builder.imports.len() as u32;

            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = target_dir.join(format!("{hex}.{}.{seq}.tmp", std::process::id()));
            let mut tmp_guard = TmpFileGuard::new(&tmp_path);
            let shard_bytes =
                stream_write_shard(&tmp_path, &builder, crate_blake3, crate_name_off)?;
            drop(builder);
            publish_cas_shard(&tmp_path, &final_path)?;
            tmp_guard.disarm();

            return Ok(BuiltShardMeta {
                crate_idx: spec.crate_id,
                crate_name: spec.name.clone(),
                shard_kind: spec.shard_kind,
                is_workspace: false,
                edition: spec.edition,
                root_dir_str,
                crate_blake3,
                shard_path: final_path,
                shard_bytes,
                cas_hit: false,
                num_files,
                num_lines,
                num_defs,
                num_impls,
                num_imports,
                features: spec.features.clone(),
                deps: spec.deps.clone(),
                rev_deps: spec.rev_deps.clone(),
                ws_index: None,
                ws_index_patch: None,
                file_hashes: Vec::new(),
                extracted_file_sigs: hashed_file_sigs,
                exported_macro_files: Vec::new(),
                has_unlinked_existing_outline_mod: false,
                included_files: Vec::new(),
                missing_include_files: Vec::new(),
                out_dir_watch_dirs: Vec::new(),
                missing_out_dir_roots: Vec::new(),
                include_tracking_fresh: false,
            });
        }
        unreachable!("external shard extraction loop always returns or errors")
    }

    // Workspace crate: single-pass extraction (hashes + extracts + function-level ws_index simultaneously).
    // Fold `root_dir_str` and workspace macro fingerprint so workspace shards stored in `<world_dir>/shards/`
    // never collide across worktrees or stale macro expansions.
    let mut builder = CrateShardBuilder::new(
        spec.crate_id,
        spec.name.clone(),
        true,
        spec.shard_kind,
        edition_from_u16(spec.edition),
    );
    let mut file_hashes: Vec<[u8; 32]> = Vec::with_capacity(spec.files.len());
    let mut file_lens: Vec<u64> = Vec::with_capacity(spec.files.len());
    let mut extracted_file_sigs: Vec<(PathBuf, (u64, u64, u32))> =
        Vec::with_capacity(spec.files.len());
    let mut read_buf = Vec::new();
    let single_file = spec.files.len() == 1;
    for file_path in &spec.files {
        let sig = read_file_with_verified_sig(file_path, &mut read_buf)?;
        extracted_file_sigs.push((file_path.clone(), sig));
        file_lens.push(read_buf.len() as u64);
        let owned_lossy;
        let src: &str = match std::str::from_utf8(&read_buf) {
            Ok(s) => s,
            Err(_) => {
                owned_lossy = String::from_utf8_lossy(&read_buf);
                &owned_lossy
            }
        };
        if single_file && read_buf.len() >= 16 * 1024 {
            let bytes_slice = read_buf.as_slice();
            let (fh, extract_res) = std::thread::scope(|s| {
                let hh = s.spawn(|| *blake3::hash(bytes_slice).as_bytes());
                let er = builder.try_extract_file(file_path, src);
                let h = hh
                    .join()
                    .unwrap_or_else(|_| *blake3::hash(bytes_slice).as_bytes());
                (h, er)
            });
            extract_res?;
            file_hashes.push(fh);
        } else {
            file_hashes.push(*blake3::hash(&read_buf).as_bytes());
            builder.try_extract_file(file_path, src)?;
        }
    }
    drop(read_buf);

    let base_blake3 = compute_ws_crate_blake3(
        spec,
        &root_dir_str,
        &macro_ctx.ws_macro_fingerprint,
        toolchain_fp,
        &file_hashes,
        &file_lens,
    );

    builder.link_module_files();
    let (_macro_report, tracking) = expand_crate_macros(&mut builder, spec, macro_ctx);
    builder.check_file_id_capacity()?;
    builder.link_module_files();
    crate::world::sort_impl_records(&mut builder.impls);
    builder.impls.dedup();
    let crate_name_off = builder.str_pool.intern(&builder.crate_name);
    let has_unlinked_existing_outline_mod = builder.has_unlinked_existing_outline_mod();
    let exported_macro_files = builder.collect_exported_macro_file_states();
    builder.drop_dedup_maps();

    // CAS Immutability Fix: fold all actually-included file paths + content bytes (and resolved
    // OUT_DIR) into the final `crate_blake3` BEFORE writing `ShardHeader` and publishing under
    // `<final_hex>.ridx` so identical CAS keys ALWAYS correspond to bit-for-bit identical shards.
    let crate_blake3 = finalize_ws_crate_blake3(base_blake3, &tracking);
    let included_files: Vec<(PathBuf, (u64, u64, u32))> = tracking
        .included_entries
        .into_iter()
        .map(|(p, _bytes, sig)| (p, sig))
        .collect();
    let missing_include_files = tracking.missing_include_files;
    let out_dir_watch_dirs = tracking.out_dir_watch_dirs;
    let missing_out_dir_roots = tracking.missing_out_dir_roots;

    let hex = blake3::Hash::from(crate_blake3).to_hex();
    let final_path = target_dir.join(format!("{hex}.ridx"));

    let num_files = builder.files.len() as u32;
    let num_lines = builder.stats.lines;
    let num_defs = builder.defs.len() as u32;
    let num_impls = builder.impls.len() as u32;
    let num_imports = builder.imports.len() as u32;
    let ws_index = builder.ws_index.take();

    let _lock = CasFileLock::acquire(&locks_dir, hex.as_str())?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = target_dir.join(format!("{hex}.{}.{seq}.tmp", std::process::id()));
    let mut tmp_guard = TmpFileGuard::new(&tmp_path);
    let shard_bytes = stream_write_shard(&tmp_path, &builder, crate_blake3, crate_name_off)?;
    drop(builder);
    publish_cas_shard(&tmp_path, &final_path)?;
    tmp_guard.disarm();

    Ok(BuiltShardMeta {
        crate_idx: spec.crate_id,
        crate_name: spec.name.clone(),
        shard_kind: spec.shard_kind,
        is_workspace: true,
        edition: spec.edition,
        root_dir_str,
        crate_blake3,
        shard_path: final_path,
        shard_bytes,
        cas_hit: false,
        num_files,
        num_lines,
        num_defs,
        num_impls,
        num_imports,
        features: spec.features.clone(),
        deps: spec.deps.clone(),
        rev_deps: spec.rev_deps.clone(),
        ws_index,
        ws_index_patch: None,
        file_hashes,
        extracted_file_sigs,
        exported_macro_files,
        has_unlinked_existing_outline_mod,
        included_files,
        missing_include_files,
        out_dir_watch_dirs,
        missing_out_dir_roots,
        include_tracking_fresh: true,
    })
}

fn finalize_ws_crate_blake3(base: [u8; 32], tracking: &CrateIncludeTracking) -> [u8; 32] {
    if tracking.included_entries.is_empty() && tracking.resolved_out_dir.is_none() {
        return base;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rsym-ws-include-v1\0");
    hasher.update(&base);
    if let Some(ref od) = tracking.resolved_out_dir {
        let norm = normalize_path(&canonicalize_clean(od));
        let s = norm.to_string_lossy().replace('\\', "/");
        hasher.update(b"O");
        hasher.update(&(s.len() as u32).to_le_bytes());
        hasher.update(s.as_bytes());
    }
    let mut sorted: Vec<(String, &[u8])> = tracking
        .included_entries
        .iter()
        .map(|(p, bytes, _sig)| {
            let norm = normalize_path(p);
            (norm.to_string_lossy().replace('\\', "/"), bytes.as_slice())
        })
        .collect();
    rsym_store::sort_unstable_by_cmp(&mut sorted, |a, b| a.0.cmp(&b.0));
    for (path_key, bytes) in sorted {
        hasher.update(b"I");
        hasher.update(&(path_key.len() as u32).to_le_bytes());
        hasher.update(path_key.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    *hasher.finalize().as_bytes()
}

fn compute_ws_crate_blake3(
    spec: &DiscoveredCrate,
    root_dir_str: &str,
    ws_macro_fingerprint: &[u8; 32],
    toolchain_fp: &str,
    file_hashes: &[[u8; 32]],
    file_lens: &[u64],
) -> [u8; 32] {
    let mut hasher = init_crate_hasher(spec, toolchain_fp);
    hasher.update(&(root_dir_str.len() as u32).to_le_bytes());
    hasher.update(root_dir_str.as_bytes());
    hasher.update(ws_macro_fingerprint);
    for ((file_path, fhash), &flen) in spec
        .files
        .iter()
        .zip(file_hashes.iter())
        .zip(file_lens.iter())
    {
        let rel = rel_path_key(&spec.root_dir, file_path);
        hasher.update(&(rel.len() as u32).to_le_bytes());
        hasher.update(rel.as_bytes());
        hasher.update(&flen.to_le_bytes());
        hasher.update(fhash);
    }
    *hasher.finalize().as_bytes()
}

/// Shared borrowed context for patching or rebuilding a dirty workspace crate shard.
#[derive(Clone, Copy)]
pub(crate) struct WorkspaceShardPatchCtx<'a> {
    pub old_world: &'a MmapWorld,
    pub dirty_file_paths: &'a FxHashSet<PathBuf>,
    pub shards_dir: &'a Path,
    pub ws_shards_dir: &'a Path,
    pub macro_ctx: &'a MacroExpandContext,
    pub toolchain_fp: &'a str,
}

/// Fast per-file incremental workspace shard builder: re-extracts ONLY the dirty `.rs` files
/// (in parallel when >= 2 files changed) and patches them into `old_shard` whenever all
/// structural/macro/module-linkage invariants hold; falls back transparently to full
/// `build_or_reuse_shard` otherwise.
pub(crate) fn build_or_patch_workspace_shard(
    spec: &DiscoveredCrate,
    old_shard_path: Option<&Path>,
    cached_file_hashes: &[[u8; 32]],
    has_include_tracking: bool,
    ctx: WorkspaceShardPatchCtx<'_>,
    max_file_threads: usize,
) -> io::Result<Option<BuiltShardMeta>> {
    if !has_include_tracking && let Some(old_path) = old_shard_path {
        match try_patch_workspace_shard(spec, old_path, cached_file_hashes, ctx, max_file_threads)?
        {
            PatchShardOutcome::Patched(meta) => return Ok(Some(*meta)),
            PatchShardOutcome::AbortToFull => return Ok(None),
            PatchShardOutcome::FallbackRebuild => {}
        }
    }
    let meta = build_or_reuse_shard(
        spec,
        ctx.shards_dir,
        ctx.ws_shards_dir,
        ctx.macro_ctx,
        ctx.toolchain_fp,
    )?;
    if meta.has_unlinked_existing_outline_mod {
        return Ok(None);
    }
    let crate_has_cached_exporters = ctx
        .macro_ctx
        .exported_macro_sources
        .iter()
        .any(|(cn, _, _, p)| cn == &spec.name && spec.files.iter().any(|sf| sf == p));
    if !meta.exported_macro_files.is_empty() || crate_has_cached_exporters {
        // Any dirty/included exporter, content hash drift, missing old shard, or changed
        // attachment/transitive-`#[cfg]` state on an exported-macro file must abort to full
        // rebuild so workspace macro registries and downstream expansions stay 100% cold-exact.
        let Some(old_path) = old_shard_path else {
            return Ok(None);
        };
        let Ok(old_shard) = MmapShard::open(old_path) else {
            return Ok(None);
        };
        let old_view = old_shard.view();
        let old_files = old_view.files();
        for (fid, path, is_included, is_unattached, eff_cfg) in &meta.exported_macro_files {
            if *is_included || ctx.dirty_file_paths.contains(path) {
                return Ok(None);
            }
            let fid_u = *fid as usize;
            if cached_file_hashes.get(fid_u) != meta.file_hashes.get(fid_u)
                || meta.file_hashes.get(fid_u).is_none()
            {
                return Ok(None);
            }
            let Some(of) = old_files.get(fid_u) else {
                return Ok(None);
            };
            if Path::new(old_view.str_at(of.path_off)) != path.as_path()
                || (of.file_flags & FILE_FLAG_INCLUDED) != 0
                || ((of.file_flags & FILE_FLAG_UNATTACHED) != 0) != *is_unattached
                || old_view.cfg_expr((of.file_flags >> 16) as u16) != eff_cfg.as_str()
            {
                return Ok(None);
            }
        }
        for (cn, _, _, exp_path) in &ctx.macro_ctx.exported_macro_sources {
            if cn == &spec.name
                && spec.files.iter().any(|sf| sf == exp_path)
                && !meta
                    .exported_macro_files
                    .iter()
                    .any(|(_, p, _, _, _)| p == exp_path)
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(meta))
}

pub(crate) enum PatchShardOutcome {
    Patched(Box<BuiltShardMeta>),
    FallbackRebuild,
    AbortToFull,
}

/// Token-aware check for whether `src` has any real file-level inner `#![cfg(...)]` or
/// `#![cfg_attr(...)]` attribute at the top of the file (`Shebang? InnerAttribute*`).
/// Stops at the first item token so large leaf files (~700 KiB) take microseconds instead of
/// lexing the entire file twice.
fn file_has_inner_cfg_attr(src: &str, edition: Edition) -> bool {
    // Fast scan past leading whitespace, comments, and shebang; stop at the first token that
    // cannot begin an inner attribute `#![...]`.
    let bytes = src.as_bytes();
    let mut off = 0usize;
    let n = bytes.len();

    // Optional shebang `#!...` (not `#![...]`):
    if bytes.starts_with(b"#!") && !bytes.starts_with(b"#![") {
        while off < n && bytes[off] != b'\n' {
            off += 1;
        }
    }

    // Walk leading trivia & `#![...]` attributes; only lex the file header prefix (bounded).
    let mut header_end = off;
    let mut i = off;
    while i < n {
        // Skip ASCII whitespace
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        // Line comment `//...`
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */` (nested)
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let mut depth = 1u32;
            i += 2;
            while i + 1 < n && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Inner attribute `#![...]` (possibly spaced `# ! [`)
        if bytes[i] == b'#' {
            let mut j = i + 1;
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && bytes[j] == b'!' {
                j += 1;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < n && bytes[j] == b'[' {
                    // Advance past balanced `[ ... ]` (respecting strings/comments via LexedStr
                    // on the prefix up to a safe slice or falling back if unclosed).
                    let mut depth = 1u32;
                    j += 1;
                    while j < n && depth > 0 {
                        match bytes[j] {
                            b'[' => depth += 1,
                            b']' => depth -= 1,
                            b'"' => {
                                // Quote inside inner attr: fall back to LexedStr on remaining prefix
                                header_end = n;
                                i = n;
                                break;
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    if i == n {
                        break;
                    }
                    header_end = j;
                    i = j;
                    continue;
                }
            }
        }
        // Reached first non-trivia, non-inner-attribute token (outer attr or item): stop!
        break;
    }

    if header_end <= off {
        return false;
    }
    let prefix = &src[off..header_end];
    if !prefix.contains("cfg") {
        return false;
    }
    let lexed = LexedStr::new(edition, prefix);
    let len = lexed.len();
    let is_trivia = |k: SyntaxKind| matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT);
    let mut k = 0;
    while k < len {
        let kind = lexed.kind(k);
        if is_trivia(kind) || kind == SyntaxKind::SHEBANG {
            k += 1;
            continue;
        }
        if kind == SyntaxKind::POUND {
            let mut j = k + 1;
            while j < len && is_trivia(lexed.kind(j)) {
                j += 1;
            }
            if j < len && lexed.kind(j) == SyntaxKind::BANG {
                j += 1;
                while j < len && is_trivia(lexed.kind(j)) {
                    j += 1;
                }
                if j < len && lexed.kind(j) == SyntaxKind::L_BRACK {
                    j += 1;
                    while j < len && is_trivia(lexed.kind(j)) {
                        j += 1;
                    }
                    if j < len
                        && lexed.kind(j) == SyntaxKind::IDENT
                        && matches!(lexed.text(j), "cfg" | "cfg_attr")
                    {
                        return true;
                    }
                    // Skip rest of this inner attribute `[...]`
                    let mut depth = 1u32;
                    while j < len && depth > 0 {
                        match lexed.kind(j) {
                            SyntaxKind::L_BRACK => depth += 1,
                            SyntaxKind::R_BRACK => depth -= 1,
                            _ => {}
                        }
                        j += 1;
                    }
                    k = j;
                    continue;
                }
            }
        }
        // Reached first item / outer attribute -> no more file-level inner attributes possible.
        break;
    }
    false
}

/// Token-aware check for whether `src` contains a real outer `#[... path = ...]` attribute
/// (ignoring comments, doc comments, strings, and ordinary `let path = ...` code).
fn file_has_path_attr(src: &str, edition: Edition) -> bool {
    if !src.contains("path") || !src.contains("#[") {
        return false;
    }
    let lexed = LexedStr::new(edition, src);
    let len = lexed.len();
    crate::plan::scan_lexed_outer_attrs(&lexed, |i, k, attr_depth| {
        if attr_depth > 0 && k == SyntaxKind::IDENT && lexed.text(i) == "path" {
            let j = crate::plan::skip_lexed_trivia(&lexed, i + 1);
            return j < len && lexed.kind(j) == SyntaxKind::EQ;
        }
        false
    })
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Hash, Clone, Debug)]
struct OutlineModKey {
    parent_chain: Vec<String>,
    name: String,
    cfg_expr: String,
    kind_flags: u16,
}

fn outline_mod_parent_chain_old(
    view: &ShardSliceView<'_>,
    defs: &[DefRecord],
    fid: u16,
    mut cur_parent: u32,
) -> Vec<String> {
    let mut chain = Vec::new();
    let mut guard = 0usize;
    while cur_parent != u32::MAX && guard < 32 {
        guard += 1;
        let Some(pd) = defs.get(cur_parent as usize) else {
            break;
        };
        if pd.file_id != fid {
            break;
        }
        chain.push(view.def_name(pd).to_owned());
        cur_parent = pd.parent_def;
    }
    chain.reverse();
    chain
}

fn outline_mod_parent_chain_builder(b: &CrateShardBuilder, mut cur_parent: u32) -> Vec<String> {
    let sp = b.str_pool.as_bytes();
    let mut chain = Vec::new();
    let mut guard = 0usize;
    while cur_parent != u32::MAX && guard < 32 {
        guard += 1;
        let Some(pd) = b.defs.get(cur_parent as usize) else {
            break;
        };
        chain.push(read_pool_str(sp, pd.name_off).to_owned());
        cur_parent = pd.parent_def;
    }
    chain.reverse();
    chain
}

fn expected_inherited_file_cfg_expr(
    old_view: &ShardSliceView<'_>,
    old_files: &[ShardFileEntry],
    old_defs: &[DefRecord],
    fid: usize,
) -> Option<String> {
    if fid == 0 {
        return Some(String::new());
    }
    let of = old_files.get(fid)?;
    let pd = old_defs.get(of.parent_mod_def as usize)?;
    let pfid = pd.file_id as usize;
    if pfid >= old_files.len() || pfid == fid {
        return None;
    }
    let mut acc = old_view
        .cfg_expr((old_files[pfid].file_flags >> 16) as u16)
        .to_owned();
    let mut mod_cfgs: Vec<u16> = Vec::new();
    let mut cur = of.parent_mod_def;
    let mut steps = 0usize;
    while cur != u32::MAX && steps < 64 {
        steps += 1;
        let Some(d) = old_defs.get(cur as usize) else {
            break;
        };
        if d.file_id as usize != pfid {
            break;
        }
        let cid = old_view.def_sig(d).0;
        if cid != 0 {
            mod_cfgs.push(cid);
        }
        cur = d.parent_def;
    }
    for &cid in mod_cfgs.iter().rev() {
        acc = crate::extract::combine_cfg_exprs(&acc, old_view.cfg_expr(cid));
    }
    Some(acc)
}

/// Replace already-indexed function bodies (`ws_fn_spans`) with `{}` so we can re-extract
/// top-level `src_mod == u32::MAX` `ImportEdge`s from untouched `parent_mod_def == u32::MAX`
/// files (`lib.rs` / untouched `tests/*.rs`) in microseconds without lexing 400+ KiB of test
/// function bodies.
fn strip_fn_bodies_for_root_imports(src: &str, spans: &[WsFnSpan]) -> Option<String> {
    if spans.is_empty() {
        return Some(src.to_owned());
    }
    let bytes = src.as_bytes();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for sp in spans {
        let s = sp.body_start as usize;
        let e = s.checked_add(sp.body_len as usize)?;
        if e > bytes.len() || s >= e || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
            return None;
        }
        if bytes[s] != b'{' || bytes[e - 1] != b'}' {
            return None;
        }
        ranges.push((s, e));
    }
    ranges.sort_unstable_by_key(|&(s, _)| s);
    let mut out = String::with_capacity(src.len() / 8 + 256);
    let mut cursor = 0usize;
    for (s, e) in ranges {
        if s < cursor {
            continue;
        }
        out.push_str(&src[cursor..s]);
        out.push_str("{}");
        cursor = e;
    }
    out.push_str(&src[cursor..]);
    Some(out)
}

pub(crate) fn try_patch_workspace_shard(
    spec: &DiscoveredCrate,
    old_shard_path: &Path,
    cached_file_hashes: &[[u8; 32]],
    ctx: WorkspaceShardPatchCtx<'_>,
    max_file_threads: usize,
) -> io::Result<PatchShardOutcome> {
    let old_world = ctx.old_world;
    let dirty_file_paths = ctx.dirty_file_paths;
    let ws_shards_dir = ctx.ws_shards_dir;
    let macro_ctx = ctx.macro_ctx;
    let toolchain_fp = ctx.toolchain_fp;
    let n_files = spec.files.len();
    if n_files <= 1 || n_files > u16::MAX as usize || cached_file_hashes.len() != n_files {
        return Ok(PatchShardOutcome::FallbackRebuild);
    }

    let mut is_dirty_fid = vec![false; n_files];
    let mut dirty_fids: Vec<usize> = Vec::new();
    for (fid, p) in spec.files.iter().enumerate() {
        if dirty_file_paths.contains(p) {
            is_dirty_fid[fid] = true;
            dirty_fids.push(fid);
        }
    }
    if dirty_fids.is_empty() || dirty_fids.len() == n_files {
        return Ok(PatchShardOutcome::FallbackRebuild);
    }

    // Verify `old_world`'s `ws_files` for this crate match `spec.files` 1-to-1 so partial
    // inverted-index updates preserve exact global file indices.
    let mut old_ws_file_indices: Vec<usize> = Vec::with_capacity(n_files);
    for (ws_idx, wf) in old_world.ws_files().iter().enumerate() {
        if wf.crate_id == spec.crate_id {
            let Some(expected_p) = spec.files.get(old_ws_file_indices.len()) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            if Path::new(old_world.str_at(wf.path_off)) != expected_p.as_path() {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            old_ws_file_indices.push(ws_idx);
        }
    }
    if old_ws_file_indices.len() != n_files {
        return Ok(PatchShardOutcome::FallbackRebuild);
    }

    let Ok(old_shard) = MmapShard::open(old_shard_path) else {
        return Ok(PatchShardOutcome::FallbackRebuild);
    };
    let old_view = old_shard.view();
    let old_files = old_view.files();
    let old_defs = old_view.defs();
    let old_impls = old_view.impls();
    let old_imports = old_view.imports();
    if old_files.len() != n_files {
        return Ok(PatchShardOutcome::FallbackRebuild);
    }

    // Structural preconditions on the existing crate shard:
    // 1. Exact 1-to-1 file list match, no `include!()` files, no duplicate `parent_mod_def`.
    // 2. `fid == 0` (crate root) and any standalone unattached files (`FILE_FLAG_UNATTACHED`
    //    with `parent_mod_def == u32::MAX`, e.g. `tests/*.rs`) share `ImportEdge.src_mod == u32::MAX`.
    //    When ANY of them is dirty, keep untouched `parent_mod_def == u32::MAX` files OUT of
    //    `dirty_fids` (preserving their defs, hashes, `ws_fn_spans`, and `ident_postings` verbatim!)
    //    and re-extract ONLY their top-level `src_mod == u32::MAX` imports from a fn-body-stripped
    //    skeleton so `src_mod == u32::MAX` imports remain 100% cold-parity identical at ~0.1 ms cost.
    let mut seen_parent_mods: FxHashSet<u32> = FxHashSet::default();
    let mut child_fids_by_parent_mod: FxHashMap<u32, usize> = FxHashMap::default();
    let mut unattached_root_fids: Vec<usize> = Vec::new();
    let mut any_dirty_unattached = false;
    for (fid, of) in old_files.iter().enumerate() {
        if Path::new(old_view.str_at(of.path_off)) != spec.files[fid].as_path() {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        if (of.file_flags & FILE_FLAG_INCLUDED) != 0 {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        let is_unattached = (of.file_flags & FILE_FLAG_UNATTACHED) != 0;
        if is_unattached {
            if of.parent_mod_def != u32::MAX {
                if is_dirty_fid[fid] {
                    return Ok(PatchShardOutcome::FallbackRebuild);
                }
            } else {
                unattached_root_fids.push(fid);
                if is_dirty_fid[fid] {
                    any_dirty_unattached = true;
                }
            }
        }
        if of.parent_mod_def != u32::MAX {
            if !seen_parent_mods.insert(of.parent_mod_def) {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            child_fids_by_parent_mod.insert(of.parent_mod_def, fid);
        }
    }

    let mut untouched_root_import_fids: Vec<usize> = Vec::new();
    if (is_dirty_fid[0] || any_dirty_unattached) && !unattached_root_fids.is_empty() {
        if !is_dirty_fid[0] {
            untouched_root_import_fids.push(0);
        }
        for ufid in unattached_root_fids {
            if !is_dirty_fid[ufid] {
                untouched_root_import_fids.push(ufid);
            }
        }
    }

    // Dirty-file preconditions: no prior inner `#![cfg]`, no prior `macro_rules!`.
    for &fid in &dirty_fids {
        let of = &old_files[fid];
        let old_file_cfg = old_view.cfg_expr((of.file_flags >> 16) as u16);
        if (of.file_flags & FILE_FLAG_UNATTACHED) != 0 {
            if of.parent_mod_def != u32::MAX || !old_file_cfg.is_empty() {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            continue;
        }
        let Some(expected_parent_cfg) =
            expected_inherited_file_cfg_expr(&old_view, old_files, old_defs, fid)
        else {
            return Ok(PatchShardOutcome::FallbackRebuild);
        };
        if old_file_cfg != expected_parent_cfg {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
    }

    // Group `old_defs` indices by `file_id` (preserves exact `0..N` file ordering) and verify
    // no dirty file previously defined `macro_rules!`. Track exact same-crate `macro_rules!`
    // names so editing an unrelated file that calls e.g. `eprintln!` doesn't force a full rebuild!
    let mut old_defs_by_file: Vec<Vec<u32>> = vec![Vec::new(); n_files];
    let mut file_has_old_outline: Vec<bool> = vec![false; n_files];
    let mut crate_macro_def_names: FxHashSet<&str> = FxHashSet::default();
    for (did, d) in old_defs.iter().enumerate() {
        let fid = d.file_id as usize;
        if fid >= n_files {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        if unpack_kind(d.kind_flags) == DefKind::MacroRules {
            if is_dirty_fid[fid] {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            let mname = old_view.def_name(d);
            if !mname.is_empty() {
                crate_macro_def_names.insert(mname);
            }
        }
        if (d.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0 {
            file_has_old_outline[fid] = true;
        }
        old_defs_by_file[fid].push(did as u32);
    }

    // Extract ONLY dirty files in parallel (longest-processing-time-first by file size),
    // reusing bytes already read during `detect_dirty_crates` when available (zero double disk read).
    struct ExtractedDirtyFile {
        fid: usize,
        file_hash: [u8; 32],
        file_sig: (u64, u64, u32),
        byte_len: u64,
        has_inner_cfg_or_path: bool,
        has_path_attr: bool,
        builder: CrateShardBuilder,
    }

    let edition = edition_from_u16(spec.edition);
    let mut jobs: Vec<(usize, u64)> = dirty_fids
        .iter()
        .map(|&fid| {
            let sz = fs::metadata(&spec.files[fid]).map_or(0, |m| m.len());
            (fid, sz)
        })
        .collect();
    rsym_store::sort_unstable_by_cmp(&mut jobs, |a, b| b.1.cmp(&a.1));

    let single_job = jobs.len() == 1;
    let extract_one = |fid: usize| -> Option<ExtractedDirtyFile> {
        let path = &spec.files[fid];
        let mut owned_bytes = Vec::new();
        let file_sig = read_file_with_verified_sig(path, &mut owned_bytes).ok()?;
        let bytes = owned_bytes.as_slice();
        let byte_len = bytes.len() as u64;
        let owned_lossy;
        let src: &str = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                owned_lossy = String::from_utf8_lossy(bytes);
                &owned_lossy
            }
        };
        let (file_hash, has_inner_cfg_or_path, has_path_attr, b) =
            if single_job && bytes.len() >= 16 * 1024 {
                std::thread::scope(|s| {
                    let hh = s.spawn(|| *blake3::hash(bytes).as_bytes());
                    let hic = file_has_inner_cfg_attr(src, edition);
                    let hpa = if file_has_old_outline[fid] {
                        file_has_path_attr(src, edition)
                    } else {
                        false
                    };
                    let mut b = CrateShardBuilder::new(
                        spec.crate_id,
                        spec.name.clone(),
                        true,
                        spec.shard_kind,
                        edition,
                    );
                    if b.try_extract_file(path, src).is_err() {
                        return None;
                    }
                    let fh = hh
                        .join()
                        .unwrap_or_else(|_| *blake3::hash(bytes).as_bytes());
                    Some((fh, hic, hpa, b))
                })?
            } else {
                let fh = *blake3::hash(bytes).as_bytes();
                let hic = file_has_inner_cfg_attr(src, edition);
                let hpa = if file_has_old_outline[fid] {
                    file_has_path_attr(src, edition)
                } else {
                    false
                };
                let mut b = CrateShardBuilder::new(
                    spec.crate_id,
                    spec.name.clone(),
                    true,
                    spec.shard_kind,
                    edition,
                );
                b.try_extract_file(path, src).ok()?;
                (fh, hic, hpa, b)
            };
        Some(ExtractedDirtyFile {
            fid,
            file_hash,
            file_sig,
            byte_len,
            has_inner_cfg_or_path,
            has_path_attr,
            builder: b,
        })
    };

    let total_job_bytes: u64 = jobs.iter().map(|&(_, sz)| sz).sum();
    let byte_cap = (total_job_bytes / (64 * 1024)).max(1) as usize;
    let worker_count = max_file_threads.clamp(1, 8).min(jobs.len()).min(byte_cap);
    let mut extracted_list: Vec<ExtractedDirtyFile> = Vec::with_capacity(jobs.len());
    if worker_count <= 1 {
        for (fid, _) in jobs {
            let Some(ex) = extract_one(fid) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            extracted_list.push(ex);
        }
    } else {
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Mutex<Option<ExtractedDirtyFile>>> =
            (0..jobs.len()).map(|_| Mutex::new(None)).collect();
        let worker_res: io::Result<()> = std::thread::scope(|s| {
            let handles: Vec<_> = (1..worker_count)
                .map(|_| {
                    s.spawn(|| {
                        loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs.len() {
                                break;
                            }
                            if let Some(ex) = extract_one(jobs[idx].0)
                                && let Ok(mut g) = results[idx].lock()
                            {
                                *g = Some(ex);
                            }
                        }
                        rsym_parser::release_thread_scratch();
                        rsym_store::mimalloc_collect();
                    })
                })
                .collect();
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                if let Some(ex) = extract_one(jobs[idx].0)
                    && let Ok(mut g) = results[idx].lock()
                {
                    *g = Some(ex);
                }
            }
            let mut first_err: Option<io::Error> = None;
            for h in handles {
                if h.join().is_err() && first_err.is_none() {
                    first_err = Some(io::Error::other("dirty file extraction worker panicked"));
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        });
        worker_res?;
        for slot in results {
            let Some(ex) = slot.into_inner().ok().flatten() else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            extracted_list.push(ex);
        }
    }

    // Post-extract soundness checks + outline `mod` invariance check for every dirty file.
    let mut extracted_by_fid: Vec<Option<ExtractedDirtyFile>> =
        (0..n_files).map(|_| None).collect();
    // Pairs of `(old_outline_def_id, fid, new_local_def_id)` to map into `old_to_new_def`.
    let mut outline_remaps: Vec<(u32, usize, u32)> = Vec::new();

    let builder_has_expandable_macros = |b: &CrateShardBuilder| -> bool {
        let has_expandable_macro_call = b.pending_macro_calls.iter().any(|call| {
            let short = call.path.rsplit("::").next().unwrap_or(&call.path);
            let call_qual = call
                .path
                .contains("::")
                .then(|| call.path.split("::").next().unwrap_or(""));
            crate_macro_def_names.contains(short)
                || matches!(call.path.as_str(), "automod::dir" | "::automod::dir")
                || short == "include"
                || matches!(
                    short,
                    "cfg_if"
                        | "cfg_select"
                        | "bitflags"
                        | "pin_project"
                        | "rustc_crates"
                        | "thread_local"
                        | "task_local"
                        | "decl_derive"
                )
                || macro_ctx
                    .exported_macro_sources
                    .iter()
                    .any(|(_, m, _, _)| m == short)
                || macro_ctx
                    .find_proc_macro(call_qual, short, ProcMacroKind::Bang)
                    .is_some()
        });
        let has_expandable_proc_macro = b.pending_proc_macros.iter().any(|pm| {
            pm.custom_attrs.iter().any(|(q, a, _)| {
                a == "pin_project" && q.as_deref().is_none_or(|qc| qc == "pin_project")
            }) || (!macro_ctx.pm_macros.is_empty()
                && (pm.derives.iter().any(|d| {
                    macro_ctx
                        .find_proc_macro(None, d, ProcMacroKind::CustomDerive)
                        .is_some()
                }) || pm.custom_attrs.iter().any(|(q, a, _)| {
                    macro_ctx
                        .find_proc_macro(q.as_deref(), a, ProcMacroKind::Attr)
                        .is_some()
                })))
        });
        has_expandable_macro_call || has_expandable_proc_macro
    };

    for ex in extracted_list {
        let fid = ex.fid;
        let b = &ex.builder;
        if b.has_exported_macro_tokens {
            return Ok(PatchShardOutcome::AbortToFull);
        }
        if b.files.len() != 1
            || ex.has_inner_cfg_or_path
            || !b.captured_macro_defs.is_empty()
            || builder_has_expandable_macros(b)
        {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }

        // Verify outline `mod foo;` declarations in `fid` keep invariant linkage (name, parent
        // chain, cfg, DefKind/non-visibility flags, and standard module path — no `#[path = ...]`).
        // Visibility bits (`0x0070`) live strictly on the re-extracted dirty-file `DefRecord` and
        // do not affect child file linkage, cfg inheritance, or `SymbolFST`, so changing
        // `mod foo;` <-> `pub(crate) mod foo;` stays on the fast incremental shard patch path.
        const VIS_BITS_MASK: u16 = 0x0070;
        let mut old_outlines: Vec<(OutlineModKey, u32)> = Vec::new();
        for &old_did in &old_defs_by_file[fid] {
            let d = &old_defs[old_did as usize];
            if (d.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0 {
                let (cfg_id, _) = old_view.def_sig(d);
                let key = OutlineModKey {
                    parent_chain: outline_mod_parent_chain_old(
                        &old_view,
                        old_defs,
                        fid as u16,
                        d.parent_def,
                    ),
                    name: old_view.def_name(d).to_owned(),
                    cfg_expr: old_view.cfg_expr(cfg_id).to_owned(),
                    kind_flags: d.kind_flags & !VIS_BITS_MASK,
                };
                old_outlines.push((key, old_did));
            }
        }

        let b_sp = b.str_pool.as_bytes();
        let mut new_outlines: Vec<(OutlineModKey, u32)> = Vec::new();
        for (local_did, d) in b.defs.iter().enumerate() {
            if (d.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0 {
                let (cfg_id, _, _) = read_sig_entry_meta(&b.sig_pool, d.sig_off);
                let cfg_expr = if cfg_id == 0 {
                    String::new()
                } else {
                    b.cfgs
                        .get(cfg_id as usize)
                        .map(|&off| read_pool_str(b_sp, off).to_owned())
                        .unwrap_or_default()
                };
                let key = OutlineModKey {
                    parent_chain: outline_mod_parent_chain_builder(b, d.parent_def),
                    name: read_pool_str(b_sp, d.name_off).to_owned(),
                    cfg_expr,
                    kind_flags: d.kind_flags & !VIS_BITS_MASK,
                };
                new_outlines.push((key, local_did as u32));
            }
        }

        if old_outlines.len() != new_outlines.len() {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        if (old_files[fid].file_flags & FILE_FLAG_UNATTACHED) != 0 && !old_outlines.is_empty() {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        if !old_outlines.is_empty() {
            if ex.has_path_attr {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            fn sort_outlines(items: &mut [(OutlineModKey, u32)]) {
                rsym_store::sort_unstable_by_cmp(items, |a, b| a.0.cmp(&b.0));
            }
            sort_outlines(&mut old_outlines);
            sort_outlines(&mut new_outlines);
            // Reject duplicate outline mod keys to guarantee unambiguous 1-to-1 remapping.
            for w in old_outlines.windows(2) {
                if w[0].0 == w[1].0 {
                    return Ok(PatchShardOutcome::FallbackRebuild);
                }
            }
            let decl_path = &spec.files[fid];
            let decl_dir = decl_path.parent().unwrap_or(Path::new(""));
            let is_root_or_mod_rs = fid == 0 || (old_files[fid].file_flags & FILE_FLAG_MOD_RS) != 0;
            let mut base_dir = decl_dir.to_path_buf();
            if !is_root_or_mod_rs && let Some(stem) = decl_path.file_stem() {
                base_dir.push(stem);
            }
            for ((ok, old_did), (nk, new_local_did)) in old_outlines.iter().zip(new_outlines.iter())
            {
                if ok != nk {
                    return Ok(PatchShardOutcome::FallbackRebuild);
                }
                // Verify linked child file sits at its standard path (rules out removed `#[path]`)
                // and has matching cfg (no combined inner cfg drift).
                if let Some(&child_fid) = child_fids_by_parent_mod.get(old_did) {
                    let mut mod_base = base_dir.clone();
                    for sub in &ok.parent_chain {
                        mod_base.push(sub);
                    }
                    let c1 = normalize_path(&mod_base.join(format!("{}.rs", ok.name)));
                    let c2 = normalize_path(&mod_base.join(&ok.name).join("mod.rs"));
                    let actual = normalize_path(&spec.files[child_fid]);
                    if actual != c1 && actual != c2 {
                        return Ok(PatchShardOutcome::FallbackRebuild);
                    }
                    let child_cfg =
                        old_view.cfg_expr((old_files[child_fid].file_flags >> 16) as u16);
                    let Some(expected_child_cfg) =
                        expected_inherited_file_cfg_expr(&old_view, old_files, old_defs, child_fid)
                    else {
                        return Ok(PatchShardOutcome::FallbackRebuild);
                    };
                    if child_cfg != expected_child_cfg {
                        return Ok(PatchShardOutcome::FallbackRebuild);
                    }
                }
                outline_remaps.push((*old_did, fid, *new_local_did));
            }
        }

        extracted_by_fid[fid] = Some(ex);
    }

    // Re-extract ONLY top-level `src_mod == u32::MAX` imports from untouched `parent_mod_def == u32::MAX`
    // files (`lib.rs` / untouched `tests/*.rs`) using their fn-body-stripped skeletons (shrinking
    // 400+ KiB test suites to ~6 KiB before lexing) so we never re-parse or shift untouched files.
    let mut untouched_root_import_builders: Vec<CrateShardBuilder> =
        Vec::with_capacity(untouched_root_import_fids.len());
    if !untouched_root_import_fids.is_empty() {
        let old_ws_files = old_world.ws_files();
        let old_ws_fn_spans = old_world.ws_fn_spans();
        for &ufid in &untouched_root_import_fids {
            let of = &old_files[ufid];
            if !old_view.cfg_expr((of.file_flags >> 16) as u16).is_empty() {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            let owf = &old_ws_files[old_ws_file_indices[ufid]];
            let fn_start = owf.fn_base as usize;
            let fn_end = fn_start.saturating_add(owf.fn_count as usize);
            if fn_end > old_ws_fn_spans.len() {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            let Ok(bytes) = fs::read(&spec.files[ufid]) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            if bytes.len() != of.byte_len as usize || bytes.len() != owf.byte_len as usize {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            let Ok(src) = std::str::from_utf8(&bytes) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            let Some(skeleton) =
                strip_fn_bodies_for_root_imports(src, &old_ws_fn_spans[fn_start..fn_end])
            else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            if file_has_inner_cfg_attr(&skeleton, edition) {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            let mut b = CrateShardBuilder::new(
                spec.crate_id,
                spec.name.clone(),
                false,
                spec.shard_kind,
                edition,
            );
            b.extract_file(&spec.files[ufid], &skeleton);
            if b.files.len() != 1 || builder_has_expandable_macros(&b) {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            untouched_root_import_builders.push(b);
        }
    }

    // Build patched shard in exact `fid = 0..n_files` order (preserves identical `local_def_id`s
    // across body-only edits!). For small incremental edits on large crates within the pool
    // compaction budget, seed `str_pool`, `sig_pool`, and `cfgs` directly via `memcpy` so all
    // unchanged defs/files/imports keep their exact pool offsets with zero re-hashing.
    let mut patched = CrateShardBuilder::new(
        spec.crate_id,
        spec.name.clone(),
        true,
        spec.shard_kind,
        edition,
    );
    patched.files.reserve(n_files);
    patched.defs.reserve(old_defs.len() + 64);
    patched.impls.reserve(old_impls.len() + 32);
    patched.imports.reserve(old_imports.len() + 32);

    let old_cfg_count = old_view.cfgs().len();
    let old_str_pool = old_view.str_pool();
    let old_sig_pool = old_view.sig_pool();
    let can_reuse_old_pools = old_defs.len() >= 256
        && dirty_fids.len() * 2 <= n_files
        && old_str_pool.len() <= old_defs.len().saturating_mul(64).saturating_add(65_536)
        && old_sig_pool.len() <= old_defs.len().saturating_mul(180).saturating_add(65_536)
        && patched.seed_from_old_pools(old_str_pool, old_sig_pool, old_view.cfgs());

    let old_cfg_map: Vec<u16> = if can_reuse_old_pools {
        patched.str_pool.reserve(4096, 256);
        patched.sig_pool.reserve(4096);
        (0..old_cfg_count as u16).collect()
    } else {
        patched
            .str_pool
            .reserve(old_str_pool.len() + 1024, old_defs.len() + n_files);
        patched.sig_pool.reserve(old_sig_pool.len() + 1024);
        let mut m: Vec<u16> = Vec::with_capacity(old_cfg_count);
        m.push(0);
        for cid in 1..old_cfg_count {
            m.push(patched.intern_cfg(old_view.cfg_expr(cid as u16)));
        }
        m
    };
    let map_old_cfg = |c: u16| -> u16 { old_cfg_map.get(c as usize).copied().unwrap_or(0) };

    // Build `old_def_id -> new_def_id` table + emit `defs` in `fid = 0..n_files` order.
    let mut old_to_new_def: Vec<u32> = vec![u32::MAX; old_defs.len()];
    let mut dirty_def_bases: Vec<u32> = vec![0; n_files];
    let mut dirty_cfg_maps: Vec<Vec<u16>> = vec![Vec::new(); n_files];
    // Deferred parent_def fixups: `(new_def_idx, old_parent_def)` for unchanged defs & dirty root defs.
    let mut deferred_parents: Vec<(usize, u32)> = Vec::with_capacity(old_defs.len());
    let mut old_name_remap: FxHashMap<u32, u32> = if can_reuse_old_pools {
        FxHashMap::default()
    } else {
        FxHashMap::with_capacity_and_hasher(old_defs.len(), Default::default())
    };
    let mut old_sig_remap: FxHashMap<u32, u32> = if can_reuse_old_pools {
        FxHashMap::default()
    } else {
        FxHashMap::with_capacity_and_hasher(old_defs.len(), Default::default())
    };

    // Preserve exact `old_defs` slot positions whenever every dirty file kept the same def count
    // (body-only / in-place signature edits -> 0 shifted `local_def_id`s across the entire crate!).
    // Otherwise emit unchanged files FIRST (in their existing `old_defs` order) and dirty files
    // LAST so repeated edits to active files never shift untouched files' `local_def_id`s or churn
    // `SymbolFST` / `global_impls`.
    let preserve_exact_slots = dirty_fids.iter().all(|&fid| {
        extracted_by_fid[fid]
            .as_ref()
            .is_some_and(|ex| ex.builder.defs.len() == old_defs_by_file[fid].len())
    });

    let emit_order: Vec<usize> = if preserve_exact_slots {
        // Group `old_defs` file-chunks in their existing appearance order so even after a prior
        // append-at-end patch, body-only edits stay 100% slot-identical!
        let mut seen_f = vec![false; n_files];
        let mut ord = Vec::with_capacity(n_files);
        for d in old_defs {
            let f = d.file_id as usize;
            if f < n_files && !seen_f[f] {
                seen_f[f] = true;
                ord.push(f);
            }
        }
        for (f, &seen) in seen_f.iter().enumerate() {
            if !seen {
                ord.push(f);
            }
        }
        ord
    } else {
        let mut seen_f = vec![false; n_files];
        let mut ord = Vec::with_capacity(n_files);
        for d in old_defs {
            let f = d.file_id as usize;
            if f < n_files && !is_dirty_fid[f] && !seen_f[f] {
                seen_f[f] = true;
                ord.push(f);
            }
        }
        for (f, &seen) in seen_f.iter().enumerate() {
            if !is_dirty_fid[f] && !seen {
                ord.push(f);
            }
        }
        for &f in &dirty_fids {
            ord.push(f);
        }
        ord
    };

    for fid in emit_order {
        if !is_dirty_fid[fid] {
            for &old_did in &old_defs_by_file[fid] {
                let od = &old_defs[old_did as usize];
                let new_did = patched.defs.len() as u32;
                old_to_new_def[old_did as usize] = new_did;

                let (name_off, sig_off) = if can_reuse_old_pools {
                    (od.name_off, od.sig_off)
                } else {
                    let noff = *old_name_remap
                        .entry(od.name_off)
                        .or_insert_with(|| patched.str_pool.intern(old_view.def_name(od)));
                    let soff = if od.sig_off == 0 {
                        0
                    } else {
                        *old_sig_remap.entry(od.sig_off).or_insert_with(|| {
                            let (ocfg, pcnt, sstr) = old_view.def_sig_meta(od);
                            patched.intern_sig(map_old_cfg(ocfg), pcnt, sstr)
                        })
                    };
                    (noff, soff)
                };
                if od.parent_def != u32::MAX {
                    deferred_parents.push((new_did as usize, od.parent_def));
                }
                patched.defs.push(DefRecord {
                    name_off,
                    parent_def: u32::MAX,
                    file_id: fid as u16,
                    kind_flags: od.kind_flags,
                    span_start: od.span_start,
                    span_len: od.span_len,
                    sig_off,
                    doc_ptr: od.doc_ptr,
                });
            }
        } else {
            let ex = extracted_by_fid[fid].as_ref().unwrap();
            let b = &ex.builder;
            let b_sp = b.str_pool.as_bytes();
            let mut b_cfg_map: Vec<u16> = Vec::with_capacity(b.cfgs.len());
            b_cfg_map.push(0);
            for &cfg_off in b.cfgs.iter().skip(1) {
                let expr = read_pool_str(b_sp, cfg_off);
                b_cfg_map.push(patched.intern_cfg(expr));
            }

            let base = patched.defs.len() as u32;
            dirty_def_bases[fid] = base;
            let old_file_parent_mod = old_files[fid].parent_mod_def;

            for d in &b.defs {
                let new_did = patched.defs.len();
                let name_off = patched.str_pool.intern(read_pool_str(b_sp, d.name_off));
                let sig_off = if d.sig_off == 0 {
                    0
                } else {
                    let (bcfg, pcnt, sstr) = read_sig_entry_meta(&b.sig_pool, d.sig_off);
                    let ncfg = b_cfg_map.get(bcfg as usize).copied().unwrap_or(0);
                    patched.intern_sig(ncfg, pcnt, sstr)
                };
                let parent_def = if d.parent_def == u32::MAX {
                    if old_file_parent_mod != u32::MAX {
                        deferred_parents.push((new_did, old_file_parent_mod));
                    }
                    u32::MAX
                } else {
                    base + d.parent_def
                };
                patched.defs.push(DefRecord {
                    name_off,
                    parent_def,
                    file_id: fid as u16,
                    kind_flags: d.kind_flags,
                    span_start: d.span_start,
                    span_len: d.span_len,
                    sig_off,
                    doc_ptr: d.doc_ptr,
                });
            }
            dirty_cfg_maps[fid] = b_cfg_map;
        }
    }

    // Apply verified outline-mod def_id remaps so child files & imports resolve cleanly.
    for (old_did, fid, new_local_did) in outline_remaps {
        old_to_new_def[old_did as usize] = dirty_def_bases[fid] + new_local_did;
    }

    // Pass 2: resolve all deferred `parent_def` pointers (abort to full rebuild if any dangling).
    for (new_idx, old_parent) in deferred_parents {
        let Some(&mapped) = old_to_new_def.get(old_parent as usize) else {
            return Ok(PatchShardOutcome::FallbackRebuild);
        };
        if mapped == u32::MAX {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        patched.defs[new_idx].parent_def = mapped;
    }

    // Prove whether every unchanged file's active symbols are 100% slot- and cfg-identical:
    // 1. `old_cfg_map` is identity on `0..old_cfg_count`.
    // 2. No dirty file has any outline `mod` (old or new, since `old_outlines == new_outlines`),
    //    so no unchanged file's `parent_mod_def`, ancestor chain, or `SiblingModRebinds` can change.
    // 3. Every unchanged def kept `old_to_new_def[did] == did`.
    let unchanged_defs_slot_identical = old_cfg_map
        .iter()
        .enumerate()
        .all(|(i, &m)| i == m as usize)
        && dirty_fids.iter().all(|&fid| !file_has_old_outline[fid])
        && old_defs.iter().enumerate().all(|(did, od)| {
            is_dirty_fid[od.file_id as usize] || old_to_new_def[did] == did as u32
        });

    // Emit `ShardFileEntry` table + compute updated `file_hashes` & `file_lens`.
    let mut new_file_hashes: Vec<[u8; 32]> = Vec::with_capacity(n_files);
    let mut new_file_lens: Vec<u64> = Vec::with_capacity(n_files);
    let mut total_lines = 0u64;
    for fid in 0..n_files {
        let of = &old_files[fid];
        let path_off = if can_reuse_old_pools {
            of.path_off
        } else {
            let path_str = spec.files[fid].to_string_lossy();
            patched.str_pool.intern(&path_str)
        };
        let mapped_parent_mod = if of.parent_mod_def == u32::MAX {
            u32::MAX
        } else {
            let Some(&m) = old_to_new_def.get(of.parent_mod_def as usize) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            if m == u32::MAX {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            m
        };
        let mapped_cfg = map_old_cfg((of.file_flags >> 16) as u16);
        let mapped_flags = (of.file_flags & 0xFFFF) | ((mapped_cfg as u32) << 16);

        if let Some(ex) = extracted_by_fid[fid].as_ref() {
            let nf = &ex.builder.files[0];
            total_lines += nf.line_count as u64;
            new_file_hashes.push(ex.file_hash);
            new_file_lens.push(ex.byte_len);
            patched.files.push(ShardFileEntry {
                path_off,
                byte_len: nf.byte_len,
                line_count: nf.line_count,
                fn_count: nf.fn_count,
                parent_mod_def: mapped_parent_mod,
                file_flags: mapped_flags,
            });
        } else {
            total_lines += of.line_count as u64;
            new_file_hashes.push(cached_file_hashes[fid]);
            new_file_lens.push(of.byte_len as u64);
            patched.files.push(ShardFileEntry {
                path_off,
                byte_len: of.byte_len,
                line_count: of.line_count,
                fn_count: of.fn_count,
                parent_mod_def: mapped_parent_mod,
                file_flags: mapped_flags,
            });
        }
    }

    // Emit `ImplRecord`s (unchanged remapped + dirty remapped).
    for &rec in old_impls {
        let old_local = rec.local_def_id() as usize;
        let Some(od) = old_defs.get(old_local) else {
            return Ok(PatchShardOutcome::FallbackRebuild);
        };
        if is_dirty_fid[od.file_id as usize] {
            continue;
        }
        let mapped_local = old_to_new_def[old_local];
        if mapped_local == u32::MAX {
            return Ok(PatchShardOutcome::FallbackRebuild);
        }
        let mapped_cfg = map_old_cfg(rec.cfg_id());
        patched.impls.push(ImplRecord {
            trait_key: rec.trait_key,
            self_ty_fp: rec.self_ty_fp,
            impl_def_id: ImplRecord::pack_impl_def_id(spec.crate_id, mapped_local, mapped_cfg),
        });
    }
    for &fid in &dirty_fids {
        let ex = extracted_by_fid[fid].as_ref().unwrap();
        let base = dirty_def_bases[fid];
        let b_cfg_map = &dirty_cfg_maps[fid];
        for &rec in &ex.builder.impls {
            let mapped_local = base + rec.local_def_id();
            let mapped_cfg = b_cfg_map.get(rec.cfg_id() as usize).copied().unwrap_or(0);
            patched.impls.push(ImplRecord {
                trait_key: rec.trait_key,
                self_ty_fp: rec.self_ty_fp,
                impl_def_id: ImplRecord::pack_impl_def_id(spec.crate_id, mapped_local, mapped_cfg),
            });
        }
    }
    crate::world::sort_impl_records(&mut patched.impls);
    patched.impls.dedup();

    // Emit `ImportEdge`s (unchanged remapped + dirty remapped).
    let dirty_parent_mods: FxHashSet<u32> = dirty_fids
        .iter()
        .map(|&fid| old_files[fid].parent_mod_def)
        .collect();
    for imp in old_imports {
        // An import belongs to a dirty file iff its `src_mod` is either:
        // 1. the `parent_mod_def` of a dirty file (top-level import of that dirty file), OR
        // 2. an INLINE `mod` (`!DEF_FLAG_OUTLINE_MOD`) defined inside a dirty file.
        // Crucially, an outline `mod child;` inside a dirty parent file (`lib.rs`/`mod.rs`) owns
        // top-level imports of `child.rs` (handled by condition 1 iff `child.rs` itself is dirty).
        let owned_by_dirty = dirty_parent_mods.contains(&imp.src_mod)
            || (imp.src_mod != u32::MAX
                && old_defs.get(imp.src_mod as usize).is_some_and(|d| {
                    (d.kind_flags & DEF_FLAG_OUTLINE_MOD) == 0 && is_dirty_fid[d.file_id as usize]
                }));
        if owned_by_dirty {
            continue;
        }
        let mapped_src_mod = if imp.src_mod == u32::MAX {
            u32::MAX
        } else {
            let Some(&m) = old_to_new_def.get(imp.src_mod as usize) else {
                return Ok(PatchShardOutcome::FallbackRebuild);
            };
            if m == u32::MAX {
                return Ok(PatchShardOutcome::FallbackRebuild);
            }
            m
        };
        let (path_off, alias_name) = if can_reuse_old_pools {
            (imp.path_off, imp.alias_name)
        } else {
            let poff = patched.str_pool.intern(old_view.import_path(imp));
            let aname = if imp.alias_name == 0 {
                0
            } else {
                patched.str_pool.intern(old_view.import_alias(imp))
            };
            (poff, aname)
        };
        let mapped_cfg = map_old_cfg(import_cfg_id(imp.flags_cfg));
        let flags_cfg = (imp.flags_cfg & !0xFFFF) | (mapped_cfg as u32);
        patched.imports.push(ImportEdge {
            src_mod: mapped_src_mod,
            path_off,
            alias_name,
            flags_cfg,
        });
    }
    for b in &untouched_root_import_builders {
        let b_sp = b.str_pool.as_bytes();
        let mut b_cfg_map: Vec<u16> = Vec::with_capacity(b.cfgs.len());
        b_cfg_map.push(0);
        for &cfg_off in b.cfgs.iter().skip(1) {
            b_cfg_map.push(patched.intern_cfg(read_pool_str(b_sp, cfg_off)));
        }
        for imp in &b.imports {
            if imp.src_mod != u32::MAX {
                continue;
            }
            let path_off = patched.str_pool.intern(read_pool_str(b_sp, imp.path_off));
            let alias_name = if imp.alias_name == 0 {
                0
            } else {
                patched.str_pool.intern(read_pool_str(b_sp, imp.alias_name))
            };
            let mapped_cfg = b_cfg_map
                .get(import_cfg_id(imp.flags_cfg) as usize)
                .copied()
                .unwrap_or(0);
            let flags_cfg = (imp.flags_cfg & !0xFFFF) | (mapped_cfg as u32);
            patched.imports.push(ImportEdge {
                src_mod: u32::MAX,
                path_off,
                alias_name,
                flags_cfg,
            });
        }
    }
    for &fid in &dirty_fids {
        let ex = extracted_by_fid[fid].as_ref().unwrap();
        let b = &ex.builder;
        let b_sp = b.str_pool.as_bytes();
        let base = dirty_def_bases[fid];
        let b_cfg_map = &dirty_cfg_maps[fid];
        let new_file_parent_mod = patched.files[fid].parent_mod_def;
        for imp in &b.imports {
            let mapped_src_mod = if imp.src_mod == u32::MAX {
                new_file_parent_mod
            } else {
                base + imp.src_mod
            };
            let path_off = patched.str_pool.intern(read_pool_str(b_sp, imp.path_off));
            let alias_name = if imp.alias_name == 0 {
                0
            } else {
                patched.str_pool.intern(read_pool_str(b_sp, imp.alias_name))
            };
            let mapped_cfg = b_cfg_map
                .get(import_cfg_id(imp.flags_cfg) as usize)
                .copied()
                .unwrap_or(0);
            let flags_cfg = (imp.flags_cfg & !0xFFFF) | (mapped_cfg as u32);
            patched.imports.push(ImportEdge {
                src_mod: mapped_src_mod,
                path_off,
                alias_name,
                flags_cfg,
            });
        }
    }

    // Collect per-file partial `WorkspaceCratePatch` from the dirty builders.
    let mut dirty_ws_files: Vec<DirtyWsFile> = Vec::with_capacity(dirty_fids.len());
    let mut extracted_file_sigs: Vec<(PathBuf, (u64, u64, u32))> =
        Vec::with_capacity(dirty_fids.len());
    for &fid in &dirty_fids {
        let mut ex = extracted_by_fid[fid].take().unwrap();
        extracted_file_sigs.push((spec.files[fid].clone(), ex.file_sig));
        let Some(mut ws) = ex.builder.ws_index.take() else {
            return Ok(PatchShardOutcome::FallbackRebuild);
        };
        let path = ws.file_paths.pop().unwrap_or_default();
        let byte_len = ws.file_byte_lens.pop().unwrap_or(0);
        let fn_count = ws.file_fn_counts.pop().unwrap_or(0);
        let ident_postings = ws
            .ident_postings
            .into_iter()
            .map(|(ih, _local_f, fn_idx, ctx)| (ih, fn_idx, ctx))
            .collect();
        dirty_ws_files.push(DirtyWsFile {
            local_file_idx: u16::try_from(fid).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("crate `{}` local file ID overflow", spec.name),
                )
            })?,
            path,
            byte_len,
            fn_count,
            fn_spans: ws.fn_spans,
            ident_postings,
        });
    }

    let root_dir_str = spec.root_dir.to_string_lossy().into_owned();
    let crate_blake3 = compute_ws_crate_blake3(
        spec,
        &root_dir_str,
        &macro_ctx.ws_macro_fingerprint,
        toolchain_fp,
        &new_file_hashes,
        &new_file_lens,
    );
    let hex = blake3::Hash::from(crate_blake3).to_hex();
    let final_path = ws_shards_dir.join(format!("{hex}.ridx"));
    let locks_dir = ws_shards_dir.join(".locks");

    let crate_name_off = if can_reuse_old_pools {
        old_view.header().crate_name_off
    } else {
        patched.str_pool.intern(&patched.crate_name)
    };
    patched.drop_dedup_maps();

    let num_files = patched.files.len() as u32;
    let num_defs = patched.defs.len() as u32;
    let num_impls = patched.impls.len() as u32;
    let num_imports = patched.imports.len() as u32;

    let _lock = CasFileLock::acquire(&locks_dir, hex.as_str())?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = ws_shards_dir.join(format!("{hex}.{}.{seq}.tmp", std::process::id()));
    let mut tmp_guard = TmpFileGuard::new(&tmp_path);
    let shard_bytes = stream_write_shard(&tmp_path, &patched, crate_blake3, crate_name_off)?;
    drop(patched);
    publish_cas_shard(&tmp_path, &final_path)?;
    tmp_guard.disarm();

    Ok(PatchShardOutcome::Patched(Box::new(BuiltShardMeta {
        crate_idx: spec.crate_id,
        crate_name: spec.name.clone(),
        shard_kind: spec.shard_kind,
        is_workspace: true,
        edition: spec.edition,
        root_dir_str,
        crate_blake3,
        shard_path: final_path,
        shard_bytes,
        cas_hit: false,
        num_files,
        num_lines: total_lines,
        num_defs,
        num_impls,
        num_imports,
        features: spec.features.clone(),
        deps: spec.deps.clone(),
        rev_deps: spec.rev_deps.clone(),
        ws_index: None,
        ws_index_patch: Some(WorkspaceCratePatch {
            num_crate_files: u16::try_from(n_files).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("crate `{}` file count overflow", spec.name),
                )
            })?,
            dirty_files: dirty_ws_files,
            unchanged_defs_slot_identical,
        }),
        file_hashes: new_file_hashes,
        extracted_file_sigs,
        exported_macro_files: Vec::new(),
        has_unlinked_existing_outline_mod: false,
        included_files: Vec::new(),
        missing_include_files: Vec::new(),
        out_dir_watch_dirs: Vec::new(),
        missing_out_dir_roots: Vec::new(),
        include_tracking_fresh: false,
    })))
}

/// Per-round reachability and macro-expansion counters (ephemeral per crate build; test-only).
#[cfg(test)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct MacroRoundStats {
    pub pending: usize,
    pub deferred: usize,
    pub newly_reachable_files: usize,
    pub newly_reachable_calls: usize,
    pub expanded: usize,
}

#[cfg(not(test))]
#[derive(Default)]
pub(crate) struct MacroRoundStats;

impl MacroRoundStats {
    #[inline(always)]
    fn with_pending(_pending: usize) -> Self {
        #[cfg(test)]
        {
            Self {
                pending: _pending,
                ..Default::default()
            }
        }
        #[cfg(not(test))]
        {
            Self
        }
    }
    #[inline(always)]
    fn add_deferred(&mut self) {
        #[cfg(test)]
        {
            self.deferred += 1;
        }
    }
    #[inline(always)]
    fn add_expanded(&mut self) {
        #[cfg(test)]
        {
            self.expanded += 1;
        }
    }
    #[inline(always)]
    fn add_newly_reachable_file(&mut self) {
        #[cfg(test)]
        {
            self.newly_reachable_files += 1;
        }
    }
    #[inline(always)]
    fn add_newly_reachable_calls(&mut self, _n: usize) {
        #[cfg(test)]
        {
            self.newly_reachable_calls += _n;
        }
    }
}

#[cfg(test)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct MacroExpandReport {
    pub rounds: Vec<MacroRoundStats>,
    pub final_unreachable_calls: usize,
}

#[cfg(not(test))]
#[derive(Default)]
pub(crate) struct MacroExpandReport;

impl MacroExpandReport {
    #[inline(always)]
    fn new() -> Self {
        #[cfg(test)]
        {
            Self::default()
        }
        #[cfg(not(test))]
        {
            Self
        }
    }
    #[inline(always)]
    fn push_round(&mut self, _round: MacroRoundStats) {
        #[cfg(test)]
        {
            self.rounds.push(_round);
        }
    }
    #[inline(always)]
    fn set_final_unreachable(&mut self, _n: usize) {
        #[cfg(test)]
        {
            self.final_unreachable_calls = _n;
        }
    }
}

const MAX_MACRO_ROUNDS: usize = 8;
const MAX_MACRO_EXPANSIONS_PER_CRATE: usize = 8192;
const MAX_INCLUDE_EXPANSIONS_PER_CRATE: usize = 512;

fn normalize_possibly_missing_path(path: &Path) -> PathBuf {
    let mut missing_tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            return normalize_path(path);
        };
        missing_tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return normalize_path(path);
        };
        if parent.as_os_str().is_empty() {
            return normalize_path(path);
        }
        cur = parent;
    }
    let mut out = canonicalize_clean(cur);
    for comp in missing_tail.into_iter().rev() {
        out.push(comp);
    }
    normalize_path(&out)
}

fn collect_out_dir_watch_state(
    target_dir: &Path,
    ws_root: &Path,
    pkg_name: &str,
    resolved_out_dir: Option<&Path>,
) -> (Vec<(PathBuf, DirSig)>, Vec<PathBuf>) {
    let mut candidate_roots: Vec<PathBuf> = Vec::with_capacity(9);
    let mut push_profile_roots = |td: &Path| {
        for sub in [
            td.join("debug").join("build"),
            td.join("rsym-check").join("debug").join("build"),
            td.join("release").join("build"),
        ] {
            let norm = normalize_possibly_missing_path(&sub);
            if !candidate_roots.contains(&norm) {
                candidate_roots.push(norm);
            }
        }
    };
    push_profile_roots(target_dir);
    let ws_target = ws_root.join("target");
    if normalize_possibly_missing_path(&ws_target) != normalize_possibly_missing_path(target_dir) {
        push_profile_roots(&ws_target);
    }
    if let Some(env_td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_td);
        let td = if p.is_absolute() { p } else { ws_root.join(p) };
        push_profile_roots(&td);
    }

    let mut watch_dirs: FxHashMap<PathBuf, (u64, u32)> = FxHashMap::default();
    let mut missing_roots: FxHashSet<PathBuf> = FxHashSet::default();
    let normalized_under = pkg_name.replace('-', "_");

    for root in candidate_roots {
        if let Some(sig) = crate::stat_dir_sig(&root) {
            watch_dirs.insert(root.clone(), sig);
            // Also watch matching per-package build directories inside `root`:
            // - Classic Cargo layout: `<build>/<pkg>-<hexhash>` (so creating `out/` inside an
            //   already-existing `<pkg>-<hash>` dir triggers invalidation).
            // - Cargo 1.100+ v2 layout: `<build>/<pkg>` AND its immediate `<hash>` subdirs
            //   (so creating `out/` or `run/` inside an already-existing `<hash>` dir invalidates).
            if let Ok(rd) = fs::read_dir(&root) {
                for entry in rd.flatten() {
                    let fname = entry.file_name();
                    let Some(name) = fname.to_str() else {
                        continue;
                    };
                    let is_classic = name.rsplit_once('-').is_some_and(|(pkg, hash)| {
                        pkg.replace('-', "_") == normalized_under
                            && hash.len() >= 8
                            && hash.bytes().all(|b| b.is_ascii_hexdigit())
                    });
                    let is_v2 = name.replace('-', "_") == normalized_under;
                    if is_classic {
                        let p = normalize_path(&canonicalize_clean(&entry.path()));
                        if let Some(psig) = crate::stat_dir_sig(&p) {
                            watch_dirs.insert(p, psig);
                        }
                    } else if is_v2 {
                        let pkg_p = normalize_path(&canonicalize_clean(&entry.path()));
                        if let Some(psig) = crate::stat_dir_sig(&pkg_p) {
                            watch_dirs.insert(pkg_p.clone(), psig);
                        }
                        if let Ok(sub_rd) = fs::read_dir(&pkg_p) {
                            for sub in sub_rd.flatten() {
                                let sp = normalize_path(&canonicalize_clean(&sub.path()));
                                if let Some(ssig) = crate::stat_dir_sig(&sp) {
                                    watch_dirs.insert(sp, ssig);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            missing_roots.insert(root);
        }
    }

    if let Some(env_od) = std::env::var_os("OUT_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_od);
        let norm_env_od = normalize_possibly_missing_path(&p);
        if let Some(sig) = crate::stat_dir_sig(&norm_env_od) {
            watch_dirs.insert(norm_env_od, sig);
        } else {
            missing_roots.insert(norm_env_od);
        }
    }

    if let Some(od) = resolved_out_dir {
        let norm_od = normalize_possibly_missing_path(od);
        if let Some(sig) = crate::stat_dir_sig(&norm_od) {
            watch_dirs.insert(norm_od.clone(), sig);
        } else {
            missing_roots.insert(norm_od.clone());
        }
        // Cargo 1.100+ v2 layout (`.../<pkg>/<hash>/out`): also watch `<hash>` and `<pkg>` ancestors.
        if let Some(hash_dir) = norm_od.parent() {
            if let Some(hsig) = crate::stat_dir_sig(hash_dir) {
                watch_dirs.insert(normalize_path(hash_dir), hsig);
            }
            if let Some(pkg_dir) = hash_dir.parent()
                && pkg_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.replace('-', "_") == normalized_under)
                && let Some(psig) = crate::stat_dir_sig(pkg_dir)
            {
                watch_dirs.insert(normalize_path(pkg_dir), psig);
            }
        }
    }

    let mut watch_vec: Vec<(PathBuf, (u64, u32))> = watch_dirs.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut watch_vec, |a, b| a.0.cmp(&b.0));
    let mut missing_vec: Vec<PathBuf> = missing_roots.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut missing_vec, |a, b| a.cmp(b));
    (watch_vec, missing_vec)
}

fn expand_crate_macros(
    builder: &mut CrateShardBuilder,
    spec: &DiscoveredCrate,
    macro_ctx: &MacroExpandContext,
) -> (MacroExpandReport, CrateIncludeTracking) {
    let calls = std::mem::take(&mut builder.pending_macro_calls);
    let proc_macros = std::mem::take(&mut builder.pending_proc_macros);
    let captured_defs = std::mem::take(&mut builder.captured_macro_defs);
    let mut report = MacroExpandReport::new();
    let mut tracking = CrateIncludeTracking::default();

    if calls.is_empty() && proc_macros.is_empty() {
        return (report, tracking);
    }

    let is_attached = |b: &CrateShardBuilder, fid: u16| -> bool {
        b.files
            .get(fid as usize)
            .is_some_and(|f| (f.file_flags & FILE_FLAG_UNATTACHED) == 0)
    };

    // Build ephemeral crate-local `MacroRegistry` from currently reachable files only,
    // temporarily deferring `macro_rules!` in not-yet-attached files so orphan files never
    // pollute macro definitions while macro-introduced submodules register immediately upon attachment.
    // CRITICAL CAS ISOLATION: External & sysroot crates MUST NOT inherit the current workspace's
    // `#[macro_export]` macros, otherwise global `~/.cache/rsym/shards/` gets polluted by workspace state!
    let mut reg = MacroRegistry::new();
    let mut deferred_defs_by_file: FxHashMap<u16, Vec<crate::extract::CapturedMacroDef>> =
        FxHashMap::default();
    let register_macro_def = |reg: &mut MacroRegistry, cm: crate::extract::CapturedMacroDef| {
        if let Some(def) =
            MacroDef::parse(cm.name, &cm.full_src, "crate".to_owned(), cm.is_exported)
        {
            reg.insert(def.with_source_file(cm.file_idx));
        }
    };
    for cm in captured_defs {
        if is_attached(builder, cm.file_idx) {
            register_macro_def(&mut reg, cm);
        } else {
            deferred_defs_by_file
                .entry(cm.file_idx)
                .or_default()
                .push(cm);
        }
    }
    let ws_exported_macros = spec.is_workspace.then(|| macro_ctx.exported_macros());
    // Propagate `use x as m;` macro re-export aliases into the crate-local `MacroRegistry`
    // (including chained aliases and cross-crate workspace `#[macro_export]` aliases such as
    // `use axum_core::__define_rejection as define_rejection;`).
    let propagate_macro_aliases =
        |reg: &mut MacroRegistry,
         b: &CrateShardBuilder,
         ws_fb: Option<&MacroRegistry>,
         newly_added: &mut FxHashSet<String>| {
            let pool = b.str_pool.as_bytes();
            for _ in 0..4 {
                let mut added = false;
                for imp in &b.imports {
                    if imp.alias_name == 0 {
                        continue;
                    }
                    let alias = rsym_store::read_pool_str(pool, imp.alias_name);
                    let path = rsym_store::read_pool_str(pool, imp.path_off);
                    let target = path.rsplit("::").next().unwrap_or(path);
                    if reg.insert_alias_with_fallback(alias.to_owned(), target, ws_fb) {
                        newly_added.insert(alias.to_owned());
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        };
    {
        let mut init_aliases = FxHashSet::default();
        propagate_macro_aliases(&mut reg, builder, ws_exported_macros, &mut init_aliases);
    }

    // Lazily discover `OUT_DIR` ONLY when a workspace crate actually encounters an `include!()`
    // referencing `OUT_DIR` or invokes an opt-in proc-macro dylib, keeping normal crates at
    // zero `target/` stat syscalls.
    let mut cached_out_dir: Option<Option<PathBuf>> = None;
    let mut resolve_out_dir = || -> Option<PathBuf> {
        if !spec.is_workspace {
            return None;
        }
        cached_out_dir
            .get_or_insert_with(|| {
                discover_out_dir_in(&macro_ctx.target_dir, &spec.name)
                    .or_else(|| discover_out_dir(&macro_ctx.ws_root, &spec.name))
            })
            .clone()
    };

    let mut cached_env_pairs: Option<Vec<(String, String)>> = None;
    let build_env_pairs = |out_dir_opt: Option<&Path>| -> Vec<(String, String)> {
        let mut env_pairs = Vec::new();
        if spec.is_workspace {
            env_pairs.push(("CARGO_PKG_NAME".to_owned(), spec.name.clone()));
            env_pairs.push((
                "CARGO_MANIFEST_DIR".to_owned(),
                spec.root_dir.to_string_lossy().into_owned(),
            ));
            if let Some(od) = out_dir_opt {
                env_pairs.push(("OUT_DIR".to_owned(), od.to_string_lossy().into_owned()));
            }
        }
        env_pairs
    };

    // Deduplicate `include!()` per `(effective_mod_def, normalized_path)` with chain cycle protection
    // so two distinct reachable modules may legitimately include the same file while cycles stop.
    let mut included_seen: FxHashSet<(u32, PathBuf)> = FxHashSet::default();
    let mut recorded_included_paths: FxHashSet<PathBuf> = FxHashSet::default();
    let mut missing_include_set: FxHashSet<PathBuf> = FxHashSet::default();
    let mut include_count = 0usize;
    let mut total_expanded = 0usize;
    let mut expanded_call_ids: FxHashSet<(u16, u32, u32, u32, u64, u64, u64)> =
        FxHashSet::default();
    let mut deferred_by_file: FxHashMap<u16, Vec<crate::extract::PendingMacroCall>> =
        FxHashMap::default();
    // Calls in already-attached files whose macro was not yet defined in the current round
    // (e.g. `cfg_client!` defined by `cfg_proto! { macro_rules! cfg_client { ... } }` in an
    // earlier round, or `macro_rules!` from a submodule attached later). Re-queued ONLY when
    // a matching macro name is newly registered so non-existent macros are never retried.
    let mut unresolved_by_name: FxHashMap<String, Vec<crate::extract::PendingMacroCall>> =
        FxHashMap::default();

    // 1. Expand item-level declarative `macro_rules!`, `include!()`, and function-like proc-macros
    //    ONLY from files reachable from crate root. Calls in currently-unattached files are
    //    temporarily deferred per file and re-queued ONLY when `link_module_files()` makes their
    //    file reachable (e.g. `cfg_if!` or `expose!()` declaring `mod api;`), while truly
    //    unreachable orphan files are never expanded and dropped at build end.
    let mut pending_calls = calls;
    for _round in 0..MAX_MACRO_ROUNDS {
        if pending_calls.is_empty() || total_expanded >= MAX_MACRO_EXPANSIONS_PER_CRATE {
            break;
        }
        let mut rstats = MacroRoundStats::with_pending(pending_calls.len());
        let mut attached_before: Vec<bool> = builder
            .files
            .iter()
            .map(|f| (f.file_flags & FILE_FLAG_UNATTACHED) == 0)
            .collect();

        for call in pending_calls {
            if total_expanded >= MAX_MACRO_EXPANSIONS_PER_CRATE {
                break;
            }
            if !is_attached(builder, call.file_idx) {
                rstats.add_deferred();
                deferred_by_file
                    .entry(call.file_idx)
                    .or_default()
                    .push(call);
                continue;
            }
            // Resolve the real owning module after `link_module_files()` so submodule files (`src/sub.rs`)
            // attach `include!()` and macro-generated items to `mod sub` instead of crate root!
            let effective_mod_def = if call.enclosing_mod_def != u32::MAX {
                call.enclosing_mod_def
            } else {
                builder
                    .files
                    .get(call.file_idx as usize)
                    .map_or(u32::MAX, |f| f.parent_mod_def)
            };
            let call_identity = (
                call.file_idx,
                effective_mod_def,
                call.span_start,
                call.span_len,
                hash64_str(&call.path),
                hash64_str(&call.args_src),
                hash64_str(&call.cfg_expr),
            );
            if expanded_call_ids.contains(&call_identity) {
                continue;
            }

            let short = call.path.rsplit("::").next().unwrap_or(&call.path);
            if matches!(call.path.as_str(), "automod::dir" | "::automod::dir") {
                expanded_call_ids.insert(call_identity);
                let decl_file = builder
                    .file_path(call.file_idx)
                    .or_else(|| spec.files.get(call.file_idx as usize).map(PathBuf::as_path))
                    .unwrap_or(spec.root_file.as_path());
                if let Some(expanded) =
                    expand_automod_dir(&call.args_src, decl_file, &spec.root_dir)
                {
                    rstats.add_expanded();
                    total_expanded += 1;
                    builder.extract_expanded_snippet(
                        call.file_idx,
                        effective_mod_def,
                        call.enclosing_scope.clone(),
                        call.span_start,
                        call.span_len,
                        &call.cfg_expr,
                        &expanded,
                    );
                }
                continue;
            }
            if short == "include" {
                expanded_call_ids.insert(call_identity);
                let decl_file = builder
                    .file_path(call.file_idx)
                    .or_else(|| spec.files.get(call.file_idx as usize).map(PathBuf::as_path))
                    .unwrap_or(spec.root_file.as_path());
                let refs_out_dir =
                    spec.is_workspace && include_arg_references_out_dir(&call.args_src);
                let out_dir_opt = if refs_out_dir {
                    let od = resolve_out_dir();
                    tracking.uses_out_dir = true;
                    if tracking.resolved_out_dir.is_none() {
                        tracking.resolved_out_dir = od.clone();
                    }
                    od
                } else {
                    None
                };
                let inc_res = analyze_include_arg(
                    &call.args_src,
                    decl_file,
                    &spec.root_dir,
                    out_dir_opt.as_deref(),
                );
                if spec.is_workspace && inc_res.references_out_dir {
                    tracking.uses_out_dir = true;
                }
                if let Some(inc_path) = inc_res.resolved {
                    let mut inc_buf = Vec::new();
                    if include_count < MAX_INCLUDE_EXPANSIONS_PER_CRATE
                        && !builder.include_chain_contains(call.file_idx, &inc_path)
                        && included_seen.insert((effective_mod_def, inc_path.clone()))
                    {
                        match read_file_with_verified_sig(&inc_path, &mut inc_buf) {
                            Ok(sig) => {
                                if spec.is_workspace {
                                    let canon_inc = normalize_path(&canonicalize_clean(&inc_path));
                                    if recorded_included_paths.insert(canon_inc.clone()) {
                                        tracking.included_entries.push((
                                            canon_inc,
                                            inc_buf.clone(),
                                            sig,
                                        ));
                                    }
                                }
                                if let Ok(inc_src) = std::str::from_utf8(&inc_buf) {
                                    include_count += 1;
                                    rstats.add_expanded();
                                    total_expanded += 1;
                                    builder.extract_included_file_from(
                                        call.file_idx,
                                        &inc_path,
                                        inc_src,
                                        effective_mod_def,
                                        &call.cfg_expr,
                                    );
                                }
                            }
                            Err(_) if spec.is_workspace => {
                                missing_include_set
                                    .insert(normalize_possibly_missing_path(&inc_path));
                            }
                            Err(_) => {}
                        }
                    }
                } else if spec.is_workspace {
                    for cand in inc_res.missing_candidates {
                        missing_include_set.insert(normalize_possibly_missing_path(&cand));
                    }
                }
                continue;
            }

            if let Some(expanded) = reg.expand_invocation_in_file(
                ws_exported_macros,
                Some(call.file_idx),
                &call.path,
                &call.args_src,
            ) {
                expanded_call_ids.insert(call_identity);
                rstats.add_expanded();
                total_expanded += 1;
                builder.extract_expanded_snippet(
                    call.file_idx,
                    effective_mod_def,
                    call.enclosing_scope.clone(),
                    call.span_start,
                    call.span_len,
                    &call.cfg_expr,
                    &expanded,
                );
                continue;
            }

            // L2 function-like proc-macro (only if dylib already exists in `target/`).
            let call_qual = call
                .path
                .contains("::")
                .then(|| call.path.split("::").next().unwrap_or(""));
            if spec.is_workspace
                && let Some(dylib) =
                    macro_ctx.find_proc_macro(call_qual, short, ProcMacroKind::Bang)
            {
                let env_pairs = if let Some(ref pairs) = cached_env_pairs {
                    pairs.as_slice()
                } else {
                    let od = resolve_out_dir();
                    cached_env_pairs
                        .insert(build_env_pairs(od.as_deref()))
                        .as_slice()
                };
                if let Some(expanded) = macro_ctx.expand_proc_macro(
                    dylib,
                    short,
                    ProcMacroKind::Bang,
                    &call.args_src,
                    None,
                    &spec.root_dir,
                    env_pairs,
                ) {
                    expanded_call_ids.insert(call_identity);
                    rstats.add_expanded();
                    total_expanded += 1;
                    builder.extract_expanded_snippet(
                        call.file_idx,
                        effective_mod_def,
                        call.enclosing_scope,
                        call.span_start,
                        call.span_len,
                        &call.cfg_expr,
                        &expanded,
                    );
                    continue;
                }
            }

            // Hold unexpanded calls indexed by macro short name so that if a later round
            // defines `macro_rules! <short>` (e.g. `cfg_proto! { macro_rules! cfg_client! }`)
            // or attaches a module defining it, we retry them once!
            unresolved_by_name
                .entry(short.to_owned())
                .or_default()
                .push(call);
        }
        builder.link_module_files();
        let mut next_calls = std::mem::take(&mut builder.pending_macro_calls);
        let mut newly_registered_names: FxHashSet<String> = FxHashSet::default();
        for cm in std::mem::take(&mut builder.captured_macro_defs) {
            if is_attached(builder, cm.file_idx) {
                newly_registered_names.insert(cm.name.clone());
                register_macro_def(&mut reg, cm);
            } else {
                deferred_defs_by_file
                    .entry(cm.file_idx)
                    .or_default()
                    .push(cm);
            }
        }

        // Re-queue deferred calls and register deferred `macro_rules!` ONLY for files that
        // transitioned from unattached -> attached in this round.
        attached_before.resize(builder.files.len(), false);
        for (fid_usize, f) in builder.files.iter().enumerate() {
            let now_attached = (f.file_flags & FILE_FLAG_UNATTACHED) == 0;
            if now_attached && !attached_before[fid_usize] {
                let fid = fid_usize as u16;
                rstats.add_newly_reachable_file();
                if let Some(defs) = deferred_defs_by_file.remove(&fid) {
                    for cm in defs {
                        newly_registered_names.insert(cm.name.clone());
                        register_macro_def(&mut reg, cm);
                    }
                }
                if let Some(calls_for_file) = deferred_by_file.remove(&fid) {
                    rstats.add_newly_reachable_calls(calls_for_file.len());
                    next_calls.extend(calls_for_file);
                }
            }
        }
        if !newly_registered_names.is_empty() {
            propagate_macro_aliases(
                &mut reg,
                builder,
                ws_exported_macros,
                &mut newly_registered_names,
            );
            for mname in &newly_registered_names {
                if let Some(waiting) = unresolved_by_name.remove(mname) {
                    next_calls.extend(waiting);
                }
            }
        }
        report.push_round(rstats);
        pending_calls = next_calls;
    }

    report.set_final_unreachable(deferred_by_file.values().map(Vec::len).sum());
    drop(unresolved_by_name);
    drop(deferred_by_file);
    drop(deferred_defs_by_file);

    // 2. Expand L2 custom derives & attribute proc-macros (opt-in workspace dylibs) PLUS
    //    pure-static zero-execution `#[pin_project]` attribute synthesis (safe for untrusted repos).
    let run_pm_dylibs = spec.is_workspace && !macro_ctx.pm_macros.is_empty();
    let pm_env_pairs: Vec<(String, String)> = if run_pm_dylibs && !proc_macros.is_empty() {
        if let Some(pairs) = cached_env_pairs.take() {
            pairs
        } else {
            let od = resolve_out_dir();
            build_env_pairs(od.as_deref())
        }
    } else {
        Vec::new()
    };
    for pm in proc_macros {
        let has_static_pin_project = pm.custom_attrs.iter().any(|(q, a, _)| {
            a == "pin_project" && q.as_deref().is_none_or(|qc| qc == "pin_project")
        });
        if !run_pm_dylibs && !has_static_pin_project {
            continue;
        }
        let pm_attached = builder
            .files
            .get(pm.file_idx as usize)
            .is_some_and(|f| (f.file_flags & FILE_FLAG_UNATTACHED) == 0);
        if !pm_attached {
            continue;
        }
        let effective_mod_def = if pm.enclosing_mod_def != u32::MAX {
            pm.enclosing_mod_def
        } else {
            builder
                .files
                .get(pm.file_idx as usize)
                .map_or(u32::MAX, |f| f.parent_mod_def)
        };
        if run_pm_dylibs {
            for derive_name in &pm.derives {
                if let Some(dylib) =
                    macro_ctx.find_proc_macro(None, derive_name, ProcMacroKind::CustomDerive)
                    && let Some(expanded) = macro_ctx.expand_proc_macro(
                        dylib,
                        derive_name,
                        ProcMacroKind::CustomDerive,
                        &pm.derive_item_src,
                        None,
                        &spec.root_dir,
                        &pm_env_pairs,
                    )
                {
                    builder.extract_expanded_snippet(
                        pm.file_idx,
                        effective_mod_def,
                        None,
                        pm.span_start,
                        pm.span_len,
                        &pm.cfg_expr,
                        &expanded,
                    );
                }
            }
        }
        for (qualifier, attr_name, attr_args) in &pm.custom_attrs {
            let mut expanded_by_dylib = false;
            if run_pm_dylibs
                && let Some(dylib) =
                    macro_ctx.find_proc_macro(qualifier.as_deref(), attr_name, ProcMacroKind::Attr)
                && let Some(expanded) = macro_ctx.expand_proc_macro(
                    dylib,
                    attr_name,
                    ProcMacroKind::Attr,
                    &pm.item_src,
                    attr_args.as_deref(),
                    &spec.root_dir,
                    &pm_env_pairs,
                )
            {
                builder.extract_expanded_snippet(
                    pm.file_idx,
                    effective_mod_def,
                    None,
                    pm.span_start,
                    pm.span_len,
                    &pm.cfg_expr,
                    &expanded,
                );
                expanded_by_dylib = true;
            }
            if !expanded_by_dylib
                && attr_name == "pin_project"
                && qualifier.as_deref().is_none_or(|q| q == "pin_project")
                && let Some(synth) =
                    rsym_mbe::synthesize_pin_project_attr_defs(attr_args.as_deref(), &pm.item_src)
            {
                let (pp_start, pp_len) = pm
                    .pin_project_attr_span
                    .unwrap_or((pm.span_start, pm.span_len));
                builder.extract_expanded_snippet(
                    pm.file_idx,
                    effective_mod_def,
                    None,
                    pp_start,
                    pp_len,
                    &pm.cfg_expr,
                    &synth,
                );
            }
        }
    }

    if spec.is_workspace {
        let mut missing_inc: Vec<PathBuf> = missing_include_set.into_iter().collect();
        rsym_store::sort_unstable_by_cmp(&mut missing_inc, |a, b| a.cmp(b));
        tracking.missing_include_files = missing_inc;
        rsym_store::sort_unstable_by_cmp(&mut tracking.included_entries, |a, b| a.0.cmp(&b.0));

        if tracking.uses_out_dir {
            let (watch_dirs, missing_roots) = collect_out_dir_watch_state(
                &macro_ctx.target_dir,
                &macro_ctx.ws_root,
                &spec.name,
                tracking.resolved_out_dir.as_deref(),
            );
            tracking.out_dir_watch_dirs = watch_dirs;
            tracking.missing_out_dir_roots = missing_roots;
        }
    }
    (report, tracking)
}

/// Safe, zero-execution static expander for `automod::dir!([pub] "rel/dir")`.
///
/// Strictly confined inside `crate_root_dir` via lexical path normalization (no `..` escape)
/// and emits `mod <stem>;` declarations for sibling `.rs` files (excluding `lib`/`main`/`mod`).
fn expand_automod_dir(args_src: &str, decl_file: &Path, crate_root_dir: &Path) -> Option<String> {
    let trimmed = args_src.trim();
    let inner = trimmed
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
        .or_else(|| trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')))
        .unwrap_or(trimmed)
        .trim();

    let first_quote = inner.find('"')?;
    let last_quote = inner.rfind('"')?;
    if last_quote <= first_quote {
        return None;
    }
    let vis_prefix = inner[..first_quote].trim();
    let vis = if vis_prefix.is_empty() {
        ""
    } else if vis_prefix.starts_with("pub") {
        vis_prefix
    } else {
        return None;
    };
    let rel_dir = &inner[first_quote + 1..last_quote];
    if rel_dir.is_empty() || rel_dir.contains('\\') {
        return None;
    }

    let norm_root = crate::extract::normalize_path(crate_root_dir);
    let target_dir = crate::extract::normalize_path(&norm_root.join(rel_dir));
    if !target_dir.starts_with(&norm_root) || !target_dir.is_dir() {
        return None;
    }

    let decl_dir = crate::extract::normalize_path(decl_file.parent().unwrap_or(crate_root_dir));
    let same_dir = target_dir == decl_dir;

    let mut stems: Vec<String> = Vec::new();
    for entry in fs::read_dir(&target_dir).ok()?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") || !path.is_file() {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if matches!(stem, "lib" | "main" | "mod") {
            continue;
        }
        let mut chars = stem.chars();
        let valid_ident = chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if valid_ident {
            stems.push(stem.to_owned());
        }
    }
    if stems.is_empty() {
        return None;
    }
    stems.sort();

    let mut out = String::new();
    for stem in stems {
        if !same_dir {
            let file_abs = target_dir.join(format!("{stem}.rs"));
            let rel_str = file_abs
                .strip_prefix(&decl_dir)
                .unwrap_or(&file_abs)
                .to_string_lossy()
                .replace('\\', "/");
            out.push_str(&format!("#[path = \"{rel_str}\"]\n"));
        }
        if !vis.is_empty() {
            out.push_str(vis);
            out.push(' ');
        }
        out.push_str("mod ");
        out.push_str(&stem);
        out.push_str(";\n");
    }
    Some(out)
}

pub(crate) fn init_crate_hasher_with_versions(
    spec: &DiscoveredCrate,
    format_version: u32,
    semantic_version: u32,
    toolchain_fp: &str,
) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&format_version.to_le_bytes());
    hasher.update(&semantic_version.to_le_bytes());
    hasher.update(&(toolchain_fp.len() as u32).to_le_bytes());
    hasher.update(toolchain_fp.as_bytes());
    hasher.update(&(spec.name.len() as u32).to_le_bytes());
    hasher.update(spec.name.as_bytes());
    hasher.update(&spec.shard_kind.to_le_bytes());
    hasher.update(&spec.edition.to_le_bytes());
    let root_rel = rel_path_key(&spec.root_dir, &spec.root_file);
    hasher.update(&(root_rel.len() as u32).to_le_bytes());
    hasher.update(root_rel.as_bytes());
    hasher
}

fn init_crate_hasher(spec: &DiscoveredCrate, toolchain_fp: &str) -> blake3::Hasher {
    init_crate_hasher_with_versions(spec, FORMAT_VERSION, SEMANTIC_VERSION, toolchain_fp)
}

fn update_file_hash(hasher: &mut blake3::Hasher, root_dir: &Path, file_path: &Path, bytes: &[u8]) {
    let rel = rel_path_key(root_dir, file_path);
    hasher.update(&(rel.len() as u32).to_le_bytes());
    hasher.update(rel.as_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn canonical_crate_root_key(root_dir: &Path) -> String {
    let canon = rsym_store::canonicalize_clean(root_dir);
    normalize_path(&canon).to_string_lossy().replace('\\', "/")
}

pub(crate) fn compute_crate_blake3(
    spec: &DiscoveredCrate,
    toolchain_fp: &str,
) -> io::Result<([u8; 32], Vec<crate::VerifiedFileSig>)> {
    let mut hasher = init_crate_hasher(spec, toolchain_fp);
    // Include canonicalized/normalized crate root path identity in the external CAS key so:
    // - Shared `~/.cargo/registry/...` and rustup `rustlib/...` paths stay 100% shared across
    //   all worktrees, while
    // - Identical copied path dependencies under different roots never collide and return
    //   file paths pointing into the wrong checkout!
    let root_key = canonical_crate_root_key(&spec.root_dir);
    hasher.update(b"ext-root-v1:");
    hasher.update(&(root_key.len() as u32).to_le_bytes());
    hasher.update(root_key.as_bytes());

    let mut buf = Vec::with_capacity(64 * 1024);
    let mut file_sigs = Vec::with_capacity(spec.files.len());
    for file_path in &spec.files {
        let sig = read_file_with_verified_sig(file_path, &mut buf)?;
        file_sigs.push((file_path.clone(), sig));
        update_file_hash(&mut hasher, &spec.root_dir, file_path, &buf);
    }
    Ok((*hasher.finalize().as_bytes(), file_sigs))
}

fn rel_path_key(root_dir: &Path, file_path: &Path) -> String {
    let rel = file_path.strip_prefix(root_dir).unwrap_or(file_path);
    rel.to_string_lossy().replace('\\', "/")
}

#[derive(Copy, Clone)]
struct CasHitSummary {
    shard_bytes: u64,
    num_files: u32,
    num_lines: u64,
    num_defs: u32,
    num_impls: u32,
    num_imports: u32,
}

fn try_open_cas_hit(path: &Path, expected_blake3: &[u8; 32]) -> Option<CasHitSummary> {
    if !path.is_file() {
        return None;
    }
    let shard = MmapShard::open(path).ok()?;
    let view = shard.view();
    let hdr = view.header();
    if &hdr.crate_blake3 != expected_blake3 {
        return None;
    }
    let num_lines: u64 = view.files().iter().map(|f| f.line_count as u64).sum();
    Some(CasHitSummary {
        shard_bytes: shard.len() as u64,
        num_files: hdr.num_files,
        num_lines,
        num_defs: hdr.num_defs,
        num_impls: hdr.num_impls,
        num_imports: hdr.num_imports,
    })
}

fn make_hit_meta(
    spec: &DiscoveredCrate,
    root_dir_str: String,
    crate_blake3: [u8; 32],
    shard_path: PathBuf,
    hit: CasHitSummary,
    extracted_file_sigs: Vec<(PathBuf, (u64, u64, u32))>,
) -> BuiltShardMeta {
    BuiltShardMeta {
        crate_idx: spec.crate_id,
        crate_name: spec.name.clone(),
        shard_kind: spec.shard_kind,
        is_workspace: spec.is_workspace,
        edition: spec.edition,
        root_dir_str,
        crate_blake3,
        shard_path,
        shard_bytes: hit.shard_bytes,
        cas_hit: true,
        num_files: hit.num_files,
        num_lines: hit.num_lines,
        num_defs: hit.num_defs,
        num_impls: hit.num_impls,
        num_imports: hit.num_imports,
        features: spec.features.clone(),
        deps: spec.deps.clone(),
        rev_deps: spec.rev_deps.clone(),
        ws_index: None,
        ws_index_patch: None,
        file_hashes: Vec::new(),
        extracted_file_sigs,
        exported_macro_files: Vec::new(),
        has_unlinked_existing_outline_mod: false,
        included_files: Vec::new(),
        missing_include_files: Vec::new(),
        out_dir_watch_dirs: Vec::new(),
        missing_out_dir_roots: Vec::new(),
        include_tracking_fresh: false,
    }
}

/// RAII temporary-file cleanup guard that removes `path` on drop unless explicitly disarmed
/// after atomic publication succeeds (prevents leaked `.tmp` files on write/checksum errors or panics).
pub(crate) struct TmpFileGuard<'a> {
    path: &'a Path,
    active: bool,
}

impl<'a> TmpFileGuard<'a> {
    #[inline]
    pub(crate) fn new(path: &'a Path) -> Self {
        Self { path, active: true }
    }

    #[inline]
    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TmpFileGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(self.path);
        }
    }
}

fn stream_write_shard(
    tmp_path: &Path,
    b: &CrateShardBuilder,
    crate_blake3: [u8; 32],
    crate_name_off: u32,
) -> io::Result<u64> {
    let files_bytes: &[u8] = bytemuck::cast_slice(&b.files);
    let defs_bytes: &[u8] = bytemuck::cast_slice(&b.defs);
    let impls_bytes: &[u8] = bytemuck::cast_slice(&b.impls);
    let imports_bytes: &[u8] = bytemuck::cast_slice(&b.imports);
    let cfgs_bytes: &[u8] = bytemuck::cast_slice(&b.cfgs);
    let sp_bytes: &[u8] = b.str_pool.as_bytes();
    let sig_bytes: &[u8] = &b.sig_pool;

    let mut off = std::mem::size_of::<ShardHeader>();
    off = align_up(off, 8);
    let files_off = off as u32;
    off += files_bytes.len();

    off = align_up(off, 8);
    let defs_off = off as u32;
    off += defs_bytes.len();

    off = align_up(off, 8);
    let impls_off = off as u32;
    off += impls_bytes.len();

    off = align_up(off, 8);
    let imports_off = off as u32;
    off += imports_bytes.len();

    off = align_up(off, 8);
    let cfgs_off = off as u32;
    off += cfgs_bytes.len();

    off = align_up(off, 8);
    let str_pool_off = off as u32;
    off += sp_bytes.len();

    off = align_up(off, 8);
    let sig_pool_off = off as u32;
    let _ = off + sig_bytes.len();

    let header = ShardHeader {
        magic: SHARD_MAGIC,
        version: FORMAT_VERSION,
        flags: b.shard_kind,
        crate_blake3,
        crate_name_off,
        num_files: b.files.len() as u32,
        num_defs: b.defs.len() as u32,
        num_impls: b.impls.len() as u32,
        num_imports: b.imports.len() as u32,
        num_cfgs: b.cfgs.len() as u32,
        files_off,
        files_len: files_bytes.len() as u32,
        defs_off,
        defs_len: defs_bytes.len() as u32,
        impls_off,
        impls_len: impls_bytes.len() as u32,
        imports_off,
        imports_len: imports_bytes.len() as u32,
        cfgs_off,
        cfgs_len: cfgs_bytes.len() as u32,
        str_pool_off,
        str_pool_len: sp_bytes.len() as u32,
        sig_pool_off,
        sig_pool_len: sig_bytes.len() as u32,
    };

    const ZEROS: [u8; 8] = [0u8; 8];
    let hdr_bytes = bytemuck::bytes_of(&header);
    let raw_sections: [&[u8]; 8] = [
        hdr_bytes,
        files_bytes,
        defs_bytes,
        impls_bytes,
        imports_bytes,
        cfgs_bytes,
        sp_bytes,
        sig_bytes,
    ];
    let mut chunks: Vec<&[u8]> = Vec::with_capacity(16);
    let mut pos = 0usize;
    for (idx, sec) in raw_sections.into_iter().enumerate() {
        if idx > 0 {
            let aligned = align_up(pos, 8);
            if aligned > pos {
                chunks.push(&ZEROS[..aligned - pos]);
                pos = aligned;
            }
        }
        if !sec.is_empty() {
            chunks.push(sec);
            pos += sec.len();
        }
    }
    debug_assert_eq!(pos, sig_pool_off as usize + sig_bytes.len());

    // Overlap sequential `blake3` hashing with zero-copy `write_vectored` when the shard is
    // large enough to justify spawning a helper thread (identical to `write_world_sections`).
    let (write_res, hash) = if pos >= 64 * 1024 {
        std::thread::scope(|s| {
            let chunks_ref = &chunks;
            let hash_handle = s.spawn(move || {
                let mut hasher = blake3::Hasher::new();
                for &c in chunks_ref {
                    hasher.update(c);
                }
                hasher.finalize()
            });
            let wres: io::Result<File> = (|| {
                let mut file = File::create(tmp_path)?;
                let mut slices: Vec<IoSlice<'_>> = chunks.iter().map(|c| IoSlice::new(c)).collect();
                write_all_vectored(&mut file, &mut slices)?;
                Ok(file)
            })();
            let h = hash_handle
                .join()
                .map_err(|_| io::Error::other("shard checksum worker panicked"));
            (wres, h)
        })
    } else {
        let mut hasher = blake3::Hasher::new();
        for &c in &chunks {
            hasher.update(c);
        }
        let h = Ok(hasher.finalize());
        let wres: io::Result<File> = (|| {
            let mut file = File::create(tmp_path)?;
            let mut slices: Vec<IoSlice<'_>> = chunks.iter().map(|c| IoSlice::new(c)).collect();
            write_all_vectored(&mut file, &mut slices)?;
            Ok(file)
        })();
        (wres, h)
    };

    let mut file = write_res?;
    let hash = hash?;
    file.write_all(hash.as_bytes())?;
    Ok((pos + 32) as u64)
}

pub(crate) fn write_all_vectored(file: &mut File, mut bufs: &mut [IoSlice<'_>]) -> io::Result<()> {
    while !bufs.is_empty() {
        let n = file.write_vectored(bufs)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "write_vectored returned 0 bytes",
            ));
        }
        IoSlice::advance_slices(&mut bufs, n);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_store::SHARD_KIND_EXTERNAL;

    #[test]
    fn file_has_inner_cfg_attr_ignores_comments_strings_and_nested_items() {
        let ed = Edition::Edition2024;
        assert!(!file_has_inner_cfg_attr(
            "/// Doc mentioning `#![cfg(unix)]`\n// #![cfg_attr(test, allow(dead_code))]\npub fn f() { let _ = \"#![cfg(windows)]\"; }\n",
            ed
        ));
        assert!(!file_has_inner_cfg_attr(
            "#![allow(dead_code)]\npub fn first_item() {}\nmod inner { #![cfg(unix)] }\n",
            ed
        ));
        assert!(file_has_inner_cfg_attr(
            "#!/usr/bin/env rust\n// comment\n#![allow(unused)]\n#![cfg(unix)]\npub fn f() {}\n",
            ed
        ));
        assert!(file_has_inner_cfg_attr(
            "/* block */ # ! [ cfg_attr(feature = \"x\", allow(dead_code)) ]\npub fn f() {}\n",
            ed
        ));
    }

    #[test]
    fn file_has_path_attr_ignores_comments_strings_and_locals() {
        let ed = Edition::Edition2024;
        assert!(!file_has_path_attr(
            "// #[path = \"a.rs\"]\npub fn f() { let path = \"x\"; let _ = \"#[path = \\\"b.rs\\\"]\"; }\n",
            ed
        ));
        assert!(file_has_path_attr(
            "#[path = \"custom.rs\"]\nmod foo;\n",
            ed
        ));
        assert!(file_has_path_attr(
            "#[cfg_attr(unix, path = \"unix.rs\")]\nmod os;\n",
            ed
        ));
    }

    #[test]
    fn expand_crate_macros_reports_deferred_newly_reachable_and_unreachable_counts() {
        let root_dir = PathBuf::from("/virtual/dep");
        let lib_rs = root_dir.join("src/lib.rs");
        let api_rs = root_dir.join("src/api.rs");
        let orphan_rs = root_dir.join("src/orphan.rs");

        let mut builder = CrateShardBuilder::new(
            0,
            "dep".to_owned(),
            false,
            SHARD_KIND_EXTERNAL,
            edition_from_u16(2021),
        );
        builder.extract_file(
            &lib_rs,
            "macro_rules! expose { () => { mod api; pub use api::*; } }\nexpose!();\n",
        );
        builder.extract_file(
            &api_rs,
            "pub const PLAIN: u32 = 1;\nmacro_rules! emit { () => { pub const VIA_MACRO: u32 = 2; } }\nemit!();\n",
        );
        builder.extract_file(
            &orphan_rs,
            "macro_rules! bad { () => { pub const ORPHAN: u32 = 9; } }\nbad!();\n",
        );
        builder.link_module_files();

        let spec = DiscoveredCrate {
            crate_id: 0,
            name: "dep".to_owned(),
            shard_kind: SHARD_KIND_EXTERNAL,
            is_workspace: false,
            edition: 2021,
            root_dir: root_dir.clone(),
            root_file: lib_rs.clone(),
            files: vec![lib_rs, api_rs, orphan_rs],
            features: Vec::new(),
            deps: Vec::new(),
            rev_deps: Vec::new(),
        };
        let macro_ctx = MacroExpandContext::empty(root_dir);
        let (report, _tracking) = expand_crate_macros(&mut builder, &spec, &macro_ctx);

        assert_eq!(report.rounds.len(), 2, "expected 2 rounds: {report:?}");
        // Round 0: 3 calls pending (expose!, emit!, bad!); 2 deferred (api, orphan);
        // 1 expanded (expose!); 1 newly reachable file (api.rs) with 1 call (emit!).
        assert_eq!(report.rounds[0].pending, 3);
        assert_eq!(report.rounds[0].deferred, 2);
        assert_eq!(report.rounds[0].expanded, 1);
        assert_eq!(report.rounds[0].newly_reachable_files, 1);
        assert_eq!(report.rounds[0].newly_reachable_calls, 1);
        // Round 1: 1 call pending (emit!), 0 deferred, 1 expanded, 0 newly reachable.
        assert_eq!(report.rounds[1].pending, 1);
        assert_eq!(report.rounds[1].deferred, 0);
        assert_eq!(report.rounds[1].expanded, 1);
        assert_eq!(report.rounds[1].newly_reachable_files, 0);
        // Orphan call remains unexpanded and is accounted as final_unreachable_calls == 1.
        assert_eq!(report.final_unreachable_calls, 1);
    }
}
