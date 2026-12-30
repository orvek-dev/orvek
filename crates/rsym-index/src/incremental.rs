//! Incremental `.rs`-only refresh, full locked indexing, and degraded-cache reuse.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rsym_cfg::CfgOptions;
use rsym_store::{
    CasFileLock, FORMAT_VERSION, MmapWorld, SEMANTIC_VERSION, SHARD_KIND_WORKSPACE, ShardHeader,
    atomic_replace_file, canonicalize_clean, mem, publish_world_atomic, resolve_world_data_path,
    world_file_sig,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config_state::{ConfigIntentSource, infer_config_source, save_workspace_config_state};
use crate::discovery::{
    CargoConfig, DiscoveredCrate, DiscoveredWorkspace, IndexCompleteness, IndexErrorCategory,
    WsCrateManifestSnapshot, discover_workspace_with_fallback, tag_error_with_category,
};
use crate::plan::{
    DirtyDetectStatResult, FileSig, IncrementalFallbackReason, IndexPlan, PlanCrateStats,
    capture_pre_extract_dir_state,
};
use crate::shard::{
    BuiltShardMeta, MacroExpandContext, WorkspaceShardPatchCtx, build_or_patch_workspace_shard,
    build_or_reuse_shard,
};
use crate::stamp::{
    collect_direct_path_dep_watch_files, current_toolchain_fingerprint, is_world_fresh_for_config,
    resolve_manifest_file, shard_file_valid, stat_dir_sig, stat_file_sig,
    world_required_shards_valid, world_stamp_path, write_world_stamp_from_plan,
    write_world_stamp_with_sigs,
};
use crate::world::{build_world_index_incremental, build_world_index_with_cfg};
use crate::{
    IndexOptions, IndexReport, VerifiedFileSig, active_rustc_cmd, canonical_manifest_dir,
    ensure_rsym_dir_markers, purge_allocator, rsym_root_dir_for, world_dir_for,
};

const DEGRADED_REUSE_TTL_MS: u64 = 5_000;

type ManifestSigEntry = (PathBuf, Option<(u64, u64, u32)>, Option<[u8; 32]>);
type DirSigEntry = (PathBuf, Option<(u64, u32)>, Option<[u8; 32]>);

#[derive(serde::Serialize, serde::Deserialize)]
struct DegradedCacheMeta {
    created_unix_ms: u64,
    format_version: u32,
    semantic_version: u32,
    manifest_path: PathBuf,
    include_std: bool,
    allow_proc_macros: bool,
    cargo_cfg: CargoConfig,
    toolchain_fp: String,
    manifest_sigs: Vec<ManifestSigEntry>,
    #[serde(default)]
    watched_dir_sigs: Vec<DirSigEntry>,
    #[serde(default)]
    ws_file_sigs: Vec<ManifestSigEntry>,
    crates_total: usize,
    ws_crates: usize,
    ext_crates: usize,
    sysroot_crates: usize,
    files: u64,
    lines: u64,
    defs: u64,
    impls: u64,
    imports: u64,
    world_bytes: u64,
    shards_bytes: u64,
    ws_root: PathBuf,
    degraded_reason: Option<String>,
    error_category: Option<IndexErrorCategory>,
    host_cfg_raw: Option<String>,
    ws_crate_features: Vec<(u16, Vec<String>)>,
    #[serde(default)]
    ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn degraded_cache_paths(world_path: &Path) -> (PathBuf, PathBuf) {
    let dir = world_dir_for(world_path);
    (
        dir.join("degraded.cache.json"),
        dir.join("degraded-shared.ridx"),
    )
}

fn file_blake3_bounded(path: &Path, max_bytes: u64) -> Option<[u8; 32]> {
    let md = fs::metadata(path).ok()?;
    if md.len() > max_bytes {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    Some(*blake3::hash(&bytes).as_bytes())
}

/// Deterministic digest of the structurally relevant entries inside `dir` (reusing the
/// fail-closed structural digest from `plan.rs`).
fn dir_rs_entries_digest(dir: &Path) -> Option<[u8; 32]> {
    crate::plan::dir_structural_entries_digest(dir)
}

fn sig_is_recent(sig: Option<(u64, u64, u32)>, now_ms: u64) -> bool {
    let Some((_, sec, nsec)) = sig else {
        return false;
    };
    let mtime_ms = sec
        .saturating_mul(1000)
        .saturating_add((nsec / 1_000_000) as u64);
    now_ms.abs_diff(mtime_ms) <= 2_500
}

/// Share an immutable snapshot file via OS hard link so concurrent `rsym-lsp` windows `mmap`
/// the exact same page-cache inode (zero duplicate clean PSS), falling back to `fs::copy` when
/// hard links are unsupported (e.g. cross-device paths or restricted filesystems).
#[cold]
fn hard_link_or_copy(src: &Path, dest: &Path) -> io::Result<()> {
    let _ = fs::remove_file(dest);
    if fs::hard_link(src, dest).is_ok() {
        return Ok(());
    }
    fs::copy(src, dest).map(|_| ())
}

#[cold]
fn try_reuse_recent_degraded_locked(
    opts: &IndexOptions,
    dest_world_path: &Path,
    t0: Instant,
) -> Option<IndexReport> {
    let (meta_path, shared_world_path) = degraded_cache_paths(&opts.world_path);
    let raw = fs::read(&meta_path).ok()?;
    let Ok(meta) = serde_json::from_slice::<DegradedCacheMeta>(&raw) else {
        clear_degraded_cache_locked(&opts.world_path);
        return None;
    };
    let invalidate = || {
        clear_degraded_cache_locked(&opts.world_path);
        None
    };
    if meta.format_version != FORMAT_VERSION
        || meta.semantic_version != SEMANTIC_VERSION
        || meta.include_std != opts.include_std
        || meta.allow_proc_macros != opts.allow_proc_macros
        || meta.cargo_cfg.normalized() != opts.cargo_cfg.normalized()
        || canonicalize_clean(&meta.manifest_path) != canonicalize_clean(&opts.manifest_path)
    {
        return invalidate();
    }
    let now = now_unix_ms();
    if now < meta.created_unix_ms
        || now.saturating_sub(meta.created_unix_ms) > DEGRADED_REUSE_TTL_MS
    {
        return invalidate();
    }
    if meta.toolchain_fp != current_toolchain_fingerprint(&opts.manifest_path) {
        return invalidate();
    }
    if meta.ws_crates > 0 && (meta.ws_file_sigs.is_empty() || meta.watched_dir_sigs.is_empty()) {
        return invalidate();
    }
    for (p, expected_sig, expected_hash) in &meta.manifest_sigs {
        if stat_file_sig(p) != *expected_sig {
            return invalidate();
        }
        if let Some(h) = expected_hash
            && file_blake3_bounded(p, 2 * 1024 * 1024).as_ref() != Some(h)
        {
            return invalidate();
        }
    }
    for (d, expected_sig, expected_digest) in &meta.watched_dir_sigs {
        if stat_dir_sig(d) != *expected_sig {
            return invalidate();
        }
        if let Some(dig) = expected_digest
            && dir_rs_entries_digest(d).as_ref() != Some(dig)
        {
            return invalidate();
        }
    }
    for (p, expected_sig, expected_hash) in &meta.ws_file_sigs {
        if stat_file_sig(p) != *expected_sig {
            return invalidate();
        }
        if let Some(h) = expected_hash
            && file_blake3_bounded(p, 2 * 1024 * 1024).as_ref() != Some(h)
        {
            return invalidate();
        }
    }
    if !shared_world_path.is_file() {
        return invalidate();
    }
    let Ok(shared_world) = MmapWorld::open(&shared_world_path) else {
        return invalidate();
    };
    if !world_required_shards_valid(&shared_world) {
        return invalidate();
    }
    drop(shared_world);
    if let Some(parent) = dest_world_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).ok()?;
    }
    if dest_world_path != shared_world_path {
        let tmp = dest_world_path.with_extension(format!("ridx.{}.reuse", std::process::id()));
        let src_data = resolve_world_data_path(&shared_world_path);
        hard_link_or_copy(&src_data, &tmp).ok()?;
        if publish_world_atomic(&tmp, dest_world_path).is_err() {
            let _ = fs::remove_file(&tmp);
            return None;
        }
    }
    let snap = mem::snapshot();
    Some(IndexReport {
        crates_total: meta.crates_total,
        ws_crates: meta.ws_crates,
        ext_crates: meta.ext_crates,
        sysroot_crates: meta.sysroot_crates,
        cas_hits: meta.crates_total,
        cas_misses: 0,
        files: meta.files,
        lines: meta.lines,
        defs: meta.defs,
        impls: meta.impls,
        imports: meta.imports,
        world_bytes: meta.world_bytes,
        shards_bytes: meta.shards_bytes,
        wall_ms: t0.elapsed().as_millis() as u64,
        mem_peak_phys_mb: snap.peak_phys_mb(),
        mem_maxrss_mb: snap.maxrss_mb(),
        ws_root: meta.ws_root,
        incremental: true,
        completeness: IndexCompleteness::WorkspaceOnly,
        degraded_reason: meta.degraded_reason,
        error_category: meta.error_category,
        effective_world_path: dest_world_path.to_path_buf(),
        host_cfg_raw: meta.host_cfg_raw,
        ws_crate_features: meta.ws_crate_features,
        ws_manifest_snapshot: meta.ws_manifest_snapshot,
        world_sig: None,
        verified_file_sigs: None,
    })
}

#[cold]
fn save_degraded_cache_locked(
    opts: &IndexOptions,
    discovered: &DiscoveredWorkspace,
    report: &IndexReport,
    toolchain_fp: &str,
) {
    let (meta_path, shared_world_path) = degraded_cache_paths(&opts.world_path);
    let tmp_world = shared_world_path.with_extension(format!("ridx.{}.tmp", std::process::id()));
    let src_data = resolve_world_data_path(&report.effective_world_path);
    if hard_link_or_copy(&src_data, &tmp_world).is_err() {
        let _ = fs::remove_file(&tmp_world);
        return;
    }
    if publish_world_atomic(&tmp_world, &shared_world_path).is_err() {
        let _ = fs::remove_file(&tmp_world);
        return;
    }
    let created_unix_ms = now_unix_ms();
    let mut manifest_set: FxHashSet<PathBuf> = FxHashSet::default();
    let mut dir_set: FxHashSet<PathBuf> = FxHashSet::default();
    let mut ws_file_set: FxHashSet<PathBuf> = FxHashSet::default();
    let manifest = resolve_manifest_file(&opts.manifest_path);
    manifest_set.insert(manifest);
    manifest_set.insert(discovered.workspace_root.join("Cargo.toml"));
    manifest_set.insert(discovered.workspace_root.join("Cargo.lock"));
    manifest_set.insert(discovered.workspace_root.join(".rsym.toml"));
    dir_set.insert(discovered.workspace_root.clone());
    for c in &discovered.crates {
        if c.is_workspace {
            manifest_set.insert(c.root_dir.join("Cargo.toml"));
            dir_set.insert(c.root_dir.clone());
            for sub in ["src", "tests", "examples", "benches"] {
                let sd = c.root_dir.join(sub);
                if sd.is_dir() {
                    dir_set.insert(sd);
                }
            }
            for f in &c.files {
                if let Some(p) = f.parent() {
                    dir_set.insert(p.to_path_buf());
                }
                ws_file_set.insert(f.clone());
            }
        }
    }
    collect_direct_path_dep_watch_files(discovered, &mut manifest_set, &mut dir_set);
    let mut manifests: Vec<PathBuf> = manifest_set.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut manifests, |a, b| a.cmp(b));
    let manifest_sigs: Vec<ManifestSigEntry> = manifests
        .into_iter()
        .map(|p| {
            let sig = stat_file_sig(&p);
            let hash = if sig.is_some() {
                file_blake3_bounded(&p, 2 * 1024 * 1024)
            } else {
                None
            };
            (p, sig, hash)
        })
        .collect();

    let mut dirs: Vec<PathBuf> = dir_set.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut dirs, |a, b| a.cmp(b));
    let watched_dir_sigs: Vec<DirSigEntry> = dirs
        .into_iter()
        .map(|d| {
            let sig = stat_dir_sig(&d);
            let digest = if sig.is_some() {
                dir_rs_entries_digest(&d)
            } else {
                None
            };
            (d, sig, digest)
        })
        .collect();

    let mut ws_files: Vec<PathBuf> = ws_file_set.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut ws_files, |a, b| a.cmp(b));
    let mut hashed_bytes = 0u64;
    let ws_file_sigs: Vec<ManifestSigEntry> = ws_files
        .into_iter()
        .map(|p| {
            let sig = stat_file_sig(&p);
            let hash = if let Some((len, _, _)) = sig {
                let should_hash = sig_is_recent(sig, created_unix_ms)
                    || (len <= 512 * 1024 && hashed_bytes < 8 * 1024 * 1024);
                if should_hash {
                    hashed_bytes = hashed_bytes.saturating_add(len);
                    file_blake3_bounded(&p, 2 * 1024 * 1024)
                } else {
                    None
                }
            } else {
                None
            };
            (p, sig, hash)
        })
        .collect();

    let meta = DegradedCacheMeta {
        created_unix_ms,
        format_version: FORMAT_VERSION,
        semantic_version: SEMANTIC_VERSION,
        manifest_path: opts.manifest_path.clone(),
        include_std: opts.include_std,
        allow_proc_macros: opts.allow_proc_macros,
        cargo_cfg: opts.cargo_cfg.normalized(),
        toolchain_fp: toolchain_fp.to_owned(),
        manifest_sigs,
        watched_dir_sigs,
        ws_file_sigs,
        crates_total: report.crates_total,
        ws_crates: report.ws_crates,
        ext_crates: report.ext_crates,
        sysroot_crates: report.sysroot_crates,
        files: report.files,
        lines: report.lines,
        defs: report.defs,
        impls: report.impls,
        imports: report.imports,
        world_bytes: report.world_bytes,
        shards_bytes: report.shards_bytes,
        ws_root: report.ws_root.clone(),
        degraded_reason: report.degraded_reason.clone(),
        error_category: report.error_category,
        host_cfg_raw: report.host_cfg_raw.clone(),
        ws_crate_features: report.ws_crate_features.clone(),
        ws_manifest_snapshot: report.ws_manifest_snapshot.clone(),
    };
    if let Ok(bytes) = serde_json::to_vec(&meta) {
        let tmp_meta = meta_path.with_extension(format!("json.{}.tmp", std::process::id()));
        if fs::write(&tmp_meta, bytes).is_ok() {
            let _ = atomic_replace_file(&tmp_meta, &meta_path);
        } else {
            let _ = fs::remove_file(&tmp_meta);
        }
    }
}

fn clear_degraded_cache_locked(world_path: &Path) {
    let (meta_path, shared_world_path) = degraded_cache_paths(world_path);
    let _ = fs::remove_file(meta_path);
    let _ = fs::remove_file(shared_world_path);
}

fn maybe_save_config_state(
    ws_root: &Path,
    world_path: &Path,
    explicit_source: Option<ConfigIntentSource>,
    cargo_cfg: &CargoConfig,
    include_std: bool,
) {
    let rsym_root = rsym_root_dir_for(world_path);
    if canonicalize_clean(&rsym_root) == canonicalize_clean(ws_root) {
        return;
    }
    let source = explicit_source
        .unwrap_or_else(|| infer_config_source(ws_root, &rsym_root, cargo_cfg, include_std));
    let _ = save_workspace_config_state(ws_root, &rsym_root, source, cargo_cfg, include_std);
}

pub(crate) fn refresh_workspace_incremental_impl(
    opts: &IndexOptions,
    offline_only: bool,
    degraded_world_path: Option<&Path>,
    allow_degraded_reuse: bool,
    config_source: Option<ConfigIntentSource>,
) -> io::Result<IndexReport> {
    let t0 = Instant::now();
    let world_dir = world_dir_for(&opts.world_path);
    fs::create_dir_all(&world_dir).map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!("index write error creating {}: {e}", world_dir.display()),
            ),
        )
    })?;
    ensure_rsym_dir_markers(&world_dir);
    let _writer_lock = CasFileLock::acquire(&world_dir, "index").map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!("index write error locking {}: {e}", world_dir.display()),
            ),
        )
    })?;

    // Anti-thundering-herd double-check under `index.lock`: if another process already
    // brought `world.ridx` up to date while we waited, every required shard referenced by
    // `world.ridx` is present and structurally valid, AND companion plan/world identity is
    // already consistent (`Compatible`), return immediately! Requiring `Compatible` ensures
    // that upgrading/invalidating `plan.bin` after an earlier incremental save (where
    // `plan.json` still references an older `world_sig`) never traps `check_world_identity`
    // in `PendingOrMissing`.
    if is_world_fresh_for_config(
        &opts.world_path,
        &opts.manifest_path,
        opts.include_std,
        opts.allow_proc_macros,
        &opts.cargo_cfg,
    ) && matches!(
        crate::check_world_identity(
            &opts.world_path,
            &opts.manifest_path,
            opts.include_std,
            opts.allow_proc_macros,
            &opts.cargo_cfg,
        ),
        crate::WorldIdentityCheck::Compatible { .. }
    ) && let Ok(world) = MmapWorld::open(&opts.world_path)
        && world.semantic_version() == SEMANTIC_VERSION
        && crate::compat::workspace_root_matches(&world, &opts.manifest_path, None).is_ok()
        && world_required_shards_valid(&world)
    {
        let h = world.header();
        let mut defs = 0u64;
        let mut impls = 0u64;
        let mut files = 0u64;
        let mut ext_crates = 0usize;
        let mut sysroot_crates = 0usize;
        for c in world.crates() {
            defs += c.num_defs as u64;
            impls += c.num_impls as u64;
            files += c.num_files as u64;
            match c.shard_kind {
                rsym_store::SHARD_KIND_EXTERNAL => ext_crates += 1,
                rsym_store::SHARD_KIND_SYSROOT => sysroot_crates += 1,
                _ => {}
            }
        }
        let ws_root = PathBuf::from(world.workspace_root());
        if config_source.is_some() {
            maybe_save_config_state(
                &ws_root,
                &opts.world_path,
                config_source,
                &opts.cargo_cfg,
                opts.include_std,
            );
        }
        let snap = mem::snapshot();
        return Ok(IndexReport {
            crates_total: h.num_crates as usize,
            ws_crates: h.num_ws_crates as usize,
            ext_crates,
            sysroot_crates,
            cas_hits: h.num_crates as usize,
            files,
            defs,
            impls,
            world_bytes: world.byte_len() as u64,
            wall_ms: t0.elapsed().as_millis() as u64,
            mem_peak_phys_mb: snap.peak_phys_mb(),
            mem_maxrss_mb: snap.maxrss_mb(),
            ws_root,
            incremental: true,
            completeness: IndexCompleteness::Full,
            effective_world_path: opts.world_path.clone(),
            ..Default::default()
        });
    }

    if let Some(mut report) = try_incremental_refresh_locked(opts, t0)? {
        if config_source.is_some() {
            maybe_save_config_state(
                &report.ws_root,
                &opts.world_path,
                config_source,
                &opts.cargo_cfg,
                opts.include_std,
            );
        }
        report.completeness = IndexCompleteness::Full;
        report.effective_world_path = opts.world_path.clone();
        return Ok(report);
    }

    if allow_degraded_reuse
        && let Some(deg_path) = degraded_world_path
        && let Some(reused) = try_reuse_recent_degraded_locked(opts, deg_path, t0)
    {
        return Ok(reused);
    }

    index_workspace_locked_impl(opts, offline_only, degraded_world_path, config_source)
}

#[cold]
fn maybe_log_incremental_fallback(reason: IncrementalFallbackReason) {
    if let Ok(v) = std::env::var("RSYM_LOG_FALLBACK")
        && matches!(v.trim(), "1" | "true" | "yes")
    {
        eprintln!(
            "rsym-index: incremental fallback reason={}",
            reason.as_str()
        );
    }
}

pub(crate) fn try_incremental_refresh_locked(
    opts: &IndexOptions,
    t0: Instant,
) -> io::Result<Option<IndexReport>> {
    try_incremental_refresh_locked_impl(opts, t0, false)
}

pub(crate) fn try_incremental_refresh_locked_impl(
    opts: &IndexOptions,
    t0: Instant,
    fast_lsp_mode: bool,
) -> io::Result<Option<IndexReport>> {
    match try_incremental_refresh_locked_with_reason(opts, t0, fast_lsp_mode)? {
        Ok(report) => Ok(Some(report)),
        Err(reason) => {
            maybe_log_incremental_fallback(reason);
            Ok(None)
        }
    }
}

fn collect_plan_verified_file_sigs(plan: &IndexPlan) -> Vec<VerifiedFileSig> {
    let ws_files_cap: usize = plan
        .crates
        .iter()
        .filter(|c| c.is_workspace)
        .map(|c| c.files.len() + c.included_files.len())
        .sum();
    let mut out = Vec::with_capacity(plan.manifest_sigs.len() + ws_files_cap);
    for (p, sig) in &plan.manifest_sigs {
        if let Some(s) = sig {
            out.push((p.clone(), *s));
        }
    }
    for c in &plan.crates {
        if c.is_workspace {
            for (f, len, sec, nsec) in &c.files {
                out.push((f.clone(), (*len, *sec, *nsec)));
            }
            for (f, sig) in &c.included_files {
                out.push((f.clone(), *sig));
            }
        }
    }
    out
}

fn collect_plan_ws_crate_features(plan: &IndexPlan) -> Vec<(u16, Vec<String>)> {
    plan.crates
        .iter()
        .filter(|c| c.is_workspace)
        .map(|c| (c.crate_id, c.features.clone()))
        .collect()
}

/// Lightweight existence + minimum-size check for immutable external/sysroot CAS shards on
/// `rsym-lsp`'s hot `.rs`-only `didSave` path (1 `stat` syscall instead of `open+fstat+read+close`
/// across 120+ immutable dependency shards). Any missing or truncated shard triggers full repair.
#[inline]
fn shard_file_stat_nonempty(path: &Path) -> bool {
    let min_len = (std::mem::size_of::<ShardHeader>() + 32) as u64;
    fs::metadata(path).is_ok_and(|md| md.is_file() && md.len() >= min_len)
}

pub(crate) fn try_incremental_refresh_locked_with_reason(
    opts: &IndexOptions,
    t0: Instant,
    fast_lsp_mode: bool,
) -> io::Result<Result<IndexReport, IncrementalFallbackReason>> {
    let Some(mut plan) = IndexPlan::load(&opts.world_path) else {
        return Ok(Err(IncrementalFallbackReason::MissingPlan));
    };
    let Ok(old_world) = MmapWorld::open(&opts.world_path) else {
        return Ok(Err(IncrementalFallbackReason::WorldOpenFailed));
    };
    if old_world.semantic_version() != SEMANTIC_VERSION {
        return Ok(Err(IncrementalFallbackReason::ConfigOrToolchainChanged));
    }
    let manifest_file = crate::stamp::resolve_manifest_file(&opts.manifest_path);
    if !manifest_file.is_file()
        || crate::compat::workspace_root_matches(&old_world, &manifest_file, None).is_err()
    {
        return Ok(Err(IncrementalFallbackReason::ManifestChanged));
    }
    let manifest_fname = manifest_file.file_name();
    let canon_manifest = crate::extract::normalize_path(&canonicalize_clean(&manifest_file));
    if !plan.manifest_sigs.iter().any(|(p, sig)| {
        sig.is_some()
            && p.file_name() == manifest_fname
            && crate::extract::normalize_path(&canonicalize_clean(p)) == canon_manifest
    }) {
        return Ok(Err(IncrementalFallbackReason::ManifestChanged));
    }
    if old_world.crates().len() != plan.crates.len() {
        return Ok(Err(IncrementalFallbackReason::CrateCountMismatch));
    }
    let toolchain_fp = current_toolchain_fingerprint(&manifest_file);
    let old_shards_dir = PathBuf::from(old_world.shards_dir());
    let ws_shards_dir = world_dir_for(&opts.world_path).join("shards");
    let same_shards_dir = opts.shards_dir == old_shards_dir;
    let old_crates_slice = old_world.crates();

    // On `rsym-lsp`'s hot `.rs`-only `didSave` path, overlap BOTH external/sysroot shard `stat()`
    // checks AND workspace shard header checks with `detect_dirty_crates_stat_only_with_reason`.
    let (dirty_res, fast_missing_ext, fast_missing_ws) = if fast_lsp_mode && same_shards_dir {
        let opts_shards_ref = &opts.shards_dir;
        let ws_shards_ref = &ws_shards_dir;
        let old_shards_ref = &old_shards_dir;
        std::thread::scope(|s| {
            let mid = old_crates_slice.len() / 2;
            let check_chunk = move |start: usize, chunk: &[rsym_store::WorldCrateEntry]| {
                let mut miss_ext = Vec::new();
                let mut miss_ws = Vec::new();
                for (off, wc) in chunk.iter().enumerate() {
                    let cid_usize = start + off;
                    let hex = blake3::Hash::from(wc.crate_blake3).to_hex();
                    let fname = format!("{hex}.ridx");
                    if wc.shard_kind == SHARD_KIND_WORKSPACE {
                        let ws_ok = shard_file_valid(&ws_shards_ref.join(&fname), &wc.crate_blake3)
                            || shard_file_valid(&old_shards_ref.join(&fname), &wc.crate_blake3);
                        if !ws_ok {
                            miss_ws.push(cid_usize as u16);
                        }
                    } else if !shard_file_stat_nonempty(&opts_shards_ref.join(&fname)) {
                        miss_ext.push(cid_usize as u16);
                    }
                }
                (miss_ext, miss_ws)
            };
            let (left, right) = old_crates_slice.split_at(mid);
            let h1 = s.spawn(move || check_chunk(0, left));
            let h2 = s.spawn(move || check_chunk(mid, right));
            let d = plan.detect_dirty_crates_stat_only_with_reason(
                &opts.world_path,
                opts.include_std,
                opts.allow_proc_macros,
                &opts.cargo_cfg,
                &toolchain_fp,
            );
            let r1 = h1.join();
            let r2 = h2.join();
            let (mut miss_ext, mut miss_ws) =
                r1.map_err(|_| io::Error::other("shard verification worker panicked"))?;
            let (me2, mw2) =
                r2.map_err(|_| io::Error::other("shard verification worker panicked"))?;
            miss_ext.extend(me2);
            miss_ws.extend(mw2);
            io::Result::Ok((d, miss_ext, miss_ws))
        })?
    } else {
        (
            plan.detect_dirty_crates_stat_only_with_reason(
                &opts.world_path,
                opts.include_std,
                opts.allow_proc_macros,
                &opts.cargo_cfg,
                &toolchain_fp,
            ),
            Vec::new(),
            Vec::new(),
        )
    };
    let DirtyDetectStatResult {
        dirty_cids,
        updated_sigs,
        updated_dir_sigs,
    } = match dirty_res {
        Ok(r) => r,
        Err(reason) => return Ok(Err(reason)),
    };

    // Verify both workspace and non-workspace CAS shards for all untouched crates before
    // publishing so missing/corrupt shards are repaired cleanly without a full Cargo rebuild,
    // while switching `--cache-dir` from an intact A to an empty B preserves A safely.
    let mut dirty_cids = dirty_cids;
    let mut dirty_set: FxHashSet<u16> = dirty_cids.iter().copied().collect();
    let shard_valid_in = |dir: &Path, blake3_bytes: &[u8; 32]| -> bool {
        let hex = blake3::Hash::from(*blake3_bytes).to_hex();
        shard_file_valid(&dir.join(format!("{hex}.ridx")), blake3_bytes)
    };

    let mut missing_in_opts: Vec<u16> = Vec::new();
    let mut missing_in_old: Vec<u16> = Vec::new();
    if fast_lsp_mode && same_shards_dir {
        // Both external/sysroot and workspace shards were already verified in parallel with
        // `detect_dirty_crates`; fold in any missing untouched workspace shards here.
        missing_in_opts.extend_from_slice(&fast_missing_ext);
        missing_in_old.extend_from_slice(&fast_missing_ext);
        for cid in fast_missing_ws {
            if dirty_set.insert(cid) {
                dirty_cids.push(cid);
            }
        }
    } else if old_crates_slice.len() >= 32 {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);
        let chunk_sz = old_crates_slice.len().div_ceil(n_workers);
        let dirty_set_ref = &dirty_set;
        let ws_dir_ref = &ws_shards_dir;
        let opts_dir_ref = &opts.shards_dir;
        let old_dir_ref = &old_shards_dir;
        let per_chunk: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)> = std::thread::scope(|s| {
            let handles: Vec<_> = old_crates_slice
                .chunks(chunk_sz)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    let base = chunk_idx * chunk_sz;
                    s.spawn(move || {
                        let mut extra_dirty = Vec::new();
                        let mut m_opts = Vec::new();
                        let mut m_old = Vec::new();
                        for (off, wc) in chunk.iter().enumerate() {
                            let cid = (base + off) as u16;
                            if dirty_set_ref.contains(&cid) {
                                continue;
                            }
                            let hex = blake3::Hash::from(wc.crate_blake3).to_hex();
                            let fname = format!("{hex}.ridx");
                            if wc.shard_kind == SHARD_KIND_WORKSPACE {
                                let ws_ok =
                                    shard_file_valid(&ws_dir_ref.join(&fname), &wc.crate_blake3)
                                        || shard_file_valid(
                                            &old_dir_ref.join(&fname),
                                            &wc.crate_blake3,
                                        );
                                if !ws_ok {
                                    extra_dirty.push(cid);
                                }
                                continue;
                            }
                            if same_shards_dir {
                                if !shard_file_valid(&opts_dir_ref.join(&fname), &wc.crate_blake3) {
                                    m_opts.push(cid);
                                    m_old.push(cid);
                                }
                            } else {
                                if !shard_file_valid(&opts_dir_ref.join(&fname), &wc.crate_blake3) {
                                    m_opts.push(cid);
                                }
                                if !shard_file_valid(&old_dir_ref.join(&fname), &wc.crate_blake3) {
                                    m_old.push(cid);
                                }
                            }
                        }
                        (extra_dirty, m_opts, m_old)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            let mut first_err: Option<io::Error> = None;
            for h in handles {
                match h.join() {
                    Ok(chunk) => out.push(chunk),
                    Err(_) if first_err.is_none() => {
                        first_err = Some(io::Error::other("shard verification worker panicked"));
                    }
                    Err(_) => {}
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(out),
            }
        })?;
        for (ed, mo, ml) in per_chunk {
            for cid in ed {
                dirty_set.insert(cid);
                dirty_cids.push(cid);
            }
            missing_in_opts.extend(mo);
            missing_in_old.extend(ml);
        }
    } else {
        for (cid_usize, wc) in old_crates_slice.iter().enumerate() {
            let cid = cid_usize as u16;
            if dirty_set.contains(&cid) {
                continue;
            }
            if wc.shard_kind == SHARD_KIND_WORKSPACE {
                let ws_ok = shard_valid_in(&ws_shards_dir, &wc.crate_blake3)
                    || shard_valid_in(&old_shards_dir, &wc.crate_blake3);
                if !ws_ok {
                    dirty_set.insert(cid);
                    dirty_cids.push(cid);
                }
                continue;
            }
            if same_shards_dir {
                if !shard_valid_in(&opts.shards_dir, &wc.crate_blake3) {
                    missing_in_opts.push(cid);
                    missing_in_old.push(cid);
                }
            } else {
                if !shard_valid_in(&opts.shards_dir, &wc.crate_blake3) {
                    missing_in_opts.push(cid);
                }
                if !shard_valid_in(&old_shards_dir, &wc.crate_blake3) {
                    missing_in_old.push(cid);
                }
            }
        }
    }

    if dirty_cids.is_empty() && missing_in_old.is_empty() {
        // Everything matches plan and all referenced shards exist; persist any verified
        // directory mtime updates (e.g. non-structural temp-file churn) and refresh stamp.
        if !updated_dir_sigs.is_empty() {
            for (d, sig) in &mut plan.watched_dir_sigs {
                if let Some(&new_sig) = updated_dir_sigs.get(d) {
                    *sig = new_sig;
                }
            }
            let _ = write_world_stamp_from_plan(&opts.world_path, &plan);
            let _ = plan.save_incremental(&opts.world_path);
        } else if !fast_lsp_mode || !world_stamp_path(&opts.world_path).is_file() {
            let _ = write_world_stamp_from_plan(&opts.world_path, &plan);
        }
        let mut files = 0u64;
        let mut defs = 0u64;
        let mut impls = 0u64;
        for c in old_world.crates() {
            files += c.num_files as u64;
            defs += c.num_defs as u64;
            impls += c.num_impls as u64;
        }
        let ws_crate_features = collect_plan_ws_crate_features(&plan);
        let verified_file_sigs = Some(collect_plan_verified_file_sigs(&plan));
        let snap = mem::snapshot();
        return Ok(Ok(IndexReport {
            crates_total: plan.crates.len(),
            ws_crates: plan.num_ws_crates,
            ext_crates: plan.num_ext_crates,
            sysroot_crates: plan.num_sysroot_crates,
            cas_hits: plan.crates.len(),
            files,
            defs,
            impls,
            world_bytes: old_world.byte_len() as u64,
            wall_ms: t0.elapsed().as_millis() as u64,
            mem_peak_phys_mb: snap.peak_phys_mb(),
            mem_maxrss_mb: snap.maxrss_mb(),
            ws_root: plan.workspace_root.clone(),
            incremental: true,
            completeness: IndexCompleteness::Full,
            effective_world_path: opts.world_path.clone(),
            host_cfg_raw: plan.host_cfg_raw.clone(),
            ws_crate_features,
            ws_manifest_snapshot: plan.ws_manifest_snapshot.clone(),
            world_sig: Some(plan.world_sig),
            verified_file_sigs,
            ..Default::default()
        }));
    }

    fs::create_dir_all(&ws_shards_dir)?;

    let (effective_shards_dir, repair_non_ws_cids): (PathBuf, Vec<u16>) =
        if missing_in_opts.is_empty() {
            fs::create_dir_all(&opts.shards_dir)?;
            (opts.shards_dir.clone(), Vec::new())
        } else if missing_in_old.is_empty() {
            // All untouched non-workspace shards are verified present in `old_world.shards_dir()`,
            // and all dirty crates are workspace crates (stored under `<world_dir>/shards/`).
            // Preserve the verified shard root with zero copies and zero full rebuilds.
            (old_shards_dir.clone(), Vec::new())
        } else {
            // Some untouched non-workspace shards are missing from BOTH `opts.shards_dir` and
            // `old_shards_dir`: boundedly repair ONLY the missing non-workspace shards into
            // `opts.shards_dir` using `plan`.
            fs::create_dir_all(&opts.shards_dir)?;
            (opts.shards_dir.clone(), missing_in_opts)
        };

    let macro_ctx = plan.to_macro_ctx(opts.allow_proc_macros);
    let dirty_file_paths: FxHashSet<PathBuf> = updated_sigs.keys().cloned().collect();
    let max_threads = if opts.threads > 0 {
        opts.threads.clamp(1, 8)
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
    };

    struct DirtyCrateSpec<'a> {
        spec: DiscoveredCrate,
        old_shard_path: Option<PathBuf>,
        file_hashes: &'a [[u8; 32]],
        has_include_tracking: bool,
        dirty_file_count: usize,
        dirty_bytes: u64,
    }

    let mut dirty_specs: Vec<DirtyCrateSpec<'_>> = Vec::with_capacity(dirty_cids.len());
    for &cid in &dirty_cids {
        let Some(pc) = plan.crates.get(cid as usize) else {
            return Ok(Err(IncrementalFallbackReason::CrateCountMismatch));
        };
        let spec = plan.to_discovered_crate(pc);
        let old_shard_path = old_world.shard_path_for(cid);
        let mut dirty_file_count = 0usize;
        let mut dirty_bytes = 0u64;
        for p in &spec.files {
            if let Some(&(len, _, _)) = updated_sigs.get(p) {
                dirty_file_count += 1;
                dirty_bytes += len;
            }
        }
        dirty_specs.push(DirtyCrateSpec {
            spec,
            old_shard_path,
            file_hashes: &pc.file_hashes,
            has_include_tracking: pc.has_include_tracking(),
            dirty_file_count,
            dirty_bytes,
        });
    }

    let patch_ctx = WorkspaceShardPatchCtx {
        old_world: &old_world,
        dirty_file_paths: &dirty_file_paths,
        shards_dir: &effective_shards_dir,
        ws_shards_dir: &ws_shards_dir,
        macro_ctx: &macro_ctx,
        toolchain_fp: &toolchain_fp,
    };

    let mut dirty_built: Vec<BuiltShardMeta> =
        Vec::with_capacity(dirty_specs.len() + repair_non_ws_cids.len());

    if dirty_specs.len() <= 1 {
        for item in dirty_specs {
            let Some(meta) = build_or_patch_workspace_shard(
                &item.spec,
                item.old_shard_path.as_deref(),
                item.file_hashes,
                item.has_include_tracking,
                patch_ctx,
                max_threads,
            )?
            else {
                macro_ctx.shutdown();
                return Ok(Err(IncrementalFallbackReason::ShardPatchAborted));
            };
            dirty_built.push(meta);
        }
    } else {
        // Strictly cap total concurrent worker threads across all dirty crates to `max_threads`
        // (never oversubscribing nested `std::thread::scope`s inside `rsym-lsp`, which would
        // multiply mimalloc arena reservations and idle physical footprint) while prioritizing
        // the largest dirty crates first (`dirty_bytes` DESC). Tiny dirty crates (<= 48 KiB)
        // run inline on the calling thread instead of burning an OS thread slot.
        dirty_specs.sort_unstable_by(|a, b| {
            b.dirty_bytes
                .cmp(&a.dirty_bytes)
                .then_with(|| b.dirty_file_count.cmp(&a.dirty_file_count))
        });
        let mut parallel_specs = Vec::with_capacity(dirty_specs.len());
        let mut inline_specs = Vec::new();
        for item in dirty_specs {
            if !parallel_specs.is_empty() && item.dirty_bytes <= 48 * 1024 {
                inline_specs.push(item);
            } else {
                parallel_specs.push(item);
            }
        }
        let max_useful_threads = |item: &DirtyCrateSpec<'_>| -> usize {
            let by_bytes = (item.dirty_bytes / (64 * 1024)).max(1) as usize;
            item.dirty_file_count.min(by_bytes).max(1)
        };
        let total_multi_bytes: u64 = parallel_specs
            .iter()
            .filter(|d| max_useful_threads(d) > 1)
            .map(|d| d.dirty_bytes.max(1))
            .sum();
        let extra_budget = max_threads.saturating_sub(parallel_specs.len());
        let mut crate_budgets: Vec<usize> = vec![1; parallel_specs.len()];
        let mut extra_left = extra_budget;
        if extra_left > 0 && total_multi_bytes > 0 {
            for (idx, item) in parallel_specs.iter().enumerate() {
                let useful = max_useful_threads(item);
                if useful <= 1 || extra_left == 0 {
                    continue;
                }
                let share =
                    ((extra_budget as u64 * item.dirty_bytes.max(1)) / total_multi_bytes) as usize;
                let give = share.min(extra_left).min(useful.saturating_sub(1));
                crate_budgets[idx] += give;
                extra_left -= give;
            }
            while extra_left > 0 {
                let mut gave_any = false;
                for (idx, item) in parallel_specs.iter().enumerate() {
                    if extra_left == 0 {
                        break;
                    }
                    if crate_budgets[idx] < max_useful_threads(item) {
                        crate_budgets[idx] += 1;
                        extra_left -= 1;
                        gave_any = true;
                    }
                }
                if !gave_any {
                    break;
                }
            }
        }
        let mut pairs = parallel_specs.into_iter().zip(crate_budgets);
        let first = pairs.next();
        let built_results: Vec<io::Result<Option<BuiltShardMeta>>> = std::thread::scope(|s| {
            let handles: Vec<_> = pairs
                .map(|(item, threads_for_crate)| {
                    s.spawn(move || {
                        let r = build_or_patch_workspace_shard(
                            &item.spec,
                            item.old_shard_path.as_deref(),
                            item.file_hashes,
                            item.has_include_tracking,
                            patch_ctx,
                            threads_for_crate,
                        );
                        rsym_parser::release_thread_scratch();
                        rsym_store::mimalloc_collect();
                        r
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len() + 1 + inline_specs.len());
            if let Some((item, threads_for_crate)) = first {
                let r = build_or_patch_workspace_shard(
                    &item.spec,
                    item.old_shard_path.as_deref(),
                    item.file_hashes,
                    item.has_include_tracking,
                    patch_ctx,
                    threads_for_crate,
                );
                rsym_parser::release_thread_scratch();
                out.push(r);
            }
            for item in inline_specs {
                let r = build_or_patch_workspace_shard(
                    &item.spec,
                    item.old_shard_path.as_deref(),
                    item.file_hashes,
                    item.has_include_tracking,
                    patch_ctx,
                    1,
                );
                out.push(r);
            }
            rsym_parser::release_thread_scratch();
            for h in handles {
                out.push(
                    h.join()
                        .unwrap_or_else(|_| Err(io::Error::other("dirty shard worker panicked"))),
                );
            }
            out
        });
        for res in built_results {
            let Some(meta) = res? else {
                macro_ctx.shutdown();
                return Ok(Err(IncrementalFallbackReason::ShardPatchAborted));
            };
            dirty_built.push(meta);
        }
    }
    if !repair_non_ws_cids.is_empty() {
        let empty_files: FxHashSet<PathBuf> = FxHashSet::default();
        let empty_dirs: FxHashSet<PathBuf> = FxHashSet::default();
        for &cid in &repair_non_ws_cids {
            let Some(pc) = plan.crates.get(cid as usize) else {
                macro_ctx.shutdown();
                return Ok(Err(IncrementalFallbackReason::CrateCountMismatch));
            };
            if !pc.root_file.is_file() {
                macro_ctx.shutdown();
                return Ok(Err(IncrementalFallbackReason::IndexedSourceMissing));
            }
            let mut spec = plan.to_discovered_crate(pc);
            spec.files = crate::discovery::discover_crate_files(
                &pc.root_file,
                false,
                &empty_files,
                &empty_dirs,
            );
            let meta = build_or_reuse_shard(
                &spec,
                &effective_shards_dir,
                &ws_shards_dir,
                &macro_ctx,
                &toolchain_fp,
            )?;
            dirty_built.push(meta);
        }
    }
    macro_ctx.shutdown();
    drop(macro_ctx);

    let host_cfg = plan.host_cfg();
    let dirty_summary = PlanCrateStats::take_from(&mut dirty_built);
    // Capture the exact signatures verified during extraction so we NEVER stamp a newer
    // on-disk mtime than the bytes that were actually extracted into the new shards.
    let mut extracted_sigs: FxHashMap<PathBuf, FileSig> = FxHashMap::default();
    for meta in &mut dirty_built {
        for (p, sig) in std::mem::take(&mut meta.extracted_file_sigs) {
            extracted_sigs.insert(p, sig);
        }
    }

    let world_report = build_world_index_incremental(
        &old_world,
        dirty_built,
        &host_cfg,
        &plan.workspace_root,
        &effective_shards_dir,
        &opts.world_path,
    )?;
    drop(old_world);

    // Update plan file signatures + verified dir signatures + per-crate metrics + per-file hashes
    // and rewrite `.rsym/plan.bin` + `.stamp`.
    if let Some(wsig) = world_file_sig(&opts.world_path) {
        plan.world_sig = wsig;
    }
    plan.apply_crate_stats(dirty_summary);
    if !updated_dir_sigs.is_empty() {
        for (d, sig) in &mut plan.watched_dir_sigs {
            if let Some(&new_sig) = updated_dir_sigs.get(d) {
                *sig = new_sig;
            }
        }
    }
    for c in &mut plan.crates {
        if c.is_workspace {
            for (fpath, len, sec, nsec) in &mut c.files {
                if let Some(&(nl, ns, nns)) = extracted_sigs
                    .get(fpath)
                    .or_else(|| updated_sigs.get(fpath))
                {
                    *len = nl;
                    *sec = ns;
                    *nsec = nns;
                }
            }
        }
    }
    let plan_ref = &plan;
    let wp_ref = &opts.world_path;
    std::thread::scope(|s| {
        s.spawn(|| {
            let _ = write_world_stamp_from_plan(wp_ref, plan_ref);
        });
        let _ = plan_ref.save_incremental(wp_ref);
    });

    let files = world_report.total_files;
    let defs = world_report.total_defs;
    let impls = world_report.total_impls;
    let lines: u64 = plan.crates.iter().map(|c| c.num_lines).sum();
    let imports: u64 = plan.crates.iter().map(|c| c.num_imports as u64).sum();
    let shards_bytes: u64 = plan.crates.iter().map(|c| c.shard_bytes).sum();

    let ws_crate_features = collect_plan_ws_crate_features(&plan);
    let verified_file_sigs = Some(collect_plan_verified_file_sigs(&plan));
    let world_sig = Some(plan.world_sig);
    let rebuilt_count = dirty_cids.len() + repair_non_ws_cids.len();
    let snap = mem::snapshot();
    Ok(Ok(IndexReport {
        crates_total: plan.crates.len(),
        ws_crates: plan.num_ws_crates,
        ext_crates: plan.num_ext_crates,
        sysroot_crates: plan.num_sysroot_crates,
        cas_hits: plan.crates.len().saturating_sub(rebuilt_count),
        cas_misses: rebuilt_count,
        files,
        lines,
        defs,
        impls,
        imports,
        world_bytes: world_report.world_bytes,
        shards_bytes,
        wall_ms: t0.elapsed().as_millis() as u64,
        mem_peak_phys_mb: snap.peak_phys_mb(),
        mem_maxrss_mb: snap.maxrss_mb(),
        ws_root: plan.workspace_root,
        incremental: true,
        completeness: IndexCompleteness::Full,
        degraded_reason: None,
        error_category: None,
        effective_world_path: opts.world_path.clone(),
        host_cfg_raw: plan.host_cfg_raw,
        ws_crate_features,
        ws_manifest_snapshot: plan.ws_manifest_snapshot,
        world_sig,
        verified_file_sigs,
    }))
}

/// Reuse `rustc --print cfg` captured during discovery when `(ws_dir, rustc_cmd, target)` match,
/// invoking `probe_fn` only on a genuine miss (eliminates duplicate `rustc` spawn on cold index).
pub(crate) fn resolve_host_cfg_raw_with_probe<F>(
    discovered: &DiscoveredWorkspace,
    ws_dir: &Path,
    rustc_cmd: &OsStr,
    target: Option<&str>,
    probe_fn: F,
) -> Option<String>
where
    F: FnOnce() -> Option<String>,
{
    if let Some(cached) = discovered.reusable_target_cfg_raw(ws_dir, rustc_cmd, target) {
        return Some(cached.to_owned());
    }
    probe_fn()
}

/// Estimated source byte weight for LPT crate scheduling (bounded `stat()` budget so warm
/// cache hits and large workspaces pay < 0.5 ms total).
const GIANT_CRATE_WEIGHT_BYTES: u64 = 1_500_000;
const GIANT_CRATE_FILE_THRESHOLD: usize = 120;

fn estimate_crate_weight_bytes(spec: &DiscoveredCrate) -> u64 {
    let n = spec.files.len();
    if n == 0 {
        return 0;
    }
    if n <= 8 {
        let sum: u64 = spec
            .files
            .iter()
            .map(|p| fs::metadata(p).map_or(0, |m| m.len()))
            .sum();
        return sum.max((n as u64) * 512);
    }
    // Sample up to 8 evenly spaced files (always including `root_file`) and extrapolate.
    let step = (n / 8).max(1);
    let mut sampled_bytes = 0u64;
    let mut sampled_cnt = 0u64;
    let mut idx = 0usize;
    while idx < n && sampled_cnt < 8 {
        sampled_bytes =
            sampled_bytes.saturating_add(fs::metadata(&spec.files[idx]).map_or(0, |m| m.len()));
        sampled_cnt += 1;
        idx += step;
    }
    let avg = sampled_bytes / sampled_cnt.max(1);
    let est = avg.saturating_mul(n as u64);
    est.max((n as u64) * 6_144)
}

/// Partition crate indices into `(giant_queue, normal_queue)`, each sorted descending by
/// estimated weight (LPT: Longest Processing Time first) so tail crates start at T=0 while
/// concurrent giant-crate scratch memory stays bounded.
pub(crate) fn partition_crates_lpt(crates: &[DiscoveredCrate]) -> (Vec<usize>, Vec<usize>) {
    let mut weighted: Vec<(usize, u64, usize)> = crates
        .iter()
        .enumerate()
        .map(|(i, c)| (i, estimate_crate_weight_bytes(c), c.files.len()))
        .collect();
    weighted.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut giant = Vec::new();
    let mut normal = Vec::new();
    for (idx, weight, file_cnt) in weighted {
        if weight >= GIANT_CRATE_WEIGHT_BYTES || file_cnt >= GIANT_CRATE_FILE_THRESHOLD {
            giant.push(idx);
        } else {
            normal.push(idx);
        }
    }
    (giant, normal)
}

struct GiantGateState {
    active: usize,
    next_giant: usize,
    cancelled: bool,
}

struct GiantCrateGate {
    state: Mutex<GiantGateState>,
    cvar: Condvar,
    /// Lock-free mirror of `state.cancelled` for fast checks on the normal queue.
    cancelled_fast: AtomicBool,
    max_concurrent: usize,
}

impl GiantCrateGate {
    fn new(max_concurrent: usize) -> Self {
        Self {
            state: Mutex::new(GiantGateState {
                active: 0,
                next_giant: 0,
                cancelled: false,
            }),
            cvar: Condvar::new(),
            cancelled_fast: AtomicBool::new(false),
            max_concurrent: max_concurrent.max(1),
        }
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled_fast.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.cancelled_fast.store(true, Ordering::Release);
        if let Ok(mut st) = self.state.lock() {
            st.cancelled = true;
            self.cvar.notify_all();
        }
    }

    fn try_claim(&self, giant_queue: &[usize]) -> Option<(GiantSlotGuard<'_>, usize)> {
        if giant_queue.is_empty() || self.is_cancelled() {
            return None;
        }
        let mut st = self.state.lock().ok()?;
        if st.cancelled || st.next_giant >= giant_queue.len() || st.active >= self.max_concurrent {
            return None;
        }
        let gi = st.next_giant;
        st.next_giant += 1;
        st.active += 1;
        drop(st);
        Some((GiantSlotGuard { gate: self }, giant_queue[gi]))
    }

    fn wait_claim(&self, giant_queue: &[usize]) -> Option<(GiantSlotGuard<'_>, usize)> {
        if giant_queue.is_empty() {
            return None;
        }
        let mut st = self.state.lock().ok()?;
        loop {
            if st.cancelled || st.next_giant >= giant_queue.len() {
                return None;
            }
            if st.active < self.max_concurrent {
                let gi = st.next_giant;
                st.next_giant += 1;
                st.active += 1;
                drop(st);
                return Some((GiantSlotGuard { gate: self }, giant_queue[gi]));
            }
            st = self.cvar.wait(st).ok()?;
        }
    }
}

struct GiantSlotGuard<'a> {
    gate: &'a GiantCrateGate,
}

impl Drop for GiantSlotGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut st) = self.gate.state.lock() {
            st.active = st.active.saturating_sub(1);
            self.gate.cvar.notify_all();
        }
    }
}

pub(crate) fn run_lpt_scheduled_with_gate<T, F>(
    total_len: usize,
    giant_queue: &[usize],
    normal_queue: &[usize],
    num_threads: usize,
    work: F,
) -> io::Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, bool) -> io::Result<T> + Sync,
{
    if total_len == 0 {
        return Ok(Vec::new());
    }
    let effective_threads = num_threads.clamp(1, total_len);
    let max_giant_concurrent = if effective_threads >= 3 {
        (effective_threads / 2).clamp(1, 2)
    } else {
        1
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(effective_threads)
        .build()
        .map_err(|e| io::Error::other(format!("rayon pool init: {e}")))?;

    let next_normal = AtomicUsize::new(0);
    let gate = GiantCrateGate::new(max_giant_concurrent);
    let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
    let results: Vec<Mutex<Option<T>>> = (0..total_len).map(|_| Mutex::new(None)).collect();

    let run_one = |idx: usize, is_giant: bool| {
        if gate.is_cancelled() {
            return;
        }
        match work(idx, is_giant) {
            Ok(val) => {
                if let Ok(mut slot) = results[idx].lock() {
                    *slot = Some(val);
                }
            }
            Err(e) => {
                if let Ok(mut ferr) = first_err.lock()
                    && ferr.is_none()
                {
                    *ferr = Some(e);
                }
                gate.cancel();
            }
        }
        if is_giant {
            rsym_parser::release_thread_scratch();
            purge_allocator();
        }
    };

    pool.broadcast(|_| {
        loop {
            if gate.is_cancelled() {
                break;
            }
            if let Some((slot_guard, idx)) = gate.try_claim(giant_queue) {
                run_one(idx, true);
                drop(slot_guard);
                continue;
            }
            let ni = next_normal.fetch_add(1, Ordering::Relaxed);
            if ni < normal_queue.len() {
                run_one(normal_queue[ni], false);
                continue;
            }
            if let Some((slot_guard, idx)) = gate.wait_claim(giant_queue) {
                run_one(idx, true);
                drop(slot_guard);
                continue;
            }
            break;
        }
        rsym_parser::release_thread_scratch();
        purge_allocator();
    });
    drop(pool);

    if let Some(err) = first_err.into_inner().ok().flatten() {
        return Err(err);
    }
    let mut out = Vec::with_capacity(total_len);
    for slot in results {
        let val = slot
            .into_inner()
            .ok()
            .flatten()
            .ok_or_else(|| io::Error::other("missing scheduled crate result"))?;
        out.push(val);
    }
    Ok(out)
}

fn build_shards_lpt_scheduled(
    crates: &[DiscoveredCrate],
    num_threads: usize,
    shards_dir: &Path,
    ws_shards_dir: &Path,
    macro_ctx: &MacroExpandContext,
    toolchain_fp: &str,
) -> io::Result<Vec<BuiltShardMeta>> {
    if crates.is_empty() {
        return Ok(Vec::new());
    }
    if num_threads <= 1 || crates.len() <= 1 {
        let mut out = Vec::with_capacity(crates.len());
        for spec in crates {
            out.push(build_or_reuse_shard(
                spec,
                shards_dir,
                ws_shards_dir,
                macro_ctx,
                toolchain_fp,
            )?);
        }
        return Ok(out);
    }

    let (giant_queue, normal_queue) = partition_crates_lpt(crates);
    run_lpt_scheduled_with_gate(
        crates.len(),
        &giant_queue,
        &normal_queue,
        num_threads,
        |idx, _is_giant| {
            build_or_reuse_shard(
                &crates[idx],
                shards_dir,
                ws_shards_dir,
                macro_ctx,
                toolchain_fp,
            )
        },
    )
}

/// Ensure any workspace source file that exports (or exported during `MacroExpandContext` scan)
/// `#[macro_export]` definitions is NEVER stamped with a newer mtime than the exact signature
/// observed by `MacroExpandContext::build_with_cache`. Returns `false` if a macro-export source
/// lacked a pre-scan signature (so callers must withhold a fresh stamp/plan).
pub(crate) fn reconcile_extracted_sigs_with_macro_ctx(
    built: &[BuiltShardMeta],
    macro_ctx: &MacroExpandContext,
    extracted_file_sigs: &mut FxHashMap<PathBuf, FileSig>,
) -> bool {
    let mut watched_macro_paths: FxHashSet<&Path> = FxHashSet::default();
    for (_, _, _, path) in &macro_ctx.exported_macro_sources {
        if macro_ctx.ws_macro_scan_sigs.contains_key(path) {
            watched_macro_paths.insert(path.as_path());
        }
    }
    for m in built {
        if m.is_workspace {
            for (_, path, _, _, _) in &m.exported_macro_files {
                watched_macro_paths.insert(path.as_path());
            }
        }
    }
    let mut can_stamp = true;
    for p in watched_macro_paths {
        if let Some(&scan_sig) = macro_ctx.ws_macro_scan_sigs.get(p) {
            if extracted_file_sigs.get(p) != Some(&scan_sig) {
                // Pin back to the exact signature `macro_ctx` saw so downstream expansions
                // built from `macro_ctx` are never falsely advertised as fresh for a newer file!
                extracted_file_sigs.insert(p.to_path_buf(), scan_sig);
            }
        } else {
            can_stamp = false;
        }
    }
    can_stamp
}

pub(crate) fn index_workspace_locked(
    opts: &IndexOptions,
    offline_only: bool,
    config_source: Option<ConfigIntentSource>,
) -> io::Result<IndexReport> {
    index_workspace_locked_impl(opts, offline_only, None, config_source)
}

fn index_workspace_locked_impl(
    opts: &IndexOptions,
    offline_only: bool,
    degraded_world_path: Option<&Path>,
    config_source: Option<ConfigIntentSource>,
) -> io::Result<IndexReport> {
    let t0 = Instant::now();
    let norm_cfg = opts.cargo_cfg.normalized();
    let toolchain_fp = current_toolchain_fingerprint(&opts.manifest_path);
    let discovered = discover_workspace_with_fallback(
        &opts.manifest_path,
        opts.include_std,
        offline_only,
        &norm_cfg,
        degraded_world_path.is_some(),
    )?;
    fs::create_dir_all(&opts.shards_dir).map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!(
                    "index write error creating shards dir {}: {e}",
                    opts.shards_dir.display()
                ),
            ),
        )
    })?;
    let ws_shards_dir = world_dir_for(&opts.world_path).join("shards");
    fs::create_dir_all(&ws_shards_dir).map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!(
                    "index write error creating ws shards dir {}: {e}",
                    ws_shards_dir.display()
                ),
            ),
        )
    })?;
    let ws_dir = canonical_manifest_dir(&opts.manifest_path);
    let rustc_cmd = active_rustc_cmd();
    let host_cfg_raw = resolve_host_cfg_raw_with_probe(
        &discovered,
        &ws_dir,
        rustc_cmd.as_os_str(),
        norm_cfg.target.as_deref(),
        || {
            CfgOptions::detect_target_raw_in(
                Some(rustc_cmd.as_os_str()),
                norm_cfg.target.as_deref(),
                Some(&ws_dir),
            )
        },
    );
    let host_cfg = host_cfg_raw
        .as_deref()
        .map(CfgOptions::from_rustc_print_cfg)
        .unwrap_or_else(|| {
            norm_cfg
                .target
                .as_deref()
                .map(CfgOptions::target_fallback)
                .unwrap_or_else(CfgOptions::host_fallback)
        });

    let num_threads = if opts.threads > 0 {
        opts.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
    };

    let shards_dir = &opts.shards_dir;
    let ws_shards_dir_ref = &ws_shards_dir;
    let pre_dir_state = if discovered.completeness == IndexCompleteness::Full {
        capture_pre_extract_dir_state(&discovered, &world_dir_for(&opts.world_path))
    } else {
        FxHashMap::default()
    };
    let macro_ctx = MacroExpandContext::build_with_cache(
        discovered.workspace_root.clone(),
        discovered.target_directory.clone(),
        Some(shards_dir),
        &discovered.crates,
        opts.allow_proc_macros && discovered.completeness == IndexCompleteness::Full,
    );
    let tc_fp_ref = toolchain_fp.as_str();
    let mut built: Vec<BuiltShardMeta> = build_shards_lpt_scheduled(
        &discovered.crates,
        num_threads,
        shards_dir,
        ws_shards_dir_ref,
        &macro_ctx,
        tc_fp_ref,
    )
    .map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!("index write error building shard: {e}"),
            ),
        )
    })?;

    // Pre-publication drift check: if any non-macro-export workspace source file changed
    // concurrently during parallel crate extraction, re-extract that crate once before publishing
    // `world.ridx`. Crates defining/adding `#[macro_export]` are NEVER single-crate advanced
    // against a stale `macro_ctx` (instead their pre-drift sig is preserved so freshness detects
    // the change and rebuilds both the exporter and downstream consumers cleanly).
    let macro_export_paths: FxHashSet<&Path> = macro_ctx
        .exported_macro_sources
        .iter()
        .map(|(_, _, _, p)| p.as_path())
        .collect();
    for (idx, meta) in built.iter_mut().enumerate() {
        if !meta.is_workspace {
            continue;
        }
        let touches_exported_macro = !meta.exported_macro_files.is_empty()
            || meta
                .extracted_file_sigs
                .iter()
                .any(|(p, _)| macro_export_paths.contains(p.as_path()));
        if touches_exported_macro {
            continue;
        }
        let drifted = meta
            .extracted_file_sigs
            .iter()
            .chain(meta.included_files.iter())
            .any(|(p, sig)| stat_file_sig(p) != Some(*sig));
        if drifted {
            let rebuilt = build_or_reuse_shard(
                &discovered.crates[idx],
                shards_dir,
                ws_shards_dir_ref,
                &macro_ctx,
                tc_fp_ref,
            )
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    tag_error_with_category(
                        IndexErrorCategory::IndexWriteError,
                        &format!("index write error re-extracting drifted crate: {e}"),
                    ),
                )
            })?;
            // Only adopt the re-extracted crate if it did not newly introduce `#[macro_export]`
            // definitions that `macro_ctx` (and downstream crates) never observed.
            if rebuilt.exported_macro_files.is_empty() {
                *meta = rebuilt;
            }
        }
    }
    macro_ctx.shutdown();
    purge_allocator();

    let is_degraded = discovered.completeness == IndexCompleteness::WorkspaceOnly;
    let output_world_path = if is_degraded {
        degraded_world_path
            .unwrap_or(&opts.world_path)
            .to_path_buf()
    } else {
        opts.world_path.clone()
    };
    if let Some(parent) = output_world_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            io::Error::new(
                e.kind(),
                tag_error_with_category(
                    IndexErrorCategory::IndexWriteError,
                    &format!("index write error creating {}: {e}", parent.display()),
                ),
            )
        })?;
    }

    let ws_crate_features: Vec<(u16, Vec<String>)> = if is_degraded {
        discovered
            .crates
            .iter()
            .filter(|c| c.is_workspace)
            .map(|c| (c.crate_id, c.features.clone()))
            .collect()
    } else {
        Vec::new()
    };

    let mut report = IndexReport {
        crates_total: built.len(),
        ws_crates: discovered.num_ws_crates,
        ext_crates: discovered.num_ext_crates,
        sysroot_crates: discovered.num_sysroot_crates,
        ws_root: discovered.workspace_root.clone(),
        incremental: false,
        completeness: discovered.completeness,
        degraded_reason: discovered.degraded_reason.clone(),
        error_category: discovered.error_category,
        effective_world_path: output_world_path.clone(),
        host_cfg_raw: if is_degraded {
            host_cfg_raw.clone()
        } else {
            None
        },
        ws_crate_features,
        ws_manifest_snapshot: discovered.ws_manifest_snapshot.clone(),
        ..Default::default()
    };

    // Capture exact file signatures verified during extraction/hashing BEFORE `built` is consumed
    // so `world.ridx.stamp` and `plan.json` never stamp a newer on-disk mtime than what was extracted!
    let mut extracted_file_sigs: FxHashMap<PathBuf, FileSig> = FxHashMap::default();
    for m in &mut built {
        if m.cas_hit {
            report.cas_hits += 1;
        } else {
            report.cas_misses += 1;
        }
        report.files += m.num_files as u64;
        report.lines += m.num_lines;
        report.defs += m.num_defs as u64;
        report.impls += m.num_impls as u64;
        report.imports += m.num_imports as u64;
        report.shards_bytes += m.shard_bytes;
        for (p, sig) in std::mem::take(&mut m.extracted_file_sigs) {
            extracted_file_sigs.insert(p, sig);
        }
    }
    let macro_sigs_consistent =
        reconcile_extracted_sigs_with_macro_ctx(&built, &macro_ctx, &mut extracted_file_sigs);

    // Move lightweight per-crate counts & workspace per-file hashes for `plan.json` before `built` is consumed.
    let plan_meta_snapshot = PlanCrateStats::take_from(&mut built);

    let world_report = build_world_index_with_cfg(
        built,
        &host_cfg,
        &discovered.workspace_root,
        &opts.shards_dir,
        &output_world_path,
    )
    .map_err(|e| {
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                IndexErrorCategory::IndexWriteError,
                &format!(
                    "index write error publishing {}: {e}",
                    output_world_path.display()
                ),
            ),
        )
    })?;
    report.world_bytes = world_report.world_bytes;

    // Only Full builds may update canonical `world.ridx.stamp` and `plan.json`!
    // Degraded `--no-deps` builds NEVER overwrite full snapshots or get treated as fresh.
    if !is_degraded {
        clear_degraded_cache_locked(&opts.world_path);
        maybe_save_config_state(
            &discovered.workspace_root,
            &opts.world_path,
            config_source,
            &opts.cargo_cfg,
            opts.include_std,
        );
        if macro_sigs_consistent {
            let _ = write_world_stamp_with_sigs(
                &opts.world_path,
                &opts.manifest_path,
                &discovered,
                opts.include_std,
                opts.allow_proc_macros,
                &opts.cargo_cfg,
                &toolchain_fp,
                &extracted_file_sigs,
                &pre_dir_state,
                &plan_meta_snapshot,
            );
            if let Some(mut plan) = IndexPlan::from_full_build_with_sigs(
                opts,
                host_cfg_raw,
                &discovered,
                &macro_ctx,
                toolchain_fp,
                &extracted_file_sigs,
                &pre_dir_state,
            ) {
                plan.apply_crate_stats(plan_meta_snapshot);
                let _ = plan.save(&opts.world_path);
            }
        }
    } else {
        save_degraded_cache_locked(opts, &discovered, &report, &toolchain_fp);
    }
    drop(macro_ctx);
    report.wall_ms = t0.elapsed().as_millis() as u64;

    let snap = mem::snapshot();
    report.mem_peak_phys_mb = snap.peak_phys_mb();
    report.mem_maxrss_mb = snap.maxrss_mb();

    Ok(report)
}
