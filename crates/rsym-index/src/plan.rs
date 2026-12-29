//! Discardable `.rsym/plan.json` build plan enabling `< 10-50 ms` `.rs`-only incremental
//! publish without invoking `cargo metadata`, `rustc --print cfg`, or re-reading untouched
//! external/sysroot shards. Deleting `plan.json` is always safe and falls back to full indexing.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rsym_cfg::CfgOptions;
use rsym_mbe::{ProcMacroKind, discover_proc_macro_dylibs_in};
#[cfg(test)]
use rsym_parser::Edition;
use rsym_parser::{LexedStr, SyntaxKind};
use rsym_store::{FORMAT_VERSION, SEMANTIC_VERSION, atomic_replace_file, world_file_sig};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::discovery::{
    CargoConfig, DiscoveredCrate, DiscoveredWorkspace, WsCrateManifestSnapshot,
};
#[cfg(test)]
use crate::extract::edition_from_u16;
use crate::shard::{BuiltShardMeta, MacroExpandContext};
use crate::{IndexOptions, stat_dir_sig, stat_file_sig};

pub(crate) const PLAN_VERSION: u32 = 6;

mod hex32 {
    use serde::{Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        let hex = blake3::Hash::from(*bytes).to_hex();
        s.serialize_str(hex.as_str())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = <&str as serde::Deserialize>::deserialize(d)?;
        blake3::Hash::from_hex(s)
            .map(|h| *h.as_bytes())
            .map_err(de::Error::custom)
    }
}

mod hex32_vec {
    use serde::{Deserializer, Serializer, de, ser::SerializeSeq};

    pub(super) fn serialize<S: Serializer>(items: &[[u8; 32]], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(items.len()))?;
        for b in items {
            let hex = blake3::Hash::from(*b).to_hex();
            seq.serialize_element(hex.as_str())?;
        }
        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[u8; 32]>, D::Error> {
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = Vec<[u8; 32]>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a sequence of 64-char hex BLAKE3 digests")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(s) = seq.next_element::<&str>()? {
                    let h = blake3::Hash::from_hex(s).map_err(de::Error::custom)?;
                    out.push(*h.as_bytes());
                }
                Ok(out)
            }
        }
        d.deserialize_seq(Visitor)
    }
}

pub(crate) type FileSig = (u64, u64, u32);
type PmMacroEntry = (String, PathBuf, ProcMacroKind);
#[cfg(test)]
type DirtyDetectResult = (
    Vec<u16>,
    FxHashMap<PathBuf, FileSig>,
    FxHashMap<PathBuf, Vec<u8>>,
);

/// Lightweight per-crate counts and workspace file hashes moved out of `BuiltShardMeta`
/// before the world merger consumes the shards.
pub(crate) struct PlanCrateStats {
    pub crate_id: u16,
    pub shard_bytes: u64,
    pub num_lines: u64,
    pub num_imports: u32,
    pub file_hashes: Vec<[u8; 32]>,
}

impl PlanCrateStats {
    pub(crate) fn take_from(built: &mut [BuiltShardMeta]) -> Vec<Self> {
        built
            .iter_mut()
            .map(|m| Self {
                crate_id: m.crate_idx,
                shard_bytes: m.shard_bytes,
                num_lines: m.num_lines,
                num_imports: m.num_imports,
                file_hashes: std::mem::take(&mut m.file_hashes),
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct IndexPlan {
    pub plan_version: u32,
    pub format_version: u32,
    pub semantic_version: u32,
    pub toolchain_fp: String,
    pub include_std: bool,
    pub allow_proc_macros: bool,
    #[serde(default)]
    pub cargo_cfg: CargoConfig,
    pub world_sig: FileSig,
    pub workspace_root: PathBuf,
    #[serde(default)]
    pub target_directory: PathBuf,
    pub host_cfg_raw: Option<String>,
    pub num_ws_crates: usize,
    pub num_ext_crates: usize,
    pub num_sysroot_crates: usize,
    pub manifest_sigs: Vec<(PathBuf, Option<FileSig>)>,
    pub watched_dir_sigs: Vec<(PathBuf, (u64, u32))>,
    #[serde(with = "hex32")]
    pub ws_macro_fingerprint: [u8; 32],
    pub exported_macro_sources: Vec<(String, String, String, PathBuf)>,
    pub pm_dylib_sigs: Vec<(String, PathBuf, u64, u64, u32)>,
    pub pm_macros: Vec<(String, Vec<PmMacroEntry>)>,
    #[serde(default)]
    pub ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    pub crates: Vec<PlanCrate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlanCrate {
    pub crate_id: u16,
    pub name: String,
    pub shard_kind: u32,
    pub is_workspace: bool,
    pub edition: u16,
    pub root_dir: PathBuf,
    pub root_file: PathBuf,
    /// Populated ONLY for workspace crates (`is_workspace == true`).
    pub files: Vec<(PathBuf, u64, u64, u32)>,
    /// Per-file BLAKE3 digests matching `files` 1-to-1 (workspace crates only) so per-file
    /// incremental shard patching can compute the exact `crate_blake3` without re-reading unchanged files.
    #[serde(default, with = "hex32_vec")]
    pub file_hashes: Vec<[u8; 32]>,
    pub features: Vec<String>,
    pub deps: Vec<(String, u16)>,
    pub rev_deps: Vec<u16>,
    pub shard_bytes: u64,
    pub num_lines: u64,
    pub num_imports: u32,
}

pub(crate) fn plan_path_for(world_path: &Path) -> PathBuf {
    world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("plan.json")
}

/// Minimal header-only view of `.rsym/plan.json` deserialized via a streaming `BufReader`
/// (skips `crates`, `manifest_sigs`, `watched_dir_sigs`, and macro tables with zero allocation).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PlanIdentityHeader {
    pub plan_version: u32,
    pub format_version: u32,
    pub semantic_version: u32,
    pub toolchain_fp: String,
    pub include_std: bool,
    pub allow_proc_macros: bool,
    #[serde(default)]
    pub cargo_cfg: CargoConfig,
    pub world_sig: FileSig,
    #[serde(default)]
    pub workspace_root: PathBuf,
    pub host_cfg_raw: Option<String>,
    #[serde(default)]
    pub ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    #[serde(default)]
    pub(crate) crates: Vec<PlanCrateFeaturesOnly>,
}

impl PlanIdentityHeader {
    /// Extract the minimal per-world active cfg/feature table (workspace crates only) captured in
    /// the same single streaming read as the identity check (zero extra I/O, zero TOCTOU race).
    pub(crate) fn into_verified_world_plan(self) -> crate::VerifiedWorldPlan {
        let ws_crate_features = self
            .crates
            .into_iter()
            .filter(|c| c.is_workspace)
            .map(|c| (c.crate_id, c.features))
            .collect();
        crate::VerifiedWorldPlan {
            host_cfg_raw: self.host_cfg_raw,
            ws_crate_features,
            ws_manifest_snapshot: self.ws_manifest_snapshot,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PlanCrateFeaturesOnly {
    pub crate_id: u16,
    pub is_workspace: bool,
    #[serde(default)]
    pub features: Vec<String>,
}

impl IndexPlan {
    /// Load ONLY the small identity/cfg header, preferring the compact binary sidecar `.rsym/plan.bin`
    /// when strictly matched to companion `.rsym/plan.json`, falling back to `plan.json`.
    pub(crate) fn load_identity(world_path: &Path) -> Option<PlanIdentityHeader> {
        let json_path = plan_path_for(world_path);
        let base_sig = stat_file_sig(&json_path)?;
        if let Some(hdr) = crate::plan_bin::load_identity(world_path, base_sig) {
            return Some(hdr);
        }
        let bytes = fs::read(&json_path).ok()?;
        let hdr: PlanIdentityHeader = serde_json::from_slice(&bytes).ok()?;
        if hdr.plan_version != PLAN_VERSION
            || hdr.format_version != FORMAT_VERSION
            || hdr.semantic_version != SEMANTIC_VERSION
        {
            return None;
        }
        Some(hdr)
    }

    /// Load ONLY `host_cfg_raw`, workspace crate resolved features, and manifest snapshot from
    /// `.rsym/plan.json` when its `world_sig` matches `expected_sig`.
    pub(crate) fn load_cfg_only(
        world_path: &Path,
        expected_sig: FileSig,
    ) -> Option<crate::VerifiedWorldPlan> {
        let hdr = Self::load_identity(world_path)?;
        if hdr.world_sig != expected_sig {
            return None;
        }
        Some(hdr.into_verified_world_plan())
    }

    pub(crate) fn apply_crate_stats(&mut self, stats: Vec<PlanCrateStats>) {
        for s in stats {
            if let Some(c) = self.crates.get_mut(s.crate_id as usize) {
                c.shard_bytes = s.shard_bytes;
                c.num_lines = s.num_lines;
                c.num_imports = s.num_imports;
                if !s.file_hashes.is_empty() {
                    c.file_hashes = s.file_hashes;
                }
            }
        }
    }

    pub(crate) fn from_full_build(
        opts: &IndexOptions,
        host_cfg_raw: Option<String>,
        discovered: &DiscoveredWorkspace,
        macro_ctx: &MacroExpandContext,
        toolchain_fp: String,
    ) -> Option<Self> {
        let world_path = &opts.world_path;
        let manifest_path = &opts.manifest_path;
        let include_std = opts.include_std;
        let allow_proc_macros = opts.allow_proc_macros;
        let world_sig = world_file_sig(world_path)?;
        let mut manifest_set: FxHashSet<PathBuf> = FxHashSet::default();
        let mut dir_set: FxHashSet<PathBuf> = FxHashSet::default();

        let manifest = crate::resolve_manifest_file(manifest_path);
        manifest_set.insert(manifest);
        manifest_set.insert(discovered.workspace_root.join("Cargo.toml"));
        manifest_set.insert(discovered.workspace_root.join("Cargo.lock"));
        manifest_set.insert(discovered.workspace_root.join(".rsym.toml"));
        dir_set.insert(discovered.workspace_root.clone());

        let mut crates = Vec::with_capacity(discovered.crates.len());
        for c in &discovered.crates {
            let mut file_sigs = Vec::new();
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
                    let (len, sec, nsec) = stat_file_sig(f)?;
                    file_sigs.push((f.clone(), len, sec, nsec));
                }
            }
            crates.push(PlanCrate {
                crate_id: c.crate_id,
                name: c.name.clone(),
                shard_kind: c.shard_kind,
                is_workspace: c.is_workspace,
                edition: c.edition,
                root_dir: c.root_dir.clone(),
                root_file: c.root_file.clone(),
                files: file_sigs,
                file_hashes: Vec::new(),
                features: c.features.clone(),
                deps: c.deps.clone(),
                rev_deps: c.rev_deps.clone(),
                shard_bytes: 0,
                num_lines: 0,
                num_imports: 0,
            });
        }

        crate::collect_direct_path_dep_watch_files(discovered, &mut manifest_set);

        let mut manifest_sorted: Vec<PathBuf> = manifest_set.into_iter().collect();
        manifest_sorted.sort();
        let manifest_sigs = manifest_sorted
            .into_iter()
            .map(|p| {
                let sig = stat_file_sig(&p);
                (p, sig)
            })
            .collect();

        let mut dirs_sorted: Vec<PathBuf> = dir_set.into_iter().collect();
        dirs_sorted.sort();
        let mut watched_dir_sigs = Vec::with_capacity(dirs_sorted.len());
        for d in dirs_sorted {
            if let Some(sig) = stat_dir_sig(&d) {
                watched_dir_sigs.push((d, sig));
            }
        }

        let pm_macros: Vec<_> = macro_ctx
            .pm_macros
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        Some(Self {
            plan_version: PLAN_VERSION,
            format_version: FORMAT_VERSION,
            semantic_version: SEMANTIC_VERSION,
            toolchain_fp,
            include_std,
            allow_proc_macros,
            cargo_cfg: opts.cargo_cfg.normalized(),
            world_sig,
            workspace_root: discovered.workspace_root.clone(),
            target_directory: discovered.target_directory.clone(),
            host_cfg_raw,
            num_ws_crates: discovered.num_ws_crates,
            num_ext_crates: discovered.num_ext_crates,
            num_sysroot_crates: discovered.num_sysroot_crates,
            manifest_sigs,
            watched_dir_sigs,
            ws_macro_fingerprint: macro_ctx.ws_macro_fingerprint,
            exported_macro_sources: macro_ctx.exported_macro_sources.clone(),
            pm_dylib_sigs: macro_ctx.pm_dylib_sigs.clone(),
            pm_macros,
            ws_manifest_snapshot: discovered.ws_manifest_snapshot.clone(),
            crates,
        })
    }

    pub(crate) fn load(world_path: &Path) -> Option<Self> {
        let json_path = plan_path_for(world_path);
        let base_sig = stat_file_sig(&json_path)?;
        if let Some(plan) = crate::plan_bin::load_plan(world_path, base_sig) {
            return Some(plan);
        }
        let bytes = fs::read(&json_path).ok()?;
        let plan: Self = serde_json::from_slice(&bytes).ok()?;
        if plan.plan_version != PLAN_VERSION
            || plan.format_version != FORMAT_VERSION
            || plan.semantic_version != SEMANTIC_VERSION
        {
            return None;
        }
        Some(plan)
    }

    pub(crate) fn save(&self, world_path: &Path) -> io::Result<()> {
        let dest = plan_path_for(world_path);
        let tmp = dest.with_extension(format!("json.{}.tmp", std::process::id()));
        let bytes = serde_json::to_vec(self)
            .map_err(|e| io::Error::other(format!("serialize plan.json: {e}")))?;
        fs::write(&tmp, bytes)?;
        atomic_replace_file(&tmp, &dest)?;
        if let Some(base_sig) = stat_file_sig(&dest) {
            if !matches!(
                crate::plan_bin::save_plan(self, world_path, base_sig),
                Ok(true)
            ) {
                let _ = fs::remove_file(crate::plan_bin::plan_bin_path_for(world_path));
            }
        } else {
            let _ = fs::remove_file(crate::plan_bin::plan_bin_path_for(world_path));
        }
        Ok(())
    }

    /// Fast `.rs`-only incremental persistence: updates compact binary `.rsym/plan.bin` (~0.15 ms)
    /// bound to the existing `.rsym/plan.json` without re-serializing 169 KiB of JSON.
    pub(crate) fn save_incremental(&self, world_path: &Path) -> io::Result<()> {
        if let Some(base_sig) = stat_file_sig(&plan_path_for(world_path))
            && crate::plan_bin::save_plan(self, world_path, base_sig)?
        {
            return Ok(());
        }
        self.save(world_path)
    }

    pub(crate) fn host_cfg(&self) -> CfgOptions {
        if let Some(ref raw) = self.host_cfg_raw {
            CfgOptions::from_rustc_print_cfg(raw)
        } else if let Some(ref tgt) = self.cargo_cfg.target {
            CfgOptions::detect_target_raw(None, Some(tgt))
                .as_deref()
                .map(CfgOptions::from_rustc_print_cfg)
                .unwrap_or_else(|| CfgOptions::target_fallback(tgt))
        } else {
            CfgOptions::detect_host(None)
        }
    }

    pub(crate) fn to_discovered_crate(&self, pc: &PlanCrate) -> DiscoveredCrate {
        DiscoveredCrate {
            crate_id: pc.crate_id,
            name: pc.name.clone(),
            shard_kind: pc.shard_kind,
            is_workspace: pc.is_workspace,
            edition: pc.edition,
            root_dir: pc.root_dir.clone(),
            root_file: pc.root_file.clone(),
            files: pc.files.iter().map(|(p, _, _, _)| p.clone()).collect(),
            features: pc.features.clone(),
            deps: pc.deps.clone(),
            rev_deps: pc.rev_deps.clone(),
        }
    }

    pub(crate) fn effective_target_dir(&self) -> PathBuf {
        if !self.target_directory.as_os_str().is_empty() {
            self.target_directory.clone()
        } else {
            self.workspace_root.join("target")
        }
    }

    pub(crate) fn to_macro_ctx(&self, allow_proc_macros: bool) -> MacroExpandContext {
        let effective_pm = allow_proc_macros && self.allow_proc_macros;
        let pm_map: FxHashMap<_, _> = if effective_pm {
            self.pm_macros.iter().cloned().collect()
        } else {
            FxHashMap::default()
        };
        MacroExpandContext::from_cached(
            self.workspace_root.clone(),
            self.effective_target_dir(),
            self.ws_macro_fingerprint,
            self.exported_macro_sources.clone(),
            if effective_pm {
                self.pm_dylib_sigs.clone()
            } else {
                Vec::new()
            },
            pm_map,
            effective_pm,
        )
    }

    /// Fast stat-only dirty crate detection (ZERO file reads, ZERO lexing): validates structural
    /// invariants (`world_sig`, manifests, watched dirs, proc-macro dylibs, existing
    /// `#[macro_export]` file list) and returns `(dirty_cids, updated_sigs)`. Newly added
    /// `#[macro_export] macro_rules!` tokens in dirty files are detected identically during
    /// parallel shard extraction by reusing the already-built `LexedStr`.
    pub(crate) fn detect_dirty_crates_stat_only(
        &self,
        world_path: &Path,
        include_std: bool,
        allow_proc_macros: bool,
        cargo_cfg: &CargoConfig,
        toolchain_fp: &str,
    ) -> Option<(Vec<u16>, FxHashMap<PathBuf, FileSig>)> {
        if self.include_std != include_std
            || self.allow_proc_macros != allow_proc_macros
            || self.cargo_cfg.normalized() != cargo_cfg.normalized()
            || self.toolchain_fp != toolchain_fp
        {
            return None;
        }
        if world_file_sig(world_path)? != self.world_sig {
            return None;
        }
        for (path, expected_sig) in &self.manifest_sigs {
            if stat_file_sig(path) != *expected_sig {
                return None;
            }
        }
        for (dir, expected_sig) in &self.watched_dir_sigs {
            if stat_dir_sig(dir) != Some(*expected_sig) {
                return None;
            }
        }

        // Verify proc-macro dylibs in `target/` haven't changed ONLY when proc macros are enabled.
        if allow_proc_macros {
            let mut live_dylibs: Vec<(String, PathBuf)> =
                discover_proc_macro_dylibs_in(&self.effective_target_dir())
                    .into_iter()
                    .collect();
            rsym_store::sort_unstable_by_cmp(&mut live_dylibs, |a, b| a.0.cmp(&b.0));
            if live_dylibs.len() != self.pm_dylib_sigs.len() {
                return None;
            }
            for ((cname, dpath), (pcname, pdpath, plen, psec, pnsec)) in
                live_dylibs.iter().zip(self.pm_dylib_sigs.iter())
            {
                if cname != pcname || dpath != pdpath {
                    return None;
                }
                if stat_file_sig(dpath) != Some((*plen, *psec, *pnsec)) {
                    return None;
                }
            }
        }

        let macro_export_files: FxHashSet<&Path> = self
            .exported_macro_sources
            .iter()
            .map(|(_, _, _, p)| p.as_path())
            .collect();

        let mut dirty_cids = Vec::new();
        let mut updated_sigs = FxHashMap::default();

        for c in &self.crates {
            if !c.is_workspace {
                continue;
            }
            let mut crate_dirty = false;
            for (fpath, len, sec, nsec) in &c.files {
                let cur_sig = stat_file_sig(fpath)?;
                if cur_sig != (*len, *sec, *nsec) {
                    // Editing a file that defines/adds `#[macro_export]` can affect downstream crates;
                    // fall back to full rebuild so cross-crate macro expansions stay exact.
                    if macro_export_files.contains(fpath.as_path()) {
                        return None;
                    }
                    crate_dirty = true;
                    updated_sigs.insert(fpath.clone(), cur_sig);
                }
            }
            if crate_dirty {
                dirty_cids.push(c.crate_id);
            }
        }

        // If > 8 workspace crates changed simultaneously (e.g., `git checkout`), full parallel
        // rebuild is cleaner and avoids sequential overhead.
        if dirty_cids.len() > 8 {
            return None;
        }

        Some((dirty_cids, updated_sigs))
    }

    /// Validate structural invariants (world sig, manifests, lockfile, watched directories,
    /// proc-macro dylibs, and absence of `#[macro_export]` edits) and return the list of
    /// dirty workspace `crate_id`s along with refreshed file signatures.
    ///
    /// Returns `None` whenever a full rebuild is safer (structural / manifest / new-file /
    /// deleted-file / `macro_export` / proc-macro dylib change).
    #[cfg(test)]
    pub(crate) fn detect_dirty_crates(
        &self,
        world_path: &Path,
        include_std: bool,
        allow_proc_macros: bool,
        cargo_cfg: &CargoConfig,
        toolchain_fp: &str,
    ) -> Option<DirtyDetectResult> {
        let (dirty_cids, updated_sigs) = self.detect_dirty_crates_stat_only(
            world_path,
            include_std,
            allow_proc_macros,
            cargo_cfg,
            toolchain_fp,
        )?;
        let mut dirty_file_bytes: FxHashMap<PathBuf, Vec<u8>> = FxHashMap::default();
        let mut checked_macro_files: FxHashSet<&Path> = FxHashSet::default();
        for &cid in &dirty_cids {
            let Some(c) = self.crates.get(cid as usize) else {
                continue;
            };
            let edition = edition_from_u16(c.edition);
            for (fpath, _, _, _) in &c.files {
                if updated_sigs.contains_key(fpath) && checked_macro_files.insert(fpath.as_path()) {
                    let bytes = fs::read(fpath).ok()?;
                    let src = std::str::from_utf8(&bytes).ok()?;
                    if file_defines_exported_macro(src, edition) {
                        return None;
                    }
                    dirty_file_bytes.insert(fpath.clone(), bytes);
                }
            }
        }
        Some((dirty_cids, updated_sigs, dirty_file_bytes))
    }
}

#[inline]
pub(crate) fn skip_lexed_trivia(lexed: &LexedStr<'_>, mut idx: usize) -> usize {
    let len = lexed.len();
    while idx < len
        && matches!(
            lexed.kind(idx),
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT
        )
    {
        idx += 1;
    }
    idx
}

/// Walk non-trivia tokens in `lexed`, tracking outer `#[...]` attribute nesting depth.
/// Invokes `visit(tok_idx, kind, attr_depth)` on each non-trivia token (excluding the outer
/// `#` and `[` opener and closing `]` of an attribute); returning `true` short-circuits.
pub(crate) fn scan_lexed_outer_attrs(
    lexed: &LexedStr<'_>,
    mut visit: impl FnMut(usize, SyntaxKind, u32) -> bool,
) -> bool {
    let len = lexed.len();
    let mut attr_depth = 0u32;
    let mut i = 0;
    while i < len {
        let k = lexed.kind(i);
        if matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
            i += 1;
            continue;
        }
        if attr_depth == 0 && k == SyntaxKind::POUND {
            let j = skip_lexed_trivia(lexed, i + 1);
            if j < len && lexed.kind(j) == SyntaxKind::L_BRACK {
                attr_depth = 1;
                i = j + 1;
                continue;
            }
        } else if attr_depth > 0 {
            match k {
                SyntaxKind::L_BRACK => attr_depth += 1,
                SyntaxKind::R_BRACK => {
                    attr_depth -= 1;
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }
        if visit(i, k, attr_depth) {
            return true;
        }
        i += 1;
    }
    false
}

/// Token-aware check over an already-built `LexedStr` for whether the file contains BOTH a real
/// outer `#[... macro_export ...]` attribute token AND a real `macro_rules!` token sequence.
pub(crate) fn lexed_defines_exported_macro(lexed: &LexedStr<'_>) -> bool {
    let len = lexed.len();
    let mut has_macro_export_attr = false;
    let mut has_macro_rules = false;
    scan_lexed_outer_attrs(lexed, |i, k, attr_depth| {
        if attr_depth > 0 && k == SyntaxKind::IDENT && lexed.text(i) == "macro_export" {
            has_macro_export_attr = true;
            if has_macro_rules {
                return true;
            }
        }
        if matches!(k, SyntaxKind::IDENT | SyntaxKind::MACRO_RULES_KW)
            && lexed.text(i) == "macro_rules"
        {
            let j = skip_lexed_trivia(lexed, i + 1);
            if j < len && lexed.kind(j) == SyntaxKind::BANG {
                has_macro_rules = true;
                if has_macro_export_attr {
                    return true;
                }
            }
        }
        false
    })
}

/// Token-aware check for whether `src` contains BOTH a real outer `#[... macro_export ...]`
/// attribute token AND a real `macro_rules!` token sequence.
#[cfg(test)]
fn file_defines_exported_macro(src: &str, edition: Edition) -> bool {
    if !src.contains("macro_export") || !src.contains("macro_rules") {
        return false;
    }
    let lexed = LexedStr::new(edition, src);
    lexed_defines_exported_macro(&lexed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_defines_exported_macro_ignores_comments_strings_and_code_idents() {
        let ed = Edition::Edition2024;

        // Comments, doc comments, nested block comments
        assert!(!file_defines_exported_macro(
            "/// #[macro_export]\n/// macro_rules! doc_mac { () => {}; }\n/* /* #[macro_export] */ macro_rules! blk {} */\n// #[macro_export] macro_rules! line {}\nfn f() {}\n",
            ed
        ));

        // Normal, raw, and byte/c string literals (typical Rust analyzer/test fixtures)
        assert!(!file_defines_exported_macro(
            r##"
            fn test_fixture() {
                let s = "#[macro_export]\nmacro_rules! foo { () => {}; }";
                let r = r#"#[macro_export] macro_rules! bar { () => {}; }"#;
                let b = b"#[macro_export] macro_rules! baz {}";
                let c = c"#[macro_export] macro_rules! qux {}";
                let _ = (s, r, b, c);
            }
            "##,
            ed
        ));

        // Attribute string value (`#[doc = "..."]`), raw ident `r#macro_export`, and code identifiers
        assert!(!file_defines_exported_macro(
            r##"
            #[doc = "#[macro_export] macro_rules! fake {}"]
            fn check(is_macro_export: bool, r#macro_export: &str) {
                let tag = "macro_export";
                let _ = (is_macro_export, r#macro_export, tag);
            }
            macro_rules! private_only { () => {}; }
            "##,
            ed
        ));

        // Real `#[macro_export]` attribute without any `macro_rules!` token
        assert!(!file_defines_exported_macro(
            "#[macro_export]\n// macro_rules! commented_out {}\nfn dummy() {}\n",
            ed
        ));
    }

    #[test]
    fn file_defines_exported_macro_detects_all_real_forms() {
        let ed = Edition::Edition2024;

        assert!(file_defines_exported_macro(
            "#[macro_export]\nmacro_rules! exported { () => {}; }\n",
            ed
        ));
        assert!(file_defines_exported_macro(
            "#[macro_export(local_inner_macros)]\nmacro_rules! local_inner { () => {}; }\n",
            ed
        ));
        assert!(file_defines_exported_macro(
            "#[core::prelude::v1::macro_export]\nmacro_rules ! spaced_bang { () => {}; }\n",
            ed
        ));
        assert!(file_defines_exported_macro(
            "#[cfg_attr(feature = \"extra\", macro_export)]\nmacro_rules! cond_mac { () => {}; }\n",
            ed
        ));
        assert!(file_defines_exported_macro(
            "# [ macro_export ]\n#[allow(unused)]\nmacro_rules ! spaced_attr { () => {}; }\n",
            ed
        ));
        // Unclosed `[` while typing must still detect `macro_rules!` conservatively
        assert!(file_defines_exported_macro(
            "#[macro_export\nmacro_rules! unclosed_attr { () => {}; }\n",
            ed
        ));
        // Macro generating an exported macro
        assert!(file_defines_exported_macro(
            "macro_rules! gen { () => { #[macro_export] macro_rules! inner { () => {}; } }; }\n",
            ed
        ));
    }

    #[test]
    fn detect_dirty_crates_incremental_vs_real_macro_export() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-plan-macro-fastpath-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        let world_path = dir.join("world.ridx");
        let rs_path = src_dir.join("lib.rs");
        let exported_rs_path = src_dir.join("exported.rs");

        fs::write(&world_path, b"dummy-world").unwrap();
        fs::write(&rs_path, "pub fn initial() {}\n").unwrap();
        fs::write(
            &exported_rs_path,
            "#[macro_export]\nmacro_rules! existing { () => {}; }\n",
        )
        .unwrap();

        let world_sig = world_file_sig(&world_path).unwrap();
        let rs_sig = stat_file_sig(&rs_path).unwrap();
        let exp_sig = stat_file_sig(&exported_rs_path).unwrap();
        let dir_sig = stat_dir_sig(&src_dir).unwrap();

        let make_plan = |exported_sources: Vec<(String, String, String, PathBuf)>| IndexPlan {
            plan_version: PLAN_VERSION,
            format_version: FORMAT_VERSION,
            semantic_version: SEMANTIC_VERSION,
            toolchain_fp: "fp".to_owned(),
            include_std: false,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig::default(),
            world_sig,
            workspace_root: dir.clone(),
            target_directory: dir.join("target"),
            host_cfg_raw: None,
            num_ws_crates: 1,
            num_ext_crates: 0,
            num_sysroot_crates: 0,
            manifest_sigs: Vec::new(),
            watched_dir_sigs: vec![(src_dir.clone(), dir_sig)],
            ws_macro_fingerprint: [0u8; 32],
            exported_macro_sources: exported_sources,
            pm_dylib_sigs: Vec::new(),
            pm_macros: Vec::new(),
            ws_manifest_snapshot: Vec::new(),
            crates: vec![PlanCrate {
                crate_id: 0,
                name: "demo".to_owned(),
                shard_kind: 0,
                is_workspace: true,
                edition: 2024,
                root_dir: dir.clone(),
                root_file: rs_path.clone(),
                files: vec![
                    (rs_path.clone(), rs_sig.0, rs_sig.1, rs_sig.2),
                    (exported_rs_path.clone(), exp_sig.0, exp_sig.1, exp_sig.2),
                ],
                file_hashes: Vec::new(),
                features: Vec::new(),
                deps: Vec::new(),
                rev_deps: Vec::new(),
                shard_bytes: 0,
                num_lines: 0,
                num_imports: 0,
            }],
        };

        let plan = make_plan(vec![(
            "demo".to_owned(),
            "existing".to_owned(),
            "macro_rules! existing { () => {}; }".to_owned(),
            exported_rs_path.clone(),
        )]);

        // 1. Editing `lib.rs` to contain comments/raw strings mentioning `#[macro_export]` + `macro_rules!`
        //    MUST stay on the incremental fast path!
        fs::write(
            &rs_path,
            "/// #[macro_export] macro_rules! doc {}\npub fn edited() { let _ = r#\"#[macro_export] macro_rules! s {}\"#; }\n",
        )
        .unwrap();
        let res =
            plan.detect_dirty_crates(&world_path, false, false, &CargoConfig::default(), "fp");
        assert!(
            res.is_some(),
            "comments/strings mentioning macro_export must NOT trigger full fallback"
        );
        let (dirty, _, _) = res.unwrap();
        assert_eq!(dirty, vec![0]);

        // 2. Adding a REAL `#[macro_export] macro_rules!` to `lib.rs` MUST fall back to full rebuild!
        fs::write(
            &rs_path,
            "#[macro_export]\nmacro_rules! newly_added { () => {}; }\n",
        )
        .unwrap();
        assert!(
            plan.detect_dirty_crates(&world_path, false, false, &CargoConfig::default(), "fp")
                .is_none(),
            "adding a real #[macro_export] macro_rules! must fall back to full rebuild"
        );

        // 3. Restoring `lib.rs` and removing `#[macro_export]` from `exported.rs` (tracked in
        //    `exported_macro_sources`) MUST still fall back to full rebuild!
        fs::write(&rs_path, "pub fn initial() {}\n").unwrap();
        let rs_sig2 = stat_file_sig(&rs_path).unwrap();
        let mut plan2 = plan;
        plan2.crates[0].files[0] = (rs_path.clone(), rs_sig2.0, rs_sig2.1, rs_sig2.2);
        fs::write(&exported_rs_path, "pub fn macro_removed() {}\n").unwrap();
        assert!(
            plan2
                .detect_dirty_crates(&world_path, false, false, &CargoConfig::default(), "fp")
                .is_none(),
            "editing/removing an already-exported macro file must fall back to full rebuild"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cached_plan_enforces_disabled_proc_macro_policy() {
        let plan = IndexPlan {
            plan_version: PLAN_VERSION,
            format_version: FORMAT_VERSION,
            semantic_version: SEMANTIC_VERSION,
            toolchain_fp: "0123456789abcdef".to_owned(),
            include_std: false,
            allow_proc_macros: true,
            cargo_cfg: CargoConfig::default(),
            world_sig: (0, 0, 0),
            workspace_root: PathBuf::from("."),
            target_directory: PathBuf::from("./target"),
            host_cfg_raw: None,
            num_ws_crates: 0,
            num_ext_crates: 0,
            num_sysroot_crates: 0,
            manifest_sigs: Vec::new(),
            watched_dir_sigs: Vec::new(),
            ws_macro_fingerprint: [0u8; 32],
            exported_macro_sources: Vec::new(),
            pm_dylib_sigs: vec![(
                "evil_pm".to_owned(),
                PathBuf::from("/nonexistent/libevil.so"),
                123,
                1,
                2,
            )],
            pm_macros: vec![(
                "EvilDerive".to_owned(),
                vec![(
                    "evil_pm".to_owned(),
                    PathBuf::from("/nonexistent/libevil.so"),
                    ProcMacroKind::CustomDerive,
                )],
            )],
            ws_manifest_snapshot: Vec::new(),
            crates: Vec::new(),
        };
        let ctx = plan.to_macro_ctx(false);
        assert!(
            ctx.pm_macros.is_empty(),
            "disabled policy must discard cached proc macros"
        );
        assert!(
            ctx.pm_dylib_sigs.is_empty(),
            "disabled policy must discard cached dylib sigs"
        );
        assert!(
            ctx.find_proc_macro(None, "EvilDerive", ProcMacroKind::CustomDerive)
                .is_none(),
            "disabled policy must never resolve proc macros"
        );
    }
}
