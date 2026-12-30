//! Cache introspection (`inspect_cache_info`, `inspect_index_status`) and safe lifecycle
//! garbage collection (`run_cache_gc`) for workspace-local and global `rsym` caches.

use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rsym_store::{
    FORMAT_VERSION, MmapWorld, SEMANTIC_VERSION, canonicalize_clean, resolve_world_data_path,
    world_file_sig,
};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};

use crate::compat::{IndexCompatibilityReport, check_index_compatibility};
use crate::config_state::{ConfigIntentSource, load_workspace_config_state};
use crate::discovery::{CargoConfig, load_workspace_cache_config};
use crate::{compat_dir_name, is_compat_dir_name, rsym_root_dir_for, world_dir_for};

/// Default minimum age (seconds) before unreferenced shards, locks, or inactive version dirs
/// become eligible for garbage collection (protects concurrent in-flight indexing).
pub const DEFAULT_GC_MIN_AGE_SECS: u64 = 600;
/// Default workspace `.rsym/` cache warning threshold in MiB (overridable via `.rsym.toml`
/// `[cache] ws_cache_warn_mb = ...`).
pub const DEFAULT_WS_CACHE_WARN_MB: u64 = 512;
/// Default global CAS + proc-macro cache warning threshold in MiB (overridable via `.rsym.toml`
/// `[cache] global_cache_warn_mb = ...`).
pub const DEFAULT_GLOBAL_CACHE_WARN_MB: u64 = 2048;

/// Metadata for an inactive version-isolated cache directory under `<ws>/.rsym/f*-s*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InactiveVersionDirInfo {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub files: usize,
}

/// Complete cache introspection report for a workspace and global CAS/proc-macro caches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheInfo {
    pub ws_root: PathBuf,
    pub rsym_root: PathBuf,
    pub active_world_dir: PathBuf,
    pub active_world_path: PathBuf,
    pub compat_dir_name: String,
    pub world_bytes: u64,
    pub ws_shards_total: usize,
    pub ws_shards_bytes: u64,
    pub ws_shards_referenced: usize,
    pub ws_shards_reclaimable: usize,
    pub ws_shards_reclaimable_bytes: u64,
    pub ws_lock_files: usize,
    pub inactive_version_dirs: Vec<InactiveVersionDirInfo>,
    pub legacy_root_bytes: u64,
    pub global_shards_dir: PathBuf,
    pub global_shards_total: usize,
    pub global_shards_bytes: u64,
    pub global_shards_referenced_by_ws: usize,
    pub global_lock_files: usize,
    pub pm_cache_dir: PathBuf,
    pub pm_cache_files: usize,
    pub pm_cache_bytes: u64,
    pub ws_total_bytes: u64,
    pub ws_reclaimable_bytes: u64,
    pub ws_cache_warn_mb: u64,
    pub global_cache_warn_mb: u64,
    pub cache_over_budget: bool,
    pub cache_budget_warning: Option<String>,
    pub last_built_unix_secs: Option<u64>,
    pub compatibility: IndexCompatibilityReport,
}

/// High-level workspace index status summary (for `rsym status` / tooling).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStatusInfo {
    pub ws_root: PathBuf,
    pub world_path: PathBuf,
    pub format_version: u32,
    pub semantic_version: u32,
    pub compat_dir: String,
    pub compatibility: IndexCompatibilityReport,
    pub crates_total: Option<u32>,
    pub ws_crates: Option<u32>,
    pub ws_files: Option<u32>,
    pub world_bytes: Option<u64>,
    pub config_source: Option<ConfigIntentSource>,
    pub cache_over_budget: bool,
    pub ws_reclaimable_bytes: u64,
}

/// Options governing [`run_cache_gc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcOptions {
    pub dry_run: bool,
    pub include_global: bool,
    pub max_bytes: Option<u64>,
    pub max_age_secs: Option<u64>,
    pub min_age_secs: u64,
}

impl Default for GcOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            include_global: false,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: DEFAULT_GC_MIN_AGE_SECS,
        }
    }
}

/// Summary of items removed (or eligible for removal under `dry_run`) by [`run_cache_gc`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcReport {
    pub dry_run: bool,
    pub ws_shards_removed: usize,
    pub ws_shards_bytes_freed: u64,
    pub ws_locks_removed: usize,
    pub inactive_dirs_removed: usize,
    pub inactive_dirs_bytes_freed: u64,
    pub legacy_files_removed: usize,
    pub legacy_bytes_freed: u64,
    pub global_shards_removed: usize,
    pub global_shards_bytes_freed: u64,
    pub global_locks_removed: usize,
    pub pm_cache_removed: usize,
    pub pm_cache_bytes_freed: u64,
    pub total_bytes_freed: u64,
    pub protected_active_shards: usize,
}

enum ActiveWorldShards {
    /// Active `world.ridx` opened cleanly; exact referenced `<hex>.ridx` filenames are known.
    Known(FxHashSet<String>),
    /// No `world.ridx` exists on disk.
    Absent,
    /// `world.ridx` exists but could not be opened/validated; refuse to prune active ws shards.
    Unreadable,
}

fn load_active_world_shards(world_path: &Path) -> ActiveWorldShards {
    let data_path = resolve_world_data_path(world_path);
    if !world_path.exists() && !data_path.exists() {
        return ActiveWorldShards::Absent;
    }
    let Ok(world) = MmapWorld::open(world_path) else {
        return ActiveWorldShards::Unreadable;
    };
    let mut set = FxHashSet::with_capacity_and_hasher(world.crates().len(), Default::default());
    for c in world.crates() {
        let hex = blake3::Hash::from(c.crate_blake3).to_hex();
        set.insert(format!("{hex}.ridx"));
    }
    ActiveWorldShards::Known(set)
}

fn age_secs_from(mtime: SystemTime, now: SystemTime) -> u64 {
    now.duration_since(mtime).map(|d| d.as_secs()).unwrap_or(0)
}

fn file_mtime(md: &fs::Metadata) -> SystemTime {
    md.modified().unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Recursively compute `(total_bytes, file_count, newest_mtime)` of `dir` without following symlinks.
fn dir_tree_stats(dir: &Path) -> (u64, usize, Option<SystemTime>) {
    let mut total_bytes = 0u64;
    let mut file_count = 0usize;
    let mut newest: Option<SystemTime> = fs::symlink_metadata(dir)
        .ok()
        .and_then(|m| m.modified().ok());
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = entry.path();
            if ft.is_dir() {
                if let Ok(md) = fs::symlink_metadata(&p)
                    && let Ok(mt) = md.modified()
                    && newest.is_none_or(|n| mt > n)
                {
                    newest = Some(mt);
                }
                stack.push(p);
            } else if ft.is_file()
                && let Ok(md) = fs::symlink_metadata(&p)
            {
                total_bytes = total_bytes.saturating_add(md.len());
                file_count += 1;
                if let Ok(mt) = md.modified()
                    && newest.is_none_or(|n| mt > n)
                {
                    newest = Some(mt);
                }
            }
        }
    }
    (total_bytes, file_count, newest)
}

fn is_legacy_rsym_root_artifact(name: &str) -> bool {
    matches!(
        name,
        "world.ridx"
            | "world.ridx.stamp"
            | "plan.json"
            | "plan.bin"
            | "degraded.cache.json"
            | "degraded-shared.ridx"
            | "shards"
    ) || (name.starts_with("world.") && name.ends_with(".snap.ridx"))
}

fn is_lock_file_currently_held(lock_path: &Path) -> bool {
    if !lock_path.is_file() {
        return false;
    }
    let Ok(file) = OpenOptions::new().read(true).write(true).open(lock_path) else {
        return true;
    };
    file.try_lock().is_err()
}

fn try_remove_unheld_lock(lock_path: &Path, dry_run: bool) -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(lock_path) else {
        return false;
    };
    if file.try_lock().is_err() {
        return false;
    }
    if dry_run {
        return true;
    }
    #[cfg(windows)]
    {
        // Windows forbids unlinking an open handle; release lock immediately before remove.
        drop(file);
        fs::remove_file(lock_path).is_ok()
    }
    #[cfg(not(windows))]
    {
        // Keep the exclusive flock held across `unlink(2)` on Unix to narrow the race window.
        let ok = fs::remove_file(lock_path).is_ok();
        drop(file);
        ok
    }
}

/// Inspect workspace-local, version-isolated, legacy, global CAS, and proc-macro disk caches.
pub fn inspect_cache_info(
    ws_root: &Path,
    world_path: &Path,
    global_shards_dir: &Path,
    pm_cache_dir: Option<&Path>,
    manifest_path: Option<&Path>,
    expected_include_std: Option<bool>,
    expected_cargo_cfg: Option<&CargoConfig>,
) -> CacheInfo {
    let active_world_dir = world_dir_for(world_path);
    let rsym_root = rsym_root_dir_for(world_path);
    let pm_dir = pm_cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(rsym_mbe::default_pm_cache_dir);

    let compatibility = check_index_compatibility(
        world_path,
        manifest_path,
        Some(ws_root),
        expected_include_std,
        false,
        expected_cargo_cfg,
        false,
    );

    let data_path = resolve_world_data_path(world_path);
    let world_bytes = fs::metadata(&data_path)
        .ok()
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());
    let last_built_unix_secs = compatibility
        .last_built_unix_secs
        .or_else(|| world_file_sig(world_path).map(|(_, sec, _)| sec));

    let active_shards = load_active_world_shards(world_path);

    // 1. Workspace shards + lock files in `<active_world_dir>/shards/`.
    let ws_shards_dir = active_world_dir.join("shards");
    let mut ws_shards_total = 0usize;
    let mut ws_shards_bytes = 0u64;
    let mut ws_shards_referenced = 0usize;
    let mut ws_shards_reclaimable = 0usize;
    let mut ws_shards_reclaimable_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(&ws_shards_dir) {
        for entry in rd.flatten() {
            if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if !name.ends_with(".ridx") && !name.ends_with(".tmp") {
                continue;
            }
            let len = entry.metadata().map_or(0, |m| m.len());
            if name.ends_with(".ridx") {
                ws_shards_total += 1;
                ws_shards_bytes = ws_shards_bytes.saturating_add(len);
                match &active_shards {
                    ActiveWorldShards::Known(set) if set.contains(name) => {
                        ws_shards_referenced += 1;
                    }
                    ActiveWorldShards::Known(_) | ActiveWorldShards::Absent => {
                        ws_shards_reclaimable += 1;
                        ws_shards_reclaimable_bytes =
                            ws_shards_reclaimable_bytes.saturating_add(len);
                    }
                    ActiveWorldShards::Unreadable => {}
                }
            } else {
                ws_shards_bytes = ws_shards_bytes.saturating_add(len);
                ws_shards_reclaimable += 1;
                ws_shards_reclaimable_bytes = ws_shards_reclaimable_bytes.saturating_add(len);
            }
        }
    }

    let ws_lock_files = count_lock_files(&ws_shards_dir.join(".locks"));

    // 2. Inactive version directories (`f*-s*`) and legacy root files inside `.rsym/`.
    let mut inactive_version_dirs = Vec::new();
    let mut legacy_root_bytes = 0u64;
    let canon_active_dir = canonicalize_clean(&active_world_dir);
    let canon_rsym_root = canonicalize_clean(&rsym_root);
    let is_rsym_dir = rsym_root.file_name() == Some(OsStr::new(".rsym"));
    let has_version_subdir_layout = is_rsym_dir && canon_rsym_root != canon_active_dir;
    if is_rsym_dir && let Ok(rd) = fs::read_dir(&rsym_root) {
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let path = entry.path();
            if ft.is_dir() && is_compat_dir_name(name) {
                if canonicalize_clean(&path) != canon_active_dir {
                    let (bytes, files, _) = dir_tree_stats(&path);
                    inactive_version_dirs.push(InactiveVersionDirInfo {
                        name: name.to_owned(),
                        path,
                        bytes,
                        files,
                    });
                }
            } else if has_version_subdir_layout && is_legacy_rsym_root_artifact(name) {
                if ft.is_dir() {
                    let (bytes, _, _) = dir_tree_stats(&path);
                    legacy_root_bytes = legacy_root_bytes.saturating_add(bytes);
                } else if ft.is_file() {
                    legacy_root_bytes =
                        legacy_root_bytes.saturating_add(entry.metadata().map_or(0, |m| m.len()));
                }
            }
        }
    }
    rsym_store::sort_unstable_by_cmp(&mut inactive_version_dirs, |a, b| a.name.cmp(&b.name));

    // 3. Global CAS shards + locks.
    let mut global_shards_total = 0usize;
    let mut global_shards_bytes = 0u64;
    let mut global_shards_referenced_by_ws = 0usize;
    if let Ok(rd) = fs::read_dir(global_shards_dir) {
        for entry in rd.flatten() {
            if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if !name.ends_with(".ridx") {
                continue;
            }
            global_shards_total += 1;
            global_shards_bytes =
                global_shards_bytes.saturating_add(entry.metadata().map_or(0, |m| m.len()));
            if let ActiveWorldShards::Known(ref set) = active_shards
                && set.contains(name)
            {
                global_shards_referenced_by_ws += 1;
            }
        }
    }
    let global_lock_files = count_lock_files(&global_shards_dir.join(".locks"));

    // 4. Proc-macro disk cache.
    let (pm_cache_bytes, pm_cache_files, _) = if pm_dir.is_dir() {
        dir_tree_stats(&pm_dir)
    } else {
        (0, 0, None)
    };

    // 5. Cache budget telemetry & reclaimable estimate.
    let inactive_dirs_bytes: u64 = inactive_version_dirs
        .iter()
        .fold(0u64, |acc, d| acc.saturating_add(d.bytes));
    let ws_total_bytes = world_bytes
        .saturating_add(ws_shards_bytes)
        .saturating_add(inactive_dirs_bytes)
        .saturating_add(legacy_root_bytes);
    let ws_reclaimable_bytes = ws_shards_reclaimable_bytes
        .saturating_add(inactive_dirs_bytes)
        .saturating_add(legacy_root_bytes);
    let cache_cfg = load_workspace_cache_config(ws_root);
    let ws_cache_warn_mb = cache_cfg
        .ws_cache_warn_mb
        .unwrap_or(DEFAULT_WS_CACHE_WARN_MB);
    let global_cache_warn_mb = cache_cfg
        .global_cache_warn_mb
        .unwrap_or(DEFAULT_GLOBAL_CACHE_WARN_MB);
    let ws_over =
        ws_cache_warn_mb > 0 && ws_total_bytes >= ws_cache_warn_mb.saturating_mul(1024 * 1024);
    let global_total_bytes = global_shards_bytes.saturating_add(pm_cache_bytes);
    let global_over = global_cache_warn_mb > 0
        && global_total_bytes >= global_cache_warn_mb.saturating_mul(1024 * 1024);
    let cache_over_budget = ws_over || global_over;
    let cache_budget_warning = if cache_over_budget {
        let mut parts = Vec::new();
        if ws_over {
            parts.push(format!(
                "workspace cache {:.1} MiB exceeds ws_cache_warn_mb={} MiB ({:.1} MiB reclaimable via `rsym cache gc`)",
                ws_total_bytes as f64 / (1024.0 * 1024.0),
                ws_cache_warn_mb,
                ws_reclaimable_bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        if global_over {
            parts.push(format!(
                "global cache {:.1} MiB exceeds global_cache_warn_mb={} MiB (reclaim via `rsym cache gc --global --max-mb {}`)",
                global_total_bytes as f64 / (1024.0 * 1024.0),
                global_cache_warn_mb,
                global_cache_warn_mb / 2,
            ));
        }
        Some(parts.join("; "))
    } else {
        None
    };

    CacheInfo {
        ws_root: ws_root.to_path_buf(),
        rsym_root,
        active_world_dir,
        active_world_path: world_path.to_path_buf(),
        compat_dir_name: compat_dir_name(),
        world_bytes,
        ws_shards_total,
        ws_shards_bytes,
        ws_shards_referenced,
        ws_shards_reclaimable,
        ws_shards_reclaimable_bytes,
        ws_lock_files,
        inactive_version_dirs,
        legacy_root_bytes,
        global_shards_dir: global_shards_dir.to_path_buf(),
        global_shards_total,
        global_shards_bytes,
        global_shards_referenced_by_ws,
        global_lock_files,
        pm_cache_dir: pm_dir,
        pm_cache_files,
        pm_cache_bytes,
        ws_total_bytes,
        ws_reclaimable_bytes,
        ws_cache_warn_mb,
        global_cache_warn_mb,
        cache_over_budget,
        cache_budget_warning,
        last_built_unix_secs,
        compatibility,
    }
}

/// Inspect high-level index status (compatibility, crate/file counts, active config source).
pub fn inspect_index_status(
    ws_root: &Path,
    world_path: &Path,
    manifest_path: Option<&Path>,
    expected_include_std: Option<bool>,
    require_proc_macros: bool,
    expected_cargo_cfg: Option<&CargoConfig>,
    verify_shards_deep: bool,
) -> IndexStatusInfo {
    let compatibility = check_index_compatibility(
        world_path,
        manifest_path,
        Some(ws_root),
        expected_include_std,
        require_proc_macros,
        expected_cargo_cfg,
        verify_shards_deep,
    );
    let rsym_root = rsym_root_dir_for(world_path);
    let config_source = load_workspace_config_state(&rsym_root).map(|s| s.source);
    let (crates_total, ws_crates, ws_files, world_bytes) = match MmapWorld::open(world_path) {
        Ok(w) => {
            let h = w.header();
            (
                Some(h.num_crates),
                Some(h.num_ws_crates),
                Some(h.num_ws_files),
                Some(w.byte_len() as u64),
            )
        }
        Err(_) => (None, None, None, None),
    };
    let active_world_dir = world_dir_for(world_path);
    let active_shards = load_active_world_shards(world_path);
    let mut ws_shards_bytes = 0u64;
    let mut ws_reclaimable_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(active_world_dir.join("shards")) {
        for entry in rd.flatten() {
            if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if !name.ends_with(".ridx") && !name.ends_with(".tmp") {
                continue;
            }
            let len = entry.metadata().map_or(0, |m| m.len());
            ws_shards_bytes = ws_shards_bytes.saturating_add(len);
            if name.ends_with(".tmp")
                || matches!(&active_shards, ActiveWorldShards::Known(set) if !set.contains(name))
                || matches!(&active_shards, ActiveWorldShards::Absent)
            {
                ws_reclaimable_bytes = ws_reclaimable_bytes.saturating_add(len);
            }
        }
    }
    let cache_cfg = load_workspace_cache_config(ws_root);
    let ws_cache_warn_mb = cache_cfg
        .ws_cache_warn_mb
        .unwrap_or(DEFAULT_WS_CACHE_WARN_MB);
    let ws_total = world_bytes.unwrap_or(0).saturating_add(ws_shards_bytes);
    let cache_over_budget =
        ws_cache_warn_mb > 0 && ws_total >= ws_cache_warn_mb.saturating_mul(1024 * 1024);

    IndexStatusInfo {
        ws_root: ws_root.to_path_buf(),
        world_path: world_path.to_path_buf(),
        format_version: FORMAT_VERSION,
        semantic_version: SEMANTIC_VERSION,
        compat_dir: compat_dir_name(),
        compatibility,
        crates_total,
        ws_crates,
        ws_files,
        world_bytes,
        config_source,
        cache_over_budget,
        ws_reclaimable_bytes,
    }
}

fn count_lock_files(locks_dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(locks_dir) else {
        return 0;
    };
    let mut count = 0usize;
    for entry in rd.flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_file())
            && entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(".lock"))
        {
            count += 1;
        }
    }
    count
}

fn prune_lock_dir(locks_dir: &Path, now: SystemTime, min_age_secs: u64, dry_run: bool) -> usize {
    let Ok(rd) = fs::read_dir(locks_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
            continue;
        }
        let fname = entry.file_name();
        if !fname.to_str().is_some_and(|n| n.ends_with(".lock")) {
            continue;
        }
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else {
            continue;
        };
        if age_secs_from(file_mtime(&md), now) < min_age_secs {
            continue;
        }
        if try_remove_unheld_lock(&path, dry_run) {
            removed += 1;
        }
    }
    removed
}

/// Safely garbage-collect unreferenced workspace shards, orphan `.lock` files, inactive version
/// directories, legacy pre-v1 artifacts, and (optionally) global CAS & proc-macro cache entries.
///
/// Safety invariants:
/// - NEVER removes any shard referenced by the currently active `world.ridx` (or Windows pointer).
/// - NEVER removes any file/directory newer than `opts.min_age_secs`.
/// - NEVER removes held `.lock` files, `index.lock`, `.gitignore`, `CACHEDIR.TAG`, or `config-state.json`.
/// - NEVER prunes global CAS / `pm-cache` unless `include_global`, `max_bytes`, or `max_age_secs` is set.
/// - NEVER touches unrelated directories (e.g. `.orvek/`).
pub fn run_cache_gc(
    world_path: &Path,
    global_shards_dir: &Path,
    pm_cache_dir: Option<&Path>,
    opts: &GcOptions,
) -> io::Result<GcReport> {
    let now = SystemTime::now();
    let active_world_dir = world_dir_for(world_path);
    let rsym_root = rsym_root_dir_for(world_path);
    let pm_dir = pm_cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(rsym_mbe::default_pm_cache_dir);

    let active_shards = load_active_world_shards(world_path);
    let mut report = GcReport {
        dry_run: opts.dry_run,
        protected_active_shards: match &active_shards {
            ActiveWorldShards::Known(set) => set.len(),
            ActiveWorldShards::Absent | ActiveWorldShards::Unreadable => 0,
        },
        ..Default::default()
    };

    // 1. Workspace unreferenced shards + orphan `.tmp` files + orphan `.lock` files.
    let ws_shards_dir = active_world_dir.join("shards");
    if let Ok(rd) = fs::read_dir(&ws_shards_dir) {
        for entry in rd.flatten() {
            if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let is_ridx = name.ends_with(".ridx");
            let is_tmp = name.ends_with(".tmp");
            if !is_ridx && !is_tmp {
                continue;
            }
            if is_ridx {
                match &active_shards {
                    ActiveWorldShards::Known(set) if set.contains(name) => continue,
                    ActiveWorldShards::Unreadable => continue,
                    ActiveWorldShards::Known(_) | ActiveWorldShards::Absent => {}
                }
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else {
                continue;
            };
            if age_secs_from(file_mtime(&md), now) < opts.min_age_secs {
                continue;
            }
            let len = md.len();
            if opts.dry_run || fs::remove_file(&path).is_ok() {
                report.ws_shards_removed += 1;
                report.ws_shards_bytes_freed = report.ws_shards_bytes_freed.saturating_add(len);
            }
        }
    }
    report.ws_locks_removed = prune_lock_dir(
        &ws_shards_dir.join(".locks"),
        now,
        opts.min_age_secs,
        opts.dry_run,
    );

    // 2. Inactive version dirs (`f*-s*`) and legacy root files inside `.rsym/`.
    let canon_active_dir = canonicalize_clean(&active_world_dir);
    let canon_rsym_root = canonicalize_clean(&rsym_root);
    let is_rsym_dir = rsym_root.file_name() == Some(OsStr::new(".rsym"));
    let has_version_subdir_layout = is_rsym_dir && canon_rsym_root != canon_active_dir;
    let legacy_root_lock_held =
        has_version_subdir_layout && is_lock_file_currently_held(&rsym_root.join("index.lock"));
    if is_rsym_dir && let Ok(rd) = fs::read_dir(&rsym_root) {
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let path = entry.path();
            if ft.is_dir() && is_compat_dir_name(name) {
                if canonicalize_clean(&path) == canon_active_dir {
                    continue;
                }
                if is_lock_file_currently_held(&path.join("index.lock")) {
                    continue;
                }
                let (bytes, _files, newest) = dir_tree_stats(&path);
                let age = newest.map_or(u64::MAX, |mt| age_secs_from(mt, now));
                if age < opts.min_age_secs {
                    continue;
                }
                if opts.dry_run || fs::remove_dir_all(&path).is_ok() {
                    report.inactive_dirs_removed += 1;
                    report.inactive_dirs_bytes_freed =
                        report.inactive_dirs_bytes_freed.saturating_add(bytes);
                }
            } else if has_version_subdir_layout
                && !legacy_root_lock_held
                && is_legacy_rsym_root_artifact(name)
            {
                if ft.is_dir() {
                    let (bytes, files, newest) = dir_tree_stats(&path);
                    let age = newest.map_or(u64::MAX, |mt| age_secs_from(mt, now));
                    if age < opts.min_age_secs {
                        continue;
                    }
                    if opts.dry_run || fs::remove_dir_all(&path).is_ok() {
                        report.legacy_files_removed += files.max(1);
                        report.legacy_bytes_freed = report.legacy_bytes_freed.saturating_add(bytes);
                    }
                } else if ft.is_file() {
                    let Ok(md) = fs::symlink_metadata(&path) else {
                        continue;
                    };
                    if age_secs_from(file_mtime(&md), now) < opts.min_age_secs {
                        continue;
                    }
                    let len = md.len();
                    if opts.dry_run || fs::remove_file(&path).is_ok() {
                        report.legacy_files_removed += 1;
                        report.legacy_bytes_freed = report.legacy_bytes_freed.saturating_add(len);
                    }
                }
            }
        }
    }

    // 3. Global CAS (`~/.cache/rsym/shards/`) and `pm-cache` (ONLY when explicitly opted in
    //    or bounded via `max_bytes` / `max_age_secs`).
    let should_prune_global =
        opts.include_global || opts.max_bytes.is_some() || opts.max_age_secs.is_some();
    if should_prune_global {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum GlobalKind {
            Shard,
            PmCache,
        }
        struct GlobalEntry {
            path: PathBuf,
            len: u64,
            mtime: SystemTime,
            protected: bool,
            kind: GlobalKind,
        }

        let mut entries: Vec<GlobalEntry> = Vec::new();
        let mut total_global_bytes = 0u64;

        if let Ok(rd) = fs::read_dir(global_shards_dir) {
            for entry in rd.flatten() {
                if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                    continue;
                }
                let fname = entry.file_name();
                let Some(name) = fname.to_str() else {
                    continue;
                };
                if !name.ends_with(".ridx") && !name.ends_with(".tmp") {
                    continue;
                }
                let path = entry.path();
                let Ok(md) = fs::symlink_metadata(&path) else {
                    continue;
                };
                let len = md.len();
                let mtime = file_mtime(&md);
                total_global_bytes = total_global_bytes.saturating_add(len);
                let active_protected = name.ends_with(".ridx")
                    && match &active_shards {
                        ActiveWorldShards::Known(set) => set.contains(name),
                        ActiveWorldShards::Unreadable => true,
                        ActiveWorldShards::Absent => false,
                    };
                let age_protected = age_secs_from(mtime, now) < opts.min_age_secs;
                entries.push(GlobalEntry {
                    path,
                    len,
                    mtime,
                    protected: active_protected || age_protected,
                    kind: GlobalKind::Shard,
                });
            }
        }

        if let Ok(rd) = fs::read_dir(&pm_dir) {
            for entry in rd.flatten() {
                if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                    continue;
                }
                let fname = entry.file_name();
                if !fname
                    .to_str()
                    .is_some_and(|n| n.ends_with(".rs") || n.ends_with(".tmp"))
                {
                    continue;
                }
                let path = entry.path();
                let Ok(md) = fs::symlink_metadata(&path) else {
                    continue;
                };
                let len = md.len();
                let mtime = file_mtime(&md);
                total_global_bytes = total_global_bytes.saturating_add(len);
                let age_protected = age_secs_from(mtime, now) < opts.min_age_secs;
                entries.push(GlobalEntry {
                    path,
                    len,
                    mtime,
                    protected: age_protected,
                    kind: GlobalKind::PmCache,
                });
            }
        }

        // Oldest mtime first for deterministic LRU eviction.
        rsym_store::sort_unstable_by_cmp(&mut entries, |a, b| {
            a.mtime.cmp(&b.mtime).then_with(|| a.path.cmp(&b.path))
        });

        let evict_all_unprotected =
            opts.include_global && opts.max_bytes.is_none() && opts.max_age_secs.is_none();
        let mut evicted = vec![false; entries.len()];

        // Pass 1: age-based eviction (or full unprotected sweep when only `include_global` is set).
        for (idx, item) in entries.iter().enumerate() {
            if item.protected {
                continue;
            }
            let by_age = opts
                .max_age_secs
                .is_some_and(|max_age| age_secs_from(item.mtime, now) >= max_age);
            if (evict_all_unprotected || by_age)
                && (opts.dry_run || fs::remove_file(&item.path).is_ok())
            {
                evicted[idx] = true;
                total_global_bytes = total_global_bytes.saturating_sub(item.len);
                match item.kind {
                    GlobalKind::Shard => {
                        report.global_shards_removed += 1;
                        report.global_shards_bytes_freed =
                            report.global_shards_bytes_freed.saturating_add(item.len);
                    }
                    GlobalKind::PmCache => {
                        report.pm_cache_removed += 1;
                        report.pm_cache_bytes_freed =
                            report.pm_cache_bytes_freed.saturating_add(item.len);
                    }
                }
            }
        }

        // Pass 2: oldest-first size cap eviction until `total_global_bytes <= max_bytes`.
        if let Some(max_bytes) = opts.max_bytes {
            for (idx, item) in entries.iter().enumerate() {
                if total_global_bytes <= max_bytes {
                    break;
                }
                if evicted[idx] || item.protected {
                    continue;
                }
                if opts.dry_run || fs::remove_file(&item.path).is_ok() {
                    evicted[idx] = true;
                    total_global_bytes = total_global_bytes.saturating_sub(item.len);
                    match item.kind {
                        GlobalKind::Shard => {
                            report.global_shards_removed += 1;
                            report.global_shards_bytes_freed =
                                report.global_shards_bytes_freed.saturating_add(item.len);
                        }
                        GlobalKind::PmCache => {
                            report.pm_cache_removed += 1;
                            report.pm_cache_bytes_freed =
                                report.pm_cache_bytes_freed.saturating_add(item.len);
                        }
                    }
                }
            }
        }

        report.global_locks_removed = prune_lock_dir(
            &global_shards_dir.join(".locks"),
            now,
            opts.min_age_secs,
            opts.dry_run,
        );
    }

    report.total_bytes_freed = report
        .ws_shards_bytes_freed
        .saturating_add(report.inactive_dirs_bytes_freed)
        .saturating_add(report.legacy_bytes_freed)
        .saturating_add(report.global_shards_bytes_freed)
        .saturating_add(report.pm_cache_bytes_freed);

    Ok(report)
}

/// Safe, strictly workspace-local orphan shard/lock cleanup confined exclusively to the active
fn is_real_non_symlink_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|md| !md.file_type().is_symlink() && md.file_type().is_dir())
}

fn is_real_non_symlink_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|md| !md.file_type().is_symlink() && md.file_type().is_file())
}

/// Verify that `world_path` is literally `<canon(ws_root)>/.rsym/f<F>-s<S>/world.ridx` with ZERO
/// symlink redirections at `.rsym/`, `f<F>-s<S>/`, or `world.ridx`.
///
/// Only `ws_root` itself is canonicalized (supporting workspace aliases such as `/tmp` ->
/// `/private/tmp` on macOS); every segment below `ws_root` is constructed lexically and checked
/// via `symlink_metadata` so an isomorphic symlink `<ws>/.rsym/f1-s1 -> <other>/.rsym/f1-s1`
/// can NEVER pass ownership verification.
fn verify_owned_non_symlink_world_dir(ws_root: &Path, world_path: &Path) -> Option<PathBuf> {
    let canon_root = canonicalize_clean(ws_root);
    if !canon_root.is_dir() {
        return None;
    }
    let expected_rsym = canon_root.join(".rsym");
    let expected_ver = expected_rsym.join(compat_dir_name());
    let expected_world = expected_ver.join("world.ridx");

    if !is_real_non_symlink_dir(&expected_rsym)
        || !is_real_non_symlink_dir(&expected_ver)
        || !is_real_non_symlink_file(&expected_world)
    {
        return None;
    }
    if !is_real_non_symlink_file(world_path) {
        return None;
    }
    let world_dir = world_path.parent().filter(|p| !p.as_os_str().is_empty())?;
    let rsym_dir = world_dir.parent().filter(|p| !p.as_os_str().is_empty())?;
    if !is_real_non_symlink_dir(world_dir) || !is_real_non_symlink_dir(rsym_dir) {
        return None;
    }
    if canonicalize_clean(world_path) != expected_world
        || canonicalize_clean(world_dir) != expected_ver
    {
        return None;
    }
    Some(expected_ver)
}

/// Strictly verify that `world_path` is an existing, readable, current-version `world.ridx`
/// owned by a real workspace at its default version-isolated `<ws>/.rsym/f<F>-s<S>/world.ridx`
/// location (and, when `expected_ws_root` is provided, matches that workspace).
///
/// Returns `(world, verified_version_dir)` where `verified_version_dir` is the exact canonical,
/// non-symlink `<canon(ws_root)>/.rsym/f<F>-s<S>` directory safe for workspace-local cleanup.
///
/// Rejects:
/// - Missing or unreadable `world.ridx` (fail-closed: never prune shards without live index)
/// - Custom `--world` paths outside `<ws>/.rsym/f<F>-s<S>/`
/// - Shared or copied directories that merely mimic the `.rsym/f<F>-s<S>/` naming shape whose
///   recorded `world.workspace_root()` does not own that directory
/// - Any symlink redirection at `.rsym/`, `f<F>-s<S>/`, or `world.ridx` (including isomorphic
///   symlinks pointing to another workspace's `.rsym/f<F>-s<S>/`)
pub fn open_verified_owned_workspace_world(
    world_path: &Path,
    expected_ws_root: Option<&Path>,
) -> Option<(MmapWorld, PathBuf)> {
    if !is_real_non_symlink_file(world_path) {
        return None;
    }
    let world = MmapWorld::open(world_path).ok()?;
    if world.format_version() != FORMAT_VERSION || world.semantic_version() != SEMANTIC_VERSION {
        return None;
    }
    let indexed_raw = world.workspace_root();
    if indexed_raw.is_empty() {
        return None;
    }
    let indexed_root = Path::new(indexed_raw);
    if !indexed_root.is_dir() {
        return None;
    }
    let verified_dir = if let Some(ws_root) = expected_ws_root {
        if crate::compat::workspace_root_matches(&world, ws_root, Some(ws_root)).is_err() {
            return None;
        }
        verify_owned_non_symlink_world_dir(ws_root, world_path)?
    } else if let Some(dir) = verify_owned_non_symlink_world_dir(indexed_root, world_path) {
        dir
    } else {
        world.crates().iter().find_map(|c| {
            if c.is_workspace == 0 {
                return None;
            }
            let cp = world.str_at(c.root_path_off);
            if cp.is_empty() {
                return None;
            }
            verify_owned_non_symlink_world_dir(Path::new(cp), world_path)
        })?
    };
    Some((world, verified_dir))
}

/// Returns `true` iff `world_path` passes full real-workspace ownership verification via
/// [`open_verified_owned_workspace_world`].
pub fn is_owned_default_workspace_world(
    world_path: &Path,
    expected_ws_root: Option<&Path>,
) -> bool {
    open_verified_owned_workspace_world(world_path, expected_ws_root).is_some()
}

/// Safe, workspace-local orphan shard/lock cleanup restricted strictly to the active
/// version directory (`<ws>/.rsym/f<F>-s<S>/shards/`).
///
/// Designed for idle background maintenance (e.g. `rsym-lsp` idle timer):
/// - Fails closed unless `world_path` passes [`open_verified_owned_workspace_world`] (exists,
///   opens cleanly, and is owned by its recorded workspace's non-symlink `<ws>/.rsym/f<F>-s<S>/world.ridx`)
/// - NEVER follows symlinks at `.rsym/`, `f<F>-s<S>/`, `world.ridx`, `shards/`, `.locks/`, or entries
/// - NEVER runs on custom `--world` paths, missing `world.ridx`, or unrelated shared dirs
/// - NEVER touches active shards referenced by `world.ridx`
/// - NEVER touches held `.lock` files or anything newer than `min_age_secs`
/// - NEVER touches other version directories (`f*-s*`), legacy root files, or global CAS / `pm-cache`
pub fn run_workspace_orphan_gc(world_path: &Path, min_age_secs: u64) -> io::Result<GcReport> {
    let Some((world, active_world_dir)) = open_verified_owned_workspace_world(world_path, None)
    else {
        return Ok(GcReport::default());
    };
    let now = SystemTime::now();
    let mut protected: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(world.crates().len(), Default::default());
    for c in world.crates() {
        let hex = blake3::Hash::from(c.crate_blake3).to_hex();
        protected.insert(format!("{hex}.ridx"));
    }
    let mut report = GcReport {
        dry_run: false,
        protected_active_shards: protected.len(),
        ..Default::default()
    };

    let ws_shards_dir = active_world_dir.join("shards");
    if is_real_non_symlink_dir(&ws_shards_dir)
        && let Ok(rd) = fs::read_dir(&ws_shards_dir)
    {
        for entry in rd.flatten() {
            if !entry
                .file_type()
                .is_ok_and(|ft| !ft.is_symlink() && ft.is_file())
            {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let is_ridx = name.ends_with(".ridx");
            let is_tmp = name.ends_with(".tmp");
            if !is_ridx && !is_tmp {
                continue;
            }
            if is_ridx && protected.contains(name) {
                continue;
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else {
                continue;
            };
            if md.file_type().is_symlink() || !md.file_type().is_file() {
                continue;
            }
            if age_secs_from(file_mtime(&md), now) < min_age_secs {
                continue;
            }
            let len = md.len();
            if fs::remove_file(&path).is_ok() {
                report.ws_shards_removed += 1;
                report.ws_shards_bytes_freed = report.ws_shards_bytes_freed.saturating_add(len);
            }
        }
    }
    let locks_dir = ws_shards_dir.join(".locks");
    if is_real_non_symlink_dir(&ws_shards_dir) && is_real_non_symlink_dir(&locks_dir) {
        report.ws_locks_removed = prune_lock_dir(&locks_dir, now, min_age_secs, false);
    }
    report.total_bytes_freed = report.ws_shards_bytes_freed;
    Ok(report)
}
