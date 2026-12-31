//! Streaming Cargo workspace + sysroot discovery, single-pass `SkeletonOnly` extractor,
//! content-addressed CAS shard writer, and merged `world.ridx` (v1) builder.

pub mod cache_gc;
pub mod compat;
pub mod config_state;
pub mod discovery;
pub mod extract;
mod incremental;
mod plan;
pub mod plan_bin;
pub mod project_discover;
pub mod shard;
mod stamp;
pub mod world;

#[cfg(test)]
mod tests;

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rsym_store::{
    CasFileLock, FORMAT_VERSION, MmapWorld, SEMANTIC_VERSION, canonicalize_clean, world_file_sig,
};

pub use crate::cache_gc::{
    CacheInfo, DEFAULT_GC_MIN_AGE_SECS, DEFAULT_GLOBAL_CACHE_WARN_MB, DEFAULT_WS_CACHE_WARN_MB,
    GcOptions, GcReport, InactiveVersionDirInfo, IndexStatusInfo, inspect_cache_info,
    inspect_index_status, is_owned_default_workspace_world, open_verified_owned_workspace_world,
    run_cache_gc, run_workspace_orphan_gc,
};
pub use crate::compat::{
    IncompatibleReason, IncompleteReason, IndexCompatibility, IndexCompatibilityReport,
    StaleReason, UnverifiableReason, check_index_compatibility,
    check_index_compatibility_with_shards_dir,
};
pub use crate::config_state::{
    CONFIG_STATE_VERSION, ConfigIntentSource, EffectiveIndexConfig, WorkspaceConfigState,
    config_state_path, load_workspace_config_state, resolve_effective_index_config,
    save_workspace_config_state,
};
pub use crate::discovery::{
    CargoConfig, DirectDepSpec, DiscoveredCrate, IndexCompleteness, IndexErrorCategory,
    WorkspaceCacheConfig, WsCrateManifestSnapshot, classify_index_error,
    discover_sysroot_library_dir_for, load_workspace_cache_config, load_workspace_rsym_toml,
    resolve_cargo_config_with_file, sanitize_error_summary, stale_full_manifest_still_valid,
};
use crate::plan::IndexPlan;
pub use crate::plan::{
    DirSig, FileSig, IncrementalFallbackReason, PLAN_VERSION, PlanDiagnostics,
    inspect_plan_diagnostics,
};
pub use crate::plan_bin::PLAN_BIN_VERSION;
pub use crate::project_discover::{
    DiscoveredProject, PROJECT_MANIFEST_NAMES, discover_projects_for_search_roots,
    find_enclosing_project_manifest, is_project_manifest_name, is_rust_project_json_name,
    manifest_in_dir, normalize_lexical_path, resolve_explicit_manifest_project,
    resolve_linked_projects, resolve_manifest_or_default,
};
pub use rsym_mbe::{PM_CACHE_VERSION, default_pm_cache_dir};

#[cfg(test)]
pub(crate) use crate::incremental::try_incremental_refresh_locked_impl;
pub(crate) use crate::incremental::{
    index_workspace_locked, refresh_workspace_incremental_impl,
    try_incremental_refresh_locked_with_reason,
};
pub use crate::stamp::{
    STAMP_MAGIC, STAMP_VERSION, WorldStampAudit, audit_world_stamp, current_toolchain_fingerprint,
    is_world_fresh, is_world_fresh_for_config, is_world_fresh_for_opts,
    world_non_ws_shards_present, world_required_shards_valid,
};
pub(crate) use crate::stamp::{
    collect_direct_path_dep_watch_files, resolve_manifest_file, stat_dir_sig, stat_file_sig,
    world_stamp_path,
};

#[inline]
pub(crate) fn purge_allocator() {
    #[cfg(not(test))]
    rsym_store::mimalloc_collect();
}

/// Configuration for indexing a Cargo workspace (and optional sysroot `std`) into
/// content-addressed per-crate `.ridx` shards + a merged `world.ridx`.
#[derive(Debug, Clone, Default)]
pub struct IndexOptions {
    /// Path to the workspace `Cargo.toml` (or workspace directory containing `Cargo.toml`).
    pub manifest_path: PathBuf,
    /// Output path for merged `world.ridx`.
    pub world_path: PathBuf,
    /// Content-addressed shard cache directory (`<hex>.ridx` + `.locks/`).
    pub shards_dir: PathBuf,
    /// Whether to also discover and index sysroot `core`, `alloc`, `std`, and `proc_macro`.
    pub include_std: bool,
    /// Number of worker threads (`0` = automatic bounded parallelism).
    pub threads: usize,
    /// Whether to load already-compiled proc-macro dylibs from `<ws>/target/` via sysroot
    /// `rust-analyzer-proc-macro-srv`. Defaults to `false` (explicit opt-in for trusted workspaces).
    pub allow_proc_macros: bool,
    /// Single-active-config target triple and Cargo feature selection.
    pub cargo_cfg: CargoConfig,
}

/// Active `rustc` binary path honoring non-empty `$RUSTC` uniformly across toolchain fingerprinting,
/// sysroot discovery, host triple probing, and `rustc --print cfg`.
pub(crate) fn active_rustc_cmd() -> OsString {
    std::env::var_os("RUSTC")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("rustc"))
}

/// Canonicalized workspace directory derived from `manifest_path` (a `Cargo.toml` or workspace dir).
pub(crate) fn canonical_manifest_dir(manifest_path: &Path) -> PathBuf {
    let raw_dir = if manifest_path.is_dir() {
        manifest_path
    } else {
        manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    };
    canonicalize_clean(raw_dir)
}

/// Read the active `CargoConfig` recorded in `<world_dir>/plan.json`, if present.
pub fn read_plan_cargo_config(world_path: &Path) -> Option<CargoConfig> {
    IndexPlan::load_identity(world_path).map(|p| p.cargo_cfg)
}

/// Lightweight verified metadata extracted from `.rsym/plan.json` for a world matching
/// the caller's exact configuration, toolchain, and `world.ridx` signature.
#[derive(Debug, Clone)]
pub struct VerifiedWorldPlan {
    pub host_cfg_raw: Option<String>,
    /// `(crate_id, resolved_features)` for workspace crates only (compact, < 2 KiB).
    pub ws_crate_features: Vec<(u16, Vec<String>)>,
    /// Canonical workspace manifest entry points & direct dependencies captured at index time.
    pub ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
}

/// Outcome of validating an on-disk `world.ridx` against a requested client configuration.
#[derive(Debug, Clone)]
pub enum WorldIdentityCheck {
    /// `world.ridx` matches the exact config, toolchain, format/semantic version, and file sig.
    Compatible {
        world_sig: (u64, u64, u32),
        plan: Option<VerifiedWorldPlan>,
    },
    /// `world.ridx` is absent or mid-publish (`plan.json`/`stamp` still references an older `world_sig`).
    PendingOrMissing,
    /// `world.ridx`'s companion `plan.json` or `world.ridx.stamp` matches `world_sig` and
    /// definitively belongs to a different config/toolchain/std/version.
    Incompatible { world_sig: (u64, u64, u32) },
}

/// Read lightweight cfg/feature metadata from `<world_dir>/plan.json` if its `world_sig` matches
/// the current on-disk `world.ridx` (streams via 8 KiB `BufReader`, zero file-list allocation).
pub fn read_verified_world_plan(world_path: &Path) -> Option<VerifiedWorldPlan> {
    let cur_sig = world_file_sig(world_path)?;
    read_verified_world_plan_for_sig(world_path, cur_sig)
}

/// Read lightweight cfg/feature metadata from `<world_dir>/plan.json` ONLY when its `world_sig`
/// matches `expected_sig` (the exact `world.ridx` signature opened by the caller's `NavEngine`).
/// Prevents multi-client config poisoning when another client overwrites `.rsym/world.ridx` and
/// `.rsym/plan.json` with different Cargo features or `--target`.
pub fn read_verified_world_plan_for_sig(
    world_path: &Path,
    expected_sig: (u64, u64, u32),
) -> Option<VerifiedWorldPlan> {
    IndexPlan::load_cfg_only(world_path, expected_sig)
}

/// Validate that on-disk `world.ridx` matches the requested `(include_std, require_proc_macros,
/// cargo_cfg, toolchain_fp)` AND that its companion `plan.json` / `world.ridx.stamp` matches the
/// exact `world.ridx` file signature (preventing cross-config poisoning and mid-publish race loads).
///
/// Uses streaming header-only `PlanIdentityHeader` parsing (`< 1 KiB` heap) so warm LSP startup
/// and external-reload checks never inflate long-lived daemon RSS.
pub fn check_world_identity(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    require_proc_macros: bool,
    cargo_cfg: &CargoConfig,
) -> WorldIdentityCheck {
    let Some(cur_sig) = world_file_sig(world_path) else {
        return WorldIdentityCheck::PendingOrMissing;
    };
    let manifest_file = resolve_manifest_file(manifest_path);
    if !manifest_file.is_file() {
        return WorldIdentityCheck::Incompatible { world_sig: cur_sig };
    }
    match MmapWorld::open(world_path) {
        Ok(world) => {
            if world.semantic_version() != SEMANTIC_VERSION
                || crate::compat::workspace_root_matches(&world, &manifest_file, None).is_err()
            {
                return WorldIdentityCheck::Incompatible { world_sig: cur_sig };
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return WorldIdentityCheck::PendingOrMissing;
        }
        Err(_) => {
            return WorldIdentityCheck::Incompatible { world_sig: cur_sig };
        }
    }
    let expected_tc = current_toolchain_fingerprint(&manifest_file);
    let norm_cfg = cargo_cfg.normalized();

    if let Some(plan) = IndexPlan::load_identity(world_path) {
        if plan.world_sig == cur_sig {
            let compatible = plan.format_version == FORMAT_VERSION
                && plan.semantic_version == SEMANTIC_VERSION
                && plan.include_std == include_std
                && (!require_proc_macros || plan.allow_proc_macros)
                && plan.cargo_cfg.normalized() == norm_cfg
                && plan.toolchain_fp == expected_tc;
            if compatible {
                return WorldIdentityCheck::Compatible {
                    world_sig: cur_sig,
                    plan: Some(plan.into_verified_world_plan()),
                };
            }
            return WorldIdentityCheck::Incompatible { world_sig: cur_sig };
        }
        // `plan.json` still references a different `world_sig` (mid-publish race window!).
        // Check whether `world.ridx.stamp` already names `cur_sig` with an incompatible config;
        // otherwise report PendingOrMissing so the caller keeps its current engine and retries.
        return match check_stamp_header_identity(
            world_path,
            cur_sig,
            include_std,
            require_proc_macros,
            &norm_cfg,
            &expected_tc,
        ) {
            WorldIdentityCheck::Incompatible { world_sig } => {
                WorldIdentityCheck::Incompatible { world_sig }
            }
            _ => WorldIdentityCheck::PendingOrMissing,
        };
    }

    // `plan.json` is absent (discarded or deleted): validate strictly against `world.ridx.stamp`.
    check_stamp_header_identity(
        world_path,
        cur_sig,
        include_std,
        require_proc_macros,
        &norm_cfg,
        &expected_tc,
    )
}

fn check_stamp_header_identity(
    world_path: &Path,
    cur_sig: (u64, u64, u32),
    include_std: bool,
    require_proc_macros: bool,
    norm_cfg: &CargoConfig,
    expected_tc: &str,
) -> WorldIdentityCheck {
    let Ok(text) = fs::read_to_string(world_stamp_path(world_path)) else {
        return WorldIdentityCheck::PendingOrMissing;
    };
    let Some(hdr_line) = text.lines().next() else {
        return WorldIdentityCheck::PendingOrMissing;
    };
    let Some(hdr) = stamp::StampHeader::parse(hdr_line) else {
        return WorldIdentityCheck::Incompatible { world_sig: cur_sig };
    };
    if !hdr.matches_world_sig(cur_sig) {
        return WorldIdentityCheck::PendingOrMissing;
    }
    let compatible = hdr.matches_config(
        include_std,
        require_proc_macros,
        &norm_cfg.fingerprint_str(),
    ) && hdr.toolchain_fp == expected_tc;
    if compatible {
        WorldIdentityCheck::Compatible {
            world_sig: cur_sig,
            plan: None,
        }
    } else {
        WorldIdentityCheck::Incompatible { world_sig: cur_sig }
    }
}

/// Recorded `(path, (byte_len, mtime_secs, mtime_nanos))` file metadata signature.
pub type VerifiedFileSig = (PathBuf, (u64, u64, u32));

/// Telemetry and summary statistics returned by [`index_workspace`] and [`refresh_workspace_incremental`].
#[derive(Debug, Clone, Default)]
pub struct IndexReport {
    pub crates_total: usize,
    pub ws_crates: usize,
    pub ext_crates: usize,
    pub sysroot_crates: usize,
    pub cas_hits: usize,
    pub cas_misses: usize,
    pub files: u64,
    pub lines: u64,
    pub defs: u64,
    pub impls: u64,
    pub imports: u64,
    pub world_bytes: u64,
    pub shards_bytes: u64,
    pub wall_ms: u64,
    pub mem_peak_phys_mb: f64,
    pub mem_maxrss_mb: f64,
    pub ws_root: PathBuf,
    /// `true` when published via the `< 50 ms` `.rsym/plan.json` incremental path (or already fresh).
    pub incremental: bool,
    /// Completeness level (`Full` for complete dependency resolution, `WorkspaceOnly` for `--no-deps`).
    pub completeness: IndexCompleteness,
    /// Original full-metadata failure reason when `completeness == WorkspaceOnly`.
    pub degraded_reason: Option<String>,
    /// Classified error category when `completeness == WorkspaceOnly`.
    pub error_category: Option<IndexErrorCategory>,
    /// Exact world `.ridx` file produced (`opts.world_path` for `Full`, temporary path for `WorkspaceOnly`).
    pub effective_world_path: PathBuf,
    /// Captured `rustc --print cfg` output for attaching active cfg to a degraded `NavEngine`.
    pub host_cfg_raw: Option<String>,
    /// Per-workspace-crate enabled features for attaching to a degraded `NavEngine`.
    pub ws_crate_features: Vec<(u16, Vec<String>)>,
    /// Canonical workspace crate root & direct dependency snapshot for warm-degradation validation.
    pub ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    /// Updated `(len, mtime_sec, mtime_nsec)` of the newly published `world.ridx` (when `Full`).
    pub world_sig: Option<(u64, u64, u32)>,
    /// Recorded `(path, (len, mtime_sec, mtime_nsec))` for all manifest/workspace files verified
    /// during an incremental publish so `rsym-lsp` can update `indexed_file_sigs` directly
    /// without re-reading `world.ridx.stamp` and re-statting every file on disk.
    pub verified_file_sigs: Option<Vec<VerifiedFileSig>>,
}

/// Version-isolated compatibility directory name (`f<FORMAT_VERSION>-s<SEMANTIC_VERSION>`).
pub fn compat_dir_name() -> String {
    format!("f{FORMAT_VERSION}-s{SEMANTIC_VERSION}")
}

/// Default version-isolated workspace index directory (`<ws_root>/.rsym/f<F>-s<S>`).
pub fn default_world_dir(ws_root: &Path) -> PathBuf {
    ws_root.join(".rsym").join(compat_dir_name())
}

/// Default version-isolated workspace super-index path (`<ws_root>/.rsym/f<F>-s<S>/world.ridx`).
pub fn default_world_path(ws_root: &Path) -> PathBuf {
    default_world_dir(ws_root).join("world.ridx")
}

/// Parse a version-isolated directory name (`f<digits>-s<digits>`) into `(format_ver, semantic_ver)`.
pub fn parse_compat_dir_name(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix('f')?;
    let (f_str, s_str) = rest.split_once("-s")?;
    if f_str.is_empty()
        || s_str.is_empty()
        || !f_str.bytes().all(|b| b.is_ascii_digit())
        || !s_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((f_str.parse().ok()?, s_str.parse().ok()?))
}

/// Returns `true` iff `name` strictly matches `f<digits>-s<digits>` (e.g. `f1-s1`).
pub fn is_compat_dir_name(name: &str) -> bool {
    parse_compat_dir_name(name).is_some()
}

/// Root `.rsym/` directory owning cross-version metadata (`.gitignore`, `CACHEDIR.TAG`,
/// `config-state.json`) for `world_path`.
///
/// If `world_path`'s parent is a `f*-s*` directory directly inside `.rsym/`, returns that `.rsym/`
/// directory; otherwise returns `world_path`'s parent directory.
pub fn rsym_root_dir_for(world_path: &Path) -> PathBuf {
    let parent = world_dir_for(world_path);
    if let Some(name) = parent.file_name().and_then(|s| s.to_str())
        && is_compat_dir_name(name)
        && let Some(grandparent) = parent.parent()
        && grandparent.file_name() == Some(OsStr::new(".rsym"))
    {
        return grandparent.to_path_buf();
    }
    parent
}

pub(crate) fn world_dir_for(world_path: &Path) -> PathBuf {
    world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Automatically mark a `.rsym/` directory as Git-ignored and backup-cache-tagged
/// without overwriting any user-supplied files or touching custom non-`.rsym` paths.
///
/// Handles both `<ws>/.rsym/f<F>-s<S>` (writing markers at `<ws>/.rsym/`) and legacy `<ws>/.rsym`.
pub(crate) fn ensure_rsym_dir_markers(world_dir: &Path) {
    let target_dir = if world_dir.file_name() == Some(OsStr::new(".rsym")) {
        world_dir
    } else if let Some(name) = world_dir.file_name().and_then(|s| s.to_str())
        && is_compat_dir_name(name)
        && let Some(parent) = world_dir.parent()
        && parent.file_name() == Some(OsStr::new(".rsym"))
    {
        parent
    } else {
        return;
    };
    let _ = fs::create_dir_all(target_dir);
    let write_if_missing = |path: PathBuf, content: &[u8]| {
        use std::io::Write;
        if let Ok(mut f) = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
        {
            let _ = f.write_all(content);
        }
    };
    write_if_missing(
        target_dir.join(".gitignore"),
        b"# Automatically generated by rsym.\n*\n",
    );
    write_if_missing(
        target_dir.join("CACHEDIR.TAG"),
        b"Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by rsym.\n# For information about cache directory tags, see:\n#   https://bford.info/cachedir/\n",
    );
}

/// Discover, extract/cache all crate shards in parallel, and build merged `world.ridx`.
/// Serializes writers via `<world_dir>/index.lock` while readers remain 100% lock-free.
#[cold]
pub fn index_workspace(opts: &IndexOptions) -> io::Result<IndexReport> {
    let world_dir = world_dir_for(&opts.world_path);
    fs::create_dir_all(&world_dir)?;
    ensure_rsym_dir_markers(&world_dir);
    let _writer_lock = CasFileLock::acquire(&world_dir, "index")?;
    index_workspace_locked(opts, false, None)
}

/// Same as [`index_workspace`], explicitly recording `config_source` in
/// `<rsym_root>/config-state.json` (e.g. `ExplicitCli` when flags were passed on the CLI).
#[cold]
pub fn index_workspace_with_config_source(
    opts: &IndexOptions,
    config_source: ConfigIntentSource,
) -> io::Result<IndexReport> {
    let world_dir = world_dir_for(&opts.world_path);
    fs::create_dir_all(&world_dir)?;
    ensure_rsym_dir_markers(&world_dir);
    let _writer_lock = CasFileLock::acquire(&world_dir, "index")?;
    index_workspace_locked(opts, false, Some(config_source))
}

/// Attempt ONLY the zero-Cargo, zero-Rayon `.rs`-only incremental refresh (or fast fresh hit),
/// returning either the published `IndexReport` or a structured [`IncrementalFallbackReason`]
/// explaining why a full rebuild is needed.
pub fn try_refresh_workspace_incremental_fast_only_with_reason(
    opts: &IndexOptions,
) -> io::Result<Result<IndexReport, IncrementalFallbackReason>> {
    let t0 = Instant::now();
    if !opts.world_path.is_file() {
        return Ok(Err(IncrementalFallbackReason::MissingPlan));
    }
    let world_dir = world_dir_for(&opts.world_path);
    fs::create_dir_all(&world_dir)?;
    ensure_rsym_dir_markers(&world_dir);
    let _writer_lock = CasFileLock::acquire(&world_dir, "index")?;

    // Run `plan.json`-backed `.rs`-only refresh FIRST so a normal `didSave` never wastes
    // ~2 ms calling `is_world_fresh_for_config` (which re-reads `world.ridx.stamp` and stats
    // all workspace files only to fail on the edited file). When 0 files are dirty,
    // `try_incremental_refresh_locked_impl` returns immediately with full verified metadata.
    match try_incremental_refresh_locked_with_reason(opts, t0, true)? {
        Ok(mut report) => {
            report.completeness = IndexCompleteness::Full;
            report.effective_world_path = opts.world_path.clone();
            Ok(Ok(report))
        }
        Err(reason) => Ok(Err(reason)),
    }
}

/// Attempt ONLY the zero-Cargo, zero-Rayon `.rs`-only incremental refresh (or fast fresh hit).
///
/// Returns `Ok(Some(report))` when the existing `world.ridx` was already fresh or refreshed
/// purely by patching modified `.rs` files in place; returns `Ok(None)` whenever a structural,
/// manifest, new/deleted file, `#[macro_export]`, or cold rebuild is required so `rsym-lsp`
/// can hand off the heavy Cargo/Rayon build to an isolated child process.
pub fn try_refresh_workspace_incremental_fast_only(
    opts: &IndexOptions,
) -> io::Result<Option<IndexReport>> {
    match try_refresh_workspace_incremental_fast_only_with_reason(opts)? {
        Ok(report) => Ok(Some(report)),
        Err(_) => Ok(None),
    }
}

/// Fast incremental publish for `didSave` and AI agent `--fresh=auto`:
/// 1. Acquires single-writer `<world_dir>/index.lock` (readers stay lock-free).
/// 2. Double-checks `is_world_fresh` (instant return if another writer just refreshed).
/// 3. Attempts `.rsym/plan.json` `.rs`-only incremental publish (0 `cargo metadata`, 0 `rustc`
///    probes, 0 untouched shard reads, raw byte reuse on body-only edits).
/// 4. Falls back transparently to full `index_workspace_locked` on structural/manifest/new-file/
///    `#[macro_export]`/proc-macro-dylib changes.
#[cold]
pub fn refresh_workspace_incremental(opts: &IndexOptions) -> io::Result<IndexReport> {
    refresh_workspace_incremental_with_mode(opts, false, None)
}

/// Same as [`refresh_workspace_incremental`], explicitly recording `config_source` in
/// `<rsym_root>/config-state.json`.
#[cold]
pub fn refresh_workspace_incremental_with_config_source(
    opts: &IndexOptions,
    config_source: ConfigIntentSource,
) -> io::Result<IndexReport> {
    refresh_workspace_incremental_with_mode(opts, false, Some(config_source))
}

/// Same as [`refresh_workspace_incremental`], but enforces strict offline-only metadata
/// and disables proc-macro dylib execution (never touches the network and never loads untrusted
/// native code — safe for read-only AI agent queries with `--fresh=auto`).
pub fn refresh_workspace_incremental_offline(opts: &IndexOptions) -> io::Result<IndexReport> {
    let mut safe_opts = opts.clone();
    safe_opts.allow_proc_macros = false;
    refresh_workspace_incremental_with_mode(&safe_opts, true, None)
}

/// LSP-oriented incremental refresh with offline `--no-deps` degraded fallback.
///
/// - Healthy workspaces pay ZERO extra Cargo calls and publish full `world.ridx` + `stamp` + `plan.json`.
/// - When full `cargo metadata` fails, attempts offline `--no-deps` discovery with verified direct
///   workspace-member path edges only and writes the temporary degraded world to `degraded_world_path`,
///   NEVER overwriting `opts.world_path`, `world.ridx.stamp`, or `plan.json`.
pub fn refresh_workspace_for_lsp(
    opts: &IndexOptions,
    degraded_world_path: &Path,
) -> io::Result<IndexReport> {
    let bypass_reuse = std::env::var("RSYM_BYPASS_DEGRADED_CACHE")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false);
    refresh_workspace_for_lsp_with_reuse(opts, degraded_world_path, !bypass_reuse)
}

/// Same as [`refresh_workspace_for_lsp`], with explicit control over whether a very recent
/// concurrent degraded `--no-deps` snapshot produced under `<world_dir>/index.lock` may be reused.
#[cold]
pub fn refresh_workspace_for_lsp_with_reuse(
    opts: &IndexOptions,
    degraded_world_path: &Path,
    allow_degraded_reuse: bool,
) -> io::Result<IndexReport> {
    refresh_workspace_incremental_impl(
        opts,
        false,
        Some(degraded_world_path),
        allow_degraded_reuse,
        None,
    )
}

fn refresh_workspace_incremental_with_mode(
    opts: &IndexOptions,
    offline_only: bool,
    config_source: Option<ConfigIntentSource>,
) -> io::Result<IndexReport> {
    refresh_workspace_incremental_impl(opts, offline_only, None, false, config_source)
}
