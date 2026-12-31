//! Unified `IndexCompatibility` verification engine for `world.ridx`, `world.ridx.stamp`,
//! workspace-root identity, generated/included files, and required CAS shards.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rsym_store::{
    FORMAT_VERSION, MmapWorld, SEMANTIC_VERSION, ShardHeader, canonicalize_clean,
    inspect_world_header, resolve_world_data_path, world_file_sig,
};
use serde::{Deserialize, Serialize};

use crate::discovery::CargoConfig;
use crate::extract::normalize_path;
use crate::stamp::{
    StampHeader, StampHeaderParseError, current_toolchain_fingerprint, resolve_manifest_file,
    shard_file_valid, stat_dir_sig, stat_file_sig, world_stamp_path,
};
use crate::{canonical_manifest_dir, world_dir_for};

/// Top-level compatibility classification for an on-disk `rsym` index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexCompatibility {
    Fresh,
    Stale(StaleReason),
    Incompatible(IncompatibleReason),
    Missing,
    Unverifiable(UnverifiableReason),
    Incomplete(IncompleteReason),
}

impl IndexCompatibility {
    #[inline]
    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Fresh)
    }

    pub fn status_label(&self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Stale(_) => "stale",
            Self::Incompatible(_) => "incompatible",
            Self::Missing => "missing",
            Self::Unverifiable(_) => "unverifiable",
            Self::Incomplete(_) => "incomplete",
        }
    }

    pub fn reason_code(&self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Missing => "missing",
            Self::Stale(r) => match r {
                StaleReason::ToolchainChanged => "toolchain_changed",
                StaleReason::CargoConfigChanged => "cargo_config_changed",
                StaleReason::WorkspaceRootChanged { .. } => "workspace_root_changed",
                StaleReason::SourceChanged => "source_changed",
                StaleReason::GeneratedFileChanged => "generated_file_changed",
                StaleReason::SnapshotMismatch => "snapshot_mismatch",
                StaleReason::IncompletePublication => "incomplete_publication",
            },
            Self::Incompatible(r) => match r {
                IncompatibleReason::BinaryFormatMismatch { .. } => "binary_format_mismatch",
                IncompatibleReason::SemanticVersionMismatch { .. } => "semantic_version_mismatch",
                IncompatibleReason::PlanVersionMismatch => "plan_version_mismatch",
                IncompatibleReason::StampVersionMismatch => "stamp_version_mismatch",
                IncompatibleReason::CorruptHeader(_) => "corrupt_header",
            },
            Self::Unverifiable(r) => match r {
                UnverifiableReason::MissingManifest => "missing_manifest",
                UnverifiableReason::MissingStamp => "missing_stamp",
                UnverifiableReason::WorkspaceIdentityUnverifiable => {
                    "workspace_identity_unverifiable"
                }
                UnverifiableReason::ConcurrentWriteChurn => "concurrent_write_churn",
            },
            Self::Incomplete(r) => match r {
                IncompleteReason::MissingShard { .. } => "missing_shard",
                IncompleteReason::CorruptShard { .. } => "corrupt_shard",
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncompatibleReason {
    BinaryFormatMismatch { found: u32, expected: u32 },
    SemanticVersionMismatch { found: u32, expected: u32 },
    PlanVersionMismatch,
    StampVersionMismatch,
    CorruptHeader(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StaleReason {
    ToolchainChanged,
    CargoConfigChanged,
    WorkspaceRootChanged {
        indexed_root: PathBuf,
        current_root: PathBuf,
    },
    SourceChanged,
    GeneratedFileChanged,
    SnapshotMismatch,
    IncompletePublication,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnverifiableReason {
    MissingManifest,
    MissingStamp,
    WorkspaceIdentityUnverifiable,
    ConcurrentWriteChurn,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncompleteReason {
    MissingShard { crate_name: String, path: PathBuf },
    CorruptShard { crate_name: String, path: PathBuf },
}

/// Structured compatibility report for an index snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexCompatibilityReport {
    pub status: IndexCompatibility,
    pub format_version: Option<u32>,
    pub semantic_version: Option<u32>,
    pub snapshot_id: Option<String>,
    pub indexed_ws_root: Option<PathBuf>,
    pub include_std: Option<bool>,
    pub proc_macros: Option<bool>,
    pub cargo_cfg_fp: Option<String>,
    pub last_built_unix_secs: Option<u64>,
    pub reason_detail: String,
}

impl IndexCompatibilityReport {
    fn new(status: IndexCompatibility, reason_detail: impl Into<String>) -> Self {
        Self {
            status,
            format_version: None,
            semantic_version: None,
            snapshot_id: None,
            indexed_ws_root: None,
            include_std: None,
            proc_macros: None,
            cargo_cfg_fp: None,
            last_built_unix_secs: None,
            reason_detail: reason_detail.into(),
        }
    }

    fn with_status(mut self, status: IndexCompatibility, reason_detail: impl Into<String>) -> Self {
        self.status = status;
        self.reason_detail = reason_detail.into();
        self
    }
}

/// Verify that `world`'s recorded workspace root matches the target workspace (or one of its
/// indexed Cargo workspace members), normalizing symlinks and paths cleanly.
///
/// Returns `Ok(())` on match, or `Err((indexed_root, current_root))` on mismatch.
pub(crate) fn workspace_root_matches(
    world: &MmapWorld,
    manifest_or_dir: &Path,
    expected_ws_root: Option<&Path>,
) -> Result<(), (PathBuf, PathBuf)> {
    let indexed_raw = world.workspace_root();
    if indexed_raw.is_empty() {
        return Err((PathBuf::new(), canonical_manifest_dir(manifest_or_dir)));
    }
    let indexed_path = PathBuf::from(indexed_raw);
    let canon_indexed = normalize_path(&canonicalize_clean(&indexed_path));

    let dir_belongs_to_indexed = |dir: &Path| -> bool {
        if canon_indexed == dir {
            return true;
        }
        // Support Cargo workspace members: `dir` matches an indexed workspace crate root
        // inside `canon_indexed` (rejecting independent nested workspaces and copied repos).
        dir.starts_with(&canon_indexed)
            && world.crates().iter().any(|c| {
                if c.is_workspace == 0 {
                    return false;
                }
                let cp = world.str_at(c.root_path_off);
                !cp.is_empty() && normalize_path(&canonicalize_clean(Path::new(cp))) == dir
            })
    };

    let manifest_dir = normalize_path(&canonical_manifest_dir(manifest_or_dir));
    if let Some(ws) = expected_ws_root {
        let target_root = normalize_path(&canonicalize_clean(ws));
        if !dir_belongs_to_indexed(&target_root) {
            return Err((indexed_path, target_root));
        }
        if !dir_belongs_to_indexed(&manifest_dir) {
            return Err((indexed_path, manifest_dir));
        }
        return Ok(());
    }

    if dir_belongs_to_indexed(&manifest_dir) {
        return Ok(());
    }

    Err((indexed_path, manifest_dir))
}

/// Audit an on-disk `world.ridx` snapshot for binary/semantic compatibility, workspace-root
/// identity, stamp freshness (sources, manifests, toolchain, config, generated/`OUT_DIR` files),
/// and shard completeness.
///
/// - When `verify_shards_deep == false`, checks every referenced crate shard via a single `stat()`
///   call (`< 0.3 ms`, zero `open`/`read` syscalls on shards).
/// - When `verify_shards_deep == true`, validates every shard's 128-byte header and section layout
///   against `WorldCrateEntry.crate_blake3`.
pub fn check_index_compatibility(
    world_path: &Path,
    expected_manifest: Option<&Path>,
    expected_ws_root: Option<&Path>,
    expected_include_std: Option<bool>,
    require_proc_macros: bool,
    expected_cargo_cfg: Option<&CargoConfig>,
    verify_shards_deep: bool,
) -> IndexCompatibilityReport {
    check_index_compatibility_with_shards_dir(
        world_path,
        expected_manifest,
        expected_ws_root,
        expected_include_std,
        require_proc_macros,
        expected_cargo_cfg,
        verify_shards_deep,
        None,
    )
}

/// Same as [`check_index_compatibility`], honoring an explicit `--cache-dir` / `RSYM_CACHE_DIR`
/// override (`shards_dir_override`) instead of the path embedded in `world.ridx`.
#[allow(clippy::too_many_arguments)]
pub fn check_index_compatibility_with_shards_dir(
    world_path: &Path,
    expected_manifest: Option<&Path>,
    expected_ws_root: Option<&Path>,
    expected_include_std: Option<bool>,
    require_proc_macros: bool,
    expected_cargo_cfg: Option<&CargoConfig>,
    verify_shards_deep: bool,
    shards_dir_override: Option<&Path>,
) -> IndexCompatibilityReport {
    // 1. Missing `world_path` (or broken pointer snapshot).
    // On Windows pointer-snapshot publication (`publish_world_via_pointer`), a concurrent writer
    // can rotate `world.ridx` from `snap_N` to `snap_{N+1}` and prune `snap_N` between our
    // pointer read and `exists()` / header open. Re-check once so concurrent pointer rotation
    // reports `ConcurrentWriteChurn` instead of false `Missing` or `CorruptHeader`, while a
    // genuinely missing file or static broken pointer still returns `Missing`.
    let data_path = resolve_world_data_path(world_path);
    if !world_path.exists() || !data_path.exists() {
        let retry_data = resolve_world_data_path(world_path);
        if world_path.exists() && retry_data != data_path {
            return IndexCompatibilityReport::new(
                IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                "world.ridx pointer rotated concurrently during existence check",
            );
        }
        return IndexCompatibilityReport::new(
            IndexCompatibility::Missing,
            format!("index not found at {}", world_path.display()),
        );
    }

    let mut report =
        IndexCompatibilityReport::new(IndexCompatibility::Fresh, "index is up to date");
    let cur_sig_opt = world_file_sig(world_path);
    report.last_built_unix_secs = cur_sig_opt.map(|(_, sec, _)| sec);

    // 2. Header-only inspection (does NOT fail on version mismatches).
    let hdr_info = match inspect_world_header(world_path) {
        Ok(info) => info,
        Err(e) => {
            let retry_data = resolve_world_data_path(world_path);
            let retry_sig = world_file_sig(world_path);
            if retry_data != data_path || (cur_sig_opt.is_some() && retry_sig != cur_sig_opt) {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during header inspection",
                );
            }
            if e.kind() == io::ErrorKind::NotFound {
                return report.with_status(
                    IndexCompatibility::Missing,
                    format!("index not found at {}", world_path.display()),
                );
            }
            return report.with_status(
                IndexCompatibility::Incompatible(IncompatibleReason::CorruptHeader(e.to_string())),
                format!("corrupt world.ridx header: {e}"),
            );
        }
    };
    report.format_version = Some(hdr_info.format_version);
    report.semantic_version = Some(hdr_info.semantic_version);
    let snap_hex = blake3::Hash::from(hdr_info.checksum).to_hex();
    report.snapshot_id = Some(snap_hex.as_str()[..8].to_owned());

    if hdr_info.format_version != FORMAT_VERSION {
        return report.with_status(
            IndexCompatibility::Incompatible(IncompatibleReason::BinaryFormatMismatch {
                found: hdr_info.format_version,
                expected: FORMAT_VERSION,
            }),
            format!(
                "binary format version mismatch: found v{}, expected v{FORMAT_VERSION}",
                hdr_info.format_version
            ),
        );
    }
    if hdr_info.semantic_version != SEMANTIC_VERSION {
        return report.with_status(
            IndexCompatibility::Incompatible(IncompatibleReason::SemanticVersionMismatch {
                found: hdr_info.semantic_version,
                expected: SEMANTIC_VERSION,
            }),
            format!(
                "semantic version mismatch: found s{}, expected s{SEMANTIC_VERSION}",
                hdr_info.semantic_version
            ),
        );
    }

    // 3. Open `MmapWorld` and verify workspace-root identity + manifest existence.
    let world = match MmapWorld::open(world_path) {
        Ok(w) => w,
        Err(e) => {
            let retry_data = resolve_world_data_path(world_path);
            let retry_sig = world_file_sig(world_path);
            if retry_data != data_path || (cur_sig_opt.is_some() && retry_sig != cur_sig_opt) {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during open",
                );
            }
            return report.with_status(
                IndexCompatibility::Incompatible(IncompatibleReason::CorruptHeader(e.to_string())),
                format!("failed to open world.ridx: {e}"),
            );
        }
    };
    let indexed_ws_raw = world.workspace_root();
    if indexed_ws_raw.is_empty() {
        return report.with_status(
            IndexCompatibility::Unverifiable(UnverifiableReason::WorkspaceIdentityUnverifiable),
            "world.ridx does not record a workspace root path",
        );
    }
    let indexed_ws_root = PathBuf::from(indexed_ws_raw);
    report.indexed_ws_root = Some(indexed_ws_root);

    let manifest_file = match (expected_manifest, expected_ws_root) {
        (None, None) => {
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::MissingManifest),
                "no workspace manifest (Cargo.toml or rust-project.json) available to verify freshness",
            );
        }
        (Some(m), _) => {
            let mf = resolve_manifest_file(m);
            if !mf.is_file() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::MissingManifest),
                    format!("manifest file does not exist: {}", mf.display()),
                );
            }
            mf
        }
        (None, Some(ws)) => {
            let mf = resolve_manifest_file(ws);
            if !mf.is_file() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::MissingManifest),
                    format!("manifest file does not exist in {}", ws.display()),
                );
            }
            mf
        }
    };

    if let Err((indexed_root, current_root)) =
        workspace_root_matches(&world, &manifest_file, expected_ws_root)
    {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged {
                indexed_root: indexed_root.clone(),
                current_root: current_root.clone(),
            }),
            format!(
                "workspace root changed: indexed {}, current {}",
                indexed_root.display(),
                current_root.display()
            ),
        );
    }

    // 4. Audit `world.ridx.stamp`.
    let Some(cur_sig) = cur_sig_opt else {
        return report.with_status(
            IndexCompatibility::Missing,
            format!(
                "index disappeared during inspection: {}",
                world_path.display()
            ),
        );
    };
    let concurrent_churn = || world_file_sig(world_path) != Some(cur_sig);
    let stamp_path = world_stamp_path(world_path);
    let stamp_text = match fs::read_to_string(&stamp_path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if concurrent_churn() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during compatibility check",
                );
            }
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::MissingStamp),
                format!("freshness stamp missing at {}", stamp_path.display()),
            );
        }
        Err(e) => {
            if concurrent_churn() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during compatibility check",
                );
            }
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::MissingStamp),
                format!(
                    "failed to read freshness stamp {}: {e}",
                    stamp_path.display()
                ),
            );
        }
    };

    let mut lines = stamp_text.lines();
    let Some(first_line) = lines.next() else {
        if concurrent_churn() {
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                "world.ridx changed concurrently during compatibility check",
            );
        }
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::IncompletePublication),
            "freshness stamp is empty",
        );
    };
    let hdr = match StampHeader::parse_with_error(first_line) {
        Ok(h) => h,
        Err(StampHeaderParseError::VersionMismatch(found)) => {
            return report.with_status(
                IndexCompatibility::Incompatible(IncompatibleReason::StampVersionMismatch),
                format!(
                    "stamp version mismatch: found `{found}`, expected `{}`",
                    crate::STAMP_MAGIC
                ),
            );
        }
        Err(StampHeaderParseError::Malformed) => {
            if concurrent_churn() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during compatibility check",
                );
            }
            return report.with_status(
                IndexCompatibility::Stale(StaleReason::IncompletePublication),
                "malformed stamp header line",
            );
        }
    };
    report.include_std = Some(hdr.include_std());
    report.proc_macros = Some(hdr.proc_macros);
    report.cargo_cfg_fp = Some(hdr.cfg_fp.to_owned());

    if hdr.ver != FORMAT_VERSION.to_string() {
        let found = hdr.ver.parse::<u32>().unwrap_or(0);
        return report.with_status(
            IndexCompatibility::Incompatible(IncompatibleReason::BinaryFormatMismatch {
                found,
                expected: FORMAT_VERSION,
            }),
            format!(
                "stamp binary format version mismatch: found {found}, expected {FORMAT_VERSION}"
            ),
        );
    }
    if hdr.sem != SEMANTIC_VERSION.to_string() {
        let found = hdr.sem.parse::<u32>().unwrap_or(0);
        return report.with_status(
            IndexCompatibility::Incompatible(IncompatibleReason::SemanticVersionMismatch {
                found,
                expected: SEMANTIC_VERSION,
            }),
            format!("stamp semantic version mismatch: found {found}, expected {SEMANTIC_VERSION}"),
        );
    }
    if !hdr.matches_world_sig(cur_sig) {
        if concurrent_churn() {
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                "world.ridx changed concurrently during compatibility check",
            );
        }
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::SnapshotMismatch),
            "world.ridx signature does not match world.ridx.stamp",
        );
    }
    if let Some(req_std) = expected_include_std
        && req_std != hdr.include_std()
    {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::CargoConfigChanged),
            format!(
                "include_std changed: indexed {}, requested {req_std}",
                hdr.include_std()
            ),
        );
    }
    if require_proc_macros && !hdr.proc_macros {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::CargoConfigChanged),
            "index was built without proc-macro expansion enabled",
        );
    }
    if let Some(exp_cfg) = expected_cargo_cfg {
        let expected_fp = exp_cfg.fingerprint_str();
        if hdr.cfg_fp != expected_fp {
            return report.with_status(
                IndexCompatibility::Stale(StaleReason::CargoConfigChanged),
                format!(
                    "Cargo config changed: indexed `{}`, requested `{expected_fp}`",
                    hdr.cfg_fp
                ),
            );
        }
    }
    let live_tc = current_toolchain_fingerprint(&manifest_file);
    if hdr.toolchain_fp != live_tc {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::ToolchainChanged),
            format!(
                "Rust toolchain changed: indexed `{}`, active `{live_tc}`",
                hdr.toolchain_fp
            ),
        );
    }

    let mut entry_count = 0usize;
    let mut saw_file_or_missing = false;
    let mut saw_end = false;
    let mut first_source_file_change: Option<String> = None;
    let mut first_dir_change: Option<String> = None;
    let mut first_generated_change: Option<String> = None;
    let expected_manifest_fname = expected_manifest.and_then(|_| manifest_file.file_name());
    let canon_expected_manifest = expected_manifest
        .is_some()
        .then(|| normalize_path(&canonicalize_clean(&manifest_file)));
    let mut saw_expected_manifest = expected_manifest.is_none();

    for line in lines {
        if saw_end {
            return report.with_status(
                IndexCompatibility::Stale(StaleReason::IncompletePublication),
                "unexpected trailing data after END marker in stamp",
            );
        }
        if let Some(rest) = line.strip_prefix("F ") {
            let mut parts = rest.splitn(4, ' ');
            let (Some(len_s), Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "malformed F entry in stamp",
                );
            };
            let (Ok(len), Ok(sec), Ok(nsec)) = (
                len_s.parse::<u64>(),
                sec_s.parse::<u64>(),
                nsec_s.parse::<u32>(),
            ) else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "invalid numeric signature in F entry",
                );
            };
            if !saw_expected_manifest
                && let Some(ref exp_canon) = canon_expected_manifest
                && Path::new(path_s).file_name() == expected_manifest_fname
                && normalize_path(&canonicalize_clean(Path::new(path_s))) == *exp_canon
            {
                saw_expected_manifest = true;
            }
            if first_source_file_change.is_none()
                && stat_file_sig(Path::new(path_s)) != Some((len, sec, nsec))
            {
                first_source_file_change =
                    Some(format!("source or manifest file changed: {path_s}"));
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(rest) = line.strip_prefix("D ") {
            let mut parts = rest.splitn(3, ' ');
            let (Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "malformed D entry in stamp",
                );
            };
            let (Ok(sec), Ok(nsec)) = (sec_s.parse::<u64>(), nsec_s.parse::<u32>()) else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "invalid numeric signature in D entry",
                );
            };
            if first_dir_change.is_none() && stat_dir_sig(Path::new(path_s)) != Some((sec, nsec)) {
                first_dir_change = Some(format!("watched directory changed: {path_s}"));
            }
            entry_count += 1;
        } else if let Some(path_s) = line.strip_prefix("M ") {
            if first_source_file_change.is_none() && Path::new(path_s).exists() {
                first_source_file_change = Some(format!("watched file appeared: {path_s}"));
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(rest) = line.strip_prefix("G ") {
            let mut parts = rest.splitn(4, ' ');
            let (Some(len_s), Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "malformed G entry in stamp",
                );
            };
            let (Ok(len), Ok(sec), Ok(nsec)) = (
                len_s.parse::<u64>(),
                sec_s.parse::<u64>(),
                nsec_s.parse::<u32>(),
            ) else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "invalid numeric signature in G entry",
                );
            };
            if first_generated_change.is_none()
                && stat_file_sig(Path::new(path_s)) != Some((len, sec, nsec))
            {
                first_generated_change = Some(format!("generated/included file changed: {path_s}"));
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(rest) = line.strip_prefix("B ") {
            let mut parts = rest.splitn(3, ' ');
            let (Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "malformed B entry in stamp",
                );
            };
            let (Ok(sec), Ok(nsec)) = (sec_s.parse::<u64>(), nsec_s.parse::<u32>()) else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "invalid numeric signature in B entry",
                );
            };
            if first_generated_change.is_none()
                && stat_dir_sig(Path::new(path_s)) != Some((sec, nsec))
            {
                first_generated_change = Some(format!("OUT_DIR build directory changed: {path_s}"));
            }
            entry_count += 1;
        } else if let Some(path_s) = line.strip_prefix("MG ") {
            if first_generated_change.is_none() && Path::new(path_s).exists() {
                first_generated_change = Some(format!("generated/OUT_DIR path appeared: {path_s}"));
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(count_s) = line.strip_prefix("END ") {
            let Ok(expected_count) = count_s.trim().parse::<usize>() else {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    "invalid END entry count in stamp",
                );
            };
            if expected_count != entry_count {
                return report.with_status(
                    IndexCompatibility::Stale(StaleReason::IncompletePublication),
                    format!(
                        "stamp entry count mismatch: expected {expected_count}, saw {entry_count}"
                    ),
                );
            }
            saw_end = true;
        } else {
            return report.with_status(
                IndexCompatibility::Stale(StaleReason::IncompletePublication),
                "unrecognized record line in stamp",
            );
        }
    }

    if !saw_end || !saw_file_or_missing || entry_count == 0 {
        if concurrent_churn() {
            return report.with_status(
                IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                "world.ridx changed concurrently during compatibility check",
            );
        }
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::IncompletePublication),
            "freshness stamp is missing a valid END marker",
        );
    }

    // Re-check `world.ridx` signature to detect concurrent publication mid-audit.
    if concurrent_churn() {
        return report.with_status(
            IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
            "world.ridx changed concurrently during compatibility check",
        );
    }

    if !saw_expected_manifest {
        let indexed_root = report.indexed_ws_root.clone().unwrap_or_default();
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged {
                indexed_root,
                current_root: manifest_file.clone(),
            }),
            format!(
                "indexed manifest does not match selected manifest: {}",
                manifest_file.display()
            ),
        );
    }
    if let Some(detail) = first_source_file_change {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::SourceChanged),
            detail,
        );
    }
    if let Some(detail) = first_generated_change {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::GeneratedFileChanged),
            detail,
        );
    }
    if let Some(detail) = first_dir_change {
        return report.with_status(
            IndexCompatibility::Stale(StaleReason::SourceChanged),
            detail,
        );
    }

    // 5. Required shards check (fast stat-only or deep header validation).
    let min_shard_len = (std::mem::size_of::<ShardHeader>() + 32) as u64;
    let ws_shards_dir = world_dir_for(world_path).join("shards");
    let global_shards_dir = shards_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(world.shards_dir()));
    if let Some(ov) = shards_dir_override
        && !ov.is_dir()
    {
        return report.with_status(
            IndexCompatibility::Incomplete(IncompleteReason::MissingShard {
                crate_name: "<cache-dir>".to_owned(),
                path: ov.to_path_buf(),
            }),
            format!("override cache directory does not exist: {}", ov.display()),
        );
    }

    for c in world.crates() {
        let hex = blake3::Hash::from(c.crate_blake3).to_hex();
        let fname = format!("{hex}.ridx");
        let crate_name = world.str_at(c.name_off).to_owned();

        let (shard_path, md) = if c.is_workspace != 0 {
            let ws_cand = ws_shards_dir.join(&fname);
            if let Ok(md) = fs::metadata(&ws_cand)
                && md.is_file()
            {
                (ws_cand, md)
            } else {
                let glob_cand = global_shards_dir.join(&fname);
                if let Ok(md) = fs::metadata(&glob_cand) {
                    (glob_cand, md)
                } else {
                    if concurrent_churn() {
                        return report.with_status(
                            IndexCompatibility::Unverifiable(
                                UnverifiableReason::ConcurrentWriteChurn,
                            ),
                            "world.ridx changed concurrently during shard verification",
                        );
                    }
                    return report.with_status(
                        IndexCompatibility::Incomplete(IncompleteReason::MissingShard {
                            crate_name: crate_name.clone(),
                            path: ws_cand.clone(),
                        }),
                        format!(
                            "missing workspace shard for crate `{crate_name}` at {}",
                            ws_cand.display()
                        ),
                    );
                }
            }
        } else {
            let ext_cand = global_shards_dir.join(&fname);
            match fs::metadata(&ext_cand) {
                Ok(md) => (ext_cand, md),
                Err(_) => {
                    if concurrent_churn() {
                        return report.with_status(
                            IndexCompatibility::Unverifiable(
                                UnverifiableReason::ConcurrentWriteChurn,
                            ),
                            "world.ridx changed concurrently during shard verification",
                        );
                    }
                    return report.with_status(
                        IndexCompatibility::Incomplete(IncompleteReason::MissingShard {
                            crate_name: crate_name.clone(),
                            path: ext_cand.clone(),
                        }),
                        format!(
                            "missing external/sysroot shard for crate `{crate_name}` at {}",
                            ext_cand.display()
                        ),
                    );
                }
            }
        };

        if !verify_shards_deep {
            if !md.is_file() || md.len() < min_shard_len {
                if concurrent_churn() {
                    return report.with_status(
                        IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                        "world.ridx changed concurrently during shard verification",
                    );
                }
                return report.with_status(
                    IndexCompatibility::Incomplete(IncompleteReason::CorruptShard {
                        crate_name: crate_name.clone(),
                        path: shard_path.clone(),
                    }),
                    format!(
                        "truncated or invalid shard for crate `{crate_name}` at {}",
                        shard_path.display()
                    ),
                );
            }
        } else if !shard_file_valid(&shard_path, &c.crate_blake3) {
            if concurrent_churn() {
                return report.with_status(
                    IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn),
                    "world.ridx changed concurrently during shard verification",
                );
            }
            return report.with_status(
                IndexCompatibility::Incomplete(IncompleteReason::CorruptShard {
                    crate_name: crate_name.clone(),
                    path: shard_path.clone(),
                }),
                format!(
                    "corrupt shard header for crate `{crate_name}` at {}",
                    shard_path.display()
                ),
            );
        }
    }

    report
}
