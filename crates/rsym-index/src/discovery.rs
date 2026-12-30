//! Cargo workspace, external dependency, and sysroot `std` discovery via `cargo_metadata`.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(not(unix))]
use std::io::Read;

use cargo_metadata::{
    DependencyKind, Edition as CargoEdition, Metadata, MetadataCommand, Package, PackageId, Target,
};
use rsym_cfg::CfgOptions;
use rsym_store::{
    SHARD_KIND_EXTERNAL, SHARD_KIND_SYSROOT, SHARD_KIND_WORKSPACE, canonicalize_clean,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

/// Single-active-config target & Cargo feature selection for workspace indexing.
///
/// rsym intentionally evaluates strictly ONE active target/feature configuration per `world.ridx`
/// (preserving zero resident memory bloat) while sharing target-independent `.ridx` shards in CAS.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CargoConfig {
    /// Explicit target triple passed to `cargo metadata --filter-platform` and `rustc --print cfg --target`.
    /// When `None`, defaults to the active host toolchain target triple.
    #[serde(default)]
    pub target: Option<String>,
    /// Explicit Cargo features passed via `--features`.
    #[serde(default)]
    pub features: Vec<String>,
    /// Pass `--no-default-features` to `cargo metadata`.
    #[serde(default)]
    pub no_default_features: bool,
    /// Pass `--all-features` to `cargo metadata`.
    #[serde(default)]
    pub all_features: bool,
}

impl CargoConfig {
    /// Canonicalize whitespace, comma-separated entries, and sorting so cache/freshness keys match cleanly.
    pub fn normalized(&self) -> Self {
        let target = self
            .target
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let mut all_features = self.all_features;
        let mut features: Vec<String> = Vec::new();
        for raw in &self.features {
            for part in raw.split([',', ' ']) {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                if p.eq_ignore_ascii_case("all") {
                    all_features = true;
                } else {
                    features.push(p.to_owned());
                }
            }
        }
        if all_features {
            features.clear();
        } else if features.len() == 1 && features[0].eq_ignore_ascii_case("auto") {
            features[0] = "auto".to_owned();
        } else {
            features.sort();
            features.dedup();
        }
        Self {
            target,
            features,
            no_default_features: self.no_default_features && !all_features,
            all_features,
        }
    }

    /// Returns `true` when `--features auto` (auto-activate workspace features for `default = []` crates) is set.
    pub fn is_auto_features(&self) -> bool {
        !self.all_features
            && self.features.len() == 1
            && self.features[0].eq_ignore_ascii_case("auto")
    }

    pub fn is_default(&self) -> bool {
        let n = self.normalized();
        n.target.is_none() && n.features.is_empty() && !n.no_default_features && !n.all_features
    }

    /// Compact whitespace-free fingerprint encoded in `world.ridx.stamp`.
    pub fn fingerprint_str(&self) -> String {
        let n = self.normalized();
        if n.target.is_none() && n.features.is_empty() && !n.no_default_features && !n.all_features
        {
            return "default".to_owned();
        }
        let tgt = n.target.as_deref().unwrap_or("host");
        let feats = if n.features.is_empty() {
            "-".to_owned()
        } else {
            n.features.join(",")
        };
        format!(
            "t={tgt};ndf={};af={};f={feats}",
            u8::from(n.no_default_features),
            u8::from(n.all_features)
        )
    }
}

/// Load declarative `[cargo]` settings from `<ws_root>/.rsym.toml`, if present.
///
/// Security boundary: `.rsym.toml` ONLY configures safe, declarative Cargo target/feature
/// selection (`target`, `features`, `all_features`, `no_default_features`). It can NEVER enable
/// execution-dependent features (`diagnostics` or `proc_macros`).
pub fn load_workspace_rsym_toml(ws_root: &Path) -> Option<CargoConfig> {
    let path = ws_root.join(".rsym.toml");
    let md = fs::metadata(&path).ok()?;
    if !md.is_file() || md.len() > 64 * 1024 {
        return None;
    }
    let text = fs::read_to_string(&path).ok()?;
    parse_rsym_toml_cargo_cfg(&text)
}

/// Merge an explicit `CargoConfig` (CLI flags / LSP `initializationOptions`) over `<ws_root>/.rsym.toml`.
/// Explicit settings always take precedence over `.rsym.toml`.
pub fn resolve_cargo_config_with_file(ws_root: &Path, explicit: &CargoConfig) -> CargoConfig {
    let exp = explicit.normalized();
    let Some(file_cfg) = load_workspace_rsym_toml(ws_root) else {
        return exp;
    };
    let explicit_has_features =
        exp.all_features || exp.no_default_features || !exp.features.is_empty();
    CargoConfig {
        target: exp.target.or(file_cfg.target),
        features: if explicit_has_features {
            exp.features
        } else {
            file_cfg.features
        },
        no_default_features: if explicit_has_features {
            exp.no_default_features
        } else {
            file_cfg.no_default_features
        },
        all_features: if explicit_has_features {
            exp.all_features
        } else {
            file_cfg.all_features
        },
    }
    .normalized()
}

fn parse_toml_string_array(raw: &str) -> Option<Vec<String>> {
    let t = raw.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?.trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    for (i, &b) in inner.as_bytes().iter().enumerate() {
        match in_quote {
            Some(q) => {
                if q == b'"' && escaped {
                    escaped = false;
                } else if q == b'"' && b == b'\\' {
                    escaped = true;
                } else if b == q {
                    in_quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => in_quote = Some(b),
                b',' => {
                    let s = parse_toml_string_val(&inner[start..i])?;
                    out.push(s);
                    start = i + 1;
                }
                _ => {}
            },
        }
    }
    if in_quote.is_some() {
        return None;
    }
    let tail = &inner[start..];
    if !tail.trim().is_empty() {
        let s = parse_toml_string_val(tail)?;
        out.push(s);
    }
    Some(out)
}

fn parse_rsym_toml_cargo_cfg(text: &str) -> Option<CargoConfig> {
    let mut cfg = CargoConfig::default();
    let mut in_cargo = false;
    let mut found_any = false;
    let mut pending_key: Option<String> = None;
    let mut pending_val = String::new();

    let apply_kv = |key: &str, val: &str, cfg: &mut CargoConfig, found: &mut bool| {
        let v = val.trim();
        match key {
            "target" => {
                if let Some(s) = parse_toml_string_val(v) {
                    cfg.target = Some(s);
                    *found = true;
                }
            }
            "all_features" | "allFeatures" => {
                if v == "true" {
                    cfg.all_features = true;
                    *found = true;
                } else if v == "false" {
                    cfg.all_features = false;
                    *found = true;
                }
            }
            "no_default_features" | "noDefaultFeatures" => {
                if v == "true" {
                    cfg.no_default_features = true;
                    *found = true;
                } else if v == "false" {
                    cfg.no_default_features = false;
                    *found = true;
                }
            }
            "features" => {
                if let Some(arr) = parse_toml_string_array(v) {
                    cfg.features.extend(arr);
                    *found = true;
                } else if let Some(s) = parse_toml_string_val(v) {
                    cfg.features.push(s);
                    *found = true;
                }
            }
            _ => {}
        }
    };

    for raw_line in text.lines() {
        let line = strip_toml_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(ref key) = pending_key {
            pending_val.push(' ');
            pending_val.push_str(line);
            if line.contains(']') {
                apply_kv(key, &pending_val, &mut cfg, &mut found_any);
                pending_key = None;
                pending_val.clear();
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let section = line[1..line.len() - 1].trim();
            in_cargo = section == "cargo";
            continue;
        }
        if !in_cargo {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if val.starts_with('[') && !val.ends_with(']') {
            pending_key = Some(key.to_owned());
            pending_val.clear();
            pending_val.push_str(val);
            continue;
        }
        apply_kv(key, val, &mut cfg, &mut found_any);
    }

    found_any.then(|| cfg.normalized())
}

/// Declarative cache budget settings from `[cache]` in `<ws_root>/.rsym.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceCacheConfig {
    /// Warn when workspace `.rsym/` cache exceeds this threshold in MiB.
    pub ws_cache_warn_mb: Option<u64>,
    /// Warn when global CAS + proc-macro cache exceeds this threshold in MiB.
    pub global_cache_warn_mb: Option<u64>,
}

/// Load declarative `[cache]` settings (`ws_cache_warn_mb`, `global_cache_warn_mb`) from
/// `<ws_root>/.rsym.toml`, if present.
pub fn load_workspace_cache_config(ws_root: &Path) -> WorkspaceCacheConfig {
    let path = ws_root.join(".rsym.toml");
    let Ok(md) = fs::metadata(&path) else {
        return WorkspaceCacheConfig::default();
    };
    if !md.is_file() || md.len() > 64 * 1024 {
        return WorkspaceCacheConfig::default();
    }
    let Ok(text) = fs::read_to_string(&path) else {
        return WorkspaceCacheConfig::default();
    };
    parse_rsym_toml_cache_cfg(&text)
}

fn parse_rsym_toml_cache_cfg(text: &str) -> WorkspaceCacheConfig {
    let mut cfg = WorkspaceCacheConfig::default();
    let mut in_cache = false;
    for raw_line in text.lines() {
        let line = strip_toml_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let section = line[1..line.len() - 1].trim();
            in_cache = section == "cache";
            continue;
        }
        if !in_cache {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().replace('_', "");
        match key {
            "ws_cache_warn_mb" | "wsCacheWarnMb" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.ws_cache_warn_mb = Some(n);
                }
            }
            "global_cache_warn_mb" | "globalCacheWarnMb" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.global_cache_warn_mb = Some(n);
                }
            }
            _ => {}
        }
    }
    cfg
}

/// A single Cargo or sysroot compilation unit (crate target) discovered for indexing.
#[derive(Debug, Clone)]
pub struct DiscoveredCrate {
    pub crate_id: u16,
    /// Normalized Rust crate identifier (`-` replaced with `_`).
    pub name: String,
    /// `SHARD_KIND_WORKSPACE`, `SHARD_KIND_EXTERNAL`, or `SHARD_KIND_SYSROOT`.
    pub shard_kind: u32,
    pub is_workspace: bool,
    /// Numeric Rust edition (`2015`, `2018`, `2021`, or `2024`).
    pub edition: u16,
    /// Crate root directory (package manifest directory or `library/<name>` for sysroot).
    pub root_dir: PathBuf,
    /// Exact crate root `.rs` file (`target.src_path`). Always placed at `files[0]`.
    pub root_file: PathBuf,
    /// All `.rs` source files in this crate; `files[0]` is ALWAYS `root_file` (`root_file_idx = 0`).
    pub files: Vec<PathBuf>,
    /// Enabled Cargo features from `cargo metadata` resolve graph.
    pub features: Vec<String>,
    /// Direct extern-crate dependencies: `(extern_name, target_crate_id)`.
    pub deps: Vec<(String, u16)>,
    /// Sorted workspace crate IDs that equal or transitively depend on this crate (unlimited crates).
    pub rev_deps: Vec<u16>,
}

/// Completeness level of a discovered / indexed workspace snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexCompleteness {
    /// Complete dependency graph resolved via full `cargo metadata`.
    #[default]
    Full,
    /// Degraded workspace-only snapshot via offline `cargo metadata --no-deps` with verified
    /// direct workspace-member path edges only (external/registry/git/excluded deps omitted).
    WorkspaceOnly,
}

/// Structured classification of Cargo discovery / indexing failures (for clear user diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexErrorCategory {
    WorkspaceRoot,
    ManifestSyntax,
    MissingDependency,
    CargoUnavailable,
    CargoTimeout,
    PermissionDenied,
    ToolchainError,
    IndexWriteError,
    #[default]
    Unknown,
}

impl IndexErrorCategory {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::WorkspaceRoot => "workspace_root",
            Self::ManifestSyntax => "manifest_syntax",
            Self::MissingDependency => "missing_dependency",
            Self::CargoUnavailable => "cargo_unavailable",
            Self::CargoTimeout => "cargo_timeout",
            Self::PermissionDenied => "permission_denied",
            Self::ToolchainError => "toolchain_error",
            Self::IndexWriteError => "index_write_error",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "workspace_root" => Some(Self::WorkspaceRoot),
            "manifest_syntax" => Some(Self::ManifestSyntax),
            "missing_dependency" => Some(Self::MissingDependency),
            "cargo_unavailable" => Some(Self::CargoUnavailable),
            "cargo_timeout" => Some(Self::CargoTimeout),
            "permission_denied" => Some(Self::PermissionDenied),
            "toolchain_error" => Some(Self::ToolchainError),
            "index_write_error" => Some(Self::IndexWriteError),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::WorkspaceRoot => "workspace root",
            Self::ManifestSyntax => "manifest error",
            Self::MissingDependency => "missing dependency",
            Self::CargoUnavailable => "cargo unavailable",
            Self::CargoTimeout => "cargo timeout",
            Self::PermissionDenied => "permission denied",
            Self::ToolchainError => "toolchain error",
            Self::IndexWriteError => "index write error",
            Self::Unknown => "index error",
        }
    }
}

const ERROR_CAT_TAG_PREFIX: &str = "[rsym:cat=";

pub(crate) fn tag_error_with_category(cat: IndexErrorCategory, msg: &str) -> String {
    format!("{ERROR_CAT_TAG_PREFIX}{}] {msg}", cat.as_key())
}

fn parse_error_category_tag(raw: &str) -> Option<(IndexErrorCategory, &str)> {
    let idx = raw.find(ERROR_CAT_TAG_PREFIX)?;
    let after = &raw[idx + ERROR_CAT_TAG_PREFIX.len()..];
    let close = after.find(']')?;
    let cat = IndexErrorCategory::from_key(after[..close].trim())?;
    let rest = after[close + 1..].trim_start();
    Some((cat, rest))
}

/// Sanitize a Cargo / I/O error message into a concise single-line summary without control
/// characters or embedded URL credentials.
pub fn sanitize_error_summary(raw: &str) -> String {
    let raw = parse_error_category_tag(raw).map_or(raw, |(_, rest)| rest);
    let mut picked = "";
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("warning:")
            || trimmed.starts_with('|')
            || trimmed.starts_with("= help:")
            || trimmed.starts_with("= note:")
        {
            continue;
        }
        if trimmed.starts_with("error") || trimmed.starts_with("Caused by:") {
            picked = trimmed;
            break;
        }
        if picked.is_empty() {
            picked = trimmed;
        }
    }
    if picked.is_empty() {
        picked = raw.trim();
    }
    let mut out = String::with_capacity(picked.len().min(200));
    let mut rest = picked;
    // Redact `scheme://user:pass@host` credentials if present.
    while let Some(scheme_pos) = rest.find("://") {
        let after = &rest[scheme_pos + 3..];
        let seg_end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '/' | '"' | '\'' | ')' | ']'))
            .unwrap_or(after.len());
        let authority = &after[..seg_end];
        if let Some(at_pos) = authority.rfind('@') {
            out.push_str(&rest[..scheme_pos + 3]);
            out.push_str("***@");
            rest = &after[at_pos + 1..];
        } else {
            out.push_str(&rest[..scheme_pos + 3 + seg_end]);
            rest = &after[seg_end..];
        }
    }
    out.push_str(rest);
    let cleaned: String = out
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let collapsed: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    const MAX_LEN: usize = 200;
    if collapsed.chars().count() > MAX_LEN {
        let mut trunc: String = collapsed.chars().take(MAX_LEN - 3).collect();
        trunc.push_str("...");
        trunc
    } else {
        collapsed
    }
}

/// Classify a Cargo / indexing error string into a stable category.
pub fn classify_index_error(err: &str) -> IndexErrorCategory {
    if let Some((tagged, _)) = parse_error_category_tag(err) {
        return tagged;
    }
    let lower = err.to_ascii_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        return IndexErrorCategory::CargoTimeout;
    }
    if lower.contains("index write") || lower.contains("read-only file system") {
        return IndexErrorCategory::IndexWriteError;
    }
    if lower.contains("failed to spawn cargo")
        || lower.contains("cargo binary not found")
        || lower.contains("no such file or directory") && lower.contains("cargo")
    {
        return IndexErrorCategory::CargoUnavailable;
    }
    if lower.contains("permission denied") || lower.contains("access is denied") {
        return IndexErrorCategory::PermissionDenied;
    }
    if lower.contains("could not find `cargo.toml`")
        || lower.contains("manifest path") && lower.contains("does not exist")
        || lower.contains("workspace root")
    {
        return IndexErrorCategory::WorkspaceRoot;
    }
    if lower.contains("failed to parse manifest")
        || lower.contains("unclosed table")
        || lower.contains("toml parse error")
        || lower.contains("expected `]`")
        || lower.contains("invalid tom")
        || lower.contains("missing field") && lower.contains("cargo.toml")
    {
        return IndexErrorCategory::ManifestSyntax;
    }
    if lower.contains("rustup")
        || lower.contains("toolchain")
            && (lower.contains("not installed") || lower.contains("missing"))
        || lower.contains("error running `rustc`")
        || lower.contains("could not execute process `rustc")
    {
        return IndexErrorCategory::ToolchainError;
    }
    if lower.contains("no matching package")
        || lower.contains("failed to get `")
        || lower.contains("failed to select a version")
        || lower.contains("failed to load source for dependency")
        || lower.contains("attempting to make an http request")
        || lower.contains("offline mode")
        || lower.contains("failed to fetch")
        || lower.contains("unable to update registry")
        || lower.contains("failed to clone")
        || lower.contains("failed to resolve")
        || lower.contains("cannot update the lock file")
        || lower.contains("lock file") && lower.contains("needs to be updated")
    {
        return IndexErrorCategory::MissingDependency;
    }
    IndexErrorCategory::Unknown
}

/// Verified direct dependency declaration snapshot for one workspace crate target, used to
/// detect removed/renamed/re-pointed external or workspace edges across warm degradation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DirectDepSpec {
    pub extern_name: String,
    pub pkg_name: String,
    pub source_id: String,
    pub kind: String,
    pub active: bool,
    #[serde(default)]
    pub lib_root: Option<PathBuf>,
    #[serde(default)]
    pub lib_name: Option<String>,
}

/// Verified manifest entry-point & direct dependency snapshot for one workspace crate target.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WsCrateManifestSnapshot {
    pub crate_name: String,
    pub target_kind: String,
    pub pkg_dir: PathBuf,
    pub root_file: PathBuf,
    pub direct_deps: Vec<DirectDepSpec>,
}

/// Verify that a previously-complete (`Full`/`StaleFull`) workspace snapshot's member roots and
/// active direct dependencies (including external path/git/registry deps, renames, swaps, and
/// `[lib] path` entry changes) are ALL still valid in the current `--no-deps` manifest snapshot.
/// Newly added broken dependencies (e.g. a missing dep added without modifying existing edges)
/// do not invalidate verified existing edges.
pub fn stale_full_manifest_still_valid(
    old_full: &[WsCrateManifestSnapshot],
    new_degraded: &[WsCrateManifestSnapshot],
) -> bool {
    if old_full.is_empty() || new_degraded.is_empty() || old_full.len() != new_degraded.len() {
        return false;
    }
    for old_c in old_full {
        let Some(new_c) = new_degraded.iter().find(|nc| {
            nc.crate_name == old_c.crate_name
                && nc.target_kind == old_c.target_kind
                && nc.pkg_dir == old_c.pkg_dir
        }) else {
            return false;
        };
        if old_c.root_file != new_c.root_file {
            return false;
        }
        for old_dep in &old_c.direct_deps {
            if !old_dep.active {
                continue;
            }
            if old_dep.source_id.starts_with("path:") && old_dep.lib_root.is_none() {
                return false;
            }
            if !new_c.direct_deps.contains(old_dep) {
                return false;
            }
        }
    }
    true
}

/// Strip `# ...` comments outside single/double quotes from a single TOML line.
fn strip_toml_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' => return &line[..i],
                _ => {}
            }
        }
    }
    line
}

/// Parse a simple TOML string literal value (`"..."` or `'...'`).
fn parse_toml_string_val(raw: &str) -> Option<String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Some(inner.to_owned());
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next()? {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            } else {
                out.push(ch);
            }
        }
        return Some(out);
    }
    None
}

/// Resolve a path dependency's actual library entry file and normalized library crate name
/// directly from `<dep_dir>/Cargo.toml` (uniform across `Full` and `--no-deps` discovery).
/// Returns `None` if the manifest is missing/unreadable or no library entry point can be proved.
fn resolve_path_dep_lib_entry(
    dep_dir: &Path,
    fallback_pkg_name: &str,
) -> Option<(PathBuf, String)> {
    let manifest_path = dep_dir.join("Cargo.toml");
    let text = fs::read_to_string(&manifest_path).ok()?;
    parse_path_dep_lib_entry_from_toml(&text, dep_dir, fallback_pkg_name)
}

/// Split a single TOML key-value line at the first `=` outside quotes.
fn split_toml_key_val(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'=' => return Some((&line[..i], &line[i + 1..])),
                _ => {}
            }
        }
    }
    None
}

/// Parse a TOML bare/quoted/dotted key path (`lib`, `"lib"."path"`, `'path'`, `lib."path"`).
fn parse_toml_key_segments(raw: &str) -> Option<Vec<String>> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut segs = Vec::new();
    loop {
        s = s.trim_start();
        if s.is_empty() {
            return None;
        }
        let seg = if s.starts_with('"') {
            let bytes = s.as_bytes();
            let mut i = 1;
            let mut escape = false;
            let mut end = None;
            while i < bytes.len() {
                let b = bytes[i];
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    end = Some(i);
                    break;
                }
                i += 1;
            }
            let close = end?;
            let parsed = parse_toml_string_val(&s[..=close])?;
            s = &s[close + 1..];
            parsed
        } else if s.starts_with('\'') {
            let rest = &s[1..];
            let close = rest.find('\'')?;
            let parsed = rest[..close].to_owned();
            s = &rest[close + 1..];
            parsed
        } else {
            let end = s
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .unwrap_or(s.len());
            if end == 0 {
                return None;
            }
            let parsed = s[..end].to_owned();
            s = &s[end..];
            parsed
        };
        segs.push(seg);
        s = s.trim_start();
        if s.is_empty() {
            return Some(segs);
        }
        s = s.strip_prefix('.')?;
    }
}

/// Split comma-separated entries of a single-line TOML inline table `{ a = 1, "path" = "src/new.rs" }`.
fn split_toml_inline_table_entries(inner: &str) -> Option<Vec<&str>> {
    let bytes = inner.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    let mut depth = 0u32;
    let mut start = 0usize;
    let mut out = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    if depth == 0 {
                        return None;
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => {
                    let part = inner[start..i].trim();
                    if !part.is_empty() {
                        out.push(part);
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    if in_double || in_single || depth != 0 {
        return None;
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    Some(out)
}

fn parse_path_dep_lib_entry_from_toml(
    toml_text: &str,
    dep_dir: &Path,
    fallback_pkg_name: &str,
) -> Option<(PathBuf, String)> {
    let mut section: Vec<String> = Vec::new();
    let mut lib_path: Option<String> = None;
    let mut lib_name: Option<String> = None;
    let mut pkg_name: Option<String> = None;
    let mut autolib_disabled = false;
    let mut saw_lib_path = false;
    let mut lib_path_invalid = false;
    let mut multi_delim: Option<&str> = None;

    for raw_line in toml_text.lines() {
        if let Some(delim) = multi_delim {
            if raw_line.contains(delim) {
                multi_delim = None;
            }
            continue;
        }
        let line = strip_toml_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line.starts_with("[[") && line.ends_with("]]") {
                section = vec!["__array__".to_owned()];
                continue;
            }
            let inner = &line[1..line.len() - 1];
            section =
                parse_toml_key_segments(inner).unwrap_or_else(|| vec!["__invalid__".to_owned()]);
            continue;
        }
        if let Some((k_raw, v_raw)) = split_toml_key_val(line) {
            let v_trim = v_raw.trim();
            let starts_multi = (v_trim.starts_with("\"\"\"") && !v_trim[3..].contains("\"\"\""))
                || (v_trim.starts_with("'''") && !v_trim[3..].contains("'''"));
            let Some(key_segs) = parse_toml_key_segments(k_raw) else {
                if section.len() == 1 && section[0] == "lib" {
                    lib_path_invalid = true;
                }
                if starts_multi {
                    multi_delim = Some(if v_trim.starts_with("\"\"\"") {
                        "\"\"\""
                    } else {
                        "'''"
                    });
                }
                continue;
            };
            let mut full: Vec<&str> = Vec::with_capacity(section.len() + key_segs.len());
            for s in &section {
                full.push(s.as_str());
            }
            for k in &key_segs {
                full.push(k.as_str());
            }
            if starts_multi {
                if full.as_slice() == ["lib", "path"] {
                    saw_lib_path = true;
                    lib_path_invalid = true;
                }
                multi_delim = Some(if v_trim.starts_with("\"\"\"") {
                    "\"\"\""
                } else {
                    "'''"
                });
                continue;
            }
            match full.as_slice() {
                ["lib", "path"] => {
                    saw_lib_path = true;
                    match parse_toml_string_val(v_trim) {
                        Some(p) if !p.is_empty() => lib_path = Some(p),
                        _ => lib_path_invalid = true,
                    }
                }
                ["lib", "name"] => {
                    if let Some(n) = parse_toml_string_val(v_trim) {
                        lib_name = Some(n);
                    }
                }
                ["lib"] if v_trim.starts_with('{') => {
                    let Some(inner) = v_trim.strip_prefix('{').and_then(|x| x.strip_suffix('}'))
                    else {
                        lib_path_invalid = true;
                        continue;
                    };
                    let Some(entries) = split_toml_inline_table_entries(inner) else {
                        lib_path_invalid = true;
                        continue;
                    };
                    for entry in entries {
                        let Some((ik, iv)) = split_toml_key_val(entry) else {
                            lib_path_invalid = true;
                            continue;
                        };
                        let Some(ik_segs) = parse_toml_key_segments(ik) else {
                            lib_path_invalid = true;
                            continue;
                        };
                        let iv_trim = iv.trim();
                        if ik_segs.len() == 1 && ik_segs[0] == "path" {
                            saw_lib_path = true;
                            match parse_toml_string_val(iv_trim) {
                                Some(p) if !p.is_empty() => lib_path = Some(p),
                                _ => lib_path_invalid = true,
                            }
                        } else if ik_segs.len() == 1
                            && ik_segs[0] == "name"
                            && let Some(n) = parse_toml_string_val(iv_trim)
                        {
                            lib_name = Some(n);
                        }
                    }
                }
                ["package", "name"] => {
                    if let Some(n) = parse_toml_string_val(v_trim) {
                        pkg_name = Some(n);
                    }
                }
                ["package", "autolib"] if v_trim == "false" => {
                    autolib_disabled = true;
                }
                _ => {}
            }
        }
    }

    if lib_path_invalid {
        return None;
    }

    let rel = match lib_path.as_deref() {
        Some(p) if !p.is_empty() => Path::new(p),
        _ if saw_lib_path || autolib_disabled => return None,
        _ => Path::new("src/lib.rs"),
    };
    let full = if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        dep_dir.join(rel)
    };
    if !full.is_file() {
        return None;
    }
    let eff_name = lib_name
        .as_deref()
        .or(pkg_name.as_deref())
        .unwrap_or(fallback_pkg_name);
    Some((canonicalize_clean(&full), normalize_crate_ident(eff_name)))
}

/// Raw `rustc --print cfg` output captured during workspace discovery so cold indexing
/// reuses it without spawning a duplicate `rustc --print cfg` subprocess.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedTargetCfg {
    pub cwd: PathBuf,
    pub rustc_cmd: OsString,
    pub target: Option<String>,
    pub toolchain_probe_key: String,
    pub raw: String,
}

/// Complete discovered workspace + dependency + sysroot crate graph.
#[derive(Debug, Clone)]
pub struct DiscoveredWorkspace {
    pub workspace_root: PathBuf,
    pub target_directory: PathBuf,
    pub crates: Vec<DiscoveredCrate>,
    pub num_ws_crates: usize,
    pub num_ext_crates: usize,
    pub num_sysroot_crates: usize,
    pub completeness: IndexCompleteness,
    pub degraded_reason: Option<String>,
    pub error_category: Option<IndexErrorCategory>,
    pub ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    /// Raw `rustc --print cfg` captured during Cargo discovery (reused by `index_workspace`).
    pub detected_cfg_raw: Option<DetectedTargetCfg>,
}

impl DiscoveredWorkspace {
    /// Return the raw `rustc --print cfg` output captured during discovery when workspace
    /// toolchain context, active `rustc` command, and target triple match.
    pub fn reusable_target_cfg_raw(
        &self,
        ws_dir: &Path,
        rustc_cmd: &OsStr,
        target: Option<&str>,
    ) -> Option<&str> {
        let cached = self.detected_cfg_raw.as_ref()?;
        if cached.rustc_cmd.as_os_str() != rustc_cmd || cached.target.as_deref() != target {
            return None;
        }
        let req_cwd = canonicalize_clean(ws_dir);
        let req_probe_key = crate::stamp::compute_toolchain_probe_key(&req_cwd, ws_dir, rustc_cmd);
        if cached.toolchain_probe_key == req_probe_key {
            Some(cached.raw.as_str())
        } else {
            None
        }
    }
}

/// Run `cargo metadata` (preferring `--offline`, falling back to normal resolution) and
/// discover workspace crates, external dependency crates, and optional sysroot `std` crates.
pub fn discover_workspace(
    manifest_path: &Path,
    include_std: bool,
) -> io::Result<DiscoveredWorkspace> {
    discover_workspace_with_mode(manifest_path, include_std, false)
}

/// Discover workspace crates; when `offline_only` is `true`, never invoke networked `cargo metadata`.
pub fn discover_workspace_with_mode(
    manifest_path: &Path,
    include_std: bool,
    offline_only: bool,
) -> io::Result<DiscoveredWorkspace> {
    discover_workspace_with_config(
        manifest_path,
        include_std,
        offline_only,
        &CargoConfig::default(),
    )
}

/// Discover workspace crates under an explicit single-active target & Cargo feature configuration.
pub fn discover_workspace_with_config(
    manifest_path: &Path,
    include_std: bool,
    offline_only: bool,
    cargo_cfg: &CargoConfig,
) -> io::Result<DiscoveredWorkspace> {
    discover_workspace_with_fallback(manifest_path, include_std, offline_only, cargo_cfg, false)
}

/// Discover workspace crates, optionally falling back to offline `cargo metadata --no-deps`
/// (with verified direct workspace-member path edges only) when full `cargo metadata` fails.
///
/// Healthy workspaces pay ZERO extra Cargo invocations. CLI/CI callers pass
/// `allow_degraded_fallback = false`; LSP startup/refresh passes `true`.
#[cold]
pub fn discover_workspace_with_fallback(
    manifest_path: &Path,
    include_std: bool,
    offline_only: bool,
    cargo_cfg: &CargoConfig,
    allow_degraded_fallback: bool,
) -> io::Result<DiscoveredWorkspace> {
    let manifest = crate::stamp::resolve_manifest_file(manifest_path);

    if manifest
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(crate::is_rust_project_json_name)
    {
        return discover_rust_project_workspace(&manifest, include_std);
    }

    let LoadedMetadata {
        metadata,
        completeness,
        degraded_reason,
        error_category,
        effective_triple,
    } = load_cargo_metadata_with_fallback(
        &manifest,
        offline_only,
        cargo_cfg,
        allow_degraded_fallback,
    )?;
    let workspace_root = metadata.workspace_root.clone().into_std_path_buf();
    let target_directory = metadata.target_directory.clone().into_std_path_buf();

    let ws_member_set: FxHashSet<&PackageId> = metadata.workspace_members.iter().collect();
    let pkg_map: FxHashMap<&PackageId, &Package> =
        metadata.packages.iter().map(|p| (&p.id, p)).collect();

    // Map PackageId -> enabled Cargo features & raw NodeDeps from `resolve`.
    let mut node_features: FxHashMap<&PackageId, Vec<String>> = FxHashMap::default();
    let mut node_deps: FxHashMap<&PackageId, Vec<(String, &PackageId)>> = FxHashMap::default();
    let mut resolved_pkg_ids: Vec<&PackageId> = Vec::new();
    let mut degraded_enabled_opt_deps: FxHashMap<&PackageId, FxHashSet<String>> =
        FxHashMap::default();

    if let Some(resolve) = metadata.resolve.as_ref() {
        for node in &resolve.nodes {
            resolved_pkg_ids.push(&node.id);
            let feats: Vec<String> = node
                .features
                .iter()
                .map(|f| f.as_str().to_owned())
                .collect();
            node_features.insert(&node.id, feats);

            let mut deps = Vec::with_capacity(node.deps.len());
            for nd in &node.deps {
                // Skip pure build-script-only dependencies (e.g. `cc`, `bindgen` used only by build.rs).
                if !nd.dep_kinds.is_empty()
                    && nd
                        .dep_kinds
                        .iter()
                        .all(|dk| dk.kind == DependencyKind::Build)
                {
                    continue;
                }
                let extern_name = normalize_crate_ident(&nd.name);
                deps.push((extern_name, &nd.pkg));
            }
            node_deps.insert(&node.id, deps);
        }
    } else {
        let norm_cfg = cargo_cfg.normalized();
        for pkg in &metadata.packages {
            resolved_pkg_ids.push(&pkg.id);
            if ws_member_set.contains(&pkg.id) {
                let (feats, opt_deps) = compute_conservative_member_features(pkg, &norm_cfg);
                node_features.insert(&pkg.id, feats);
                degraded_enabled_opt_deps.insert(&pkg.id, opt_deps);
            }
        }
    }

    let mut crates: Vec<DiscoveredCrate> = Vec::new();
    // Tracks which `PackageId` owns each crate (to wire `deps` after all crates have IDs).
    let mut crate_owner_pkg: Vec<Option<PackageId>> = Vec::new();
    // Tracks whether each crate receives dev-dependencies (`test`, `example`, `bench` targets).
    let mut crate_is_test: Vec<bool> = Vec::new();
    // Tracks target kind (`"lib"`, `"bin"`, `"test"`, `"example"`, `"bench"`) for manifest snapshot comparison.
    let mut crate_target_kind: Vec<&'static str> = Vec::new();
    // Tracks target `required_features` for verifying degraded edge wiring.
    let mut crate_required_features: Vec<Vec<String>> = Vec::new();
    // Maps `PackageId` -> library `crate_id` (dependency target for other crates).
    let mut pkg_to_lib_crate: FxHashMap<PackageId, u16> = FxHashMap::default();
    // For bin crates inside a package that also has a lib crate: implicit dep `(lib_name, lib_cid)`.
    let mut implicit_own_lib: Vec<Option<(String, u16)>> = Vec::new();

    // 1. Discover workspace member crates FIRST so their crate_ids are `0..num_ws_crates`.
    let mut ws_pkgs: Vec<&Package> = metadata
        .workspace_members
        .iter()
        .filter_map(|id| pkg_map.get(id).copied())
        .collect();
    rsym_store::sort_unstable_by_cmp(&mut ws_pkgs, |a, b| {
        a.name
            .as_str()
            .cmp(b.name.as_str())
            .then_with(|| a.id.cmp(&b.id))
    });

    fn sort_cargo_targets(targets: &mut [&Target]) {
        rsym_store::sort_unstable_by_cmp(targets, |a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| a.src_path.cmp(&b.src_path))
        });
    }

    for pkg in ws_pkgs {
        let pkg_dir = pkg
            .manifest_path
            .parent()
            .map(|p| p.as_std_path().to_path_buf())
            .unwrap_or_else(|| workspace_root.clone());
        let feats = node_features.get(&pkg.id).cloned().unwrap_or_default();

        let lib_target = pkg
            .targets
            .iter()
            .find(|t| is_library_target(t) && t.src_path.as_std_path().is_file());
        let mut bin_targets: Vec<&Target> = pkg
            .targets
            .iter()
            .filter(|t| t.is_bin() && t.src_path.as_std_path().is_file())
            .collect();
        sort_cargo_targets(&mut bin_targets);

        let mut test_targets: Vec<&Target> = pkg
            .targets
            .iter()
            .filter(|t| t.is_test() && t.src_path.as_std_path().is_file())
            .collect();
        sort_cargo_targets(&mut test_targets);

        let mut example_targets: Vec<&Target> = pkg
            .targets
            .iter()
            .filter(|t| t.is_example() && t.src_path.as_std_path().is_file())
            .collect();
        sort_cargo_targets(&mut example_targets);

        let mut bench_targets: Vec<&Target> = pkg
            .targets
            .iter()
            .filter(|t| t.is_bench() && t.src_path.as_std_path().is_file())
            .collect();
        sort_cargo_targets(&mut bench_targets);

        // Collect bin/test/example/bench roots & dirs so the lib target does not duplicate them.
        let mut excluded_files: FxHashSet<PathBuf> = FxHashSet::default();
        let mut excluded_dirs: FxHashSet<PathBuf> = FxHashSet::default();
        // Pre-compute bin-only submodules declared by `src/main.rs` (when `src/lib.rs` also exists)
        // so `mod ui;` inside `main.rs` belongs to the bin crate instead of being stolen by `lib`.
        let lib_declared_mods: FxHashSet<PathBuf> = lib_target
            .map(|lt| collect_declared_out_of_line_mods(lt.src_path.as_std_path()))
            .unwrap_or_default();
        let mut bin_extra_files: FxHashMap<PathBuf, Vec<PathBuf>> = FxHashMap::default();
        for bt in &bin_targets {
            let bp = bt.src_path.as_std_path().to_path_buf();
            excluded_files.insert(bp.clone());
            if let Some(parent) = bp.parent() {
                if parent.file_name().and_then(|s| s.to_str()) == Some("bin") {
                    excluded_dirs.insert(parent.to_path_buf());
                } else if let Some(grand) = parent.parent()
                    && grand.file_name().and_then(|s| s.to_str()) == Some("bin")
                {
                    excluded_dirs.insert(grand.to_path_buf());
                } else if lib_target.is_some() {
                    let bin_mods = collect_declared_out_of_line_mods(&bp);
                    let mut extra = Vec::new();
                    for f in bin_mods {
                        if f != bp {
                            if !lib_declared_mods.contains(&f) {
                                excluded_files.insert(f.clone());
                            }
                            extra.push(f);
                        }
                    }
                    extra.sort();
                    extra.dedup();
                    if !extra.is_empty() {
                        bin_extra_files.insert(bp, extra);
                    }
                }
            }
        }
        for (targets, dir_name) in [
            (&test_targets, "tests"),
            (&example_targets, "examples"),
            (&bench_targets, "benches"),
        ] {
            for t in targets {
                let tp = t.src_path.as_std_path().to_path_buf();
                excluded_files.insert(tp.clone());
                if let Some(parent) = tp.parent() {
                    if parent.file_name().and_then(|s| s.to_str()) == Some(dir_name) {
                        excluded_dirs.insert(parent.to_path_buf());
                    } else if let Some(grand) = parent.parent()
                        && grand.file_name().and_then(|s| s.to_str()) == Some(dir_name)
                    {
                        excluded_dirs.insert(grand.to_path_buf());
                    }
                }
            }
        }

        let mut next_crate_id = crates.len();
        let mut own_lib_info: Option<(String, u16)> = None;
        let mut seen_root_files: FxHashSet<PathBuf> = FxHashSet::default();
        let mut push_ws_target = |target: &Target,
                                  root_file: PathBuf,
                                  files: Vec<PathBuf>,
                                  is_test: bool,
                                  target_kind: &'static str,
                                  own_lib: Option<(String, u16)>|
         -> (u16, String) {
            let crate_id = crates.len() as u16;
            let crate_name = normalize_crate_ident(&target.name);
            crates.push(DiscoveredCrate {
                crate_id,
                name: crate_name.clone(),
                shard_kind: SHARD_KIND_WORKSPACE,
                is_workspace: true,
                edition: parse_cargo_edition(&target.edition),
                root_dir: choose_root_dir(&pkg_dir, &root_file),
                root_file,
                files,
                features: feats.clone(),
                deps: Vec::new(),
                rev_deps: Vec::new(),
            });
            crate_owner_pkg.push(Some(pkg.id.clone()));
            crate_is_test.push(is_test);
            crate_target_kind.push(target_kind);
            crate_required_features.push(target.required_features.clone());
            implicit_own_lib.push(own_lib);
            (crate_id, crate_name)
        };

        if let Some(lt) = lib_target {
            let root_file = lt.src_path.as_std_path().to_path_buf();
            let files = discover_crate_files(&root_file, true, &excluded_files, &excluded_dirs);
            seen_root_files.insert(root_file.clone());
            let (crate_id, crate_name) = push_ws_target(lt, root_file, files, false, "lib", None);
            next_crate_id = crate_id as usize + 1;
            pkg_to_lib_crate.insert(pkg.id.clone(), crate_id);
            own_lib_info = Some((crate_name, crate_id));
        }

        let has_lib = lib_target.is_some();
        for bt in bin_targets {
            let root_file = bt.src_path.as_std_path().to_path_buf();
            if !seen_root_files.insert(root_file.clone()) {
                continue;
            }
            let files = discover_bin_files(
                &root_file,
                has_lib,
                bin_extra_files
                    .get(&root_file)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                &excluded_files,
                &excluded_dirs,
            );
            let (crate_id, _) =
                push_ws_target(bt, root_file, files, false, "bin", own_lib_info.clone());
            next_crate_id = crate_id as usize + 1;
        }

        // Integration test, example, and bench targets (`tests/`, `examples/`, `benches/`).
        for (aux_targets, dir_name, target_kind) in [
            (test_targets, "tests", "test"),
            (example_targets, "examples", "example"),
            (bench_targets, "benches", "bench"),
        ] {
            let sibling_roots: FxHashSet<PathBuf> = aux_targets
                .iter()
                .map(|t| crate::extract::normalize_path(t.src_path.as_std_path()))
                .collect();
            for t in aux_targets {
                if next_crate_id >= (u16::MAX as usize - 16) {
                    break;
                }
                let root_file = t.src_path.as_std_path().to_path_buf();
                if !seen_root_files.insert(root_file.clone()) {
                    continue;
                }
                let files = discover_auxiliary_target_files(&root_file, dir_name, &sibling_roots);
                let (crate_id, _) =
                    push_ws_target(t, root_file, files, true, target_kind, own_lib_info.clone());
                next_crate_id = crate_id as usize + 1;
            }
        }
    }
    let num_ws_crates = crates.len();

    // 2. Discover external Cargo dependency crates from `resolve.nodes` (non-workspace packages).
    let mut ext_pkgs: Vec<&Package> = resolved_pkg_ids
        .into_iter()
        .filter(|id| !ws_member_set.contains(id))
        .filter_map(|id| pkg_map.get(id).copied())
        .collect();
    rsym_store::sort_unstable_by_cmp(&mut ext_pkgs, |a, b| {
        a.name
            .as_str()
            .cmp(b.name.as_str())
            .then_with(|| a.version.cmp(&b.version))
            .then_with(|| a.id.cmp(&b.id))
    });
    ext_pkgs.dedup_by(|a, b| a.id == b.id);

    let empty_files: FxHashSet<PathBuf> = FxHashSet::default();
    let empty_dirs: FxHashSet<PathBuf> = FxHashSet::default();

    for pkg in ext_pkgs {
        let Some(lt) = pkg
            .targets
            .iter()
            .find(|t| is_library_target(t) && t.src_path.as_std_path().is_file())
        else {
            continue;
        };
        if crates.len() >= (u16::MAX as usize - 16) {
            break;
        }
        let crate_id = crates.len() as u16;
        let pkg_dir = pkg
            .manifest_path
            .parent()
            .map(|p| p.as_std_path().to_path_buf())
            .unwrap_or_else(|| {
                lt.src_path
                    .as_std_path()
                    .parent()
                    .unwrap_or(Path::new(""))
                    .to_path_buf()
            });
        let root_file = lt.src_path.as_std_path().to_path_buf();
        let crate_name = normalize_crate_ident(&lt.name);
        let files = discover_crate_files(&root_file, false, &empty_files, &empty_dirs);
        let feats = node_features.get(&pkg.id).cloned().unwrap_or_default();

        pkg_to_lib_crate.insert(pkg.id.clone(), crate_id);
        crates.push(DiscoveredCrate {
            crate_id,
            name: crate_name,
            shard_kind: SHARD_KIND_EXTERNAL,
            is_workspace: false,
            edition: parse_cargo_edition(&lt.edition),
            root_dir: choose_root_dir(&pkg_dir, &root_file),
            root_file,
            files,
            features: feats,
            deps: Vec::new(),
            rev_deps: Vec::new(),
        });
        crate_owner_pkg.push(Some(pkg.id.clone()));
        crate_is_test.push(false);
        crate_target_kind.push("lib");
        crate_required_features.push(Vec::new());
        implicit_own_lib.push(None);
    }
    let num_ext_crates = crates.len() - num_ws_crates;

    // 3. Discover sysroot `std` crates (`core`, `alloc`, `std`, `proc_macro`) when enabled.
    let mut sysroot_ids: FxHashMap<&'static str, u16> = FxHashMap::default();
    if include_std && let Some(library_dir) = discover_sysroot_library_dir(Some(&workspace_root)) {
        for &std_name in &["core", "alloc", "std", "proc_macro"] {
            let crate_dir = library_dir.join(std_name);
            let root_file = crate_dir.join("src").join("lib.rs");
            if !root_file.is_file() {
                continue;
            }
            if crates.len() >= (u16::MAX as usize - 1) {
                break;
            }
            let crate_id = crates.len() as u16;
            let edition = read_edition_from_toml(&crate_dir.join("Cargo.toml")).unwrap_or(2024);
            let files = discover_crate_files(&root_file, false, &empty_files, &empty_dirs);
            sysroot_ids.insert(std_name, crate_id);
            crates.push(DiscoveredCrate {
                crate_id,
                name: std_name.to_owned(),
                shard_kind: SHARD_KIND_SYSROOT,
                is_workspace: false,
                edition,
                root_dir: crate_dir,
                root_file,
                files,
                features: Vec::new(),
                deps: Vec::new(),
                rev_deps: Vec::new(),
            });
            crate_owner_pkg.push(None);
            crate_is_test.push(false);
            crate_target_kind.push("lib");
            crate_required_features.push(Vec::new());
            implicit_own_lib.push(None);
        }
    }
    let num_sysroot_crates = crates.len() - num_ws_crates - num_ext_crates;

    // 4. Wire directed extern-crate dependencies from `resolve.nodes` (full metadata) OR
    //    verified direct workspace-member path declarations (`--no-deps` degraded fallback)
    //    + own-lib + sysroot edges.
    let norm_cfg = cargo_cfg.normalized();
    let (snap_target_cfg, detected_cfg_raw) = detect_target_cfg_for_deps(
        &workspace_root,
        norm_cfg.target.as_deref(),
        effective_triple.as_deref(),
    );
    if metadata.resolve.is_some() {
        for cid in 0..crates.len() {
            let mut edges: Vec<(String, u16)> = Vec::new();
            if let Some(pkg_id) = crate_owner_pkg[cid].as_ref()
                && let Some(raw_deps) = node_deps.get(pkg_id)
            {
                for (extern_name, target_pkg) in raw_deps {
                    if let Some(&target_cid) = pkg_to_lib_crate.get(*target_pkg) {
                        if target_cid == cid as u16 {
                            continue;
                        }
                        let name = if extern_name.is_empty() {
                            crates[target_cid as usize].name.clone()
                        } else {
                            extern_name.clone()
                        };
                        edges.push((name, target_cid));
                    }
                }
            }
            if let Some((lib_name, lib_cid)) = implicit_own_lib[cid].as_ref() {
                edges.push((lib_name.clone(), *lib_cid));
            }
            edges.sort();
            edges.dedup();
            crates[cid].deps = edges;
        }
    } else {
        // Degraded `--no-deps` mode: ONLY wire direct workspace-member path dependencies that
        // are positively verified by canonical manifest path, package name identity, library
        // target existence, dependency kind, optional-feature state, target cfg, and
        // `required_features`. Never guess by name alone and never scan disk for excluded crates.
        let target_cfg = snap_target_cfg.as_ref();
        let mut member_dir_to_pkg: FxHashMap<PathBuf, &Package> = FxHashMap::default();
        for id in &metadata.workspace_members {
            if let Some(&pkg) = pkg_map.get(id)
                && let Some(dir) = pkg.manifest_path.parent()
            {
                member_dir_to_pkg.insert(canonicalize_clean(dir.as_std_path()), pkg);
            }
        }
        for cid in 0..crates.len() {
            let mut edges: Vec<(String, u16)> = Vec::new();
            let req_feats_ok = if crate_required_features[cid].is_empty() {
                true
            } else {
                crate_owner_pkg[cid]
                    .as_ref()
                    .and_then(|pid| node_features.get(pid))
                    .is_some_and(|enabled| {
                        crate_required_features[cid]
                            .iter()
                            .all(|rf| enabled.iter().any(|ef| ef == rf))
                    })
            };
            if req_feats_ok
                && let Some(pkg_id) = crate_owner_pkg[cid].as_ref()
                && let Some(&pkg) = pkg_map.get(pkg_id)
            {
                let pkg_dir = pkg
                    .manifest_path
                    .parent()
                    .map(|p| canonicalize_clean(p.as_std_path()))
                    .unwrap_or_else(|| canonicalize_clean(&workspace_root));
                let is_test = crate_is_test[cid];
                let enabled_opt = degraded_enabled_opt_deps.get(pkg_id);

                for dep in &pkg.dependencies {
                    // Only direct `path` dependencies are verifiable in `--no-deps` mode.
                    let Some(ref dep_path_raw) = dep.path else {
                        continue;
                    };
                    match dep.kind {
                        DependencyKind::Normal => {}
                        DependencyKind::Development if is_test => {}
                        _ => continue,
                    }
                    if dep.optional {
                        let dep_key = dep.rename.as_deref().unwrap_or(dep.name.as_str());
                        let opt_enabled = norm_cfg.all_features
                            || enabled_opt.is_some_and(|set| set.contains(dep_key));
                        if !opt_enabled {
                            continue;
                        }
                    }
                    if let Some(ref plat) = dep.target
                        && !platform_matches_active_target(
                            &plat.to_string(),
                            effective_triple.as_deref(),
                            target_cfg,
                        )
                    {
                        continue;
                    }
                    let dep_abs = if dep_path_raw.as_std_path().is_absolute() {
                        canonicalize_clean(dep_path_raw.as_std_path())
                    } else {
                        canonicalize_clean(&pkg_dir.join(dep_path_raw.as_std_path()))
                    };
                    let Some(&target_pkg) = member_dir_to_pkg.get(&dep_abs) else {
                        // Excluded or non-workspace path dep: never scan disk or guess by name.
                        continue;
                    };
                    if target_pkg.name.as_str() != dep.name.as_str() {
                        continue;
                    }
                    let Some(&target_cid) = pkg_to_lib_crate.get(&target_pkg.id) else {
                        continue;
                    };
                    if target_cid == cid as u16 {
                        continue;
                    }
                    let extern_name = match dep.rename.as_deref() {
                        Some(r) if !r.is_empty() => normalize_crate_ident(r),
                        _ => crates[target_cid as usize].name.clone(),
                    };
                    if !extern_name.is_empty() {
                        edges.push((extern_name, target_cid));
                    }
                }
            }
            if req_feats_ok && let Some((lib_name, lib_cid)) = implicit_own_lib[cid].as_ref() {
                edges.push((lib_name.clone(), *lib_cid));
            }
            edges.sort();
            edges.dedup();
            crates[cid].deps = edges;
        }
    }

    // Wire real sysroot inter-crate dependencies: `alloc -> core`, `std -> core, alloc`, `proc_macro -> core, std`.
    wire_sysroot_edges(&mut crates, &sysroot_ids);

    // 5. Compute transitive workspace reverse-dependency lists (unlimited crates).
    compute_rev_deps(&mut crates, num_ws_crates);

    // 6. Capture canonical workspace manifest snapshot (crate roots + direct deps, uniform across
    //    both Full and `--no-deps` discovery) so warm degradation never keeps stale external edges
    //    or obsolete `[lib] path` entry points.
    //    When healthy `cargo metadata` resolved a path dep package, prefer Cargo's authoritative
    //    library target `src_path` and `name`; fall back to TOML parsing only for excluded path
    //    deps absent from `--no-deps` metadata.
    let mut pkg_lib_by_dir_name: FxHashMap<(PathBuf, String), (PathBuf, String)> =
        FxHashMap::default();
    for p in &metadata.packages {
        if let Some(dir) = p.manifest_path.parent()
            && let Some(lt) = p.targets.iter().find(|t| t.is_lib())
        {
            pkg_lib_by_dir_name.insert(
                (canonicalize_clean(dir.as_std_path()), p.name.to_string()),
                (
                    canonicalize_clean(lt.src_path.as_std_path()),
                    normalize_crate_ident(&lt.name),
                ),
            );
        }
    }
    let mut ws_manifest_snapshot: Vec<WsCrateManifestSnapshot> = Vec::with_capacity(num_ws_crates);
    for cid in 0..num_ws_crates {
        let c = &crates[cid];
        let Some(pkg_id) = crate_owner_pkg[cid].as_ref() else {
            continue;
        };
        let Some(&pkg) = pkg_map.get(pkg_id) else {
            continue;
        };
        let pkg_dir = pkg
            .manifest_path
            .parent()
            .map(|p| canonicalize_clean(p.as_std_path()))
            .unwrap_or_else(|| canonicalize_clean(&workspace_root));
        let is_test = crate_is_test[cid];
        let (_, opt_deps) = compute_conservative_member_features(pkg, &norm_cfg);
        let mut direct_deps = Vec::new();
        for dep in &pkg.dependencies {
            let kind_str = match dep.kind {
                DependencyKind::Normal => "normal",
                DependencyKind::Development if is_test => "dev",
                _ => continue,
            };
            let extern_name = match dep.rename.as_deref() {
                Some(r) if !r.is_empty() => normalize_crate_ident(r),
                _ => normalize_crate_ident(&dep.name),
            };
            let (source_id, lib_root, lib_name) = if let Some(ref dep_path_raw) = dep.path {
                let dep_abs = if dep_path_raw.as_std_path().is_absolute() {
                    canonicalize_clean(dep_path_raw.as_std_path())
                } else {
                    canonicalize_clean(&pkg_dir.join(dep_path_raw.as_std_path()))
                };
                let (lr, ln) = if let Some((r, n)) =
                    pkg_lib_by_dir_name.get(&(dep_abs.clone(), dep.name.clone()))
                {
                    (Some(r.clone()), Some(n.clone()))
                } else {
                    match resolve_path_dep_lib_entry(&dep_abs, &dep.name) {
                        Some((r, n)) => (Some(r), Some(n)),
                        None => (None, None),
                    }
                };
                (format!("path:{}", dep_abs.display()), lr, ln)
            } else {
                (
                    format!(
                        "src:{}:req:{}",
                        dep.source.as_ref().map(|s| s.repr.as_str()).unwrap_or(""),
                        dep.req
                    ),
                    None,
                    None,
                )
            };
            let opt_ok = if dep.optional {
                let dep_key = dep.rename.as_deref().unwrap_or(dep.name.as_str());
                norm_cfg.all_features || opt_deps.contains(dep_key)
            } else {
                true
            };
            let target_ok = dep.target.as_ref().is_none_or(|plat| {
                platform_matches_active_target(
                    &plat.to_string(),
                    effective_triple.as_deref(),
                    snap_target_cfg.as_ref(),
                )
            });
            direct_deps.push(DirectDepSpec {
                extern_name,
                pkg_name: dep.name.clone(),
                source_id,
                kind: kind_str.to_owned(),
                active: opt_ok && target_ok,
                lib_root,
                lib_name,
            });
        }
        direct_deps.sort_unstable();
        direct_deps.dedup();
        ws_manifest_snapshot.push(WsCrateManifestSnapshot {
            crate_name: c.name.clone(),
            target_kind: crate_target_kind[cid].to_owned(),
            pkg_dir,
            root_file: canonicalize_clean(&c.root_file),
            direct_deps,
        });
    }
    ws_manifest_snapshot.sort_unstable();

    Ok(DiscoveredWorkspace {
        workspace_root,
        target_directory,
        crates,
        num_ws_crates,
        num_ext_crates,
        num_sysroot_crates,
        completeness,
        degraded_reason,
        error_category,
        ws_manifest_snapshot,
        detected_cfg_raw,
    })
}

fn detect_host_triple(workspace_dir: Option<&Path>) -> Option<String> {
    let rustc_bin = crate::active_rustc_cmd();
    let mut cmd = Command::new(&rustc_bin);
    cmd.env("RUSTUP_AUTO_INSTALL", "0").arg("-vV");
    if let Some(dir) = workspace_dir
        && dir.is_dir()
    {
        let canon = canonicalize_clean(dir);
        cmd.current_dir(canon);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some(host) = line.strip_prefix("host:") {
            let trimmed = host.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

struct LoadedMetadata {
    metadata: Metadata,
    completeness: IndexCompleteness,
    degraded_reason: Option<String>,
    error_category: Option<IndexErrorCategory>,
    effective_triple: Option<String>,
}

fn cargo_net_offline_env() -> bool {
    std::env::var("CARGO_NET_OFFLINE")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn metadata_timeout_for(is_online_retry: bool) -> Duration {
    if let Ok(raw) = std::env::var("RSYM_CARGO_METADATA_TIMEOUT_SECS")
        && let Ok(secs) = raw.trim().parse::<u64>()
        && secs > 0
    {
        return Duration::from_secs(secs);
    }
    if is_online_retry {
        Duration::from_secs(20)
    } else {
        Duration::from_secs(30)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetadataExecPhase {
    SpawnFailed,
    TimedOut,
    CargoExited,
    InvalidJson,
}

struct MetadataExecError {
    phase: MetadataExecPhase,
    kind: io::ErrorKind,
    message: String,
}

fn classify_metadata_exec_error(err: &MetadataExecError) -> IndexErrorCategory {
    match err.phase {
        MetadataExecPhase::SpawnFailed => IndexErrorCategory::CargoUnavailable,
        MetadataExecPhase::TimedOut => IndexErrorCategory::CargoTimeout,
        MetadataExecPhase::CargoExited | MetadataExecPhase::InvalidJson => {
            classify_index_error(&err.message)
        }
    }
}

#[cfg(unix)]
fn set_fd_nonblocking(fd: std::os::unix::io::RawFd) {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
}

#[cfg(unix)]
fn kill_process_group(pgid: libc::pid_t) {
    if pgid > 0 {
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
}

#[cfg(unix)]
fn drain_nonblocking_fd(fd: std::os::unix::io::RawFd, buf: &mut Vec<u8>) -> (usize, bool) {
    let mut chunk = [0u8; 16384];
    let mut total = 0usize;
    loop {
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n > 0 {
            let n = n as usize;
            buf.extend_from_slice(&chunk[..n]);
            total += n;
        } else if n == 0 {
            return (total, true);
        } else {
            let err = io::Error::last_os_error();
            match err.kind() {
                io::ErrorKind::Interrupted => continue,
                io::ErrorKind::WouldBlock => return (total, false),
                _ => return (total, true),
            }
        }
    }
}

#[cfg(unix)]
#[cold]
fn exec_metadata_with_timeout(
    meta_cmd: &MetadataCommand,
    timeout: Duration,
) -> Result<Metadata, MetadataExecError> {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::process::CommandExt;

    let mut cmd = meta_cmd.cargo_command();
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    // Isolate Cargo and any spawned descendants into their own process group so timeout or
    // orphan-pipe cleanup terminates only this command's process tree and never leaks pipes/FDs.
    cmd.process_group(0);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = if e.kind() == io::ErrorKind::NotFound {
                format!("cargo binary not found: {e}")
            } else {
                format!("failed to spawn cargo: {e}")
            };
            return Err(MetadataExecError {
                phase: MetadataExecPhase::SpawnFailed,
                kind: e.kind(),
                message: msg,
            });
        }
    };
    let pgid = child.id() as libc::pid_t;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    if let Some(ref p) = stdout_pipe {
        set_fd_nonblocking(p.as_raw_fd());
    }
    if let Some(ref p) = stderr_pipe {
        set_fd_nonblocking(p.as_raw_fd());
    }

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut out_eof = stdout_pipe.is_none();
    let mut err_eof = stderr_pipe.is_none();
    let mut exit_status: Option<std::process::ExitStatus> = None;
    let mut post_exit_deadline: Option<Instant> = None;
    let start = Instant::now();
    let overall_deadline = start + timeout;
    const POST_EXIT_PIPE_GRACE: Duration = Duration::from_millis(150);

    let status = loop {
        // 1. Drain any immediately available bytes from stdout/stderr without blocking.
        let mut drained_any = false;
        if !out_eof && let Some(ref p) = stdout_pipe {
            let (n, eof) = drain_nonblocking_fd(p.as_raw_fd(), &mut stdout);
            if n > 0 {
                drained_any = true;
            }
            if eof {
                out_eof = true;
                stdout_pipe = None;
            }
        }
        if !err_eof && let Some(ref p) = stderr_pipe {
            let (n, eof) = drain_nonblocking_fd(p.as_raw_fd(), &mut stderr);
            if n > 0 {
                drained_any = true;
            }
            if eof {
                err_eof = true;
                stderr_pipe = None;
            }
        }
        if drained_any && exit_status.is_some() {
            let next_grace = (Instant::now() + POST_EXIT_PIPE_GRACE).min(overall_deadline);
            post_exit_deadline = Some(next_grace);
        }

        // 2. Reap direct child if still running, or finish once exited + pipes drained/bounded.
        if let Some(st) = exit_status {
            if out_eof && err_eof {
                break st;
            }
            if post_exit_deadline.is_some_and(|d| Instant::now() >= d)
                || Instant::now() >= overall_deadline
            {
                // Direct child exited, but a descendant is still holding stdout/stderr write ends open.
                kill_process_group(pgid);
                if !out_eof && let Some(ref p) = stdout_pipe {
                    let _ = drain_nonblocking_fd(p.as_raw_fd(), &mut stdout);
                }
                if !err_eof && let Some(ref p) = stderr_pipe {
                    let _ = drain_nonblocking_fd(p.as_raw_fd(), &mut stderr);
                }
                stdout_pipe = None;
                stderr_pipe = None;
                break st;
            }
        } else {
            match child.try_wait() {
                Ok(Some(st)) => {
                    exit_status = Some(st);
                    post_exit_deadline =
                        Some((Instant::now() + POST_EXIT_PIPE_GRACE).min(overall_deadline));
                    continue;
                }
                Ok(None) => {
                    if Instant::now() >= overall_deadline {
                        kill_process_group(pgid);
                        let _ = child.kill();
                        let _ = child.wait();
                        drop(stdout_pipe);
                        drop(stderr_pipe);
                        return Err(MetadataExecError {
                            phase: MetadataExecPhase::TimedOut,
                            kind: io::ErrorKind::TimedOut,
                            message: format!(
                                "cargo metadata timed out after {}s",
                                timeout.as_secs()
                            ),
                        });
                    }
                }
                Err(e) => {
                    kill_process_group(pgid);
                    let _ = child.kill();
                    let _ = child.wait();
                    drop(stdout_pipe);
                    drop(stderr_pipe);
                    return Err(MetadataExecError {
                        phase: MetadataExecPhase::CargoExited,
                        kind: e.kind(),
                        message: format!("failed waiting on cargo metadata: {e}"),
                    });
                }
            }
        }

        // 3. Wait for pipe activity or short tick (<= 15ms) via `poll`, zero extra threads.
        let active_deadline = post_exit_deadline
            .unwrap_or(overall_deadline)
            .min(overall_deadline);
        let rem = active_deadline.saturating_duration_since(Instant::now());
        let wait_ms = rem.as_millis().min(15) as libc::c_int;
        let mut fds = [
            libc::pollfd {
                fd: stdout_pipe.as_ref().map_or(-1, AsRawFd::as_raw_fd),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: stderr_pipe.as_ref().map_or(-1, AsRawFd::as_raw_fd),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        if fds[0].fd < 0 && fds[1].fd < 0 {
            std::thread::sleep(Duration::from_millis(wait_ms.max(1) as u64));
        } else {
            let _ = unsafe { libc::poll(fds.as_mut_ptr(), 2, wait_ms.max(1)) };
        }
    };

    drop(stdout_pipe);
    drop(stderr_pipe);
    parse_metadata_subprocess_output(status, &stdout, &stderr)
}

#[cfg(not(unix))]
#[cold]
fn exec_metadata_with_timeout(
    meta_cmd: &MetadataCommand,
    timeout: Duration,
) -> Result<Metadata, MetadataExecError> {
    let mut cmd = meta_cmd.cargo_command();
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = if e.kind() == io::ErrorKind::NotFound {
                format!("cargo binary not found: {e}")
            } else {
                format!("failed to spawn cargo: {e}")
            };
            return Err(MetadataExecError {
                phase: MetadataExecPhase::SpawnFailed,
                kind: e.kind(),
                message: msg,
            });
        }
    };
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let (out_tx, out_rx) = std::sync::mpsc::channel();
    let (err_tx, err_rx) = std::sync::mpsc::channel();
    let _out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        let _ = out_tx.send(buf);
    });
    let _err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        let _ = err_tx.send(buf);
    });

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_rx.recv_timeout(Duration::from_millis(150));
                    let _ = err_rx.recv_timeout(Duration::from_millis(150));
                    return Err(MetadataExecError {
                        phase: MetadataExecPhase::TimedOut,
                        kind: io::ErrorKind::TimedOut,
                        message: format!("cargo metadata timed out after {}s", timeout.as_secs()),
                    });
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_rx.recv_timeout(Duration::from_millis(150));
                let _ = err_rx.recv_timeout(Duration::from_millis(150));
                return Err(MetadataExecError {
                    phase: MetadataExecPhase::CargoExited,
                    kind: e.kind(),
                    message: format!("failed waiting on cargo metadata: {e}"),
                });
            }
        }
    };
    let pipe_deadline = Duration::from_millis(250);
    let stdout = out_rx.recv_timeout(pipe_deadline).unwrap_or_default();
    let stderr = err_rx.recv_timeout(pipe_deadline).unwrap_or_default();
    parse_metadata_subprocess_output(status, &stdout, &stderr)
}

#[cold]
fn parse_metadata_subprocess_output(
    status: std::process::ExitStatus,
    stdout: &[u8],
    stderr: &[u8],
) -> Result<Metadata, MetadataExecError> {
    if !status.success() {
        let stderr_str = String::from_utf8_lossy(stderr).into_owned();
        let kind = if stderr_str
            .to_ascii_lowercase()
            .contains("permission denied")
        {
            io::ErrorKind::PermissionDenied
        } else {
            io::ErrorKind::Other
        };
        return Err(MetadataExecError {
            phase: MetadataExecPhase::CargoExited,
            kind,
            message: stderr_str,
        });
    }
    let stdout_str = String::from_utf8_lossy(stdout);
    MetadataCommand::parse(stdout_str.as_ref()).map_err(|e| MetadataExecError {
        phase: MetadataExecPhase::InvalidJson,
        kind: io::ErrorKind::InvalidData,
        message: format!("invalid cargo metadata JSON: {e}"),
    })
}

fn wire_sysroot_edges(crates: &mut [DiscoveredCrate], sysroot_ids: &FxHashMap<&str, u16>) {
    const SYSROOT_EDGES: &[(&str, &[&str])] = &[
        ("alloc", &["core"]),
        ("std", &["core", "alloc"]),
        ("proc_macro", &["core", "std"]),
    ];
    for &(from_name, targets) in SYSROOT_EDGES {
        if let Some(&from_cid) = sysroot_ids.get(from_name) {
            let mut edges = Vec::new();
            for &t_name in targets {
                if let Some(&to_cid) = sysroot_ids.get(t_name) {
                    edges.push((t_name.to_owned(), to_cid));
                }
            }
            edges.sort();
            edges.dedup();
            crates[from_cid as usize].deps = edges;
        }
    }
}

fn load_cargo_metadata_with_fallback(
    manifest_path: &Path,
    offline_only: bool,
    cargo_cfg: &CargoConfig,
    allow_degraded_fallback: bool,
) -> io::Result<LoadedMetadata> {
    match fs::File::open(manifest_path) {
        Ok(f) => {
            if f.metadata().is_ok_and(|m| !m.is_file()) {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    tag_error_with_category(
                        IndexErrorCategory::WorkspaceRoot,
                        &format!("manifest path `{}` is not a file", manifest_path.display()),
                    ),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                tag_error_with_category(
                    IndexErrorCategory::WorkspaceRoot,
                    &format!("manifest path `{}` does not exist", manifest_path.display()),
                ),
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                tag_error_with_category(
                    IndexErrorCategory::PermissionDenied,
                    &format!(
                        "root manifest `{}` is unreadable (permission denied): {e}",
                        manifest_path.display()
                    ),
                ),
            ));
        }
        Err(e) => {
            return Err(io::Error::new(
                e.kind(),
                tag_error_with_category(
                    IndexErrorCategory::WorkspaceRoot,
                    &format!(
                        "manifest path `{}` cannot be read: {e}",
                        manifest_path.display()
                    ),
                ),
            ));
        }
    }
    let norm = cargo_cfg.normalized();
    let is_auto_features = norm.is_auto_features();
    let platform = norm
        .target
        .clone()
        .or_else(|| detect_host_triple(manifest_path.parent()));
    let mut base_opts = Vec::with_capacity(6);
    if let Some(ref triple) = platform {
        base_opts.push("--filter-platform".to_owned());
        base_opts.push(triple.clone());
    }
    if norm.all_features {
        base_opts.push("--all-features".to_owned());
    } else {
        if norm.no_default_features {
            base_opts.push("--no-default-features".to_owned());
        }
        if !norm.features.is_empty() && !is_auto_features {
            base_opts.push("--features".to_owned());
            base_opts.push(norm.features.join(","));
        }
    }
    let online_opts = base_opts.clone();
    let mut offline_opts = base_opts;
    offline_opts.push("--offline".to_owned());

    let manifest_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
        .map(canonicalize_clean);

    let build_cmd = |opts: Vec<String>, no_deps: bool| -> MetadataCommand {
        let mut cmd = MetadataCommand::new();
        cmd.env("RUSTUP_AUTO_INSTALL", "0")
            .manifest_path(manifest_path)
            .other_options(opts);
        if no_deps {
            cmd.no_deps();
        }
        if let Some(ref dir) = manifest_dir {
            cmd.current_dir(dir);
        }
        cmd
    };

    let try_upgrade_auto_features = |meta: Metadata, allow_online: bool| -> Metadata {
        if !is_auto_features || !workspace_has_default_empty_feature_crate(&meta) {
            return meta;
        }
        let mut all_opts = Vec::with_capacity(4);
        if let Some(ref triple) = platform {
            all_opts.push("--filter-platform".to_owned());
            all_opts.push(triple.clone());
        }
        all_opts.push("--all-features".to_owned());
        let mut off_all = all_opts.clone();
        off_all.push("--offline".to_owned());
        let cmd_off = build_cmd(off_all, false);
        if let Ok(upgraded) = exec_metadata_with_timeout(&cmd_off, metadata_timeout_for(false)) {
            return upgraded;
        }
        if allow_online && !offline_only && !cargo_net_offline_env() {
            let cmd_on = build_cmd(all_opts, false);
            if let Ok(upgraded) = exec_metadata_with_timeout(&cmd_on, metadata_timeout_for(true)) {
                return upgraded;
            }
        }
        meta
    };

    let offline_cmd = build_cmd(offline_opts.clone(), false);
    let full_err: MetadataExecError =
        match exec_metadata_with_timeout(&offline_cmd, metadata_timeout_for(false)) {
            Ok(meta) => {
                let meta = try_upgrade_auto_features(meta, false);
                return Ok(LoadedMetadata {
                    metadata: meta,
                    completeness: IndexCompleteness::Full,
                    degraded_reason: None,
                    error_category: None,
                    effective_triple: platform,
                });
            }
            Err(offline_err) => {
                let offline_cat = classify_metadata_exec_error(&offline_err);
                let skip_online = offline_only
                    || cargo_net_offline_env()
                    || matches!(
                        offline_cat,
                        IndexErrorCategory::CargoUnavailable
                            | IndexErrorCategory::ManifestSyntax
                            | IndexErrorCategory::WorkspaceRoot
                            | IndexErrorCategory::PermissionDenied
                            | IndexErrorCategory::ToolchainError
                            | IndexErrorCategory::CargoTimeout
                    );
                if skip_online {
                    offline_err
                } else {
                    let online_cmd = build_cmd(online_opts, false);
                    match exec_metadata_with_timeout(&online_cmd, metadata_timeout_for(true)) {
                        Ok(meta) => {
                            let meta = try_upgrade_auto_features(meta, true);
                            return Ok(LoadedMetadata {
                                metadata: meta,
                                completeness: IndexCompleteness::Full,
                                degraded_reason: None,
                                error_category: None,
                                effective_triple: platform,
                            });
                        }
                        Err(online_err) => MetadataExecError {
                            phase: online_err.phase,
                            kind: online_err.kind,
                            message: format!(
                                "{} (offline: {})",
                                online_err.message,
                                sanitize_error_summary(&offline_err.message)
                            ),
                        },
                    }
                }
            }
        };

    let err_cat = classify_metadata_exec_error(&full_err);
    let clean_reason = sanitize_error_summary(&full_err.message);

    // Strictly offline `--no-deps` fallback when permitted (LSP only), preserving manifest, cwd,
    // config, toolchain, and original error without ever touching the network or modifying disk.
    // Allowed whenever Cargo was actually executable and the root manifest was readable — including
    // dependency/lockfile/git-checkout PermissionDenied errors where `--no-deps` still succeeds.
    if allow_degraded_fallback
        && full_err.phase != MetadataExecPhase::SpawnFailed
        && !matches!(
            err_cat,
            IndexErrorCategory::CargoUnavailable
                | IndexErrorCategory::WorkspaceRoot
                | IndexErrorCategory::IndexWriteError
        )
    {
        let no_deps_opts = vec!["--offline".to_owned()];
        let no_deps_cmd = build_cmd(no_deps_opts, true);
        if let Ok(meta) = exec_metadata_with_timeout(&no_deps_cmd, metadata_timeout_for(false)) {
            return Ok(LoadedMetadata {
                metadata: meta,
                completeness: IndexCompleteness::WorkspaceOnly,
                degraded_reason: Some(clean_reason),
                error_category: Some(err_cat),
                effective_triple: platform,
            });
        }
    }

    Err(io::Error::new(
        full_err.kind,
        tag_error_with_category(
            err_cat,
            &format!(
                "cargo metadata failed for {}: {clean_reason}",
                manifest_path.display()
            ),
        ),
    ))
}

fn detect_target_cfg_for_deps(
    workspace_root: &Path,
    explicit_target: Option<&str>,
    effective_triple: Option<&str>,
) -> (Option<CfgOptions>, Option<DetectedTargetCfg>) {
    let rustc_cmd = crate::active_rustc_cmd();
    if let Some(raw) = CfgOptions::detect_target_raw_in(
        Some(rustc_cmd.as_os_str()),
        explicit_target,
        Some(workspace_root),
    ) {
        let cfg = CfgOptions::from_rustc_print_cfg(&raw);
        let canon_cwd = canonicalize_clean(workspace_root);
        let toolchain_probe_key = crate::stamp::compute_toolchain_probe_key(
            &canon_cwd,
            workspace_root,
            rustc_cmd.as_os_str(),
        );
        let cached = DetectedTargetCfg {
            cwd: canon_cwd,
            rustc_cmd,
            target: explicit_target.map(str::to_owned),
            toolchain_probe_key,
            raw,
        };
        return (Some(cfg), Some(cached));
    }
    (effective_triple.map(CfgOptions::target_fallback), None)
}

fn platform_matches_active_target(
    plat_str: &str,
    effective_triple: Option<&str>,
    target_cfg: Option<&CfgOptions>,
) -> bool {
    let trimmed = plat_str.trim();
    if let Some(inner) = trimmed
        .strip_prefix("cfg(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let Some(cfg) = target_cfg else {
            return false;
        };
        return cfg.eval_partial(&rsym_cfg::parse_cfg(inner)) == Some(true);
    }
    effective_triple.is_some_and(|t| t == trimmed)
}

/// Conservatively compute enabled intra-package features and proven-enabled optional dependencies
/// for a workspace member when `cargo metadata --no-deps` omits `resolve`.
/// Unknown feature states remain unenabled (never blindly enabled).
fn compute_conservative_member_features(
    pkg: &Package,
    norm_cfg: &CargoConfig,
) -> (Vec<String>, FxHashSet<String>) {
    let mut enabled: FxHashSet<String> = FxHashSet::default();
    let mut opt_deps: FxHashSet<String> = FxHashSet::default();
    let mut queue: Vec<String> = Vec::new();

    if norm_cfg.all_features {
        for feat in pkg.features.keys() {
            if enabled.insert(feat.clone()) {
                queue.push(feat.clone());
            }
        }
        for dep in &pkg.dependencies {
            if dep.optional {
                let key = dep.rename.as_deref().unwrap_or(dep.name.as_str());
                opt_deps.insert(key.to_owned());
            }
        }
    } else {
        if !norm_cfg.no_default_features
            && pkg.features.contains_key("default")
            && enabled.insert("default".to_owned())
        {
            queue.push("default".to_owned());
        }
        for req in &norm_cfg.features {
            if let Some((pkg_part, feat_part)) = req.split_once('/') {
                if pkg_part == pkg.name.as_str() {
                    if pkg.features.contains_key(feat_part) && enabled.insert(feat_part.to_owned())
                    {
                        queue.push(feat_part.to_owned());
                    } else {
                        opt_deps.insert(feat_part.to_owned());
                    }
                }
            } else if pkg.features.contains_key(req.as_str()) {
                if enabled.insert(req.clone()) {
                    queue.push(req.clone());
                }
            } else {
                // Could be an implicit optional-dependency feature name.
                if pkg.dependencies.iter().any(|d| {
                    d.optional && d.rename.as_deref().unwrap_or(d.name.as_str()) == req.as_str()
                }) {
                    opt_deps.insert(req.clone());
                }
            }
        }
    }

    let mut idx = 0usize;
    while idx < queue.len() && idx < 256 {
        let cur = queue[idx].clone();
        idx += 1;
        if let Some(sub_list) = pkg.features.get(&cur) {
            for item in sub_list {
                if let Some(dep_name) = item.strip_prefix("dep:") {
                    opt_deps.insert(dep_name.to_owned());
                } else if let Some((dep_part, _)) = item.split_once('/') {
                    if let Some(weak) = dep_part.strip_suffix('?') {
                        let _ = weak; // Weak dep feature does not enable an optional dep by itself.
                    } else {
                        opt_deps.insert(dep_part.to_owned());
                    }
                } else if pkg.features.contains_key(item.as_str()) {
                    if enabled.insert(item.clone()) {
                        queue.push(item.clone());
                    }
                } else if pkg.dependencies.iter().any(|d| {
                    d.optional && d.rename.as_deref().unwrap_or(d.name.as_str()) == item.as_str()
                }) {
                    opt_deps.insert(item.clone());
                }
            }
        }
    }

    let mut out: Vec<String> = enabled.into_iter().collect();
    out.sort();
    (out, opt_deps)
}

fn is_library_target(t: &Target) -> bool {
    t.is_lib()
        || t.is_proc_macro()
        || t.is_rlib()
        || t.is_dylib()
        || t.is_cdylib()
        || t.is_staticlib()
}

#[inline]
pub fn normalize_crate_ident(name: &str) -> String {
    name.replace('-', "_")
}

fn parse_cargo_edition(ed: &CargoEdition) -> u16 {
    match ed.as_str() {
        "2015" => 2015,
        "2018" => 2018,
        "2021" => 2021,
        "2024" => 2024,
        other => other.parse::<u16>().unwrap_or(2021),
    }
}

fn choose_root_dir(pkg_dir: &Path, root_file: &Path) -> PathBuf {
    if root_file.starts_with(pkg_dir) {
        pkg_dir.to_path_buf()
    } else {
        root_file.parent().unwrap_or(pkg_dir).to_path_buf()
    }
}

/// Discover the active Rust toolchain's `rust-src` library directory (`<sysroot>/lib/rustlib/src/rust/library`),
/// honoring `$RUSTC` and workspace toolchain overrides (`rust-toolchain.toml`).
pub fn discover_sysroot_library_dir_for(workspace_dir: Option<&Path>) -> Option<PathBuf> {
    discover_sysroot_library_dir(workspace_dir)
}

fn discover_sysroot_library_dir(workspace_dir: Option<&Path>) -> Option<PathBuf> {
    let rustc_bin = crate::active_rustc_cmd();
    let mut cmd = Command::new(&rustc_bin);
    cmd.env("RUSTUP_AUTO_INSTALL", "0")
        .args(["--print", "sysroot"]);
    if let Some(dir) = workspace_dir
        && dir.is_dir()
    {
        let canon = canonicalize_clean(dir);
        cmd.current_dir(canon);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if sysroot.is_empty() {
        return None;
    }
    let lib_dir = PathBuf::from(sysroot).join("lib/rustlib/src/rust/library");
    if lib_dir.is_dir() {
        Some(lib_dir)
    } else {
        None
    }
}

fn read_edition_from_toml(toml_path: &Path) -> Option<u16> {
    let text = fs::read_to_string(toml_path).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("edition") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let val = val.trim().trim_matches('"').trim_matches('\'');
                if let Ok(ed) = val.parse::<u16>() {
                    return Some(ed);
                }
            }
        }
    }
    None
}

/// Discover all `.rs` files for a crate starting from `root_file` (`files[0]` is ALWAYS `root_file`).
pub(crate) fn discover_crate_files(
    root_file: &Path,
    is_workspace: bool,
    excluded_files: &FxHashSet<PathBuf>,
    excluded_dirs: &FxHashSet<PathBuf>,
) -> Vec<PathBuf> {
    let mut rest: Vec<PathBuf> = Vec::new();
    let skip_names: &[&str] = if is_workspace {
        &["target", ".git"]
    } else {
        &["target", "tests", "benches", "examples", "vendor", ".git"]
    };

    if let Some(src_dir) = root_file.parent() {
        collect_rs_files(
            src_dir,
            skip_names,
            excluded_files,
            excluded_dirs,
            &mut rest,
        );
    }

    rest.retain(|p| p != root_file);
    rest.sort();
    rest.dedup();

    let mut files = Vec::with_capacity(rest.len() + 1);
    files.push(root_file.to_path_buf());
    files.extend(rest);
    files
}

/// Discover `.rs` files for a binary target without duplicating a sibling library target's `src/` tree.
fn discover_bin_files(
    root_file: &Path,
    pkg_has_lib: bool,
    extra_declared_mods: &[PathBuf],
    excluded_files: &FxHashSet<PathBuf>,
    excluded_dirs: &FxHashSet<PathBuf>,
) -> Vec<PathBuf> {
    let parent = root_file.parent();
    let parent_name = parent.and_then(|p| p.file_name()).and_then(|s| s.to_str());
    let grand_name = parent
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str());

    // Case 1: `src/bin/<name>/main.rs` -> owns everything inside `src/bin/<name>/`.
    if grand_name == Some("bin")
        && let Some(dir) = parent
    {
        let empty_f = FxHashSet::default();
        let empty_d = FxHashSet::default();
        let mut rest = Vec::new();
        collect_rs_files(dir, &["target", ".git"], &empty_f, &empty_d, &mut rest);
        rest.retain(|p| p != root_file);
        rest.sort();
        rest.dedup();
        let mut out = Vec::with_capacity(rest.len() + 1);
        out.push(root_file.to_path_buf());
        out.extend(rest);
        return out;
    }

    // Case 2: `src/bin/<name>.rs` -> owns itself + optional sibling subdir `src/bin/<name>/`.
    if parent_name == Some("bin") {
        let mut rest = Vec::new();
        if let (Some(dir), Some(stem)) = (parent, root_file.file_stem()) {
            let sub = dir.join(stem);
            if sub.is_dir() {
                let empty_f = FxHashSet::default();
                let empty_d = FxHashSet::default();
                collect_rs_files(&sub, &["target", ".git"], &empty_f, &empty_d, &mut rest);
            }
        }
        rest.retain(|p| p != root_file);
        rest.sort();
        rest.dedup();
        let mut out = Vec::with_capacity(rest.len() + 1);
        out.push(root_file.to_path_buf());
        out.extend(rest);
        return out;
    }

    // Case 3: `src/main.rs` in a package that ALSO has `src/lib.rs` -> `src/main.rs` plus any
    // out-of-line submodules declared from `src/main.rs` (avoiding duplicating unrelated `lib` files).
    if pkg_has_lib {
        let mut out = Vec::with_capacity(1 + extra_declared_mods.len());
        out.push(root_file.to_path_buf());
        out.extend(extra_declared_mods.iter().cloned());
        return out;
    }

    // Case 4: binary-only package (`src/main.rs` with no `src/lib.rs`) -> owns `src/` (minus other bins).
    let mut own_excl = excluded_files.clone();
    own_excl.remove(root_file);
    discover_crate_files(root_file, true, &own_excl, excluded_dirs)
}

/// Recursively collect out-of-line `mod foo;` (and `#[path = "..."] mod foo;`) files reachable
/// from a crate root (`lib.rs`, `main.rs`, or `tests/*.rs`) without building an AST.
fn collect_declared_out_of_line_mods(root_file: &Path) -> FxHashSet<PathBuf> {
    let empty = FxHashSet::default();
    collect_declared_out_of_line_mods_excluding(root_file, &empty)
}

fn collect_declared_out_of_line_mods_excluding(
    root_file: &Path,
    excluded_roots: &FxHashSet<PathBuf>,
) -> FxHashSet<PathBuf> {
    let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
    let norm_root = crate::extract::normalize_path(root_file);
    let mut stack: Vec<(PathBuf, bool)> = vec![(root_file.to_path_buf(), true)];
    while let Some((file_path, is_root)) = stack.pop() {
        let Ok(src) = fs::read_to_string(&file_path) else {
            continue;
        };
        let Some(parent_dir) = file_path.parent() else {
            continue;
        };
        let stem = file_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let is_dir_mod = is_root || stem == "mod" || stem == "lib" || stem == "main";
        let base_dir = if is_dir_mod {
            parent_dir.to_path_buf()
        } else {
            parent_dir.join(stem)
        };

        let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, &src);
        let mut sig_toks: Vec<(rsym_parser::SyntaxKind, &str)> = Vec::with_capacity(lexed.len());
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if !matches!(
                k,
                rsym_parser::SyntaxKind::WHITESPACE | rsym_parser::SyntaxKind::COMMENT
            ) {
                sig_toks.push((k, lexed.text(i)));
            }
        }
        let mut brace_depth = 0i32;
        // Stack of `(entered_brace_depth, dir_path)` for inline `mod foo { ... }` blocks so
        // nested out-of-line `mod bar;` inside `mod support { pub(crate) mod mpsc; }` resolves
        // to `<base_dir>/support/mpsc.rs` (e.g. integration test helpers in `tests/*.rs`).
        let mut mod_dir_stack: Vec<(i32, PathBuf)> = Vec::new();
        let mut pending_inline_mod_dir: Option<PathBuf> = None;
        let mut pending_path: Option<String> = None;
        let mut i = 0usize;
        while i < sig_toks.len() {
            let at_mod_level = brace_depth == mod_dir_stack.len() as i32;
            match sig_toks[i].0 {
                rsym_parser::SyntaxKind::L_CURLY => {
                    brace_depth += 1;
                    if let Some(dir) = pending_inline_mod_dir.take() {
                        mod_dir_stack.push((brace_depth, dir));
                    }
                    pending_path = None;
                }
                rsym_parser::SyntaxKind::R_CURLY => {
                    if mod_dir_stack.last().is_some_and(|&(d, _)| d == brace_depth) {
                        mod_dir_stack.pop();
                    }
                    brace_depth = (brace_depth - 1).max(0);
                    pending_inline_mod_dir = None;
                    pending_path = None;
                }
                rsym_parser::SyntaxKind::POUND if at_mod_level => {
                    // Check `#[path = "..."]`
                    if i + 5 < sig_toks.len()
                        && sig_toks[i + 1].0 == rsym_parser::SyntaxKind::L_BRACK
                        && sig_toks[i + 2].1 == "path"
                        && sig_toks[i + 3].0 == rsym_parser::SyntaxKind::EQ
                        && sig_toks[i + 4].0 == rsym_parser::SyntaxKind::STRING
                    {
                        let raw = sig_toks[i + 4].1;
                        if let Some(unq) = rsym_parser::unescape_rust_string_literal(raw.trim()) {
                            pending_path = Some(unq);
                        }
                    }
                }
                rsym_parser::SyntaxKind::MOD_KW if at_mod_level => {
                    let cur_base = mod_dir_stack
                        .last()
                        .map(|(_, p)| p.as_path())
                        .unwrap_or(base_dir.as_path());
                    if i + 2 < sig_toks.len()
                        && sig_toks[i + 1].0 == rsym_parser::SyntaxKind::IDENT
                        && sig_toks[i + 2].0 == rsym_parser::SyntaxKind::L_CURLY
                    {
                        let mod_name = sig_toks[i + 1]
                            .1
                            .strip_prefix("r#")
                            .unwrap_or(sig_toks[i + 1].1);
                        let next_dir = if let Some(ref p_attr) = pending_path {
                            cur_base.join(p_attr)
                        } else {
                            cur_base.join(mod_name)
                        };
                        pending_inline_mod_dir = Some(next_dir);
                        pending_path = None;
                    } else if i + 2 < sig_toks.len()
                        && sig_toks[i + 1].0 == rsym_parser::SyntaxKind::IDENT
                        && sig_toks[i + 2].0 == rsym_parser::SyntaxKind::SEMICOLON
                    {
                        let mod_name = sig_toks[i + 1]
                            .1
                            .strip_prefix("r#")
                            .unwrap_or(sig_toks[i + 1].1);
                        let candidate = if let Some(ref p_attr) = pending_path {
                            let c1 = crate::extract::normalize_path(&cur_base.join(p_attr));
                            let c2 = crate::extract::normalize_path(&parent_dir.join(p_attr));
                            if c1.is_file() {
                                Some(c1)
                            } else if c2.is_file() {
                                Some(c2)
                            } else {
                                None
                            }
                        } else {
                            let f1 = crate::extract::normalize_path(
                                &cur_base.join(format!("{mod_name}.rs")),
                            );
                            let f2 = crate::extract::normalize_path(
                                &cur_base.join(mod_name).join("mod.rs"),
                            );
                            if f1.is_file() {
                                Some(f1)
                            } else if f2.is_file() {
                                Some(f2)
                            } else {
                                None
                            }
                        };
                        let is_explicit_path = pending_path.is_some();
                        if let Some(sub_file) = candidate
                            && sub_file != norm_root
                            && (is_explicit_path || !excluded_roots.contains(&sub_file))
                            && visited.insert(sub_file.clone())
                        {
                            stack.push((sub_file, false));
                        }
                        pending_path = None;
                    } else {
                        pending_path = None;
                    }
                }
                rsym_parser::SyntaxKind::SEMICOLON => {
                    pending_inline_mod_dir = None;
                    pending_path = None;
                }
                _ => {}
            }
            i += 1;
        }
    }
    visited
}

/// Discover `.rs` files for an integration test, example, or bench target
/// (`<dir_name>/<name>.rs`, `<dir_name>/<name>/main.rs`, or custom `[[example]]` / `[[bench]]` path),
/// including recursively declared out-of-line submodules (`mod support;`, `mod common;`, `#[path]`)
/// without stealing sibling target crate roots.
fn discover_auxiliary_target_files(
    root_file: &Path,
    target_dir_name: &str,
    sibling_roots: &FxHashSet<PathBuf>,
) -> Vec<PathBuf> {
    let parent = root_file.parent();
    let parent_name = parent.and_then(|p| p.file_name()).and_then(|s| s.to_str());
    let grand_name = parent
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str());
    let file_name = root_file.file_name().and_then(|s| s.to_str());
    let norm_root = crate::extract::normalize_path(root_file);
    let mut excluded: FxHashSet<PathBuf> = sibling_roots.clone();
    excluded.remove(&norm_root);

    let mut rest = Vec::new();
    // Case 1: `<dir>/<name>/main.rs` (or `lib.rs` for lib examples) -> owns `<dir>/<name>/`.
    if grand_name == Some(target_dir_name)
        && matches!(file_name, Some("main.rs" | "lib.rs"))
        && let Some(dir) = parent
    {
        let empty_f = FxHashSet::default();
        let empty_d = FxHashSet::default();
        collect_rs_files(dir, &["target", ".git"], &empty_f, &empty_d, &mut rest);
    } else if parent_name == Some(target_dir_name)
        && let (Some(dir), Some(stem)) = (parent, root_file.file_stem())
    {
        // Case 2: `<dir>/<name>.rs` -> owns itself + optional sibling subdir `<dir>/<name>/`.
        let sub = dir.join(stem);
        if sub.is_dir() {
            let empty_f = FxHashSet::default();
            let empty_d = FxHashSet::default();
            collect_rs_files(&sub, &["target", ".git"], &empty_f, &empty_d, &mut rest);
        }
    }

    // Also include out-of-line submodules declared by this target root (e.g.
    // `mod support;` -> `tests/support/{mod,helper}.rs` or `#[path = "../support.rs"] mod support;`).
    // Explicit `#[path = "..."]` targets are preserved even when Cargo also auto-discovered
    // `tests/support.rs` as a sibling integration test root.
    let declared_mods = collect_declared_out_of_line_mods_excluding(root_file, &excluded);
    for sub_file in &declared_mods {
        rest.push(sub_file.clone());
    }

    rest.retain(|p| {
        if p == root_file {
            return false;
        }
        let np = crate::extract::normalize_path(p);
        np != norm_root && (declared_mods.contains(&np) || !excluded.contains(&np))
    });
    rest.sort();
    rest.dedup();
    let mut out = Vec::with_capacity(rest.len() + 1);
    out.push(root_file.to_path_buf());
    out.extend(rest);
    out
}

#[cfg(test)]
fn discover_test_files(root_file: &Path, sibling_test_roots: &FxHashSet<PathBuf>) -> Vec<PathBuf> {
    discover_auxiliary_target_files(root_file, "tests", sibling_test_roots)
}

fn collect_rs_files(
    dir: &Path,
    skip_names: &[&str],
    excluded_files: &FxHashSet<PathBuf>,
    excluded_dirs: &FxHashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if excluded_dirs.contains(&path) {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|s| s.to_str())
                && !skip_names.contains(&name)
            {
                subdirs.push(path);
            }
        } else if ft.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("rs")
            && !excluded_files.contains(&path)
        {
            files.push(path);
        }
    }
    files.sort();
    subdirs.sort();
    out.extend(files);
    for sd in subdirs {
        collect_rs_files(&sd, skip_names, excluded_files, excluded_dirs, out);
    }
}

/// Compute sorted transitive reverse-dependency lists over workspace crates (`0..num_ws_crates`).
/// `crates[i].rev_deps` contains every workspace crate `j` that equals `i` or transitively depends
/// on `i`. Sysroot crates leave `rev_deps` empty because `SHARD_KIND_SYSROOT` reaches all crates.
fn compute_rev_deps(crates: &mut [DiscoveredCrate], num_ws_crates: usize) {
    let n = crates.len();
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (j, c) in crates.iter().enumerate() {
        for &(_, target_cid) in &c.deps {
            let i = target_cid as usize;
            if i < n && i != j {
                rev_adj[i].push(j);
            }
        }
    }

    let mut visited = vec![0u32; n];
    let mut stack = Vec::with_capacity(64);
    let mut epoch = 0u32;

    for i in 0..n {
        if crates[i].shard_kind == SHARD_KIND_SYSROOT {
            crates[i].rev_deps.clear();
            continue;
        }
        epoch += 1;
        let mut rev = Vec::new();
        stack.clear();
        stack.push(i);
        visited[i] = epoch;

        while let Some(u) = stack.pop() {
            if u < num_ws_crates {
                rev.push(u as u16);
            }
            for &v in &rev_adj[u] {
                if visited[v] != epoch {
                    visited[v] = epoch;
                    stack.push(v);
                }
            }
        }
        rev.sort_unstable();
        crates[i].rev_deps = rev;
    }
}

/// Returns `true` if any Cargo workspace member has an absent or empty `default` feature
/// while declaring non-internal optional features (e.g. `hyper` with `default = []`).
fn workspace_has_default_empty_feature_crate(meta: &Metadata) -> bool {
    let ws_set: FxHashSet<&PackageId> = meta.workspace_members.iter().collect();
    for pkg in &meta.packages {
        if !ws_set.contains(&pkg.id) {
            continue;
        }
        let default_empty = pkg
            .features
            .get("default")
            .is_none_or(|items| items.is_empty());
        if !default_empty {
            continue;
        }
        let has_real_feature = pkg.features.keys().any(|k| {
            k != "default"
                && !k.starts_with('_')
                && !k.eq_ignore_ascii_case("nightly")
                && !k.eq_ignore_ascii_case("unstable")
                && !k.starts_with("internal")
        });
        if has_real_feature {
            return true;
        }
    }
    false
}

#[derive(Deserialize)]
struct RustProjectJson {
    #[serde(default)]
    sysroot: Option<String>,
    #[serde(default)]
    sysroot_src: Option<String>,
    #[serde(default)]
    crates: Vec<RustProjectCrate>,
}

#[derive(Deserialize)]
struct RustProjectCrate {
    #[serde(default)]
    display_name: Option<String>,
    root_module: String,
    #[serde(default)]
    edition: Option<String>,
    #[serde(default)]
    deps: Vec<RustProjectDep>,
    #[serde(default)]
    cfg: Vec<String>,
    #[serde(default)]
    is_workspace_member: Option<bool>,
    #[serde(default)]
    source: Option<RustProjectSource>,
}

#[derive(Deserialize)]
struct RustProjectDep {
    #[serde(rename = "crate")]
    krate: usize,
    name: String,
}

#[derive(Deserialize)]
struct RustProjectSource {
    #[serde(default)]
    include_dirs: Vec<String>,
    #[serde(default)]
    exclude_dirs: Vec<String>,
}

fn parse_rust_project_edition(raw: Option<&str>) -> u16 {
    match raw.map(str::trim) {
        Some("2015") => 2015,
        Some("2018") => 2018,
        Some("2021") => 2021,
        _ => 2024,
    }
}

fn extract_features_from_cfg_list(cfgs: &[String]) -> Vec<String> {
    let mut feats = Vec::new();
    for raw in cfgs {
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix("feature") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let val = val.trim();
                let cleaned = val
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(val)
                    .trim();
                if !cleaned.is_empty() {
                    feats.push(cleaned.to_owned());
                }
            }
        }
    }
    feats.sort();
    feats.dedup();
    feats
}

/// Discover a non-Cargo workspace from a `rust-analyzer`-compatible `rust-project.json` file
/// (used by Bazel, Buck2, GN, Make, and kernel Rust builds).
#[cold]
fn discover_rust_project_workspace(
    project_json_path: &Path,
    include_std: bool,
) -> io::Result<DiscoveredWorkspace> {
    let text = fs::read_to_string(project_json_path).map_err(|e| {
        let cat = match e.kind() {
            io::ErrorKind::NotFound => IndexErrorCategory::WorkspaceRoot,
            io::ErrorKind::PermissionDenied => IndexErrorCategory::PermissionDenied,
            _ => IndexErrorCategory::Unknown,
        };
        io::Error::new(
            e.kind(),
            tag_error_with_category(
                cat,
                &format!(
                    "failed to read rust-project.json `{}`: {e}",
                    project_json_path.display()
                ),
            ),
        )
    })?;
    let proj: RustProjectJson = serde_json::from_str(&text).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            tag_error_with_category(
                IndexErrorCategory::ManifestSyntax,
                &format!(
                    "invalid rust-project.json `{}`: {e}",
                    project_json_path.display()
                ),
            ),
        )
    })?;
    let ws_root_raw = project_json_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let workspace_root = canonicalize_clean(ws_root_raw);
    let target_directory = workspace_root.join("target");

    let resolve_rel = |raw: &str| -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            canonicalize_clean(p)
        } else {
            canonicalize_clean(&workspace_root.join(p))
        }
    };

    // Order workspace member crates first (`0..num_ws_crates`) so rsym's world invariant holds.
    let mut ws_indices: Vec<usize> = Vec::new();
    let mut ext_indices: Vec<usize> = Vec::new();
    for (idx, c) in proj.crates.iter().enumerate() {
        if c.is_workspace_member.unwrap_or(true) {
            ws_indices.push(idx);
        } else {
            ext_indices.push(idx);
        }
    }

    let mut old_to_new: FxHashMap<usize, u16> = FxHashMap::default();
    let mut crates: Vec<DiscoveredCrate> = Vec::with_capacity(proj.crates.len() + 4);
    let empty_files: FxHashSet<PathBuf> = FxHashSet::default();
    let empty_dirs: FxHashSet<PathBuf> = FxHashSet::default();
    let all_crate_roots: FxHashSet<PathBuf> = proj
        .crates
        .iter()
        .map(|c| resolve_rel(&c.root_module))
        .filter(|p| p.is_file())
        .collect();

    let mut push_crate = |orig_idx: usize, is_ws: bool, crates: &mut Vec<DiscoveredCrate>| {
        if crates.len() >= (u16::MAX as usize - 16) {
            return;
        }
        let spec = &proj.crates[orig_idx];
        let root_file = resolve_rel(&spec.root_module);
        if !root_file.is_file() {
            return;
        }
        let crate_id = crates.len() as u16;
        old_to_new.insert(orig_idx, crate_id);

        let fallback_name = root_file
            .parent()
            .and_then(|p| {
                if p.file_name().and_then(|s| s.to_str()) == Some("src") {
                    p.parent()
                } else {
                    Some(p)
                }
            })
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("crate");
        let name = normalize_crate_ident(spec.display_name.as_deref().unwrap_or(fallback_name));
        let root_dir = root_file
            .parent()
            .map(|p| {
                if p.file_name().and_then(|s| s.to_str()) == Some("src") {
                    p.parent().unwrap_or(p).to_path_buf()
                } else {
                    p.to_path_buf()
                }
            })
            .unwrap_or_else(|| workspace_root.clone());

        let mut sibling_roots = all_crate_roots.clone();
        sibling_roots.remove(&root_file);

        let files = if let Some(ref src) = spec.source
            && !src.include_dirs.is_empty()
        {
            let excl_dirs: FxHashSet<PathBuf> =
                src.exclude_dirs.iter().map(|d| resolve_rel(d)).collect();
            let mut rest = Vec::new();
            for inc in &src.include_dirs {
                let inc_dir = resolve_rel(inc);
                if inc_dir.is_dir() {
                    collect_rs_files(
                        &inc_dir,
                        &["target", ".git"],
                        &sibling_roots,
                        &excl_dirs,
                        &mut rest,
                    );
                }
            }
            rest.retain(|p| p != &root_file && !sibling_roots.contains(p));
            rest.sort();
            rest.dedup();
            let mut out = Vec::with_capacity(rest.len() + 1);
            out.push(root_file.clone());
            out.extend(rest);
            out
        } else {
            discover_crate_files(&root_file, is_ws, &sibling_roots, &empty_dirs)
        };

        crates.push(DiscoveredCrate {
            crate_id,
            name,
            shard_kind: if is_ws {
                SHARD_KIND_WORKSPACE
            } else {
                SHARD_KIND_EXTERNAL
            },
            is_workspace: is_ws,
            edition: parse_rust_project_edition(spec.edition.as_deref()),
            root_dir,
            root_file,
            files,
            features: extract_features_from_cfg_list(&spec.cfg),
            deps: Vec::new(),
            rev_deps: Vec::new(),
        });
    };

    for idx in ws_indices {
        push_crate(idx, true, &mut crates);
    }
    let num_ws_crates = crates.len();
    for idx in ext_indices {
        push_crate(idx, false, &mut crates);
    }
    let num_ext_crates = crates.len() - num_ws_crates;

    // Wire crate dependencies using remapped crate IDs.
    for (orig_idx, spec) in proj.crates.iter().enumerate() {
        let Some(&from_cid) = old_to_new.get(&orig_idx) else {
            continue;
        };
        let mut edges = Vec::new();
        for dep in &spec.deps {
            if let Some(&to_cid) = old_to_new.get(&dep.krate)
                && to_cid != from_cid
            {
                let dep_name = normalize_crate_ident(&dep.name);
                if !dep_name.is_empty() {
                    edges.push((dep_name, to_cid));
                }
            }
        }
        edges.sort();
        edges.dedup();
        crates[from_cid as usize].deps = edges;
    }

    // Optional sysroot discovery (from `sysroot_src`, `sysroot`, or active rustc sysroot).
    let mut sysroot_ids: FxHashMap<&'static str, u16> = FxHashMap::default();
    if include_std {
        let explicit_lib_dir = proj
            .sysroot_src
            .as_deref()
            .map(resolve_rel)
            .filter(|p| p.is_dir())
            .or_else(|| {
                proj.sysroot.as_deref().and_then(|s| {
                    let base = resolve_rel(s);
                    let lib = base.join("lib/rustlib/src/rust/library");
                    if lib.is_dir() {
                        Some(lib)
                    } else if base.join("core/src/lib.rs").is_file() {
                        Some(base)
                    } else {
                        None
                    }
                })
            });
        let lib_dir =
            explicit_lib_dir.or_else(|| discover_sysroot_library_dir(Some(&workspace_root)));
        if let Some(library_dir) = lib_dir {
            for &std_name in &["core", "alloc", "std", "proc_macro"] {
                let crate_dir = library_dir.join(std_name);
                let root_file = crate_dir.join("src").join("lib.rs");
                if !root_file.is_file() || crates.len() >= (u16::MAX as usize - 16) {
                    continue;
                }
                let crate_id = crates.len() as u16;
                let files = discover_crate_files(&root_file, false, &empty_files, &empty_dirs);
                sysroot_ids.insert(std_name, crate_id);
                crates.push(DiscoveredCrate {
                    crate_id,
                    name: std_name.to_owned(),
                    shard_kind: SHARD_KIND_SYSROOT,
                    is_workspace: false,
                    edition: 2024,
                    root_dir: crate_dir,
                    root_file,
                    files,
                    features: Vec::new(),
                    deps: Vec::new(),
                    rev_deps: Vec::new(),
                });
            }
        }
    }
    let num_sysroot_crates = crates.len() - num_ws_crates - num_ext_crates;

    wire_sysroot_edges(&mut crates, &sysroot_ids);

    compute_rev_deps(&mut crates, num_ws_crates);

    let ws_manifest_snapshot: Vec<WsCrateManifestSnapshot> = crates
        .iter()
        .take(num_ws_crates)
        .map(|c| WsCrateManifestSnapshot {
            crate_name: c.name.clone(),
            target_kind: "lib".to_owned(),
            pkg_dir: canonicalize_clean(&c.root_dir),
            root_file: canonicalize_clean(&c.root_file),
            direct_deps: Vec::new(),
        })
        .collect();

    Ok(DiscoveredWorkspace {
        workspace_root,
        target_directory,
        crates,
        num_ws_crates,
        num_ext_crates,
        num_sysroot_crates,
        completeness: IndexCompleteness::Full,
        degraded_reason: None,
        error_category: None,
        ws_manifest_snapshot,
        detected_cfg_raw: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_category_tag_survives_truncation_and_spawn_beats_permission() {
        let long_tail = "x".repeat(400);
        let tagged = tag_error_with_category(
            IndexErrorCategory::PermissionDenied,
            &format!("cargo metadata failed: {long_tail} permission denied"),
        );
        assert_eq!(
            classify_index_error(&tagged),
            IndexErrorCategory::PermissionDenied
        );
        let summary = sanitize_error_summary(&tagged);
        assert!(!summary.contains("[rsym:cat="), "tag leaked: {summary}");
        assert!(summary.len() <= 200);

        // Non-executable cargo spawn failure must be CargoUnavailable even if OS says Permission denied.
        assert_eq!(
            classify_index_error("failed to spawn cargo: Permission denied (os error 13)"),
            IndexErrorCategory::CargoUnavailable
        );
    }

    #[cfg(unix)]
    #[test]
    fn exec_metadata_timeout_kills_descendant_and_bounds_exited_child_pipes() {
        use std::os::unix::fs::PermissionsExt;

        let base =
            std::env::temp_dir().join(format!("rsym-exec-timeout-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Direct child spawns sleeping descendant holding stdout/stderr open (`sleep 6; true`).
        let shim_desc = base.join("shim_desc.sh");
        fs::write(&shim_desc, "#!/bin/sh\nsleep 6\ntrue\n").unwrap();
        fs::set_permissions(&shim_desc, fs::Permissions::from_mode(0o755)).unwrap();

        let mut cmd = MetadataCommand::new();
        cmd.cargo_path(&shim_desc);
        let t0 = Instant::now();
        let err = exec_metadata_with_timeout(&cmd, Duration::from_millis(350))
            .expect_err("descendant sleep must time out");
        let elapsed = t0.elapsed();
        assert_eq!(err.phase, MetadataExecPhase::TimedOut);
        assert!(
            elapsed < Duration::from_secs(2),
            "descendant held pipes past timeout: elapsed={elapsed:?}"
        );

        // 2. Direct child exits immediately while background descendant keeps stdout/stderr open.
        let shim_orphan = base.join("shim_orphan.sh");
        fs::write(&shim_orphan, "#!/bin/sh\n(sleep 6) &\nexit 1\n").unwrap();
        fs::set_permissions(&shim_orphan, fs::Permissions::from_mode(0o755)).unwrap();

        let mut cmd2 = MetadataCommand::new();
        cmd2.cargo_path(&shim_orphan);
        let t1 = Instant::now();
        let err2 = exec_metadata_with_timeout(&cmd2, Duration::from_secs(4))
            .expect_err("exited child with orphan pipe holder must return promptly");
        let elapsed2 = t1.elapsed();
        assert_eq!(err2.phase, MetadataExecPhase::CargoExited);
        assert!(
            elapsed2 < Duration::from_secs(2),
            "orphan pipe holder delayed exit return: elapsed={elapsed2:?}"
        );

        // 3. Non-executable cargo binary -> SpawnFailed -> CargoUnavailable.
        let shim_noexec = base.join("shim_noexec.sh");
        fs::write(&shim_noexec, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&shim_noexec, fs::Permissions::from_mode(0o644)).unwrap();

        let mut cmd3 = MetadataCommand::new();
        cmd3.cargo_path(&shim_noexec);
        let err3 = exec_metadata_with_timeout(&cmd3, Duration::from_secs(2))
            .expect_err("non-executable cargo must fail to spawn");
        assert_eq!(err3.phase, MetadataExecPhase::SpawnFailed);
        assert_eq!(
            classify_metadata_exec_error(&err3),
            IndexErrorCategory::CargoUnavailable
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn p0_4_parse_path_dep_lib_entry_handles_quoted_toml_keys_and_invalid_lib() {
        let base = std::env::temp_dir().join(format!(
            "rsym-p04-toml-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("src")).unwrap();
        let lib_rs = base.join("src/lib.rs");
        let new_rs = base.join("src/new.rs");
        fs::write(&lib_rs, "pub fn external() -> u32 { 1 }\n").unwrap();
        fs::write(&new_rs, "pub fn external() -> u32 { 2 }\n").unwrap();
        let new_canon = canonicalize_clean(&new_rs);

        for (label, toml) in [
            (
                "double_quoted_key",
                "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[lib]\n\"path\" = \"src/new.rs\"\n",
            ),
            (
                "single_quoted_key",
                "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[lib]\n'path' = 'src/new.rs'\n",
            ),
            (
                "quoted_table_and_key",
                "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[\"lib\"]\n\"path\" = \"src/new.rs\"\n",
            ),
            (
                "dotted_quoted_key",
                "\"lib\".\"path\" = \"src/new.rs\"\n[package]\nname = \"other\"\nversion = \"0.1.0\"\n",
            ),
            (
                "inline_lib_table",
                "lib = { path = \"src/new.rs\" }\n[package]\nname = \"other\"\nversion = \"0.1.0\"\n",
            ),
        ] {
            let parsed = parse_path_dep_lib_entry_from_toml(toml, &base, "other");
            assert_eq!(
                parsed.as_ref().map(|(p, _)| p),
                Some(&new_canon),
                "{label}: expected new.rs, got {parsed:?}"
            );
        }

        // Unparseable `[lib] path` must NOT guess default `src/lib.rs`.
        let unparseable = "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[lib]\npath = 123\n";
        assert_eq!(
            parse_path_dep_lib_entry_from_toml(unparseable, &base, "other"),
            None,
            "unparseable [lib] path must return None instead of guessing src/lib.rs"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_test_files_follows_out_of_line_support_mods_without_stealing_siblings() {
        let base = std::env::temp_dir().join(format!(
            "rsym-test-mods-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("tests/support")).unwrap();
        fs::create_dir_all(base.join("tests/suite")).unwrap();
        let foo = base.join("tests/foo.rs");
        let bar = base.join("tests/bar.rs");
        let suite_main = base.join("tests/suite/main.rs");
        let suite_case = base.join("tests/suite/case_a.rs");
        let sup_mod = base.join("tests/support/mod.rs");
        let sup_helper = base.join("tests/support/helper.rs");
        fs::write(&foo, "mod support;\nmod bar;\n#[test] fn t1() {}\n").unwrap();
        fs::write(&bar, "#[test] fn t2() {}\n").unwrap();
        fs::write(
            &suite_main,
            "mod case_a;\n#[path = \"../support/mod.rs\"]\nmod support;\n",
        )
        .unwrap();
        fs::write(&suite_case, "#[test] fn t3() {}\n").unwrap();
        fs::write(&sup_mod, "pub mod helper;\n").unwrap();
        fs::write(&sup_helper, "pub fn help() -> u32 { 1 }\n").unwrap();

        let sibling_roots: FxHashSet<PathBuf> = [
            crate::extract::normalize_path(&foo),
            crate::extract::normalize_path(&bar),
            crate::extract::normalize_path(&suite_main),
        ]
        .into_iter()
        .collect();

        let foo_files = discover_test_files(&foo, &sibling_roots);
        assert_eq!(foo_files[0], foo);
        assert!(
            foo_files.contains(&sup_mod),
            "foo must find support/mod.rs: {foo_files:?}"
        );
        assert!(
            foo_files.contains(&sup_helper),
            "foo must recursively find support/helper.rs: {foo_files:?}"
        );
        assert!(
            !foo_files.contains(&bar),
            "foo must NOT steal sibling test crate tests/bar.rs: {foo_files:?}"
        );

        let bar_files = discover_test_files(&bar, &sibling_roots);
        assert_eq!(bar_files, vec![bar.clone()]);

        let suite_files = discover_test_files(&suite_main, &sibling_roots);
        assert_eq!(suite_files[0], suite_main);
        assert!(suite_files.contains(&suite_case));
        assert!(
            suite_files.contains(&sup_mod) && suite_files.contains(&sup_helper),
            "tests/suite/main.rs must resolve #[path = \"../support/mod.rs\"]: {suite_files:?}"
        );
        assert!(!suite_files.contains(&bar));

        // Inline `mod support { pub(crate) mod helper; }` inside `tests/inline_sup.rs` must
        // resolve `tests/support/helper.rs` without requiring `tests/support/mod.rs`!
        let inline_sup = base.join("tests/inline_sup.rs");
        fs::write(
            &inline_sup,
            "mod support {\n    pub(crate) mod helper;\n}\n#[test] fn t4() {}\n",
        )
        .unwrap();
        let inline_files = discover_test_files(&inline_sup, &sibling_roots);
        assert_eq!(inline_files[0], inline_sup);
        assert!(
            inline_files.contains(&sup_helper),
            "inline `mod support {{ pub(crate) mod helper; }}` must find support/helper.rs: {inline_files:?}"
        );
        assert!(!inline_files.contains(&bar));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_example_and_bench_targets_with_dev_deps_and_no_cross_stealing() {
        let base = std::env::temp_dir().join(format!("rsym-ex-bench-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("core_lib/src")).unwrap();
        fs::create_dir_all(base.join("core_lib/examples/multi")).unwrap();
        fs::create_dir_all(base.join("core_lib/examples/nested")).unwrap();
        fs::create_dir_all(base.join("core_lib/benches")).unwrap();
        fs::create_dir_all(base.join("dev_helper/src")).unwrap();

        fs::write(
            base.join("Cargo.toml"),
            "[workspace]\nmembers = [\"core_lib\", \"dev_helper\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            base.join("dev_helper/Cargo.toml"),
            "[package]\nname = \"dev_helper\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        fs::write(base.join("dev_helper/src/lib.rs"), "pub fn help() {}\n").unwrap();
        fs::write(
            base.join("core_lib/Cargo.toml"),
            "[package]\nname = \"core_lib\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [dev-dependencies]\ndev_helper = { path = \"../dev_helper\" }\n\n\
             [[example]]\nname = \"custom_a\"\npath = \"examples/nested/custom_a.rs\"\n\n\
             [[example]]\nname = \"custom_b\"\npath = \"examples/nested/custom_b.rs\"\n",
        )
        .unwrap();
        fs::write(base.join("core_lib/src/lib.rs"), "pub struct Engine;\n").unwrap();
        fs::write(
            base.join("core_lib/examples/demo.rs"),
            "fn main() { let _ = core_lib::Engine; dev_helper::help(); }\n",
        )
        .unwrap();
        fs::write(
            base.join("core_lib/examples/multi/main.rs"),
            "mod extra;\nfn main() { extra::run(); }\n",
        )
        .unwrap();
        fs::write(
            base.join("core_lib/examples/multi/extra.rs"),
            "pub fn run() { let _ = core_lib::Engine; }\n",
        )
        .unwrap();
        fs::write(
            base.join("core_lib/examples/nested/custom_a.rs"),
            "fn main() { let _ = core_lib::Engine; }\n",
        )
        .unwrap();
        fs::write(
            base.join("core_lib/examples/nested/custom_b.rs"),
            "fn main() { let _ = core_lib::Engine; }\n",
        )
        .unwrap();
        fs::write(
            base.join("core_lib/benches/perf.rs"),
            "fn main() { let _ = core_lib::Engine; dev_helper::help(); }\n",
        )
        .unwrap();

        let ws = discover_workspace_with_config(
            &base.join("Cargo.toml"),
            false,
            true,
            &CargoConfig::default(),
        )
        .expect("discover workspace with examples & benches");

        let find_crate = |name: &str| ws.crates.iter().find(|c| c.name == name);
        let core_lib = find_crate("core_lib").expect("core_lib discovered");
        let demo = find_crate("demo").expect("examples/demo.rs discovered");
        let multi = find_crate("multi").expect("examples/multi/main.rs discovered");
        let custom_a = find_crate("custom_a").expect("examples/nested/custom_a.rs discovered");
        let custom_b = find_crate("custom_b").expect("examples/nested/custom_b.rs discovered");
        let perf = find_crate("perf").expect("benches/perf.rs discovered");

        // Lib must not swallow any example/bench files.
        assert_eq!(core_lib.files.len(), 1);
        // `examples/multi/main.rs` includes `extra.rs`.
        assert_eq!(multi.files.len(), 2);
        // Custom nested examples must not steal each other.
        assert_eq!(custom_a.files.len(), 1);
        assert_eq!(custom_b.files.len(), 1);
        // Examples and benches must depend on own `core_lib` AND `dev_helper`.
        for aux in [demo, multi, custom_a, perf] {
            assert!(
                aux.deps.iter().any(|(n, _)| n == "core_lib"),
                "{} missing own lib dep: {:?}",
                aux.name,
                aux.deps
            );
            assert!(
                aux.deps.iter().any(|(n, _)| n == "dev_helper"),
                "{} missing dev-dep: {:?}",
                aux.name,
                aux.deps
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn rsym_toml_parsing_and_precedence_with_auto_features() {
        let base = std::env::temp_dir().join(format!("rsym-toml-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        fs::write(
            base.join(".rsym.toml"),
            "# Workspace config\n\
             [diagnostics]\n\
             enable = true # must be ignored for security\n\n\
             [cargo]\n\
             target = \"x86_64-unknown-linux-gnu\" # inline comment\n\
             features = [\n\
               \"http1\",\n\
               \"http2\",\n\
             ]\n",
        )
        .unwrap();

        let from_file = load_workspace_rsym_toml(&base).expect("parsed .rsym.toml");
        assert_eq!(
            from_file.target.as_deref(),
            Some("x86_64-unknown-linux-gnu")
        );
        assert_eq!(from_file.features, vec!["http1", "http2"]);
        assert!(!from_file.all_features);

        // Explicit CLI features override file features while inheriting file target.
        let merged = resolve_cargo_config_with_file(
            &base,
            &CargoConfig {
                target: None,
                features: vec!["auto".to_owned()],
                no_default_features: false,
                all_features: false,
            },
        );
        assert_eq!(merged.target.as_deref(), Some("x86_64-unknown-linux-gnu"));
        assert!(merged.is_auto_features());
        assert_eq!(
            merged.fingerprint_str(),
            "t=x86_64-unknown-linux-gnu;ndf=0;af=0;f=auto"
        );

        // Explicit `features = ["all"]` normalizes to `all_features = true`.
        let all_norm = CargoConfig {
            target: None,
            features: vec!["all".to_owned()],
            no_default_features: true,
            all_features: false,
        }
        .normalized();
        assert!(all_norm.all_features);
        assert!(!all_norm.no_default_features);
        assert!(all_norm.features.is_empty());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn features_auto_activates_default_empty_workspace_crate() {
        let base =
            std::env::temp_dir().join(format!("rsym-auto-feats-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(
            base.join("Cargo.toml"),
            "[package]\nname = \"opt_crate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [features]\ndefault = []\nhttp1 = []\nserver = []\n",
        )
        .unwrap();
        fs::write(
            base.join("src/lib.rs"),
            "#[cfg(feature = \"http1\")] pub fn h1() {}\n#[cfg(feature = \"server\")] pub fn srv() {}\n",
        )
        .unwrap();

        let def_ws = discover_workspace_with_config(
            &base.join("Cargo.toml"),
            false,
            true,
            &CargoConfig::default(),
        )
        .expect("default discovery");
        assert!(
            !def_ws.crates[0]
                .features
                .iter()
                .any(|f| f == "http1" || f == "server"),
            "default = [] should not enable optional features: {:?}",
            def_ws.crates[0].features
        );

        let auto_cfg = CargoConfig {
            target: None,
            features: vec!["auto".to_owned()],
            no_default_features: false,
            all_features: false,
        };
        let auto_ws =
            discover_workspace_with_config(&base.join("Cargo.toml"), false, true, &auto_cfg)
                .expect("auto discovery");
        assert!(
            auto_ws.crates[0].features.iter().any(|f| f == "http1")
                && auto_ws.crates[0].features.iter().any(|f| f == "server"),
            "--features auto must activate features on default=[] crate: {:?}",
            auto_ws.crates[0].features
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_rust_project_json_workspace_with_deps_and_cfgs() {
        let base = std::env::temp_dir().join(format!("rsym-rp-json-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("lib_a/src")).unwrap();
        fs::create_dir_all(base.join("app_b/src")).unwrap();
        fs::create_dir_all(base.join("ext_c/src")).unwrap();

        fs::write(
            base.join("lib_a/src/lib.rs"),
            "#[cfg(feature = \"fast\")] pub fn fast_fn() -> u32 { 7 }\n",
        )
        .unwrap();
        fs::write(
            base.join("app_b/src/main.rs"),
            "fn main() { let _ = lib_a::fast_fn(); let _ = ext_c::EXT; }\n",
        )
        .unwrap();
        fs::write(base.join("ext_c/src/lib.rs"), "pub const EXT: u32 = 9;\n").unwrap();
        fs::write(
            base.join("rust-project.json"),
            r#"{
              "crates": [
                {
                  "display_name": "ext_c",
                  "root_module": "ext_c/src/lib.rs",
                  "edition": "2021",
                  "deps": [],
                  "is_workspace_member": false
                },
                {
                  "display_name": "lib_a",
                  "root_module": "lib_a/src/lib.rs",
                  "edition": "2024",
                  "deps": [],
                  "cfg": ["unix", "feature=\"fast\""],
                  "is_workspace_member": true
                },
                {
                  "display_name": "app_b",
                  "root_module": "app_b/src/main.rs",
                  "edition": "2024",
                  "deps": [
                    { "crate": 1, "name": "lib_a" },
                    { "crate": 0, "name": "ext_c" }
                  ],
                  "is_workspace_member": true
                }
              ]
            }"#,
        )
        .unwrap();

        // Works both when passed directory OR explicit rust-project.json path!
        let ws = discover_workspace_with_config(&base, false, true, &CargoConfig::default())
            .expect("discover rust-project.json workspace");
        assert_eq!(ws.num_ws_crates, 2);
        assert_eq!(ws.num_ext_crates, 1);
        assert_eq!(ws.crates.len(), 3);
        // Workspace crates must be ordered 0..num_ws_crates!
        assert!(ws.crates[0].is_workspace && ws.crates[1].is_workspace);
        assert!(!ws.crates[2].is_workspace);

        let lib_a = ws.crates.iter().find(|c| c.name == "lib_a").unwrap();
        assert_eq!(lib_a.features, vec!["fast"]);
        let app_b = ws.crates.iter().find(|c| c.name == "app_b").unwrap();
        assert!(
            app_b
                .deps
                .iter()
                .any(|(n, cid)| n == "lib_a" && *cid == lib_a.crate_id)
        );
        let ext_c = ws.crates.iter().find(|c| c.name == "ext_c").unwrap();
        assert!(
            app_b
                .deps
                .iter()
                .any(|(n, cid)| n == "ext_c" && *cid == ext_c.crate_id)
        );
        assert!(lib_a.rev_deps.contains(&app_b.crate_id));

        // Same-directory sibling crates must not cross-steal each other's root files, and cyclic
        // crate deps must terminate cleanly.
        fs::create_dir_all(base.join("shared/src")).unwrap();
        fs::write(base.join("shared/src/lib.rs"), "pub fn lib_fn() {}\n").unwrap();
        fs::write(base.join("shared/src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(
            base.join("rust-project.json"),
            r#"{
              "crates": [
                {
                  "display_name": "shared_lib",
                  "root_module": "shared/src/lib.rs",
                  "edition": "2024",
                  "deps": [{ "crate": 1, "name": "shared_bin" }],
                  "is_workspace_member": true
                },
                {
                  "display_name": "shared_bin",
                  "root_module": "shared/src/main.rs",
                  "edition": "2024",
                  "deps": [{ "crate": 0, "name": "shared_lib" }],
                  "is_workspace_member": true
                }
              ]
            }"#,
        )
        .unwrap();
        let ws2 = discover_workspace_with_config(&base, false, true, &CargoConfig::default())
            .expect("discover same-dir cyclic rust-project.json");
        assert_eq!(ws2.num_ws_crates, 2);
        let s_lib = ws2.crates.iter().find(|c| c.name == "shared_lib").unwrap();
        let s_bin = ws2.crates.iter().find(|c| c.name == "shared_bin").unwrap();
        assert_eq!(
            s_lib.files.len(),
            1,
            "shared_lib must not steal shared/src/main.rs: {:?}",
            s_lib.files
        );
        assert_eq!(
            s_bin.files.len(),
            1,
            "shared_bin must not steal shared/src/lib.rs: {:?}",
            s_bin.files
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn parse_toml_string_array_preserves_multibyte_utf8() {
        assert_eq!(
            parse_toml_string_array("[\"café\", '日本語', \"plain\"]"),
            Some(vec![
                "café".to_owned(),
                "日本語".to_owned(),
                "plain".to_owned()
            ])
        );
        assert_eq!(parse_toml_string_array("[\"unclosed"), None);
    }
}
