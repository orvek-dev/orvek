//! Unified resolved Cargo configuration (`EffectiveCargoConfig`) flowing consistently
//! across indexing, fallback/overlay `#[cfg]` evaluation, lock-isolated diagnostics,
//! and runnable Cargo invocations (`codeLens` / `experimental/runnables`).

use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rsym_cfg::CfgOptions;
use rsym_index::CargoConfig;
use rsym_store::MmapWorld;
use rustc_hash::FxHashSet;

/// Parsed summary of a `Cargo.toml` `[features]` table (zero external TOML parser deps).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ManifestFeaturesInfo {
    /// True if `default` is absent or `default = []`.
    pub(crate) default_is_empty: bool,
    /// All feature keys declared in `[features]` (excluding `"default"`).
    pub(crate) defined_features: Vec<String>,
    /// True if `[features]` declares at least one real non-internal/non-nightly feature.
    pub(crate) has_real_optional_feature: bool,
}

fn is_real_auto_feature_name(name: &str) -> bool {
    name != "default"
        && !name.starts_with('_')
        && !name.eq_ignore_ascii_case("nightly")
        && !name.eq_ignore_ascii_case("unstable")
        && !name.starts_with("internal")
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_double && !in_single => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_toml_key(raw: &str) -> &str {
    let t = raw.trim();
    t.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(t)
}

/// Lightweight parser for `[features]` in a `Cargo.toml` file (caps read to 64 KiB).
pub(crate) fn parse_manifest_features(manifest_path: &Path) -> Option<ManifestFeaturesInfo> {
    let mut f = fs::File::open(manifest_path).ok()?;
    let mut buf = Vec::with_capacity(2048);
    let _ = f.by_ref().take(64 * 1024).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);

    let mut in_features = false;
    let mut default_is_empty = true;
    let mut defined_features: Vec<String> = Vec::new();
    let mut has_real_optional_feature = false;
    let mut in_default_array = false;
    let mut default_items_non_empty = false;

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if in_default_array {
            let trimmed = line.trim_end_matches(',').trim();
            if let Some(before_close) = trimmed.strip_suffix(']') {
                if !before_close.trim().is_empty() {
                    default_items_non_empty = true;
                }
                in_default_array = false;
                default_is_empty = !default_items_non_empty;
            } else if !trimmed.is_empty() {
                default_items_non_empty = true;
            }
            continue;
        }
        if line.starts_with('[') {
            in_features = line == "[features]";
            continue;
        }
        if !in_features {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = unquote_toml_key(lhs);
        if key.is_empty() {
            continue;
        }
        if key == "default" {
            let val = rhs.trim();
            if let Some(after_open) = val.strip_prefix('[') {
                if let Some(inside) = after_open.strip_suffix(']') {
                    default_is_empty = inside.trim().is_empty();
                } else {
                    in_default_array = true;
                    default_items_non_empty = !after_open.trim().is_empty();
                }
            }
        } else {
            if is_real_auto_feature_name(key) {
                has_real_optional_feature = true;
            }
            defined_features.push(key.to_owned());
        }
    }

    Some(ManifestFeaturesInfo {
        default_is_empty,
        defined_features,
        has_real_optional_feature,
    })
}

/// Extract `[workspace] members = [...]` globs/paths from a root `Cargo.toml` (lightweight scan).
fn parse_workspace_member_entries(manifest_path: &Path) -> Vec<String> {
    let Ok(mut f) = fs::File::open(manifest_path) else {
        return Vec::new();
    };
    let mut buf = Vec::with_capacity(2048);
    let _ = f.by_ref().take(64 * 1024).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);

    let mut in_workspace = false;
    let mut in_members_array = false;
    let mut members = Vec::new();

    let extract_quoted = |segment: &str, out: &mut Vec<String>| {
        let mut rest = segment;
        while let Some(q_idx) = rest.find(['"', '\'']) {
            let quote = rest.as_bytes()[q_idx] as char;
            rest = &rest[q_idx + 1..];
            if let Some(end_idx) = rest.find(quote) {
                let item = rest[..end_idx].trim();
                if !item.is_empty() {
                    out.push(item.to_owned());
                }
                rest = &rest[end_idx + 1..];
            } else {
                break;
            }
        }
    };

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if in_members_array {
            if let Some((before, _)) = line.split_once(']') {
                extract_quoted(before, &mut members);
                in_members_array = false;
            } else {
                extract_quoted(line, &mut members);
            }
            continue;
        }
        if line.starts_with('[') {
            in_workspace = line == "[workspace]";
            continue;
        }
        if !in_workspace {
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == "members"
        {
            let val = rhs.trim();
            if let Some(after_open) = val.strip_prefix('[') {
                if let Some((before, _)) = after_open.split_once(']') {
                    extract_quoted(before, &mut members);
                } else {
                    extract_quoted(after_open, &mut members);
                    in_members_array = true;
                }
            }
        }
    }
    members
}

/// Collect workspace member `Cargo.toml` paths cheaply (handles literal paths and simple `dir/*` globs).
fn discover_workspace_member_manifests(ws_root: &Path) -> Vec<PathBuf> {
    let root_manifest = ws_root.join("Cargo.toml");
    let mut manifests = Vec::new();
    if root_manifest.is_file() {
        manifests.push(root_manifest.clone());
    }
    for entry in parse_workspace_member_entries(&root_manifest) {
        if let Some(prefix) = entry.strip_suffix("/*") {
            let parent = ws_root.join(prefix);
            if let Ok(rd) = fs::read_dir(&parent) {
                for item in rd.flatten() {
                    let cand = item.path().join("Cargo.toml");
                    if cand.is_file() {
                        manifests.push(cand);
                    }
                }
            }
        } else if !entry.contains('*') {
            let cand = ws_root.join(&entry).join("Cargo.toml");
            if cand.is_file() {
                manifests.push(cand);
            }
        }
    }
    manifests.sort();
    manifests.dedup();
    manifests
}

/// Check if any workspace member manifest has `default = []` (or omitted `default`) plus at least
/// one real optional feature — matching `rsym_index::discovery::workspace_has_default_empty_feature_crate`.
fn workspace_manifests_trigger_auto_upgrade(ws_root: &Path) -> (bool, Vec<String>) {
    let mut triggers = false;
    let mut all_feats = Vec::new();
    for manifest in discover_workspace_member_manifests(ws_root) {
        if let Some(info) = parse_manifest_features(&manifest) {
            if info.default_is_empty && info.has_real_optional_feature {
                triggers = true;
            }
            all_feats.extend(info.defined_features);
        }
    }
    all_feats.sort();
    all_feats.dedup();
    (triggers, all_feats)
}

/// Unified effective Cargo configuration for one workspace root.
///
/// Resolves synthetic `--features auto` upgrades identically to `rsym-index`, retains exact
/// target/feature metadata from the indexed world (`host_cfg_raw` + `ws_crate_features`),
/// and drives `diagnostics.rs`, fallback `CfgOptions`, and runnable `cargoArgs` from a single
/// source of truth.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EffectiveCargoConfig {
    /// Original normalized declarative Cargo config (may still hold `features: ["auto"]`).
    pub requested: CargoConfig,
    /// Explicit `--target` triple (`None` = host default).
    pub target: Option<String>,
    /// True when `--all-features` is active (explicitly OR upgraded from `--features auto`).
    pub all_features: bool,
    /// True when `--no-default-features` is active (always `false` if `all_features` is true).
    pub no_default_features: bool,
    /// Concrete explicit `--features` list (NEVER contains synthetic `"auto"`).
    pub features: Vec<String>,
    /// True specifically when `--features auto` upgraded this workspace to `--all-features`.
    pub auto_upgraded_all_features: bool,
    /// Exact `rustc --print cfg` output captured by the indexer for the active target, if known.
    pub host_cfg_raw: Option<String>,
    /// Per-workspace-crate resolved features from the active indexed world:
    /// `(crate_id, crate_name, resolved_features)`.
    pub ws_crate_features: Vec<(u16, String, Vec<String>)>,
}

impl EffectiveCargoConfig {
    /// Resolve initial effective Cargo configuration from `requested` + workspace manifests
    /// (works immediately on cold startup before indexing finishes).
    pub fn from_requested(ws_root: &Path, requested: &CargoConfig) -> Self {
        let norm = requested.normalized();
        if norm.is_auto_features() {
            let (upgraded, _) = workspace_manifests_trigger_auto_upgrade(ws_root);
            Self {
                target: norm.target.clone(),
                all_features: upgraded,
                no_default_features: norm.no_default_features && !upgraded,
                features: Vec::new(),
                auto_upgraded_all_features: upgraded,
                host_cfg_raw: None,
                ws_crate_features: Vec::new(),
                requested: norm,
            }
        } else {
            Self {
                target: norm.target.clone(),
                all_features: norm.all_features,
                no_default_features: norm.no_default_features && !norm.all_features,
                features: norm.features.clone(),
                auto_upgraded_all_features: false,
                host_cfg_raw: None,
                ws_crate_features: Vec::new(),
                requested: norm,
            }
        }
    }

    /// Construct directly from a concrete `CargoConfig` without scanning manifests (useful in tests).
    pub fn from_cargo_config_only(requested: &CargoConfig) -> Self {
        let norm = requested.normalized();
        let is_auto = norm.is_auto_features();
        Self {
            target: norm.target.clone(),
            all_features: norm.all_features,
            no_default_features: norm.no_default_features && !norm.all_features,
            features: if is_auto {
                Vec::new()
            } else {
                norm.features.clone()
            },
            auto_upgraded_all_features: false,
            host_cfg_raw: None,
            ws_crate_features: Vec::new(),
            requested: norm,
        }
    }

    /// Reconcile with the exact indexed world's `host_cfg_raw` and per-workspace-crate resolved
    /// features. Returns `true` if effective Cargo invocation flags (`target`, `all_features`,
    /// `no_default_features`, `features`) changed (e.g. `--features auto` upgrade resolved).
    pub fn apply_indexed_world(
        &mut self,
        world: &MmapWorld,
        host_cfg_raw: Option<String>,
        ws_crate_features: Vec<(u16, Vec<String>)>,
    ) -> bool {
        let prev_flags = (
            self.target.clone(),
            self.all_features,
            self.no_default_features,
            self.features.clone(),
        );

        if host_cfg_raw.is_some() {
            self.host_cfg_raw = host_cfg_raw;
        }
        let mut named: Vec<(u16, String, Vec<String>)> =
            Vec::with_capacity(ws_crate_features.len());
        let mut auto_detected_upgrade = false;
        let is_auto = self.requested.is_auto_features();

        for (cid, feats) in ws_crate_features {
            let cname = world.crate_name(cid).to_owned();
            if is_auto && !auto_detected_upgrade {
                let root_dir = world.crate_root_path(cid);
                if !root_dir.is_empty() {
                    let manifest = Path::new(root_dir).join("Cargo.toml");
                    if let Some(info) = parse_manifest_features(&manifest)
                        && info.default_is_empty
                        && feats.iter().any(|f| is_real_auto_feature_name(f))
                    {
                        auto_detected_upgrade = true;
                    }
                }
            }
            named.push((cid, cname, feats));
        }

        if !named.is_empty() {
            self.ws_crate_features = named;
            if is_auto {
                self.all_features = auto_detected_upgrade;
                self.auto_upgraded_all_features = auto_detected_upgrade;
                self.no_default_features =
                    self.requested.no_default_features && !auto_detected_upgrade;
                self.features.clear();
            }
        }

        let new_flags = (
            self.target.clone(),
            self.all_features,
            self.no_default_features,
            self.features.clone(),
        );
        prev_flags != new_flags
    }

    /// Build fallback/in-process `CfgOptions` using the exact resolved target cfg and active
    /// workspace features (including `--features auto` upgrades and `--no-default-features`).
    pub fn build_in_process_cfg(&self, ws_root: &Path) -> Arc<CfgOptions> {
        let base = match self.host_cfg_raw.as_deref() {
            Some(raw) if !raw.trim().is_empty() => CfgOptions::from_rustc_print_cfg(raw),
            _ => match self.target.as_deref() {
                Some(triple) => CfgOptions::target_fallback(triple),
                None => CfgOptions::host_fallback(),
            },
        };
        let default_active = !self.no_default_features;
        if !self.ws_crate_features.is_empty() {
            let mut union: FxHashSet<&str> = FxHashSet::default();
            for (_, _, feats) in &self.ws_crate_features {
                for f in feats {
                    union.insert(f.as_str());
                }
            }
            let has_default = union.contains("default") || default_active;
            return Arc::new(base.with_crate_features(union, has_default));
        }
        if self.all_features {
            let (_, discovered) = workspace_manifests_trigger_auto_upgrade(ws_root);
            return Arc::new(base.with_crate_features(discovered.iter().map(String::as_str), true));
        }
        Arc::new(base.with_crate_features(self.features.iter().map(String::as_str), default_active))
    }

    /// Append resolved `--target` and feature flags to a `cargo check` / `cargo clippy` invocation.
    pub fn push_cargo_check_args(
        &self,
        args: &mut Vec<OsString>,
        extra_has_target: bool,
        extra_has_features: bool,
    ) {
        if !extra_has_target && let Some(ref tgt) = self.target {
            args.push(OsString::from("--target"));
            args.push(OsString::from(tgt));
        }
        if !extra_has_features {
            if self.all_features {
                args.push(OsString::from("--all-features"));
            } else {
                if self.no_default_features {
                    args.push(OsString::from("--no-default-features"));
                }
                if !self.features.is_empty() {
                    args.push(OsString::from("--features"));
                    args.push(OsString::from(self.features.join(",")));
                }
            }
        }
    }

    /// Append resolved `--target` and feature flags to a single-package runnable invocation
    /// (`cargo run` / `cargo test` / `cargo bench`), BEFORE any `--` separator.
    pub fn push_runnable_cargo_args(
        &self,
        cargo_args: &mut Vec<String>,
        owning_manifest: Option<&Path>,
        pkg_name: Option<&str>,
    ) {
        if let Some(ref tgt) = self.target {
            cargo_args.push("--target".to_owned());
            cargo_args.push(tgt.clone());
        }
        if self.all_features {
            cargo_args.push("--all-features".to_owned());
            return;
        }
        if self.no_default_features {
            cargo_args.push("--no-default-features".to_owned());
        }
        if self.features.is_empty() {
            return;
        }
        // Filter explicit workspace features to those applicable to the target package when
        // indexed crate features or manifest metadata is available (handling both explicit
        // `[features]` keys and implicit optional-dependency features cleanly), falling back
        // to passing all explicit features when neither is available.
        let normalized_pkg = pkg_name.map(|p| p.replace('-', "_"));
        let indexed_crate_feats: Option<&[String]> = normalized_pkg.as_deref().and_then(|npkg| {
            self.ws_crate_features
                .iter()
                .find(|(_, cname, _)| cname == npkg)
                .map(|(_, _, feats)| feats.as_slice())
        });
        let pkg_manifest_feats = owning_manifest.and_then(parse_manifest_features);
        let mut applicable: Vec<String> = Vec::new();
        for feat in &self.features {
            if let Some((f_pkg, f_name)) = feat.split_once('/') {
                if pkg_name.is_none_or(|p| p == f_pkg) {
                    applicable.push(f_name.to_owned());
                }
            } else if let Some(resolved) = indexed_crate_feats {
                if resolved.iter().any(|r| r == feat) || feat == "default" {
                    applicable.push(feat.clone());
                }
            } else if let Some(ref info) = pkg_manifest_feats {
                if info.defined_features.iter().any(|d| d == feat)
                    || feat == "default"
                    || info.defined_features.is_empty()
                {
                    applicable.push(feat.clone());
                }
            } else {
                applicable.push(feat.clone());
            }
        }
        if !applicable.is_empty() {
            cargo_args.push("--features".to_owned());
            cargo_args.push(applicable.join(","));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_cargo_config_upgrades_auto_features_for_default_empty_crate() {
        let dir = std::env::temp_dir().join(format!("rsym-eff-cfg-auto-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"auto_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nhttp1 = []\nserver = []\n",
        )
        .unwrap();

        let req = CargoConfig {
            target: Some("x86_64-unknown-linux-gnu".to_owned()),
            features: vec!["auto".to_owned()],
            ..CargoConfig::default()
        };
        let eff = EffectiveCargoConfig::from_requested(&dir, &req);
        assert!(eff.all_features);
        assert!(eff.auto_upgraded_all_features);
        assert!(eff.features.is_empty());
        assert_eq!(eff.target.as_deref(), Some("x86_64-unknown-linux-gnu"));

        let mut check_args = Vec::new();
        eff.push_cargo_check_args(&mut check_args, false, false);
        let check_strs: Vec<String> = check_args
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            check_strs,
            vec!["--target", "x86_64-unknown-linux-gnu", "--all-features"]
        );

        let mut run_args = vec![
            "test".to_owned(),
            "--package".to_owned(),
            "auto_pkg".to_owned(),
        ];
        eff.push_runnable_cargo_args(
            &mut run_args,
            Some(&dir.join("Cargo.toml")),
            Some("auto_pkg"),
        );
        assert!(run_args.contains(&"--all-features".to_owned()));
        assert!(
            run_args
                .windows(2)
                .any(|w| w == ["--target", "x86_64-unknown-linux-gnu"])
        );

        let cfg = eff.build_in_process_cfg(&dir);
        assert!(cfg.eval_str_cold_active("feature = \"http1\""));
        assert!(cfg.eval_str_cold_active("feature = \"server\""));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn effective_cargo_config_does_not_upgrade_auto_when_default_is_non_empty() {
        let dir = std::env::temp_dir().join(format!("rsym-eff-cfg-noauto-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"std_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = [\"base\"]\nbase = []\nextra = []\n",
        )
        .unwrap();

        let req = CargoConfig {
            features: vec!["auto".to_owned()],
            ..CargoConfig::default()
        };
        let eff = EffectiveCargoConfig::from_requested(&dir, &req);
        assert!(!eff.all_features);
        assert!(!eff.auto_upgraded_all_features);
        assert!(eff.features.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
