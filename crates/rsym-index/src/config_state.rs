//! Cross-version declarative workspace configuration state (`<ws>/.rsym/config-state.json`).
//!
//! Persists ONLY safe declarative Cargo target/feature selection and `include_std` intent
//! across `FORMAT_VERSION` / `SEMANTIC_VERSION` upgrades. Security boundary: execution-capable
//! settings (`allow_proc_macros`, `diagnostics`) are NEVER persisted here.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rsym_store::atomic_replace_file;
use serde::{Deserialize, Serialize};

use crate::discovery::{CargoConfig, load_workspace_rsym_toml, resolve_cargo_config_with_file};
use crate::plan::{FileSig, plan_path_for};
use crate::stat_file_sig;

pub const CONFIG_STATE_VERSION: u32 = 1;

static CONFIG_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Origin of the declarative indexing configuration recorded for a workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigIntentSource {
    ExplicitCli,
    ConfigFile,
    Default,
}

/// Declarative workspace indexing configuration stored at `<rsym_root>/config-state.json`.
///
/// Survives `FORMAT_VERSION` / `SEMANTIC_VERSION` directory upgrades without ever persisting
/// execution-capable options (`allow_proc_macros` or `diagnostics`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceConfigState {
    pub schema_version: u32,
    pub source: ConfigIntentSource,
    #[serde(default)]
    pub cargo_cfg: CargoConfig,
    pub include_std: bool,
    #[serde(default)]
    pub rsym_toml_sig: Option<FileSig>,
}

/// Effective resolved declarative indexing configuration for a workspace operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveIndexConfig {
    pub cargo_cfg: CargoConfig,
    pub include_std: bool,
    pub source: ConfigIntentSource,
}

/// Path to the cross-version declarative config state file inside `rsym_root`.
pub fn config_state_path(rsym_root: &Path) -> PathBuf {
    rsym_root.join("config-state.json")
}

/// Load and validate `<rsym_root>/config-state.json`, if present and schema-compatible.
pub fn load_workspace_config_state(rsym_root: &Path) -> Option<WorkspaceConfigState> {
    let path = config_state_path(rsym_root);
    let md = fs::metadata(&path).ok()?;
    if !md.is_file() || md.len() > 256 * 1024 {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    let mut state: WorkspaceConfigState = serde_json::from_slice(&bytes).ok()?;
    if state.schema_version != CONFIG_STATE_VERSION {
        return None;
    }
    state.cargo_cfg = state.cargo_cfg.normalized();
    Some(state)
}

/// Atomically persist declarative workspace configuration to `<rsym_root>/config-state.json`.
///
/// Never persists `allow_proc_macros` or `diagnostics`.
pub fn save_workspace_config_state(
    ws_root: &Path,
    rsym_root: &Path,
    source: ConfigIntentSource,
    cargo_cfg: &CargoConfig,
    include_std: bool,
) -> io::Result<()> {
    fs::create_dir_all(rsym_root)?;
    let rsym_toml_sig = stat_file_sig(&ws_root.join(".rsym.toml"));
    let state = WorkspaceConfigState {
        schema_version: CONFIG_STATE_VERSION,
        source,
        cargo_cfg: cargo_cfg.normalized(),
        include_std,
        rsym_toml_sig,
    };
    let bytes = serde_json::to_vec_pretty(&state)
        .map_err(|e| io::Error::other(format!("serialize config-state.json: {e}")))?;
    let dest = config_state_path(rsym_root);
    let seq = CONFIG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = rsym_root.join(format!(
        "config-state.json.{}.{seq}.tmp",
        std::process::id()
    ));
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = atomic_replace_file(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Safely extract ONLY declarative `cargo_cfg` (and optional `include_std`) from a legacy
/// `plan.json` (even when its `PLAN_VERSION`, `FORMAT_VERSION`, or `SEMANTIC_VERSION` does not
/// match the current binary). NEVER reads `allow_proc_macros` or incremental state.
#[derive(Deserialize)]
struct LegacyPlanDeclarativeSubset {
    #[serde(default)]
    cargo_cfg: Option<CargoConfig>,
    #[serde(default)]
    include_std: Option<bool>,
}

fn resolve_legacy_plan_json_path(hint: &Path) -> Option<PathBuf> {
    if hint.is_file() {
        if hint.extension().and_then(|e| e.to_str()) == Some("json") {
            return Some(hint.to_path_buf());
        }
        let sibling = plan_path_for(hint);
        if sibling.is_file() {
            return Some(sibling);
        }
        return None;
    }
    if hint.is_dir() {
        let p = hint.join("plan.json");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn extract_legacy_plan_declarative_config(hint: &Path) -> Option<(CargoConfig, bool)> {
    let plan_path = resolve_legacy_plan_json_path(hint)?;
    let md = fs::metadata(&plan_path).ok()?;
    if !md.is_file() || md.len() > 32 * 1024 * 1024 {
        return None;
    }
    let bytes = fs::read(&plan_path).ok()?;
    let subset: LegacyPlanDeclarativeSubset = serde_json::from_slice(&bytes).ok()?;
    let cfg = subset.cargo_cfg?.normalized();
    let include_std = subset.include_std.unwrap_or(true);
    Some((cfg, include_std))
}

/// Resolve the effective declarative indexing configuration for a workspace:
/// 1. Explicit CLI/LSP flags always win.
/// 2. Live `<ws_root>/.rsym.toml` wins if `.rsym.toml` exists AND (no `config-state.json`,
///    OR `state.source != ExplicitCli`, OR `.rsym.toml`'s live signature changed since `state`
///    was saved).
/// 3. Else if `config-state.json` has `source == ExplicitCli`, inherit its declarative
///    `cargo_cfg` and `include_std` across version upgrades.
/// 4. Else if `legacy_plan_hint` points to a readable `plan.json` (even from an older version),
///    safely extract ONLY its declarative `cargo_cfg` (and `include_std`), never proc-macros.
/// 5. Else default (`CargoConfig::default()`, `include_std = true`).
pub fn resolve_effective_index_config(
    ws_root: &Path,
    rsym_root: &Path,
    explicit_cli_cfg: Option<&CargoConfig>,
    explicit_include_std: Option<bool>,
    legacy_plan_hint: Option<&Path>,
) -> EffectiveIndexConfig {
    let state = load_workspace_config_state(rsym_root);
    let live_toml_sig = stat_file_sig(&ws_root.join(".rsym.toml"));

    // Compute inherited/file/legacy/default baseline (steps 2..=5).
    let (base_cfg, base_include_std, base_source) = if live_toml_sig.is_some()
        && state.as_ref().is_none_or(|s| {
            s.source != ConfigIntentSource::ExplicitCli || s.rsym_toml_sig != live_toml_sig
        })
        && let Some(toml_cfg) = load_workspace_rsym_toml(ws_root)
    {
        let inc_std = state.as_ref().is_none_or(|s| s.include_std);
        (toml_cfg, inc_std, ConfigIntentSource::ConfigFile)
    } else if let Some(ref s) = state
        && s.source == ConfigIntentSource::ExplicitCli
    {
        (
            s.cargo_cfg.normalized(),
            s.include_std,
            ConfigIntentSource::ExplicitCli,
        )
    } else if let Some(hint) = legacy_plan_hint
        && let Some((legacy_cfg, legacy_inc_std)) = extract_legacy_plan_declarative_config(hint)
    {
        let src = if legacy_cfg.is_default() && legacy_inc_std {
            ConfigIntentSource::Default
        } else {
            ConfigIntentSource::ExplicitCli
        };
        (legacy_cfg, legacy_inc_std, src)
    } else {
        (CargoConfig::default(), true, ConfigIntentSource::Default)
    };

    // Step 1: Explicit CLI/LSP flags always win.
    if explicit_cli_cfg.is_some() || explicit_include_std.is_some() {
        let cargo_cfg = match explicit_cli_cfg {
            Some(cli) => {
                let norm = cli.normalized();
                if norm.is_default() {
                    norm
                } else {
                    resolve_cargo_config_with_file(ws_root, &norm)
                }
            }
            None => base_cfg,
        };
        let include_std = explicit_include_std.unwrap_or(base_include_std);
        return EffectiveIndexConfig {
            cargo_cfg,
            include_std,
            source: ConfigIntentSource::ExplicitCli,
        };
    }

    EffectiveIndexConfig {
        cargo_cfg: base_cfg,
        include_std: base_include_std,
        source: base_source,
    }
}

/// Infer the appropriate [`ConfigIntentSource`] when a caller indexes via `IndexOptions` without
/// explicitly passing a source (preserving prior `ExplicitCli` intent when unchanged).
pub(crate) fn infer_config_source(
    ws_root: &Path,
    rsym_root: &Path,
    cargo_cfg: &CargoConfig,
    include_std: bool,
) -> ConfigIntentSource {
    let norm = cargo_cfg.normalized();
    let existing = load_workspace_config_state(rsym_root);
    let live_toml_sig = stat_file_sig(&ws_root.join(".rsym.toml"));

    if live_toml_sig.is_some()
        && let Some(toml_cfg) = load_workspace_rsym_toml(ws_root)
        && toml_cfg == norm
    {
        if existing.as_ref().is_some_and(|s| {
            s.source == ConfigIntentSource::ExplicitCli
                && s.cargo_cfg.normalized() == norm
                && s.include_std == include_std
                && s.rsym_toml_sig == live_toml_sig
        }) {
            return ConfigIntentSource::ExplicitCli;
        }
        return ConfigIntentSource::ConfigFile;
    }

    if !norm.is_default() || !include_std {
        return ConfigIntentSource::ExplicitCli;
    }

    if existing.as_ref().is_some_and(|s| {
        s.source == ConfigIntentSource::ExplicitCli
            && s.cargo_cfg.is_default()
            && s.include_std == include_std
            && s.rsym_toml_sig == live_toml_sig
    }) {
        return ConfigIntentSource::ExplicitCli;
    }

    ConfigIntentSource::Default
}
