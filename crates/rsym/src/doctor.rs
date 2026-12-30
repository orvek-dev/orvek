//! `rsym doctor` and `rsym bugreport` — zero-telemetry local diagnostics and redacted GitHub
//! issue bundle generation, composing `--version --verbose`, `index status`, `cache info`,
//! toolchain / `rust-src` probes, `.rsym.toml` / `config-state.json`, missing `OUT_DIR`
//! generated-source tracking, cache budget checks, and editor/LSP environment checks.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use rsym_index::{
    CacheInfo, CargoConfig, ConfigIntentSource, IndexCompatibility, IndexStatusInfo,
    PLAN_BIN_VERSION, PLAN_VERSION, PM_CACHE_VERSION, STAMP_VERSION, WorkspaceCacheConfig,
    compat_dir_name, config_state_path, discover_sysroot_library_dir_for, inspect_cache_info,
    inspect_index_status, inspect_plan_diagnostics, load_workspace_cache_config,
    load_workspace_config_state, load_workspace_rsym_toml, rsym_root_dir_for,
};
use rsym_resolve::NavEngine;
use rsym_store::{FORMAT_VERSION, SEMANTIC_VERSION, canonicalize_clean};
use serde::Serialize;
use serde_json::{Value, json};

use crate::agent::{EXIT_OK, OutputFormat, enforce_max_bytes};
use crate::{
    CliErr, format_mib, print_json, resolve_cache_context, resolve_query_effective_config,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DoctorStatus {
    Ok,
    Warn,
    Fail,
    Info,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorCheck {
    pub id: &'static str,
    pub category: &'static str,
    pub status: DoctorStatus,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolchainInfo {
    pub rustc_bin: String,
    pub rustc_version: Option<String>,
    pub cargo_version: Option<String>,
    pub host_triple: Option<String>,
    pub sysroot: Option<PathBuf>,
    pub rust_src_dir: Option<PathBuf>,
    pub rust_src_available: bool,
    pub proc_macro_srv: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkspaceDoctorInfo {
    pub ws_root: PathBuf,
    pub manifest_path: Option<PathBuf>,
    pub is_cargo_workspace: bool,
    pub rsym_toml_present: bool,
    pub rsym_toml_cargo: Option<CargoConfig>,
    pub rsym_toml_cache: WorkspaceCacheConfig,
    pub config_state_present: bool,
    pub config_source: ConfigIntentSource,
    pub effective_cargo_cfg: CargoConfig,
    pub effective_include_std: bool,
    pub indexed_ws_crates_with_features: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EditorLspDoctorInfo {
    pub current_exe: Option<PathBuf>,
    pub rsym_in_path: Option<PathBuf>,
    pub rsym_lsp_in_path: Option<PathBuf>,
    pub rsym_lsp_available: bool,
    pub gitignore_present: bool,
    pub cachedir_tag_present: bool,
    pub relevant_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub rsym_version: &'static str,
    pub git_commit: &'static str,
    pub build_target: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub format_version: u32,
    pub semantic_version: u32,
    pub plan_version: u32,
    pub plan_bin_version: u32,
    pub stamp_version: u32,
    pub pm_cache_version: u32,
    pub compat_dir: String,
    pub healthy: bool,
    pub warnings: usize,
    pub failures: usize,
    pub toolchain: ToolchainInfo,
    pub workspace: WorkspaceDoctorInfo,
    pub index: IndexStatusInfo,
    pub cache: CacheInfo,
    pub missing_out_dir_roots: Vec<PathBuf>,
    pub missing_include_files: Vec<PathBuf>,
    pub out_dir_watch_dirs_count: usize,
    pub cfg_inactive_files: Option<(usize, usize)>,
    pub editor_lsp: EditorLspDoctorInfo,
    pub checks: Vec<DoctorCheck>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BugreportBundle {
    pub schema_version: u32,
    pub zero_telemetry: bool,
    pub redacted: bool,
    pub generated_at_unix_secs: u64,
    pub doctor: Value,
}

fn run_cmd_stdout(bin: &str, args: &[&str], cwd: Option<&Path>) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.env("RUSTUP_AUTO_INSTALL", "0").args(args);
    if let Some(d) = cwd
        && d.is_dir()
    {
        cmd.current_dir(d);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            let cand_exe = dir.join(format!("{name}.exe"));
            if cand_exe.is_file() {
                return Some(cand_exe);
            }
        }
    }
    None
}

fn probe_toolchain(ws_root: &Path) -> ToolchainInfo {
    let rustc_bin = env::var("RUSTC")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "rustc".to_owned());
    let cwd = ws_root.is_dir().then_some(ws_root);
    let rustc_version = run_cmd_stdout(&rustc_bin, &["--version"], cwd);
    let cargo_bin = env::var("CARGO")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "cargo".to_owned());
    let cargo_version = run_cmd_stdout(&cargo_bin, &["--version"], cwd);

    let host_triple = run_cmd_stdout(&rustc_bin, &["-vV"], cwd).and_then(|vv| {
        vv.lines()
            .find_map(|l| l.strip_prefix("host:").map(|h| h.trim().to_owned()))
    });
    let sysroot = run_cmd_stdout(&rustc_bin, &["--print", "sysroot"], cwd).map(PathBuf::from);
    let rust_src_dir = discover_sysroot_library_dir_for(cwd);
    let rust_src_available = rust_src_dir
        .as_ref()
        .is_some_and(|d| d.join("std").is_dir() && d.join("core").is_dir());

    let proc_macro_srv = sysroot.as_ref().and_then(|sr| {
        for rel in [
            "libexec/rust-analyzer-proc-macro-srv",
            "libexec/rust-analyzer-proc-macro-srv.exe",
            "bin/rust-analyzer-proc-macro-srv",
            "bin/rust-analyzer-proc-macro-srv.exe",
        ] {
            let p = sr.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
        None
    });

    ToolchainInfo {
        rustc_bin,
        rustc_version,
        cargo_version,
        host_triple,
        sysroot,
        rust_src_dir,
        rust_src_available,
        proc_macro_srv,
    }
}

fn collect_relevant_env() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for key in [
        "RSYM_CACHE_DIR",
        "RUSTC",
        "RUSTUP_TOOLCHAIN",
        "CARGO_TARGET_DIR",
        "RUST_SRC_PATH",
    ] {
        if let Ok(val) = env::var(key)
            && !val.is_empty()
        {
            map.insert(key.to_owned(), val);
        }
    }
    map
}

/// Collect a complete, local, zero-telemetry [`DoctorReport`] for the workspace.
pub fn collect_doctor_report(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
) -> Result<DoctorReport, CliErr> {
    let (ws_root, world_path, manifest_opt, shards_dir) =
        resolve_cache_context(explicit_world, explicit_manifest, explicit_cache)?;
    let rsym_root = rsym_root_dir_for(&world_path);
    let eff_cfg = resolve_query_effective_config(&world_path, manifest_opt.as_deref());
    let expected_include_std = manifest_opt.as_ref().map(|_| eff_cfg.include_std);
    let expected_cargo_cfg = manifest_opt.as_ref().map(|_| &eff_cfg.cargo_cfg);

    let toolchain = probe_toolchain(&ws_root);
    let rsym_toml_path = ws_root.join(".rsym.toml");
    let rsym_toml_present = rsym_toml_path.is_file();
    let rsym_toml_cargo = load_workspace_rsym_toml(&ws_root);
    let rsym_toml_cache = load_workspace_cache_config(&ws_root);
    let config_state_present = config_state_path(&rsym_root).is_file()
        && load_workspace_config_state(&rsym_root).is_some();
    let is_cargo_workspace = manifest_opt
        .as_ref()
        .and_then(|m| fs::read_to_string(m).ok())
        .is_some_and(|t| t.lines().any(|l| l.trim() == "[workspace]"));

    let index = inspect_index_status(
        &ws_root,
        &world_path,
        manifest_opt.as_deref(),
        expected_include_std,
        false,
        expected_cargo_cfg,
        false,
    );
    let cache = inspect_cache_info(
        &ws_root,
        &world_path,
        &shards_dir,
        None,
        manifest_opt.as_deref(),
        expected_include_std,
        expected_cargo_cfg,
    );

    let plan_diag = inspect_plan_diagnostics(&world_path);
    let missing_out_dir_roots = plan_diag
        .as_ref()
        .map(|d| d.missing_out_dir_roots.clone())
        .unwrap_or_default();
    let missing_include_files = plan_diag
        .as_ref()
        .map(|d| d.missing_include_files.clone())
        .unwrap_or_default();
    let out_dir_watch_dirs_count = plan_diag.as_ref().map_or(0, |d| d.out_dir_watch_dirs_count);
    let indexed_ws_crates_with_features = plan_diag.as_ref().map_or(0, |d| {
        d.ws_crate_features
            .iter()
            .filter(|(_, fs)| !fs.is_empty())
            .count()
    });

    let cfg_inactive_files = NavEngine::open(&world_path)
        .ok()
        .map(|eng| eng.count_cfg_inactive_workspace_files());

    let current_exe = env::current_exe().ok();
    let rsym_in_path = find_in_path("rsym");
    let rsym_lsp_in_path = find_in_path("rsym-lsp");
    let sibling_lsp = current_exe
        .as_ref()
        .and_then(|p| p.parent())
        .map(|d| {
            d.join(if cfg!(windows) {
                "rsym-lsp.exe"
            } else {
                "rsym-lsp"
            })
        })
        .filter(|p| p.is_file());
    let rsym_lsp_available = rsym_lsp_in_path.is_some() || sibling_lsp.is_some();

    let editor_lsp = EditorLspDoctorInfo {
        current_exe,
        rsym_in_path,
        rsym_lsp_in_path: rsym_lsp_in_path.or(sibling_lsp),
        rsym_lsp_available,
        gitignore_present: rsym_root.join(".gitignore").is_file(),
        cachedir_tag_present: rsym_root.join("CACHEDIR.TAG").is_file(),
        relevant_env: collect_relevant_env(),
    };

    let workspace = WorkspaceDoctorInfo {
        ws_root: ws_root.clone(),
        manifest_path: manifest_opt.clone(),
        is_cargo_workspace,
        rsym_toml_present,
        rsym_toml_cargo,
        rsym_toml_cache,
        config_state_present,
        config_source: eff_cfg.source,
        effective_cargo_cfg: eff_cfg.cargo_cfg,
        effective_include_std: eff_cfg.include_std,
        indexed_ws_crates_with_features,
    };

    let mut checks: Vec<DoctorCheck> = Vec::new();

    // 1. Toolchain & rust-src
    if let Some(ref rv) = toolchain.rustc_version {
        checks.push(DoctorCheck {
            id: "rustc_toolchain",
            category: "toolchain",
            status: DoctorStatus::Ok,
            summary: format!("rustc available: {rv}"),
            detail: toolchain.cargo_version.clone(),
            remediation: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "rustc_toolchain",
            category: "toolchain",
            status: DoctorStatus::Fail,
            summary: format!("failed to execute `{}`", toolchain.rustc_bin),
            detail: None,
            remediation: Some("Ensure `rustc` and `cargo` are installed and on PATH.".to_owned()),
        });
    }

    if toolchain.rust_src_available {
        checks.push(DoctorCheck {
            id: "rust_src",
            category: "toolchain",
            status: DoctorStatus::Ok,
            summary: "rust-src sysroot sources available".to_owned(),
            detail: toolchain
                .rust_src_dir
                .as_ref()
                .map(|p| p.display().to_string()),
            remediation: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "rust_src",
            category: "toolchain",
            status: DoctorStatus::Warn,
            summary: "rust-src component not found (std/core/alloc jumps unavailable)".to_owned(),
            detail: toolchain.sysroot.as_ref().map(|p| p.display().to_string()),
            remediation: Some("Run `rustup component add rust-src`.".to_owned()),
        });
    }

    // 2. Workspace manifest & active Cargo config
    if let Some(ref m) = workspace.manifest_path {
        checks.push(DoctorCheck {
            id: "workspace_manifest",
            category: "workspace",
            status: DoctorStatus::Ok,
            summary: if workspace.is_cargo_workspace {
                "Cargo workspace manifest discovered".to_owned()
            } else {
                "Project manifest discovered".to_owned()
            },
            detail: Some(m.display().to_string()),
            remediation: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "workspace_manifest",
            category: "workspace",
            status: DoctorStatus::Fail,
            summary: "no Cargo.toml or rust-project.json found".to_owned(),
            detail: Some(workspace.ws_root.display().to_string()),
            remediation: Some(
                "Run inside a Cargo workspace or pass `--manifest-path <path>`.".to_owned(),
            ),
        });
    }

    checks.push(DoctorCheck {
        id: "cargo_config",
        category: "workspace",
        status: DoctorStatus::Info,
        summary: format!(
            "effective Cargo config: {} (source={:?}, include_std={})",
            workspace.effective_cargo_cfg.fingerprint_str(),
            workspace.config_source,
            workspace.effective_include_std
        ),
        detail: Some(format!(
            ".rsym.toml={}, config-state.json={}, crates_with_features={}",
            workspace.rsym_toml_present,
            workspace.config_state_present,
            workspace.indexed_ws_crates_with_features
        )),
        remediation: None,
    });

    // 3. Index compatibility
    let idx_status = match &index.compatibility.status {
        IndexCompatibility::Fresh => DoctorStatus::Ok,
        IndexCompatibility::Stale(_)
        | IndexCompatibility::Missing
        | IndexCompatibility::Unverifiable(_) => DoctorStatus::Warn,
        IndexCompatibility::Incompatible(_) | IndexCompatibility::Incomplete(_) => {
            DoctorStatus::Fail
        }
    };
    let idx_rem = match &index.compatibility.status {
        IndexCompatibility::Fresh => None,
        IndexCompatibility::Missing => {
            Some("Run `rsym index` to build the workspace index.".to_owned())
        }
        IndexCompatibility::Stale(_) => {
            Some("Run `rsym index` (incremental) to refresh the index.".to_owned())
        }
        IndexCompatibility::Incompatible(_) | IndexCompatibility::Incomplete(_) => {
            Some("Run `rsym index --force` to rebuild cleanly.".to_owned())
        }
        IndexCompatibility::Unverifiable(_) => Some(
            "Ensure Cargo.toml and world.ridx.stamp are accessible, or run `rsym index`."
                .to_owned(),
        ),
    };
    checks.push(DoctorCheck {
        id: "index_compatibility",
        category: "index",
        status: idx_status,
        summary: format!(
            "index {}: {}",
            index.compatibility.status.status_label(),
            index.compatibility.status.reason_code()
        ),
        detail: Some(index.compatibility.reason_detail.clone()),
        remediation: idx_rem,
    });

    // 4. Missing OUT_DIR / generated sources
    if missing_out_dir_roots.is_empty() && missing_include_files.is_empty() {
        checks.push(DoctorCheck {
            id: "generated_sources",
            category: "index",
            status: DoctorStatus::Ok,
            summary: if out_dir_watch_dirs_count > 0 {
                format!(
                    "all tracked OUT_DIR/include!() sources present ({out_dir_watch_dirs_count} OUT_DIR dir(s) watched)"
                )
            } else {
                "no missing OUT_DIR or include!() generated sources detected".to_owned()
            },
            detail: None,
            remediation: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "generated_sources",
            category: "index",
            status: DoctorStatus::Warn,
            summary: format!(
                "{} missing OUT_DIR root(s), {} missing include!() file(s)",
                missing_out_dir_roots.len(),
                missing_include_files.len()
            ),
            detail: Some(
                missing_out_dir_roots
                    .iter()
                    .chain(missing_include_files.iter())
                    .take(5)
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            remediation: Some(
                "Run `cargo check` (if workspace is trusted) to generate build.rs OUT_DIR outputs, then `rsym index`."
                    .to_owned(),
            ),
        });
    }

    // 5. cfg-inactive files hint
    if let Some((inactive, total)) = cfg_inactive_files
        && inactive >= 3
        && inactive * 5 >= total
    {
        checks.push(DoctorCheck {
            id: "cfg_inactive_files",
            category: "index",
            status: DoctorStatus::Warn,
            summary: format!(
                "{inactive}/{total} workspace files are inactive under current Cargo features/target"
            ),
            detail: None,
            remediation: Some(
                "Pass `--all-features`, `--features auto`, or configure `[cargo]` in `.rsym.toml`."
                    .to_owned(),
            ),
        });
    }

    // 6. Cache budget & reclaimable bytes
    if cache.cache_over_budget {
        checks.push(DoctorCheck {
            id: "cache_budget",
            category: "cache",
            status: DoctorStatus::Warn,
            summary: cache
                .cache_budget_warning
                .clone()
                .unwrap_or_else(|| "cache size exceeds configured budget".to_owned()),
            detail: Some(format!(
                "ws_total={}, ws_reclaimable={}, global_cas={}, pm_cache={}",
                format_mib(cache.ws_total_bytes),
                format_mib(cache.ws_reclaimable_bytes),
                format_mib(cache.global_shards_bytes),
                format_mib(cache.pm_cache_bytes),
            )),
            remediation: Some(
                "Run `rsym cache gc --dry-run` then `rsym cache gc` (add `--global` for global CAS)."
                    .to_owned(),
            ),
        });
    } else {
        checks.push(DoctorCheck {
            id: "cache_budget",
            category: "cache",
            status: DoctorStatus::Ok,
            summary: format!(
                "cache within budget (ws={}, global={}, ws_cache_warn_mb={} MiB)",
                format_mib(cache.ws_total_bytes),
                format_mib(
                    cache
                        .global_shards_bytes
                        .saturating_add(cache.pm_cache_bytes)
                ),
                cache.ws_cache_warn_mb,
            ),
            detail: (cache.ws_reclaimable_bytes > 0).then(|| {
                format!(
                    "{} workspace-local reclaimable via `rsym cache gc`",
                    format_mib(cache.ws_reclaimable_bytes)
                )
            }),
            remediation: None,
        });
    }

    // 7. Editor / LSP binary & cache hygiene checks
    if editor_lsp.rsym_lsp_available {
        checks.push(DoctorCheck {
            id: "editor_lsp_binary",
            category: "editor",
            status: DoctorStatus::Ok,
            summary: "rsym-lsp launcher available".to_owned(),
            detail: editor_lsp
                .rsym_lsp_in_path
                .as_ref()
                .map(|p| p.display().to_string()),
            remediation: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "editor_lsp_binary",
            category: "editor",
            status: DoctorStatus::Warn,
            summary: "rsym-lsp not found on PATH or alongside rsym binary".to_owned(),
            detail: editor_lsp
                .current_exe
                .as_ref()
                .map(|p| p.display().to_string()),
            remediation: Some(
                "Symlink `rsym-lsp -> rsym` on PATH or configure your editor to launch `rsym lsp`."
                    .to_owned(),
            ),
        });
    }

    if rsym_root.is_dir() && (!editor_lsp.gitignore_present || !editor_lsp.cachedir_tag_present) {
        checks.push(DoctorCheck {
            id: "rsym_dir_hygiene",
            category: "editor",
            status: DoctorStatus::Info,
            summary: format!(
                ".rsym metadata markers: .gitignore={}, CACHEDIR.TAG={}",
                editor_lsp.gitignore_present, editor_lsp.cachedir_tag_present
            ),
            detail: Some(rsym_root.display().to_string()),
            remediation: Some(
                "Re-running `rsym index` creates .rsym/.gitignore and CACHEDIR.TAG automatically."
                    .to_owned(),
            ),
        });
    }

    let warnings = checks
        .iter()
        .filter(|c| c.status == DoctorStatus::Warn)
        .count();
    let failures = checks
        .iter()
        .filter(|c| c.status == DoctorStatus::Fail)
        .count();

    Ok(DoctorReport {
        rsym_version: env!("CARGO_PKG_VERSION"),
        git_commit: env!("RSYM_GIT_COMMIT"),
        build_target: env!("RSYM_BUILD_TARGET"),
        os: env::consts::OS,
        arch: env::consts::ARCH,
        format_version: FORMAT_VERSION,
        semantic_version: SEMANTIC_VERSION,
        plan_version: PLAN_VERSION,
        plan_bin_version: PLAN_BIN_VERSION,
        stamp_version: STAMP_VERSION,
        pm_cache_version: PM_CACHE_VERSION,
        compat_dir: compat_dir_name(),
        healthy: failures == 0,
        warnings,
        failures,
        toolchain,
        workspace,
        index,
        cache,
        missing_out_dir_roots,
        missing_include_files,
        out_dir_watch_dirs_count,
        cfg_inactive_files,
        editor_lsp,
        checks,
    })
}

/// Execute `rsym doctor`.
#[cold]
pub fn run_doctor_cmd(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    format: OutputFormat,
    max_bytes: usize,
    t0: std::time::Instant,
) -> Result<u8, CliErr> {
    let report = collect_doctor_report(explicit_world, explicit_manifest, explicit_cache)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match format {
        OutputFormat::Json => print_json(elapsed_ms, &report),
        OutputFormat::Agent => {
            let val = json!({
                "v": 1,
                "healthy": report.healthy,
                "warnings": report.warnings,
                "failures": report.failures,
                "data": report,
            });
            println!("{}", enforce_max_bytes(val, max_bytes));
        }
        OutputFormat::Text => print_doctor_text(&report),
    }
    Ok(EXIT_OK)
}

fn print_doctor_text(r: &DoctorReport) {
    println!(
        "rsym doctor — rsym {} ({}) [{} / {}]",
        r.rsym_version, r.git_commit, r.build_target, r.compat_dir
    );
    println!(
        "Versions : FORMAT=v{} SEMANTIC=v{} PLAN=v{}/bin=v{} STAMP=v{} PM_CACHE=v{}",
        r.format_version,
        r.semantic_version,
        r.plan_version,
        r.plan_bin_version,
        r.stamp_version,
        r.pm_cache_version
    );
    println!();
    for c in &r.checks {
        let tag = match c.status {
            DoctorStatus::Ok => "OK  ",
            DoctorStatus::Warn => "WARN",
            DoctorStatus::Fail => "FAIL",
            DoctorStatus::Info => "INFO",
        };
        println!("  [{tag}] {}: {}", c.id, c.summary);
        if let Some(ref d) = c.detail
            && !d.is_empty()
        {
            println!("         detail: {d}");
        }
        if let Some(ref rem) = c.remediation {
            println!("         fix   : {rem}");
        }
    }
    println!();
    println!(
        "Summary  : {} ({} failure(s), {} warning(s))",
        if r.healthy {
            "healthy"
        } else {
            "issues detected"
        },
        r.failures,
        r.warnings
    );
}

/// Deterministic local path & username scrubber used by `rsym bugreport --redact`.
pub struct Redactor {
    /// Ordered longest-first `(needle, replacement)` literal substitutions.
    rules: Vec<(String, String)>,
    usernames: Vec<String>,
}

impl Redactor {
    pub fn for_doctor_report(report: &DoctorReport) -> Self {
        let mut extras: Vec<&Path> = Vec::new();
        extras.push(&report.index.world_path);
        if let Some(p) = report.index.world_path.parent() {
            extras.push(p);
        }
        if let Some(ref mp) = report.workspace.manifest_path {
            extras.push(mp);
        }
        extras.push(&report.cache.rsym_root);
        extras.push(&report.cache.active_world_dir);
        extras.push(&report.cache.active_world_path);
        extras.push(&report.cache.global_shards_dir);
        extras.push(&report.cache.pm_cache_dir);
        if let Some(ref p) = report.toolchain.sysroot {
            extras.push(p);
        }
        if let Some(ref p) = report.toolchain.rust_src_dir {
            extras.push(p);
        }
        if let Some(ref p) = report.toolchain.proc_macro_srv {
            extras.push(p);
        }
        if let Some(ref p) = report.editor_lsp.current_exe {
            extras.push(p);
        }
        if let Some(ref p) = report.editor_lsp.rsym_in_path {
            extras.push(p);
        }
        if let Some(ref p) = report.editor_lsp.rsym_lsp_in_path {
            extras.push(p);
        }
        for p in &report.missing_out_dir_roots {
            extras.push(p);
        }
        for p in &report.missing_include_files {
            extras.push(p);
        }
        Self::for_workspace_with_extras(&report.workspace.ws_root, &extras)
    }

    #[cfg(test)]
    pub fn for_workspace(ws_root: &Path) -> Self {
        Self::for_workspace_with_extras(ws_root, &[])
    }

    pub fn for_workspace_with_extras(ws_root: &Path, extra_paths: &[&Path]) -> Self {
        let mut pairs: Vec<(String, String)> = Vec::new();
        let mut push_path = |p: &Path, label: &str| {
            let raw = p.to_string_lossy().into_owned();
            if raw.len() > 1 {
                pairs.push((raw.clone(), label.to_owned()));
                #[cfg(windows)]
                pairs.push((raw.replace('\\', "/"), label.to_owned()));
            }
            let canon = canonicalize_clean(p);
            let canon_s = canon.to_string_lossy().into_owned();
            if canon_s.len() > 1 && canon_s != raw {
                pairs.push((canon_s.clone(), label.to_owned()));
                #[cfg(windows)]
                pairs.push((canon_s.replace('\\', "/"), label.to_owned()));
            }
        };

        push_path(ws_root, "<WORKSPACE>");

        let mut usernames: Vec<String> = Vec::new();
        let mut push_user = |u: String| {
            let t = u.trim().to_owned();
            if t.len() >= 2 && !usernames.contains(&t) {
                usernames.push(t);
            }
        };
        for var in ["HOME", "USERPROFILE"] {
            if let Some(h) = env::var_os(var).filter(|v| !v.is_empty()) {
                let hp = PathBuf::from(h);
                if let Some(name) = hp.file_name().and_then(|s| s.to_str()) {
                    push_user(name.to_owned());
                }
                push_path(&hp, "<HOME>");
            }
        }
        for var in ["USER", "USERNAME", "LOGNAME"] {
            if let Ok(u) = env::var(var) {
                push_user(u);
            }
        }
        push_path(&env::temp_dir(), "<TMPDIR>");

        // Also register configured path-bearing environment variable values (when distinct from
        // and not an ancestor of `ws_root`) so any raw copy appearing in detail strings is scrubbed.
        let ws_raw = ws_root.to_string_lossy().into_owned();
        let ws_canon = canonicalize_clean(ws_root).to_string_lossy().into_owned();
        for var in [
            "CARGO_TARGET_DIR",
            "RSYM_CACHE_DIR",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "RUST_SRC_PATH",
            "RUSTC",
        ] {
            if let Ok(val) = env::var(var)
                && val.len() >= 2
                && looks_like_filesystem_path(&val)
                && !ws_raw.starts_with(val.as_str())
                && !ws_canon.starts_with(val.as_str())
            {
                push_path(Path::new(&val), "<REDACTED_PATH>");
            }
        }

        // Register configured extra report paths (e.g. custom `--world "/srv/Research and Development/..."`,
        // `C:\Program Files (x86)\...`, global cache dirs) verbatim when outside and not an ancestor
        // of `ws_root` so even paths with arbitrary spaces, parentheses, or prose words scrub 100%.
        for ep in extra_paths {
            let ep_s = ep.to_string_lossy();
            if ep_s.len() >= 2
                && looks_like_filesystem_path(&ep_s)
                && !ep_s.starts_with(ws_raw.as_str())
                && !ep_s.starts_with(ws_canon.as_str())
                && !ws_raw.starts_with(ep_s.as_ref())
                && !ws_canon.starts_with(ep_s.as_ref())
            {
                push_path(ep, "<REDACTED_PATH>");
            }
        }

        // Longest needles first so `<WORKSPACE>` wins over `<HOME>` or `<TMPDIR>`.
        pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        pairs.dedup_by(|a, b| a.0 == b.0);
        usernames.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        Self {
            rules: pairs,
            usernames,
        }
    }

    pub fn redact_str(&self, input: &str) -> String {
        let mut s = input.to_owned();
        for (needle, repl) in &self.rules {
            if !needle.is_empty() && s.contains(needle.as_str()) {
                s = s.replace(needle.as_str(), repl);
            }
        }
        // Scrub any remaining `/Users/<name>`, `/home/<name>`, `/Volumes/<vol>` patterns.
        for prefix in ["/Users/", "/home/", "/Volumes/"] {
            s = redact_unix_root_prefix(&s, prefix);
        }
        // Scrub any remaining raw absolute Unix paths (e.g. `/srv/example-project/build`),
        // Windows drive paths (`C:\...`, `D:/...`), and UNC paths (`\\host\share`).
        s = redact_remaining_raw_paths(&s);
        for u in &self.usernames {
            if s.contains(u.as_str()) {
                s = replace_username_occurrences(&s, u);
            }
        }
        s
    }

    pub fn redact_env_value(&self, key: &str, val: &str) -> String {
        if is_path_env_var(key) || looks_like_filesystem_path(val) {
            "<REDACTED_PATH>".to_owned()
        } else {
            self.redact_str(val)
        }
    }

    pub fn redact_path_field(&self, val: &str) -> String {
        let mut s = val.to_owned();
        for (needle, repl) in &self.rules {
            if !needle.is_empty() && s.contains(needle.as_str()) {
                s = s.replace(needle.as_str(), repl);
            }
        }
        // If the entire field is still an unredacted raw absolute path (including paths with
        // arbitrary spaces in directory or file names), collapse the whole path cleanly.
        let trimmed = s.trim();
        let already_anchored = trimmed.starts_with("<WORKSPACE>")
            || trimmed.starts_with("<HOME>")
            || trimmed.starts_with("<TMPDIR>")
            || trimmed.starts_with("<REDACTED_PATH>")
            || trimmed.starts_with("file://<");
        if !already_anchored
            && !trimmed.contains('\n')
            && (trimmed.starts_with('/')
                || trimmed.starts_with("\\\\")
                || has_windows_drive_prefix(trimmed)
                || trimmed.starts_with("file://"))
        {
            return if trimmed.starts_with("file://") {
                "file://<REDACTED_PATH>".to_owned()
            } else {
                "<REDACTED_PATH>".to_owned()
            };
        }
        self.redact_str(&s)
    }

    pub fn redact_value(&self, val: Value) -> Value {
        match val {
            Value::String(s) => Value::String(self.redact_str(&s)),
            Value::Array(arr) => {
                Value::Array(arr.into_iter().map(|v| self.redact_value(v)).collect())
            }
            Value::Object(map) => Value::Object(
                map.into_iter()
                    .map(|(k, v)| {
                        let next = if k == "relevant_env" {
                            match v {
                                Value::Object(env_map) => Value::Object(
                                    env_map
                                        .into_iter()
                                        .map(|(ek, ev)| {
                                            let next_ev = match ev {
                                                Value::String(s) => {
                                                    Value::String(self.redact_env_value(&ek, &s))
                                                }
                                                other => self.redact_value(other),
                                            };
                                            (ek, next_ev)
                                        })
                                        .collect(),
                                ),
                                other => self.redact_value(other),
                            }
                        } else if is_path_json_key(&k) {
                            match v {
                                Value::String(s) => Value::String(self.redact_path_field(&s)),
                                other => self.redact_value(other),
                            }
                        } else {
                            self.redact_value(v)
                        };
                        (k, next)
                    })
                    .collect(),
            ),
            other => other,
        }
    }
}

fn is_path_json_key(key: &str) -> bool {
    matches!(
        key,
        "workspace_root"
            | "ws_root"
            | "world_path"
            | "active_world_path"
            | "manifest_path"
            | "rsym_root"
            | "active_world_dir"
            | "global_shards_dir"
            | "pm_cache_dir"
            | "target_dir"
            | "sysroot_dir"
            | "cwd"
            | "path"
    )
}

fn is_path_env_var(key: &str) -> bool {
    matches!(
        key,
        "CARGO_TARGET_DIR"
            | "RSYM_CACHE_DIR"
            | "CARGO_HOME"
            | "RUSTUP_HOME"
            | "PATH"
            | "RUST_SRC_PATH"
            | "TMPDIR"
            | "TEMP"
            | "TMP"
            | "HOME"
            | "USERPROFILE"
            | "XDG_CACHE_HOME"
            | "LOCALAPPDATA"
    )
}

fn has_windows_drive_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn looks_like_filesystem_path(val: &str) -> bool {
    val.contains('/')
        || val.contains('\\')
        || has_windows_drive_prefix(val)
        || val == "."
        || val == ".."
}

fn is_path_token_char(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '"' | '\'' | ',' | ';' | ']' | '}' | '>' | '`')
}

fn is_path_start_boundary(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(c) => {
            c.is_whitespace()
                || matches!(
                    c,
                    '=' | '"' | '\'' | '(' | '[' | '{' | ',' | ';' | '`' | ':'
                )
        }
    }
}

fn is_path_hard_prose_stop(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "is" | "was"
            | "are"
            | "were"
            | "be"
            | "been"
            | "see"
            | "check"
            | "run"
            | "use"
            | "using"
            | "for"
            | "to"
            | "in"
            | "at"
            | "on"
            | "by"
            | "from"
            | "with"
            | "into"
            | "not"
            | "no"
            | "has"
            | "have"
            | "missing"
            | "failed"
            | "error"
            | "exists"
            | "found"
            | "vs"
            | "via"
            | "under"
            | "over"
            | "when"
            | "if"
            | "then"
            | "else"
            | "after"
            | "before"
            | "during"
            | "does"
            | "did"
            | "can"
            | "cannot"
    )
}

fn has_known_file_ext(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    [
        ".ridx", ".rs", ".toml", ".json", ".lock", ".stamp", ".bin", ".tmp", ".log", ".md", ".exe",
        ".dylib", ".so", ".dll", ".txt", ".yml", ".yaml",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext) && lower.len() > ext.len())
}

/// Trim unbalanced trailing `)` characters (e.g. `(see /srv/Team Alpha/world.ridx)`) while
/// preserving balanced parenthesized path segments such as `Program Files (x86)\My App\world.ridx`.
fn trim_unbalanced_closing_parens(slice: &str) -> usize {
    let mut depth = 0i32;
    let mut valid_len = slice.len();
    for (idx, ch) in slice.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    valid_len = idx;
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    valid_len
}

/// Scan the end offset of a filesystem path starting at index 0 of `after`, allowing spaces and
/// balanced parentheses inside directory/file names (e.g. `/srv/Research and Development/ProjectX/world.ridx`
/// or `C:\Program Files (x86)\My App\world.ridx`) without swallowing surrounding prose like
/// ` and /c/d` or ` see src/lib.rs`.
fn scan_path_token_end(after: &str, stop_at_colon: bool) -> usize {
    let is_char_ok = |c: char| is_path_token_char(c) && (!stop_at_colon || c != ':');
    let raw_end = after.find(|c: char| !is_char_ok(c)).unwrap_or(after.len());
    let mut end = trim_unbalanced_closing_parens(&after[..raw_end]);
    let bytes = after.as_bytes();

    loop {
        if end >= bytes.len() || bytes[end] != b' ' {
            break;
        }
        // Once the current path token already ends with a file extension (e.g. `foo.rs` or
        // `world.ridx`), do NOT look across prose words like `and` into subsequent text.
        let cur_ends_with_ext = has_known_file_ext(&after[..end]);
        // Look ahead up to 4 space-separated words to see if a path separator (`/` or `\`) or
        // recognizable file extension continues this path after the space(s).
        let mut probe = end;
        let mut matched_end: Option<usize> = None;
        for step in 0..4usize {
            if probe >= bytes.len() || bytes[probe] != b' ' {
                break;
            }
            let word_start = probe + 1;
            if word_start >= bytes.len() {
                break;
            }
            let word_rest = &after[word_start..];
            let raw_wlen = word_rest
                .find(|c: char| !is_char_ok(c))
                .unwrap_or(word_rest.len());
            let word_len = trim_unbalanced_closing_parens(&word_rest[..raw_wlen]);
            if word_len == 0 {
                break;
            }
            let word = &word_rest[..word_len];
            // A new absolute path, CLI flag, or redacted placeholder starts a distinct token.
            if word.starts_with('/')
                || word.starts_with('\\')
                || word.starts_with('<')
                || word.starts_with("--")
                || word.starts_with("http://")
                || word.starts_with("https://")
                || word.starts_with("file://")
                || has_windows_drive_prefix(word)
            {
                break;
            }
            // Note: `word` containing `/` or `\` is a path continuation (e.g. `Alpha/ProjectX/...`
            // or `(x86)\My`), UNLESS we already finished a complete file path with extension.
            if !cur_ends_with_ext && (word.contains('/') || word.contains('\\')) {
                matched_end = Some(word_start + word_len);
                break;
            }
            if is_path_hard_prose_stop(word) {
                break;
            }
            if cur_ends_with_ext && matches!(word.to_ascii_lowercase().as_str(), "and" | "or") {
                break;
            }
            if step == 0 && !cur_ends_with_ext && has_known_file_ext(word) {
                matched_end = Some(word_start + word_len);
                break;
            }
            probe = word_start + word_len;
        }
        if let Some(next_end) = matched_end {
            end = next_end;
        } else {
            break;
        }
    }
    end
}

fn redact_remaining_raw_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let prev = if i == 0 {
            None
        } else {
            input[..i].chars().next_back()
        };

        // Handle `file:///...` URIs while leaving `http://` / `https://` and already-redacted
        // `file://<WORKSPACE>/...` untouched.
        if input[i..].starts_with("file://") && is_path_start_boundary(prev) {
            let after = &input[i + "file://".len()..];
            if !after.starts_with('<') {
                let end_rel = scan_path_token_end(after, false);
                if end_rel > 0 {
                    out.push_str("file://<REDACTED_PATH>");
                    i += "file://".len() + end_rel;
                    continue;
                }
            }
        }

        if is_path_start_boundary(prev) {
            // Preserve already-redacted `/Users/<USER>...` and `/home/<USER>...` tokens verbatim.
            if input[i..].starts_with("/Users/<USER>") || input[i..].starts_with("/home/<USER>") {
                let prefix_len = if input[i..].starts_with("/Users/<USER>") {
                    "/Users/<USER>".len()
                } else {
                    "/home/<USER>".len()
                };
                let rest = &input[i + prefix_len..];
                let end_rel = scan_path_token_end(rest, true);
                out.push_str(&input[i..i + prefix_len + end_rel]);
                i += prefix_len + end_rel;
                continue;
            }

            // Windows UNC path: `\\host\share...`
            if input[i..].starts_with("\\\\") {
                let after = &input[i + 2..];
                let end_rel = scan_path_token_end(after, false);
                if end_rel > 0 && after[..end_rel].contains('\\') {
                    out.push_str("<REDACTED_PATH>");
                    i += 2 + end_rel;
                    continue;
                }
            }

            // Windows drive path: `C:\...` or `C:/...`
            if i + 2 < len
                && bytes[i].is_ascii_alphabetic()
                && bytes[i + 1] == b':'
                && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
            {
                let after = &input[i..];
                let end_rel = scan_path_token_end(after, false);
                out.push_str("<REDACTED_PATH>");
                i += end_rel;
                continue;
            }

            // Absolute Unix path: `/seg1/seg2...` (e.g. `/srv/Team Alpha/ProjectX/world.ridx`).
            if bytes[i] == b'/' && (i + 1 < len && bytes[i + 1] != b'/') {
                let after = &input[i..];
                let end_rel = scan_path_token_end(after, true);
                let token = &after[..end_rel];
                if token.len() >= 3 && token[1..].contains('/') && !token.contains("://") {
                    out.push_str("<REDACTED_PATH>");
                    i += end_rel;
                    continue;
                }
            }
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_unix_root_prefix(input: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(prefix) {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + prefix.len()..];
        let seg_end = after
            .find(|c: char| {
                c == '/'
                    || c == '\\'
                    || c.is_whitespace()
                    || matches!(c, '"' | '\'' | ',' | ')' | ']')
            })
            .unwrap_or(after.len());
        if seg_end > 0 {
            if prefix == "/Volumes/" {
                out.push_str("<VOLUME>");
            } else {
                out.push_str(prefix);
                out.push_str("<USER>");
            }
            rest = &after[seg_end..];
        } else {
            out.push_str(prefix);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn replace_username_occurrences(input: &str, user: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let ulen = user.len();
    let mut i = 0usize;
    while i < bytes.len() {
        if input[i..].starts_with(user) {
            let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let next_ok = i + ulen == bytes.len() || !is_ident_char(bytes[i + ulen]);
            if prev_ok && next_ok {
                out.push_str("<USER>");
                i += ulen;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Build a local, zero-telemetry [`BugreportBundle`] (redacted when `redact == true`).
pub fn build_bugreport_bundle(report: &DoctorReport, redact: bool) -> BugreportBundle {
    let raw_val = serde_json::to_value(report).unwrap_or(Value::Null);
    let doctor_val = if redact {
        let redactor = Redactor::for_doctor_report(report);
        redactor.redact_value(raw_val)
    } else {
        raw_val
    };
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    BugreportBundle {
        schema_version: 1,
        zero_telemetry: true,
        redacted: redact,
        generated_at_unix_secs: now_secs,
        doctor: doctor_val,
    }
}

/// Render a ready-to-paste GitHub issue markdown report from a [`BugreportBundle`].
pub fn render_bugreport_markdown(bundle: &BugreportBundle) -> String {
    let d = &bundle.doctor;
    let s = |ptr: &str| -> String {
        d.pointer(ptr)
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned()
    };
    let mut md = String::with_capacity(2048);
    md.push_str("## rsym Bug Report Bundle\n\n");
    md.push_str(&format!(
        "- **Zero telemetry**: generated locally (`redacted={}`, `schema_version={}`)\n",
        bundle.redacted, bundle.schema_version
    ));
    md.push_str(&format!(
        "- **rsym**: `{}` (`{}`) | target `{}` ({}/{})\n",
        s("/rsym_version"),
        s("/git_commit"),
        s("/build_target"),
        s("/os"),
        s("/arch")
    ));
    md.push_str(&format!(
        "- **Index versions**: `FORMAT=v{}` `SEMANTIC=v{}` `PLAN=v{}/bin=v{}` `STAMP=v{}` `PM_CACHE=v{}` (`{}`)\n",
        d["format_version"],
        d["semantic_version"],
        d["plan_version"],
        d["plan_bin_version"],
        d["stamp_version"],
        d["pm_cache_version"],
        s("/compat_dir")
    ));
    md.push_str(&format!(
        "- **Toolchain**: `rustc`: `{}` | `cargo`: `{}` | `rust-src`: `{}`\n",
        s("/toolchain/rustc_version"),
        s("/toolchain/cargo_version"),
        d["toolchain"]["rust_src_available"]
    ));
    md.push_str(&format!(
        "- **Index status**: `{}` (`{}`) — {}\n",
        d["index"]["compatibility"]["status"],
        s("/index/compatibility/reason_detail"),
        if d["healthy"].as_bool().unwrap_or(false) {
            "healthy"
        } else {
            "issues detected"
        }
    ));
    md.push_str(&format!(
        "- **Cache**: ws_total=`{}` bytes, ws_reclaimable=`{}` bytes, global_cas=`{}` bytes, over_budget=`{}`\n\n",
        d["cache"]["ws_total_bytes"],
        d["cache"]["ws_reclaimable_bytes"],
        d["cache"]["global_shards_bytes"],
        d["cache"]["cache_over_budget"]
    ));
    md.push_str("### Diagnostic Checks\n\n");
    if let Some(checks) = d["checks"].as_array() {
        for c in checks {
            let st = c["status"].as_str().unwrap_or("info");
            let id = c["id"].as_str().unwrap_or("check");
            let sum = c["summary"].as_str().unwrap_or("");
            md.push_str(&format!("- `[{st}]` **{id}**: {sum}\n"));
            if let Some(det) = c["detail"].as_str()
                && !det.is_empty()
            {
                md.push_str(&format!("  - detail: `{det}`\n"));
            }
            if let Some(rem) = c["remediation"].as_str()
                && !rem.is_empty()
            {
                md.push_str(&format!("  - fix: {rem}\n"));
            }
        }
    }
    md.push_str("\n### Structured Diagnostic JSON\n\n```json\n");
    md.push_str(&serde_json::to_string_pretty(bundle).unwrap_or_default());
    md.push_str("\n```\n");
    md
}

/// Execute `rsym bugreport`.
#[cold]
#[allow(clippy::too_many_arguments)]
pub fn run_bugreport_cmd(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    redact: bool,
    output: Option<&Path>,
    format: OutputFormat,
    max_bytes: usize,
    t0: std::time::Instant,
) -> Result<u8, CliErr> {
    let report = collect_doctor_report(explicit_world, explicit_manifest, explicit_cache)?;
    let bundle = build_bugreport_bundle(&report, redact);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(out_path) = output {
        let rendered = match format {
            OutputFormat::Text => render_bugreport_markdown(&bundle),
            OutputFormat::Json => serde_json::to_string_pretty(&bundle).unwrap_or_default(),
            OutputFormat::Agent => enforce_max_bytes(
                serde_json::to_value(&bundle).unwrap_or(Value::Null),
                max_bytes,
            ),
        };
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, rendered)?;
        if format == OutputFormat::Text {
            println!("Wrote local bugreport bundle to {}", out_path.display());
        } else {
            println!(
                "{}",
                json!({
                    "v": 1,
                    "written": out_path.display().to_string(),
                    "redacted": redact,
                    "zero_telemetry": true
                })
            );
        }
        return Ok(EXIT_OK);
    }

    match format {
        OutputFormat::Json => print_json(elapsed_ms, &bundle),
        OutputFormat::Agent => {
            let val = serde_json::to_value(&bundle).unwrap_or(Value::Null);
            println!("{}", enforce_max_bytes(val, max_bytes));
        }
        OutputFormat::Text => {
            print!("{}", render_bugreport_markdown(&bundle));
        }
    }
    Ok(EXIT_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redactor_scrubs_workspace_home_and_username_cleanly() {
        let ws = Path::new("/tmp/secret_user_workspace_123");
        let redactor = Redactor {
            rules: vec![
                (
                    "/tmp/secret_user_workspace_123".to_owned(),
                    "<WORKSPACE>".to_owned(),
                ),
                ("/Users/alice_dev".to_owned(), "<HOME>".to_owned()),
            ],
            usernames: vec!["alice_dev".to_owned()],
        };

        let sample = json!({
            "ws": "/tmp/secret_user_workspace_123/crates/foo/src/lib.rs",
            "home": "/Users/alice_dev/.cache/rsym/shards",
            "other": "/home/bob_ci/work/rsym",
            "vol": "/Volumes/PrivateDisk/code/repo",
            "msg": "built by alice_dev in /tmp/secret_user_workspace_123",
        });
        let scrubbed = redactor.redact_value(sample);
        let serialized = serde_json::to_string(&scrubbed).unwrap();
        assert!(
            !serialized.contains("secret_user_workspace_123"),
            "{serialized}"
        );
        assert!(!serialized.contains("alice_dev"), "{serialized}");
        assert!(!serialized.contains("bob_ci"), "{serialized}");
        assert!(!serialized.contains("PrivateDisk"), "{serialized}");
        assert_eq!(scrubbed["ws"], "<WORKSPACE>/crates/foo/src/lib.rs");
        assert_eq!(scrubbed["home"], "<HOME>/.cache/rsym/shards");
        assert_eq!(scrubbed["other"], "/home/<USER>/work/rsym");
        assert_eq!(scrubbed["vol"], "<VOLUME>/code/repo");
        assert_eq!(scrubbed["msg"], "built by <USER> in <WORKSPACE>");
        let _ = ws;
    }

    #[test]
    fn redactor_scrubs_env_paths_and_arbitrary_detail_paths() {
        let redactor = Redactor {
            rules: vec![("/tmp/my_ws".to_owned(), "<WORKSPACE>".to_owned())],
            usernames: vec![],
        };
        let sample = json!({
            "editor_lsp": {
                "relevant_env": {
                    "CARGO_TARGET_DIR": "/srv/example-project/build",
                    "RSYM_CACHE_DIR": "relative/cache/dir",
                    "CARGO_HOME": "custom_cargo_home",
                    "RUSTUP_HOME": "/opt/rustup",
                    "PATH": "/usr/local/bin:/srv/example-project/bin",
                    "RUSTC": "C:\\toolchains\\rustc.exe",
                    "CUSTOM_PATH": "D:/secret/work",
                    "RUSTUP_TOOLCHAIN": "1.100.1",
                }
            },
            "checks": [
                {
                    "detail": "missing /srv/example-project/build/out and C:\\corp\\secret\\gen.rs; see https://github.com/rsym-dev/rsym"
                }
            ]
        });
        let scrubbed = redactor.redact_value(sample);
        let serialized = serde_json::to_string(&scrubbed).unwrap();
        assert!(!serialized.contains("/srv/example-project"), "{serialized}");
        assert!(!serialized.contains("relative/cache/dir"), "{serialized}");
        assert!(!serialized.contains("custom_cargo_home"), "{serialized}");
        assert!(!serialized.contains("/opt/rustup"), "{serialized}");
        assert!(!serialized.contains("toolchains"), "{serialized}");
        assert!(!serialized.contains("corp"), "{serialized}");
        let env_obj = &scrubbed["editor_lsp"]["relevant_env"];
        assert_eq!(env_obj["CARGO_TARGET_DIR"], "<REDACTED_PATH>");
        assert_eq!(env_obj["RSYM_CACHE_DIR"], "<REDACTED_PATH>");
        assert_eq!(env_obj["CARGO_HOME"], "<REDACTED_PATH>");
        assert_eq!(env_obj["RUSTUP_HOME"], "<REDACTED_PATH>");
        assert_eq!(env_obj["PATH"], "<REDACTED_PATH>");
        assert_eq!(env_obj["RUSTC"], "<REDACTED_PATH>");
        assert_eq!(env_obj["CUSTOM_PATH"], "<REDACTED_PATH>");
        assert_eq!(env_obj["RUSTUP_TOOLCHAIN"], "1.100.1");
        assert_eq!(
            scrubbed["checks"][0]["detail"],
            "missing <REDACTED_PATH> and <REDACTED_PATH>; see https://github.com/rsym-dev/rsym"
        );
    }

    #[test]
    fn redactor_scrubs_paths_with_spaces_without_swallowing_prose() {
        let redactor = Redactor::for_workspace(Path::new("/work/myrepo"));
        assert_eq!(
            redactor.redact_str("/srv/Team Alpha/ProjectX/world.ridx"),
            "<REDACTED_PATH>"
        );
        assert_eq!(
            redactor.redact_str("world /srv/Team Alpha/ProjectX/world.ridx is missing"),
            "world <REDACTED_PATH> is missing"
        );
        assert_eq!(
            redactor.redact_str("win C:\\Program Files\\My App\\world.ridx and /a/b"),
            "win <REDACTED_PATH> and <REDACTED_PATH>"
        );
        assert_eq!(
            redactor.redact_str("/srv/Research and Development/ProjectX/world.ridx"),
            "<REDACTED_PATH>"
        );
        assert_eq!(
            redactor.redact_str("win C:\\Program Files (x86)\\My App\\world.ridx and /a/b"),
            "win <REDACTED_PATH> and <REDACTED_PATH>"
        );
        assert_eq!(
            redactor.redact_str("missing /srv/Team Alpha/world.ridx see src/lib.rs"),
            "missing <REDACTED_PATH> see src/lib.rs"
        );
        assert_eq!(
            redactor.redact_str("(path /srv/Team Alpha/world.ridx)"),
            "(path <REDACTED_PATH>)"
        );
        assert_eq!(
            redactor.redact_str("compare /a/b and /c/d"),
            "compare <REDACTED_PATH> and <REDACTED_PATH>"
        );
        let obj = serde_json::json!({
            "world_path": "/srv/Team Alpha/My Folder/custom world",
            "detail": "opened /srv/Team Alpha/ProjectX/world.ridx"
        });
        let scrubbed = redactor.redact_value(obj);
        assert_eq!(scrubbed["world_path"], "<REDACTED_PATH>");
        assert_eq!(scrubbed["detail"], "opened <REDACTED_PATH>");
    }
}
