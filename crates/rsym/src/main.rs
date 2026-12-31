//! `rsym` — ultra-low-memory, instant-cold-start Rust semantic navigation CLI (humans & AI agents).
//!
//! Powered by zero-copy `mmap` CAS shards (`~/.cache/rsym/shards/*.ridx`) and
//! merged routing super-index (`.rsym/f1-s1/world.ridx`), configured with `mimalloc v2`
//! aggressive OS page purging.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod agent;
mod batch;
mod doctor;
mod impact;
mod query;

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use clap::CommandFactory;
use clap::{Args, Parser, Subcommand, ValueEnum};
use rsym_index::{
    CacheInfo, CargoConfig, ConfigIntentSource, DEFAULT_GC_MIN_AGE_SECS, EffectiveIndexConfig,
    GcOptions, GcReport, IncompatibleReason, IndexCompatibility, IndexCompatibilityReport,
    IndexOptions, IndexReport, IndexStatusInfo, PLAN_BIN_VERSION, PLAN_VERSION, PM_CACHE_VERSION,
    STAMP_VERSION, StaleReason, UnverifiableReason, check_index_compatibility_with_shards_dir,
    compat_dir_name, default_world_path, index_workspace_with_config_source, inspect_cache_info,
    inspect_index_status, read_verified_world_plan_for_sig, refresh_workspace_incremental_offline,
    refresh_workspace_incremental_with_config_source, resolve_effective_index_config,
    rsym_root_dir_for, run_cache_gc,
};
use rsym_lsp::LspConfig;
use rsym_resolve::{
    AnalysisStatsOptions, AnalysisStatsReport, DEFAULT_MAX_BODY_BYTES, ImplFilter, NavEngine,
    OutlineNode, ResolutionConfidence, SemanticDiffOptions, compute_semantic_diff,
    is_synthetic_local_def,
};
use rsym_store::{
    FORMAT_VERSION, SEMANTIC_VERSION, default_global_shards_dir, mem, resolve_world_data_path,
    world_file_sig,
};
use serde::Serialize;
use serde_json::json;

use crate::agent::{
    AgentCtx, EXIT_AMBIGUOUS_OR_UNRESOLVED, EXIT_IO_ERROR, EXIT_LOCK_ERROR, EXIT_OK,
    EXIT_STALE_SNAPSHOT, EXIT_USAGE, FreshMode, MIN_AGENT_MAX_BYTES, OutputFormat, ResolvedTarget,
    TargetSpec, build_ambiguous_json, build_calls_in_agent_json, build_calls_out_agent_json,
    build_def_agent_json, build_error_agent_json, build_impls_agent_json, build_outline_agent_json,
    build_refs_agent_json_opts, build_stale_json, build_stale_json_with_reason,
    build_symbols_agent_json, build_unresolved_detail_json, build_unresolved_json,
    compute_refs_audit_blockers, confidence_label, def_full_path, enforce_max_bytes, make_handle,
    merge_incomplete, parse_target_spec, rel_path,
};
use crate::batch::run_batch;
use crate::doctor::{run_bugreport_cmd, run_doctor_cmd};
use crate::impact::{
    DiffImpactSource, ImpactBudget, build_diff_impact_agent_json, build_impact_agent_json,
    compute_diff_impact, print_diff_impact_text, print_impact_text,
};
use crate::query::{
    CallDir, CallsQueryOutcome, DefQueryOutcome, ImpactQueryOutcome, ImplsQueryOutcome,
    RefsQueryOutcome, exec_calls, exec_def, exec_impact, exec_impls, exec_outline, exec_refs,
    exec_symbols, missing_shard_detail, normalize_rel_to_ws, validate_max_bytes,
    validate_refs_kind,
};

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
enum CliFormat {
    Text,
    Json,
    Agent,
}

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
enum CliFresh {
    Auto,
    Check,
    Allow,
}

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
enum CallDirection {
    In,
    Out,
}

#[derive(Parser, Debug)]
#[command(
    name = "rsym",
    disable_version_flag = true,
    about = "Ultra-low-memory, instant-cold-start Rust semantic navigation engine (humans & AI agents)"
)]
struct Cli {
    /// Print version information (combine with `--verbose` / `-v` for build & index format metadata).
    #[arg(short = 'V', long = "version", global = true)]
    version: bool,

    /// Verbose output (with `--version`, prints build target, git commit, and format versions).
    #[arg(short = 'v', long = "verbose", global = true)]
    verbose: bool,

    /// Emit structured JSON output (alias for `--format json`).
    #[arg(long, global = true)]
    json: bool,

    /// Output format: `text` (human), `json` (verbose), or `agent` (compact single-line JSON).
    #[arg(long, value_enum, global = true)]
    format: Option<CliFormat>,

    /// Freshness policy for read queries: `auto` (offline incremental refresh if stale),
    /// `check` (fail exit 4 if stale/missing/incompatible), or `allow` (read existing snapshot without refresh).
    #[arg(long, value_enum, global = true, default_value = "auto")]
    fresh: CliFresh,

    /// Maximum output bytes in `--format agent` (default 4096; 0 = unlimited).
    #[arg(long, global = true, default_value_t = 4096)]
    max_bytes: usize,

    /// Include timing & RSS telemetry in `--format agent` output (omitted by default to save tokens).
    #[arg(long, global = true)]
    stats: bool,

    /// Explicit path to `world.ridx` (auto-discovered upward in `.rsym/f<F>-s<S>/world.ridx` if omitted).
    #[arg(long, global = true)]
    world: Option<PathBuf>,

    /// Explicit path to workspace `Cargo.toml`, `rust-project.json`, or workspace root directory.
    #[arg(long, alias = "manifest", global = true)]
    manifest_path: Option<PathBuf>,

    /// Global CAS shards cache directory (defaults to `$RSYM_CACHE_DIR` or `~/.cache/rsym/shards`).
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum IndexSubcommand {
    /// Inspect index version, compatibility status, build timestamp, and cache sizes.
    Status,
}

#[derive(Subcommand, Debug)]
enum CacheSubcommand {
    /// Inspect workspace-local, version-isolated, global CAS, and proc-macro disk caches.
    Info,

    /// Safely garbage-collect unreferenced workspace shards, stale locks, inactive version dirs,
    /// and optionally global CAS / proc-macro caches.
    Gc {
        /// Preview reclaimable artifacts without deleting any files.
        #[arg(long)]
        dry_run: bool,

        /// Also prune unreferenced global CAS shards and proc-macro cache entries.
        #[arg(long)]
        global: bool,

        /// Evict oldest unprotected global cache entries until total size is <= MB MiB.
        #[arg(long, value_name = "MB")]
        max_mb: Option<u64>,

        /// Evict unprotected global cache entries older than DAYS days.
        #[arg(long, value_name = "DAYS")]
        older_than: Option<u64>,

        /// Minimum file/directory age in seconds before GC eligibility (default: 600s).
        #[arg(long, value_name = "SECS", default_value_t = DEFAULT_GC_MIN_AGE_SECS)]
        min_age_secs: u64,
    },
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Index a Cargo workspace (+ optional sysroot std) into CAS shards and `.rsym/f1-s1/world.ridx`
    /// (uses fast incremental refresh by default; pass `--force` for a full rebuild, or `status` to inspect).
    Index {
        #[command(subcommand)]
        subcommand: Option<IndexSubcommand>,

        /// Force a full rebuild from scratch instead of incremental refresh.
        #[arg(long)]
        force: bool,

        /// Skip indexing sysroot `std`/`core`/`alloc`/`proc_macro`.
        #[arg(long)]
        no_std: bool,

        /// Trust this workspace and enable execution-dependent features (`--proc-macros`).
        #[arg(long)]
        trust_workspace: bool,

        /// Load already-compiled proc-macro dylibs from `<ws>/target/` via sysroot
        /// `rust-analyzer-proc-macro-srv` (opt-in; disabled by default for untrusted repos).
        #[arg(long)]
        proc_macros: bool,

        /// Worker thread count (0 = automatic bounded parallelism).
        #[arg(long, default_value_t = 0)]
        threads: usize,

        /// Explicit Cargo/rustc target triple (e.g. `x86_64-unknown-linux-gnu`) for single-active-config indexing.
        #[arg(long)]
        target: Option<String>,

        /// Comma-separated Cargo features to activate (e.g. `--features mshv,pci`).
        #[arg(long, value_delimiter = ',')]
        features: Vec<String>,

        /// Disable default Cargo features (`cargo metadata --no-default-features`).
        #[arg(long)]
        no_default_features: bool,

        /// Activate all Cargo features (`cargo metadata --all-features`).
        #[arg(long)]
        all_features: bool,

        /// Internal: execute offline incremental refresh for `--fresh=auto` inside an isolated
        /// child process so indexing peak physical memory and thread pools do not persist in
        /// read-only query/stats processes.
        #[arg(long, hide = true)]
        offline_refresh: bool,
    },

    /// Zero-copy FST prefix search across workspace + dependency + std symbols (returns `@<snap>.<c>.<d>` handles).
    Symbols {
        /// Symbol prefix query (e.g. `Mmap`, `DbInterner`).
        query: String,

        /// Restrict hits to workspace crates only.
        #[arg(long)]
        workspace_only: bool,

        /// Maximum number of results (default: 20 in `--format agent`, 50 otherwise).
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Resolve definition + signature + location (+ optional `--docs`) for any target
    /// (`@<snap>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
    Def {
        /// Target address: `@<snap8>.<crate_id>.<def_id>`, `<file>:<line>:<col>`, `crate::path::Item`, or `Item`.
        target: String,

        /// Include zero-copy `pread` doc comments in output.
        #[arg(long)]
        docs: bool,
    },

    /// Alias for `def --docs`: show signature, module path, and zero-copy doc comment.
    Hover {
        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        target: String,
    },

    /// Find semantic references across the workspace for any target.
    Refs {
        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        target: String,

        /// Optional reference kind filter (`call`, `type`, `import`, `read`, `write`).
        #[arg(long)]
        kind: Option<String>,

        /// Maximum number of reference hits to return (default: 20 in `--format agent`, 100 otherwise).
        #[arg(long)]
        limit: Option<usize>,

        /// Include structured candidate coverage, unverified sites, and `safe_to_assume_unused` audit verdict.
        #[arg(long)]
        explain: bool,
    },

    /// List trait implementations and/or inherent impls for a trait or type target.
    Impls {
        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        target: String,

        /// Only return `impl <symbol> for ...` (trait implementations).
        #[arg(long, conflicts_with = "for_type")]
        for_trait: bool,

        /// Only return `impl ... for <symbol>` and inherent `impl <symbol>`.
        #[arg(long, conflicts_with = "for_trait")]
        for_type: bool,

        /// Include blanket `impl<T> Trait for T` implementations (excluded by default in `--format agent`).
        #[arg(long)]
        blanket: bool,

        /// Include external dependency and sysroot crate impls (excluded by default in `--format agent`
        /// when querying workspace symbols or `--for-trait`, which report `ext_omitted`).
        #[arg(long)]
        all_crates: bool,

        /// Maximum number of results (default: 20 in `--format agent`, 100 otherwise).
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Strict 1-hop incoming callers (`calls in`) or outgoing callees (`calls out`) for a function target.
    Calls {
        /// Direction: `in` (callers) or `out` (callees).
        #[arg(value_enum)]
        direction: CallDirection,

        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        target: String,

        /// Maximum number of callers/callees (default: 20 in `--format agent`, 100 otherwise).
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Semantic change-impact radius: direct & transitive incoming callers, workspace referencing
    /// files, and impacted `#[test]` functions for a symbol target, `git diff <rev>`,
    /// `--changed-files`, or dual-snapshot semantic diff (`--between <BASE> <HEAD>`).
    Impact {
        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        /// Omit when using `--diff`, `--changed-files`, or `--between`.
        #[arg(conflicts_with_all = ["diff", "changed_files", "between"])]
        target: Option<String>,

        /// Compute multi-symbol change-impact blast radius from `git diff <REV>`.
        #[arg(long, value_name = "REV", conflicts_with_all = ["changed_files", "between"])]
        diff: Option<String>,

        /// Compute multi-symbol change-impact blast radius for specific `.rs` files (comma-separated or repeated).
        #[arg(long, value_name = "PATH", value_delimiter = ',', num_args = 1.., conflicts_with = "between")]
        changed_files: Vec<PathBuf>,

        /// Dual-snapshot semantic diff between two indexed worlds or indexed workspace roots (`<BASE> <HEAD>`):
        /// detects removed items (+ original callers from base), added items, signature/visibility changes,
        /// impl surface changes, and unchanged-text call-site dispatch rebindings.
        #[arg(long, value_names = ["BASE", "HEAD"], num_args = 2)]
        between: Vec<PathBuf>,

        /// Restrict `--between` semantic diff to a single workspace crate (`crate_name` or `crate-name`).
        #[arg(long = "crate", value_name = "NAME", requires = "between")]
        crate_name: Option<String>,

        /// Restrict `--between` semantic diff definitions to `pub` items only.
        #[arg(long, requires = "between")]
        pub_only: bool,

        /// Maximum incoming call-graph traversal depth (default: 2; 0 = refs only, capped at 6).
        #[arg(long, default_value_t = 2)]
        depth: usize,

        /// Maximum items per section (default: 20 in `--format agent`, 100 otherwise).
        #[arg(long)]
        limit: Option<usize>,

        /// Optional compute time budget in milliseconds (stops early with explicit `truncation_reason`).
        #[arg(long, value_name = "MS")]
        max_ms: Option<u64>,

        /// Optional compute candidate verification cap (separated from output `--max-bytes`).
        #[arg(long, value_name = "N")]
        max_candidates: Option<usize>,
    },

    /// Run multiple semantic queries from stdin (one JSON object or CLI-style line per query),
    /// opening `.rsym/f1-s1/world.ridx` once and emitting one valid single-line JSON response per line.
    Batch,

    /// Print zero-body semantic skeleton outline of a `.rs` file or crate name.
    Outline {
        /// File path (`.rs`) or crate name (e.g. `rsym_store`).
        target: String,

        /// Show public (`pub`) items only.
        #[arg(long)]
        pub_only: bool,
    },

    /// Run workspace self-introspection (`analysis-stats` style) reporting real Tier 1/Tier 2
    /// type, call, and path resolution coverage plus a ranked Pareto breakdown of failure reasons.
    Stats {
        /// Restrict analysis to a single workspace crate (matches either `crate_name` or `crate-name`).
        #[arg(long = "crate", value_name = "NAME")]
        crate_name: Option<String>,

        /// Maximum number of ranked failure reasons to output (0 = all).
        #[arg(long, default_value_t = 20)]
        top: usize,

        /// Maximum number of workspace `.rs` files to analyze.
        #[arg(long)]
        limit_files: Option<usize>,

        /// Maximum number of concrete `file:line:snippet` samples per failure reason.
        #[arg(long, default_value_t = 3)]
        samples: usize,
    },

    /// Inspect or garbage-collect workspace and global `rsym` caches (`info`, `gc`).
    Cache {
        #[command(subcommand)]
        subcommand: CacheSubcommand,
    },

    /// Run local environment, toolchain, workspace, index, cache, and editor/LSP diagnostics.
    Doctor,

    /// Generate a local, zero-telemetry diagnostic bundle for GitHub issues (use `--redact` to scrub local paths and usernames).
    Bugreport {
        /// Redact workspace root, home directory, temporary paths, and usernames.
        #[arg(long)]
        redact: bool,

        /// Optional local file path to write the bundle to (prints to stdout if omitted).
        #[arg(short = 'o', long, value_name = "PATH")]
        output: Option<PathBuf>,
    },

    /// Run standard LSP 3.17 server over stdio (for Zed, Neovim, VS Code, Helix, Claude Code, OpenCode).
    Lsp(LspOptions),
}

#[derive(Args, Debug)]
struct LspOptions {
    /// Skip indexing sysroot `std`/`core`/`alloc`/`proc_macro`.
    #[arg(long)]
    no_std: bool,

    /// Trust this workspace: enable both background `cargo check` diagnostics and
    /// compiled proc-macro dylib expansion (unless overridden by `--no-diagnostics`/`--no-proc-macros`).
    #[arg(long)]
    trust_workspace: bool,

    /// Enable lock-isolated background `cargo check` diagnostics (opt-in; disabled by default).
    #[arg(long, conflicts_with = "no_diagnostics")]
    diagnostics: bool,

    /// Force-disable background `cargo check` diagnostics (overrides env vars and editor `initializationOptions`).
    #[arg(long, conflicts_with = "diagnostics")]
    no_diagnostics: bool,

    /// Enable real-time pure-parser syntax diagnostics for open buffers (enabled by default).
    #[arg(long, conflicts_with = "no_syntax_diagnostics")]
    syntax_diagnostics: bool,

    /// Force-disable real-time pure-parser syntax diagnostics (overrides env vars and editor `initializationOptions`).
    #[arg(long, conflicts_with = "syntax_diagnostics")]
    no_syntax_diagnostics: bool,

    /// Enable loading compiled proc-macro dylibs from `<ws>/target/` via sysroot
    /// `rust-analyzer-proc-macro-srv` (opt-in; disabled by default).
    #[arg(long, conflicts_with = "no_proc_macros")]
    proc_macros: bool,

    /// Force-disable proc-macro dylib execution (overrides env vars and editor `initializationOptions`).
    #[arg(long, conflicts_with = "proc_macros")]
    no_proc_macros: bool,

    /// Worker thread count for indexing (0 = automatic).
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Explicit Cargo/rustc target triple (e.g. `x86_64-unknown-linux-gnu`) for single-active-config indexing.
    #[arg(long)]
    target: Option<String>,

    /// Comma-separated Cargo features to activate.
    #[arg(long, value_delimiter = ',')]
    features: Vec<String>,

    /// Disable default Cargo features (`cargo metadata --no-default-features`).
    #[arg(long)]
    no_default_features: bool,

    /// Activate all Cargo features (`cargo metadata --all-features`).
    #[arg(long)]
    all_features: bool,

    /// Internal isolated child indexer flag (used by `rsym lsp` / `rsym-lsp` to keep daemon RSS minimal).
    #[arg(long, hide = true)]
    internal_index: bool,

    /// Optional temporary degraded world output path for `--internal-index` (`--no-deps` fallback).
    #[arg(long, hide = true)]
    degraded_world: Option<PathBuf>,
}

/// Drop-in multi-call CLI parser activated when `rsym` is invoked as `rsym-lsp` (via symlink or `argv[0]`).
#[derive(Parser, Debug)]
#[command(
    name = "rsym-lsp",
    disable_version_flag = true,
    about = "rsym Rust Navigation LSP server (stdio) — diagnostics and proc-macros are opt-in for trusted workspaces"
)]
struct RsymLspCli {
    /// Print version information (combine with `--verbose` / `-v` for build & index format metadata).
    #[arg(short = 'V', long = "version")]
    version: bool,

    /// Verbose output (with `--version`, prints build target, git commit, and format versions).
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,

    /// Explicit path to workspace `Cargo.toml` or workspace root directory (auto-detected from LSP `rootUri` if omitted).
    #[arg(long, alias = "manifest")]
    manifest_path: Option<PathBuf>,

    /// Explicit path to `world.ridx` (defaults to `<ws_root>/.rsym/f1-s1/world.ridx`).
    #[arg(long)]
    world: Option<PathBuf>,

    /// Global CAS shards cache directory (defaults to `$RSYM_CACHE_DIR` or `~/.cache/rsym/shards`).
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    #[command(flatten)]
    lsp: LspOptions,
}

#[derive(Serialize)]
struct JsonEnvelope<T: Serialize> {
    elapsed_ms: f64,
    rss_mb: f64,
    phys_mb: f64,
    data: T,
}

#[derive(Serialize)]
struct IndexJsonReport {
    crates_total: usize,
    ws_crates: usize,
    ext_crates: usize,
    sysroot_crates: usize,
    cas_hits: usize,
    cas_misses: usize,
    files: u64,
    lines: u64,
    defs: u64,
    impls: u64,
    imports: u64,
    world_bytes: u64,
    shards_bytes: u64,
    wall_ms: u64,
    mem_peak_phys_mb: f64,
    mem_maxrss_mb: f64,
    ws_root: String,
    world_path: String,
    shards_dir: String,
}

pub(crate) struct CliErr {
    code: u8,
    msg: String,
    agent_json: Option<String>,
}

impl CliErr {
    fn io(e: io::Error) -> Self {
        let code = if e.kind() == io::ErrorKind::WouldBlock {
            EXIT_LOCK_ERROR
        } else {
            EXIT_IO_ERROR
        };
        Self {
            code,
            msg: e.to_string(),
            agent_json: None,
        }
    }

    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: EXIT_USAGE,
            msg: msg.into(),
            agent_json: None,
        }
    }

    fn stale(msg: impl Into<String>, agent_json: Option<String>) -> Self {
        Self {
            code: EXIT_STALE_SNAPSHOT,
            msg: msg.into(),
            agent_json,
        }
    }
}

impl From<io::Error> for CliErr {
    fn from(e: io::Error) -> Self {
        Self::io(e)
    }
}

fn detect_raw_agent_flags() -> (bool, usize) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut is_agent = false;
    let mut max_bytes = 4096usize;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            break;
        }
        if arg == "--format" {
            if let Some(v) = args.get(i + 1)
                && v.eq_ignore_ascii_case("agent")
            {
                is_agent = true;
                i += 2;
                continue;
            }
        } else if let Some(v) = arg.strip_prefix("--format=") {
            if v.eq_ignore_ascii_case("agent") {
                is_agent = true;
            }
        } else if arg == "--max-bytes" {
            if let Some(v) = args.get(i + 1)
                && let Ok(n) = v.parse::<usize>()
            {
                max_bytes = n;
                i += 2;
                continue;
            }
        } else if let Some(v) = arg.strip_prefix("--max-bytes=")
            && let Ok(n) = v.parse::<usize>()
        {
            max_bytes = n;
        }
        i += 1;
    }
    let effective_err_budget = if max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
        0
    } else {
        max_bytes
    };
    (is_agent, effective_err_budget)
}

fn is_rsym_lsp_argv0(arg0: &OsStr) -> bool {
    Path::new(arg0)
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("rsym-lsp"))
}

fn invoked_as_rsym_lsp() -> bool {
    std::env::args_os()
        .next()
        .is_some_and(|arg0| is_rsym_lsp_argv0(&arg0))
}

fn run_lsp_entrypoint(
    opts: LspOptions,
    manifest_path: Option<PathBuf>,
    world: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    invoked_as_lsp_bin: bool,
) -> Result<u8, CliErr> {
    let explicit_cargo_cfg = CargoConfig {
        target: opts.target,
        features: opts.features,
        no_default_features: opts.no_default_features,
        all_features: opts.all_features,
    }
    .normalized();
    if opts.internal_index {
        let manifest = if invoked_as_lsp_bin {
            match manifest_path {
                Some(p) => p,
                None => {
                    return Err(CliErr::usage(
                        "rsym-lsp --internal-index requires --manifest-path",
                    ));
                }
            }
        } else {
            resolve_workspace_manifest(manifest_path)?
        };
        let ws_hint = manifest.parent().unwrap_or_else(|| Path::new("."));
        let world_path = world.unwrap_or_else(|| default_world_path(ws_hint));
        let shards_dir = cache_dir.unwrap_or_else(default_global_shards_dir);
        rsym_lsp::run_internal_index_for_lsp(
            &IndexOptions {
                manifest_path: manifest,
                world_path,
                shards_dir,
                include_std: !opts.no_std,
                threads: opts.threads,
                allow_proc_macros: (opts.trust_workspace || opts.proc_macros)
                    && !opts.no_proc_macros,
                cargo_cfg: explicit_cargo_cfg,
            },
            opts.degraded_world.as_deref(),
        )?;
        return Ok(EXIT_OK);
    }
    let mut cfg = LspConfig {
        manifest_path,
        world_path: world,
        shards_dir: cache_dir,
        include_std: !opts.no_std,
        threads: opts.threads,
        cargo_cfg: explicit_cargo_cfg,
        ..LspConfig::default()
    };
    if opts.trust_workspace {
        cfg.diagnostics = true;
        cfg.allow_proc_macros = true;
    }
    if opts.diagnostics {
        cfg.diagnostics = true;
    }
    if opts.proc_macros {
        cfg.allow_proc_macros = true;
    }
    if opts.no_diagnostics {
        cfg.diagnostics = false;
        cfg.diagnostics_forced_off = true;
    }
    if opts.syntax_diagnostics {
        cfg.syntax_diagnostics = true;
    }
    if opts.no_syntax_diagnostics {
        cfg.syntax_diagnostics = false;
        cfg.syntax_diagnostics_forced_off = true;
    }
    if opts.no_proc_macros {
        cfg.allow_proc_macros = false;
        cfg.proc_macros_forced_off = true;
    }
    rsym_store::disable_linux_thp();
    rsym_lsp::run_stdio(cfg)?;
    Ok(EXIT_OK)
}

fn print_verbose_version() {
    println!("rsym version: {}", env!("CARGO_PKG_VERSION"));
    println!("git commit: {}", env!("RSYM_GIT_COMMIT"));
    println!("build target: {}", env!("RSYM_BUILD_TARGET"));
    println!("FORMAT_VERSION: {FORMAT_VERSION}");
    println!("SEMANTIC_VERSION: {SEMANTIC_VERSION}");
    println!("PLAN_VERSION: {PLAN_VERSION}");
    println!("PLAN_BIN_VERSION: {PLAN_BIN_VERSION}");
    println!("STAMP_VERSION: {STAMP_VERSION}");
    println!("PM_CACHE_VERSION: {PM_CACHE_VERSION}");
    println!("compat dir: {}", compat_dir_name());
}

fn main() -> ExitCode {
    if invoked_as_rsym_lsp() {
        rsym_store::disable_linux_thp();
        let args = RsymLspCli::parse();
        if args.version {
            if args.verbose {
                print_verbose_version();
            } else {
                println!("rsym-lsp {}", env!("CARGO_PKG_VERSION"));
            }
            return ExitCode::SUCCESS;
        }
        let cache_dir = resolve_cache_dir_opt(args.cache_dir);
        return match run_lsp_entrypoint(args.lsp, args.manifest_path, args.world, cache_dir, true) {
            Ok(code) => ExitCode::from(code),
            Err(err) => {
                eprintln!("rsym-lsp error: {}", err.msg);
                ExitCode::from(err.code)
            }
        };
    }

    let (raw_agent, raw_max_bytes) = detect_raw_agent_flags();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if raw_agent && err.use_stderr() {
                let rendered = err.render().to_string();
                let first_line = rendered
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("invalid arguments")
                    .trim()
                    .strip_prefix("error: ")
                    .unwrap_or_else(|| {
                        rendered
                            .lines()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("invalid arguments")
                            .trim()
                    });
                println!(
                    "{}",
                    build_error_agent_json(first_line, EXIT_USAGE, raw_max_bytes)
                );
                return ExitCode::from(EXIT_USAGE);
            }
            err.exit();
        }
    };
    if cli.version {
        if cli.verbose {
            print_verbose_version();
        } else if matches!(cli.command, Some(Commands::Lsp(_))) {
            println!("rsym-lsp {}", env!("CARGO_PKG_VERSION"));
        } else {
            println!("rsym {}", env!("CARGO_PKG_VERSION"));
        }
        return ExitCode::SUCCESS;
    }
    let format = resolve_output_format(&cli);
    let max_bytes = cli.max_bytes;
    let err_budget = if max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
        0
    } else {
        max_bytes
    };
    if cli.command.is_none() {
        if format == OutputFormat::Agent {
            println!(
                "{}",
                build_error_agent_json("a subcommand is required", EXIT_USAGE, err_budget)
            );
        } else {
            let mut cmd = Cli::command();
            let _ = cmd.print_help();
            eprintln!();
        }
        return ExitCode::from(EXIT_USAGE);
    }
    match run(cli, format) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            if format == OutputFormat::Agent {
                if let Some(js) = err.agent_json {
                    println!("{js}");
                } else {
                    println!("{}", build_error_agent_json(&err.msg, err.code, err_budget));
                }
            } else {
                eprintln!("error: {}", err.msg);
            }
            ExitCode::from(err.code)
        }
    }
}

fn resolve_output_format(cli: &Cli) -> OutputFormat {
    match cli.format {
        Some(CliFormat::Agent) => OutputFormat::Agent,
        Some(CliFormat::Json) => OutputFormat::Json,
        Some(CliFormat::Text) => OutputFormat::Text,
        None => {
            if cli.json {
                OutputFormat::Json
            } else {
                OutputFormat::Text
            }
        }
    }
}

fn resolve_fresh_mode(f: CliFresh) -> FreshMode {
    match f {
        CliFresh::Auto => FreshMode::Auto,
        CliFresh::Check => FreshMode::Check,
        CliFresh::Allow => FreshMode::Allow,
    }
}

fn opt_stats(t0: Instant, include: bool, engine: Option<&NavEngine>) -> Option<serde_json::Value> {
    if !include {
        return None;
    }
    let snap = mem::snapshot();
    let mut obj = json!({
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
        "rss_mb": (snap.rss_mb() * 100.0).round() / 100.0,
        "phys_mb": (snap.phys_mb() * 100.0).round() / 100.0,
    });
    if let Some(eng) = engine {
        obj["deep_retry"] = json!(eng.deep_retry_stats());
    }
    Some(obj)
}

fn display_handle_or_local(snap: &str, crate_id: u16, local_def: u32) -> String {
    if is_synthetic_local_def(local_def) {
        "local".to_owned()
    } else {
        make_handle(snap, crate_id, local_def)
    }
}

const MISSING_RUST_SRC_WARNING: &str = "warning: rust-src component not found (std/core/alloc jumps unavailable); install with: rustup component add rust-src";

fn resolve_cache_dir_opt(explicit: Option<PathBuf>) -> Option<PathBuf> {
    explicit.or_else(|| {
        std::env::var_os("RSYM_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
}

fn open_nav_engine(world_path: &Path, explicit_cache: Option<&Path>) -> io::Result<NavEngine> {
    NavEngine::open_with_shards_dir(world_path, explicit_cache).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "index not found at {}; run 'rsym index' first",
                    world_path.display()
                ),
            )
        } else {
            e
        }
    })
}

pub(crate) struct OpenedWorld {
    pub(crate) engine: NavEngine,
    world_path: PathBuf,
    pub(crate) world_sig: Option<(u64, u64, u32)>,
    pub(crate) is_fresh: bool,
    include_std: bool,
    proc_macros: bool,
    active_cargo_cfg: CargoConfig,
    pub(crate) compat_incomplete: Vec<String>,
    repair_manifest: Option<PathBuf>,
    repair_shards_dir: PathBuf,
    explicit_cache: Option<PathBuf>,
}

impl OpenedWorld {
    pub(crate) fn mark_missing_shard(&mut self) {
        self.is_fresh = false;
        if !self.compat_incomplete.iter().any(|s| s == "missing_shard") {
            self.compat_incomplete.push("missing_shard".to_owned());
        }
    }

    /// Revalidate the currently opened world generation against disk freshness stamps.
    /// Returns `Some((reason_code, detail))` whenever the world is no longer provably fresh.
    pub(crate) fn revalidate_freshness(&mut self) -> Option<(String, String)> {
        let cur_sig = world_file_sig(&self.world_path);
        if self.world_sig.is_none() || cur_sig != self.world_sig {
            self.is_fresh = false;
            if !self
                .compat_incomplete
                .iter()
                .any(|s| s == "snapshot_replaced")
            {
                self.compat_incomplete.push("snapshot_replaced".to_owned());
            }
            return Some((
                "snapshot_replaced".to_owned(),
                "index snapshot changed on disk since batch session opened".to_owned(),
            ));
        }
        let manifest_opt = self.repair_manifest.as_deref();
        let ws_root_opt =
            manifest_opt.and_then(|m| m.parent().filter(|p| !p.as_os_str().is_empty()));
        let report = check_index_compatibility_with_shards_dir(
            &self.world_path,
            manifest_opt,
            ws_root_opt,
            manifest_opt.map(|_| self.include_std),
            false,
            manifest_opt.map(|_| &self.active_cargo_cfg),
            false,
            self.explicit_cache.as_deref(),
        );
        if report.status.is_fresh() {
            return None;
        }
        self.is_fresh = false;
        for r in compat_incomplete_reasons(&report.status) {
            if !self.compat_incomplete.iter().any(|e| e == &r) {
                self.compat_incomplete.push(r);
            }
        }
        Some((report.status.reason_code().to_owned(), report.reason_detail))
    }

    /// Attempt a single offline repair when a lazy `mmap` shard load fails mid-query under
    /// `--fresh auto`. Never marks `is_fresh = true` unless the rebuilt snapshot opens cleanly
    /// and verifies fresh.
    pub(crate) fn try_repair_once(&mut self) -> bool {
        let Some(ref manifest) = self.repair_manifest else {
            return false;
        };
        let opts = IndexOptions {
            manifest_path: manifest.clone(),
            world_path: self.world_path.clone(),
            shards_dir: self.repair_shards_dir.clone(),
            include_std: self.include_std,
            threads: 0,
            allow_proc_macros: false,
            cargo_cfg: self.active_cargo_cfg.clone(),
        };
        if refresh_workspace_isolated_offline(&opts).is_err() {
            return false;
        }
        let ws_root_opt = manifest.parent().filter(|p| !p.as_os_str().is_empty());
        let eff = EffectiveIndexConfig {
            cargo_cfg: self.active_cargo_cfg.clone(),
            include_std: self.include_std,
            source: ConfigIntentSource::Default,
        };
        match open_world_bound_once(
            &self.world_path,
            Some(manifest.as_path()),
            ws_root_opt,
            &eff,
            &self.repair_shards_dir,
            self.explicit_cache.as_deref(),
        ) {
            Ok(BoundOpen::Opened(new_opened, _)) => {
                *self = *new_opened;
                true
            }
            _ => false,
        }
    }
}

enum BoundOpen {
    Opened(Box<OpenedWorld>, IndexCompatibilityReport),
    Unreadable(IndexCompatibilityReport),
}

fn legacy_plan_hint_for(world_path: &Path) -> Option<PathBuf> {
    let world_plan = world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("plan.json");
    if world_plan.is_file() {
        return Some(world_plan);
    }
    let root_plan = rsym_root_dir_for(world_path).join("plan.json");
    if root_plan.is_file() {
        return Some(root_plan);
    }
    None
}

pub(crate) fn resolve_query_effective_config(
    world_path: &Path,
    manifest_opt: Option<&Path>,
) -> EffectiveIndexConfig {
    let ws_root_opt = manifest_opt.and_then(|m| m.parent().filter(|p| !p.as_os_str().is_empty()));
    let rsym_root = rsym_root_dir_for(world_path);
    let legacy_hint = legacy_plan_hint_for(world_path);
    match ws_root_opt {
        Some(ws) => {
            resolve_effective_index_config(ws, &rsym_root, None, None, legacy_hint.as_deref())
        }
        None => EffectiveIndexConfig {
            cargo_cfg: CargoConfig::default(),
            include_std: true,
            source: ConfigIntentSource::Default,
        },
    }
}

fn compat_incomplete_reasons(status: &IndexCompatibility) -> Vec<String> {
    match status {
        IndexCompatibility::Fresh | IndexCompatibility::Missing => Vec::new(),
        IndexCompatibility::Incomplete(_)
        | IndexCompatibility::Unverifiable(_)
        | IndexCompatibility::Incompatible(_)
        | IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged { .. }) => {
            vec![status.reason_code().to_owned()]
        }
        IndexCompatibility::Stale(_) => Vec::new(),
    }
}

fn format_compat_error(
    world_path: &Path,
    report: &IndexCompatibilityReport,
    fresh_mode: FreshMode,
    format: OutputFormat,
    max_bytes: usize,
) -> CliErr {
    let reason_code = report.status.reason_code();
    let snap = report.snapshot_id.as_deref().unwrap_or("");
    match &report.status {
        IndexCompatibility::Incompatible(IncompatibleReason::BinaryFormatMismatch {
            found,
            expected,
        }) => {
            let msg = format!(
                "incompatible index binary format at {} (found v{found}, expected v{expected}); run `rsym index` to rebuild",
                world_path.display()
            );
            let js = (format == OutputFormat::Agent)
                .then(|| build_stale_json_with_reason(snap, snap, &msg, reason_code, max_bytes));
            CliErr::stale(msg, js)
        }
        IndexCompatibility::Missing if fresh_mode == FreshMode::Allow => {
            CliErr::io(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "index not found at {}; run 'rsym index' first",
                    world_path.display()
                ),
            ))
        }
        IndexCompatibility::Incompatible(IncompatibleReason::CorruptHeader(detail))
            if fresh_mode == FreshMode::Allow =>
        {
            CliErr::io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corrupt index at {} ({detail}); run `rsym index` to rebuild",
                    world_path.display()
                ),
            ))
        }
        _ => {
            let suffix = if fresh_mode == FreshMode::Check {
                " (--fresh=check)"
            } else {
                ""
            };
            let msg = format!(
                "index {} at {} ({reason_code}: {}){suffix}",
                report.status.status_label(),
                world_path.display(),
                report.reason_detail
            );
            let js = (format == OutputFormat::Agent)
                .then(|| build_stale_json_with_reason(snap, snap, &msg, reason_code, max_bytes));
            CliErr::stale(msg, js)
        }
    }
}

/// Open `world_path` and bind a single `check_index_compatibility` verification to the exact
/// opened `MmapWorld` generation (`sig_before == sig_after && byte_len == sig.0`), retrying up to
/// 3 times if a concurrent writer atomically swaps `world.ridx` mid-open.
fn open_world_bound_once(
    world_path: &Path,
    manifest_opt: Option<&Path>,
    ws_root_opt: Option<&Path>,
    eff_cfg: &EffectiveIndexConfig,
    shards_dir: &Path,
    explicit_cache: Option<&Path>,
) -> io::Result<BoundOpen> {
    const MAX_BIND_RETRIES: usize = 3;
    let expected_include_std = manifest_opt.map(|_| eff_cfg.include_std);
    let expected_cargo_cfg = manifest_opt.map(|_| &eff_cfg.cargo_cfg);

    for attempt in 0..MAX_BIND_RETRIES {
        let sig_before = world_file_sig(world_path);
        let report = check_index_compatibility_with_shards_dir(
            world_path,
            manifest_opt,
            ws_root_opt,
            expected_include_std,
            false,
            expected_cargo_cfg,
            false,
            explicit_cache,
        );
        match &report.status {
            IndexCompatibility::Missing
            | IndexCompatibility::Incompatible(
                IncompatibleReason::BinaryFormatMismatch { .. }
                | IncompatibleReason::CorruptHeader(_),
            ) => return Ok(BoundOpen::Unreadable(report)),
            IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn)
                if attempt + 1 < MAX_BIND_RETRIES =>
            {
                continue;
            }
            _ => {}
        }

        let engine = if attempt + 1 < MAX_BIND_RETRIES {
            match open_nav_engine(world_path, explicit_cache) {
                Ok(eng) => eng,
                Err(_) => continue,
            }
        } else {
            open_nav_engine(world_path, explicit_cache)?
        };
        let sig_after = world_file_sig(world_path);
        let include_std = if eff_cfg.source == ConfigIntentSource::Default {
            report.include_std.unwrap_or(eff_cfg.include_std)
        } else {
            eff_cfg.include_std
        };
        let proc_macros = report.proc_macros.unwrap_or(false);

        if let Some(bound_sig) = sig_before
            && Some(bound_sig) == sig_after
            && engine.world().byte_len() as u64 == bound_sig.0
        {
            let is_fresh = report.status.is_fresh();
            let compat_incomplete = compat_incomplete_reasons(&report.status);
            return Ok(BoundOpen::Opened(
                Box::new(OpenedWorld {
                    engine,
                    world_path: world_path.to_path_buf(),
                    world_sig: Some(bound_sig),
                    is_fresh,
                    include_std,
                    proc_macros,
                    active_cargo_cfg: eff_cfg.cargo_cfg.clone(),
                    compat_incomplete,
                    repair_manifest: manifest_opt.map(Path::to_path_buf),
                    repair_shards_dir: shards_dir.to_path_buf(),
                    explicit_cache: explicit_cache.map(Path::to_path_buf),
                }),
                report,
            ));
        }

        if attempt + 1 == MAX_BIND_RETRIES {
            let mut compat_incomplete = compat_incomplete_reasons(&report.status);
            if !compat_incomplete
                .iter()
                .any(|r| r == "concurrent_write_churn")
            {
                compat_incomplete.push("concurrent_write_churn".to_owned());
            }
            return Ok(BoundOpen::Opened(
                Box::new(OpenedWorld {
                    engine,
                    world_path: world_path.to_path_buf(),
                    world_sig: None,
                    is_fresh: false,
                    include_std,
                    proc_macros,
                    active_cargo_cfg: eff_cfg.cargo_cfg.clone(),
                    compat_incomplete,
                    repair_manifest: manifest_opt.map(Path::to_path_buf),
                    repair_shards_dir: shards_dir.to_path_buf(),
                    explicit_cache: explicit_cache.map(Path::to_path_buf),
                }),
                report,
            ));
        }
    }
    unreachable!("MAX_BIND_RETRIES >= 1")
}

/// Resolve `(world_path, manifest_opt)` cleanly without ever cross-clobbering CWD's index when
/// `--manifest-path` / `--manifest` points to a different workspace.
fn resolve_world_and_manifest(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    hint_file: Option<&Path>,
) -> Option<(PathBuf, Option<PathBuf>)> {
    if let Some(p) = explicit_world {
        let manifest_opt =
            resolve_workspace_manifest_opt(explicit_manifest, hint_file, None, Some(p));
        return Some((p.to_path_buf(), manifest_opt));
    }
    if let Some(m) = explicit_manifest {
        let manifest_opt = resolve_workspace_manifest_opt(Some(m), None, None, None);
        let ws_dir = if let Some(ref resolved) = manifest_opt {
            resolved
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else if m.is_dir() {
            m.to_path_buf()
        } else {
            m.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        };
        return Some((default_world_path(&ws_dir), manifest_opt));
    }
    let existing_world = find_world_path(None, hint_file).ok();
    let manifest_opt =
        resolve_workspace_manifest_opt(None, hint_file, existing_world.as_deref(), None);
    if let Some(existing) = existing_world {
        Some((existing, manifest_opt))
    } else if let Some(ref m) = manifest_opt {
        Some((
            default_world_path(m.parent().unwrap_or_else(|| Path::new("."))),
            manifest_opt,
        ))
    } else {
        None
    }
}

fn open_engine_with_freshness_full(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    hint_file: Option<&Path>,
    fresh_mode: FreshMode,
    format: OutputFormat,
    max_bytes: usize,
) -> Result<OpenedWorld, CliErr> {
    // 1. Determine workspace manifest + version-isolated `world.ridx` path uniformly with `rsym-lsp`.
    let Some((world_path, manifest_opt)) =
        resolve_world_and_manifest(explicit_world, explicit_manifest, hint_file)
    else {
        return Err(CliErr::io(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "no `.rsym/{}/world.ridx` or `Cargo.toml` found in current or parent directories",
                compat_dir_name()
            ),
        )));
    };
    let ws_root_opt = manifest_opt
        .as_deref()
        .and_then(|m| m.parent().filter(|p| !p.as_os_str().is_empty()));
    let shards_dir = explicit_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(default_global_shards_dir);
    let eff_cfg = resolve_query_effective_config(&world_path, manifest_opt.as_deref());

    match fresh_mode {
        FreshMode::Allow => match open_world_bound_once(
            &world_path,
            manifest_opt.as_deref(),
            ws_root_opt,
            &eff_cfg,
            &shards_dir,
            explicit_cache,
        )? {
            BoundOpen::Opened(opened, _) => Ok(*opened),
            BoundOpen::Unreadable(report) => Err(format_compat_error(
                &world_path,
                &report,
                fresh_mode,
                format,
                max_bytes,
            )),
        },
        FreshMode::Check => match open_world_bound_once(
            &world_path,
            manifest_opt.as_deref(),
            ws_root_opt,
            &eff_cfg,
            &shards_dir,
            explicit_cache,
        )? {
            BoundOpen::Opened(opened, _) if opened.is_fresh => Ok(*opened),
            BoundOpen::Opened(_, report) | BoundOpen::Unreadable(report) => Err(
                format_compat_error(&world_path, &report, fresh_mode, format, max_bytes),
            ),
        },
        FreshMode::Auto => {
            let world_exists = world_path.exists() && resolve_world_data_path(&world_path).exists();
            let mut fallback_report: Option<IndexCompatibilityReport> = None;
            let mut refresh_include_std = eff_cfg.include_std;

            if world_exists {
                match open_world_bound_once(
                    &world_path,
                    manifest_opt.as_deref(),
                    ws_root_opt,
                    &eff_cfg,
                    &shards_dir,
                    explicit_cache,
                ) {
                    Ok(BoundOpen::Opened(opened, _)) if opened.is_fresh => return Ok(*opened),
                    Ok(BoundOpen::Opened(opened, report)) => {
                        refresh_include_std = opened.include_std;
                        drop(opened);
                        fallback_report = Some(report);
                    }
                    Ok(BoundOpen::Unreadable(report)) => {
                        if eff_cfg.source == ConfigIntentSource::Default
                            && let Some(inc) = report.include_std
                        {
                            refresh_include_std = inc;
                        }
                        fallback_report = Some(report);
                    }
                    Err(_) => {}
                }
            }

            if let Some(ref manifest) = manifest_opt {
                let opts = IndexOptions {
                    manifest_path: manifest.clone(),
                    world_path: world_path.clone(),
                    shards_dir: shards_dir.clone(),
                    include_std: refresh_include_std,
                    threads: 0,
                    allow_proc_macros: false,
                    cargo_cfg: eff_cfg.cargo_cfg.clone(),
                };
                match refresh_workspace_isolated_offline(&opts) {
                    Ok(_) => {
                        let refreshed_eff =
                            resolve_query_effective_config(&world_path, manifest_opt.as_deref());
                        match open_world_bound_once(
                            &world_path,
                            manifest_opt.as_deref(),
                            ws_root_opt,
                            &refreshed_eff,
                            &shards_dir,
                            explicit_cache,
                        )? {
                            BoundOpen::Opened(opened, _) => return Ok(*opened),
                            BoundOpen::Unreadable(report) => {
                                return Err(format_compat_error(
                                    &world_path,
                                    &report,
                                    fresh_mode,
                                    format,
                                    max_bytes,
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        // Never silently crash if an older readable snapshot exists on disk; open it
                        // honestly with `fresh: false` (and any missing_shard/compat reasons).
                        if world_path.is_file()
                            && let Ok(BoundOpen::Opened(mut opened, _)) = open_world_bound_once(
                                &world_path,
                                manifest_opt.as_deref(),
                                ws_root_opt,
                                &eff_cfg,
                                &shards_dir,
                                explicit_cache,
                            )
                        {
                            opened.is_fresh = false;
                            return Ok(*opened);
                        }
                        if let Some(ref report) = fallback_report
                            && matches!(
                                report.status,
                                IndexCompatibility::Incompatible(
                                    IncompatibleReason::BinaryFormatMismatch { .. }
                                )
                            )
                        {
                            return Err(format_compat_error(
                                &world_path,
                                report,
                                FreshMode::Allow,
                                format,
                                max_bytes,
                            ));
                        }
                        return Err(CliErr::io(e));
                    }
                }
            }

            // No verified workspace manifest available (e.g. missing `Cargo.toml` or foreign custom
            // `--world`): NEVER rebuild against an unrelated CWD; allow reading an existing
            // compatible snapshot honestly marked `fresh = false`!
            match open_world_bound_once(
                &world_path,
                None,
                None,
                &eff_cfg,
                &shards_dir,
                explicit_cache,
            )? {
                BoundOpen::Opened(mut opened, _) => {
                    opened.is_fresh = false;
                    if !opened
                        .compat_incomplete
                        .iter()
                        .any(|s| s == "missing_manifest")
                    {
                        opened.compat_incomplete.push("missing_manifest".to_owned());
                    }
                    Ok(*opened)
                }
                BoundOpen::Unreadable(report) => Err(format_compat_error(
                    &world_path,
                    &report,
                    FreshMode::Allow,
                    format,
                    max_bytes,
                )),
            }
        }
    }
}

/// Run a query closure against `opened.engine`, detecting lazy `mmap` shard failures
/// (`missing_shard_count() > 0`). Under `--fresh auto` (with verified workspace identity),
/// repairs and retries ONCE; under `--fresh check`, returns `EXIT_STALE_SNAPSHOT` (`missing_shard`);
/// under `--fresh allow` (or failed repair), marks `opened.is_fresh = false` and appends
/// `"missing_shard"` to `opened.compat_incomplete`.
fn run_query_with_shard_repair<T, F>(
    opened: &mut OpenedWorld,
    fresh_mode: FreshMode,
    format: OutputFormat,
    max_bytes: usize,
    mut f: F,
) -> Result<T, CliErr>
where
    F: FnMut(&NavEngine) -> Result<T, CliErr>,
{
    opened.engine.reset_missing_shard_count();
    let res = f(&opened.engine)?;
    if opened.engine.missing_shard_count() > 0 {
        if fresh_mode == FreshMode::Check {
            let snap = opened.engine.snapshot_id();
            let detail = missing_shard_detail(&opened.engine);
            let msg = format!(
                "index incomplete at {} (missing_shard: {detail}) (--fresh=check)",
                opened.world_path.display()
            );
            let js = (format == OutputFormat::Agent).then(|| {
                build_stale_json_with_reason(&snap, &snap, &msg, "missing_shard", max_bytes)
            });
            return Err(CliErr::stale(msg, js));
        }
        if fresh_mode == FreshMode::Auto && opened.try_repair_once() {
            opened.engine.reset_missing_shard_count();
            let retry_res = f(&opened.engine)?;
            if opened.engine.missing_shard_count() > 0 {
                opened.mark_missing_shard();
            }
            return Ok(retry_res);
        }
        opened.mark_missing_shard();
    }
    Ok(res)
}

fn refresh_workspace_isolated_offline(opts: &IndexOptions) -> io::Result<()> {
    let Ok(exe) = std::env::current_exe() else {
        refresh_workspace_incremental_offline(opts)?;
        return Ok(());
    };
    let mut cmd = Command::new(exe);
    cmd.arg("--manifest-path")
        .arg(&opts.manifest_path)
        .arg("--world")
        .arg(&opts.world_path)
        .arg("--cache-dir")
        .arg(&opts.shards_dir)
        .arg("index")
        .arg("--offline-refresh");
    if !opts.include_std {
        cmd.arg("--no-std");
    }
    if opts.threads > 0 {
        cmd.arg("--threads").arg(opts.threads.to_string());
    }
    if opts.allow_proc_macros {
        cmd.arg("--proc-macros");
    }
    if let Some(ref target) = opts.cargo_cfg.target {
        cmd.arg("--target").arg(target);
    }
    if !opts.cargo_cfg.features.is_empty() {
        cmd.arg("--features").arg(opts.cargo_cfg.features.join(","));
    }
    if opts.cargo_cfg.no_default_features {
        cmd.arg("--no-default-features");
    }
    if opts.cargo_cfg.all_features {
        cmd.arg("--all-features");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    match cmd.output() {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            Err(io::Error::other(if msg.is_empty() {
                format!("rsym index --offline-refresh exited with {}", out.status)
            } else {
                msg
            }))
        }
        Err(_) => {
            refresh_workspace_incremental_offline(opts)?;
            Ok(())
        }
    }
}

#[cold]
fn run(cli: Cli, format: OutputFormat) -> Result<u8, CliErr> {
    let t0 = Instant::now();
    let fresh_mode = resolve_fresh_mode(cli.fresh);
    let max_bytes = cli.max_bytes;
    if format == OutputFormat::Agent
        && let Err(msg) = validate_max_bytes(max_bytes)
    {
        return Err(CliErr::usage(msg));
    }
    let show_stats = cli.stats;
    let cache_dir = resolve_cache_dir_opt(cli.cache_dir);
    let rt = CliRuntime {
        format,
        fresh_mode,
        max_bytes,
        show_stats,
        explicit_world: cli.world.as_deref(),
        explicit_manifest: cli.manifest_path.as_deref(),
        explicit_cache: cache_dir.as_deref(),
        t0,
    };

    let Some(command) = cli.command else {
        return Err(CliErr::usage("a subcommand is required"));
    };

    match command {
        Commands::Index {
            subcommand: Some(IndexSubcommand::Status),
            ..
        } => run_index_status(
            cli.world.as_deref(),
            cli.manifest_path.as_deref(),
            cache_dir.as_deref(),
            format,
            max_bytes,
            t0,
        ),

        Commands::Index {
            subcommand: None,
            force,
            no_std,
            trust_workspace,
            proc_macros,
            threads,
            target,
            features,
            no_default_features,
            all_features,
            offline_refresh,
        } => {
            let manifest = resolve_workspace_manifest(cli.manifest_path.clone())?;
            let ws_hint = manifest.parent().unwrap_or_else(|| Path::new("."));
            let world_path = cli
                .world
                .clone()
                .unwrap_or_else(|| default_world_path(ws_hint));
            let shards_dir = cache_dir.clone().unwrap_or_else(default_global_shards_dir);

            let has_explicit_cargo =
                target.is_some() || !features.is_empty() || no_default_features || all_features;
            let explicit_cfg = CargoConfig {
                target,
                features,
                no_default_features,
                all_features,
            }
            .normalized();

            if offline_refresh {
                let opts = IndexOptions {
                    manifest_path: manifest,
                    world_path: world_path.clone(),
                    shards_dir: shards_dir.clone(),
                    include_std: !no_std,
                    threads,
                    allow_proc_macros: trust_workspace || proc_macros,
                    cargo_cfg: explicit_cfg,
                };
                refresh_workspace_incremental_offline(&opts)?;
                return Ok(EXIT_OK);
            }

            let rsym_root = rsym_root_dir_for(&world_path);
            let legacy_hint = legacy_plan_hint_for(&world_path);
            let (cargo_cfg, include_std, config_source) = if has_explicit_cargo || no_std {
                let eff = resolve_effective_index_config(
                    ws_hint,
                    &rsym_root,
                    has_explicit_cargo.then_some(&explicit_cfg),
                    Some(!no_std),
                    legacy_hint.as_deref(),
                );
                (
                    eff.cargo_cfg,
                    eff.include_std,
                    ConfigIntentSource::ExplicitCli,
                )
            } else {
                let eff = resolve_effective_index_config(
                    ws_hint,
                    &rsym_root,
                    None,
                    None,
                    legacy_hint.as_deref(),
                );
                // Explicit `rsym index` without `--no-std` enables `std` cleanly so users are
                // never permanently trapped in `--no-std`, while inheriting explicit Cargo
                // features/target and honoring live `.rsym.toml` edits.
                let src = if eff.source == ConfigIntentSource::ExplicitCli
                    && eff.cargo_cfg.is_default()
                {
                    if ws_hint.join(".rsym.toml").is_file() {
                        ConfigIntentSource::ConfigFile
                    } else {
                        ConfigIntentSource::Default
                    }
                } else {
                    eff.source
                };
                (eff.cargo_cfg, true, src)
            };

            let opts = IndexOptions {
                manifest_path: manifest,
                world_path: world_path.clone(),
                shards_dir: shards_dir.clone(),
                include_std,
                threads,
                allow_proc_macros: trust_workspace || proc_macros,
                cargo_cfg,
            };
            let report = if force {
                index_workspace_with_config_source(&opts, config_source)?
            } else {
                refresh_workspace_incremental_with_config_source(&opts, config_source)?
            };
            emit_index_report(&report, &world_path, &shards_dir, format, max_bytes);
            if opts.include_std && report.sysroot_crates == 0 {
                eprintln!("{MISSING_RUST_SRC_WARNING}");
            }
            if !opts.cargo_cfg.all_features
                && opts.cargo_cfg.features.is_empty()
                && let Ok(eng) = NavEngine::open(&world_path)
            {
                let (inactive, total) = eng.count_cfg_inactive_workspace_files();
                if inactive >= 3 && inactive * 5 >= total {
                    eprintln!(
                        "hint: {inactive}/{total} workspace files are inactive under current Cargo features; pass `--all-features`, `--features auto`, or configure `[cargo]` in `.rsym.toml`"
                    );
                }
            }
            Ok(EXIT_OK)
        }

        Commands::Cache { subcommand } => match subcommand {
            CacheSubcommand::Info => run_cache_info_cmd(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                format,
                max_bytes,
                t0,
            ),
            CacheSubcommand::Gc {
                dry_run,
                global,
                max_mb,
                older_than,
                min_age_secs,
            } => run_cache_gc_cmd(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                GcOptions {
                    dry_run,
                    include_global: global,
                    max_bytes: max_mb.map(|mb| mb.saturating_mul(1024 * 1024)),
                    max_age_secs: older_than.map(|days| days.saturating_mul(86_400)),
                    min_age_secs,
                },
                format,
                max_bytes,
                t0,
            ),
        },

        Commands::Doctor => run_doctor_cmd(
            cli.world.as_deref(),
            cli.manifest_path.as_deref(),
            cache_dir.as_deref(),
            format,
            max_bytes,
            t0,
        ),

        Commands::Bugreport { redact, output } => run_bugreport_cmd(
            cli.world.as_deref(),
            cli.manifest_path.as_deref(),
            cache_dir.as_deref(),
            redact,
            output.as_deref(),
            format,
            max_bytes,
            t0,
        ),

        Commands::Symbols {
            query,
            workspace_only,
            limit,
        } => {
            let eff_limit = limit.unwrap_or(if format == OutputFormat::Agent {
                20
            } else {
                50
            });
            let mut opened = open_engine_with_freshness_full(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            let (hits, was_limited) =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    Ok(exec_symbols(eng, &query, workspace_only, eff_limit))
                })?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let snap = opened.engine.snapshot_id();
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: opened.is_fresh,
                        ws_root: opened.engine.workspace_root(),
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                        req_id: None,
                        extra_incomplete: &opened.compat_incomplete,
                    };
                    println!("{}", build_symbols_agent_json(&ctx, &hits, was_limited));
                    Ok(if hits.is_empty() {
                        EXIT_AMBIGUOUS_OR_UNRESOLVED
                    } else {
                        EXIT_OK
                    })
                }
                OutputFormat::Json => {
                    print_json(elapsed_ms, &hits);
                    Ok(EXIT_OK)
                }
                OutputFormat::Text => {
                    if hits.is_empty() {
                        println!("No symbols matching `{query}` ({elapsed_ms:.2} ms)");
                    } else {
                        let snap = opened.engine.snapshot_id();
                        for h in &hits {
                            println!(
                                "{}  {}:{}:{}  [{} {}] {}",
                                make_handle(&snap, h.crate_id, h.local_def),
                                h.location.file,
                                h.location.line,
                                h.location.col,
                                h.crate_name,
                                h.kind,
                                if h.signature.is_empty() {
                                    &h.name
                                } else {
                                    &h.signature
                                }
                            );
                        }
                        let msnap = mem::snapshot();
                        eprintln!(
                            "({} symbol(s) in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
                            hits.len(),
                            msnap.rss_mb(),
                            msnap.phys_mb()
                        );
                    }
                    Ok(EXIT_OK)
                }
            }
        }

        Commands::Def { target, docs } => run_def_or_hover(rt, &target, docs, false),

        Commands::Hover { target } => run_def_or_hover(rt, &target, true, true),

        Commands::Refs {
            target,
            kind,
            limit,
            explain,
        } => {
            validate_refs_kind(kind.as_deref()).map_err(CliErr::usage)?;
            let (spec, mut opened) = rt.open_target(&target)?;
            let eff_limit = rt.default_limit(limit);
            let include_snippets = format != OutputFormat::Agent;

            let outcome =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    Ok(exec_refs(
                        eng,
                        &spec,
                        kind.as_deref(),
                        eff_limit,
                        include_snippets,
                        explain,
                    )?)
                })?;

            let snap = opened.engine.snapshot_id();
            let ws_root = opened.engine.workspace_root().to_owned();
            let report = match outcome {
                RefsQueryOutcome::Report(r) => r,
                RefsQueryOutcome::NonUnique(other) => {
                    return emit_non_unique_target(
                        other,
                        rt.emit_ctx(&snap, opened.is_fresh, &ws_root, &opened.compat_incomplete),
                    );
                }
            };

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let res_str = if report.target.is_some() {
                        "unique"
                    } else if report.confidence == Some(ResolutionConfidence::Ambiguous) {
                        "ambiguous"
                    } else {
                        "unresolved"
                    };
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: opened.is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                        req_id: None,
                        extra_incomplete: &opened.compat_incomplete,
                    };
                    println!(
                        "{}",
                        build_refs_agent_json_opts(
                            &ctx,
                            res_str,
                            &report,
                            &report.hits,
                            kind.is_some(),
                            explain,
                        )
                    );
                    Ok(if report.target.is_none() {
                        EXIT_AMBIGUOUS_OR_UNRESOLVED
                    } else {
                        EXIT_OK
                    })
                }
                OutputFormat::Json => {
                    if explain {
                        let merged_inc =
                            merge_incomplete(&report.incomplete, &opened.compat_incomplete);
                        let res_str = if report.target.is_some() {
                            "unique"
                        } else if report.confidence == Some(ResolutionConfidence::Ambiguous) {
                            "ambiguous"
                        } else {
                            "unresolved"
                        };
                        let blockers = compute_refs_audit_blockers(
                            res_str,
                            opened.is_fresh,
                            report.truncated,
                            kind.is_some(),
                            report.hits.len(),
                            &merged_inc,
                            report.evidence.as_ref(),
                        );
                        let mut data_val =
                            serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
                        if let serde_json::Value::Object(ref mut m) = data_val {
                            m.insert("fresh".to_owned(), json!(opened.is_fresh));
                            m.insert(
                                "safe_to_assume_unused".to_owned(),
                                json!(blockers.is_empty()),
                            );
                            if !blockers.is_empty() {
                                m.insert("audit_blockers".to_owned(), json!(blockers));
                            }
                            if report
                                .target
                                .as_ref()
                                .is_some_and(|t| t.visibility == "pub")
                            {
                                m.insert("public_visibility".to_owned(), json!(true));
                            }
                        }
                        print_json(elapsed_ms, &data_val);
                    } else {
                        print_json(elapsed_ms, &report);
                    }
                    Ok(EXIT_OK)
                }
                OutputFormat::Text => {
                    if let Some(t) = &report.target {
                        println!(
                            "References to {}::{} ({} {}):",
                            t.module_path, t.name, t.crate_name, t.kind
                        );
                    }
                    for h in &report.hits {
                        let fn_ctx = if h.enclosing_fn.is_empty() {
                            String::new()
                        } else {
                            format!(" (in fn {})", h.enclosing_fn)
                        };
                        println!(
                            "  {}:{}:{} [{}]{}  {}",
                            h.file, h.line, h.col, h.context, fn_ctx, h.snippet
                        );
                    }
                    if explain {
                        let merged_inc =
                            merge_incomplete(&report.incomplete, &opened.compat_incomplete);
                        let res_str = if report.target.is_some() {
                            "unique"
                        } else {
                            "unresolved"
                        };
                        let blockers = compute_refs_audit_blockers(
                            res_str,
                            opened.is_fresh,
                            report.truncated,
                            kind.is_some(),
                            report.hits.len(),
                            &merged_inc,
                            report.evidence.as_ref(),
                        );
                        if let Some(ref ev) = report.evidence {
                            println!(
                                "Audit coverage: postings={} -> context={} -> reachable={} -> checked={} | verified={} rejected={} unverified={} skipped={}",
                                ev.postings_seen,
                                ev.context_candidates,
                                ev.reachable_candidates,
                                ev.bodies_checked,
                                ev.verified_hits,
                                ev.rejected_mismatches,
                                ev.unresolved_sites,
                                ev.skipped_candidates,
                            );
                            for s in &ev.unverified_sites {
                                let fn_ctx = if s.enclosing_fn.is_empty() {
                                    String::new()
                                } else {
                                    format!(" (in fn {})", s.enclosing_fn)
                                };
                                println!(
                                    "  unverified: {}:{}:{} [{}]{}",
                                    s.file, s.line, s.col, s.reason, fn_ctx
                                );
                            }
                        }
                        let pub_note = if report
                            .target
                            .as_ref()
                            .is_some_and(|t| t.visibility == "pub")
                        {
                            " [public_visibility=true; workspace scope only]"
                        } else {
                            ""
                        };
                        println!(
                            "Audit verdict: safe_to_assume_unused={}{}{}",
                            blockers.is_empty(),
                            if blockers.is_empty() {
                                String::new()
                            } else {
                                format!(" (blockers: {})", blockers.join(", "))
                            },
                            pub_note
                        );
                    }
                    let msnap = mem::snapshot();
                    eprintln!(
                        "({} ref(s){} | pruned_candidates={}, fns_parsed={} | {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
                        report.hits.len(),
                        if report.truncated { " (truncated)" } else { "" },
                        report.candidates_pruned,
                        report.fns_parsed,
                        msnap.rss_mb(),
                        msnap.phys_mb()
                    );
                    Ok(EXIT_OK)
                }
            }
        }

        Commands::Impls {
            target,
            for_trait,
            for_type,
            blanket,
            all_crates,
            limit,
        } => {
            let (spec, mut opened) = rt.open_target(&target)?;
            let filter = if for_trait {
                ImplFilter::ForTrait
            } else if for_type {
                ImplFilter::ForType
            } else {
                ImplFilter::All
            };
            let eff_limit = rt.default_limit(limit);
            let include_blanket = blanket || format != OutputFormat::Agent;

            let outcome =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    let ws_r = eng.workspace_root().to_owned();
                    Ok(exec_impls(
                        eng,
                        &spec,
                        filter,
                        include_blanket,
                        all_crates,
                        eff_limit,
                        format,
                        &ws_r,
                    )?)
                })?;

            let snap = opened.engine.snapshot_id();
            let ws_root = opened.engine.workspace_root().to_owned();
            let (resolved_target, impls, res_str, target_conf, was_limited, ext_omitted) =
                match outcome {
                    ImplsQueryOutcome::Resolved {
                        target: t,
                        impls: list,
                        resolution: r,
                        confidence: c,
                        was_limited: wl,
                        ext_omitted: eo,
                    } => (t, list, r, c, wl, eo),
                    ImplsQueryOutcome::NonUnique(other) => {
                        return emit_non_unique_target(
                            other,
                            rt.emit_ctx(
                                &snap,
                                opened.is_fresh,
                                &ws_root,
                                &opened.compat_incomplete,
                            ),
                        );
                    }
                };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: opened.is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                        req_id: None,
                        extra_incomplete: &opened.compat_incomplete,
                    };
                    println!(
                        "{}",
                        build_impls_agent_json(
                            &ctx,
                            res_str,
                            target_conf,
                            resolved_target.as_ref(),
                            filter,
                            &impls,
                            was_limited,
                            ext_omitted,
                        )
                    );
                    Ok(EXIT_OK)
                }
                OutputFormat::Json => {
                    print_json(elapsed_ms, &impls);
                    Ok(EXIT_OK)
                }
                OutputFormat::Text => {
                    if impls.is_empty() {
                        println!("No impls found for `{target}` ({elapsed_ms:.2} ms)");
                    } else {
                        for imp in &impls {
                            let tag = if imp.is_inherent { "inherent" } else { "trait" };
                            println!(
                                "{}:{}:{}  [{} {}] {}",
                                imp.location.file,
                                imp.location.line,
                                imp.location.col,
                                imp.crate_name,
                                tag,
                                imp.signature
                            );
                        }
                        let msnap = mem::snapshot();
                        eprintln!(
                            "({} impl(s) in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
                            impls.len(),
                            msnap.rss_mb(),
                            msnap.phys_mb()
                        );
                    }
                    Ok(EXIT_OK)
                }
            }
        }

        Commands::Calls {
            direction,
            target,
            limit,
        } => {
            let (spec, mut opened) = rt.open_target(&target)?;
            let eff_limit = rt.default_limit(limit);
            let dir = match direction {
                CallDirection::In => CallDir::In,
                CallDirection::Out => CallDir::Out,
            };

            let outcome =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    Ok(exec_calls(eng, dir, &spec, eff_limit)?)
                })?;

            let snap = opened.engine.snapshot_id();
            let ws_root = opened.engine.workspace_root().to_owned();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match outcome {
                CallsQueryOutcome::NonUnique(other) => {
                    return emit_non_unique_target(
                        other,
                        rt.emit_ctx(&snap, opened.is_fresh, &ws_root, &opened.compat_incomplete),
                    );
                }
                CallsQueryOutcome::In {
                    target_def,
                    target_conf,
                    report,
                } => match format {
                    OutputFormat::Agent => {
                        let ctx = AgentCtx {
                            snap: &snap,
                            fresh: opened.is_fresh,
                            ws_root: &ws_root,
                            max_bytes,
                            stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                            req_id: None,
                            extra_incomplete: &opened.compat_incomplete,
                        };
                        println!(
                            "{}",
                            build_calls_in_agent_json(
                                &ctx,
                                target_conf,
                                &target_def,
                                &report.calls,
                                report.truncated,
                                &report.incomplete,
                            )
                        );
                    }
                    OutputFormat::Json => print_json(elapsed_ms, &report.calls),
                    OutputFormat::Text => {
                        println!("Incoming callers of {}:", def_full_path(&target_def));
                        for c in &report.calls {
                            println!(
                                "  {}  {}:{}:{}  ({})",
                                display_handle_or_local(
                                    &snap,
                                    c.caller.crate_id,
                                    c.caller.local_def
                                ),
                                rel_path(&ws_root, &c.caller.location.file),
                                c.caller.location.line,
                                c.caller.location.col,
                                def_full_path(&c.caller),
                            );
                        }
                    }
                },
                CallsQueryOutcome::Out {
                    target_def,
                    target_conf,
                    report,
                    was_limited,
                } => match format {
                    OutputFormat::Agent => {
                        let ctx = AgentCtx {
                            snap: &snap,
                            fresh: opened.is_fresh,
                            ws_root: &ws_root,
                            max_bytes,
                            stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                            req_id: None,
                            extra_incomplete: &opened.compat_incomplete,
                        };
                        println!(
                            "{}",
                            build_calls_out_agent_json(
                                &ctx,
                                target_conf,
                                &target_def,
                                &report.calls,
                                was_limited,
                                &report.incomplete,
                                report.unresolved_count,
                            )
                        );
                    }
                    OutputFormat::Json => print_json(elapsed_ms, &report.calls),
                    OutputFormat::Text => {
                        println!("Outgoing callees of {}:", def_full_path(&target_def));
                        for c in &report.calls {
                            println!(
                                "  {}  {}:{}:{}  ({})",
                                display_handle_or_local(
                                    &snap,
                                    c.callee.crate_id,
                                    c.callee.local_def
                                ),
                                rel_path(&ws_root, &c.callee.location.file),
                                c.callee.location.line,
                                c.callee.location.col,
                                def_full_path(&c.callee),
                            );
                        }
                    }
                },
            }
            Ok(EXIT_OK)
        }

        Commands::Impact {
            target,
            diff,
            changed_files,
            between,
            crate_name,
            pub_only,
            depth,
            limit,
            max_ms,
            max_candidates,
        } => {
            let eff_limit = rt.default_limit(limit);
            let budget = ImpactBudget {
                max_ms,
                max_candidates,
            };

            if between.len() == 2 {
                let resolve_world_arg = |p: &Path| -> PathBuf {
                    if p.is_dir() {
                        let compat = p.join(".rsym").join(compat_dir_name()).join("world.ridx");
                        if compat.is_file() {
                            return compat;
                        }
                        let legacy = p.join(".rsym").join("world.ridx");
                        if legacy.is_file() {
                            return legacy;
                        }
                        compat
                    } else {
                        p.to_path_buf()
                    }
                };
                let open_between_side =
                    |side: &str, arg: &Path| -> Result<(NavEngine, bool, Vec<String>), CliErr> {
                        let world_path = resolve_world_arg(arg);
                        const MAX_BIND_RETRIES: usize = 3;
                        for attempt in 0..MAX_BIND_RETRIES {
                            let sig_before = world_file_sig(&world_path);
                            let eng = match NavEngine::open_with_shards_dir(
                                &world_path,
                                cache_dir.as_deref(),
                            ) {
                                Ok(e) => e,
                                Err(e)
                                    if attempt + 1 < MAX_BIND_RETRIES
                                        && e.kind() != io::ErrorKind::NotFound =>
                                {
                                    continue;
                                }
                                Err(e) => {
                                    return Err(if e.kind() == io::ErrorKind::NotFound {
                                        CliErr::io(io::Error::new(
                                            io::ErrorKind::NotFound,
                                            format!(
                                                "{side} index not found at {}; run 'rsym index' first",
                                                world_path.display()
                                            ),
                                        ))
                                    } else {
                                        CliErr::io(e)
                                    });
                                }
                            };
                            let ws_root_path = PathBuf::from(eng.workspace_root());
                            let manifest_opt = if ws_root_path.join("Cargo.toml").is_file() {
                                Some(ws_root_path.join("Cargo.toml"))
                            } else if ws_root_path.join("rust-project.json").is_file() {
                                Some(ws_root_path.join("rust-project.json"))
                            } else {
                                None
                            };
                            let ws_root_opt = if ws_root_path.as_os_str().is_empty() {
                                None
                            } else {
                                Some(ws_root_path.as_path())
                            };
                            let report = check_index_compatibility_with_shards_dir(
                                &world_path,
                                manifest_opt.as_deref(),
                                ws_root_opt,
                                None,
                                false,
                                None,
                                false,
                                cache_dir.as_deref(),
                            );
                            let sig_after = world_file_sig(&world_path);
                            let bound_ok = sig_before.is_some()
                                && sig_before == sig_after
                                && sig_before.is_some_and(|s| eng.world().byte_len() as u64 == s.0);
                            if (!bound_ok
                                || matches!(
                                    report.status,
                                    IndexCompatibility::Unverifiable(
                                        UnverifiableReason::ConcurrentWriteChurn
                                    )
                                ))
                                && attempt + 1 < MAX_BIND_RETRIES
                            {
                                continue;
                            }
                            let is_fresh = bound_ok && report.status.is_fresh();
                            let reason_code = if !bound_ok {
                                "concurrent_write_churn"
                            } else {
                                report.status.reason_code()
                            };
                            let reason_detail = if !bound_ok {
                                "world.ridx changed concurrently during open".to_owned()
                            } else {
                                report.reason_detail.clone()
                            };
                            if !is_fresh && fresh_mode == FreshMode::Check {
                                let snap = eng.snapshot_id();
                                let detail = format!(
                                    "{side} index stale at {} ({reason_code}: {reason_detail}) (--fresh=check)",
                                    world_path.display()
                                );
                                let agent_json = if format == OutputFormat::Agent {
                                    Some(build_stale_json_with_reason(
                                        &snap,
                                        &snap,
                                        &detail,
                                        reason_code,
                                        max_bytes,
                                    ))
                                } else {
                                    None
                                };
                                return Err(CliErr::stale(detail, agent_json));
                            }
                            let mut extra = Vec::new();
                            if !is_fresh {
                                extra.push(format!("{side}_stale:{reason_code}"));
                                if !bound_ok {
                                    extra.push(format!("{side}:concurrent_write_churn"));
                                }
                                for r in compat_incomplete_reasons(&report.status) {
                                    extra.push(format!("{side}:{r}"));
                                }
                            }
                            return Ok((eng, is_fresh, extra));
                        }
                        unreachable!("MAX_BIND_RETRIES >= 1")
                    };

                let (base_eng, base_fresh, base_inc) = open_between_side("base", &between[0])?;
                let (head_eng, head_fresh, head_inc) = open_between_side("head", &between[1])?;
                let mut extra_incomplete = Vec::new();
                extra_incomplete.extend(base_inc);
                extra_incomplete.extend(head_inc);

                // If `base` and `head` point at the same workspace directory on disk with
                // different snapshots AND either side's live sources no longer match its stamp,
                // suppress source-dependent caller & rebind lookups on both sides. Even for
                // distinct workspace roots, suppress live-source enrichment per stale side so
                // stale byte offsets never read modified `.rs` files on disk.
                let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                let same_ws_root = canon(Path::new(base_eng.workspace_root()))
                    == canon(Path::new(head_eng.workspace_root()));
                let live_source_conflict = same_ws_root
                    && base_eng.snapshot_id() != head_eng.snapshot_id()
                    && (!base_fresh || !head_fresh);
                if live_source_conflict {
                    extra_incomplete.push("shared_workspace_root_live_source_conflict".to_owned());
                }

                let sdiff_opts = SemanticDiffOptions {
                    crate_filter: crate_name,
                    pub_only,
                    limit: eff_limit,
                    max_ms,
                    max_candidates,
                    skip_base_live_source: !base_fresh || live_source_conflict,
                    skip_head_live_source: !head_fresh || live_source_conflict,
                };
                let report = compute_semantic_diff(&base_eng, &head_eng, &sdiff_opts);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                match format {
                    OutputFormat::Agent => {
                        let st = opt_stats(t0, show_stats, Some(&head_eng));
                        println!(
                            "{}",
                            impact::build_semantic_diff_agent_json(
                                max_bytes,
                                st.as_ref(),
                                base_fresh,
                                head_fresh,
                                &extra_incomplete,
                                &report,
                            )
                        );
                    }
                    OutputFormat::Json => {
                        let mut data_val =
                            serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
                        if let serde_json::Value::Object(ref mut m) = data_val {
                            m.insert("base_fresh".to_owned(), json!(base_fresh));
                            m.insert("head_fresh".to_owned(), json!(head_fresh));
                            let merged = merge_incomplete(&report.incomplete, &extra_incomplete);
                            m.insert("incomplete".to_owned(), json!(merged));
                        }
                        print_json(elapsed_ms, &data_val);
                    }
                    OutputFormat::Text => impact::print_semantic_diff_text(
                        &report,
                        base_fresh,
                        head_fresh,
                        &extra_incomplete,
                        elapsed_ms,
                    ),
                }
                return Ok(EXIT_OK);
            }

            if diff.is_some() || !changed_files.is_empty() {
                let hint_file = changed_files.first().map(PathBuf::as_path);
                let mut opened = open_engine_with_freshness_full(
                    cli.world.as_deref(),
                    cli.manifest_path.as_deref(),
                    cache_dir.as_deref(),
                    hint_file,
                    fresh_mode,
                    format,
                    max_bytes,
                )?;
                let ws_root_for_paths = opened.engine.workspace_root().to_owned();
                let source = if let Some(rev) = diff {
                    DiffImpactSource::GitDiff { rev }
                } else {
                    let resolved: Vec<PathBuf> = changed_files
                        .into_iter()
                        .map(|p| normalize_rel_to_ws(p, &ws_root_for_paths))
                        .collect();
                    DiffImpactSource::ChangedFiles(resolved)
                };
                let report = run_query_with_shard_repair(
                    &mut opened,
                    fresh_mode,
                    format,
                    max_bytes,
                    |eng| {
                        compute_diff_impact(eng, &source, depth, eff_limit, budget).map_err(|e| {
                            if e.kind() == io::ErrorKind::InvalidInput {
                                CliErr::usage(e.to_string())
                            } else {
                                CliErr::io(e)
                            }
                        })
                    },
                )?;
                let snap = opened.engine.snapshot_id();
                let ws_root = opened.engine.workspace_root().to_owned();
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                match format {
                    OutputFormat::Agent => {
                        let ctx = AgentCtx {
                            snap: &snap,
                            fresh: opened.is_fresh,
                            ws_root: &ws_root,
                            max_bytes,
                            stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                            req_id: None,
                            extra_incomplete: &opened.compat_incomplete,
                        };
                        println!("{}", build_diff_impact_agent_json(&ctx, &report));
                    }
                    OutputFormat::Json => print_json(elapsed_ms, &report),
                    OutputFormat::Text => print_diff_impact_text(&report, elapsed_ms),
                }
                return Ok(EXIT_OK);
            }

            let Some(target) = target else {
                return Err(CliErr::usage(
                    "`impact` requires <target>, `--diff <rev>`, or `--changed-files <paths...>`",
                ));
            };
            let (spec, mut opened) = rt.open_target(&target)?;
            let outcome =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    Ok(exec_impact(eng, &spec, depth, eff_limit, budget)?)
                })?;

            let snap = opened.engine.snapshot_id();
            let ws_root = opened.engine.workspace_root().to_owned();
            let report = match outcome {
                ImpactQueryOutcome::Report(r) => r,
                ImpactQueryOutcome::NonUnique(other) => {
                    return emit_non_unique_target(
                        other,
                        rt.emit_ctx(&snap, opened.is_fresh, &ws_root, &opened.compat_incomplete),
                    );
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: opened.is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                        req_id: None,
                        extra_incomplete: &opened.compat_incomplete,
                    };
                    println!("{}", build_impact_agent_json(&ctx, &report));
                }
                OutputFormat::Json => print_json(elapsed_ms, &report),
                OutputFormat::Text => print_impact_text(&ws_root, &snap, &report, elapsed_ms),
            }
            Ok(EXIT_OK)
        }

        Commands::Batch => {
            validate_max_bytes(max_bytes).map_err(CliErr::usage)?;
            let mut opened = open_engine_with_freshness_full(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            run_batch(&mut opened, fresh_mode, max_bytes, show_stats)?;
            Ok(EXIT_OK)
        }

        Commands::Outline { target, pub_only } => {
            let target_path = PathBuf::from(&target);
            let is_file = target.ends_with(".rs") || target_path.is_file();
            let mut opened = open_engine_with_freshness_full(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                if is_file { Some(&target_path) } else { None },
                fresh_mode,
                format,
                max_bytes,
            )?;
            let (label, nodes) =
                run_query_with_shard_repair(&mut opened, fresh_mode, format, max_bytes, |eng| {
                    let ws_r = eng.workspace_root().to_owned();
                    let resolved = normalize_rel_to_ws(target_path.clone(), &ws_r);
                    Ok(exec_outline(eng, &target, &resolved, pub_only, &ws_r)?)
                })?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let snap = opened.engine.snapshot_id();
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: opened.is_fresh,
                        ws_root: opened.engine.workspace_root(),
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&opened.engine)),
                        req_id: None,
                        extra_incomplete: &opened.compat_incomplete,
                    };
                    println!("{}", build_outline_agent_json(&ctx, &label, &nodes));
                }
                OutputFormat::Json => print_json(elapsed_ms, &nodes),
                OutputFormat::Text => {
                    for n in &nodes {
                        print_outline_node(n, 0);
                    }
                    let msnap = mem::snapshot();
                    eprintln!(
                        "(outline in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
                        msnap.rss_mb(),
                        msnap.phys_mb()
                    );
                }
            }
            Ok(EXIT_OK)
        }

        Commands::Stats {
            crate_name,
            top,
            limit_files,
            samples,
        } => {
            let t_open = Instant::now();
            let mut opened = open_engine_with_freshness_full(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
            let world_path = opened.world_path.clone();
            let attach_world_cfg = |ow: &mut OpenedWorld| {
                if let Some(sig) = ow.world_sig
                    && let Some(vp) = read_verified_world_plan_for_sig(&ow.world_path, sig)
                    && let Some(ref raw) = vp.host_cfg_raw
                {
                    ow.engine.set_world_cfg_raw(raw, vp.ws_crate_features);
                }
            };
            attach_world_cfg(&mut opened);
            let run_stats_once = |ow: &OpenedWorld| {
                let opts = AnalysisStatsOptions {
                    crate_filter: crate_name.clone(),
                    top,
                    limit_files,
                    samples_per_reason: samples,
                    max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                    proc_macros_enabled: ow.proc_macros,
                };
                ow.engine.analysis_stats(&opts).map_err(|e| {
                    if e.kind() == io::ErrorKind::InvalidInput {
                        CliErr::usage(e.to_string())
                    } else {
                        CliErr::io(e)
                    }
                })
            };
            opened.engine.reset_missing_shard_count();
            let mut report = run_stats_once(&opened)?;
            if opened.engine.missing_shard_count() > 0 {
                if fresh_mode == FreshMode::Check {
                    let snap = opened.engine.snapshot_id();
                    let msg = format!(
                        "index incomplete at {} (missing_shard) (--fresh=check)",
                        opened.world_path.display()
                    );
                    let js = (format == OutputFormat::Agent).then(|| {
                        build_stale_json_with_reason(&snap, &snap, &msg, "missing_shard", max_bytes)
                    });
                    return Err(CliErr::stale(msg, js));
                }
                if fresh_mode == FreshMode::Auto && opened.try_repair_once() {
                    attach_world_cfg(&mut opened);
                    opened.engine.reset_missing_shard_count();
                    report = run_stats_once(&opened)?;
                    if opened.engine.missing_shard_count() > 0 {
                        opened.mark_missing_shard();
                    }
                } else {
                    opened.mark_missing_shard();
                }
            }
            let is_fresh = opened.is_fresh;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let mut root = serde_json::Map::new();
                    root.insert("v".to_owned(), json!(1));
                    root.insert("snapshot".to_owned(), json!(report.world.snapshot));
                    root.insert("fresh".to_owned(), json!(is_fresh));
                    if !opened.compat_incomplete.is_empty() {
                        root.insert("incomplete".to_owned(), json!(opened.compat_incomplete));
                    }
                    root.insert(
                        "data".to_owned(),
                        json!({
                            "world_bytes": report.world.world_bytes,
                            "crates": report.world.total_crates,
                            "ws_crates": report.world.ws_crates,
                            "ws_files": report.world.ws_files,
                            "ws_fns": report.world.ws_fns,
                            "global_impls": report.world.global_impls,
                            "scope": report.scope,
                            "types": {
                                "total": report.types.total,
                                "known": report.types.known,
                                "partially_unknown": report.types.partially_unknown,
                                "unknown": report.types.unknown,
                                "known_pct": report.types.known_pct,
                            },
                            "calls": {
                                "total": report.calls.total,
                                "resolved": report.calls.resolved,
                                "unresolved": report.calls.unresolved,
                                "resolved_pct": report.calls.resolved_pct,
                            },
                            "paths": {
                                "total": report.paths.total,
                                "resolved": report.paths.resolved,
                                "unresolved": report.paths.unresolved,
                                "resolved_pct": report.paths.resolved_pct,
                            },
                            "failures_total": report.failures_total,
                            "failures": report.failures.iter().take(10).map(|b| json!({
                                "reason": b.reason,
                                "count": b.count,
                                "pct": b.pct_of_failures,
                            })).collect::<Vec<_>>(),
                        }),
                    );
                    if show_stats {
                        root.insert("stats".to_owned(), json!(report.telemetry));
                    }
                    println!(
                        "{}",
                        enforce_max_bytes(serde_json::Value::Object(root), max_bytes)
                    );
                }
                OutputFormat::Json => print_json(elapsed_ms, &report),
                OutputFormat::Text => print_stats_text(&world_path, open_ms, &report),
            }
            Ok(EXIT_OK)
        }

        Commands::Lsp(opts) => {
            run_lsp_entrypoint(opts, cli.manifest_path, cli.world, cache_dir, false)
        }
    }
}

#[derive(Copy, Clone)]
struct CliRuntime<'a> {
    format: OutputFormat,
    fresh_mode: FreshMode,
    max_bytes: usize,
    show_stats: bool,
    explicit_world: Option<&'a Path>,
    explicit_manifest: Option<&'a Path>,
    explicit_cache: Option<&'a Path>,
    t0: Instant,
}

#[derive(Copy, Clone)]
struct EmitCtx<'a> {
    format: OutputFormat,
    snap: &'a str,
    is_fresh: bool,
    ws_root: &'a str,
    max_bytes: usize,
    extra_incomplete: &'a [String],
}

impl CliRuntime<'_> {
    fn open_target(&self, target: &str) -> Result<(TargetSpec, OpenedWorld), CliErr> {
        let spec = parse_target_spec(target).map_err(CliErr::usage)?;
        let hint_file = match &spec {
            TargetSpec::Position { file, .. } => Some(file.as_path()),
            _ => None,
        };
        let opened = open_engine_with_freshness_full(
            self.explicit_world,
            self.explicit_manifest,
            self.explicit_cache,
            hint_file,
            self.fresh_mode,
            self.format,
            self.max_bytes,
        )?;
        Ok((spec, opened))
    }

    fn default_limit(&self, limit: Option<usize>) -> usize {
        limit.unwrap_or(if self.format == OutputFormat::Agent {
            20
        } else {
            100
        })
    }

    fn emit_ctx<'a>(
        &self,
        snap: &'a str,
        is_fresh: bool,
        ws_root: &'a str,
        extra_incomplete: &'a [String],
    ) -> EmitCtx<'a> {
        EmitCtx {
            format: self.format,
            snap,
            is_fresh,
            ws_root,
            max_bytes: self.max_bytes,
            extra_incomplete,
        }
    }
}

fn run_def_or_hover(
    rt: CliRuntime<'_>,
    target: &str,
    include_docs: bool,
    legacy_hover_json: bool,
) -> Result<u8, CliErr> {
    let (spec, mut opened) = rt.open_target(target)?;

    // Legacy `rsym def <pos> --json` and `rsym hover <pos> --json` preserve exact schema!
    if rt.format == OutputFormat::Json
        && let TargetSpec::Position {
            ref file,
            line,
            col,
        } = spec
    {
        if legacy_hover_json {
            let info = run_query_with_shard_repair(
                &mut opened,
                rt.fresh_mode,
                rt.format,
                rt.max_bytes,
                |engine| Ok(engine.hover(file, line, col)?),
            )?;
            let elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            print_json(elapsed_ms, &info);
        } else {
            let defs = run_query_with_shard_repair(
                &mut opened,
                rt.fresh_mode,
                rt.format,
                rt.max_bytes,
                |engine| Ok(engine.goto_def(file, line, col)?),
            )?;
            let elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            print_json(elapsed_ms, &defs);
        }
        return Ok(EXIT_OK);
    }

    let outcome =
        run_query_with_shard_repair(&mut opened, rt.fresh_mode, rt.format, rt.max_bytes, |eng| {
            Ok(exec_def(eng, &spec, include_docs)?)
        })?;

    let snap = opened.engine.snapshot_id();
    let ws_root = opened.engine.workspace_root().to_owned();
    let emit = rt.emit_ctx(&snap, opened.is_fresh, &ws_root, &opened.compat_incomplete);
    match outcome {
        DefQueryOutcome::Found { resolution, info } => {
            let elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            Ok(emit_def_info(
                emit,
                resolution,
                &info,
                include_docs,
                rt.t0,
                elapsed_ms,
                rt.show_stats,
                Some(&opened.engine),
            ))
        }
        DefQueryOutcome::PositionNotFound { msg } => Ok(emit_unresolved(emit, &msg)),
        DefQueryOutcome::NonUnique(other) => emit_non_unique_target(other, emit),
    }
}

#[cold]
fn emit_non_unique_target(non_unique: ResolvedTarget, emit: EmitCtx<'_>) -> Result<u8, CliErr> {
    match non_unique {
        ResolvedTarget::StaleHandle { expected, actual } => {
            let js = (emit.format == OutputFormat::Agent).then(|| {
                build_stale_json(
                    &expected,
                    &actual,
                    "snapshot handle mismatch",
                    emit.max_bytes,
                )
            });
            Err(CliErr::stale(
                format!("stale handle: expected snapshot {expected}, current is {actual}"),
                js,
            ))
        }
        ResolvedTarget::Ambiguous {
            candidates: cands, ..
        } => Ok(emit_ambiguous(emit, &cands)),
        ResolvedTarget::Unresolved {
            reason,
            confidence,
            candidates,
            incomplete,
        } => Ok(emit_unresolved_detail(
            emit,
            &reason,
            confidence,
            &candidates,
            &incomplete,
        )),
        ResolvedTarget::Unique { .. } => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_def_info(
    emit: EmitCtx<'_>,
    resolution: &str,
    info: &rsym_resolve::HoverInfo,
    include_docs: bool,
    t0: Instant,
    elapsed_ms: f64,
    show_stats: bool,
    engine: Option<&NavEngine>,
) -> u8 {
    match emit.format {
        OutputFormat::Agent => {
            let ctx = AgentCtx {
                snap: emit.snap,
                fresh: emit.is_fresh,
                ws_root: emit.ws_root,
                max_bytes: emit.max_bytes,
                stats: opt_stats(t0, show_stats, engine),
                req_id: None,
                extra_incomplete: emit.extra_incomplete,
            };
            println!(
                "{}",
                build_def_agent_json(&ctx, resolution, info, include_docs)
            );
        }
        OutputFormat::Json => print_json(elapsed_ms, info),
        OutputFormat::Text => {
            println!(
                "{}  {}:{}:{}  [{} {}] {}",
                display_handle_or_local(emit.snap, info.def.crate_id, info.def.local_def),
                info.def.location.file,
                info.def.location.line,
                info.def.location.col,
                info.def.crate_name,
                info.def.kind,
                def_full_path(&info.def),
            );
            if let Some(c) = &info.container {
                println!("  in {c}");
            }
            if !info.def.signature.is_empty() {
                println!("  {}", info.def.signature);
            }
            if let Some(inst) = &info.instantiated_type {
                println!("  // instantiated: {inst}");
            }
            if include_docs && let Some(doc) = &info.doc {
                println!("\n{doc}");
            }
            let msnap = mem::snapshot();
            eprintln!(
                "(resolved in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
                msnap.rss_mb(),
                msnap.phys_mb()
            );
        }
    }
    EXIT_OK
}

fn emit_ambiguous(emit: EmitCtx<'_>, cands: &[rsym_resolve::ResolvedDef]) -> u8 {
    match emit.format {
        OutputFormat::Agent => {
            println!(
                "{}",
                build_ambiguous_json(
                    emit.snap,
                    emit.is_fresh,
                    emit.ws_root,
                    cands,
                    emit.extra_incomplete,
                    emit.max_bytes
                )
            );
        }
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "resolution": "ambiguous",
                    "snapshot": emit.snap,
                    "candidates": cands,
                }))
                .unwrap_or_default()
            );
        }
        OutputFormat::Text => {
            eprintln!(
                "ambiguous target ({} candidates); disambiguate using a handle or qualified path:",
                cands.len()
            );
            for c in cands.iter().take(20) {
                eprintln!(
                    "  {}  [{}] {}  ({}:{})",
                    make_handle(emit.snap, c.crate_id, c.local_def),
                    c.kind,
                    def_full_path(c),
                    rel_path(emit.ws_root, &c.location.file),
                    c.location.line,
                );
            }
        }
    }
    EXIT_AMBIGUOUS_OR_UNRESOLVED
}

fn emit_unresolved_detail(
    emit: EmitCtx<'_>,
    reason: &str,
    confidence: Option<ResolutionConfidence>,
    candidates: &[rsym_resolve::ResolvedDef],
    incomplete: &[String],
) -> u8 {
    let merged_incomplete = merge_incomplete(incomplete, emit.extra_incomplete);
    match emit.format {
        OutputFormat::Agent => {
            println!(
                "{}",
                build_unresolved_detail_json(
                    emit.snap,
                    emit.is_fresh,
                    emit.ws_root,
                    reason,
                    confidence,
                    candidates,
                    &merged_incomplete,
                    emit.max_bytes,
                )
            );
        }
        OutputFormat::Json => {
            let mut obj = serde_json::Map::new();
            obj.insert("resolution".to_owned(), json!("unresolved"));
            if let Some(c) = confidence {
                obj.insert("confidence".to_owned(), json!(confidence_label(c)));
            }
            obj.insert("snapshot".to_owned(), json!(emit.snap));
            obj.insert("error".to_owned(), json!(reason));
            if !candidates.is_empty() {
                obj.insert("candidates".to_owned(), json!(candidates));
            }
            if !merged_incomplete.is_empty() {
                obj.insert("incomplete".to_owned(), json!(merged_incomplete));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_default()
            );
        }
        OutputFormat::Text => {
            println!("{reason}");
        }
    }
    EXIT_AMBIGUOUS_OR_UNRESOLVED
}

fn emit_unresolved(emit: EmitCtx<'_>, reason: &str) -> u8 {
    match emit.format {
        OutputFormat::Agent => {
            println!(
                "{}",
                build_unresolved_json(
                    emit.snap,
                    emit.is_fresh,
                    reason,
                    emit.extra_incomplete,
                    emit.max_bytes
                )
            );
        }
        OutputFormat::Json => {
            let mut obj = serde_json::Map::new();
            obj.insert("resolution".to_owned(), json!("unresolved"));
            obj.insert("snapshot".to_owned(), json!(emit.snap));
            obj.insert("error".to_owned(), json!(reason));
            if !emit.extra_incomplete.is_empty() {
                obj.insert("incomplete".to_owned(), json!(emit.extra_incomplete));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_default()
            );
        }
        OutputFormat::Text => {
            println!("{reason}");
        }
    }
    EXIT_AMBIGUOUS_OR_UNRESOLVED
}

fn emit_index_report(
    r: &IndexReport,
    world_path: &Path,
    shards_dir: &Path,
    format: OutputFormat,
    max_bytes: usize,
) {
    match format {
        OutputFormat::Json | OutputFormat::Agent => {
            let payload = IndexJsonReport {
                crates_total: r.crates_total,
                ws_crates: r.ws_crates,
                ext_crates: r.ext_crates,
                sysroot_crates: r.sysroot_crates,
                cas_hits: r.cas_hits,
                cas_misses: r.cas_misses,
                files: r.files,
                lines: r.lines,
                defs: r.defs,
                impls: r.impls,
                imports: r.imports,
                world_bytes: r.world_bytes,
                shards_bytes: r.shards_bytes,
                wall_ms: r.wall_ms,
                mem_peak_phys_mb: r.mem_peak_phys_mb,
                mem_maxrss_mb: r.mem_maxrss_mb,
                ws_root: r.ws_root.display().to_string(),
                world_path: world_path.display().to_string(),
                shards_dir: shards_dir.display().to_string(),
            };
            let snap = mem::snapshot();
            let env = JsonEnvelope {
                elapsed_ms: r.wall_ms as f64,
                rss_mb: snap.rss_mb(),
                phys_mb: snap.phys_mb(),
                data: payload,
            };
            if format == OutputFormat::Agent {
                let val = serde_json::to_value(&env).unwrap_or(serde_json::Value::Null);
                println!("{}", enforce_max_bytes(val, max_bytes));
            } else {
                println!("{}", serde_json::to_string_pretty(&env).unwrap_or_default());
            }
        }
        OutputFormat::Text => {
            println!(
                "Indexed {} in {} ms ({:.2} s)",
                r.ws_root.display(),
                r.wall_ms,
                r.wall_ms as f64 / 1000.0
            );
            println!(
                "  Crates : {} total ({} workspace, {} external, {} sysroot) | CAS hits: {}, built: {}",
                r.crates_total,
                r.ws_crates,
                r.ext_crates,
                r.sysroot_crates,
                r.cas_hits,
                r.cas_misses
            );
            println!(
                "  Corpus : {} files, {} lines, {} defs, {} impls, {} imports",
                r.files, r.lines, r.defs, r.impls, r.imports
            );
            println!(
                "  Disk   : world.ridx = {:.2} MB, shards = {:.2} MB (total {:.2} MB)",
                r.world_bytes as f64 / (1024.0 * 1024.0),
                r.shards_bytes as f64 / (1024.0 * 1024.0),
                (r.world_bytes + r.shards_bytes) as f64 / (1024.0 * 1024.0),
            );
            println!(
                "  Memory : peak_phys = {:.2} MB, ru_maxrss = {:.2} MB",
                r.mem_peak_phys_mb, r.mem_maxrss_mb
            );
            println!("  Output : {}", world_path.display());
        }
    }
}

pub(crate) fn print_json<T: Serialize>(elapsed_ms: f64, data: &T) {
    let snap = mem::snapshot();
    let env = JsonEnvelope {
        elapsed_ms,
        rss_mb: snap.rss_mb(),
        phys_mb: snap.phys_mb(),
        data,
    };
    println!("{}", serde_json::to_string_pretty(&env).unwrap_or_default());
}

fn print_stats_text(world_path: &Path, open_ms: f64, r: &AnalysisStatsReport) {
    println!("World index   : {}", world_path.display());
    println!("Snapshot      : {}", r.world.snapshot);
    println!("Workspace root: {}", r.world.workspace_root);
    println!("Warm mmap open: {open_ms:.3} ms");
    println!(
        "world.ridx    : {:.2} MiB ({} bytes) | sysroot={} | proc_macros={}",
        r.world.world_bytes as f64 / (1024.0 * 1024.0),
        r.world.world_bytes,
        r.world.sysroot_indexed,
        r.world.proc_macros_enabled
    );
    println!("Scope         : {}", r.scope);
    println!();
    println!("Semantic Coverage:");
    println!(
        "  Types (all)    : {:>7}/{:<7} known ({:>6.2}%) | {:>6} partial ({:>5.2}%) | {:>6} unknown ({:>5.2}%)",
        r.types.known,
        r.types.total,
        r.types.known_pct,
        r.types.partially_unknown,
        r.types.partially_unknown_pct,
        r.types.unknown,
        r.types.unknown_pct
    );
    println!(
        "    Expressions  : {:>7}/{:<7} known ({:>6.2}%) | {:>6} partial ({:>5.2}%) | {:>6} unknown ({:>5.2}%)",
        r.types.expressions.known,
        r.types.expressions.total,
        r.types.expressions.known_pct,
        r.types.expressions.partially_unknown,
        r.types.expressions.partially_unknown_pct,
        r.types.expressions.unknown,
        r.types.expressions.unknown_pct
    );
    println!(
        "    Bindings     : {:>7}/{:<7} known ({:>6.2}%) | {:>6} partial ({:>5.2}%) | {:>6} unknown ({:>5.2}%)",
        r.types.bindings.known,
        r.types.bindings.total,
        r.types.bindings.known_pct,
        r.types.bindings.partially_unknown,
        r.types.bindings.partially_unknown_pct,
        r.types.bindings.unknown,
        r.types.bindings.unknown_pct
    );
    println!(
        "  Calls (all)    : {:>7}/{:<7} resolved ({:>6.2}%) | {:>6} unresolved",
        r.calls.resolved, r.calls.total, r.calls.resolved_pct, r.calls.unresolved
    );
    println!(
        "    Method calls : {:>7}/{:<7} resolved ({:>6.2}%) | {:>6} unresolved",
        r.calls.method_calls.resolved,
        r.calls.method_calls.total,
        r.calls.method_calls.resolved_pct,
        r.calls.method_calls.unresolved
    );
    println!(
        "    Call exprs   : {:>7}/{:<7} resolved ({:>6.2}%) | {:>6} unresolved",
        r.calls.call_exprs.resolved,
        r.calls.call_exprs.total,
        r.calls.call_exprs.resolved_pct,
        r.calls.call_exprs.unresolved
    );
    println!(
        "  Paths          : {:>7}/{:<7} resolved ({:>6.2}%) | {:>6} unresolved",
        r.paths.resolved, r.paths.total, r.paths.resolved_pct, r.paths.unresolved
    );
    println!(
        "  Field accesses : {:>7}/{:<7} resolved ({:>6.2}%) | {:>6} unresolved",
        r.paths.field_accesses.resolved,
        r.paths.field_accesses.total,
        r.paths.field_accesses.resolved_pct,
        r.paths.field_accesses.unresolved
    );
    println!();
    println!(
        "Engine Telemetry : {:.1} ms | tier1={} | tier2_fns={} (method_probes={}, field_probes={}, solver_queries={}, panics={})",
        r.telemetry.elapsed_ms,
        r.telemetry.tier1_invocations,
        r.telemetry.tier2_invocations,
        r.telemetry.tier2_method_probes,
        r.telemetry.tier2_field_probes,
        r.telemetry.tier2_solver_queries,
        r.telemetry.solver_panics
    );
    println!(
        "Memory           : rss={:.2} MiB, phys={:.2} MiB | peak_rss={:.2} MiB, peak_phys={:.2} MiB, maxrss={:.2} MiB | shards={}",
        r.telemetry.rss_mb,
        r.telemetry.phys_mb,
        r.telemetry.peak_rss_mb,
        r.telemetry.peak_phys_mb,
        r.telemetry.maxrss_mb,
        r.telemetry.loaded_shards
    );
    if !r.failures.is_empty() {
        println!();
        println!(
            "Top {} Failure Reasons (total failures = {}):",
            r.failures.len(),
            r.failures_total
        );
        for (i, b) in r.failures.iter().enumerate() {
            println!(
                "  {:>2}. {:<28} {:>7} ({:>5.2}%)  [expr={} bind={} method={} call={} path={} field={}]",
                i + 1,
                b.reason.as_str(),
                b.count,
                b.pct_of_failures,
                b.by_site.expr,
                b.by_site.binding,
                b.by_site.method_call,
                b.by_site.call,
                b.by_site.path,
                b.by_site.field
            );
            for s in &b.samples {
                println!(
                    "        {}:{}:{} [{}] {}  -- {}",
                    s.file, s.line, s.col, s.site, s.snippet, s.detail
                );
            }
        }
    }
}

fn print_outline_node(node: &OutlineNode, depth: usize) {
    let indent = "  ".repeat(depth);
    let label = if node.signature.is_empty() {
        &node.name
    } else {
        &node.signature
    };
    println!("{indent}{label}  (L{}-L{})", node.line, node.end_line);
    for child in &node.children {
        print_outline_node(child, depth + 1);
    }
}

/// Resolve workspace root `Cargo.toml` consistently with Cargo & `rsym-lsp` (preferring an enclosing
/// `[workspace]` `Cargo.toml` over a member crate's `Cargo.toml` so CLI and LSP always share `.rsym/`!).
fn resolve_workspace_manifest(explicit: Option<PathBuf>) -> io::Result<PathBuf> {
    if let Some(p) = explicit {
        let p = rsym_index::resolve_manifest_or_default(&p);
        if p.is_file() {
            return Ok(rsym_store::canonicalize_clean(&p));
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "Cargo.toml or rust-project.json not found at {}",
                p.display()
            ),
        ));
    }
    let cwd = std::env::current_dir()?;
    find_enclosing_workspace_manifest(&cwd).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "no Cargo.toml or rust-project.json found in current or parent directories (pass --manifest-path)",
        )
    })
}

#[derive(Serialize)]
struct IndexStatusCliReport {
    rsym_version: &'static str,
    git_commit: &'static str,
    build_target: &'static str,
    plan_version: u32,
    plan_bin_version: u32,
    stamp_version: u32,
    pm_cache_version: u32,
    status: &'static str,
    reason: &'static str,
    reason_detail: String,
    last_built_unix_secs: Option<u64>,
    #[serde(flatten)]
    index: IndexStatusInfo,
    cache: CacheInfo,
}

pub(crate) fn resolve_cache_context(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
) -> io::Result<(PathBuf, PathBuf, Option<PathBuf>, PathBuf)> {
    let cwd = std::env::current_dir()?;
    let (world_path, manifest_opt) =
        match resolve_world_and_manifest(explicit_world, explicit_manifest, None) {
            Some(pair) => pair,
            None => (default_world_path(&cwd), None),
        };
    let ws_root = if let Some(ref m) = manifest_opt {
        m.parent().unwrap_or(&cwd).to_path_buf()
    } else {
        let rr = rsym_root_dir_for(&world_path);
        if rr.file_name() == Some(OsStr::new(".rsym"))
            && let Some(parent) = rr.parent()
            && !parent.as_os_str().is_empty()
        {
            parent.to_path_buf()
        } else {
            cwd
        }
    };
    let shards_dir = explicit_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(default_global_shards_dir);
    Ok((ws_root, world_path, manifest_opt, shards_dir))
}

pub(crate) fn format_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

#[cold]
fn run_index_status(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    format: OutputFormat,
    max_bytes: usize,
    t0: Instant,
) -> Result<u8, CliErr> {
    let (ws_root, world_path, manifest_opt, shards_dir) =
        resolve_cache_context(explicit_world, explicit_manifest, explicit_cache)?;
    let eff_cfg = resolve_query_effective_config(&world_path, manifest_opt.as_deref());
    let expected_include_std = manifest_opt.as_ref().map(|_| eff_cfg.include_std);
    let expected_cargo_cfg = manifest_opt.as_ref().map(|_| &eff_cfg.cargo_cfg);

    let index_info = inspect_index_status(
        &ws_root,
        &world_path,
        manifest_opt.as_deref(),
        expected_include_std,
        false,
        expected_cargo_cfg,
        false,
    );
    let cache_info = inspect_cache_info(
        &ws_root,
        &world_path,
        &shards_dir,
        None,
        manifest_opt.as_deref(),
        expected_include_std,
        expected_cargo_cfg,
    );
    let payload = IndexStatusCliReport {
        rsym_version: env!("CARGO_PKG_VERSION"),
        git_commit: env!("RSYM_GIT_COMMIT"),
        build_target: env!("RSYM_BUILD_TARGET"),
        plan_version: PLAN_VERSION,
        plan_bin_version: PLAN_BIN_VERSION,
        stamp_version: STAMP_VERSION,
        pm_cache_version: PM_CACHE_VERSION,
        status: index_info.compatibility.status.status_label(),
        reason: index_info.compatibility.status.reason_code(),
        reason_detail: index_info.compatibility.reason_detail.clone(),
        last_built_unix_secs: cache_info.last_built_unix_secs,
        index: index_info,
        cache: cache_info,
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match format {
        OutputFormat::Json => print_json(elapsed_ms, &payload),
        OutputFormat::Agent => {
            let val = json!({
                "v": 1,
                "data": payload,
            });
            println!("{}", enforce_max_bytes(val, max_bytes));
        }
        OutputFormat::Text => {
            println!(
                "rsym {} ({}) | format=v{FORMAT_VERSION} semantic=v{SEMANTIC_VERSION} plan=v{PLAN_VERSION}/bin=v{PLAN_BIN_VERSION} stamp=v{STAMP_VERSION} pm_cache=v{PM_CACHE_VERSION} ({})",
                payload.rsym_version, payload.git_commit, payload.index.compat_dir
            );
            println!("Workspace      : {}", payload.index.ws_root.display());
            println!("Index          : {}", payload.index.world_path.display());
            println!(
                "Status         : {} ({}) — {}",
                payload.status, payload.reason, payload.reason_detail
            );
            if let Some(ts) = payload.last_built_unix_secs {
                println!("Last built     : {ts} (unix secs)");
            } else {
                println!("Last built     : never");
            }
            if let (Some(total), Some(ws_c), Some(ws_f), Some(wb)) = (
                payload.index.crates_total,
                payload.index.ws_crates,
                payload.index.ws_files,
                payload.index.world_bytes,
            ) {
                println!(
                    "Snapshot       : {} crates ({} workspace, {} files) | world.ridx = {}",
                    total,
                    ws_c,
                    ws_f,
                    format_mib(wb)
                );
            }
            println!(
                "WS shards      : {} total ({}) | {} referenced, {} reclaimable ({}) | {} lock(s)",
                payload.cache.ws_shards_total,
                format_mib(payload.cache.ws_shards_bytes),
                payload.cache.ws_shards_referenced,
                payload.cache.ws_shards_reclaimable,
                format_mib(payload.cache.ws_shards_reclaimable_bytes),
                payload.cache.ws_lock_files
            );
            if !payload.cache.inactive_version_dirs.is_empty()
                || payload.cache.legacy_root_bytes > 0
            {
                let inactive_bytes: u64 = payload
                    .cache
                    .inactive_version_dirs
                    .iter()
                    .map(|d| d.bytes)
                    .sum();
                println!(
                    "Other versions : {} inactive dir(s) ({}), legacy root = {}",
                    payload.cache.inactive_version_dirs.len(),
                    format_mib(inactive_bytes),
                    format_mib(payload.cache.legacy_root_bytes)
                );
            }
            println!(
                "Global CAS     : {} total ({}) | {} referenced by workspace | {} lock(s) [{}]",
                payload.cache.global_shards_total,
                format_mib(payload.cache.global_shards_bytes),
                payload.cache.global_shards_referenced_by_ws,
                payload.cache.global_lock_files,
                payload.cache.global_shards_dir.display()
            );
            println!(
                "Proc-macro     : {} file(s) ({}) [{}]",
                payload.cache.pm_cache_files,
                format_mib(payload.cache.pm_cache_bytes),
                payload.cache.pm_cache_dir.display()
            );
            if let Some(ref warn) = payload.cache.cache_budget_warning {
                println!("Cache warning  : {warn}");
            }
        }
    }
    Ok(EXIT_OK)
}

#[cold]
fn run_cache_info_cmd(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    format: OutputFormat,
    max_bytes: usize,
    t0: Instant,
) -> Result<u8, CliErr> {
    let (ws_root, world_path, manifest_opt, shards_dir) =
        resolve_cache_context(explicit_world, explicit_manifest, explicit_cache)?;
    let eff_cfg = resolve_query_effective_config(&world_path, manifest_opt.as_deref());
    let expected_include_std = manifest_opt.as_ref().map(|_| eff_cfg.include_std);
    let expected_cargo_cfg = manifest_opt.as_ref().map(|_| &eff_cfg.cargo_cfg);

    let info = inspect_cache_info(
        &ws_root,
        &world_path,
        &shards_dir,
        None,
        manifest_opt.as_deref(),
        expected_include_std,
        expected_cargo_cfg,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match format {
        OutputFormat::Json => print_json(elapsed_ms, &info),
        OutputFormat::Agent => {
            let val = json!({
                "v": 1,
                "data": info,
            });
            println!("{}", enforce_max_bytes(val, max_bytes));
        }
        OutputFormat::Text => {
            println!("Workspace      : {}", info.ws_root.display());
            println!(
                "Active index   : {} ({}, {})",
                info.active_world_path.display(),
                info.compat_dir_name,
                format_mib(info.world_bytes)
            );
            println!(
                "Compatibility  : {} ({}) — {}",
                info.compatibility.status.status_label(),
                info.compatibility.status.reason_code(),
                info.compatibility.reason_detail
            );
            if let Some(ts) = info.last_built_unix_secs {
                println!("Last built     : {ts} (unix secs)");
            }
            println!(
                "WS shards      : {} total ({}) | {} referenced, {} reclaimable ({}) | {} lock(s)",
                info.ws_shards_total,
                format_mib(info.ws_shards_bytes),
                info.ws_shards_referenced,
                info.ws_shards_reclaimable,
                format_mib(info.ws_shards_reclaimable_bytes),
                info.ws_lock_files
            );
            if !info.inactive_version_dirs.is_empty() {
                println!("Inactive dirs  :");
                for d in &info.inactive_version_dirs {
                    println!(
                        "  - {} ({} files, {}) [{}]",
                        d.name,
                        d.files,
                        format_mib(d.bytes),
                        d.path.display()
                    );
                }
            }
            if info.legacy_root_bytes > 0 {
                println!(
                    "Legacy root    : {} (pre-v1 artifacts in {})",
                    format_mib(info.legacy_root_bytes),
                    info.rsym_root.display()
                );
            }
            println!(
                "Global CAS     : {} total ({}) | {} referenced by workspace | {} lock(s) [{}]",
                info.global_shards_total,
                format_mib(info.global_shards_bytes),
                info.global_shards_referenced_by_ws,
                info.global_lock_files,
                info.global_shards_dir.display()
            );
            println!(
                "Proc-macro     : {} file(s) ({}) [{}]",
                info.pm_cache_files,
                format_mib(info.pm_cache_bytes),
                info.pm_cache_dir.display()
            );
            println!(
                "Cache budget   : ws_total={} (reclaimable={}, warn={} MiB) | over_budget={}",
                format_mib(info.ws_total_bytes),
                format_mib(info.ws_reclaimable_bytes),
                info.ws_cache_warn_mb,
                info.cache_over_budget
            );
            if let Some(ref warn) = info.cache_budget_warning {
                println!("Cache warning  : {warn}");
            }
        }
    }
    Ok(EXIT_OK)
}

#[cold]
fn run_cache_gc_cmd(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    opts: GcOptions,
    format: OutputFormat,
    max_bytes: usize,
    t0: Instant,
) -> Result<u8, CliErr> {
    let (_ws_root, world_path, _manifest_opt, shards_dir) =
        resolve_cache_context(explicit_world, explicit_manifest, explicit_cache)?;
    let report: GcReport = run_cache_gc(&world_path, &shards_dir, None, &opts)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match format {
        OutputFormat::Json => print_json(elapsed_ms, &report),
        OutputFormat::Agent => {
            let val = json!({
                "v": 1,
                "data": report,
            });
            println!("{}", enforce_max_bytes(val, max_bytes));
        }
        OutputFormat::Text => {
            let mode = if report.dry_run {
                "Cache GC dry-run (no files deleted)"
            } else {
                "Cache GC complete"
            };
            println!("{mode}:");
            println!(
                "  WS shards     : {} removed ({}) | {} lock(s) removed | {} active protected",
                report.ws_shards_removed,
                format_mib(report.ws_shards_bytes_freed),
                report.ws_locks_removed,
                report.protected_active_shards
            );
            if report.inactive_dirs_removed > 0 || report.legacy_files_removed > 0 {
                println!(
                    "  Old versions  : {} inactive dir(s) ({}), {} legacy file(s) ({})",
                    report.inactive_dirs_removed,
                    format_mib(report.inactive_dirs_bytes_freed),
                    report.legacy_files_removed,
                    format_mib(report.legacy_bytes_freed)
                );
            }
            if opts.include_global || opts.max_bytes.is_some() || opts.max_age_secs.is_some() {
                println!(
                    "  Global CAS    : {} shard(s) ({}), {} lock(s) | pm-cache: {} file(s) ({})",
                    report.global_shards_removed,
                    format_mib(report.global_shards_bytes_freed),
                    report.global_locks_removed,
                    report.pm_cache_removed,
                    format_mib(report.pm_cache_bytes_freed)
                );
            }
            println!(
                "  Total freed   : {} ({} bytes)",
                format_mib(report.total_bytes_freed),
                report.total_bytes_freed
            );
        }
    }
    Ok(EXIT_OK)
}

fn resolve_workspace_manifest_opt(
    explicit: Option<&Path>,
    hint_file: Option<&Path>,
    existing_world: Option<&Path>,
    explicit_world: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let m = rsym_index::resolve_manifest_or_default(p);
        if m.is_file() {
            return Some(rsym_store::canonicalize_clean(&m));
        }
        return None;
    }

    if let Some(wp) = existing_world.or(explicit_world) {
        let rsym_dir = rsym_root_dir_for(wp);
        if rsym_dir.file_name() == Some(OsStr::new(".rsym")) {
            if let Some(ws_dir) = rsym_dir.parent()
                && let Some(m) = rsym_index::manifest_in_dir(ws_dir)
            {
                return Some(rsym_store::canonicalize_clean(&m));
            }
            // The world lives inside `<ws>/.rsym/...` whose manifest was removed/moved away:
            // NEVER fall back to an unrelated ancestor or CWD manifest!
            if wp.exists() || explicit_world.is_some() {
                return None;
            }
        }
        // For custom `--world /path/to/custom/world.ridx` (outside `<ws>/.rsym/`),
        // read the world's own recorded `workspace_root` rather than falling back to an
        // unrelated CWD manifest (which would let `--fresh=auto` overwrite a foreign world).
        if wp.is_file() {
            if let Ok(world) = rsym_store::MmapWorld::open(wp) {
                let ws_root = world.workspace_root();
                if !ws_root.is_empty()
                    && let Some(m) = rsym_index::manifest_in_dir(Path::new(ws_root))
                {
                    return Some(rsym_store::canonicalize_clean(&m));
                }
            }
            if explicit_world.is_some() {
                return None;
            }
        }
    }

    if let Some(f) = hint_file {
        let abs = if f.is_absolute() {
            f.to_path_buf()
        } else {
            std::env::current_dir().ok()?.join(f)
        };
        if let Some(p) = abs.parent()
            && let Some(m) = find_enclosing_workspace_manifest(p)
        {
            return Some(m);
        }
    }
    let cwd = std::env::current_dir().ok()?;
    find_enclosing_workspace_manifest(&cwd)
}

fn find_enclosing_workspace_manifest(start_dir: &Path) -> Option<PathBuf> {
    rsym_index::find_enclosing_project_manifest(start_dir)
        .map(|p| rsym_store::canonicalize_clean(&p))
}

fn find_world_path(explicit: Option<&Path>, hint_file: Option<&Path>) -> io::Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "world.ridx not found at {} (run `rsym index` first)",
                p.display()
            ),
        ));
    }

    let mut search_roots = Vec::new();
    if let Some(f) = hint_file {
        let abs = if f.is_absolute() {
            f.to_path_buf()
        } else {
            std::env::current_dir()?.join(f)
        };
        if let Some(parent) = abs.parent() {
            search_roots.push(parent.to_path_buf());
        }
    }
    search_roots.push(std::env::current_dir()?);

    for root in search_roots {
        let mut cur = root.as_path();
        loop {
            // Look ONLY for this binary's version-isolated `.rsym/f<F>-s<S>/world.ridx` so we
            // never silently clobber legacy `.rsym/world.ridx` or another version's directory.
            let candidate = default_world_path(cur);
            if candidate.is_file() {
                return Ok(candidate);
            }
            match cur.parent() {
                Some(parent) => cur = parent,
                None => break,
            }
        }
    }

    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "no `.rsym/{}/world.ridx` found in current or parent directories; run `rsym index` first",
            compat_dir_name()
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_resolve::GlobalDefId;
    use std::fs;

    #[test]
    fn parse_target_spec_supports_all_4_addressing_modes() {
        assert_eq!(
            parse_target_spec("@8bc19e21.12.418").unwrap(),
            TargetSpec::Handle {
                snap: "8bc19e21".to_owned(),
                id: GlobalDefId {
                    crate_id: 12,
                    local_def: 418
                }
            }
        );
        assert_eq!(
            parse_target_spec("crates/rsym-store/src/world.rs:42:12").unwrap(),
            TargetSpec::Position {
                file: PathBuf::from("crates/rsym-store/src/world.rs"),
                line: 42,
                col: 12,
            }
        );
        assert_eq!(
            parse_target_spec("rsym_resolve::NavEngine::goto_def").unwrap(),
            TargetSpec::Qualified("rsym_resolve::NavEngine::goto_def".to_owned())
        );
        assert_eq!(
            parse_target_spec("NavEngine").unwrap(),
            TargetSpec::Bare("NavEngine".to_owned())
        );
        assert!(parse_target_spec("@bad").is_err());
        assert!(parse_target_spec("").is_err());
    }

    #[test]
    fn is_rsym_lsp_argv0_detects_unix_and_windows_paths() {
        assert!(is_rsym_lsp_argv0(OsStr::new("rsym-lsp")));
        assert!(is_rsym_lsp_argv0(OsStr::new("/usr/local/bin/rsym-lsp")));
        assert!(is_rsym_lsp_argv0(OsStr::new("rsym-lsp.exe")));
        assert!(is_rsym_lsp_argv0(OsStr::new("RSYM-LSP.EXE")));
        assert!(!is_rsym_lsp_argv0(OsStr::new("rsym")));
        assert!(!is_rsym_lsp_argv0(OsStr::new("/usr/local/bin/rsym")));
        assert!(!is_rsym_lsp_argv0(OsStr::new("rsym-lsp-extra")));
    }

    #[test]
    fn open_world_bound_once_verifies_generation_and_missing_manifest() {
        let dir =
            std::env::temp_dir().join(format!("rsym-cli-bound-compat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws = dir.join("ws");
        let shards = dir.join("shards");
        let world_path = default_world_path(&ws);
        fs::create_dir_all(ws.join("src")).unwrap();
        let manifest = ws.join("Cargo.toml");
        let lib_rs = ws.join("src/lib.rs");
        fs::write(
            &manifest,
            "[package]\nname = \"bound_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        fs::write(&lib_rs, "pub fn alpha() -> u32 { 1 }\n").unwrap();

        let opts = IndexOptions {
            manifest_path: manifest.clone(),
            world_path: world_path.clone(),
            shards_dir: shards.clone(),
            include_std: false,
            threads: 2,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig::default(),
        };
        index_workspace_with_config_source(&opts, ConfigIntentSource::ExplicitCli).unwrap();

        let eff = resolve_query_effective_config(&world_path, Some(&manifest));
        assert!(!eff.include_std);
        let BoundOpen::Opened(opened, _) =
            open_world_bound_once(&world_path, Some(&manifest), Some(&ws), &eff, &shards, None)
                .unwrap()
        else {
            panic!("expected Opened");
        };
        assert!(opened.is_fresh, "freshly indexed world must bind as fresh");
        assert_eq!(opened.world_sig, world_file_sig(&world_path));
        assert!(!opened.include_std);
        assert!(!opened.proc_macros);
        assert!(opened.compat_incomplete.is_empty());

        // Missing manifest (`None`) must NEVER report `is_fresh = true`!
        let BoundOpen::Opened(unverifiable, _) =
            open_world_bound_once(&world_path, None, None, &eff, &shards, None).unwrap()
        else {
            panic!("expected readable Opened when manifest is None");
        };
        assert!(
            !unverifiable.is_fresh,
            "missing manifest must never report fresh = true"
        );
        assert!(
            unverifiable
                .compat_incomplete
                .iter()
                .any(|s| s == "missing_manifest"),
            "missing manifest must report missing_manifest: {:?}",
            unverifiable.compat_incomplete
        );

        // Modifying source invalidates freshness on the exact bound world.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&lib_rs, "pub fn alpha() -> u32 { 2 }\npub fn beta() {}\n").unwrap();
        let BoundOpen::Opened(stale, _) =
            open_world_bound_once(&world_path, Some(&manifest), Some(&ws), &eff, &shards, None)
                .unwrap()
        else {
            panic!("expected Opened");
        };
        assert!(
            !stale.is_fresh,
            "modified workspace source must report stale"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
