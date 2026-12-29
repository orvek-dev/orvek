//! `rsym` — ultra-low-memory, instant-cold-start Rust semantic navigation CLI (humans & AI agents).
//!
//! Powered by zero-copy `mmap` CAS shards (`~/.cache/rsym/shards/*.ridx`) and
//! merged routing super-index (`.rsym/world.ridx`), configured with `mimalloc v2`
//! aggressive OS page purging.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod agent;
mod batch;
mod impact;

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use rsym_index::{
    CargoConfig, IndexOptions, IndexReport, index_workspace, is_world_fresh_for_config,
    read_plan_cargo_config, read_verified_world_plan, refresh_workspace_incremental,
    refresh_workspace_incremental_offline, resolve_cargo_config_with_file,
};
use rsym_lsp::LspConfig;
use rsym_resolve::{
    AnalysisStatsOptions, AnalysisStatsReport, DEFAULT_MAX_BODY_BYTES, GlobalDefId, ImplFilter,
    NESTED_FN_LOCAL_DEF, NavEngine, OutlineNode, ResolutionConfidence, is_synthetic_local_def,
};
use rsym_store::{default_global_shards_dir, mem};
use serde::Serialize;
use serde_json::json;

use crate::agent::{
    AgentCtx, EXIT_AMBIGUOUS_OR_UNRESOLVED, EXIT_IO_ERROR, EXIT_LOCK_ERROR, EXIT_OK,
    EXIT_STALE_SNAPSHOT, EXIT_USAGE, FreshMode, MIN_AGENT_MAX_BYTES, OutputFormat, ResolvedTarget,
    TargetSpec, build_ambiguous_json, build_calls_in_agent_json, build_calls_out_agent_json,
    build_def_agent_json, build_error_agent_json, build_impls_agent_json, build_outline_agent_json,
    build_refs_agent_json, build_stale_json, build_symbols_agent_json,
    build_unresolved_detail_json, build_unresolved_json, confidence_label, def_full_path,
    enforce_max_bytes, filter_and_sort_impls, filter_refs_report_in_place, make_handle,
    parse_target_spec, rel_path, resolve_target,
};
use crate::batch::run_batch;
use crate::impact::{build_impact_agent_json, compute_impact, print_impact_text};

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
    version,
    about = "Ultra-low-memory, instant-cold-start Rust semantic navigation engine (humans & AI agents)"
)]
struct Cli {
    /// Emit structured JSON output (alias for `--format json`).
    #[arg(long, global = true)]
    json: bool,

    /// Output format: `text` (human), `json` (verbose), or `agent` (compact single-line JSON).
    #[arg(long, value_enum, global = true)]
    format: Option<CliFormat>,

    /// Freshness policy for read queries: `auto` (offline incremental refresh if stale),
    /// `check` (fail exit 4 if stale/missing), or `allow` (read existing snapshot without refresh).
    #[arg(long, value_enum, global = true, default_value = "auto")]
    fresh: CliFresh,

    /// Maximum output bytes in `--format agent` (default 4096; 0 = unlimited).
    #[arg(long, global = true, default_value_t = 4096)]
    max_bytes: usize,

    /// Include timing & RSS telemetry in `--format agent` output (omitted by default to save tokens).
    #[arg(long, global = true)]
    stats: bool,

    /// Explicit path to `.rsym/world.ridx` (auto-discovered upward from target/CWD if omitted).
    #[arg(long, global = true)]
    world: Option<PathBuf>,

    /// Explicit path to workspace `Cargo.toml` or workspace root directory.
    #[arg(long, global = true)]
    manifest_path: Option<PathBuf>,

    /// Global CAS shards cache directory (defaults to `$RSYM_CACHE_DIR` or `~/.cache/rsym/shards`).
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Index a Cargo workspace (+ optional sysroot std) into CAS shards and `.rsym/world.ridx`
    /// (uses fast incremental refresh by default; pass `--force` for a full rebuild).
    Index {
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
    /// files, and impacted `#[test]` functions for any symbol target.
    Impact {
        /// Target address (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, or exact bare name).
        target: String,

        /// Maximum incoming call-graph traversal depth (default: 2; 0 = refs only, capped at 6).
        #[arg(long, default_value_t = 2)]
        depth: usize,

        /// Maximum items per section (default: 20 in `--format agent`, 100 otherwise).
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Run multiple semantic queries from stdin (one JSON object or CLI-style line per query),
    /// opening `.rsym/world.ridx` once and emitting one valid single-line JSON response per line.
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

    /// Run standard LSP 3.17 server over stdio (for Zed, Neovim, VS Code, Helix, Claude Code, OpenCode).
    #[command(version)]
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
    version,
    about = "rsym Rust Navigation LSP server (stdio) — diagnostics and proc-macros are opt-in for trusted workspaces"
)]
struct RsymLspCli {
    /// Explicit path to workspace `Cargo.toml` or workspace root directory (auto-detected from LSP `rootUri` if omitted).
    #[arg(long)]
    manifest_path: Option<PathBuf>,

    /// Explicit path to `.rsym/world.ridx` (defaults to `<ws_root>/.rsym/world.ridx`).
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

struct CliErr {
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
        let cargo_cfg = resolve_cargo_config_with_file(ws_hint, &explicit_cargo_cfg);
        let world_path = world.unwrap_or_else(|| ws_hint.join(".rsym").join("world.ridx"));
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
                cargo_cfg,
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

fn main() -> ExitCode {
    if invoked_as_rsym_lsp() {
        rsym_store::disable_linux_thp();
        let args = RsymLspCli::parse();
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
    let format = resolve_output_format(&cli);
    let max_bytes = cli.max_bytes;
    let err_budget = if max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
        0
    } else {
        max_bytes
    };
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

fn open_nav_engine(world_path: &Path) -> io::Result<NavEngine> {
    NavEngine::open(world_path).map_err(|e| {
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

fn open_engine_with_freshness(
    explicit_world: Option<&Path>,
    explicit_manifest: Option<&Path>,
    explicit_cache: Option<&Path>,
    hint_file: Option<&Path>,
    fresh_mode: FreshMode,
    format: OutputFormat,
    max_bytes: usize,
) -> Result<(NavEngine, PathBuf, bool), CliErr> {
    // 1. Determine workspace manifest + `world.ridx` path uniformly with `rsym-lsp`.
    let existing_world = find_world_path(explicit_world, hint_file).ok();
    let manifest_opt = resolve_workspace_manifest_opt(
        explicit_manifest,
        hint_file,
        existing_world.as_deref(),
        explicit_world.is_some(),
    );

    let world_path = if let Some(p) = explicit_world {
        p.to_path_buf()
    } else if let Some(existing) = existing_world {
        existing
    } else if let Some(ref m) = manifest_opt {
        m.parent()
            .unwrap_or_else(|| Path::new("."))
            .join(".rsym")
            .join("world.ridx")
    } else {
        return Err(CliErr::io(io::Error::new(
            io::ErrorKind::NotFound,
            "no `.rsym/world.ridx` or `Cargo.toml` found in current or parent directories",
        )));
    };

    // Detect `include_std` and active single-config target/features from existing `.stamp`/`plan.json`,
    // refreshing from `.rsym.toml` when no explicit non-default plan config overrides it.
    let include_std = detect_stamp_include_std(&world_path).unwrap_or(true);
    let active_cargo_cfg = {
        let ws_dir_opt = manifest_opt.as_deref().and_then(Path::parent);
        match (read_plan_cargo_config(&world_path), ws_dir_opt) {
            (Some(pc), Some(ws)) if pc.is_default() => {
                resolve_cargo_config_with_file(ws, &CargoConfig::default())
            }
            (Some(pc), _) => pc,
            (None, Some(ws)) => resolve_cargo_config_with_file(ws, &CargoConfig::default()),
            (None, None) => CargoConfig::default(),
        }
    };

    let check_fresh = |wp: &Path| -> bool {
        if !wp.is_file() {
            return false;
        }
        match &manifest_opt {
            Some(m) => is_world_fresh_for_config(wp, m, include_std, false, &active_cargo_cfg),
            None => true,
        }
    };

    match fresh_mode {
        FreshMode::Allow => {
            let engine = open_nav_engine(&world_path)?;
            let is_fresh = check_fresh(&world_path);
            Ok((engine, world_path, is_fresh))
        }
        FreshMode::Check => {
            if !world_path.is_file() {
                let js = (format == OutputFormat::Agent).then(|| {
                    build_stale_json("", "", "world.ridx missing under --fresh=check", max_bytes)
                });
                return Err(CliErr::stale(
                    format!("index missing at {} (--fresh=check)", world_path.display()),
                    js,
                ));
            }
            let engine = open_nav_engine(&world_path)?;
            if !check_fresh(&world_path) {
                let snap = engine.snapshot_id();
                let js = (format == OutputFormat::Agent).then(|| {
                    build_stale_json(&snap, &snap, "index stale under --fresh=check", max_bytes)
                });
                return Err(CliErr::stale(
                    format!("index stale at {} (--fresh=check)", world_path.display()),
                    js,
                ));
            }
            Ok((engine, world_path, true))
        }
        FreshMode::Auto => {
            if check_fresh(&world_path) {
                let engine = open_nav_engine(&world_path)?;
                return Ok((engine, world_path, true));
            }
            if let Some(ref manifest) = manifest_opt {
                let opts = IndexOptions {
                    manifest_path: manifest.clone(),
                    world_path: world_path.clone(),
                    shards_dir: explicit_cache
                        .map(Path::to_path_buf)
                        .unwrap_or_else(default_global_shards_dir),
                    include_std,
                    threads: 0,
                    allow_proc_macros: false,
                    cargo_cfg: active_cargo_cfg.clone(),
                };
                match refresh_workspace_isolated_offline(&opts) {
                    Ok(_) => {
                        let engine = open_nav_engine(&world_path)?;
                        return Ok((engine, world_path, true));
                    }
                    Err(e) => {
                        // Never silently crash if an older valid snapshot exists on disk; open it
                        // honestly with `fresh: false`!
                        if world_path.is_file()
                            && let Ok(engine) = open_nav_engine(&world_path)
                        {
                            return Ok((engine, world_path, false));
                        }
                        return Err(CliErr::io(e));
                    }
                }
            }
            let engine = open_nav_engine(&world_path)?;
            Ok((engine, world_path, false))
        }
    }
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

fn detect_stamp_include_std(world_path: &Path) -> Option<bool> {
    let mut os = world_path.as_os_str().to_os_string();
    os.push(".stamp");
    let text = fs::read_to_string(PathBuf::from(os)).ok()?;
    let hdr = text.lines().next()?;
    let mut parts = hdr.split_whitespace();
    let magic = parts.next()?;
    let _ver = parts.next()?;
    let std_flag = if magic == "RSYM_STAMP_V4" {
        let _sem_ver = parts.next()?;
        parts.next()?
    } else {
        parts.next()?
    };
    Some(std_flag != "0")
}

fn detect_stamp_proc_macros(world_path: &Path) -> Option<bool> {
    let mut os = world_path.as_os_str().to_os_string();
    os.push(".stamp");
    let text = fs::read_to_string(PathBuf::from(os)).ok()?;
    let hdr = text.lines().next()?;
    let mut parts = hdr.split_whitespace();
    let magic = parts.next()?;
    if magic != "RSYM_STAMP_V4" {
        return None;
    }
    let _ver = parts.next()?;
    let _sem_ver = parts.next()?;
    let _std_flag = parts.next()?;
    let pm_flag = parts.next()?;
    Some(pm_flag != "0")
}

#[cold]
fn run(cli: Cli, format: OutputFormat) -> Result<u8, CliErr> {
    let t0 = Instant::now();
    let fresh_mode = resolve_fresh_mode(cli.fresh);
    let max_bytes = cli.max_bytes;
    if format == OutputFormat::Agent && max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
        return Err(CliErr::usage(format!(
            "--max-bytes must be 0 (unlimited) or >= {MIN_AGENT_MAX_BYTES}"
        )));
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

    match cli.command {
        Commands::Index {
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
                .unwrap_or_else(|| ws_hint.join(".rsym").join("world.ridx"));
            let shards_dir = cache_dir.clone().unwrap_or_else(default_global_shards_dir);

            let explicit_cfg = CargoConfig {
                target,
                features,
                no_default_features,
                all_features,
            }
            .normalized();
            let cargo_cfg = if offline_refresh {
                explicit_cfg
            } else {
                resolve_cargo_config_with_file(ws_hint, &explicit_cfg)
            };

            let opts = IndexOptions {
                manifest_path: manifest,
                world_path: world_path.clone(),
                shards_dir: shards_dir.clone(),
                include_std: !no_std,
                threads,
                allow_proc_macros: trust_workspace || proc_macros,
                cargo_cfg,
            };
            if offline_refresh {
                refresh_workspace_incremental_offline(&opts)?;
                return Ok(EXIT_OK);
            }
            let report = if force {
                index_workspace(&opts)?
            } else {
                refresh_workspace_incremental(&opts)?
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
            let (engine, _, is_fresh) = open_engine_with_freshness(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            // Request `eff_limit + 1` to detect exact truncation cleanly.
            let mut hits = engine.search_symbols(
                &query,
                workspace_only,
                if eff_limit == 0 {
                    0
                } else {
                    eff_limit.saturating_add(1)
                },
            );
            let was_limited = eff_limit > 0 && hits.len() > eff_limit;
            if was_limited {
                hits.truncate(eff_limit);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let snap = engine.snapshot_id();
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: is_fresh,
                        ws_root: engine.workspace_root(),
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&engine)),
                        req_id: None,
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
                        let snap = engine.snapshot_id();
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
        } => {
            if let Some(ref k) = kind
                && !matches!(k.as_str(), "call" | "type" | "import" | "read" | "write")
            {
                return Err(CliErr::usage(format!(
                    "invalid --kind `{k}` (expected one of: call, type, import, read, write)"
                )));
            }
            let (spec, engine, is_fresh) = rt.open_target(&target)?;
            let eff_limit = rt.default_limit(limit);
            // When `--kind` is specified, collect full reference set BEFORE filtering by kind so
            // matching hits aren't dropped behind earlier non-matching reference kinds!
            let search_limit = if kind.is_some() { 0 } else { eff_limit };
            let snap = engine.snapshot_id();
            let ws_root = engine.workspace_root().to_owned();

            let include_snippets = format != OutputFormat::Agent;
            let mut report = match &spec {
                TargetSpec::Position { file, line, col } => {
                    engine.find_refs_opts(file, *line, *col, search_limit, include_snippets)?
                }
                _ => match resolve_target(&engine, &spec)? {
                    ResolvedTarget::Unique { def, .. } => {
                        let gid = GlobalDefId {
                            crate_id: def.crate_id,
                            local_def: def.local_def,
                        };
                        engine.find_refs_for_def_opts(gid, search_limit, include_snippets)?
                    }
                    other => {
                        return emit_non_unique_target(
                            other,
                            rt.emit_ctx(&snap, is_fresh, &ws_root),
                        );
                    }
                },
            };

            filter_refs_report_in_place(&mut report, kind.as_deref(), eff_limit);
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
                        fresh: is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&engine)),
                        req_id: None,
                    };
                    println!(
                        "{}",
                        build_refs_agent_json(&ctx, res_str, &report, &report.hits)
                    );
                    Ok(if report.target.is_none() {
                        EXIT_AMBIGUOUS_OR_UNRESOLVED
                    } else {
                        EXIT_OK
                    })
                }
                OutputFormat::Json => {
                    print_json(elapsed_ms, &report);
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
            let (spec, engine, is_fresh) = rt.open_target(&target)?;
            let filter = if for_trait {
                ImplFilter::ForTrait
            } else if for_type {
                ImplFilter::ForType
            } else {
                ImplFilter::All
            };
            let eff_limit = rt.default_limit(limit);
            let include_blanket = blanket || format != OutputFormat::Agent;
            let snap = engine.snapshot_id();
            let ws_root = engine.workspace_root().to_owned();

            let (resolved_target, raw_impls, res_str, target_conf) = match &spec {
                TargetSpec::Handle { .. }
                | TargetSpec::Position { .. }
                | TargetSpec::Qualified(_) => match resolve_target(&engine, &spec)? {
                    ResolvedTarget::Unique {
                        def,
                        resolution,
                        confidence,
                    } => {
                        let list = if is_synthetic_local_def(def.local_def) {
                            Vec::new()
                        } else {
                            let gid = GlobalDefId {
                                crate_id: def.crate_id,
                                local_def: def.local_def,
                            };
                            engine.find_impls_for_def(gid, filter, include_blanket, 0)
                        };
                        (Some(def), list, resolution, Some(confidence))
                    }
                    other => {
                        return emit_non_unique_target(
                            other,
                            rt.emit_ctx(&snap, is_fresh, &ws_root),
                        );
                    }
                },
                TargetSpec::Bare(sym) => {
                    if format == OutputFormat::Agent {
                        match resolve_target(&engine, &spec)? {
                            ResolvedTarget::Unique {
                                def,
                                resolution,
                                confidence,
                            } => {
                                let gid = GlobalDefId {
                                    crate_id: def.crate_id,
                                    local_def: def.local_def,
                                };
                                let list =
                                    engine.find_impls_for_def(gid, filter, include_blanket, 0);
                                (Some(def), list, resolution, Some(confidence))
                            }
                            other => {
                                return emit_non_unique_target(
                                    other,
                                    rt.emit_ctx(&snap, is_fresh, &ws_root),
                                );
                            }
                        }
                    } else {
                        let list = engine.find_impls(sym, filter, 0);
                        (None, list, "unique", None)
                    }
                }
            };

            let (mut impls, ext_omitted) = filter_and_sort_impls(
                raw_impls,
                &ws_root,
                resolved_target.as_ref(),
                filter,
                format,
                all_crates,
            );
            let was_limited = eff_limit > 0 && impls.len() > eff_limit;
            if was_limited {
                impls.truncate(eff_limit);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&engine)),
                        req_id: None,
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
            let (spec, engine, is_fresh) = rt.open_target(&target)?;
            let eff_limit = rt.default_limit(limit);
            let fetch_lim = if eff_limit == 0 {
                0
            } else {
                eff_limit.saturating_add(1)
            };
            let snap = engine.snapshot_id();
            let ws_root = engine.workspace_root().to_owned();

            let (target_def, target_conf) = match resolve_target(&engine, &spec)? {
                ResolvedTarget::Unique {
                    def, confidence, ..
                } => (def, confidence),
                other => {
                    return emit_non_unique_target(other, rt.emit_ctx(&snap, is_fresh, &ws_root));
                }
            };
            let gid = GlobalDefId {
                crate_id: target_def.crate_id,
                local_def: target_def.local_def,
            };
            let elapsed_ms;

            match direction {
                CallDirection::In => {
                    let report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                        match &spec {
                            TargetSpec::Position { file, line, col } => engine
                                .incoming_calls_report_for_nested_at_position(
                                    file,
                                    *line,
                                    *col,
                                    &target_def,
                                    eff_limit,
                                )?,
                            _ => rsym_resolve::IncomingCallsReport {
                                calls: Vec::new(),
                                truncated: false,
                                incomplete: Vec::new(),
                            },
                        }
                    } else {
                        engine.incoming_calls_report_for_def_with_overlay(gid, None, eff_limit)?
                    };
                    elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    match format {
                        OutputFormat::Agent => {
                            let ctx = AgentCtx {
                                snap: &snap,
                                fresh: is_fresh,
                                ws_root: &ws_root,
                                max_bytes,
                                stats: opt_stats(t0, show_stats, Some(&engine)),
                                req_id: None,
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
                    }
                }
                CallDirection::Out => {
                    let mut report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                        engine.outgoing_calls_report_for_nested_def(&target_def, fetch_lim)?
                    } else {
                        engine.outgoing_calls_report_for_def_with_overlay(
                            gid, None, None, fetch_lim,
                        )?
                    };
                    let was_limited =
                        report.truncated || (eff_limit > 0 && report.calls.len() > eff_limit);
                    if eff_limit > 0 && report.calls.len() > eff_limit {
                        report.calls.truncate(eff_limit);
                    }
                    elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    match format {
                        OutputFormat::Agent => {
                            let ctx = AgentCtx {
                                snap: &snap,
                                fresh: is_fresh,
                                ws_root: &ws_root,
                                max_bytes,
                                stats: opt_stats(t0, show_stats, Some(&engine)),
                                req_id: None,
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
                    }
                }
            }
            Ok(EXIT_OK)
        }

        Commands::Impact {
            target,
            depth,
            limit,
        } => {
            let (spec, engine, is_fresh) = rt.open_target(&target)?;
            let eff_limit = rt.default_limit(limit);
            let snap = engine.snapshot_id();
            let ws_root = engine.workspace_root().to_owned();

            let (target_def, target_conf) = match resolve_target(&engine, &spec)? {
                ResolvedTarget::Unique {
                    def, confidence, ..
                } => (def, confidence),
                other => {
                    return emit_non_unique_target(other, rt.emit_ctx(&snap, is_fresh, &ws_root));
                }
            };

            let report =
                compute_impact(&engine, &spec, &target_def, target_conf, depth, eff_limit)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: is_fresh,
                        ws_root: &ws_root,
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&engine)),
                        req_id: None,
                    };
                    println!("{}", build_impact_agent_json(&ctx, &report));
                }
                OutputFormat::Json => print_json(elapsed_ms, &report),
                OutputFormat::Text => print_impact_text(&ws_root, &snap, &report, elapsed_ms),
            }
            Ok(EXIT_OK)
        }

        Commands::Batch => {
            if max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
                return Err(CliErr::usage(format!(
                    "--max-bytes must be 0 (unlimited) or >= {MIN_AGENT_MAX_BYTES}"
                )));
            }
            let (engine, _, is_fresh) = open_engine_with_freshness(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            run_batch(&engine, is_fresh, max_bytes, show_stats)?;
            Ok(EXIT_OK)
        }

        Commands::Outline { target, pub_only } => {
            let target_path = PathBuf::from(&target);
            let is_file = target.ends_with(".rs") || target_path.is_file();
            let (engine, _, is_fresh) = open_engine_with_freshness(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                if is_file { Some(&target_path) } else { None },
                fresh_mode,
                format,
                max_bytes,
            )?;
            let nodes = if is_file {
                engine.outline_file(&target_path, pub_only)?
            } else {
                engine.outline_crate(&target, pub_only)?
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let snap = engine.snapshot_id();
                    let label = if is_file {
                        rel_path(engine.workspace_root(), &target)
                    } else {
                        target
                    };
                    let ctx = AgentCtx {
                        snap: &snap,
                        fresh: is_fresh,
                        ws_root: engine.workspace_root(),
                        max_bytes,
                        stats: opt_stats(t0, show_stats, Some(&engine)),
                        req_id: None,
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
            let (engine, world_path, is_fresh) = open_engine_with_freshness(
                cli.world.as_deref(),
                cli.manifest_path.as_deref(),
                cache_dir.as_deref(),
                None,
                fresh_mode,
                format,
                max_bytes,
            )?;
            let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
            if let Some(vp) = read_verified_world_plan(&world_path)
                && let Some(ref raw) = vp.host_cfg_raw
            {
                engine.set_world_cfg_raw(raw, vp.ws_crate_features);
            }
            let proc_macros_enabled = detect_stamp_proc_macros(&world_path).unwrap_or(false);
            let opts = AnalysisStatsOptions {
                crate_filter: crate_name,
                top,
                limit_files,
                samples_per_reason: samples,
                max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                proc_macros_enabled,
            };
            let report = engine.analysis_stats(&opts).map_err(|e| {
                if e.kind() == io::ErrorKind::InvalidInput {
                    CliErr::usage(e.to_string())
                } else {
                    CliErr::io(e)
                }
            })?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match format {
                OutputFormat::Agent => {
                    let mut root = serde_json::Map::new();
                    root.insert("v".to_owned(), json!(1));
                    root.insert("snapshot".to_owned(), json!(report.world.snapshot));
                    root.insert("fresh".to_owned(), json!(is_fresh));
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
}

impl CliRuntime<'_> {
    fn open_target(&self, target: &str) -> Result<(TargetSpec, NavEngine, bool), CliErr> {
        let spec = parse_target_spec(target).map_err(CliErr::usage)?;
        let hint_file = match &spec {
            TargetSpec::Position { file, .. } => Some(file.as_path()),
            _ => None,
        };
        let (engine, _, is_fresh) = open_engine_with_freshness(
            self.explicit_world,
            self.explicit_manifest,
            self.explicit_cache,
            hint_file,
            self.fresh_mode,
            self.format,
            self.max_bytes,
        )?;
        Ok((spec, engine, is_fresh))
    }

    fn default_limit(&self, limit: Option<usize>) -> usize {
        limit.unwrap_or(if self.format == OutputFormat::Agent {
            20
        } else {
            100
        })
    }

    fn emit_ctx<'a>(&self, snap: &'a str, is_fresh: bool, ws_root: &'a str) -> EmitCtx<'a> {
        EmitCtx {
            format: self.format,
            snap,
            is_fresh,
            ws_root,
            max_bytes: self.max_bytes,
        }
    }
}

fn run_def_or_hover(
    rt: CliRuntime<'_>,
    target: &str,
    include_docs: bool,
    legacy_hover_json: bool,
) -> Result<u8, CliErr> {
    let (spec, engine, is_fresh) = rt.open_target(target)?;
    let snap = engine.snapshot_id();
    let ws_root = engine.workspace_root().to_owned();
    let emit = rt.emit_ctx(&snap, is_fresh, &ws_root);

    // Legacy `rsym def <pos> --json` and `rsym hover <pos> --json` preserve exact schema!
    if rt.format == OutputFormat::Json
        && let TargetSpec::Position {
            ref file,
            line,
            col,
        } = spec
    {
        let elapsed_ms;
        if legacy_hover_json {
            let info = engine.hover(file, line, col)?;
            elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            print_json(elapsed_ms, &info);
        } else {
            let defs = engine.goto_def(file, line, col)?;
            elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            print_json(elapsed_ms, &defs);
        }
        return Ok(EXIT_OK);
    }

    // For `<file>:<line>:<col>`, use `engine.hover` directly when `include_docs` or agent format so
    // Tier 2 instantiated local types & container info are preserved!
    if let TargetSpec::Position {
        ref file,
        line,
        col,
    } = spec
    {
        let info_opt = engine.hover(file, line, col)?;
        let elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
        let Some(info) = info_opt else {
            return Ok(emit_unresolved(
                emit,
                &format!("no definition found at {}:{}:{}", file.display(), line, col),
            ));
        };
        return Ok(emit_def_info(
            emit,
            "unique",
            &info,
            include_docs,
            rt.t0,
            elapsed_ms,
            rt.show_stats,
            Some(&engine),
        ));
    }

    match resolve_target(&engine, &spec)? {
        ResolvedTarget::Unique {
            def, resolution, ..
        } => {
            let gid = GlobalDefId {
                crate_id: def.crate_id,
                local_def: def.local_def,
            };
            let info = engine
                .hover_for_def(gid, include_docs)
                .unwrap_or(rsym_resolve::HoverInfo {
                    def,
                    doc: None,
                    container: None,
                    instantiated_type: None,
                    span: None,
                });
            let elapsed_ms = rt.t0.elapsed().as_secs_f64() * 1000.0;
            Ok(emit_def_info(
                emit,
                resolution,
                &info,
                include_docs,
                rt.t0,
                elapsed_ms,
                rt.show_stats,
                Some(&engine),
            ))
        }
        other => emit_non_unique_target(other, emit),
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
                    incomplete,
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
            if !incomplete.is_empty() {
                obj.insert("incomplete".to_owned(), json!(incomplete));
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
                build_unresolved_json(emit.snap, emit.is_fresh, reason, emit.max_bytes)
            );
        }
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "resolution": "unresolved",
                    "snapshot": emit.snap,
                    "error": reason,
                }))
                .unwrap_or_default()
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

fn print_json<T: Serialize>(elapsed_ms: f64, data: &T) {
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
        let p = if p.is_dir() {
            let cargo = p.join("Cargo.toml");
            if cargo.is_file() {
                cargo
            } else {
                let rp = p.join("rust-project.json");
                if rp.is_file() { rp } else { cargo }
            }
        } else {
            p
        };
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

fn resolve_workspace_manifest_opt(
    explicit: Option<&Path>,
    hint_file: Option<&Path>,
    existing_world: Option<&Path>,
    explicit_world_passed: bool,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let m = if p.is_dir() {
            let cargo = p.join("Cargo.toml");
            if cargo.is_file() {
                cargo
            } else {
                let rp = p.join("rust-project.json");
                if rp.is_file() { rp } else { cargo }
            }
        } else {
            p.to_path_buf()
        };
        if m.is_file() {
            return Some(rsym_store::canonicalize_clean(&m));
        }
    }
    if let Some(wp) = existing_world {
        if let Some(rsym_dir) = wp.parent()
            && rsym_dir.file_name().and_then(|s| s.to_str()) == Some(".rsym")
            && let Some(ws_dir) = rsym_dir.parent()
        {
            let m = ws_dir.join("Cargo.toml");
            if m.is_file() {
                return Some(m);
            }
            let rp = ws_dir.join("rust-project.json");
            if rp.is_file() {
                return Some(rp);
            }
        }
        // For custom `--world /path/to/custom/world.ridx` (outside `<ws>/.rsym/`),
        // read the world's own recorded `workspace_root` rather than falling back to an
        // unrelated CWD manifest (which would let `--fresh=auto` overwrite a foreign world).
        if let Ok(world) = rsym_store::MmapWorld::open(wp) {
            let ws_root = world.workspace_root();
            if !ws_root.is_empty() {
                let ws_dir = Path::new(ws_root);
                let m = ws_dir.join("Cargo.toml");
                if m.is_file() {
                    return Some(rsym_store::canonicalize_clean(&m));
                }
                let rp = ws_dir.join("rust-project.json");
                if rp.is_file() {
                    return Some(rsym_store::canonicalize_clean(&rp));
                }
            }
        }
        if explicit_world_passed {
            return None;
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
    let mut cur = Some(start_dir);
    let mut first_found: Option<PathBuf> = None;
    let mut workspace_found: Option<PathBuf> = None;
    let mut rust_project_found: Option<PathBuf> = None;
    while let Some(dir) = cur {
        let cand = dir.join("Cargo.toml");
        if cand.is_file() {
            if first_found.is_none() {
                first_found = Some(cand.clone());
            }
            if let Ok(text) = fs::read_to_string(&cand)
                && text.lines().any(|l| l.trim() == "[workspace]")
            {
                workspace_found = Some(cand);
                break;
            }
        }
        if rust_project_found.is_none() {
            let rp = dir.join("rust-project.json");
            if rp.is_file() {
                rust_project_found = Some(rp);
            }
        }
        cur = dir.parent();
    }
    workspace_found.or(first_found).or(rust_project_found)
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
            let candidate = cur.join(".rsym").join("world.ridx");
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
        "no `.rsym/world.ridx` found in current or parent directories; run `rsym index` first",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn detect_stamp_include_std_handles_v4_and_legacy() {
        let dir = std::env::temp_dir().join(format!("rsym-cli-stamp-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let world = dir.join("world.ridx");
        let stamp = dir.join("world.ridx.stamp");

        fs::write(
            &stamp,
            "RSYM_STAMP_V4 4 2 0 0 100 1 2 default 0123456789abcdef\n",
        )
        .unwrap();
        assert_eq!(detect_stamp_include_std(&world), Some(false));

        fs::write(
            &stamp,
            "RSYM_STAMP_V4 4 2 1 0 100 1 2 default 0123456789abcdef\n",
        )
        .unwrap();
        assert_eq!(detect_stamp_include_std(&world), Some(true));

        fs::write(&stamp, "RSYM_STAMP_V3 4 0 0 100 1 2 default\n").unwrap();
        assert_eq!(detect_stamp_include_std(&world), Some(false));

        let _ = fs::remove_dir_all(&dir);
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
}
