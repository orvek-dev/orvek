//! Minimal, ultra-low-memory LSP 3.17 server event loop for `rsym`.
//!
//! Architecture:
//! - Instant warm `mmap` open if `.rsym/f1-s1/world.ridx` exists and passes unified compatibility
//!   verification; background initial indexing with LSP `$/progress` if missing or stale (never
//!   blocks `initialize`).
//! - Lazy `OpenDocument` overlay: `didOpen` stores text only (0 parse on clean open); `didChange`
//!   marks dirty and parses lazily ONLY when queried, with exact deletion shadowing in `resolver`.
//! - Immediate first-save incremental publish (`< 15–50 ms` via `.rsym/f1-s1/plan.bin` / `plan.json`)
//!   with trailing coalescing for rapid bursts; watches external edits via
//!   `workspace/didChangeWatchedFiles` and external `world.ridx` generation checks.
//! - Main loop stays non-blocking: 1 bounded `rsym-query-worker` executes read-only queries with
//!   cooperative `$/cancelRequest` cancellation.
//! - Idle timer (30s) advises external `mmap` shard pages cold and purges `mimalloc v2`.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, select};
use lsp_server::{Connection, ErrorCode, Message, Notification, Request, RequestId, Response};
use rsym_cfg::CfgOptions;
use rsym_index::{
    CargoConfig, IndexCompleteness, IndexErrorCategory, IndexOptions, WsCrateManifestSnapshot,
    classify_index_error, refresh_workspace_for_lsp, refresh_workspace_for_lsp_with_reuse,
    refresh_workspace_incremental, sanitize_error_summary, stale_full_manifest_still_valid,
};
use rsym_resolve::{
    DirtyOverlay, Edition, EphemeralLineCache, GlobalDefId, LocalRenameOutcome, NavEngine,
    OverlayFile, ResolvedDef, ResumableIncomingCallsJob, ResumableRefsJob, RunnableItem,
    RunnableKind, WorkspaceRenameEdit, WorkspaceRenameOutcome, is_overlay_def,
    is_valid_rust_local_ident, local_rename_checked_in_source, prepare_local_rename_in_source,
    release_parser_scratch,
};
use rsym_store::{
    LineIndex, canonicalize_clean, configure_low_memory_allocator, default_global_shards_dir,
    hash64_str, mimalloc_collect, stat_file_sig, world_file_sig,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::EffectiveCargoConfig;
use crate::diagnostics::{
    CompilerQuickFix, DiagnosticsBatch, DiagnosticsRunner, normalize_check_cmd,
    resolve_default_check_cmd,
};
use crate::proto::{
    CallHierarchyIncomingCall, CallHierarchyIncomingCallsParams, CallHierarchyItem,
    CallHierarchyOutgoingCall, CallHierarchyOutgoingCallsParams, CancelParams, CodeAction,
    CodeActionParams, CodeLens, CompletionItemTextEdit, Diagnostic, DidChangeTextDocumentParams,
    DidChangeWatchedFilesParams, DidChangeWorkspaceFoldersParams, DidCloseTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, DocumentHighlight, DocumentSymbolParams,
    FoldingRange, Hover, HoverParams, HoverPosition, IncrementalLineIndex, InlayHint,
    InlayHintLabel, InlayHintLabelPart, InlayHintParams, InsertReplaceEdit, LspCommand,
    LspLocation, LspLocationLink, MarkupContent, OptionalPositionParams,
    OptionalVersionedTextDocumentIdentifier, Position, PositionsParams, PrepareRenameResult,
    PublishDiagnosticsParams, Range, ReferenceParams, RenameParams, SelectionRange,
    SymbolInformation, TextDocumentEdit, TextDocumentOnlyParams, TextDocumentPositionParams,
    TextEdit, WorkspaceEdit, WorkspaceSymbolParams, apply_content_changes_with_index,
    byte_range_to_lsp, canonical_completion_expected_name, clamp_selection_range,
    completion_result_to_lsp, def_kind_to_lsp_symbol_kind, nav_location_to_lsp_with_src,
    outline_into_document_symbol_with_src, path_to_uri, signature_help_to_lsp_with_caps,
    uri_to_path,
};

mod diagnostics_and_locs;
mod handlers;
mod lifecycle;
#[cfg(test)]
mod tests;

use diagnostics_and_locs::*;
use handlers::*;
use lifecycle::*;

/// Idle period before advising external mmap shards cold & purging mimalloc pages.
/// Triggering at 25s ensures both the query-worker purge and the main-thread post-worker
/// `mimalloc_collect()` finish cleanly before a 30s idle window elapses.
const IDLE_PURGE_AFTER: Duration = Duration::from_secs(25);
const SYNTAX_DIAG_OPEN_DEBOUNCE: Duration = Duration::from_millis(300);
const SYNTAX_DIAG_DEBOUNCE_BASE: Duration = Duration::from_millis(300);
const SYNTAX_DIAG_DEBOUNCE_ACTIVE: Duration = Duration::from_millis(350);
const SYNTAX_DIAG_ACTIVE_EDIT_WINDOW: Duration = Duration::from_millis(500);
const SYNTAX_DIAG_INTERACTIVE_DEFER: Duration = Duration::from_millis(200);
const SYNTAX_DIAG_MAX_DEFER: Duration = Duration::from_millis(1200);
const SYNTAX_DIAG_COLLECT_MIN_BYTES: usize = 16 * 1024;
const MAX_SYNTAX_DIAGS_PER_FILE: usize = 64;
const PROGRESS_TOKEN: &str = "rsym/index";
const MAX_DEGRADED_AUTO_RETRIES: u32 = 5;
const DEFAULT_MAX_REFERENCES: usize = 200;
const DEFAULT_MAX_INCOMING_CALLS: usize = 100;
const CMD_RETRY_INDEX: &str = "rsym.retryIndex";
const CMD_RELOAD_WORKSPACE: &str = "rsym.reloadWorkspace";
const CMD_ENABLE_FEATURE: &str = "rsym.enableFeature";
const DEFAULT_RUNNABLE_COMMAND: &str = "rust-analyzer.runSingle";
const RSYM_RUNNABLE_COMMAND: &str = "rsym.runSingle";
const FALLBACK_WATCHER_RECHECK_INTERVAL: Duration = Duration::from_secs(5);
const IDLE_GC_MIN_AGE_SECS: u64 = 600;
const IDLE_GC_COOLDOWN: Duration = Duration::from_secs(600);

/// Runtime configuration for `rsym lsp`.
///
/// **Workspace Trust Model**: Execution-dependent features (`diagnostics` running `cargo check` /
/// `build.rs`, and `allow_proc_macros` loading compiled proc-macro dylibs) default to **`false`**
/// unless explicitly opted in via CLI flags (`--trust-workspace`, `--diagnostics`, `--proc-macros`),
/// environment variables (`RSYM_TRUST_WORKSPACE=1`, `RSYM_DIAGNOSTICS=check|clippy`, `RSYM_PROC_MACROS=1`),
/// or editor `initializationOptions` (`trustWorkspace`, `diagnostics`, `procMacros`).
/// Explicit CLI disable flags (`diagnostics_forced_off` / `proc_macros_forced_off`) always override
/// environment variables and `initializationOptions`.
#[derive(Debug, Clone)]
pub struct LspConfig {
    /// Optional explicit workspace `Cargo.toml` (auto-detected from LSP `rootUri` if `None`).
    pub manifest_path: Option<PathBuf>,
    /// Optional explicit `world.ridx` path (defaults to `<ws_root>/.rsym/f1-s1/world.ridx`).
    pub world_path: Option<PathBuf>,
    /// Global CAS shards cache directory (defaults to `~/.cache/rsym/shards`).
    pub shards_dir: Option<PathBuf>,
    /// Whether to index sysroot `std`/`core`/`alloc`/`proc_macro`.
    pub include_std: bool,
    /// Whether to run lock-isolated `cargo check` diagnostics on startup/save (opt-in; default `false`).
    pub diagnostics: bool,
    /// Hard CLI override (`--no-diagnostics`) that cannot be re-enabled by `initializationOptions`.
    pub diagnostics_forced_off: bool,
    /// Whether to run pure-parser real-time syntax diagnostics on open `.rs` buffers (default `true`).
    pub syntax_diagnostics: bool,
    /// Hard CLI override (`--no-syntax-diagnostics`) that cannot be re-enabled by `initializationOptions`.
    pub syntax_diagnostics_forced_off: bool,
    /// Whether to load already-compiled proc-macro dylibs from `<ws>/target/` (opt-in; default `false`).
    pub allow_proc_macros: bool,
    /// Hard CLI override (`--no-proc-macros`) that cannot be re-enabled by `initializationOptions`.
    pub proc_macros_forced_off: bool,
    /// Worker threads for indexing (0 = automatic).
    pub threads: usize,
    /// Run background indexing in an isolated child process (using `current_exe --internal-index`)
    /// so 100% of indexing heap/Rayon/cargo_metadata pages return to the OS immediately on exit.
    pub isolate_indexer: bool,
    /// Single-active-config target triple and Cargo feature selection.
    pub cargo_cfg: CargoConfig,
}

fn env_is_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

impl Default for LspConfig {
    fn default() -> Self {
        let trust_ws = env_is_truthy("RSYM_TRUST_WORKSPACE");
        let diag_env = std::env::var("RSYM_DIAGNOSTICS").unwrap_or_default();
        let diagnostics = match diag_env.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => false,
            "on" | "1" | "true" | "yes" | "check" | "clippy" => true,
            _ => trust_ws,
        };
        let syn_env = std::env::var("RSYM_SYNTAX_DIAGNOSTICS").unwrap_or_default();
        let syntax_diagnostics = !matches!(
            syn_env.trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "false" | "no"
        );
        let pm_env = std::env::var("RSYM_PROC_MACROS").unwrap_or_default();
        let allow_proc_macros = match pm_env.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => false,
            "on" | "1" | "true" | "yes" => true,
            _ => trust_ws,
        };
        Self {
            manifest_path: None,
            world_path: None,
            shards_dir: None,
            include_std: true,
            diagnostics,
            diagnostics_forced_off: false,
            syntax_diagnostics,
            syntax_diagnostics_forced_off: false,
            allow_proc_macros,
            proc_macros_forced_off: false,
            threads: 0,
            isolate_indexer: false,
            cargo_cfg: CargoConfig::default(),
        }
    }
}

/// Run the internal one-shot incremental indexer mode invoked by `isolate_indexer` child processes.
pub fn run_internal_index(opts: &IndexOptions) -> io::Result<()> {
    run_internal_index_for_lsp(opts, None)
}

/// Run the internal one-shot incremental indexer mode with optional degraded `--no-deps` fallback
/// (used by `rsym-lsp` / `rsym lsp` isolated child processes).
#[cold]
pub fn run_internal_index_for_lsp(
    opts: &IndexOptions,
    degraded_world_path: Option<&Path>,
) -> io::Result<()> {
    let report = match degraded_world_path {
        Some(deg_path) => refresh_workspace_for_lsp(opts, deg_path)?,
        None => refresh_workspace_incremental(opts)?,
    };
    let summary = json!({
        "crates_total": report.crates_total,
        "ws_crates": report.ws_crates,
        "defs": report.defs,
        "wall_ms": report.wall_ms,
        "incremental": report.incremental,
        "completeness": report.completeness,
        "effective_world_path": report.effective_world_path,
        "world_sig": report.world_sig,
        "degraded_reason": report.degraded_reason,
        "error_category": report.error_category,
        "host_cfg_raw": report.host_cfg_raw,
        "ws_crate_features": report.ws_crate_features,
        "ws_manifest_snapshot": report.ws_manifest_snapshot,
    });
    println!("{summary}");
    Ok(())
}

type FileSig = (u64, u64, u32);

struct QueryResp {
    id: RequestId,
    resp: Response,
    log_notice: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ServerRequestKind {
    WorkDoneProgressCreate,
    RegisterCapability,
    InlayHintRefresh,
}

#[derive(Clone)]
pub(super) struct PendingDirtyDoc {
    pub(super) key: PathBuf,
    pub(super) path: PathBuf,
    pub(super) text: Arc<str>,
    pub(super) doc_version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineState {
    /// No indexed workspace engine loaded (lexical current-document navigation only).
    None,
    /// Complete workspace + dependencies snapshot loaded from canonical `world.ridx`.
    Full,
    /// Compatible previously-complete snapshot retained after a later refresh error (may be stale).
    StaleFull,
    /// Temporary workspace-only snapshot via offline `cargo metadata --no-deps` with verified
    /// direct workspace-member path edges only (never overwrites canonical `world.ridx`).
    WorkspaceOnly,
}

struct IndexSuccess {
    engine: Arc<NavEngine>,
    world_sig: Option<FileSig>,
    completeness: IndexCompleteness,
    degraded_world_path: Option<PathBuf>,
    degraded_reason: Option<String>,
    error_category: Option<IndexErrorCategory>,
    ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    verified_file_sigs: Option<Vec<(PathBuf, FileSig)>>,
    host_cfg_raw: Option<String>,
    ws_crate_features: Vec<(u16, Vec<String>)>,
    summary_msg: String,
}

struct IndexFailure {
    category: IndexErrorCategory,
    summary: String,
}

struct IndexDone {
    root_id: u64,
    index_gen: u64,
    result: Result<IndexSuccess, IndexFailure>,
}

struct OpenDocument {
    uri: String,
    path: PathBuf,
    text: Arc<str>,
    is_dirty: bool,
    parsed: Option<Arc<OverlayFile>>,
    line_index: Option<IncrementalLineIndex>,
}

/// Compact negotiated LSP client capability flags.
#[derive(Clone, Debug)]
struct ClientCaps {
    definition_link_support: bool,
    declaration_link_support: bool,
    type_definition_link_support: bool,
    implementation_link_support: bool,
    completion_snippet_support: bool,
    completion_label_details_support: bool,
    completion_insert_replace_support: bool,
    completion_resolve_additional_edits: bool,
    completion_doc_markdown: bool,
    hover_markdown: bool,
    signature_doc_markdown: bool,
    signature_label_offsets: bool,
    inlay_hint_resolve_location: bool,
    inlay_hint_refresh_support: bool,
    folding_line_folding_only: bool,
    document_changes_support: bool,
    work_done_progress: bool,
    /// Negotiated CodeLens runnable command (`"rsym.runSingle"` when advertised by client or
    /// configured via `initializationOptions.runnableCommand`, falling back to
    /// `"rust-analyzer.runSingle"` for backward compatibility with Zed / drop-in clients).
    runnable_command: Arc<str>,
}

impl Default for ClientCaps {
    fn default() -> Self {
        Self {
            definition_link_support: false,
            declaration_link_support: false,
            type_definition_link_support: false,
            implementation_link_support: false,
            completion_snippet_support: false,
            completion_label_details_support: false,
            completion_insert_replace_support: false,
            completion_resolve_additional_edits: false,
            completion_doc_markdown: true,
            hover_markdown: true,
            signature_doc_markdown: true,
            signature_label_offsets: false,
            inlay_hint_resolve_location: false,
            inlay_hint_refresh_support: false,
            folding_line_folding_only: false,
            document_changes_support: false,
            work_done_progress: true,
            runnable_command: Arc::from(DEFAULT_RUNNABLE_COMMAND),
        }
    }
}

impl ClientCaps {
    fn from_init_params(init_params: &Value) -> Self {
        let cap_bool = |ptr: &str| {
            init_params
                .pointer(ptr)
                .and_then(Value::as_bool)
                .unwrap_or(false)
        };
        let has_str = |ptr: &str, needle: &str| {
            init_params
                .pointer(ptr)
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(needle)))
        };
        // Default markdown to `true` when `contentFormat`/`documentationFormat` is omitted so
        // minimal LSP clients (and conformance harnesses) keep markdown code fences; switch to
        // plaintext whenever the client explicitly advertises a format list without `"markdown"`.
        let prefers_markdown = |ptr: &str| {
            init_params
                .pointer(ptr)
                .and_then(Value::as_array)
                .is_none_or(|arr| arr.iter().any(|v| v.as_str() == Some("markdown")))
        };
        // Default `work_done_progress` to `true` when omitted so minimal benchmark/test clients
        // still receive `$/progress`; disable immediately when client explicitly sets `false`.
        let work_done_progress = init_params
            .pointer("/capabilities/window/workDoneProgress")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let runnable_command = init_params
            .pointer("/initializationOptions/runnableCommand")
            .or_else(|| init_params.pointer("/initializationOptions/lens/runnableCommand"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Arc::from)
            .unwrap_or_else(|| {
                if has_str(
                    "/capabilities/experimental/commands/commands",
                    RSYM_RUNNABLE_COMMAND,
                ) {
                    Arc::from(RSYM_RUNNABLE_COMMAND)
                } else {
                    Arc::from(DEFAULT_RUNNABLE_COMMAND)
                }
            });
        Self {
            definition_link_support: cap_bool("/capabilities/textDocument/definition/linkSupport"),
            declaration_link_support: cap_bool(
                "/capabilities/textDocument/declaration/linkSupport",
            ),
            type_definition_link_support: cap_bool(
                "/capabilities/textDocument/typeDefinition/linkSupport",
            ),
            implementation_link_support: cap_bool(
                "/capabilities/textDocument/implementation/linkSupport",
            ),
            completion_snippet_support: cap_bool(
                "/capabilities/textDocument/completion/completionItem/snippetSupport",
            ),
            completion_label_details_support: cap_bool(
                "/capabilities/textDocument/completion/completionItem/labelDetailsSupport",
            ),
            completion_insert_replace_support: cap_bool(
                "/capabilities/textDocument/completion/completionItem/insertReplaceSupport",
            ),
            completion_resolve_additional_edits: has_str(
                "/capabilities/textDocument/completion/completionItem/resolveSupport/properties",
                "additionalTextEdits",
            ),
            completion_doc_markdown: prefers_markdown(
                "/capabilities/textDocument/completion/completionItem/documentationFormat",
            ),
            hover_markdown: prefers_markdown("/capabilities/textDocument/hover/contentFormat"),
            signature_doc_markdown: prefers_markdown(
                "/capabilities/textDocument/signatureHelp/signatureInformation/documentationFormat",
            ),
            signature_label_offsets: cap_bool(
                "/capabilities/textDocument/signatureHelp/signatureInformation/parameterInformation/labelOffsetSupport",
            ),
            inlay_hint_resolve_location: has_str(
                "/capabilities/textDocument/inlayHint/resolveSupport/properties",
                "label.location",
            ),
            inlay_hint_refresh_support: cap_bool(
                "/capabilities/workspace/inlayHint/refreshSupport",
            ),
            folding_line_folding_only: cap_bool(
                "/capabilities/textDocument/foldingRange/lineFoldingOnly",
            ),
            document_changes_support: cap_bool(
                "/capabilities/workspace/workspaceEdit/documentChanges",
            ),
            work_done_progress,
            runnable_command,
        }
    }
}

struct ServerState {
    root_id: u64,
    ws_root: Arc<PathBuf>,
    canon_ws_root: PathBuf,
    manifest_path: PathBuf,
    world_path: PathBuf,
    shards_dir: PathBuf,
    include_std: bool,
    explicit_include_std: Option<bool>,
    allow_proc_macros: bool,
    diagnostics_forced_off: bool,
    syntax_diagnostics_forced_off: bool,
    proc_macros_forced_off: bool,
    init_cargo_cfg: CargoConfig,
    explicit_cargo_override: bool,
    cargo_cfg: CargoConfig,
    effective_cargo_cfg: EffectiveCargoConfig,
    threads: usize,
    isolate_indexer: bool,
    inlay_hints_enabled: bool,
    inlay_parameter_names: bool,
    outline_active_only: bool,
    max_references: usize,
    max_incoming_calls: usize,
    client_caps: ClientCaps,
    work_done_progress_active: bool,
    watch_registration_failed: bool,
    pending_server_reqs: FxHashMap<RequestId, ServerRequestKind>,
    progress_token: String,
    active_cfg: Arc<CfgOptions>,
    engine: Option<Arc<NavEngine>>,
    engine_state: EngineState,
    /// Cached canonical root directories of non-workspace crates in `engine` (rebuilt only on world swap).
    non_ws_crate_dirs: FxHashSet<PathBuf>,
    /// Manifest root/dep snapshot captured for the currently loaded `Full`/`StaleFull` engine.
    full_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    /// Process-owned temporary degraded `.ridx` file (cleaned up on upgrade, swap, or shutdown).
    active_degraded_world: Option<PathBuf>,
    /// Monotonic background index generation to reject stale late completions.
    index_gen: u64,
    /// Bounded automatic retry count while in a degraded/failed state (0 when healthy `Full`).
    retry_attempt: u32,
    /// Next scheduled automatic retry instant while degraded/failed (`None` when healthy or capped).
    next_retry_at: Option<Instant>,
    /// Last user-visible warning/error notification key (suppresses duplicate `window/showMessage`).
    last_error_notice_key: Option<(EngineState, IndexErrorCategory, String)>,
    /// `(len, mtime_sec, mtime_nsec)` of the currently mapped `world.ridx` for external-edit reload.
    world_file_sig: Option<(u64, u64, u32)>,
    /// Last foreign `world.ridx` signature definitively proved incompatible with this server's
    /// config/toolchain (prevents repeated `plan.json` reads while another client's world is on disk).
    rejected_world_sig: Option<(u64, u64, u32)>,
    /// Last `world_file_sig` for which `ensure_engine_world_cfg_loaded` already ran (prevents
    /// repeated `plan.json` disk reads on every LSP request when `plan.json` is absent or foreign).
    world_cfg_checked_sig: Option<(u64, u64, u32)>,
    /// Monotonically incremented whenever `engine` swaps to a newer `world.ridx` snapshot.
    world_gen: u64,
    /// Monotonically incremented whenever `dirty_overlay` is rebuilt after a buffer edit.
    overlay_gen: u64,
    /// Monotonic server-side per-document edit counter (protects deferred handles without snapshots).
    next_doc_version: u64,
    /// Open editor documents (`canonical_path -> OpenDocument`). Cleared on `didClose`.
    docs: FxHashMap<PathBuf, OpenDocument>,
    /// Fast `uri -> canonical_path` index for open documents (avoids `fs::canonicalize` on every `didChange`).
    uri_to_key: FxHashMap<String, PathBuf>,
    /// Shared immutable open-text map mutated only on `didOpen`/`didChange`/`didClose` (O(1) clone per request).
    open_texts: Arc<FxHashMap<PathBuf, Arc<str>>>,
    /// Shared immutable per-open-document monotonic version map (O(1) clone per request).
    doc_versions: Arc<FxHashMap<PathBuf, u64>>,
    /// Shared immutable client LSP document version map (`canonical_path -> version`, O(1) clone).
    client_versions: Arc<FxHashMap<PathBuf, i32>>,
    /// Cached immutable `DirtyOverlay` snapshot (used by synchronous callers/tests).
    dirty_overlay: Arc<DirtyOverlay>,
    /// Lightweight immutable list of currently dirty documents passed to the query worker for
    /// off-main-loop skeleton parsing (O(1) `Arc::clone` per request).
    dirty_docs_snapshot: Arc<Vec<PendingDirtyDoc>>,
    dirty_overlay_stale: bool,
    /// Last verified disk file signatures `(len, sec, nsec)` recorded when the active snapshot
    /// was indexed (canonicalized paths), used to distinguish actually modified files from
    /// no-op file-watcher notifications.
    indexed_file_sigs: FxHashMap<PathBuf, FileSig>,
    /// Normalized path -> observed `(len, mtime_sec, mtime_nsec)` for which a save/watcher
    /// refresh was already scheduled (coalesces duplicate `didSave` + watcher echoes).
    observed_disk_changes: FxHashMap<PathBuf, FileSig>,
    /// Normalized path -> latest signature observed from a watcher event so a trailing `didSave`
    /// echo is coalesced even if the fast incremental watcher refresh already completed.
    watcher_observed_sigs: FxHashMap<PathBuf, FileSig>,
    /// Canonicalized paths of indexed `.rs` files known to have changed or been deleted on disk
    /// since the currently active snapshot was built (disk shard defs for these paths are masked
    /// until freshly reindexed; open `DirtyOverlay` buffers remain live).
    stale_disk_files: Arc<FxHashSet<PathBuf>>,
    /// Canonicalized root directories of non-workspace crates whose `Cargo.toml` changed since
    /// the currently active snapshot was built (blocks stale entry-point defs before reindex).
    stale_crate_dirs: Arc<Vec<PathBuf>>,
    /// URIs that currently have non-empty diagnostics published to the client.
    diag_uris: FxHashSet<String>,
    /// Authoritative diagnostics from `cargo check` / `cargo clippy` (empty when disabled).
    cargo_diags: FxHashMap<String, Vec<Diagnostic>>,
    /// Open document versions captured when the currently published `cargo_diags` run started.
    cargo_diag_doc_versions: FxHashMap<PathBuf, u64>,
    /// Open client document versions captured when the currently published `cargo_diags` run started.
    cargo_diag_client_versions: FxHashMap<PathBuf, Option<i32>>,
    /// Exact `(byte_len, hash64)` file fingerprints captured by the active `cargo_diags` run.
    cargo_diag_fingerprints: FxHashMap<String, (usize, u64)>,
    /// Real-time pure-parser syntax diagnostics for open buffers only (non-empty entries only).
    syntax_diags: FxHashMap<String, Vec<Diagnostic>>,
    /// Non-spammy `#[cfg]`-inactive file Hint diagnostics for open buffers only.
    inactive_cfg_diags: FxHashMap<String, Vec<Diagnostic>>,
    /// Per-open-document `#[cfg]`-inactive metadata exposed to `textDocument/codeAction`.
    inactive_cfg_files: Arc<FxHashMap<PathBuf, InactiveCfgInfo>>,
    /// Deduplication map for one-time `window/logMessage` notices on `#[cfg]`-inactive files.
    inactive_cfg_logged: FxHashMap<PathBuf, String>,
    /// Verified same-file `MachineApplicable` compiler quick fixes (bounded to 256 KiB total).
    compiler_quick_fixes: Arc<FxHashMap<String, Vec<CompilerQuickFix>>>,
    /// Exact per-document version bindings for `compiler_quick_fixes`.
    compiler_quick_fix_bindings: Arc<FxHashMap<PathBuf, QuickFixDocBinding>>,
    /// Whether real-time pure-parser syntax diagnostics are enabled.
    syntax_diagnostics_enabled: bool,
    /// Adaptive debounce, cancellation, and content-fingerprint state for real-time syntax checks.
    syntax_rt: SyntaxDiagRuntime,
    /// Highest diagnostics generation published so far (prevents stale out-of-order overwrites).
    last_diag_gen: u64,
    diag_runner: DiagnosticsRunner,
    indexing_in_flight: bool,
    /// Coalesced trailing reindex flag set when saves/external edits arrive while indexing is in flight.
    pending_trailing_reindex: bool,
    last_activity: Instant,
    idle_purged: bool,
    /// Last time fallback source-signature polling ran (when client declined file watchers).
    last_fallback_sig_check: Instant,
    /// Last time safe workspace-local idle orphan GC ran for this root.
    last_idle_gc_at: Option<Instant>,
    /// Whether safe workspace-local idle orphan GC is enabled (opt-out via `RSYM_IDLE_GC=0` / `idleGc: false`).
    idle_gc_enabled: bool,
    /// True when the caller explicitly passed `--world <path>`; suppresses automatic idle GC.
    explicit_world_override: bool,
    progress_seq: u64,
}

/// Immutable per-request snapshot handed to the single bounded query worker.
struct QuerySnapshot {
    root_id: u64,
    ws_root: Arc<PathBuf>,
    world_path: Arc<PathBuf>,
    world_file_sig: Option<FileSig>,
    cargo_cfg: Arc<CargoConfig>,
    effective_cargo_cfg: Arc<EffectiveCargoConfig>,
    engine: Option<Arc<NavEngine>>,
    /// Additional loaded engines from sibling workspace roots (populated ONLY for `workspace/symbol`).
    extra_workspace_engines: Vec<Arc<NavEngine>>,
    world_gen: u64,
    overlay_gen: u64,
    inlay_hints_enabled: bool,
    inlay_parameter_names: bool,
    outline_active_only: bool,
    max_references: usize,
    max_incoming_calls: usize,
    client_caps: ClientCaps,
    active_cfg: Arc<CfgOptions>,
    dirty_overlay: Arc<DirtyOverlay>,
    pending_dirty_docs: Arc<Vec<PendingDirtyDoc>>,
    open_texts: Arc<FxHashMap<PathBuf, Arc<str>>>,
    doc_versions: Arc<FxHashMap<PathBuf, u64>>,
    client_versions: Arc<FxHashMap<PathBuf, i32>>,
    compiler_quick_fixes: Arc<FxHashMap<String, Vec<CompilerQuickFix>>>,
    compiler_quick_fix_bindings: Arc<FxHashMap<PathBuf, QuickFixDocBinding>>,
    inactive_cfg_files: Arc<FxHashMap<PathBuf, InactiveCfgInfo>>,
    stale_disk_files: Arc<FxHashSet<PathBuf>>,
    stale_crate_dirs: Arc<Vec<PathBuf>>,
}

/// Per-workspace-root overlay cache entry inside [`WorkerOverlayCache`].
#[derive(Default)]
struct RootOverlayCache {
    world_gen: u64,
    max_overlay_gen: u64,
    files: FxHashMap<PathBuf, (u64, Arc<str>, Arc<OverlayFile>)>,
    last_overlay: Option<(u64, u64, Arc<DirtyOverlay>)>,
    world_cfg_checked_sig: Option<FileSig>,
}

/// Query-worker-local cache of parsed `OverlayFile` skeletons keyed by workspace `root_id`,
/// keeping multi-root dirty overlays completely isolated without blocking the main event loop.
#[derive(Default)]
struct WorkerOverlayCache {
    per_root: FxHashMap<u64, RootOverlayCache>,
}

impl WorkerOverlayCache {
    fn materialize(&mut self, snap: &mut QuerySnapshot, cancel: &AtomicBool) {
        self.per_root
            .entry(snap.root_id)
            .or_default()
            .materialize(snap, cancel);
    }

    fn clear_idle(&mut self) {
        for entry in self.per_root.values_mut() {
            entry.clear_idle();
        }
        self.per_root.retain(|_, e| !e.files.is_empty());
        self.per_root.shrink_to_fit();
    }

    fn remove_root(&mut self, root_id: u64) {
        self.per_root.remove(&root_id);
    }
}

impl RootOverlayCache {
    fn materialize(&mut self, snap: &mut QuerySnapshot, cancel: &AtomicBool) {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let is_older_snapshot = snap.world_gen < self.world_gen
            || (snap.world_gen == self.world_gen && snap.overlay_gen < self.max_overlay_gen);

        if snap.pending_dirty_docs.is_empty() {
            if !is_older_snapshot {
                if snap.world_gen > self.world_gen {
                    self.world_gen = snap.world_gen;
                    self.world_cfg_checked_sig = None;
                }
                self.max_overlay_gen = snap.overlay_gen;
                if !self.files.is_empty() || self.last_overlay.is_some() {
                    self.files.clear();
                    self.last_overlay = None;
                }
            }
            return;
        }

        if let Some((wg, og, ref cached)) = self.last_overlay
            && wg == snap.world_gen
            && og == snap.overlay_gen
        {
            snap.dirty_overlay = Arc::clone(cached);
            return;
        }

        let Some(ref engine) = snap.engine else {
            return;
        };

        if is_older_snapshot {
            // An earlier background/normal snapshot running after a newer high-priority request
            // or world swap must build its overlay ephemerally WITHOUT wiping or regressing the
            // cache for newer snapshots!
            if !engine.has_world_cfg() {
                ensure_engine_world_cfg_loaded(
                    engine,
                    &snap.world_path,
                    snap.world_file_sig,
                    &snap.cargo_cfg,
                );
            }
            let same_world = snap.world_gen == self.world_gen;
            let mut rebuilt = DirtyOverlay::new();
            for pdoc in snap.pending_dirty_docs.iter() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                if same_world
                    && let Some((cached_ver, cached_text, cached_of)) = self.files.get(&pdoc.key)
                    && *cached_ver == pdoc.doc_version
                    && Arc::ptr_eq(cached_text, &pdoc.text)
                {
                    let mut cloned = Arc::clone(cached_of);
                    rebuilt.insert_shared(&mut cloned, true);
                } else if let Some(mut of) =
                    engine.parse_overlay_file(&pdoc.path, Arc::clone(&pdoc.text))
                {
                    rebuilt.insert_shared(&mut of, false);
                }
            }
            snap.dirty_overlay = Arc::new(rebuilt);
            return;
        }

        if self.world_gen != snap.world_gen {
            self.files.clear();
            self.last_overlay = None;
            self.world_cfg_checked_sig = None;
            self.world_gen = snap.world_gen;
            self.max_overlay_gen = 0;
        }

        if !engine.has_world_cfg() && self.world_cfg_checked_sig != snap.world_file_sig {
            ensure_engine_world_cfg_loaded(
                engine,
                &snap.world_path,
                snap.world_file_sig,
                &snap.cargo_cfg,
            );
            self.world_cfg_checked_sig = snap.world_file_sig;
        }

        let mut rebuilt = DirtyOverlay::new();
        let mut missing: Vec<&PendingDirtyDoc> = Vec::new();
        for pdoc in snap.pending_dirty_docs.iter() {
            if let Some((cached_ver, cached_text, cached_of)) = self.files.get_mut(&pdoc.key)
                && *cached_ver == pdoc.doc_version
                && Arc::ptr_eq(cached_text, &pdoc.text)
            {
                rebuilt.insert_shared(cached_of, true);
            } else {
                missing.push(pdoc);
            }
        }
        let mut newly_parsed: Vec<(PathBuf, u64, Arc<str>, Arc<OverlayFile>)> =
            Vec::with_capacity(missing.len());
        for pdoc in missing {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            if let Some(mut of) = engine.parse_overlay_file(&pdoc.path, Arc::clone(&pdoc.text)) {
                rebuilt.insert_shared(&mut of, false);
                newly_parsed.push((
                    pdoc.key.clone(),
                    pdoc.doc_version,
                    Arc::clone(&pdoc.text),
                    of,
                ));
            }
        }
        let active_keys: FxHashSet<&Path> = snap
            .pending_dirty_docs
            .iter()
            .map(|d| d.key.as_path())
            .collect();
        self.files.retain(|k, _| active_keys.contains(k.as_path()));
        for (k, ver, txt, of) in newly_parsed {
            self.files.insert(k, (ver, txt, of));
        }
        let ov = Arc::new(rebuilt);
        self.max_overlay_gen = snap.overlay_gen;
        self.last_overlay = Some((snap.world_gen, snap.overlay_gen, Arc::clone(&ov)));
        snap.dirty_overlay = ov;
    }

    fn clear_idle(&mut self) {
        self.files.clear();
        self.files.shrink_to_fit();
        self.last_overlay = None;
    }
}

/// 3-tier query priority for the single bounded `rsym-query-worker`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum QueryPriority {
    High,
    Normal,
    Background,
}

fn classify_priority(method: &str) -> QueryPriority {
    match method {
        "textDocument/definition"
        | "textDocument/declaration"
        | "textDocument/hover"
        | "textDocument/signatureHelp"
        | "textDocument/completion"
        | "completionItem/resolve"
        | "textDocument/documentHighlight" => QueryPriority::High,
        "textDocument/references"
        | "callHierarchy/incomingCalls"
        | "callHierarchy/outgoingCalls"
        | "workspace/symbol" => QueryPriority::Background,
        _ => QueryPriority::Normal,
    }
}

fn is_superseded_on_edit(method: &str) -> bool {
    matches!(
        method,
        "textDocument/hover"
            | "textDocument/inlayHint"
            | "textDocument/completion"
            | "textDocument/signatureHelp"
            | "textDocument/codeAction"
            | "codeAction/resolve"
            | "textDocument/codeLens"
            | "codeLens/resolve"
            | "textDocument/foldingRange"
    )
}

/// Pure-text / skeleton LSP methods that never touch `DirtyOverlay` or the semantic index.
fn is_pure_text_request(method: &str) -> bool {
    matches!(
        method,
        "textDocument/foldingRange"
            | "textDocument/selectionRange"
            | "experimental/matchingBrace"
            | "experimental/openCargoToml"
            | "experimental/runnables"
            | "textDocument/codeLens"
            | "codeLens/resolve"
    )
}

struct PendingSyntaxCheck {
    uri: String,
    scheduled_at: Instant,
    due_at: Instant,
}

#[derive(Default)]
struct SyntaxDiagRuntime {
    pending: FxHashMap<PathBuf, PendingSyntaxCheck>,
    last_edit_at: FxHashMap<PathBuf, Instant>,
    last_checked_sig: FxHashMap<PathBuf, (usize, u64, Edition)>,
    active_cancels: FxHashMap<PathBuf, Arc<AtomicBool>>,
    last_interactive_at: Option<Instant>,
}

impl SyntaxDiagRuntime {
    fn cancel_key(&mut self, key: &Path) {
        if let Some(flag) = self.active_cancels.remove(key) {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn remove_doc(&mut self, key: &Path) {
        self.pending.remove(key);
        self.last_edit_at.remove(key);
        self.last_checked_sig.remove(key);
        self.cancel_key(key);
    }

    fn shrink_idle(&mut self) {
        self.pending.shrink_to_fit();
        self.last_edit_at.shrink_to_fit();
        self.last_checked_sig.shrink_to_fit();
        self.active_cancels.shrink_to_fit();
    }
}

struct SyntaxCheckTask {
    root_id: u64,
    key: PathBuf,
    uri: String,
    doc_ver: u64,
    edition: Edition,
    content_sig: (usize, u64, Edition),
    text: Arc<str>,
    canceled: Arc<AtomicBool>,
}

struct SyntaxCheckResult {
    root_id: u64,
    key: PathBuf,
    uri: String,
    doc_ver: u64,
    content_sig: (usize, u64, Edition),
    diagnostics: Vec<Diagnostic>,
}

struct QueryJob {
    req: Request,
    snapshot: QuerySnapshot,
    cancel: Arc<AtomicBool>,
    priority: QueryPriority,
    doc_uri: Option<String>,
}

const MAX_QUEUED_JOBS: usize = 128;
/// Query threshold above which the query worker releases parser scratch & purges mimalloc pages
/// between requests (after the response has already been sent on `resp_tx`).
const WORKER_PURGE_EVERY_QUERIES: u32 = 16;
/// Heavy-query threshold for periodic worker mimalloc purge.
const WORKER_PURGE_EVERY_HEAVY: u32 = 12;
/// Open-document byte size above which the worker trims parser scratch + mimalloc on a tighter
/// cadence (`WORKER_PURGE_EVERY_LARGE_DOC`) after sending a response when no interactive query
/// is queued (avoids per-query scratch thrashing while preventing 700+ KiB ASTs from stacking).
const WORKER_LARGE_DOC_PURGE_BYTES: usize = 256 * 1024;
/// Large-document query cadence for worker-thread scratch + mimalloc trim.
const WORKER_PURGE_EVERY_LARGE_DOC: u32 = 8;
/// Closed-document byte size above which `didClose` nudges the worker to trim its thread-local heap.
const WORKER_CLOSE_TRIM_MIN_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct SchedulerState {
    high: VecDeque<Box<QueryJob>>,
    normal: VecDeque<Box<QueryJob>>,
    syntax_checks: VecDeque<SyntaxCheckTask>,
    background: VecDeque<Box<QueryJob>>,
    purge_requested: bool,
    purge_engines: Vec<Arc<NavEngine>>,
    trim_requested: bool,
    retired_engines: Vec<Arc<NavEngine>>,
    retired_roots: Vec<u64>,
    closed: bool,
}

enum NextWork {
    Run(Box<QueryJob>),
    ResumePausedBg,
    SyntaxCheck(SyntaxCheckTask),
    PurgeAllocator(Vec<Arc<NavEngine>>, Vec<Arc<NavEngine>>, Vec<u64>),
    TrimWorkerHeap(Vec<Arc<NavEngine>>, Vec<u64>),
    Shutdown,
}

struct QueryScheduler {
    state: Mutex<SchedulerState>,
    cv: Condvar,
    /// Lock-free preemption signal read by Stage 2 background scans on every candidate.
    high_pending: AtomicBool,
    /// Set by the query worker after completing `PurgeAllocator` so the main loop runs a
    /// follow-up `mimalloc_collect()` to reclaim cross-thread delayed frees on the main heap.
    worker_purge_done: AtomicBool,
}

impl QueryScheduler {
    fn new() -> Self {
        Self {
            state: Mutex::new(SchedulerState::default()),
            cv: Condvar::new(),
            high_pending: AtomicBool::new(false),
            worker_purge_done: AtomicBool::new(false),
        }
    }

    fn try_push(&self, job: QueryJob) -> Result<(), &'static str> {
        let mut st = self.state.lock().unwrap();
        if st.high.len() + st.normal.len() + st.background.len() >= MAX_QUEUED_JOBS {
            return Err("queue full");
        }
        let job = Box::new(job);
        match job.priority {
            QueryPriority::High => {
                st.high.push_back(job);
                self.high_pending.store(true, Ordering::Release);
            }
            QueryPriority::Normal => st.normal.push_back(job),
            QueryPriority::Background => st.background.push_back(job),
        }
        self.cv.notify_one();
        Ok(())
    }

    /// Coalesce a debounced syntax-check task per canonical document path, canceling any prior
    /// queued version immediately.
    fn push_syntax_check(&self, task: SyntaxCheckTask) {
        let mut st = self.state.lock().unwrap();
        if let Some(existing) = st.syntax_checks.iter_mut().find(|t| t.key == task.key) {
            existing.canceled.store(true, Ordering::Relaxed);
            *existing = task;
        } else {
            st.syntax_checks.push_back(task);
        }
        self.cv.notify_one();
    }

    fn cancel_syntax_for_key(&self, key: &Path) {
        let mut st = self.state.lock().unwrap();
        st.syntax_checks.retain(|t| {
            if t.key == key {
                t.canceled.store(true, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
    }

    fn cancel_syntax_for_root(&self, root_id: u64) {
        let mut st = self.state.lock().unwrap();
        st.syntax_checks.retain(|t| {
            if t.root_id == root_id {
                t.canceled.store(true, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
    }

    #[inline]
    fn has_pending_interactive(&self) -> bool {
        self.high_pending.load(Ordering::Relaxed)
    }

    /// Cancel and immediately evict stale queued hover/inlayHint/completion/signatureHelp/
    /// codeAction/codeLens/folding jobs for an edited document URI, returning their `RequestId`s
    /// so the main loop emits `-32800` once per evicted job and reclaims queue capacity & `Arc`s.
    fn cancel_stale_for_uri(&self, uri: &str) -> Vec<RequestId> {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        let mut evicted = Vec::new();
        for q in [&mut st.high, &mut st.normal] {
            q.retain(|job| {
                if is_superseded_on_edit(&job.req.method) && job.doc_uri.as_deref() == Some(uri) {
                    job.cancel.store(true, Ordering::Relaxed);
                    evicted.push(job.req.id.clone());
                    false
                } else {
                    true
                }
            });
        }
        if st.high.is_empty() {
            self.high_pending.store(false, Ordering::Release);
        }
        evicted
    }

    /// Immediately evict a queued job matching `id` on explicit `$/cancelRequest`, returning `true`
    /// if evicted (caller must emit `-32800` once and drop it from `active_cancels`).
    fn cancel_queued_by_id(&self, id: &RequestId) -> bool {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        let mut evicted = false;
        for q in [&mut st.high, &mut st.normal, &mut st.background] {
            if let Some(pos) = q.iter().position(|j| j.req.id == *id)
                && let Some(job) = q.remove(pos)
            {
                job.cancel.store(true, Ordering::Relaxed);
                evicted = true;
                break;
            }
        }
        if st.high.is_empty() {
            self.high_pending.store(false, Ordering::Release);
        }
        evicted
    }

    fn request_purge(&self, engines: Vec<Arc<NavEngine>>) {
        let mut st = self.state.lock().unwrap();
        st.purge_requested = true;
        st.purge_engines = engines;
        self.cv.notify_one();
    }

    /// Schedule a lowest-priority worker-thread heap trim (`release_parser_scratch` +
    /// `mimalloc_collect`), optionally retiring a replaced `Arc<NavEngine>` so its `CrateModTree`s
    /// drop on the exact worker thread that allocated them without evicting active hot caches.
    fn request_worker_trim(&self, retired_engine: Option<Arc<NavEngine>>) {
        let mut st = self.state.lock().unwrap();
        if let Some(eng) = retired_engine {
            st.retired_engines.push(eng);
        }
        st.trim_requested = true;
        self.cv.notify_one();
    }

    fn retire_root(&self, root_id: u64, retired_engine: Option<Arc<NavEngine>>) {
        let mut st = self.state.lock().unwrap();
        st.retired_roots.push(root_id);
        if let Some(eng) = retired_engine {
            st.retired_engines.push(eng);
        }
        st.trim_requested = true;
        self.cv.notify_one();
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        self.cv.notify_all();
    }

    fn pop_next(&self, has_paused_bg: bool) -> NextWork {
        let mut st = self.state.lock().unwrap();
        loop {
            if let Some(job) = st.high.pop_front() {
                if st.high.is_empty() {
                    self.high_pending.store(false, Ordering::Release);
                }
                return NextWork::Run(job);
            }
            if has_paused_bg {
                return NextWork::ResumePausedBg;
            }
            if let Some(job) = st.normal.pop_front() {
                return NextWork::Run(job);
            }
            if let Some(task) = st.syntax_checks.pop_front() {
                return NextWork::SyntaxCheck(task);
            }
            if let Some(job) = st.background.pop_front() {
                return NextWork::Run(job);
            }
            if st.purge_requested {
                st.purge_requested = false;
                st.trim_requested = false;
                let engs = std::mem::take(&mut st.purge_engines);
                let retired = std::mem::take(&mut st.retired_engines);
                let retired_roots = std::mem::take(&mut st.retired_roots);
                return NextWork::PurgeAllocator(engs, retired, retired_roots);
            }
            if st.trim_requested {
                st.trim_requested = false;
                let retired = std::mem::take(&mut st.retired_engines);
                let retired_roots = std::mem::take(&mut st.retired_roots);
                return NextWork::TrimWorkerHeap(retired, retired_roots);
            }
            if st.closed {
                return NextWork::Shutdown;
            }
            st = self.cv.wait(st).unwrap();
        }
    }
}

enum PausedBgKind {
    Refs {
        job: ResumableRefsJob,
        include_decl: bool,
    },
    IncomingCalls {
        job: ResumableIncomingCallsJob,
    },
}

struct PausedBgJob {
    id: RequestId,
    snapshot: QuerySnapshot,
    cancel: Arc<AtomicBool>,
    line_cache: EphemeralLineCache,
    kind: PausedBgKind,
}

impl PausedBgJob {
    fn step(&mut self, preempt: &AtomicBool) -> bool {
        if self.cancel.load(Ordering::Relaxed) {
            return true;
        }
        let Some(ref engine) = self.snapshot.engine else {
            return true;
        };
        let overlay = Some(self.snapshot.dirty_overlay.as_ref());
        match &mut self.kind {
            PausedBgKind::Refs { job, .. } => job.step(
                engine,
                overlay,
                &mut self.line_cache,
                Some(&self.cancel),
                Some(preempt),
            ),
            PausedBgKind::IncomingCalls { job } => job.step(
                engine,
                overlay,
                &mut self.line_cache,
                Some(&self.cancel),
                Some(preempt),
            ),
        }
    }

    fn into_response(mut self) -> QueryResp {
        let id = self.id;
        if self.cancel.load(Ordering::Relaxed) {
            return QueryResp {
                id: id.clone(),
                resp: Response::new_err(
                    id,
                    ErrorCode::RequestCanceled as i32,
                    "request canceled".to_owned(),
                ),
                log_notice: None,
            };
        }
        let (val, log_notice) = match self.kind {
            PausedBgKind::Refs { job, include_decl } => {
                let report = job.finish();
                let notice = format_bg_completeness_notice(
                    "textDocument/references",
                    "maxReferences",
                    self.snapshot.max_references,
                    report.hits.len(),
                    report.truncated,
                    &report.incomplete,
                );
                let val = format_refs_response(
                    &self.snapshot,
                    &report,
                    include_decl,
                    &mut self.line_cache,
                );
                (val, notice)
            }
            PausedBgKind::IncomingCalls { job } => {
                let report = job.finish();
                let notice = format_bg_completeness_notice(
                    "callHierarchy/incomingCalls",
                    "maxIncomingCalls",
                    self.snapshot.max_incoming_calls,
                    report.calls.len(),
                    report.truncated,
                    &report.incomplete,
                );
                let val = format_incoming_calls_response(
                    &self.snapshot,
                    &report.calls,
                    &mut self.line_cache,
                );
                (val, notice)
            }
        };
        QueryResp {
            id: id.clone(),
            resp: Response::new_ok(id, val),
            log_notice,
        }
    }
}

pub(super) fn format_bg_completeness_notice(
    method: &str,
    config_key: &str,
    limit: usize,
    returned: usize,
    truncated: bool,
    incomplete: &[String],
) -> Option<String> {
    if !truncated && incomplete.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = Vec::with_capacity(2);
    if truncated {
        if limit > 0 {
            parts.push(format!(
                "truncated at limit {limit} (returned {returned}); configure `{config_key}` (or 0 for unlimited) for more results"
            ));
        } else {
            parts.push(format!("truncated (returned {returned})"));
        }
    }
    if !incomplete.is_empty() {
        parts.push(format!("incomplete: {}", incomplete.join(", ")));
    }
    Some(format!("rsym: {method} results {}", parts.join("; ")))
}

enum StartedJob {
    Done(Response, Option<String>),
    Paused(Box<PausedBgJob>),
}

#[inline(never)]
fn start_refs_bg_job(
    mut job: QueryJob,
    preempt: &AtomicBool,
    overlay_cache: &mut WorkerOverlayCache,
) -> StartedJob {
    let id = job.req.id;
    let p: ReferenceParams = match parse_params(job.req.params) {
        Ok(p) => p,
        Err((code, msg)) => {
            return StartedJob::Done(Response::new_err(id, code as i32, msg), None);
        }
    };
    overlay_cache.materialize(&mut job.snapshot, &job.cancel);
    if job.cancel.load(Ordering::Relaxed) {
        return StartedJob::Done(
            Response::new_err(
                id,
                ErrorCode::RequestCanceled as i32,
                "request canceled".to_owned(),
            ),
            None,
        );
    }
    let mut line_cache = EphemeralLineCache::with_open_texts(Arc::clone(&job.snapshot.open_texts));
    let Some(ref engine) = job.snapshot.engine else {
        return StartedJob::Done(Response::new_ok(id, json!([])), None);
    };
    let Some((path, src, offset)) = resolve_doc_pos(
        &job.snapshot,
        &p.text_document.uri,
        p.position,
        &mut line_cache,
    ) else {
        return StartedJob::Done(Response::new_ok(id, json!([])), None);
    };
    if let Some(val) = try_impl_self_ty_refs_response(&path, &src, offset) {
        return StartedJob::Done(Response::new_ok(id, val), None);
    }
    let include_decl = p.context.is_some_and(|c| c.include_declaration);
    let overlay_opt = Some(job.snapshot.dirty_overlay.as_ref());
    let limit = job.snapshot.max_references;
    let Ok(rjob) = engine.start_refs_job(
        &path,
        offset,
        Some(&src),
        overlay_opt,
        limit,
        false,
        &mut line_cache,
    ) else {
        return StartedJob::Done(Response::new_ok(id, json!([])), None);
    };
    let mut paused = Box::new(PausedBgJob {
        id,
        snapshot: job.snapshot,
        cancel: job.cancel,
        line_cache,
        kind: PausedBgKind::Refs {
            job: rjob,
            include_decl,
        },
    });
    if paused.step(preempt) {
        let qr = paused.into_response();
        StartedJob::Done(qr.resp, qr.log_notice)
    } else {
        StartedJob::Paused(paused)
    }
}

#[inline(never)]
fn start_incoming_calls_bg_job(
    mut job: QueryJob,
    preempt: &AtomicBool,
    overlay_cache: &mut WorkerOverlayCache,
) -> StartedJob {
    let id = job.req.id;
    let p: CallHierarchyIncomingCallsParams = match parse_params(job.req.params) {
        Ok(p) => p,
        Err((code, msg)) => {
            return StartedJob::Done(Response::new_err(id, code as i32, msg), None);
        }
    };
    overlay_cache.materialize(&mut job.snapshot, &job.cancel);
    if job.cancel.load(Ordering::Relaxed) {
        return StartedJob::Done(
            Response::new_err(
                id,
                ErrorCode::RequestCanceled as i32,
                "request canceled".to_owned(),
            ),
            None,
        );
    }
    let mut line_cache = EphemeralLineCache::with_open_texts(Arc::clone(&job.snapshot.open_texts));
    let Some(ref engine) = job.snapshot.engine else {
        return StartedJob::Done(Response::new_ok(id, json!([])), None);
    };
    let overlay_opt = Some(job.snapshot.dirty_overlay.as_ref());
    let limit = job.snapshot.max_incoming_calls;
    let rjob_res = match resolve_call_hierarchy_item(&job.snapshot, engine, &p.item, overlay_opt) {
        CallHierarchyTarget::Def(gid) => {
            engine.start_incoming_calls_job_for_def(gid, overlay_opt, limit, &mut line_cache)
        }
        CallHierarchyTarget::RawOffset(path, byte_off) => {
            let src_override = job
                .snapshot
                .open_texts
                .get(&canonical_key(&path))
                .map(|s| s.as_ref());
            engine.start_incoming_calls_job(
                &path,
                byte_off,
                src_override,
                overlay_opt,
                limit,
                &mut line_cache,
            )
        }
        CallHierarchyTarget::Stale => {
            return StartedJob::Done(Response::new_ok(id, json!([])), None);
        }
    };
    let Ok(rjob) = rjob_res else {
        return StartedJob::Done(Response::new_ok(id, json!([])), None);
    };
    let mut paused = Box::new(PausedBgJob {
        id,
        snapshot: job.snapshot,
        cancel: job.cancel,
        line_cache,
        kind: PausedBgKind::IncomingCalls { job: rjob },
    });
    if paused.step(preempt) {
        let qr = paused.into_response();
        StartedJob::Done(qr.resp, qr.log_notice)
    } else {
        StartedJob::Paused(paused)
    }
}

fn start_or_run_job(
    mut job: QueryJob,
    preempt: &AtomicBool,
    overlay_cache: &mut WorkerOverlayCache,
) -> StartedJob {
    let id = job.req.id.clone();
    if job.cancel.load(Ordering::Relaxed) {
        return StartedJob::Done(
            Response::new_err(
                id,
                ErrorCode::RequestCanceled as i32,
                "request canceled".to_owned(),
            ),
            None,
        );
    }
    match job.req.method.as_str() {
        "textDocument/references" => start_refs_bg_job(job, preempt, overlay_cache),
        "callHierarchy/incomingCalls" => start_incoming_calls_bg_job(job, preempt, overlay_cache),
        _ => {
            if !is_pure_text_request(&job.req.method) {
                overlay_cache.materialize(&mut job.snapshot, &job.cancel);
                if job.cancel.load(Ordering::Relaxed) {
                    return StartedJob::Done(
                        Response::new_err(
                            id,
                            ErrorCode::RequestCanceled as i32,
                            "request canceled".to_owned(),
                        ),
                        None,
                    );
                }
            }
            let r = handle_request(&job.snapshot, job.req, &job.cancel);
            if job.cancel.load(Ordering::Relaxed) {
                StartedJob::Done(
                    Response::new_err(
                        id,
                        ErrorCode::RequestCanceled as i32,
                        "request canceled".to_owned(),
                    ),
                    None,
                )
            } else {
                StartedJob::Done(r, None)
            }
        }
    }
}

pub fn run_stdio(mut config: LspConfig) -> io::Result<()> {
    configure_low_memory_allocator();
    // Enable out-of-process isolated indexing by default for real stdio LSP sessions so
    // the long-lived daemon process stays at minimal RSS even after indexing multi-M LOC repos!
    config.isolate_indexer = true;

    // Lightweight 2-thread stdio transport (eliminates lsp-server's 3rd `LspMessageDropper`
    // thread and periodically calls `mimalloc_collect()` on BOTH reader & writer threads so
    // cross-thread JSON buffers never accumulate in idle physical memory).
    let (writer_tx, writer_rx) = crossbeam_channel::bounded::<Message>(0);
    let (reader_tx, reader_rx) = crossbeam_channel::bounded::<Message>(0);

    let writer = std::thread::Builder::new()
        .name("rsym-lsp-writer".to_owned())
        .spawn(move || -> io::Result<()> {
            let stdout = io::stdout();
            let mut stdout = stdout.lock();
            let mut written_since_purge = 0u32;
            let mut purged_idle = false;
            loop {
                match writer_rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(msg) => {
                        let is_large_resp = matches!(
                            &msg,
                            Message::Response(r)
                                if r.result
                                    .as_ref()
                                    .and_then(|v| v.get("items"))
                                    .and_then(Value::as_array)
                                    .is_some_and(|a| a.len() >= 128)
                        );
                        let res = msg.write(&mut stdout);
                        drop(msg);
                        res?;
                        purged_idle = false;
                        written_since_purge += 1;
                        if is_large_resp || written_since_purge >= 8 {
                            mimalloc_collect();
                            written_since_purge = 0;
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        if !purged_idle {
                            mimalloc_collect();
                            written_since_purge = 0;
                            purged_idle = true;
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            }
            mimalloc_collect();
            Ok(())
        })
        .map_err(|e| io::Error::other(format!("spawn lsp writer: {e}")))?;

    let reader = std::thread::Builder::new()
        .name("rsym-lsp-reader".to_owned())
        .spawn(move || -> io::Result<()> {
            let stdin = io::stdin();
            let mut stdin = stdin.lock();
            let mut read_since_purge = 0u32;
            while let Some(msg) = Message::read(&mut stdin)? {
                let is_exit = matches!(&msg, Message::Notification(n) if n.method == "exit");
                let is_heavy_doc = matches!(
                    &msg,
                    Message::Notification(n)
                        if matches!(
                            n.method.as_str(),
                            "textDocument/didOpen" | "textDocument/didChange" | "textDocument/didSave"
                        )
                );
                if reader_tx.send(msg).is_err() {
                    break;
                }
                read_since_purge += 1;
                if is_heavy_doc || read_since_purge >= 2 {
                    mimalloc_collect();
                    read_since_purge = 0;
                }
                if is_exit {
                    break;
                }
            }
            mimalloc_collect();
            Ok(())
        })
        .map_err(|e| io::Error::other(format!("spawn lsp reader: {e}")))?;

    let connection = Connection {
        sender: writer_tx,
        receiver: reader_rx,
    };
    let res = run_with_connection(&connection, config);
    // CRITICAL: drop `connection` BEFORE joining IO threads so the writer thread sees channel
    // close and exits cleanly instead of deadlocking!
    drop(connection);
    let w_res = writer
        .join()
        .map_err(|_| io::Error::other("lsp writer thread panicked"))?;
    if res.is_ok() {
        let r_res = reader
            .join()
            .map_err(|_| io::Error::other("lsp reader thread panicked"))?;
        r_res.and(w_res)
    } else {
        // `run_with_connection` returned an error before stdin reached EOF/`exit`; avoid
        // blocking forever in `reader.join()` while stdin is still open.
        res
    }
}

#[derive(Clone)]
struct SessionDefaults {
    shards_dir: PathBuf,
    include_std: bool,
    explicit_include_std: Option<bool>,
    diag_enabled: bool,
    check_cmd: String,
    syntax_diag_enabled: bool,
    allow_proc_macros: bool,
    diagnostics_forced_off: bool,
    syntax_diagnostics_forced_off: bool,
    proc_macros_forced_off: bool,
    init_cargo_cfg: CargoConfig,
    explicit_cargo_override: bool,
    threads: usize,
    isolate_indexer: bool,
    inlay_hints_enabled: bool,
    inlay_parameter_names: bool,
    outline_active_only: bool,
    max_references: usize,
    max_incoming_calls: usize,
    client_caps: ClientCaps,
    work_done_progress_active: bool,
    idle_gc_enabled: bool,
}

fn default_idle_gc_enabled(init_params: &Value) -> bool {
    if let Some(b) = init_params
        .pointer("/initializationOptions/idleGc")
        .and_then(Value::as_bool)
    {
        return b;
    }
    let env_val = std::env::var("RSYM_IDLE_GC").unwrap_or_default();
    !matches!(
        env_val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

fn idle_gc_min_age_secs() -> u64 {
    std::env::var("RSYM_IDLE_GC_MIN_AGE_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(IDLE_GC_MIN_AGE_SECS)
}

fn init_workspace_root_state(
    root_id: u64,
    ws_root: PathBuf,
    explicit_manifest: Option<&Path>,
    explicit_world: Option<&Path>,
    defaults: &SessionDefaults,
    progress_token: String,
) -> (ServerState, bool) {
    let canon_ws_root = canonical_key_tolerant(&ws_root);
    let manifest_path = resolve_manifest_path_for_root(&ws_root, explicit_manifest);
    let world_path = explicit_world
        .map(Path::to_path_buf)
        .unwrap_or_else(|| rsym_index::default_world_path(&ws_root));
    // Declarative config precedence: explicit LSP initOptions / CLI flags > live `.rsym.toml`
    // > saved `ExplicitCli` intent in `config-state.json` > legacy `plan.json` > default.
    // Security boundary: `allow_proc_macros` and `diagnostics` are NEVER elevated from cache.
    let (cargo_cfg, include_std) = resolve_lsp_effective_config(
        &ws_root,
        &world_path,
        &defaults.init_cargo_cfg,
        defaults.explicit_cargo_override,
        defaults
            .explicit_include_std
            .or((!defaults.include_std).then_some(false)),
    );
    let mut effective_cargo_cfg = EffectiveCargoConfig::from_requested(&ws_root, &cargo_cfg);

    // Instant warm start (< 1 ms) ONLY when on-disk `world.ridx` passes unified compatibility
    // checks (binary/semantic version, workspace-root identity, config, stdlib setting,
    // proc-macro policy, active toolchain, and required shards).
    let (
        initial_engine,
        initial_engine_state,
        initial_sig,
        initial_rejected,
        initial_manifest_snap,
        initial_world_fresh,
        initial_indexed_sigs,
        initial_stale_files,
        initial_stale_dirs,
    ) = if world_path.is_file() {
        let compat = rsym_index::check_index_compatibility(
            &world_path,
            Some(&manifest_path),
            Some(&ws_root),
            Some(include_std),
            defaults.allow_proc_macros,
            Some(&cargo_cfg),
            false,
        );
        match compat.status {
            rsym_index::IndexCompatibility::Fresh
            | rsym_index::IndexCompatibility::Stale(
                rsym_index::StaleReason::SourceChanged
                | rsym_index::StaleReason::GeneratedFileChanged,
            ) => match open_verified_engine(
                &world_path,
                &manifest_path,
                include_std,
                defaults.allow_proc_macros,
                &cargo_cfg,
            ) {
                VerifiedOpen::Loaded(eng, sig, snap, host_cfg_raw, ws_crate_features) => {
                    let shards_ok = compat.status.is_fresh()
                        || rsym_index::world_required_shards_valid(eng.world());
                    if shards_ok {
                        let audit = rsym_index::audit_world_stamp(
                            &world_path,
                            &manifest_path,
                            include_std,
                            defaults.allow_proc_macros,
                            &cargo_cfg,
                        );
                        if audit.stamp_valid && world_file_sig(&world_path) == Some(sig) {
                            effective_cargo_cfg.apply_indexed_world(
                                eng.world(),
                                host_cfg_raw,
                                ws_crate_features,
                            );
                            let (sigs, stale_files, stale_dirs) =
                                freshness_state_from_audit(&audit, Some(eng.world()));
                            let is_fresh = compat.status.is_fresh() && audit.is_fresh;
                            let eng_state = if is_fresh {
                                EngineState::Full
                            } else {
                                EngineState::StaleFull
                            };
                            (
                                Some(eng),
                                eng_state,
                                Some(sig),
                                None,
                                snap,
                                is_fresh,
                                sigs,
                                stale_files,
                                stale_dirs,
                            )
                        } else {
                            (
                                None,
                                EngineState::None,
                                None,
                                None,
                                Vec::new(),
                                false,
                                FxHashMap::default(),
                                FxHashSet::default(),
                                Vec::new(),
                            )
                        }
                    } else {
                        (
                            None,
                            EngineState::None,
                            None,
                            None,
                            Vec::new(),
                            false,
                            FxHashMap::default(),
                            FxHashSet::default(),
                            Vec::new(),
                        )
                    }
                }
                VerifiedOpen::Incompatible(sig) => (
                    None,
                    EngineState::None,
                    None,
                    Some(sig),
                    Vec::new(),
                    false,
                    FxHashMap::default(),
                    FxHashSet::default(),
                    Vec::new(),
                ),
                VerifiedOpen::Unavailable => (
                    None,
                    EngineState::None,
                    None,
                    None,
                    Vec::new(),
                    false,
                    FxHashMap::default(),
                    FxHashSet::default(),
                    Vec::new(),
                ),
            },
            rsym_index::IndexCompatibility::Incompatible(_)
            | rsym_index::IndexCompatibility::Stale(
                rsym_index::StaleReason::CargoConfigChanged
                | rsym_index::StaleReason::ToolchainChanged
                | rsym_index::StaleReason::WorkspaceRootChanged { .. },
            ) => (
                None,
                EngineState::None,
                None,
                world_file_sig(&world_path),
                Vec::new(),
                false,
                FxHashMap::default(),
                FxHashSet::default(),
                Vec::new(),
            ),
            _ => (
                None,
                EngineState::None,
                None,
                None,
                Vec::new(),
                false,
                FxHashMap::default(),
                FxHashSet::default(),
                Vec::new(),
            ),
        }
    } else {
        (
            None,
            EngineState::None,
            None,
            None,
            Vec::new(),
            false,
            FxHashMap::default(),
            FxHashSet::default(),
            Vec::new(),
        )
    };

    let active_cfg = effective_cargo_cfg.build_in_process_cfg(&ws_root);
    let initial_non_ws_dirs = initial_engine
        .as_deref()
        .map(|e| non_workspace_crate_dirs(e.world()))
        .unwrap_or_default();
    let diag_runner = DiagnosticsRunner::with_root_and_effective_config(
        root_id,
        ws_root.clone(),
        defaults.diag_enabled,
        &defaults.check_cmd,
        effective_cargo_cfg.clone(),
    );

    let now = Instant::now();
    let state = ServerState {
        root_id,
        ws_root: Arc::new(ws_root),
        canon_ws_root,
        manifest_path,
        world_path,
        shards_dir: defaults.shards_dir.clone(),
        include_std,
        explicit_include_std: defaults.explicit_include_std,
        allow_proc_macros: defaults.allow_proc_macros,
        diagnostics_forced_off: defaults.diagnostics_forced_off,
        syntax_diagnostics_forced_off: defaults.syntax_diagnostics_forced_off,
        proc_macros_forced_off: defaults.proc_macros_forced_off,
        init_cargo_cfg: defaults.init_cargo_cfg.clone(),
        explicit_cargo_override: defaults.explicit_cargo_override,
        cargo_cfg,
        effective_cargo_cfg,
        threads: defaults.threads,
        isolate_indexer: defaults.isolate_indexer,
        inlay_hints_enabled: defaults.inlay_hints_enabled,
        inlay_parameter_names: defaults.inlay_parameter_names,
        outline_active_only: defaults.outline_active_only,
        max_references: defaults.max_references,
        max_incoming_calls: defaults.max_incoming_calls,
        work_done_progress_active: defaults.work_done_progress_active,
        watch_registration_failed: false,
        pending_server_reqs: FxHashMap::default(),
        progress_token,
        client_caps: defaults.client_caps.clone(),
        active_cfg,
        engine_state: initial_engine_state,
        engine: initial_engine,
        non_ws_crate_dirs: initial_non_ws_dirs,
        full_manifest_snapshot: initial_manifest_snap,
        active_degraded_world: None,
        index_gen: 0,
        retry_attempt: 0,
        next_retry_at: None,
        last_error_notice_key: None,
        world_file_sig: initial_sig,
        rejected_world_sig: initial_rejected,
        world_cfg_checked_sig: None,
        world_gen: 1,
        overlay_gen: 1,
        next_doc_version: 1,
        docs: FxHashMap::default(),
        uri_to_key: FxHashMap::default(),
        open_texts: Arc::new(FxHashMap::default()),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        dirty_docs_snapshot: Arc::new(Vec::new()),
        dirty_overlay_stale: false,
        indexed_file_sigs: initial_indexed_sigs,
        observed_disk_changes: FxHashMap::default(),
        watcher_observed_sigs: FxHashMap::default(),
        stale_disk_files: Arc::new(initial_stale_files),
        stale_crate_dirs: Arc::new(initial_stale_dirs),
        diag_uris: FxHashSet::default(),
        cargo_diags: FxHashMap::default(),
        cargo_diag_doc_versions: FxHashMap::default(),
        cargo_diag_client_versions: FxHashMap::default(),
        cargo_diag_fingerprints: FxHashMap::default(),
        syntax_diags: FxHashMap::default(),
        inactive_cfg_diags: FxHashMap::default(),
        inactive_cfg_files: Arc::new(FxHashMap::default()),
        inactive_cfg_logged: FxHashMap::default(),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
        syntax_diagnostics_enabled: defaults.syntax_diag_enabled,
        syntax_rt: SyntaxDiagRuntime::default(),
        last_diag_gen: 0,
        diag_runner,
        indexing_in_flight: false,
        pending_trailing_reindex: false,
        last_activity: now,
        idle_purged: false,
        last_fallback_sig_check: now,
        last_idle_gc_at: None,
        idle_gc_enabled: defaults.idle_gc_enabled,
        explicit_world_override: explicit_world.is_some(),
        progress_seq: 0,
    };
    (state, initial_world_fresh)
}

fn start_root_initial_indexing(
    connection: &Connection,
    root: &mut ServerState,
    initial_world_fresh: bool,
    index_tx: &Sender<IndexDone>,
    diag_tx: &Sender<DiagnosticsBatch>,
) {
    if root.manifest_path.is_file() {
        if initial_world_fresh && let Some(ref eng) = root.engine {
            let st = eng.stats();
            send_progress_instant(
                connection,
                root,
                &format!("Ready ({} crates, up to date)", st.total_crates),
            );
        } else {
            spawn_background_index(connection, root, index_tx, true);
        }
    } else {
        let missing_msg = format!(
            "Cargo.toml not found at {} (local-only navigation active)",
            root.manifest_path.display()
        );
        notify_index_status_once(
            connection,
            root,
            EngineState::None,
            IndexErrorCategory::WorkspaceRoot,
            missing_msg,
            2,
        );
    }
    if root.diag_runner.is_enabled() && root.manifest_path.is_file() {
        let (doc_vers, client_vers) = capture_cargo_diag_doc_state(root);
        let _ = root
            .diag_runner
            .trigger_with_doc_state(diag_tx.clone(), doc_vers, client_vers);
    }
}

/// Extract the target document URI from any LSP request payload so multi-root routing dispatches
/// to the exact owning workspace folder.
fn extract_request_doc_uri<'a>(method: &str, params: &'a Value) -> Option<&'a str> {
    if method == "workspace/symbol" {
        return None;
    }
    params
        .pointer("/textDocument/uri")
        .or_else(|| match method {
            "callHierarchy/incomingCalls" | "callHierarchy/outgoingCalls" => {
                params.pointer("/item/uri")
            }
            "completionItem/resolve" => params.pointer("/data/sourceUri"),
            "inlayHint/resolve" => params
                .pointer("/data/sourceUri")
                .or_else(|| params.pointer("/data/uri")),
            "codeLens/resolve" => params.pointer("/data/runnable/location/targetUri"),
            "codeAction/resolve" => params.pointer("/data/uri"),
            _ => None,
        })
        .and_then(Value::as_str)
}

/// Longest-prefix path match across active workspace roots, preferring an open-document hit,
/// then longest canonical workspace-root prefix, then indexed world containment, then fallback.
fn route_root_idx_for_path(
    roots: &[ServerState],
    path: &Path,
    fallback_idx: usize,
) -> Option<usize> {
    if roots.is_empty() {
        return None;
    }
    if roots.len() == 1 {
        return Some(0);
    }
    let canon = canonical_key_tolerant(path);
    if let Some(pos) = roots.iter().position(|r| r.docs.contains_key(&canon)) {
        return Some(pos);
    }
    let mut best: Option<(usize, usize)> = None;
    for (idx, root) in roots.iter().enumerate() {
        if canon.starts_with(&root.canon_ws_root) {
            let depth = root.canon_ws_root.components().count();
            if best.is_none_or(|(_, best_d)| depth > best_d) {
                best = Some((idx, depth));
            }
        }
    }
    if let Some((idx, _)) = best {
        return Some(idx);
    }
    for (idx, root) in roots.iter().enumerate() {
        if root
            .engine
            .as_deref()
            .is_some_and(|e| world_contains_source_path(e.world(), &canon))
        {
            return Some(idx);
        }
    }
    Some(fallback_idx.min(roots.len().saturating_sub(1)))
}

fn route_root_idx_for_uri(roots: &[ServerState], uri: &str, fallback_idx: usize) -> Option<usize> {
    if roots.is_empty() {
        return None;
    }
    if roots.len() == 1 {
        return Some(0);
    }
    if let Some(pos) = roots.iter().position(|r| r.uri_to_key.contains_key(uri)) {
        return Some(pos);
    }
    let Some(path) = uri_to_path(uri) else {
        return Some(fallback_idx.min(roots.len().saturating_sub(1)));
    };
    route_root_idx_for_path(roots, &path, fallback_idx)
}

/// Find a surviving workspace root that strictly covers `key` (by longest canonical root prefix,
/// falling back to indexed world containment — never returning an unrelated sibling root).
fn find_matching_surviving_root_idx(roots: &[ServerState], key: &Path) -> Option<usize> {
    let canon_key = canonical_key_tolerant(key);
    let mut best: Option<(usize, usize)> = None;
    for (idx, root) in roots.iter().enumerate() {
        if canon_key.starts_with(&root.canon_ws_root) {
            let depth = root.canon_ws_root.components().count();
            if best.is_none_or(|(_, best_d)| depth > best_d) {
                best = Some((idx, depth));
            }
        }
    }
    if let Some((idx, _)) = best {
        return Some(idx);
    }
    for (idx, root) in roots.iter().enumerate() {
        if root
            .engine
            .as_deref()
            .is_some_and(|e| world_contains_source_path(e.world(), &canon_key))
        {
            return Some(idx);
        }
    }
    None
}

/// Migrate a single open document and all associated per-document maps (`docs`, `uri_to_key`,
/// `open_texts`, `doc_versions`, `client_versions`, `syntax_diags`, `diag_uris`) from `from`
/// into `to`, bumping `to`'s overlay generation and scheduling a fresh syntax diagnostic pass.
fn migrate_open_doc_between_roots(
    from: &mut ServerState,
    to: &mut ServerState,
    key: &Path,
    scheduler: &QueryScheduler,
    connection: &Connection,
) {
    let Some(mut doc) = from.docs.remove(key) else {
        return;
    };
    let uri = doc.uri.clone();
    from.uri_to_key.remove(&uri);
    from.syntax_rt.remove_doc(key);
    scheduler.cancel_syntax_for_key(key);
    Arc::make_mut(&mut from.open_texts).remove(key);
    let old_ver = Arc::make_mut(&mut from.doc_versions).remove(key);
    let old_cver = Arc::make_mut(&mut from.client_versions).remove(key);
    let old_syntax_diags = from.syntax_diags.remove(&uri);
    let had_published_diags = from.diag_uris.remove(&uri);
    from.inactive_cfg_diags.remove(&uri);
    from.inactive_cfg_logged.remove(key);
    Arc::make_mut(&mut from.inactive_cfg_files).remove(key);
    from.dirty_overlay_stale = true;

    // Drop any cached OverlayFile tied to the old root's engine/cfg; preserve `line_index`.
    doc.parsed = None;
    let is_dirty = doc.is_dirty;
    let is_rs = is_rust_source_path(&doc.path);

    if to.docs.contains_key(key) {
        return;
    }

    Arc::make_mut(&mut to.open_texts).insert(key.to_path_buf(), Arc::clone(&doc.text));
    if let Some(v) = old_ver {
        Arc::make_mut(&mut to.doc_versions).insert(key.to_path_buf(), v);
        to.next_doc_version = to.next_doc_version.max(v.wrapping_add(1)).max(1);
    } else if is_dirty {
        let v = to.next_doc_version;
        to.next_doc_version = to.next_doc_version.wrapping_add(1).max(1);
        Arc::make_mut(&mut to.doc_versions).insert(key.to_path_buf(), v);
    }
    if let Some(cv) = old_cver {
        Arc::make_mut(&mut to.client_versions).insert(key.to_path_buf(), cv);
    }
    to.uri_to_key.insert(uri.clone(), key.to_path_buf());
    to.docs.insert(key.to_path_buf(), doc);

    to.dirty_overlay_stale = true;
    to.overlay_gen = to.overlay_gen.wrapping_add(1);

    if had_published_diags {
        to.diag_uris.insert(uri.clone());
    }
    if let Some(diags) = old_syntax_diags
        && to.syntax_diagnostics_enabled
    {
        to.syntax_diags.insert(uri.clone(), diags);
    }
    to.syntax_rt.last_checked_sig.remove(key);
    if to.syntax_diagnostics_enabled && is_rs {
        let now = Instant::now();
        to.syntax_rt.pending.insert(
            key.to_path_buf(),
            PendingSyntaxCheck {
                uri: uri.clone(),
                scheduled_at: now,
                due_at: now,
            },
        );
    }
    let (inactive_changed, log_msg) = refresh_inactive_cfg_for_doc(to, key);
    if had_published_diags || inactive_changed || to.syntax_diags.contains_key(&uri) {
        publish_effective_for_uri(connection, to, &uri);
    }
    if let Some(msg) = log_msg {
        let _ = connection
            .sender
            .send(Message::Notification(Notification::new(
                "window/logMessage".to_owned(),
                json!({ "type": 3, "message": msg }),
            )));
    }
}

fn shrink_idle_root(state: &mut ServerState) {
    state.syntax_rt.shrink_idle();
    state.syntax_diags.shrink_to_fit();
    state.inactive_cfg_diags.shrink_to_fit();
    state.inactive_cfg_logged.shrink_to_fit();
    Arc::make_mut(&mut state.inactive_cfg_files).shrink_to_fit();
    state.uri_to_key.shrink_to_fit();
    for doc in state.docs.values_mut() {
        if !doc.is_dirty {
            doc.parsed = None;
            doc.line_index = None;
        }
    }
    state.docs.shrink_to_fit();
    Arc::make_mut(&mut state.open_texts).shrink_to_fit();
    Arc::make_mut(&mut state.doc_versions).shrink_to_fit();
    Arc::make_mut(&mut state.client_versions).shrink_to_fit();
    state.indexed_file_sigs.shrink_to_fit();
    state.observed_disk_changes.clear();
    state.observed_disk_changes.shrink_to_fit();
    state.watcher_observed_sigs.clear();
    state.watcher_observed_sigs.shrink_to_fit();
    state.full_manifest_snapshot.shrink_to_fit();
    state.cargo_diags.shrink_to_fit();
    state.cargo_diag_doc_versions.shrink_to_fit();
    state.cargo_diag_client_versions.shrink_to_fit();
    state.cargo_diag_fingerprints.shrink_to_fit();
    state.diag_uris.shrink_to_fit();
    Arc::make_mut(&mut state.stale_disk_files).shrink_to_fit();
    Arc::make_mut(&mut state.stale_crate_dirs).shrink_to_fit();
    Arc::make_mut(&mut state.compiler_quick_fixes).shrink_to_fit();
    Arc::make_mut(&mut state.compiler_quick_fix_bindings).shrink_to_fit();
    if !state.docs.values().any(|d| d.is_dirty)
        && (!state.dirty_overlay.is_empty() || !state.dirty_docs_snapshot.is_empty())
    {
        state.dirty_overlay = Arc::new(DirtyOverlay::new());
        state.dirty_docs_snapshot = Arc::new(Vec::new());
        state.overlay_gen = state.overlay_gen.wrapping_add(1);
        state.dirty_overlay_stale = false;
    }
}

fn clear_root_published_diagnostics(connection: &Connection, root: &mut ServerState) {
    for uri in root.diag_uris.drain() {
        let _ = connection
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/publishDiagnostics".to_owned(),
                PublishDiagnosticsParams {
                    uri,
                    diagnostics: Vec::new(),
                },
            )));
    }
    root.cargo_diags.clear();
    root.syntax_diags.clear();
    root.inactive_cfg_diags.clear();
}

pub fn run_with_connection(connection: &Connection, config: LspConfig) -> io::Result<()> {
    let env_inlay = std::env::var("RSYM_INLAY_HINTS").unwrap_or_default();
    let default_inlay = !matches!(
        env_inlay.to_ascii_lowercase().as_str(),
        "off" | "0" | "false"
    );

    let (init_id, init_params) = connection
        .initialize_start()
        .map_err(|e| io::Error::other(format!("lsp initialize_start: {e}")))?;

    let (
        diag_enabled,
        check_cmd,
        syntax_diag_enabled,
        allow_proc_macros,
        inlay_hints_enabled,
        inlay_parameter_names,
        outline_active_only,
        init_cargo_cfg,
    ) = parse_init_options(&init_params, &config, default_inlay);
    let (max_references, max_incoming_calls) = parse_limit_init_options(&init_params);
    let initial_root_paths =
        resolve_workspace_roots(&init_params, config.manifest_path.as_deref())?;
    let client_caps = ClientCaps::from_init_params(&init_params);
    let supports_watch_dynamic = init_params
        .pointer("/capabilities/workspace/didChangeWatchedFiles/dynamicRegistration")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let idle_gc_enabled = default_idle_gc_enabled(&init_params);

    let server_capabilities = serde_json::to_value(build_capabilities(inlay_hints_enabled))
        .map_err(|e| io::Error::other(format!("serialize capabilities: {e}")))?;
    connection
        .initialize_finish(
            init_id,
            json!({
                "capabilities": server_capabilities,
                "serverInfo": {
                    "name": "rsym",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        )
        .map_err(|e| io::Error::other(format!("lsp initialize_finish: {e}")))?;

    let mut session_pending_reqs: FxHashMap<RequestId, ServerRequestKind> = FxHashMap::default();
    let mut watch_registration_failed = false;
    let mut session_inlay_refresh_seq = 0u64;
    if supports_watch_dynamic {
        let reg_id = RequestId::from("rsym-watch-files".to_owned());
        let reg_req = Request::new(
            reg_id.clone(),
            "client/registerCapability".to_owned(),
            json!({
                "registrations": [{
                    "id": "rsym-watch-rs-cargo",
                    "method": "workspace/didChangeWatchedFiles",
                    "registerOptions": {
                        "watchers": [
                            { "globPattern": "**/*.rs" },
                            { "globPattern": "**/Cargo.toml" },
                            { "globPattern": "**/Cargo.lock" },
                            { "globPattern": "**/rust-toolchain" },
                            { "globPattern": "**/rust-toolchain.toml" },
                            { "globPattern": "**/.rsym.toml" },
                            { "globPattern": "**/rust-project.json" }
                        ]
                    }
                }]
            }),
        );
        session_pending_reqs.insert(reg_id, ServerRequestKind::RegisterCapability);
        let _ = connection.sender.send(Message::Request(reg_req));
    }

    let shards_dir = config
        .shards_dir
        .clone()
        .unwrap_or_else(default_global_shards_dir);
    let mut session_defaults = SessionDefaults {
        shards_dir,
        include_std: config.include_std,
        explicit_include_std: (!config.include_std).then_some(false),
        diag_enabled,
        check_cmd,
        syntax_diag_enabled,
        allow_proc_macros,
        diagnostics_forced_off: config.diagnostics_forced_off,
        syntax_diagnostics_forced_off: config.syntax_diagnostics_forced_off,
        proc_macros_forced_off: config.proc_macros_forced_off,
        init_cargo_cfg: init_cargo_cfg.clone(),
        explicit_cargo_override: !init_cargo_cfg.is_default(),
        threads: config.threads,
        isolate_indexer: config.isolate_indexer,
        inlay_hints_enabled,
        inlay_parameter_names,
        outline_active_only,
        max_references,
        max_incoming_calls,
        client_caps: client_caps.clone(),
        work_done_progress_active: client_caps.work_done_progress,
        idle_gc_enabled,
    };

    let multi_initial = initial_root_paths.len() > 1;
    let mut next_root_id = 1u64;
    let mut roots: Vec<ServerState> = Vec::with_capacity(initial_root_paths.len().max(1));
    let mut initial_fresh_flags: Vec<bool> = Vec::with_capacity(initial_root_paths.len());
    for ws_root in initial_root_paths {
        let root_id = next_root_id;
        next_root_id += 1;
        let explicit_manifest = (!multi_initial)
            .then_some(config.manifest_path.as_deref())
            .flatten();
        let explicit_world = (!multi_initial)
            .then_some(config.world_path.as_deref())
            .flatten();
        let token = if multi_initial {
            format!("{PROGRESS_TOKEN}/{root_id}")
        } else {
            PROGRESS_TOKEN.to_owned()
        };
        let (root_state, is_fresh) = init_workspace_root_state(
            root_id,
            ws_root,
            explicit_manifest,
            explicit_world,
            &session_defaults,
            token,
        );
        roots.push(root_state);
        initial_fresh_flags.push(is_fresh);
    }
    let mut last_active_root_idx: usize = 0;
    let mut last_activity = Instant::now();
    let mut idle_purged = false;

    // Reclaim transient startup allocations (`plan.bin`/`plan.json` parse, `world.ridx.stamp`
    // audit, `rustc --print cfg`, and `initialize` JSON) on the main thread before serving queries.
    mimalloc_collect();

    let (index_tx, index_rx): (Sender<IndexDone>, Receiver<IndexDone>) =
        crossbeam_channel::unbounded();
    let (diag_tx, diag_rx): (Sender<DiagnosticsBatch>, Receiver<DiagnosticsBatch>) =
        crossbeam_channel::unbounded();
    let (syntax_tx, syntax_rx): (Sender<SyntaxCheckResult>, Receiver<SyntaxCheckResult>) =
        crossbeam_channel::unbounded();

    // Single bounded query worker with 3-tier priority scheduling + cooperative Stage 2 preemption:
    // keeps interactive High-priority requests (F12, Hover, Completion, SigHelp) sub-15 ms during
    // heavy Call Hierarchy / References WITHOUT spawning extra worker threads or mimalloc arenas.
    let scheduler = Arc::new(QueryScheduler::new());
    let worker_sched = Arc::clone(&scheduler);
    let (resp_tx, resp_rx): (Sender<QueryResp>, Receiver<QueryResp>) =
        crossbeam_channel::unbounded();
    struct ActiveCancel {
        flag: Arc<AtomicBool>,
        method: String,
        doc_uri: Option<String>,
    }
    let mut active_cancels: FxHashMap<RequestId, ActiveCancel> = FxHashMap::default();

    let query_worker = std::thread::Builder::new()
        .name("rsym-query-worker".into())
        .spawn(move || {
            let mut heavy_since_purge = 0u32;
            let mut queries_since_purge = 0u32;
            let mut pending_delayed_free_flush = false;
            let mut paused_bg: Option<Box<PausedBgJob>> = None;
            let mut overlay_cache = WorkerOverlayCache::default();
            loop {
                match worker_sched.pop_next(paused_bg.is_some()) {
                    NextWork::Shutdown => break,
                    NextWork::PurgeAllocator(engs, retired, retired_roots) => {
                        for rid in retired_roots {
                            overlay_cache.remove_root(rid);
                        }
                        drop(retired);
                        overlay_cache.clear_idle();
                        for eng in engs {
                            eng.advise_idle_cold();
                        }
                        release_parser_scratch();
                        mimalloc_collect();
                        mimalloc_collect();
                        worker_sched
                            .worker_purge_done
                            .store(true, Ordering::Release);
                        heavy_since_purge = 0;
                        queries_since_purge = 0;
                    }
                    NextWork::TrimWorkerHeap(retired, retired_roots) => {
                        for rid in retired_roots {
                            overlay_cache.remove_root(rid);
                        }
                        drop(retired);
                        release_parser_scratch();
                        mimalloc_collect();
                        heavy_since_purge = 0;
                        queries_since_purge = 0;
                    }
                    NextWork::SyntaxCheck(task) => {
                        if task.canceled.load(Ordering::Relaxed) {
                            drop(task);
                            continue;
                        }
                        let text_len = task.text.len();
                        let edition = task.edition;
                        let diags = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            compute_syntax_diagnostics(&task.text, edition)
                        }))
                        .unwrap_or_default();
                        let was_canceled = task.canceled.load(Ordering::Relaxed);
                        let root_id = task.root_id;
                        let key = task.key;
                        let uri = task.uri;
                        let doc_ver = task.doc_ver;
                        let content_sig = task.content_sig;
                        drop(task.text);
                        if text_len >= SYNTAX_DIAG_COLLECT_MIN_BYTES
                            && !worker_sched.has_pending_interactive()
                        {
                            release_parser_scratch();
                            mimalloc_collect();
                        }
                        if was_canceled {
                            continue;
                        }
                        if syntax_tx
                            .send(SyntaxCheckResult {
                                root_id,
                                key,
                                uri,
                                doc_ver,
                                content_sig,
                                diagnostics: diags,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    NextWork::ResumePausedBg => {
                        if let Some(mut bg) = paused_bg.take() {
                            let bg_id = bg.id.clone();
                            let high_pending = &worker_sched.high_pending;
                            let step_res =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                                    if bg.step(high_pending) {
                                        let qr = bg.into_response();
                                        StartedJob::Done(qr.resp, qr.log_notice)
                                    } else {
                                        StartedJob::Paused(bg)
                                    }
                                }));
                            match step_res {
                                Ok(StartedJob::Done(resp, log_notice)) => {
                                    if resp_tx
                                        .send(QueryResp {
                                            id: bg_id,
                                            resp,
                                            log_notice,
                                        })
                                        .is_err()
                                    {
                                        break;
                                    }
                                    heavy_since_purge += 1;
                                    queries_since_purge += 1;
                                    if heavy_since_purge >= WORKER_PURGE_EVERY_HEAVY
                                        && !worker_sched.has_pending_interactive()
                                    {
                                        release_parser_scratch();
                                        mimalloc_collect();
                                        heavy_since_purge = 0;
                                        queries_since_purge = 0;
                                    }
                                }
                                Ok(StartedJob::Paused(bg)) => {
                                    paused_bg = Some(bg);
                                }
                                Err(_) => {
                                    eprintln!("rsym-lsp: recovered from panic in background query");
                                    let err_resp = Response::new_err(
                                        bg_id.clone(),
                                        ErrorCode::InternalError as i32,
                                        "internal query error".to_owned(),
                                    );
                                    if resp_tx
                                        .send(QueryResp {
                                            id: bg_id,
                                            resp: err_resp,
                                            log_notice: None,
                                        })
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    NextWork::Run(job) => {
                        let id = job.req.id.clone();
                        let heavy = matches!(
                            job.req.method.as_str(),
                            "textDocument/references"
                                | "textDocument/inlayHint"
                                | "textDocument/hover"
                                | "callHierarchy/incomingCalls"
                                | "callHierarchy/outgoingCalls"
                        );
                        let engine_for_trim = job.snapshot.engine.clone();
                        let max_open_bytes = job
                            .snapshot
                            .open_texts
                            .values()
                            .map(|s| s.len())
                            .max()
                            .unwrap_or(0);
                        let run_res =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                start_or_run_job(
                                    *job,
                                    &worker_sched.high_pending,
                                    &mut overlay_cache,
                                )
                            }));
                        match run_res {
                            Ok(StartedJob::Done(resp, log_notice)) => {
                                let is_large_resp = resp
                                    .result
                                    .as_ref()
                                    .and_then(|v| v.get("items"))
                                    .and_then(Value::as_array)
                                    .is_some_and(|a| a.len() >= 128);
                                if resp_tx
                                    .send(QueryResp {
                                        id,
                                        resp,
                                        log_notice,
                                    })
                                    .is_err()
                                {
                                    break;
                                }
                                let evicted_huge = engine_for_trim
                                    .as_ref()
                                    .is_some_and(|e| e.evict_huge_external_mod_trees());
                                queries_since_purge += 1;
                                if heavy {
                                    heavy_since_purge += 1;
                                }
                                let flush_delayed = std::mem::replace(
                                    &mut pending_delayed_free_flush,
                                    is_large_resp,
                                );
                                if !worker_sched.has_pending_interactive()
                                    && (evicted_huge
                                        || flush_delayed
                                        || (max_open_bytes >= WORKER_LARGE_DOC_PURGE_BYTES
                                            && queries_since_purge >= WORKER_PURGE_EVERY_LARGE_DOC)
                                        || heavy_since_purge >= WORKER_PURGE_EVERY_HEAVY
                                        || queries_since_purge >= WORKER_PURGE_EVERY_QUERIES)
                                {
                                    release_parser_scratch();
                                    mimalloc_collect();
                                    heavy_since_purge = 0;
                                    queries_since_purge = 0;
                                }
                            }
                            Ok(StartedJob::Paused(bg)) => {
                                paused_bg = Some(bg);
                            }
                            Err(_) => {
                                eprintln!("rsym-lsp: recovered from panic in query worker");
                                let err_resp = Response::new_err(
                                    id.clone(),
                                    ErrorCode::InternalError as i32,
                                    "internal query error".to_owned(),
                                );
                                if resp_tx
                                    .send(QueryResp {
                                        id,
                                        resp: err_resp,
                                        log_notice: None,
                                    })
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        })
        .map_err(|e| io::Error::other(format!("spawn query worker: {e}")))?;

    for (root, is_fresh) in roots.iter_mut().zip(initial_fresh_flags) {
        start_root_initial_indexing(connection, root, is_fresh, &index_tx, &diag_tx);
    }

    let tick = crossbeam_channel::tick(Duration::from_secs(2));
    let never_rx: crossbeam_channel::Receiver<Instant> = crossbeam_channel::never();

    loop {
        let syntax_timer = roots
            .iter()
            .filter(|r| r.syntax_diagnostics_enabled)
            .filter_map(|r| next_syntax_check_wait(&r.syntax_rt.pending))
            .min()
            .map(crossbeam_channel::after)
            .unwrap_or_else(|| never_rx.clone());
        let retry_timer = roots
            .iter()
            .filter(|r| !r.indexing_in_flight && r.engine_state != EngineState::Full)
            .filter_map(|r| r.next_retry_at)
            .min()
            .map(|due| crossbeam_channel::after(due.saturating_duration_since(Instant::now())))
            .unwrap_or_else(|| never_rx.clone());

        select! {
            recv(connection.receiver) -> msg => {
                let Ok(msg) = msg else {
                    break;
                };
                last_activity = Instant::now();
                idle_purged = false;
                for r in &mut roots {
                    r.last_activity = last_activity;
                    r.idle_purged = false;
                }
                match msg {
                    Message::Request(req) => {
                        if connection.handle_shutdown(&req).map_err(|e| io::Error::other(e.to_string()))? {
                            break;
                        }
                        if req.method == "workspace/executeCommand" {
                            let cmd = req
                                .params
                                .get("command")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let resp = match cmd {
                                CMD_RETRY_INDEX | CMD_RELOAD_WORKSPACE => {
                                    let target_uri = req
                                        .params
                                        .pointer("/arguments/0")
                                        .and_then(Value::as_str);
                                    if let Some(uri) = target_uri
                                        && let Some(idx) =
                                            route_root_idx_for_uri(&roots, uri, last_active_root_idx)
                                    {
                                        handle_execute_command(connection, &mut roots[idx], req, &index_tx)
                                    } else if roots.is_empty() {
                                        Response::new_ok(req.id, json!({ "status": "no_workspace" }))
                                    } else {
                                        let mut scheduled = false;
                                        for r in &mut roots {
                                            r.retry_attempt = 0;
                                            r.next_retry_at = None;
                                            if r.manifest_path.is_file() {
                                                scheduled = true;
                                                if !r.indexing_in_flight {
                                                    spawn_background_index(connection, r, &index_tx, false);
                                                } else {
                                                    r.pending_trailing_reindex = true;
                                                }
                                            }
                                        }
                                        Response::new_ok(
                                            req.id,
                                            json!({ "status": if scheduled { "scheduled" } else { "manifest_missing" } }),
                                        )
                                    }
                                }
                                CMD_ENABLE_FEATURE => {
                                    let target_uri = req
                                        .params
                                        .get("arguments")
                                        .and_then(Value::as_array)
                                        .filter(|a| a.len() >= 2)
                                        .and_then(|a| a[0].as_str());
                                    let idx_opt = match target_uri {
                                        Some(u) => route_root_idx_for_uri(&roots, u, last_active_root_idx),
                                        None => (!roots.is_empty())
                                            .then(|| last_active_root_idx.min(roots.len().saturating_sub(1))),
                                    };
                                    if let Some(idx) = idx_opt {
                                        let resp = handle_execute_command(
                                            connection,
                                            &mut roots[idx],
                                            req,
                                            &index_tx,
                                        );
                                        if roots[idx].diag_runner.is_enabled()
                                            && roots[idx].manifest_path.is_file()
                                        {
                                            let (dv, cv) = capture_cargo_diag_doc_state(&roots[idx]);
                                            let _ = roots[idx].diag_runner.trigger_with_doc_state(
                                                diag_tx.clone(),
                                                dv,
                                                cv,
                                            );
                                        }
                                        resp
                                    } else {
                                        Response::new_ok(req.id, json!({ "status": "no_workspace" }))
                                    }
                                }
                                _ => Response::new_err(
                                    req.id,
                                    ErrorCode::InvalidParams as i32,
                                    format!("unsupported command: {cmd}"),
                                ),
                            };
                            let _ = connection.sender.send(Message::Response(resp));
                            continue;
                        }

                        if roots.is_empty() {
                            let empty_val = match req.method.as_str() {
                                "workspace/symbol"
                                | "textDocument/references"
                                | "textDocument/documentHighlight"
                                | "textDocument/inlayHint"
                                | "textDocument/documentSymbol"
                                | "textDocument/foldingRange"
                                | "textDocument/selectionRange"
                                | "textDocument/codeAction"
                                | "textDocument/codeLens"
                                | "callHierarchy/incomingCalls"
                                | "callHierarchy/outgoingCalls"
                                | "experimental/runnables" => json!([]),
                                "textDocument/completion" => {
                                    json!({ "isIncomplete": false, "items": [] })
                                }
                                _ => Value::Null,
                            };
                            let _ = connection
                                .sender
                                .send(Message::Response(Response::new_ok(req.id, empty_val)));
                            continue;
                        }

                        let req_target_uri = extract_request_doc_uri(&req.method, &req.params);
                        let root_idx = match req_target_uri {
                            Some(uri) => {
                                route_root_idx_for_uri(&roots, uri, last_active_root_idx)
                                    .unwrap_or(0)
                            }
                            None => last_active_root_idx.min(roots.len().saturating_sub(1)),
                        };
                        last_active_root_idx = root_idx;

                        let cancel = Arc::new(AtomicBool::new(false));
                        let req_id = req.id.clone();
                        let priority = classify_priority(&req.method);
                        if priority == QueryPriority::High {
                            roots[root_idx].syntax_rt.last_interactive_at = Some(Instant::now());
                        }
                        let doc_uri = if is_superseded_on_edit(&req.method) {
                            req.params
                                .pointer("/textDocument/uri")
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        } else {
                            None
                        };
                        active_cancels.insert(
                            req_id.clone(),
                            ActiveCancel {
                                flag: Arc::clone(&cancel),
                                method: req.method.clone(),
                                doc_uri: doc_uri.clone(),
                            },
                        );

                        let mut snapshot = if is_pure_text_request(&req.method) {
                            build_text_snapshot(&roots[root_idx])
                        } else {
                            if let Some(retired) = maybe_reload_external_world(&mut roots[root_idx]) {
                                scheduler.request_worker_trim(Some(retired));
                                refresh_all_open_inactive_cfg(connection, &mut roots[root_idx]);
                            }
                            build_lightweight_query_snapshot(&mut roots[root_idx])
                        };
                        if req.method == "workspace/symbol" && roots.len() > 1 {
                            for (idx, r) in roots.iter_mut().enumerate() {
                                if idx == root_idx {
                                    continue;
                                }
                                if let Some(retired) = maybe_reload_external_world(r) {
                                    scheduler.request_worker_trim(Some(retired));
                                    refresh_all_open_inactive_cfg(connection, r);
                                }
                                if let Some(ref eng) = r.engine {
                                    snapshot.extra_workspace_engines.push(Arc::clone(eng));
                                }
                            }
                        }
                        let job = QueryJob {
                            req,
                            snapshot,
                            cancel,
                            priority,
                            doc_uri,
                        };
                        if let Err(err) = scheduler.try_push(job) {
                            active_cancels.remove(&req_id);
                            let resp = Response::new_err(
                                req_id,
                                ErrorCode::ServerErrorStart as i32,
                                format!("query queue saturated: {err}"),
                            );
                            let _ = connection.sender.send(Message::Response(resp));
                        }
                    }
                    Message::Notification(not) => {
                        if not.method == "$/cancelRequest" {
                            if let Ok(p) = serde_json::from_value::<CancelParams>(not.params) {
                                if scheduler.cancel_queued_by_id(&p.id) {
                                    active_cancels.remove(&p.id);
                                    let resp = Response::new_err(
                                        p.id,
                                        ErrorCode::RequestCanceled as i32,
                                        "request canceled".to_owned(),
                                    );
                                    let _ = connection.sender.send(Message::Response(resp));
                                } else if let Some(entry) = active_cancels.get(&p.id) {
                                    entry.flag.store(true, Ordering::Relaxed);
                                }
                            }
                            continue;
                        }
                        if not.method == "workspace/didChangeWorkspaceFolders" {
                            if let Ok(p) =
                                serde_json::from_value::<DidChangeWorkspaceFoldersParams>(not.params)
                            {
                                // 1. Detach departed workspace folders first (defer teardown until
                                //    surviving/added roots are known so open unsaved buffers can
                                //    migrate cleanly instead of being dropped!).
                                let mut departed_roots: Vec<ServerState> = Vec::new();
                                for folder in p.event.removed {
                                    let Some(rem_path) = uri_to_path(&folder.uri) else {
                                        continue;
                                    };
                                    let rem_canon = canonical_key_tolerant(&rem_path);
                                    if let Some(pos) =
                                        roots.iter().position(|r| r.canon_ws_root == rem_canon)
                                    {
                                        departed_roots.push(roots.remove(pos));
                                    }
                                }
                                // 2. Add new workspace folders cleanly (independent config/world/overlay).
                                for folder in p.event.added {
                                    let Some(add_path) = uri_to_path(&folder.uri) else {
                                        continue;
                                    };
                                    let add_canon = canonical_key_tolerant(&add_path);
                                    if roots.iter().any(|r| r.canon_ws_root == add_canon) {
                                        continue;
                                    }
                                    let root_id = next_root_id;
                                    next_root_id += 1;
                                    let token = format!("{PROGRESS_TOKEN}/{root_id}");
                                    let (mut new_root, is_fresh) = init_workspace_root_state(
                                        root_id,
                                        add_path,
                                        None,
                                        None,
                                        &session_defaults,
                                        token,
                                    );
                                    // Migrate any already-open documents whose longest-prefix match
                                    // is now this newly added root.
                                    let new_depth = new_root.canon_ws_root.components().count();
                                    for old_root in &mut roots {
                                        let old_depth = old_root.canon_ws_root.components().count();
                                        let move_keys: Vec<PathBuf> = old_root
                                            .docs
                                            .keys()
                                            .filter(|k| {
                                                k.starts_with(&new_root.canon_ws_root)
                                                    && (!k.starts_with(&old_root.canon_ws_root)
                                                        || new_depth > old_depth)
                                            })
                                            .cloned()
                                            .collect();
                                        for k in move_keys {
                                            migrate_open_doc_between_roots(
                                                old_root,
                                                &mut new_root,
                                                &k,
                                                &scheduler,
                                                connection,
                                            );
                                        }
                                    }
                                    start_root_initial_indexing(
                                        connection,
                                        &mut new_root,
                                        is_fresh,
                                        &index_tx,
                                        &diag_tx,
                                    );
                                    roots.push(new_root);
                                }
                                // 3. Migrate open documents from each departed root into any
                                //    matching surviving root (e.g. enclosing parent root) BEFORE
                                //    dropping its ServerState and clearing remaining diagnostics.
                                for mut removed in departed_roots {
                                    let open_keys: Vec<PathBuf> =
                                        removed.docs.keys().cloned().collect();
                                    for k in open_keys {
                                        if let Some(target_idx) =
                                            find_matching_surviving_root_idx(&roots, &k)
                                        {
                                            migrate_open_doc_between_roots(
                                                &mut removed,
                                                &mut roots[target_idx],
                                                &k,
                                                &scheduler,
                                                connection,
                                            );
                                        }
                                    }
                                    removed.diag_runner.cancel_active();
                                    scheduler.cancel_syntax_for_root(removed.root_id);
                                    clear_root_published_diagnostics(connection, &mut removed);
                                    let retired_eng = removed.engine.take();
                                    scheduler.retire_root(removed.root_id, retired_eng);
                                    cleanup_degraded_world(&mut removed.active_degraded_world);
                                }
                                if last_active_root_idx >= roots.len() {
                                    last_active_root_idx = 0;
                                }
                            }
                            continue;
                        }
                        if not.method == "workspace/didChangeConfiguration" {
                            let mut any_refresh_inlay = false;
                            let params_val = not.params;
                            for r in &mut roots {
                                let trigger = handle_did_change_configuration(r, params_val.clone());
                                if trigger.cancel_all_syntax {
                                    scheduler.cancel_syntax_for_root(r.root_id);
                                }
                                for uri in trigger.republish_diag_uris {
                                    publish_effective_for_uri(connection, r, &uri);
                                }
                                if trigger.refresh_inlay_hints {
                                    any_refresh_inlay = true;
                                }
                                if trigger.reindex && r.manifest_path.is_file() {
                                    r.retry_attempt = 0;
                                    r.next_retry_at = None;
                                    if !r.indexing_in_flight {
                                        spawn_background_index(connection, r, &index_tx, false);
                                    } else {
                                        r.pending_trailing_reindex = true;
                                    }
                                }
                                if trigger.diagnostics
                                    && r.diag_runner.is_enabled()
                                    && r.manifest_path.is_file()
                                {
                                    let (dv, cv) = capture_cargo_diag_doc_state(r);
                                    let _ = r
                                        .diag_runner
                                        .trigger_with_doc_state(diag_tx.clone(), dv, cv);
                                }
                            }
                            // Sync session defaults (including Cargo target/features) directly from
                            // the configuration payload so workspace folders added later inherit
                            // them even if `roots` is currently empty.
                            apply_did_change_configuration_to_session_defaults(
                                &mut session_defaults,
                                &params_val,
                            );
                            if any_refresh_inlay && client_caps.inlay_hint_refresh_support {
                                session_inlay_refresh_seq += 1;
                                let req_id = RequestId::from(format!(
                                    "rsym-inlay-refresh-{session_inlay_refresh_seq}"
                                ));
                                if session_pending_reqs.len() >= 128 {
                                    session_pending_reqs
                                        .retain(|_, k| *k == ServerRequestKind::RegisterCapability);
                                }
                                session_pending_reqs
                                    .insert(req_id.clone(), ServerRequestKind::InlayHintRefresh);
                                let _ = connection.sender.send(Message::Request(Request::new(
                                    req_id,
                                    "workspace/inlayHint/refresh".to_owned(),
                                    Value::Null,
                                )));
                            }
                            continue;
                        }
                        if not.method == "workspace/didChangeWatchedFiles" {
                            if let Ok(p) =
                                serde_json::from_value::<DidChangeWatchedFilesParams>(not.params)
                            {
                                let mut per_root_changes: FxHashMap<usize, Vec<crate::proto::FileEvent>> =
                                    FxHashMap::default();
                                for ev in p.changes {
                                    if let Some(idx) =
                                        route_root_idx_for_uri(&roots, &ev.uri, last_active_root_idx)
                                    {
                                        per_root_changes.entry(idx).or_default().push(ev);
                                    }
                                }
                                for (idx, changes) in per_root_changes {
                                    let r = &mut roots[idx];
                                    if record_watched_file_changes(r, &changes) && r.manifest_path.is_file() {
                                        r.retry_attempt = 0;
                                        r.next_retry_at = None;
                                        if !r.indexing_in_flight {
                                            spawn_background_index(connection, r, &index_tx, false);
                                        } else {
                                            r.pending_trailing_reindex = true;
                                        }
                                        if r.diag_runner.is_enabled() {
                                            let (dv, cv) = capture_cargo_diag_doc_state(r);
                                            let _ = r.diag_runner.trigger_with_doc_state(
                                                diag_tx.clone(),
                                                dv,
                                                cv,
                                            );
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        if not.method == "textDocument/didChange"
                            && let Some(uri) = not
                                .params
                                .pointer("/textDocument/uri")
                                .and_then(Value::as_str)
                        {
                            for evicted_id in scheduler.cancel_stale_for_uri(uri) {
                                active_cancels.remove(&evicted_id);
                                let resp = Response::new_err(
                                    evicted_id,
                                    ErrorCode::RequestCanceled as i32,
                                    "request canceled".to_owned(),
                                );
                                let _ = connection.sender.send(Message::Response(resp));
                            }
                            for entry in active_cancels.values() {
                                if is_superseded_on_edit(&entry.method)
                                    && entry.doc_uri.as_deref() == Some(uri)
                                {
                                    entry.flag.store(true, Ordering::Relaxed);
                                }
                            }
                        }

                        let target_uri = not
                            .params
                            .pointer("/textDocument/uri")
                            .and_then(Value::as_str);
                        let Some(root_idx) = target_uri
                            .and_then(|u| route_root_idx_for_uri(&roots, u, last_active_root_idx))
                            .or_else(|| {
                                (!roots.is_empty())
                                    .then(|| last_active_root_idx.min(roots.len().saturating_sub(1)))
                            })
                        else {
                            continue;
                        };
                        last_active_root_idx = root_idx;
                        let r = &mut roots[root_idx];
                        let trigger = handle_notification(r, not);
                        if trigger.cancel_all_syntax {
                            scheduler.cancel_syntax_for_root(r.root_id);
                        } else if let Some(changed_key) = trigger.cancel_syntax_key {
                            scheduler.cancel_syntax_for_key(&changed_key);
                        }
                        if let Some(opened_key) = trigger.opened_doc_key {
                            let (changed, log_msg) = refresh_inactive_cfg_for_doc(r, &opened_key);
                            if changed
                                && let Some(uri) = r.docs.get(&opened_key).map(|d| d.uri.clone())
                            {
                                publish_effective_for_uri(connection, r, &uri);
                            }
                            if let Some(msg) = log_msg {
                                let _ = connection.sender.send(Message::Notification(
                                    Notification::new(
                                        "window/logMessage".to_owned(),
                                        json!({ "type": 3, "message": msg }),
                                    ),
                                ));
                            }
                        }
                        if let Some((closed_key, closed_uri, closed_bytes)) = trigger.closed_doc {
                            scheduler.cancel_syntax_for_key(&closed_key);
                            let had_syntax = r.syntax_diags.remove(&closed_uri).is_some();
                            let had_inactive = r.inactive_cfg_diags.remove(&closed_uri).is_some();
                            if had_syntax || had_inactive {
                                publish_effective_for_uri(connection, r, &closed_uri);
                            }
                            if closed_bytes >= WORKER_CLOSE_TRIM_MIN_BYTES || r.docs.is_empty() {
                                scheduler.request_worker_trim(None);
                            }
                        }
                        for uri in trigger.republish_diag_uris {
                            publish_effective_for_uri(connection, r, &uri);
                        }
                        if trigger.reindex && r.manifest_path.is_file() {
                            r.retry_attempt = 0;
                            r.next_retry_at = None;
                            if !r.indexing_in_flight {
                                spawn_background_index(connection, r, &index_tx, false);
                            } else {
                                r.pending_trailing_reindex = true;
                            }
                        }
                        // Deliverable 5: Skip dirty-doc disk re-reading (`capture_cargo_diag_doc_state`)
                        // completely when Cargo diagnostics are disabled!
                        if trigger.diagnostics
                            && r.diag_runner.is_enabled()
                            && r.manifest_path.is_file()
                        {
                            let (dv, cv) = capture_cargo_diag_doc_state(r);
                            let _ = r
                                .diag_runner
                                .trigger_with_doc_state(diag_tx.clone(), dv, cv);
                        }
                    }
                    Message::Response(resp) => {
                        if let Some(kind) = session_pending_reqs.remove(&resp.id) {
                            if let Some(err) = resp.error
                                && kind == ServerRequestKind::RegisterCapability
                            {
                                watch_registration_failed = true;
                                for r in &mut roots {
                                    r.watch_registration_failed = true;
                                }
                                eprintln!(
                                    "rsym-lsp: client rejected dynamic file-watcher registration ({}: {})",
                                    err.code, err.message
                                );
                            }
                        } else {
                            let mut progress_rejected = false;
                            for r in &mut roots {
                                if r.pending_server_reqs.contains_key(&resp.id) {
                                    handle_server_request_response(r, resp);
                                    if !r.work_done_progress_active {
                                        progress_rejected = true;
                                    }
                                    break;
                                }
                            }
                            if progress_rejected {
                                session_defaults.work_done_progress_active = false;
                                for r in &mut roots {
                                    r.work_done_progress_active = false;
                                }
                            }
                        }
                    }
                }
            }
            recv(resp_rx) -> item => {
                if let Ok(qr) = item {
                    active_cancels.remove(&qr.id);
                    let _ = connection.sender.send(Message::Response(qr.resp));
                    for r in &mut roots {
                        if let Some(ref eng) = r.engine
                            && eng.missing_shard_count() > 0
                        {
                            eng.reset_missing_shard_count();
                            if r.manifest_path.is_file()
                                && r.next_retry_at.is_none_or(|t| Instant::now() >= t)
                            {
                                if !r.indexing_in_flight {
                                    spawn_background_index(connection, r, &index_tx, false);
                                } else {
                                    r.pending_trailing_reindex = true;
                                }
                            }
                        }
                    }
                    if let Some(msg) = qr.log_notice {
                        let _ = connection.sender.send(Message::Notification(Notification::new(
                            "window/logMessage".to_owned(),
                            json!({
                                "type": 2,
                                "message": msg,
                            }),
                        )));
                    }
                }
            }
            recv(syntax_timer) -> _ => {
                let busy = !active_cancels.is_empty();
                for r in &mut roots {
                    dispatch_due_syntax_checks(r, &scheduler, busy);
                }
            }
            recv(syntax_rx) -> res => {
                if let Ok(res) = res
                    && let Some(r) = roots.iter_mut().find(|r| r.root_id == res.root_id)
                {
                    handle_syntax_check_result(connection, r, res);
                }
            }
            recv(retry_timer) -> _ => {
                let now = Instant::now();
                for r in &mut roots {
                    if !r.indexing_in_flight
                        && r.engine_state != EngineState::Full
                        && r.manifest_path.is_file()
                        && r.next_retry_at.is_some_and(|due| due <= now)
                    {
                        r.next_retry_at = None;
                        r.retry_attempt = r.retry_attempt.saturating_add(1);
                        spawn_background_index(connection, r, &index_tx, false);
                    }
                }
            }
            recv(index_rx) -> done => {
                if let Ok(done) = done {
                    if let Some(r) = roots.iter_mut().find(|r| r.root_id == done.root_id) {
                        r.indexing_in_flight = false;
                        // Ignore stale out-of-order completion from an earlier index generation.
                        if done.index_gen == r.index_gen {
                            let outcome = handle_index_done(connection, r, done.result);
                            if outcome.retired_engine.is_some() {
                                scheduler.request_worker_trim(outcome.retired_engine);
                            }
                            if outcome.effective_cfg_changed
                                && r.diag_runner.is_enabled()
                                && r.manifest_path.is_file()
                            {
                                let (dv, cv) = capture_cargo_diag_doc_state(r);
                                let _ = r
                                    .diag_runner
                                    .trigger_with_doc_state(diag_tx.clone(), dv, cv);
                            }
                        } else if let Ok(ok) = done.result
                            && let Some(p) = ok.degraded_world_path
                        {
                            let _ = fs::remove_file(p);
                        }
                        mimalloc_collect();
                        if r.pending_trailing_reindex && r.manifest_path.is_file() {
                            r.pending_trailing_reindex = false;
                            spawn_background_index(connection, r, &index_tx, false);
                        }
                    } else if let Ok(ok) = done.result
                        && let Some(p) = ok.degraded_world_path
                    {
                        let _ = fs::remove_file(p);
                    }
                }
            }
            recv(diag_rx) -> batch => {
                if let Ok(batch) = batch
                    && let Some(r) = roots.iter_mut().find(|r| r.root_id == batch.root_id)
                    && batch.generation >= r.last_diag_gen
                    && batch.generation >= r.diag_runner.latest_requested_generation()
                {
                    handle_cargo_diagnostics_batch(connection, r, batch);
                }
            }
            recv(tick) -> _ => {
                if scheduler.worker_purge_done.swap(false, Ordering::AcqRel) {
                    release_parser_scratch();
                    mimalloc_collect();
                    mimalloc_collect();
                }
                let fallback_watch = !supports_watch_dynamic || watch_registration_failed;
                for r in &mut roots {
                    if let Some(retired) = maybe_reload_external_world(r) {
                        scheduler.request_worker_trim(Some(retired));
                        refresh_all_open_inactive_cfg(connection, r);
                    }
                    if fallback_watch && poll_fallback_watched_files(r) {
                        r.retry_attempt = 0;
                        r.next_retry_at = None;
                        if !r.indexing_in_flight {
                            spawn_background_index(connection, r, &index_tx, false);
                        } else {
                            r.pending_trailing_reindex = true;
                        }
                        if r.diag_runner.is_enabled() && r.manifest_path.is_file() {
                            let (dv, cv) = capture_cargo_diag_doc_state(r);
                            let _ = r
                                .diag_runner
                                .trigger_with_doc_state(diag_tx.clone(), dv, cv);
                        }
                    }
                }
                let any_indexing = roots.iter().any(|r| r.indexing_in_flight);
                let any_pending_syntax = roots.iter().any(|r| !r.syntax_rt.pending.is_empty());
                if !idle_purged
                    && !any_indexing
                    && active_cancels.is_empty()
                    && !any_pending_syntax
                    && last_activity.elapsed() >= IDLE_PURGE_AFTER
                {
                    active_cancels.shrink_to_fit();
                    let mut live_engines = Vec::with_capacity(roots.len());
                    let min_age = idle_gc_min_age_secs();
                    for r in &mut roots {
                        shrink_idle_root(r);
                        if let Some(ref eng) = r.engine {
                            live_engines.push(Arc::clone(eng));
                        }
                        // Deliverable 5: Safe workspace-local orphan shard/lock cleanup strictly
                        // inside the workspace's own default version dir (never runs on explicit
                        // `--world` overrides, unverified dirs, active snapshots, held locks,
                        // other version dirs, or global CAS).
                        if r.idle_gc_enabled
                            && !r.explicit_world_override
                            && r.engine_state == EngineState::Full
                            && !r.indexing_in_flight
                            && is_owned_idle_gc_world_path(&r.world_path, &r.ws_root)
                            && r.last_idle_gc_at
                                .is_none_or(|t| t.elapsed() >= IDLE_GC_COOLDOWN)
                        {
                            let _ = run_safe_idle_workspace_orphan_gc(
                                &r.world_path,
                                &r.ws_root,
                                r.active_degraded_world.as_deref(),
                                min_age,
                            );
                            r.last_idle_gc_at = Some(Instant::now());
                        }
                        r.idle_purged = true;
                    }
                    scheduler.request_purge(live_engines);
                    release_parser_scratch();
                    mimalloc_collect();
                    idle_purged = true;
                }
            }
        }
    }

    for entry in active_cancels.values() {
        entry.flag.store(true, Ordering::Relaxed);
    }
    scheduler.close();
    let _ = query_worker.join();
    for r in &mut roots {
        r.diag_runner.cancel_active();
        // Drop our own engine mmap before removing any process-owned temporary degraded world file
        // (never touches canonical `world.ridx` or another window's degraded world file).
        r.engine = None;
        cleanup_degraded_world(&mut r.active_degraded_world);
    }
    Ok(())
}
