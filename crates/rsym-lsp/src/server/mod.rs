//! Minimal, ultra-low-memory LSP 3.17 server event loop for `rsym`.
//!
//! Architecture:
//! - Instant warm `mmap` open if `.rsym/world.ridx` exists; background initial indexing with
//!   LSP `$/progress` if missing (never blocks `initialize`).
//! - Lazy `OpenDocument` overlay: `didOpen` stores text only (0 parse on clean open); `didChange`
//!   marks dirty and parses lazily ONLY when queried, with exact deletion shadowing in `resolver`.
//! - Immediate first-save incremental publish (`< 15–50 ms` via `.rsym/plan.json`) with trailing
//!   coalescing for rapid bursts; watches external edits via `workspace/didChangeWatchedFiles` and
//!   external `world.ridx` generation checks.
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

use crate::diagnostics::{
    CompilerQuickFix, DiagnosticsBatch, DiagnosticsRunner, normalize_check_cmd,
    resolve_default_check_cmd,
};
use crate::proto::{
    CallHierarchyIncomingCall, CallHierarchyIncomingCallsParams, CallHierarchyItem,
    CallHierarchyOutgoingCall, CallHierarchyOutgoingCallsParams, CancelParams, CodeAction,
    CodeActionParams, CodeLens, Diagnostic, DidChangeTextDocumentParams,
    DidChangeWatchedFilesParams, DidCloseTextDocumentParams, DidOpenTextDocumentParams,
    DidSaveTextDocumentParams, DocumentHighlight, DocumentSymbolParams, FoldingRange, Hover,
    HoverParams, HoverPosition, InlayHint, InlayHintLabel, InlayHintLabelPart, InlayHintParams,
    LspCommand, LspLocation, LspLocationLink, MarkupContent, OptionalPositionParams,
    OptionalVersionedTextDocumentIdentifier, Position, PositionsParams, PrepareRenameResult,
    PublishDiagnosticsParams, Range, ReferenceParams, RenameParams, SelectionRange,
    SymbolInformation, TextDocumentEdit, TextDocumentOnlyParams, TextDocumentPositionParams,
    TextEdit, WorkspaceEdit, WorkspaceSymbolParams, apply_content_changes, byte_range_to_lsp,
    clamp_selection_range, completion_result_to_lsp, def_kind_to_lsp_symbol_kind,
    nav_location_to_lsp_with_src, outline_into_document_symbol_with_src, path_to_uri,
    signature_help_to_lsp, uri_to_path,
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
const CMD_RETRY_INDEX: &str = "rsym.retryIndex";
const CMD_RELOAD_WORKSPACE: &str = "rsym.reloadWorkspace";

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
    /// Optional explicit `world.ridx` path (defaults to `<ws_root>/.rsym/world.ridx`).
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
type QueryResp = (RequestId, Response);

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
    summary_msg: String,
}

struct IndexFailure {
    category: IndexErrorCategory,
    summary: String,
}

struct IndexDone {
    index_gen: u64,
    result: Result<IndexSuccess, IndexFailure>,
}

struct OpenDocument {
    uri: String,
    path: PathBuf,
    text: Arc<str>,
    is_dirty: bool,
    parsed: Option<Arc<OverlayFile>>,
}

/// Compact negotiated LSP client capability flags (zero heap allocation).
#[derive(Copy, Clone, Debug, Default)]
struct ClientCaps {
    definition_link_support: bool,
    declaration_link_support: bool,
    type_definition_link_support: bool,
    implementation_link_support: bool,
    completion_snippet_support: bool,
    completion_label_details_support: bool,
    completion_insert_replace_support: bool,
    inlay_hint_resolve_location: bool,
    folding_line_folding_only: bool,
    document_changes_support: bool,
}

impl ClientCaps {
    fn from_init_params(init_params: &Value) -> Self {
        let cap_bool = |ptr: &str| {
            init_params
                .pointer(ptr)
                .and_then(Value::as_bool)
                .unwrap_or(false)
        };
        let inlay_hint_resolve_location = init_params
            .pointer("/capabilities/textDocument/inlayHint/resolveSupport/properties")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("label.location")));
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
            inlay_hint_resolve_location,
            folding_line_folding_only: cap_bool(
                "/capabilities/textDocument/foldingRange/lineFoldingOnly",
            ),
            document_changes_support: cap_bool(
                "/capabilities/workspace/workspaceEdit/documentChanges",
            ),
        }
    }
}

struct ServerState {
    ws_root: Arc<PathBuf>,
    manifest_path: PathBuf,
    world_path: PathBuf,
    shards_dir: PathBuf,
    include_std: bool,
    allow_proc_macros: bool,
    init_cargo_cfg: CargoConfig,
    cargo_cfg: CargoConfig,
    threads: usize,
    isolate_indexer: bool,
    inlay_hints_enabled: bool,
    inlay_parameter_names: bool,
    outline_active_only: bool,
    client_caps: ClientCaps,
    active_cfg: Arc<CfgOptions>,
    engine: Option<Arc<NavEngine>>,
    engine_state: EngineState,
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
    /// Cached immutable `DirtyOverlay` snapshot rebuilt lazily ONLY when a dirty doc changes.
    dirty_overlay: Arc<DirtyOverlay>,
    dirty_overlay_stale: bool,
    /// Last verified disk file signatures `(len, sec, nsec)` recorded when the active snapshot
    /// was indexed (canonicalized paths), used to distinguish actually modified files from
    /// no-op file-watcher notifications.
    indexed_file_sigs: FxHashMap<PathBuf, FileSig>,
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
    /// Real-time pure-parser syntax diagnostics for open buffers only (non-empty entries only).
    syntax_diags: FxHashMap<String, Vec<Diagnostic>>,
    /// Verified same-file `MachineApplicable` compiler quick fixes (bounded to 256 KiB total).
    compiler_quick_fixes: Arc<FxHashMap<String, Vec<CompilerQuickFix>>>,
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
    progress_seq: u64,
}

/// Immutable per-request snapshot handed to the single bounded query worker.
struct QuerySnapshot {
    ws_root: Arc<PathBuf>,
    engine: Option<Arc<NavEngine>>,
    world_gen: u64,
    overlay_gen: u64,
    inlay_hints_enabled: bool,
    inlay_parameter_names: bool,
    outline_active_only: bool,
    client_caps: ClientCaps,
    active_cfg: Arc<CfgOptions>,
    dirty_overlay: Arc<DirtyOverlay>,
    open_texts: Arc<FxHashMap<PathBuf, Arc<str>>>,
    doc_versions: Arc<FxHashMap<PathBuf, u64>>,
    client_versions: Arc<FxHashMap<PathBuf, i32>>,
    compiler_quick_fixes: Arc<FxHashMap<String, Vec<CompilerQuickFix>>>,
    stale_disk_files: Arc<FxHashSet<PathBuf>>,
    stale_crate_dirs: Arc<Vec<PathBuf>>,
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
    key: PathBuf,
    uri: String,
    doc_ver: u64,
    edition: Edition,
    content_sig: (usize, u64, Edition),
    text: Arc<str>,
    canceled: Arc<AtomicBool>,
}

struct SyntaxCheckResult {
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
    purge_engine: Option<Arc<NavEngine>>,
    trim_requested: bool,
    retired_engines: Vec<Arc<NavEngine>>,
    closed: bool,
}

enum NextWork {
    Run(Box<QueryJob>),
    ResumePausedBg,
    SyntaxCheck(SyntaxCheckTask),
    PurgeAllocator(Option<Arc<NavEngine>>, Vec<Arc<NavEngine>>),
    TrimWorkerHeap(Vec<Arc<NavEngine>>),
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

    #[inline]
    fn has_pending_interactive(&self) -> bool {
        self.high_pending.load(Ordering::Relaxed)
    }

    /// Cancel stale queued hover/inlayHint/completion/signatureHelp/codeAction/codeLens/folding jobs
    /// for an edited document URI.
    fn cancel_stale_for_uri(&self, uri: &str) {
        let st = self.state.lock().unwrap();
        for q in [&st.high, &st.normal] {
            for job in q {
                if is_superseded_on_edit(&job.req.method) && job.doc_uri.as_deref() == Some(uri) {
                    job.cancel.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    fn request_purge(&self, engine: Option<Arc<NavEngine>>) {
        let mut st = self.state.lock().unwrap();
        st.purge_requested = true;
        st.purge_engine = engine;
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
                let eng = st.purge_engine.take();
                let retired = std::mem::take(&mut st.retired_engines);
                return NextWork::PurgeAllocator(eng, retired);
            }
            if st.trim_requested {
                st.trim_requested = false;
                let retired = std::mem::take(&mut st.retired_engines);
                return NextWork::TrimWorkerHeap(retired);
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

    fn into_response(mut self) -> (RequestId, Response) {
        let id = self.id;
        if self.cancel.load(Ordering::Relaxed) {
            return (
                id.clone(),
                Response::new_err(
                    id,
                    ErrorCode::RequestCanceled as i32,
                    "request canceled".to_owned(),
                ),
            );
        }
        let val = match self.kind {
            PausedBgKind::Refs { job, include_decl } => {
                let report = job.finish();
                format_refs_response(&self.snapshot, &report, include_decl, &mut self.line_cache)
            }
            PausedBgKind::IncomingCalls { job } => {
                let report = job.finish();
                format_incoming_calls_response(&self.snapshot, &report.calls, &mut self.line_cache)
            }
        };
        (id.clone(), Response::new_ok(id, val))
    }
}

enum StartedJob {
    Done(Response),
    Paused(Box<PausedBgJob>),
}

#[inline(never)]
fn start_refs_bg_job(job: QueryJob, preempt: &AtomicBool) -> StartedJob {
    let id = job.req.id;
    let p: ReferenceParams = match parse_params(job.req.params) {
        Ok(p) => p,
        Err((code, msg)) => {
            return StartedJob::Done(Response::new_err(id, code as i32, msg));
        }
    };
    let mut line_cache = EphemeralLineCache::with_open_texts(Arc::clone(&job.snapshot.open_texts));
    let Some(ref engine) = job.snapshot.engine else {
        return StartedJob::Done(Response::new_ok(id, json!([])));
    };
    let Some((path, src, offset)) = resolve_doc_pos(
        &job.snapshot,
        &p.text_document.uri,
        p.position,
        &mut line_cache,
    ) else {
        return StartedJob::Done(Response::new_ok(id, json!([])));
    };
    if let Some(val) = try_impl_self_ty_refs_response(&path, &src, offset) {
        return StartedJob::Done(Response::new_ok(id, val));
    }
    let include_decl = p.context.is_some_and(|c| c.include_declaration);
    let overlay_opt = Some(job.snapshot.dirty_overlay.as_ref());
    let Ok(rjob) = engine.start_refs_job(
        &path,
        offset,
        Some(&src),
        overlay_opt,
        200,
        false,
        &mut line_cache,
    ) else {
        return StartedJob::Done(Response::new_ok(id, json!([])));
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
        StartedJob::Done(paused.into_response().1)
    } else {
        StartedJob::Paused(paused)
    }
}

#[inline(never)]
fn start_incoming_calls_bg_job(job: QueryJob, preempt: &AtomicBool) -> StartedJob {
    let id = job.req.id;
    let p: CallHierarchyIncomingCallsParams = match parse_params(job.req.params) {
        Ok(p) => p,
        Err((code, msg)) => {
            return StartedJob::Done(Response::new_err(id, code as i32, msg));
        }
    };
    let mut line_cache = EphemeralLineCache::with_open_texts(Arc::clone(&job.snapshot.open_texts));
    let Some(ref engine) = job.snapshot.engine else {
        return StartedJob::Done(Response::new_ok(id, json!([])));
    };
    let overlay_opt = Some(job.snapshot.dirty_overlay.as_ref());
    let rjob_res = match resolve_call_hierarchy_item(&job.snapshot, engine, &p.item, overlay_opt) {
        CallHierarchyTarget::Def(gid) => {
            engine.start_incoming_calls_job_for_def(gid, overlay_opt, 100, &mut line_cache)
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
                100,
                &mut line_cache,
            )
        }
        CallHierarchyTarget::Stale => {
            return StartedJob::Done(Response::new_ok(id, json!([])));
        }
    };
    let Ok(rjob) = rjob_res else {
        return StartedJob::Done(Response::new_ok(id, json!([])));
    };
    let mut paused = Box::new(PausedBgJob {
        id,
        snapshot: job.snapshot,
        cancel: job.cancel,
        line_cache,
        kind: PausedBgKind::IncomingCalls { job: rjob },
    });
    if paused.step(preempt) {
        StartedJob::Done(paused.into_response().1)
    } else {
        StartedJob::Paused(paused)
    }
}

fn start_or_run_job(job: QueryJob, preempt: &AtomicBool) -> StartedJob {
    let id = job.req.id.clone();
    if job.cancel.load(Ordering::Relaxed) {
        return StartedJob::Done(Response::new_err(
            id,
            ErrorCode::RequestCanceled as i32,
            "request canceled".to_owned(),
        ));
    }
    match job.req.method.as_str() {
        "textDocument/references" => start_refs_bg_job(job, preempt),
        "callHierarchy/incomingCalls" => start_incoming_calls_bg_job(job, preempt),
        _ => {
            let r = handle_request(&job.snapshot, job.req, &job.cancel);
            if job.cancel.load(Ordering::Relaxed) {
                StartedJob::Done(Response::new_err(
                    id,
                    ErrorCode::RequestCanceled as i32,
                    "request canceled".to_owned(),
                ))
            } else {
                StartedJob::Done(r)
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
    let ws_root = resolve_workspace_root(&init_params, config.manifest_path.as_deref())?;
    let cargo_cfg = rsym_index::resolve_cargo_config_with_file(&ws_root, &init_cargo_cfg);
    let client_caps = ClientCaps::from_init_params(&init_params);
    let active_cfg = build_in_process_cfg(&cargo_cfg);
    let supports_watch_dynamic = init_params
        .pointer("/capabilities/workspace/didChangeWatchedFiles/dynamicRegistration")
        .and_then(Value::as_bool)
        .unwrap_or(false);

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

    if supports_watch_dynamic {
        let reg_req = Request::new(
            RequestId::from("rsym-watch-files".to_owned()),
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
        let _ = connection.sender.send(Message::Request(reg_req));
    }

    let manifest_path = match &config.manifest_path {
        Some(p) if p.is_file() => p.clone(),
        Some(p) => {
            let cargo = p.join("Cargo.toml");
            if cargo.is_file() {
                cargo
            } else {
                let rp = p.join("rust-project.json");
                if rp.is_file() { rp } else { cargo }
            }
        }
        None => {
            let cargo = ws_root.join("Cargo.toml");
            if cargo.is_file() {
                cargo
            } else {
                let rp = ws_root.join("rust-project.json");
                if rp.is_file() { rp } else { cargo }
            }
        }
    };
    let world_path = config
        .world_path
        .clone()
        .unwrap_or_else(|| ws_root.join(".rsym").join("world.ridx"));
    let shards_dir = config
        .shards_dir
        .clone()
        .unwrap_or_else(default_global_shards_dir);

    // Instant warm start (< 1 ms) ONLY when on-disk `world.ridx` matches this server's exact
    // config, stdlib setting, proc-macro policy, format/semantic version, and active toolchain!
    // Audit `world.ridx.stamp` once up front so any `.rs` / path-dep manifest modified while
    // closed is masked immediately before the very first LSP query (zero stale coordinates).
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
        match open_verified_engine(
            &world_path,
            &manifest_path,
            config.include_std,
            allow_proc_macros,
            &cargo_cfg,
        ) {
            VerifiedOpen::Loaded(eng, sig, snap) => {
                if rsym_index::world_required_shards_valid(eng.world()) {
                    let audit = rsym_index::audit_world_stamp(
                        &world_path,
                        &manifest_path,
                        config.include_std,
                        allow_proc_macros,
                        &cargo_cfg,
                    );
                    if audit.stamp_valid {
                        let (sigs, stale_files, stale_dirs) =
                            freshness_state_from_audit(&audit, Some(eng.world()));
                        let eng_state = if audit.is_fresh {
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
                            audit.is_fresh,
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

    let mut state = ServerState {
        ws_root: Arc::new(ws_root.clone()),
        manifest_path,
        world_path,
        shards_dir,
        include_std: config.include_std,
        allow_proc_macros,
        init_cargo_cfg,
        cargo_cfg,
        threads: config.threads,
        isolate_indexer: config.isolate_indexer,
        inlay_hints_enabled,
        inlay_parameter_names,
        outline_active_only,
        client_caps,
        active_cfg,
        engine_state: initial_engine_state,
        engine: initial_engine,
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
        dirty_overlay_stale: false,
        indexed_file_sigs: initial_indexed_sigs,
        stale_disk_files: Arc::new(initial_stale_files),
        stale_crate_dirs: Arc::new(initial_stale_dirs),
        diag_uris: FxHashSet::default(),
        cargo_diags: FxHashMap::default(),
        syntax_diags: FxHashMap::default(),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        syntax_diagnostics_enabled: syntax_diag_enabled,
        syntax_rt: SyntaxDiagRuntime::default(),
        last_diag_gen: 0,
        diag_runner: DiagnosticsRunner::with_command(ws_root, diag_enabled, &check_cmd),
        indexing_in_flight: false,
        pending_trailing_reindex: false,
        last_activity: Instant::now(),
        idle_purged: false,
        progress_seq: 0,
    };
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
    let mut active_cancels: FxHashMap<RequestId, Arc<AtomicBool>> = FxHashMap::default();

    let query_worker = std::thread::Builder::new()
        .name("rsym-query-worker".into())
        .spawn(move || {
            let mut heavy_since_purge = 0u32;
            let mut queries_since_purge = 0u32;
            let mut pending_delayed_free_flush = false;
            let mut paused_bg: Option<Box<PausedBgJob>> = None;
            loop {
                match worker_sched.pop_next(paused_bg.is_some()) {
                    NextWork::Shutdown => break,
                    NextWork::PurgeAllocator(eng, retired) => {
                        // Drop retired engines, `CrateModTree`s & shard mappings on the exact
                        // worker thread that allocated them (eliminating cross-thread mimalloc
                        // delayed-free buildup).
                        drop(retired);
                        if let Some(eng) = eng {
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
                    NextWork::TrimWorkerHeap(retired) => {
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
                                        StartedJob::Done(bg.into_response().1)
                                    } else {
                                        StartedJob::Paused(bg)
                                    }
                                }));
                            match step_res {
                                Ok(StartedJob::Done(resp)) => {
                                    if resp_tx.send((bg_id, resp)).is_err() {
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
                                    if resp_tx.send((bg_id, err_resp)).is_err() {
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
                                start_or_run_job(*job, &worker_sched.high_pending)
                            }));
                        match run_res {
                            Ok(StartedJob::Done(resp)) => {
                                let is_large_resp = resp
                                    .result
                                    .as_ref()
                                    .and_then(|v| v.get("items"))
                                    .and_then(Value::as_array)
                                    .is_some_and(|a| a.len() >= 128);
                                if resp_tx.send((id, resp)).is_err() {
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
                                // Trim transient AST / parser scratch / mimalloc pages ONLY after
                                // sending the response and ONLY when no interactive request is
                                // waiting, preventing 700+ KiB file parses or multi-MiB C-FFI
                                // external mod trees (or cross-thread freed large JSON responses)
                                // from stacking up in worker-thread mimalloc segments.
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
                                if resp_tx.send((id, err_resp)).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        })
        .map_err(|e| io::Error::other(format!("spawn query worker: {e}")))?;

    // Warm startup fast-path: if `world.ridx` already exists AND the single startup stamp audit
    // proved zero workspace `.rs` / `Cargo.toml` / `Cargo.lock` / directory changes and valid
    // shards, skip spawning `cargo metadata` and report instant Ready (< 10 ms)!
    if state.manifest_path.is_file() {
        if initial_world_fresh && let Some(ref eng) = state.engine {
            let st = eng.stats();
            send_progress_instant(
                connection,
                &mut state,
                &format!("Ready ({} crates, up to date)", st.total_crates),
            );
        } else {
            spawn_background_index(connection, &mut state, &index_tx, true);
        }
    } else {
        let missing_msg = format!(
            "Cargo.toml not found at {} (local-only navigation active)",
            state.manifest_path.display()
        );
        notify_index_status_once(
            connection,
            &mut state,
            EngineState::None,
            IndexErrorCategory::WorkspaceRoot,
            missing_msg,
            2,
        );
    }
    if diag_enabled && state.manifest_path.is_file() {
        state.diag_runner.trigger(diag_tx.clone());
    }

    let tick = crossbeam_channel::tick(Duration::from_secs(2));
    let never_rx: crossbeam_channel::Receiver<Instant> = crossbeam_channel::never();

    loop {
        let syntax_timer = if state.syntax_diagnostics_enabled {
            next_syntax_check_wait(&state.syntax_rt.pending)
                .map(crossbeam_channel::after)
                .unwrap_or_else(|| never_rx.clone())
        } else {
            never_rx.clone()
        };
        let retry_timer = if !state.indexing_in_flight
            && state.engine_state != EngineState::Full
            && let Some(due) = state.next_retry_at
        {
            crossbeam_channel::after(due.saturating_duration_since(Instant::now()))
        } else {
            never_rx.clone()
        };
        select! {
            recv(connection.receiver) -> msg => {
                let Ok(msg) = msg else {
                    break;
                };
                state.last_activity = Instant::now();
                state.idle_purged = false;
                match msg {
                    Message::Request(req) => {
                        if connection.handle_shutdown(&req).map_err(|e| io::Error::other(e.to_string()))? {
                            break;
                        }
                        if req.method == "workspace/executeCommand" {
                            let resp = handle_execute_command(connection, &mut state, req, &index_tx);
                            let _ = connection.sender.send(Message::Response(resp));
                            continue;
                        }
                        let snapshot = if is_pure_text_request(&req.method) {
                            build_text_snapshot(&state)
                        } else {
                            if let Some(retired) = maybe_reload_external_world(&mut state) {
                                scheduler.request_worker_trim(Some(retired));
                            }
                            build_query_snapshot(&mut state)
                        };
                        let cancel = Arc::new(AtomicBool::new(false));
                        let req_id = req.id.clone();
                        let priority = classify_priority(&req.method);
                        if priority == QueryPriority::High {
                            state.syntax_rt.last_interactive_at = Some(Instant::now());
                        }
                        let doc_uri = if is_superseded_on_edit(&req.method) {
                            req.params
                                .pointer("/textDocument/uri")
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        } else {
                            None
                        };
                        active_cancels.insert(req_id.clone(), Arc::clone(&cancel));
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
                            if let Ok(p) = serde_json::from_value::<CancelParams>(not.params)
                                && let Some(flag) = active_cancels.get(&p.id)
                            {
                                flag.store(true, Ordering::Relaxed);
                            }
                            continue;
                        }
                        if not.method == "textDocument/didChange"
                            && let Some(uri) = not
                                .params
                                .pointer("/textDocument/uri")
                                .and_then(Value::as_str)
                        {
                            scheduler.cancel_stale_for_uri(uri);
                        }
                        let trigger = handle_notification(&mut state, not);
                        if let Some(changed_key) = trigger.cancel_syntax_key {
                            scheduler.cancel_syntax_for_key(&changed_key);
                        }
                        if let Some((closed_key, closed_uri, closed_bytes)) = trigger.closed_doc {
                            scheduler.cancel_syntax_for_key(&closed_key);
                            if state.syntax_diags.remove(&closed_uri).is_some() {
                                publish_effective_for_uri(connection, &mut state, &closed_uri);
                            }
                            if closed_bytes >= WORKER_CLOSE_TRIM_MIN_BYTES || state.docs.is_empty()
                            {
                                scheduler.request_worker_trim(None);
                            }
                        }
                        if trigger.reindex && state.manifest_path.is_file() {
                            state.retry_attempt = 0;
                            state.next_retry_at = None;
                            if !state.indexing_in_flight {
                                spawn_background_index(connection, &mut state, &index_tx, false);
                            } else {
                                state.pending_trailing_reindex = true;
                            }
                        }
                        if trigger.diagnostics {
                            state.diag_runner.trigger(diag_tx.clone());
                        }
                    }
                    Message::Response(_) => {}
                }
            }
            recv(resp_rx) -> item => {
                if let Ok((id, resp)) = item {
                    active_cancels.remove(&id);
                    let _ = connection.sender.send(Message::Response(resp));
                }
            }
            recv(syntax_timer) -> _ => {
                dispatch_due_syntax_checks(&mut state, &scheduler, !active_cancels.is_empty());
            }
            recv(syntax_rx) -> res => {
                if let Ok(res) = res {
                    handle_syntax_check_result(connection, &mut state, res);
                }
            }
            recv(retry_timer) -> _ => {
                state.next_retry_at = None;
                if !state.indexing_in_flight
                    && state.engine_state != EngineState::Full
                    && state.manifest_path.is_file()
                {
                    state.retry_attempt = state.retry_attempt.saturating_add(1);
                    spawn_background_index(connection, &mut state, &index_tx, false);
                }
            }
            recv(index_rx) -> done => {
                if let Ok(done) = done {
                    state.indexing_in_flight = false;
                    // Ignore stale out-of-order completion from an earlier index generation.
                    if done.index_gen == state.index_gen {
                        let retired = handle_index_done(connection, &mut state, done.result);
                        scheduler.request_worker_trim(retired);
                    } else if let Ok(ok) = done.result
                        && let Some(p) = ok.degraded_world_path
                    {
                        let _ = fs::remove_file(p);
                    }
                    mimalloc_collect();
                    if state.pending_trailing_reindex && state.manifest_path.is_file() {
                        state.pending_trailing_reindex = false;
                        spawn_background_index(connection, &mut state, &index_tx, false);
                    }
                }
            }
            recv(diag_rx) -> batch => {
                if let Ok(batch) = batch
                    && batch.generation >= state.last_diag_gen
                {
                    handle_cargo_diagnostics_batch(connection, &mut state, batch);
                }
            }
            recv(tick) -> _ => {
                if scheduler.worker_purge_done.swap(false, Ordering::AcqRel) {
                    release_parser_scratch();
                    mimalloc_collect();
                    mimalloc_collect();
                }
                if let Some(retired) = maybe_reload_external_world(&mut state) {
                    scheduler.request_worker_trim(Some(retired));
                }
                if !state.idle_purged
                    && !state.indexing_in_flight
                    && active_cancels.is_empty()
                    && state.syntax_rt.pending.is_empty()
                    && state.last_activity.elapsed() >= IDLE_PURGE_AFTER
                {
                    active_cancels.shrink_to_fit();
                    state.syntax_rt.shrink_idle();
                    state.syntax_diags.shrink_to_fit();
                    state.uri_to_key.shrink_to_fit();
                    for doc in state.docs.values_mut() {
                        if !doc.is_dirty {
                            doc.parsed = None;
                        }
                    }
                    state.docs.shrink_to_fit();
                    Arc::make_mut(&mut state.open_texts).shrink_to_fit();
                    Arc::make_mut(&mut state.doc_versions).shrink_to_fit();
                    Arc::make_mut(&mut state.client_versions).shrink_to_fit();
                    state.indexed_file_sigs.shrink_to_fit();
                    state.full_manifest_snapshot.shrink_to_fit();
                    state.cargo_diags.shrink_to_fit();
                    state.diag_uris.shrink_to_fit();
                    Arc::make_mut(&mut state.stale_disk_files).shrink_to_fit();
                    Arc::make_mut(&mut state.stale_crate_dirs).shrink_to_fit();
                    Arc::make_mut(&mut state.compiler_quick_fixes).shrink_to_fit();
                    if !state.docs.values().any(|d| d.is_dirty) && !state.dirty_overlay.is_empty() {
                        state.dirty_overlay = Arc::new(DirtyOverlay::new());
                        state.dirty_overlay_stale = false;
                    }
                    scheduler.request_purge(state.engine.as_ref().map(Arc::clone));
                    release_parser_scratch();
                    mimalloc_collect();
                    state.idle_purged = true;
                }
            }
        }
    }

    for flag in active_cancels.values() {
        flag.store(true, Ordering::Relaxed);
    }
    scheduler.close();
    let _ = query_worker.join();
    state.diag_runner.cancel_active();
    // Drop our own engine mmap before removing any process-owned temporary degraded world file
    // (never touches canonical `world.ridx` or another window's degraded world file).
    state.engine = None;
    cleanup_degraded_world(&mut state.active_degraded_world);
    Ok(())
}
