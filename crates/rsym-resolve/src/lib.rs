//! Rust module tree, cross-crate name/import/re-export/glob/prelude resolver,
//! single-file cursor analyzer with Tier 1 local type propagation, and `NavEngine` query facade.

mod completion;
pub mod cursor;
pub mod editor;
pub mod engine;
pub mod locals;
pub mod module_tree;
pub mod overlay;
mod refs;
pub mod rename;
pub mod resolver;
pub mod semantic_diff;
mod sig;
pub mod stats;
pub(crate) mod std_tables;
pub(crate) mod syntax_tree;
pub(crate) mod text_scan;
mod tier2;
pub mod types;

pub use completion::{format_qualified_path_insert, ident_span_at};
pub use cursor::{CursorAnalysis, CursorTarget, analyze_cursor, token_byte_span_at};
pub use editor::{
    ExternalDocsTarget, FoldingSpan, QuickActionEdit, RunnableItem, RunnableKind, StructuralAction,
    SyntaxDiag, folding_ranges_in_source, folding_ranges_in_source_with_line_index,
    matching_braces_in_source, runnables_in_source, selection_ranges_in_source,
    syntax_diagnostics_in_source,
};
pub use engine::{
    EphemeralLineCache, NavEngine, outline_source, outline_source_arc,
    outline_source_arc_cold_active, outline_source_arc_with_cfg,
};
pub use locals::{
    HighlightKind, LocalOccurrence, LocalRenameEdit, LocalRenameOutcome, LocalRenamePrepare,
    LocalVarResolution, is_valid_rust_local_ident, local_rename_checked_in_source,
    local_rename_in_source, prepare_local_rename_in_source, resolve_local_variable,
};
pub use module_tree::{CrateModTree, MOD_ROOT, ParsedImport};
pub use overlay::{
    DirtyOverlay, OVERLAY_DEF_TAG, OverlayDef, OverlayFile, OverlayImpl, is_overlay_def,
};
pub use refs::{
    ResumableIncomingCallsJob, ResumableRefsJob, collect_impl_self_ty_refs_at_cursor,
    collect_impl_self_ty_tokens_for_header_hit, collect_impl_self_ty_tokens_for_header_hits,
    find_def_name_byte_span, find_fn_param_name_byte_span, find_impl_self_ty_byte_span,
    is_path_invoked_as_call,
};
pub use rename::{WorkspaceRenameEdit, WorkspaceRenameOutcome};
pub use resolver::{FstKindHint, Resolver};
pub use rsym_parser::{Edition, release_thread_scratch as release_parser_scratch};
pub use semantic_diff::{
    AddedDef, AmbiguousDefMapping, ImplChange, LogicalDefKey, ReboundCall, RemovedDef,
    SemanticDiffOptions, SemanticDiffRef, SemanticDiffReport, SignatureChange,
    compute_semantic_diff,
};
pub use sig::TypeExpr;
pub use stats::{
    AnalysisStatsOptions, AnalysisStatsReport, CallCoverage, CrateStatsSummary,
    DEFAULT_MAX_BODY_BYTES, EngineTelemetry, FailureBucket, FailureReason, FailureSample,
    FailureSiteCounts, PathCoverage, ResolutionCoverage, ScopeStats, TypeBreakdown, TypeCoverage,
    WorldStatsSummary,
};
#[doc(hidden)]
pub use tier2::{solver_arena_invocations, solver_panic_count};
pub use types::{
    AutoImportEdit, CompletionCandidate, CompletionResolveInfo, CompletionResult,
    CompletionTextEdit, DeepRetryStats, DocumentHighlightHit, GlobalDefId, HoverInfo, ImplFilter,
    ImplInfo, IncomingCall, IncomingCallsReport, InlayHintInfo, Location, NESTED_FN_LOCAL_DEF,
    OutgoingCall, OutgoingCallsReport, OutlineNode, PositionTargetResolution, RefHit, RefsReport,
    ResolutionConfidence, ResolvedDef, SearchEvidence, SignatureHelpInfo, SignatureParamInfo,
    SymbolHit, UnverifiedSite, WorldStats, is_synthetic_local_def,
};
