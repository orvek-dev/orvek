//! Rust module tree, cross-crate name/import/re-export/glob/prelude resolver,
//! and single-file cursor analyzer with Tier 1 local type propagation.

pub mod cursor;
pub mod locals;
pub mod module_tree;
pub mod overlay;
pub mod resolver;
mod sig;
pub(crate) mod std_tables;
pub(crate) mod syntax_tree;
pub(crate) mod text_scan;
pub mod types;

pub use cursor::{CursorAnalysis, CursorTarget, analyze_cursor, token_byte_span_at};
pub use locals::{
    HighlightKind, LocalOccurrence, LocalRenameEdit, LocalRenameOutcome, LocalRenamePrepare,
    LocalVarResolution, is_valid_rust_local_ident, local_rename_checked_in_source,
    local_rename_in_source, prepare_local_rename_in_source, resolve_local_variable,
};
pub use module_tree::{CrateModTree, MOD_ROOT, ParsedImport};
pub use overlay::{
    DirtyOverlay, OVERLAY_DEF_TAG, OverlayDef, OverlayFile, OverlayImpl, is_overlay_def,
};
pub use resolver::{FstKindHint, Resolver};
pub use rsym_parser::{Edition, release_thread_scratch as release_parser_scratch};
pub use sig::TypeExpr;
pub use types::{
    AutoImportEdit, CompletionCandidate, CompletionResolveInfo, CompletionResult,
    CompletionTextEdit, DeepRetryStats, DocumentHighlightHit, GlobalDefId, HoverInfo, ImplFilter,
    ImplInfo, IncomingCall, IncomingCallsReport, InlayHintInfo, Location, NESTED_FN_LOCAL_DEF,
    OutgoingCall, OutgoingCallsReport, OutlineNode, PositionTargetResolution, RefHit, RefsReport,
    ResolutionConfidence, ResolvedDef, SignatureHelpInfo, SignatureParamInfo, SymbolHit,
    WorldStats, is_synthetic_local_def,
};
