//! Public serde-serializable data types for semantic navigation queries.

use serde::Serialize;

/// Semantic confidence of a cursor target resolution.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ResolutionConfidence {
    /// Resolved unambiguously via lexical scope, module tree, or definition span.
    Exact,
    /// Resolved via Tier 2 type inference / trait solver (method call or field access).
    Inferred,
    /// Multiple semantically plausible targets returned by scope resolution.
    Ambiguous,
    /// Global FST name-only fallback guess (NOT semantically verified).
    Fallback,
}

/// Synthetic `local_def` sentinel used for lexically scoped nested `fn` declarations
/// inside function bodies (not persisted in shard `DefRecord` tables).
pub const NESTED_FN_LOCAL_DEF: u32 = u32::MAX - 3;

/// Returns `true` when `local_def` is a synthetic non-indexed local/tuple/nested-fn sentinel
/// that cannot be addressed by a persistent `@<snap>.<crate>.<def>` handle.
#[inline]
pub const fn is_synthetic_local_def(local_def: u32) -> bool {
    local_def >= NESTED_FN_LOCAL_DEF
}

/// Globally unique definition identifier across all crates in a `world.ridx`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct GlobalDefId {
    pub crate_id: u16,
    pub local_def: u32,
}

/// Resolved source file location with 1-based line/column and exact byte span.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Location {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub end_line: u32,
    pub end_col: u32,
    pub byte_start: u32,
    pub byte_len: u32,
}

/// Fully resolved Rust definition metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ResolvedDef {
    pub crate_name: String,
    pub crate_id: u16,
    pub local_def: u32,
    pub name: String,
    pub kind: String,
    pub visibility: String,
    pub signature: String,
    pub module_path: String,
    pub location: Location,
}

/// Hover card response with zero-copy `pread` doc comment, container info, and optional
/// Tier 2 instantiated generic type (for local bindings, generic methods/fields, closures, etc.).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HoverInfo {
    pub def: ResolvedDef,
    pub doc: Option<String>,
    pub container: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instantiated_type: Option<String>,
    /// Exact UTF-8 byte span `[start, end)` of the hovered token in the queried document (LSP `hover.range`).
    #[serde(skip)]
    pub span: Option<(u32, u32)>,
}

/// Parameter span within `SignatureHelpInfo::label` (UTF-8 byte offsets).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SignatureParamInfo {
    pub label: String,
    pub byte_start: u32,
    pub byte_end: u32,
}

/// Ephemeral call-site signature help (`textDocument/signatureHelp`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SignatureHelpInfo {
    pub label: String,
    pub doc: Option<String>,
    pub parameters: Vec<SignatureParamInfo>,
    pub active_parameter: u32,
}

/// Byte-span replacement edit attached to a completion candidate (e.g. postfix templates).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompletionTextEdit {
    pub byte_start: u32,
    pub byte_end: u32,
    pub new_text: String,
    /// True when `new_text` contains LSP snippet tabstops (e.g. `$0`, `${1:name}`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_snippet: bool,
}

/// Lazily computed `use ...;` insertion edit (or conflict-free qualified path replacement)
/// returned by `completionItem/resolve`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AutoImportEdit {
    /// 0-based line number at which to insert `new_text` (or start replacing when `replace_end_line` is `Some`).
    pub insert_line: u32,
    /// 0-based UTF-16 character column on `insert_line` (`0` for top-level / multi-line module edits).
    #[serde(default)]
    pub insert_col: u32,
    /// Optional 0-based exclusive end line when merging/replacing an existing `use ...;` statement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace_end_line: Option<u32>,
    /// Optional 0-based UTF-16 exclusive end column on `replace_end_line`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace_end_col: Option<u32>,
    /// Full import statement (with indentation/newline or inline spacing as appropriate).
    pub new_text: String,
    /// When `Some(path)` (e.g. `"std::fmt::Display"`), inserting a module-level `use` would
    /// collide with an inactive `#[cfg]`-gated import or item of the same name when that `cfg`
    /// becomes active (`rustc E0252`). Callers should replace the completion token with this
    /// fully qualified path instead of inserting a colliding `use ...;` statement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_path: Option<String>,
}

/// Lightweight Phase 1 completion candidate (`textDocument/completion`).
/// Carries zero doc text and zero source-file I/O; full signature & docs load lazily
/// in Phase 2 (`completionItem/resolve`) via `def_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompletionCandidate {
    pub label: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insert_snippet: Option<String>,
    pub sort_tier: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub def_id: Option<GlobalDefId>,
    /// True when this candidate came from unimported workspace/dependency FST search and may
    /// lazily compute an `additionalTextEdits` auto-import during `completionItem/resolve`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_import: bool,
    /// Optional replacement edit covering a wider span than the prefix (e.g. postfix `args.dbg`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_edit: Option<CompletionTextEdit>,
}

/// Phase 1 completion list returned by `NavEngine::complete_with_overlay_cancel`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CompletionResult {
    pub items: Vec<CompletionCandidate>,
    pub is_incomplete: bool,
}

/// Phase 2 lazily resolved metadata returned by `NavEngine::resolve_completion_item`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CompletionResolveInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_import: Option<AutoImportEdit>,
}

/// Lightweight read-only type inlay hint produced ephemerally for the visible viewport.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InlayHintInfo {
    pub byte_offset: u32,
    pub label: String,
    pub kind: &'static str,
    #[serde(skip)]
    pub padding_left: bool,
    /// Optional resolved target definition (`GlobalDefId`) for clickable `inlayHint/resolve` locations.
    #[serde(skip)]
    pub target_def: Option<GlobalDefId>,
    /// Optional lightweight type path (`"Point"`, `"std::vec::IntoIter"`) resolved lazily in `inlayHint/resolve`.
    #[serde(skip)]
    pub target_type_head: Option<String>,
    /// Optional parameter name when `kind == "parameter"` so `inlayHint/resolve` lands on the parameter span.
    #[serde(skip)]
    pub target_param: Option<String>,
}

/// Document highlight span for LSP `textDocument/documentHighlight`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DocumentHighlightHit {
    pub byte_start: u32,
    pub byte_len: u32,
    pub kind: crate::locals::HighlightKind,
}

/// Filter mode for `NavEngine::find_impls`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ImplFilter {
    All,
    ForTrait,
    ForType,
}

/// Resolved `impl` block metadata returned by `find_impls`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ImplInfo {
    pub crate_name: String,
    pub signature: String,
    pub trait_name: Option<String>,
    pub self_type: String,
    pub is_inherent: bool,
    pub location: Location,
}

/// Symbol hit returned by FST prefix search (`search_symbols`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SymbolHit {
    pub crate_id: u16,
    pub local_def: u32,
    pub name: String,
    pub kind: String,
    pub crate_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
    pub is_workspace: bool,
    pub signature: String,
    pub location: Location,
}

/// Hierarchical outline node for file or crate outlines.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct OutlineNode {
    pub name: String,
    pub kind: String,
    pub visibility: String,
    pub signature: String,
    pub line: u32,
    pub end_line: u32,
    #[serde(skip)]
    pub span_start: u32,
    #[serde(skip)]
    pub span_end: u32,
    #[serde(skip)]
    pub name_start: u32,
    #[serde(skip)]
    pub name_len: u32,
    pub children: Vec<OutlineNode>,
}

/// Individual verified reference site returned by `find_refs`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RefHit {
    pub file: String,
    pub line: u32,
    pub col: u32,
    #[serde(skip)]
    pub byte_start: u32,
    #[serde(skip)]
    pub byte_len: u32,
    pub enclosing_fn: String,
    pub context: String,
    pub snippet: String,
}

/// Semantic cursor-position resolution result preserving confidence, sorted candidates, and
/// incompleteness metadata without running a full reference search.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PositionTargetResolution {
    pub target: Option<ResolvedDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<ResolutionConfidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<ResolvedDef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Concrete unverified candidate site recorded during Stage 2 reference verification
/// when detailed explain evidence is requested (`--explain`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnverifiedSite {
    pub file: String,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub line: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub col: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub enclosing_fn: String,
    pub reason: String,
}

/// Structured audit counters explaining how a reference search narrowed and verified
/// candidates, allowing callers and coding agents to distinguish genuinely unused symbols
/// from pruned, unresolved, skipped, or cfg-inactive sites.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SearchEvidence {
    /// Raw postings decoded from `world.ridx` (primary + derive + alias names) before filtering.
    pub postings_seen: usize,
    /// Postings surviving Stage 1 syntactic context filtering (`ctx_mask`) plus synthetic entries.
    pub context_candidates: usize,
    /// Deduplicated candidates surviving visibility, module-scope, and reachability pruning.
    pub reachable_candidates: usize,
    /// Candidate function bodies and item scopes actually opened and verified in Stage 2.
    pub bodies_checked: usize,
    /// Verified matching reference sites.
    pub verified_hits: usize,
    /// Candidate occurrences rejected as proven mismatches (`ReceiverVerify::Mismatched` / path mismatch).
    pub rejected_mismatches: usize,
    /// Candidate occurrences left unresolved (`ReceiverVerify::Unresolved`, macro unexpanded, etc.).
    pub unresolved_sites: usize,
    /// Reachable candidates not verified (stopped early by `limit`/cancel, oversized body, or unreadable source).
    pub skipped_candidates: usize,
    /// Concrete unverified candidate locations (populated when explain mode is enabled; capped at 64).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unverified_sites: Vec<UnverifiedSite>,
    /// `true` when more than 64 unverified sites were observed and the site list was capped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unverified_sites_truncated: bool,
    /// Engine-level safety blockers discovered during search or target classification
    /// (e.g. `constructor_filtered`, `trait_impl_member`, `entry_point_target`, `local_opaque_macro`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audit_blockers: Vec<String>,
}

/// Complete reference search report including pruning and re-parse telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RefsReport {
    pub target: Option<ResolvedDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<ResolutionConfidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<ResolvedDef>,
    pub candidates_pruned: usize,
    pub fns_parsed: usize,
    pub hits: Vec<RefHit>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<SearchEvidence>,
}

/// Incoming caller edge for LSP `callHierarchy/incomingCalls`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IncomingCall {
    pub caller: ResolvedDef,
    pub call_sites: Vec<Location>,
}

/// Complete incoming-calls report preserving truncation and incompleteness telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IncomingCallsReport {
    pub calls: Vec<IncomingCall>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
}

/// Outgoing callee edge for LSP `callHierarchy/outgoingCalls`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OutgoingCall {
    pub callee: ResolvedDef,
    pub call_sites: Vec<Location>,
}

/// Complete outgoing-calls report preserving truncation, incompleteness, and unresolved call telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct OutgoingCallsReport {
    pub calls: Vec<OutgoingCall>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
    pub unresolved_count: usize,
}

/// Telemetry for deep cross-crate re-export retries in `Resolver`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DeepRetryStats {
    /// Number of top-level path lookups that triggered a deep re-export retry.
    pub attempts: u64,
    /// Number of retries that resolved at least one target.
    pub successes: u64,
    /// Cumulative search steps spent in the initial pass of retried lookups.
    pub initial_steps: u64,
    /// Cumulative extra search steps spent during deep retry passes.
    pub extra_steps: u64,
}

/// World index & live OS memory statistics returned by `stats`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WorldStats {
    pub workspace_root: String,
    pub world_bytes: usize,
    pub total_crates: u32,
    pub ws_crates: u32,
    pub ws_files: u32,
    pub ws_fns: u32,
    pub global_impls: u32,
    pub loaded_shards: usize,
    pub rss_mb: f64,
    pub phys_mb: f64,
}
