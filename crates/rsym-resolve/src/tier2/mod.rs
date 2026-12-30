//! Tier 2 ephemeral trait solver & single-function bidirectional local type inference.
//!
//! Architecture invariants (strictly preserved):
//! - ZERO `salsa`, ZERO `rowan`, ZERO `chalk`.
//! - Every query creates a stack-scoped `Tier2Session` (minimal lazy `rsym_ty::MockWorld`)
//!   and invokes `ra-ap-rustc_next_trait_solver` inside an ephemeral `rsym_ty::QueryArena`
//!   that drops 100% of IR memory back to `mimalloc` immediately when the query returns.
//! - Uses the shared `SyntaxTree` (`SkeletonOnly` + selective body block splice).

mod calls;
mod helpers;
mod infer;
mod probe;
mod probe_complete;
mod session;

pub use session::{solver_arena_invocations, solver_panic_count};

use std::sync::atomic::{AtomicBool, Ordering};

use rsym_parser::SyntaxKind;
use rsym_ty::world::WorldClause;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::overlay::DirtyOverlay;
use crate::resolver::Resolver;
use crate::sig::{ParsedTraitBound, TypeExpr, parse_fn_sig};
use crate::syntax_tree::{Child, SyntaxTree};
use crate::types::{CompletionResult, GlobalDefId, InlayHintInfo};

pub(crate) use probe::filter_and_match_impls_for_type;
pub(crate) use session::Tier2Session;

use helpers::{build_fn_param_env, inline_mod_path_for_node};
use infer::FnInferCtx;

pub(super) const MAX_IMPLS_PER_TRAIT: usize = 256;
pub(super) const MAX_DEREF_STEPS: usize = 10;
pub(super) const MAX_LOAD_TRAIT_DEPTH: u8 = 3;
pub(super) const MAX_VIEWPORT_INLAY_FNS: usize = 20;
/// Bounded per-function inference node/step budget for viewport inlay hints so one huge generic
/// function cannot monopolize the single semantic worker while large functions finish cleanly.
pub(super) const MAX_VIEWPORT_FN_INFER_STEPS: u32 = 5_000;
/// Bounded per-function method+field probe budget for viewport inlay hints.
pub(super) const MAX_VIEWPORT_FN_PROBES: u64 = 280;

// ============================================================================
// Public Query Results & Inference Certainty / Origin
// ============================================================================

/// Epistemic certainty of a Tier 2 local inference or method probe result.
///
/// Strict semantic paths (rename, exact find-references verification) require
/// `InferCertainty::Verified`; display/ranking paths (hover, inlay hints, completion)
/// may still surface `Uncertain` or `Speculative` results without lying about certainty.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum InferCertainty {
    /// Proved via explicit annotations, verified inherent/trait lookup, or strict normalization.
    #[default]
    Verified,
    /// Depended on `Certainty::Maybe` deep trait-solver normalization or an ambiguous proof.
    Uncertain,
    /// Produced by a heuristic / name-based fallback (e.g. `.collect::<T>()` with unknown
    /// upstream receiver, or cursor-only field-as-method fallback).
    Speculative,
}

impl InferCertainty {
    #[inline]
    pub(crate) const fn is_strict(self) -> bool {
        matches!(self, Self::Verified)
    }

    #[inline]
    pub(crate) const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Speculative, _) | (_, Self::Speculative) => Self::Speculative,
            (Self::Uncertain, _) | (_, Self::Uncertain) => Self::Uncertain,
            (Self::Verified, Self::Verified) => Self::Verified,
        }
    }
}

/// Provenance tag explaining how a Tier 2 local type or method hit was derived.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum InferOrigin {
    #[default]
    Explicit,
    MethodProbe,
    StdCombinator,
    SolverNormalized,
    ConstraintSolved,
    SpeculativeFallback,
}

/// Result of strict Rust Autoderef + Inherent-vs-Trait-in-Scope Method Probe.
#[derive(Clone, Debug)]
pub(crate) struct MethodProbeHit {
    pub method_def: GlobalDefId,
    pub trait_def: Option<GlobalDefId>,
    pub receiver_step_ty: TypeExpr,
    pub subst: FxHashMap<String, TypeExpr>,
    /// Populated with all competing method defs when >= 2 distinct in-scope traits
    /// provide the same method on the same receiver step (`rustc E0034`).
    pub ambiguous_defs: Vec<GlobalDefId>,
    pub certainty: InferCertainty,
    pub origin: InferOrigin,
}

impl MethodProbeHit {
    #[inline]
    pub(crate) fn verified(
        method_def: GlobalDefId,
        trait_def: Option<GlobalDefId>,
        receiver_step_ty: TypeExpr,
        subst: FxHashMap<String, TypeExpr>,
    ) -> Self {
        Self {
            method_def,
            trait_def,
            receiver_step_ty,
            subst,
            ambiguous_defs: Vec::new(),
            certainty: InferCertainty::Verified,
            origin: InferOrigin::MethodProbe,
        }
    }

    #[inline]
    pub(crate) fn with_certainty(
        method_def: GlobalDefId,
        trait_def: Option<GlobalDefId>,
        receiver_step_ty: TypeExpr,
        subst: FxHashMap<String, TypeExpr>,
        certainty: InferCertainty,
        origin: InferOrigin,
    ) -> Self {
        Self {
            method_def,
            trait_def,
            receiver_step_ty,
            subst,
            ambiguous_defs: Vec::new(),
            certainty,
            origin,
        }
    }
}

/// Complete ephemeral Tier 2 analysis result for the single function containing `cursor_offset`.
#[derive(Clone, Debug, Default)]
pub(crate) struct FnInferResult {
    /// If cursor sits on a method call name (`recv.method(...)`), the strict method probe hit.
    pub cursor_method: Option<MethodProbeHit>,
    /// Instantiated return type for `cursor_method` (for Hover display).
    pub cursor_method_ret_ty: Option<TypeExpr>,
    /// True when `cursor_method` is an unambiguous trait method called on a fully concrete
    /// (non-generic, wildcard-free) receiver `Self` type (for `Self = ConcreteType` hover display).
    pub cursor_method_self_concrete: bool,
    /// If cursor sits on a field access (`recv.field`), the resolved field & instantiated type.
    pub cursor_field: Option<(GlobalDefId, TypeExpr)>,
    /// If cursor sits on a tuple index access (`pair.0` or `tup.1`),
    /// `(optional_tuple_struct_def, field_index, is_pub, concrete_field_ty)`.
    pub cursor_tuple_field: Option<(Option<GlobalDefId>, usize, bool, TypeExpr)>,
    /// If cursor sits on a local binding (decl or ref), `(name, instantiated_ty, decl_start, decl_len)`.
    pub cursor_local: Option<(String, TypeExpr, u32, u32)>,
    /// General inferred type of the expression under the cursor (for `goto_type_def`).
    pub cursor_expr_ty: Option<TypeExpr>,
    /// Call-site generic substitutions keyed by `CALL_EXPR` node id (for generic `signatureHelp`).
    pub call_substs: FxHashMap<u32, FxHashMap<String, TypeExpr>>,
    /// All method calls in this function: `method_name_byte_start -> (receiver_ty, probe_hit)`.
    pub method_calls: FxHashMap<u32, (TypeExpr, Option<MethodProbeHit>)>,
    /// All field accesses in this function: `field_name_byte_start -> (receiver_ty, resolved_field)`.
    pub field_accesses: FxHashMap<u32, (TypeExpr, Option<GlobalDefId>)>,
    /// Method/field byte offsets whose receiver or proof depended on `Certainty::Maybe` deep
    /// normalization or speculative fallback (usable for display/ranking, rejected by strict refs/rename).
    pub uncertain_norm_offsets: FxHashSet<u32>,
    /// Inference certainty & origin for the tightest expression / method under the cursor.
    #[allow(dead_code)]
    pub cursor_certainty: InferCertainty,
    #[allow(dead_code)]
    pub cursor_origin: InferOrigin,
}

/// Complete read-only per-function Tier 2 snapshot produced by [`analyze_fn_for_stats`].
/// Dropped immediately after `rsym stats` classifies all sites in the function.
pub(crate) struct FnStatsSnapshot {
    pub param_env: FnParamEnv,
    pub expr_types: FxHashMap<u32, TypeExpr>,
    pub expr_unresolved_params: FxHashMap<u32, Vec<String>>,
    pub tok_locals: FxHashMap<u32, (String, TypeExpr, u32, u32)>,
    pub decl_unresolved_params: FxHashMap<u32, Vec<String>>,
    pub method_hits: FxHashMap<u32, (TypeExpr, Option<MethodProbeHit>, Option<TypeExpr>)>,
    pub field_hits: FxHashMap<u32, (TypeExpr, Option<GlobalDefId>, Option<TypeExpr>)>,
    pub tuple_field_hits: FxHashMap<u32, (Option<GlobalDefId>, usize, bool, TypeExpr)>,
    pub local_fn_names: FxHashSet<String>,
    pub method_probe_count: u64,
    pub field_probe_count: u64,
}

/// Run full-body ephemeral Tier 2 inference on `fn_node` (no active-range pruning) and return
/// all inferred types, bindings, method probes, and field probes for `rsym stats`.
pub(crate) fn analyze_fn_for_stats<'r>(
    tree: &SyntaxTree,
    session: &mut Tier2Session<'r>,
    in_scope_traits: &mut Option<InScopeTraitsList>,
    scope: Tier2Scope<'_>,
    fn_node: u32,
) -> FnStatsSnapshot {
    let mut uses = collect_fn_local_use_texts(tree, scope.src, fn_node);
    collect_file_cfg_use_aliases(scope.src, &mut uses);
    session.pending_fn_local_uses = uses;
    session.parsed_fn_local_uses = None;
    session.resolved_fn_local_traits = None;
    session.resolved_fn_local_items = None;

    let param_env = build_fn_param_env(tree, fn_node, session, scope);

    let mut ctx = FnInferCtx::new(
        tree,
        session,
        scope,
        param_env,
        in_scope_traits,
        infer::FnInferOpts {
            collect_inlays: false,
            active_range: None,
            cursor_tok_opt: None,
        },
    );
    ctx.walk_fn(fn_node);
    ctx.session.pending_fn_local_uses.clear();
    ctx.session.parsed_fn_local_uses = None;
    ctx.session.resolved_fn_local_traits = None;
    ctx.session.resolved_fn_local_items = None;

    FnStatsSnapshot {
        param_env: ctx.param_env,
        expr_types: ctx.expr_types,
        expr_unresolved_params: ctx.expr_unresolved_params,
        tok_locals: ctx.tok_locals,
        decl_unresolved_params: ctx.decl_unresolved_params,
        method_hits: ctx.method_hits,
        field_hits: ctx.field_hits,
        tuple_field_hits: ctx.tuple_field_hits,
        local_fn_names: ctx.seen_local_fns,
        method_probe_count: ctx.method_probe_count,
        field_probe_count: ctx.field_probe_count,
    }
}

// ============================================================================
// Enclosing Function Generic Parameter Environment (`FnParamEnv`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub(crate) struct FnParamEnv {
    /// Generic type parameter name -> parameter index in solver (`0, 1, 2, ...`).
    pub type_params: FxHashMap<String, u32>,
    /// Reverse lookup `index -> name` for lifting solver types back to `TypeExpr`.
    pub param_names: Vec<String>,
    /// Syntactic trait bounds per type parameter name (e.g. `"T" -> [MyTrait, Iterator<Item = User>]`).
    pub bounds_by_param: FxHashMap<String, Vec<ParsedTraitBound>>,
    /// Syntactic `where` predicates on non-param types (e.g. `Self: Clone`).
    pub extra_preds: Vec<(TypeExpr, Vec<ParsedTraitBound>)>,
    /// Associated-type trait bounds (`(owner_param_or_empty, assoc_name) -> "T2 + 'static"`),
    /// parsed from both inline ATBs (`G: T<Assoc: T2 + 'static>`, `it: impl T<Assoc: T2>`) and
    /// `where` predicates (`where <G as T>::Assoc: T2`, `where L::Item: ToString`).
    pub assoc_bounds: FxHashMap<(String, String), String>,
    /// Associated-type equality bindings (`(owner_param, assoc_name) -> concrete_ty`),
    /// e.g. `G: T<Assoc = ()>` so inlay hints preserve explicit `()` projections.
    pub assoc_eq_types: FxHashMap<(String, String), TypeExpr>,
    /// Map `(param_name, assoc_name) -> declaring_trait_name` (e.g. `("T", "Bar") -> "Foo"`
    /// when `T: Foo` and `Foo` declares `type Bar`), for `<T as Foo>::Bar` inlay formatting.
    pub fn_assoc_trait: FxHashMap<(String, String), String>,
    /// Enclosing `Self` type (preserving generics like `MyStruct<T>`).
    pub self_ty: Option<TypeExpr>,
    /// Trait being implemented by an enclosing `impl Trait for Type` (or the enclosing `trait Trait`),
    /// which Rust makes automatically available as a candidate trait for method resolution inside
    /// its methods even without a `use` import (e.g. `impl std::fmt::Display for Error { ... self.kind.fmt(f) }`).
    pub enclosing_impl_trait: Option<(String, Option<GlobalDefId>)>,
    /// Lowered `WorldClause`s for `rustc_next_trait_solver` `ParamEnv`.
    pub world_clauses: Vec<WorldClause>,
}

impl FnParamEnv {
    pub(super) fn add_param(&mut self, name: &str) -> u32 {
        if let Some(&idx) = self.type_params.get(name) {
            return idx;
        }
        let idx = self.param_names.len() as u32;
        self.param_names.push(name.to_owned());
        self.type_params.insert(name.to_owned(), idx);
        idx
    }

    pub(super) fn is_type_param(&self, name: &str) -> bool {
        self.type_params.contains_key(name)
    }
}

// ============================================================================
// Ephemeral `Tier2Session` bridging `Resolver`/`DirtyOverlay` <-> `rsym-ty`
// ============================================================================

/// Ephemeral per-query cache of trait methods named `clean_method`, scanned ONLY for crates
/// actually reachable from `in_scope_traits` (zero unrelated external shard thrashing!).
#[derive(Default)]
pub(crate) struct MethodTraitsEntry {
    pub(super) overlay_scanned: bool,
    pub(super) scanned_crates: FxHashSet<u16>,
    pub(super) by_trait_id: FxHashMap<GlobalDefId, GlobalDefId>,
    pub(super) prelude_by_name: FxHashMap<String, (GlobalDefId, GlobalDefId)>,
}

/// Ephemeral per-query cache of visibly in-scope traits per `(crate_id, mod_id, inline_mod_path)`.
pub(crate) type InScopeTraitsList = Vec<(String, Option<GlobalDefId>)>;

// ============================================================================
// Public Entrypoints for `NavEngine`
// ============================================================================

/// Borrowed module/item scope without source text (used by `Tier2Session` method/completion probes).
#[derive(Copy, Clone)]
pub(crate) struct ModScope<'a> {
    pub crate_id: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
}

/// Borrowed lexical/module scope passed into ephemeral Tier 2 analysis entrypoints.
#[derive(Copy, Clone)]
pub(crate) struct Tier2Scope<'a> {
    pub crate_id: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub src: &'a str,
}

impl<'a> Tier2Scope<'a> {
    #[inline]
    pub(crate) fn mod_scope(self) -> ModScope<'a> {
        ModScope {
            crate_id: self.crate_id,
            from_mod: self.from_mod,
            inline_path: self.inline_path,
            enclosing_item: self.enclosing_item,
        }
    }
}

/// Zero-inference syntactic context extracted once per dot-member completion request to break
/// ties among candidates with identical `(match_rank, sort_tier, step_idx)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DotRankContext<'a> {
    /// Enclosing `let <name> = ...` binding name or `Struct { <field>: ... }` field init name.
    pub expected_name: Option<&'a str>,
    /// Simple head identifier of an explicit expected type (`let x: Ty = ...` or `fn -> Ty`).
    pub expected_ty_head: Option<&'a str>,
    /// Argument count of an immediately following existing call suffix (`(...)` or `::<...>(...)`).
    pub call_arg_count: Option<usize>,
}

/// Configuration for single-function Tier 2 dot-member completion.
#[derive(Copy, Clone)]
pub(crate) struct DotCompleteOpts<'a> {
    pub dot_byte: u32,
    pub prefix: &'a str,
    pub allow_snippet: bool,
    pub limit: usize,
    pub cancel: Option<&'a AtomicBool>,
}

/// Run ephemeral Tier 2 analysis reusing an already-built `SyntaxTree`.
/// Drops 100% of `QueryArena` and `MockWorld` before returning.
pub(crate) fn analyze_fn_in_tree(
    tree: &SyntaxTree,
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    scope: Tier2Scope<'_>,
    cursor_offset: u32,
) -> Option<FnInferResult> {
    let mut session = Tier2Session::new(resolver, overlay);
    let mut in_scope_traits = None;
    analyze_fn_in_tree_with_session(
        tree,
        &mut session,
        &mut in_scope_traits,
        scope,
        cursor_offset,
        (cursor_offset, cursor_offset),
    )
}

/// Run ephemeral Tier 2 analysis ONCE across an entire function body range `[range.0, range.1]`
/// reusing an already-built `SyntaxTree` (used by `outgoing_calls` to avoid re-running Tier 2 per call site!).
pub(crate) fn analyze_fn_range_in_tree(
    tree: &SyntaxTree,
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    scope: Tier2Scope<'_>,
    probe_offset: u32,
    range: (u32, u32),
) -> Option<FnInferResult> {
    let mut session = Tier2Session::new(resolver, overlay);
    let mut in_scope_traits = None;
    analyze_fn_in_tree_with_session(
        tree,
        &mut session,
        &mut in_scope_traits,
        scope,
        probe_offset,
        range,
    )
}

/// Ephemeral single-function Tier 2 analysis scoped to `[target_range.0, target_range.1]` (used by
/// `run_stage2_verify` when verifying one or more candidate hits in the same function).
pub(crate) fn analyze_fn_for_targets_with_session<'r>(
    session: &mut Tier2Session<'r>,
    in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
    file_id: u16,
    scope: Tier2Scope<'_>,
    cursor_offset: u32,
    target_range: (u32, u32),
) -> Option<FnInferResult> {
    analyze_fn_for_ref_targets_with_session(
        session,
        in_scope_traits,
        file_id,
        scope,
        cursor_offset,
        target_range,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_fn_for_ref_targets_with_session<'r>(
    session: &mut Tier2Session<'r>,
    in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
    file_id: u16,
    scope: Tier2Scope<'_>,
    cursor_offset: u32,
    target_range: (u32, u32),
    need_method_hits: bool,
    target_method_name: Option<&str>,
) -> Option<FnInferResult> {
    let tree = session.resolver.build_syntax_tree_for_offset(
        scope.crate_id,
        file_id,
        scope.src,
        cursor_offset,
        session.overlay,
    );
    analyze_fn_in_tree_with_session_opts(
        &tree,
        session,
        in_scope_traits,
        scope,
        cursor_offset,
        target_range,
        need_method_hits,
        target_method_name,
    )
}

pub(crate) fn collect_fn_local_use_texts(
    tree: &SyntaxTree,
    src: &str,
    fn_node: u32,
) -> Vec<String> {
    let Some(body) = tree.find_child(fn_node, SyntaxKind::BLOCK_EXPR) else {
        return Vec::new();
    };
    let body_text = tree.node_text(src, body);
    if !body_text.contains("use ") && !body_text.contains("use\t") && !body_text.contains("use\n") {
        return Vec::new();
    }
    let mut texts: Vec<String> = Vec::new();
    fn find_uses(tree: &SyntaxTree, src: &str, nid: u32, out: &mut Vec<String>) {
        for c in tree.child_nodes(nid) {
            let k = tree.nodes[c as usize].kind;
            match k {
                SyntaxKind::USE => out.push(tree.node_text(src, c).to_owned()),
                SyntaxKind::FN
                | SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::IMPL
                | SyntaxKind::TRAIT => {}
                _ => find_uses(tree, src, c, out),
            }
        }
    }
    find_uses(tree, src, body, &mut texts);
    texts
}

/// Extract top-level `#[cfg(...)] use <path> as <Alias>;` statements from the current file's
/// source text (fast O(1) bailout when `" as "` is absent) so `#[cfg(not(test))]`-gated import
/// aliases like `use std::fs::File as StdFile;` / `use std::fs::OpenOptions as StdOpenOptions;`
/// resolve cleanly under active crate cfg even when shadowed by an inactive `#[cfg(test)]` sibling.
fn collect_file_cfg_use_aliases(src: &str, out: &mut Vec<String>) {
    if !src.contains(" as ") || !src.contains("use ") {
        return;
    }
    let mut pending_cfg: Option<&str> = None;
    let mut brace_depth = 0i32;
    for raw_line in src.lines() {
        let line = raw_line.trim();
        if brace_depth == 0 {
            if line.starts_with("#[cfg(") {
                pending_cfg = Some(line);
                continue;
            }
            if (line.starts_with("use ")
                || line.starts_with("pub use ")
                || line.starts_with("pub(crate) use ")
                || line.starts_with("pub(super) use "))
                && line.contains(" as ")
                && line.ends_with(';')
            {
                if let Some(cfg_line) = pending_cfg.take() {
                    out.push(format!("{cfg_line}\n{line}"));
                }
            } else if !line.is_empty() && !line.starts_with("//") && !line.starts_with("#[") {
                pending_cfg = None;
            }
        }
        for b in line.bytes() {
            match b {
                b'{' => brace_depth += 1,
                b'}' => brace_depth = (brace_depth - 1).max(0),
                _ => {}
            }
        }
    }
}

pub(crate) fn analyze_fn_in_tree_with_session<'r>(
    tree: &SyntaxTree,
    session: &mut Tier2Session<'r>,
    in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
    scope: Tier2Scope<'_>,
    cursor_offset: u32,
    target_range: (u32, u32),
) -> Option<FnInferResult> {
    analyze_fn_in_tree_with_session_opts(
        tree,
        session,
        in_scope_traits,
        scope,
        cursor_offset,
        target_range,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_fn_in_tree_with_session_opts<'r>(
    tree: &SyntaxTree,
    session: &mut Tier2Session<'r>,
    in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
    scope: Tier2Scope<'_>,
    cursor_offset: u32,
    target_range: (u32, u32),
    need_method_hits: bool,
    target_method_name: Option<&str>,
) -> Option<FnInferResult> {
    let mut cursor_tok = tree.find_token_at(cursor_offset)?;
    // When cursor sits directly at the right boundary of `_`, `'label`, `|`, a tuple index `.0` /
    // `Foo { 0: 0 }`, or an uninitialized `let x;`, `find_token_at` lands on the following
    // whitespace/colon/semicolon. Snap back onto the immediately adjacent hoverable token!
    if cursor_offset > 0
        && !matches!(
            tree.tokens[cursor_tok as usize].kind,
            SyntaxKind::IDENT
                | SyntaxKind::SELF_KW
                | SyntaxKind::SELF_TYPE_KW
                | SyntaxKind::UNDERSCORE
                | SyntaxKind::LIFETIME_IDENT
                | SyntaxKind::PIPE
                | SyntaxKind::PIPE2
                | SyntaxKind::L_PAREN
                | SyntaxKind::R_PAREN
                | SyntaxKind::DOT2
                | SyntaxKind::INT_NUMBER
                | SyntaxKind::FLOAT_NUMBER
                | SyntaxKind::STRING
                | SyntaxKind::BYTE_STRING
                | SyntaxKind::C_STRING
                | SyntaxKind::CHAR
                | SyntaxKind::BYTE
                | SyntaxKind::STAR
        )
        && let Some(prev_tok) = tree.find_token_at(cursor_offset - 1)
    {
        let pt = tree.tokens[prev_tok as usize];
        let is_uninit_let_ident = pt.kind == SyntaxKind::IDENT
            && tree.tokens[cursor_tok as usize].kind == SyntaxKind::SEMICOLON
            && pt.parent != u32::MAX
            && tree.nodes[pt.parent as usize].kind == SyntaxKind::NAME
            && {
                let name_p = tree.nodes[pt.parent as usize].parent;
                name_p != u32::MAX
                    && tree.nodes[name_p as usize].kind == SyntaxKind::IDENT_PAT
                    && {
                        let pat_p = tree.nodes[name_p as usize].parent;
                        pat_p != u32::MAX
                            && tree.nodes[pat_p as usize].kind == SyntaxKind::LET_STMT
                            && !tree.nodes[pat_p as usize].children.iter().any(|ch| {
                                matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::EQ)
                            })
                    }
            };
        if pt.byte_end == cursor_offset
            && (matches!(
                pt.kind,
                SyntaxKind::UNDERSCORE
                    | SyntaxKind::LIFETIME_IDENT
                    | SyntaxKind::PIPE
                    | SyntaxKind::PIPE2
                    | SyntaxKind::DOT2
                    | SyntaxKind::INT_NUMBER
            ) || is_uninit_let_ident)
        {
            cursor_tok = prev_tok;
        }
    }
    let cursor_parent = tree.tokens[cursor_tok as usize].parent;
    let fn_node = tree.enclosing_fn(cursor_parent)?;

    let mut uses = collect_fn_local_use_texts(tree, scope.src, fn_node);
    collect_file_cfg_use_aliases(scope.src, &mut uses);
    session.pending_fn_local_uses = uses;
    session.parsed_fn_local_uses = None;
    session.resolved_fn_local_traits = None;
    session.resolved_fn_local_items = None;

    let param_env = build_fn_param_env(tree, fn_node, session, scope);

    let mut ctx = FnInferCtx::new(
        tree,
        session,
        scope,
        param_env,
        in_scope_traits,
        infer::FnInferOpts {
            collect_inlays: false,
            active_range: Some(target_range),
            cursor_tok_opt: Some((cursor_tok, cursor_offset)),
        },
    );
    ctx.need_method_hits = need_method_hits;
    ctx.target_method_name = target_method_name;
    ctx.walk_fn(fn_node);
    ctx.session.pending_fn_local_uses.clear();
    ctx.session.parsed_fn_local_uses = None;
    ctx.session.resolved_fn_local_traits = None;
    ctx.session.resolved_fn_local_items = None;

    let tok_start = tree.tokens[cursor_tok as usize].byte_start;
    let tok_end = tree.tokens[cursor_tok as usize].byte_end;
    let tok_kind = tree.tokens[cursor_tok as usize].kind;
    let mut cursor_local = ctx
        .tok_locals
        .get(&cursor_tok)
        .cloned()
        .or(ctx.cursor_macro_local)
        .or(ctx.cursor_uninit_local)
        .map(|(n, mut ty, ds, dl)| {
            if let Some(ov) = ctx.decl_display_overrides.get(&ds) {
                ty = TypeExpr::simple(ov.clone());
            } else {
                format_array_len_for_hover(&mut ty);
            }
            (n, ty, ds, dl)
        });
    // Cursor-only lifetime hover inside function signatures/bodies (`fn foo<'lifetime>(_: &'lifetime ()) {}`).
    if cursor_local.is_none()
        && tok_kind == SyntaxKind::LIFETIME_IDENT
        && cursor_parent != u32::MAX
        && matches!(
            tree.nodes[cursor_parent as usize].kind,
            SyntaxKind::LIFETIME | SyntaxKind::LIFETIME_PARAM
        )
    {
        let lname = tree.tok_text(scope.src, cursor_tok).to_owned();
        if !lname.is_empty() {
            cursor_local = Some((
                lname.clone(),
                TypeExpr::simple(lname),
                tok_start,
                tok_end.saturating_sub(tok_start),
            ));
        }
    }
    let (cursor_method, cursor_method_ret_ty) = match ctx.method_hits.get(&tok_start) {
        Some((_, hit, ret)) => (hit.clone(), ret.clone()),
        None => (None, None),
    };
    let cursor_method_self_concrete = cursor_method.as_ref().is_some_and(|hit| {
        if hit.trait_def.is_none() || !hit.ambiguous_defs.is_empty() {
            return false;
        }
        let self_ty = helpers::unref_ty(&hit.receiver_step_ty);
        !helpers::contains_wildcard(&self_ty)
            && !self_ty.is_impl_trait
            && !self_ty.is_dyn_trait
            && !self_ty.is_closure()
            && !type_expr_has_fn_param(&self_ty, &ctx.param_env)
    });
    let cursor_field = ctx
        .field_hits
        .get(&tok_start)
        .and_then(|(_, fdef, fty)| Some(((*fdef)?, fty.clone()?)));
    let cursor_tuple_field = ctx.tuple_field_hits.get(&tok_start).cloned();
    // Cursor-only literal hover (`"..."`, `r"..."`, `c"..."`, `b"..."`, `b'...'`, `'...'`,
    // `1.0f16`, `0x12423423`, etc.) inside function bodies (never overriding tuple fields `.0`).
    if cursor_local.is_none()
        && cursor_tuple_field.is_none()
        && cursor_method.is_none()
        && cursor_field.is_none()
        && cursor_parent != u32::MAX
        && tree.nodes[cursor_parent as usize].kind == SyntaxKind::LITERAL
        && matches!(
            tok_kind,
            SyntaxKind::STRING
                | SyntaxKind::BYTE_STRING
                | SyntaxKind::C_STRING
                | SyntaxKind::CHAR
                | SyntaxKind::BYTE
                | SyntaxKind::FLOAT_NUMBER
                | SyntaxKind::INT_NUMBER
        )
    {
        let raw_lit = tree.tok_text(scope.src, cursor_tok);
        let inferred_opt = ctx.expr_types.get(&cursor_parent);
        let lit_ty = format_literal_hover_type(tok_kind, raw_lit, inferred_opt, ctx.session);
        cursor_local = Some((
            raw_lit.to_owned(),
            TypeExpr::simple(lit_ty),
            tok_start,
            tok_end.saturating_sub(tok_start),
        ));
    }

    // Find tightest enclosing expression type (and certainty/origin) for `goto_type_def` & hover.
    let mut cursor_expr_ty = cursor_local.as_ref().map(|(_, ty, _, _)| ty.clone());
    let mut cursor_certainty = cursor_method
        .as_ref()
        .map_or(InferCertainty::Verified, |h| h.certainty);
    let mut cursor_origin = cursor_method
        .as_ref()
        .map_or(InferOrigin::Explicit, |h| h.origin);
    {
        let mut cur = cursor_parent;
        while cur != u32::MAX && (cur as usize) < tree.nodes.len() {
            if let Some(&(c, o)) = ctx.expr_certainty.get(&cur) {
                cursor_certainty = cursor_certainty.join(c);
                if cursor_origin == InferOrigin::Explicit {
                    cursor_origin = o;
                }
            }
            if cursor_expr_ty.is_none()
                && let Some(t) = ctx.expr_types.get(&cur)
            {
                cursor_expr_ty = Some(t.clone());
                break;
            }
            if tree.nodes[cur as usize].kind == SyntaxKind::FN {
                break;
            }
            cur = tree.nodes[cur as usize].parent;
        }
    }

    let call_substs = ctx.call_substs;
    let uncertain_norm_offsets = ctx.uncertain_norm_offsets;
    let method_calls = ctx
        .method_hits
        .into_iter()
        .map(|(k, (rty, hit, _))| (k, (rty, hit)))
        .collect();
    let field_accesses = ctx
        .field_hits
        .into_iter()
        .map(|(k, (rty, fdef, _))| (k, (rty, fdef)))
        .collect();

    Some(FnInferResult {
        cursor_method,
        cursor_method_ret_ty,
        cursor_method_self_concrete,
        cursor_field,
        cursor_tuple_field,
        cursor_local,
        cursor_expr_ty,
        call_substs,
        method_calls,
        field_accesses,
        uncertain_norm_offsets,
        cursor_certainty,
        cursor_origin,
    })
}

/// Fast, strictly budgeted single-method-call probe used by completion call-argument expected-type
/// extraction (`x.bar(<cursor>)`). Skips giant functions (> 10 KiB) and bounds steps/probes so
/// completion P95 stays fast (`<= 5–7 ms`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_fn_method_call_budgeted(
    tree: &SyntaxTree,
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    scope: Tier2Scope<'_>,
    method_tok_start: u32,
    method_name: &str,
) -> Option<(TypeExpr, MethodProbeHit)> {
    let cursor_tok = tree.find_token_at(method_tok_start)?;
    let fn_node = tree
        .ancestors(tree.tokens[cursor_tok as usize].parent)
        .into_iter()
        .find(|&n| tree.nodes[n as usize].kind == SyntaxKind::FN)?;
    let fn_len = tree.nodes[fn_node as usize]
        .byte_end
        .saturating_sub(tree.nodes[fn_node as usize].byte_start);
    if fn_len > 10 * 1024 {
        return None;
    }
    let mut session = Tier2Session::new(resolver, overlay);
    session.pending_fn_local_uses = collect_fn_local_use_texts(tree, scope.src, fn_node);
    collect_file_cfg_use_aliases(scope.src, &mut session.pending_fn_local_uses);
    session.parsed_fn_local_uses = None;
    session.resolved_fn_local_traits = None;
    session.resolved_fn_local_items = None;
    let param_env = build_fn_param_env(tree, fn_node, &mut session, scope);
    let mut in_scope_traits = None;
    let method_tok_end = method_tok_start.saturating_add(method_name.len() as u32);
    let mut ctx = FnInferCtx::new(
        tree,
        &mut session,
        scope,
        param_env,
        &mut in_scope_traits,
        infer::FnInferOpts {
            collect_inlays: false,
            active_range: Some((method_tok_start, method_tok_end)),
            cursor_tok_opt: Some((cursor_tok, method_tok_start)),
        },
    );
    ctx.need_method_hits = true;
    ctx.target_method_name = Some(method_name);
    ctx.infer_step_budget = 800;
    ctx.probe_budget = 24;
    ctx.walk_fn(fn_node);
    ctx.method_hits
        .remove(&method_tok_start)
        .and_then(|(rty, hit_opt, _)| hit_opt.map(|hit| (rty, hit)))
}

/// Infer the type of the tightest expression node matching `[range.0, range.1]` inside
/// its enclosing function (ephemeral, zero retained RAM — used by `experimental/hoverRange`).
pub(crate) fn infer_expr_type_in_range(
    tree: &SyntaxTree,
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    scope: Tier2Scope<'_>,
    range: (u32, u32),
) -> Option<(TypeExpr, u32, u32)> {
    let src = scope.src;
    // Trim surrounding whitespace from the requested range.
    let mut s = (range.0 as usize).min(src.len());
    let mut e = (range.1 as usize).min(src.len()).max(s);
    while s < e && src.as_bytes()[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && src.as_bytes()[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    if s >= e {
        return None;
    }
    let trim_s = s as u32;
    let trim_e = e as u32;
    let tok = tree.find_token_at(trim_s)?;
    let fn_node = tree.enclosing_fn(tree.tokens[tok as usize].parent)?;
    // A valid ranged hover selection MUST lie strictly inside the enclosing function's body block
    // (never spanning across items, starting at the function signature, or selecting the function's
    // own outer `{ ... }` braces — `hover_range_shows_nothing_when_invalid`).
    let fn_body = tree.find_child(fn_node, SyntaxKind::BLOCK_EXPR)?;
    let body_node = &tree.nodes[fn_body as usize];
    if body_node.byte_start == u32::MAX
        || trim_s <= body_node.byte_start
        || trim_e > body_node.byte_end
    {
        return None;
    }

    let mut session = Tier2Session::new(resolver, overlay);
    let mut in_scope_traits = None;
    let param_env = build_fn_param_env(tree, fn_node, &mut session, scope);
    session.pending_fn_local_uses = collect_fn_local_use_texts(tree, src, fn_node);
    session.parsed_fn_local_uses = None;
    session.resolved_fn_local_traits = None;
    session.resolved_fn_local_items = None;
    let mut ctx = FnInferCtx::new(
        tree,
        &mut session,
        scope,
        param_env,
        &mut in_scope_traits,
        infer::FnInferOpts {
            collect_inlays: false,
            active_range: Some((trim_s, trim_e)),
            cursor_tok_opt: None,
        },
    );
    ctx.walk_fn(fn_node);
    ctx.session.pending_fn_local_uses.clear();
    ctx.session.parsed_fn_local_uses = None;
    ctx.session.resolved_fn_local_traits = None;
    ctx.session.resolved_fn_local_items = None;

    // Prefer an exact local binding/reference token span (e.g. selecting `x` in `let x = 0;`)
    // over an enclosing `BLOCK_EXPR` that evaluates to `()`.
    for (&tid, (_, ty, _, _)) in &ctx.tok_locals {
        let tok = tree.tokens[tid as usize];
        if tok.byte_start == trim_s && tok.byte_end == trim_e {
            let mut res_ty = ty.clone();
            ctx.restore_adt_default_generic_args(&mut res_ty);
            format_array_len_for_hover(&mut res_ty);
            return Some((res_ty, tok.byte_start, tok.byte_end));
        }
    }

    // Exact function-callee path range inside a call expression (e.g. selecting `f` in
    // `f(&[1, 2, 3, 4, 5])` -> `fn f<i32>(&[i32])` for `hover_range_functions`)!
    for (&call_nid, subst) in &ctx.call_substs {
        if let Some(callee) = tree.first_non_attr_child(call_nid)
            && tree.nodes[callee as usize].kind == SyntaxKind::PATH_EXPR
        {
            let cn = &tree.nodes[callee as usize];
            if cn.byte_start == trim_s && cn.byte_end == trim_e {
                let raw_callee = tree.node_text(src, callee).trim();
                let segs: Vec<&str> = raw_callee.split("::").collect();
                let defs = ctx.session.resolve_path_cached(
                    scope.crate_id,
                    scope.from_mod,
                    scope.inline_path,
                    scope.enclosing_item,
                    &segs,
                    raw_callee.starts_with("::"),
                );
                if let Some(&fdef) = defs
                    .iter()
                    .find(|&&d| resolver.def_kind(d, overlay) == Some(rsym_store::DefKind::Fn))
                    && let Some(finfo) = resolver.def_info(fdef, overlay)
                {
                    let fsig = crate::sig::parse_fn_sig(&finfo.signature);
                    let mut out = format!("fn {}", finfo.name);
                    if !fsig.generics.type_params.is_empty() {
                        let gargs: Vec<String> = fsig
                            .generics
                            .type_params
                            .iter()
                            .map(|gp| {
                                subst
                                    .get(&gp.name)
                                    .map(TypeExpr::display_string)
                                    .unwrap_or_else(|| gp.name.clone())
                            })
                            .collect();
                        out.push('<');
                        out.push_str(&gargs.join(", "));
                        out.push('>');
                    }
                    let ptypes: Vec<String> = fsig
                        .params
                        .iter()
                        .map(|(_, pt)| pt.substitute_params(subst).display_string())
                        .collect();
                    out.push('(');
                    out.push_str(&ptypes.join(", "));
                    out.push(')');
                    if let Some(ref rt) = fsig.ret_ty {
                        let rdisp = rt.substitute_params(subst).display_string();
                        if !rdisp.is_empty() && rdisp != "()" {
                            out.push_str(" -> ");
                            out.push_str(&rdisp);
                        }
                    }
                    return Some((TypeExpr::simple(out), cn.byte_start, cn.byte_end));
                }
            }
        }
    }

    // Find tightest inferred expression covering `[trim_s, trim_e]` (excluding the enclosing fn's
    // outer `BLOCK_EXPR`/`STMT_LIST` so we check statements cleanly first).
    let mut best_expr: Option<(u32, u32, u32, TypeExpr)> = None;
    for (&nid, ty) in &ctx.expr_types {
        if nid == fn_body {
            continue;
        }
        let n = &tree.nodes[nid as usize];
        if n.kind == SyntaxKind::STMT_LIST
            || n.byte_start == u32::MAX
            || n.byte_start > trim_s
            || n.byte_end < trim_e
        {
            continue;
        }
        let span_len = n.byte_end.saturating_sub(n.byte_start);
        if best_expr
            .as_ref()
            .is_none_or(|(_, bs, be, _)| span_len < be.saturating_sub(*bs))
        {
            best_expr = Some((nid, n.byte_start, n.byte_end, ty.clone()));
        }
    }
    if let Some((best_nid, bs, be, mut ty)) = best_expr {
        let bkind = tree.nodes[best_nid as usize].kind;
        // 1. Try-expression range hover (`Result<(), BarError>?` -> `Try Error Type` / `Propagated as`,
        //    custom `NotResult<(), Short>?` -> `Try Target Type` / `Propagated as`).
        if bkind == SyntaxKind::TRY_EXPR
            && let Some(inner_nid) = tree.first_non_attr_child(best_nid)
            && let Some(inner_ty) = ctx.expr_types.get(&inner_nid)
            && let Some(fn_ret) = fn_declared_ret_ty(tree, src, fn_node)
        {
            if inner_ty.head_name() == Some("Result")
                && fn_ret.head_name() == Some("Result")
                && let (Some(inner_err), Some(ret_err)) = (inner_ty.args.get(1), fn_ret.args.get(1))
            {
                let e1 = infer::format_type_with_wrappers(inner_err);
                let e2 = infer::format_type_with_wrappers(ret_err);
                if !e1.is_empty() && !e2.is_empty() && e1 != e2 {
                    return Some((
                        TypeExpr::simple(format!("Try Error Type: {e1}\nPropagated as: {e2}")),
                        bs,
                        be,
                    ));
                }
            } else if !matches!(
                inner_ty.head_name(),
                Some("Result" | "Option" | "ControlFlow" | "Poll")
            ) {
                let t1 = infer::format_type_with_wrappers(inner_ty);
                let t2 = infer::format_type_with_wrappers(&fn_ret);
                if !t1.is_empty() && !t2.is_empty() && t1 != t2 {
                    return Some((
                        TypeExpr::simple(format!("Try Target Type: {t1}\nPropagated as: {t2}")),
                        bs,
                        be,
                    ));
                }
            }
        }
        // 2. Deref-expression range hover (`*x` on `Deref`-implementing ADT, with optional coercion).
        if bkind == SyntaxKind::PREFIX_EXPR
            && tree.nodes[best_nid as usize].children.iter().any(|ch| {
                matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::STAR)
            })
            && let Some(inner_nid) = tree.first_non_attr_child(best_nid)
            && let Some(inner_ty) = ctx.expr_types.get(&inner_nid)
            && !inner_ty.is_ref
            && !inner_ty.is_raw_ptr
            && !inner_ty.is_slice()
        {
            let from_disp = infer::format_type_with_wrappers(inner_ty);
            let to_disp = infer::format_type_with_wrappers(&ty);
            if !from_disp.is_empty() && !to_disp.is_empty() && from_disp != to_disp {
                if let Some(coerced) = enclosing_let_coercion_display(tree, src, best_nid, &to_disp)
                {
                    return Some((
                        TypeExpr::simple(format!(
                            "Dereferenced from: {from_disp}\nTo type: {to_disp}\nCoerced to: {coerced}"
                        )),
                        bs,
                        be,
                    ));
                }
                return Some((
                    TypeExpr::simple(format!(
                        "Dereferenced from: {from_disp}\nTo type: {to_disp}"
                    )),
                    bs,
                    be,
                ));
            }
        }
        // 3. Coercion range hover (`let x: &u32 = &&&&&0;`, `let x: *const u32 = &0;`).
        ctx.restore_adt_default_generic_args(&mut ty);
        format_array_len_for_hover(&mut ty);
        let raw_disp = infer::format_type_with_wrappers(&ty);
        if let Some(coerced) = enclosing_let_coercion_display(tree, src, best_nid, &raw_disp) {
            return Some((
                TypeExpr::simple(format!("Type: {raw_disp}\nCoerced to: {coerced}")),
                bs,
                be,
            ));
        }
        if raw_disp != ty.display_string() {
            return Some((TypeExpr::simple(raw_disp), bs, be));
        }
        return Some((ty, bs, be));
    }

    // Selections inside a `LET_STMT` (e.g. ` = ` in `let expr = [1, 2, 3, 4]`) or covering
    // statements inside the function body (`f(&[1, 2, 3, 4, 5]); }`) evaluate to `()`
    // (`hover_range_shows_unit_for_statements`)!
    let mut covering_stmt: Option<(u32, u32)> = None;
    for n in &tree.nodes {
        if !matches!(n.kind, SyntaxKind::LET_STMT | SyntaxKind::EXPR_STMT)
            || n.byte_start == u32::MAX
        {
            continue;
        }
        let covers = n.byte_start <= trim_s && n.byte_end >= trim_e;
        let starts_at_stmt_to_body_end =
            n.byte_start == trim_s && n.byte_end <= trim_e && trim_e == body_node.byte_end;
        if covers || starts_at_stmt_to_body_end {
            let is_unit_stmt = n.kind == SyntaxKind::LET_STMT
                || n.children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON)
                });
            if is_unit_stmt {
                covering_stmt = Some((n.byte_start, n.byte_end));
                break;
            }
        }
    }
    if let Some((bs, be)) = covering_stmt {
        return Some((TypeExpr::simple("()"), bs, be));
    }
    None
}

/// Format concrete fixed-size array lengths (`[T; N]` / `&[T; N]`) strictly at the final Hover
/// display boundary (never during inference or probing), so `TypeExpr::display_string()` renders
/// `[u32; 8]`, `[i32; 4]`, `&[i32; 5]` cleanly (`array_repeat_exp`, `hover_range_arrays`,
/// `hover_range_functions`).
fn format_array_len_for_hover(ty: &mut TypeExpr) {
    for a in &mut ty.args {
        format_array_len_for_hover(a);
    }
    if ty.is_array
        && ty.is_slice()
        && let Some(len) = ty.array_len
    {
        let inner = ty
            .args
            .first()
            .map(TypeExpr::display_string)
            .unwrap_or_else(|| "_".to_owned());
        ty.path = vec![format!("[{inner}; {len}]")];
        ty.args.clear();
        ty.is_array = false;
        ty.array_len = None;
    }
}

fn fn_declared_ret_ty(tree: &SyntaxTree, src: &str, fn_node: u32) -> Option<TypeExpr> {
    let hdr = helpers::extract_fn_header_text(tree, src, fn_node);
    parse_fn_sig(&hdr).ret_ty
}

/// If `expr_nid` is the direct initializer of a `let x: ExpectedTy = expr;` where `ExpectedTy`
/// represents a Rust coercion target (deref/ref-depth reduction `&&&&&u32 -> &u32` or ref-to-ptr
/// `&u32 -> *const u32`), return the formatted coercion target display string.
fn enclosing_let_coercion_display(
    tree: &SyntaxTree,
    src: &str,
    expr_nid: u32,
    raw_expr_disp: &str,
) -> Option<String> {
    let parent = tree.nodes[expr_nid as usize].parent;
    if parent == u32::MAX || tree.nodes[parent as usize].kind != SyntaxKind::LET_STMT {
        return None;
    }
    // Extract explicit type annotation between `:` and `=`.
    let mut seen_colon = false;
    let mut seen_eq = false;
    let mut ann_node = None;
    let mut rhs_node = None;
    for &ch in &tree.nodes[parent as usize].children {
        match ch {
            Child::Tok(t) => match tree.tokens[t as usize].kind {
                SyntaxKind::COLON if !seen_eq => seen_colon = true,
                SyntaxKind::EQ => seen_eq = true,
                _ => {}
            },
            Child::Node(c) => {
                if tree.nodes[c as usize].kind == SyntaxKind::ATTR {
                    continue;
                }
                if seen_colon && !seen_eq && ann_node.is_none() {
                    ann_node = Some(c);
                } else if seen_eq && rhs_node.is_none() {
                    rhs_node = Some(c);
                }
            }
        }
    }
    if rhs_node != Some(expr_nid) {
        return None;
    }
    let ann_txt = tree.node_text(src, ann_node?).trim();
    if ann_txt.is_empty() || ann_txt == "_" || ann_txt == raw_expr_disp {
        return None;
    }
    let is_ref_or_ptr_coercion = (raw_expr_disp.starts_with('&')
        && (ann_txt.starts_with('&')
            || ann_txt.starts_with("*const ")
            || ann_txt.starts_with("*mut ")))
        || (raw_expr_disp.starts_with("*mut ") && ann_txt.starts_with("*const "));
    is_ref_or_ptr_coercion.then(|| ann_txt.to_owned())
}

/// Compute the Rust display type for a standalone literal token hover (`string_literal`,
/// `cstring_literal`, `rawstring_literal`, `byte_string_literal`, `byte_literal`, `char_literal`,
/// `float_literal`, `int_literal`).
fn format_literal_hover_type(
    tok_kind: SyntaxKind,
    raw_lit: &str,
    inferred_opt: Option<&TypeExpr>,
    session: &Tier2Session<'_>,
) -> String {
    match tok_kind {
        SyntaxKind::STRING => "&'static str".to_owned(),
        SyntaxKind::C_STRING => {
            let has_cstr = session.has_sysroot_core
                || !session
                    .resolver
                    .world()
                    .lookup_exact_symbol("CStr")
                    .is_empty();
            if has_cstr {
                "&'static CStr".to_owned()
            } else {
                "&'static {unknown}".to_owned()
            }
        }
        SyntaxKind::BYTE_STRING => {
            let len = byte_string_literal_len(raw_lit);
            format!("&'static [u8; {len}]")
        }
        SyntaxKind::BYTE => "u8".to_owned(),
        SyntaxKind::CHAR => "char".to_owned(),
        SyntaxKind::FLOAT_NUMBER => {
            for &suf in &["f128", "f64", "f32", "f16"] {
                if raw_lit.ends_with(suf) {
                    return suf.to_owned();
                }
            }
            "f64".to_owned()
        }
        SyntaxKind::INT_NUMBER => {
            if let Some(suf) = crate::std_tables::parse_numeric_literal_suffix(raw_lit) {
                return suf.to_owned();
            }
            inferred_opt
                .map(TypeExpr::display_string)
                .filter(|s| !s.is_empty() && s != "_")
                .unwrap_or_else(|| "i32".to_owned())
        }
        _ => inferred_opt
            .map(TypeExpr::display_string)
            .unwrap_or_else(|| "i32".to_owned()),
    }
}

/// Compute the exact decoded byte length of a Rust byte string literal (`b"..."` or `br#"..."#`).
fn byte_string_literal_len(raw: &str) -> usize {
    if let Some(after_br) = raw.strip_prefix("br") {
        let hashes = after_br.bytes().take_while(|&b| b == b'#').count();
        let body = after_br
            .get(hashes + 1..after_br.len().saturating_sub(hashes + 1))
            .unwrap_or("");
        return body.len();
    }
    let Some(body) = raw.strip_prefix("b\"").and_then(|s| s.strip_suffix('"')) else {
        return 0;
    };
    let bytes = body.as_bytes();
    let mut i = 0usize;
    let mut len = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'x' if i + 3 < bytes.len() => {
                    len += 1;
                    i += 4;
                }
                b'\n' => {
                    i += 2;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                }
                _ => {
                    len += 1;
                    i += 2;
                }
            }
        } else {
            len += 1;
            i += 1;
        }
    }
    len
}

/// Collect lightweight read-only type `InlayHintInfo`s for functions overlapping `[range.0, range.1]`,
/// strictly bounded to `MAX_VIEWPORT_INLAY_FNS` per request and 100% ephemeral (0 retained RAM).
pub(crate) fn collect_viewport_inlay_hints(
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    file_id: u16,
    scope: Tier2Scope<'_>,
    range: (u32, u32),
    include_param_names: bool,
    cancel: Option<&AtomicBool>,
) -> Vec<InlayHintInfo> {
    let (start_byte, end_byte) = range;
    let crate_id = scope.crate_id;
    let from_mod = scope.from_mod;
    let inline_path = scope.inline_path;
    let src = scope.src;
    let mut all_hints = Vec::new();
    let tree = resolver.build_syntax_tree_for_range(
        crate_id,
        file_id,
        src,
        start_byte,
        end_byte,
        MAX_VIEWPORT_INLAY_FNS,
        true,
        overlay,
    );
    if tree.nodes.is_empty() {
        return all_hints;
    }
    let mut session = Tier2Session::new(resolver, overlay);
    session.check_trait_ambiguity = false;
    let mut traits_by_inline: FxHashMap<(u32, Vec<String>), Option<InScopeTraitsList>> =
        FxHashMap::default();
    let ov_file = overlay.and_then(|ov| ov.get(crate_id, file_id));
    let shard = if ov_file.is_none() {
        resolver.cache().get_shard(crate_id)
    } else {
        None
    };
    let mod_tree = if ov_file.is_none() {
        resolver.get_mod_tree(crate_id)
    } else {
        None
    };

    let mut processed = 0usize;

    for (nid, node) in tree.nodes.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        if node.kind != SyntaxKind::FN {
            continue;
        }
        let Some(body_id) = tree.find_child(nid as u32, SyntaxKind::BLOCK_EXPR) else {
            continue;
        };
        let body = &tree.nodes[body_id as usize];
        if body.byte_end < start_byte || body.byte_start >= end_byte {
            continue;
        }
        processed += 1;
        if processed > MAX_VIEWPORT_INLAY_FNS {
            break;
        }
        let (fn_mod, fn_inline_owned) = if let Some(of) = ov_file {
            let p = inline_mod_path_for_node(&tree, src, nid as u32);
            let eff = if p.is_empty() {
                inline_path.to_vec()
            } else {
                p
            };
            (of.owning_mod, eff)
        } else if let (Some(sh), Some(mt)) = (shard.as_ref(), mod_tree.as_ref()) {
            // `enclosing_mod_for_offset` already resolves inline `mod` blocks to their exact
            // shard `mod_def_id`, so `inline_path` MUST stay empty (otherwise inline `mod`s
            // like `mod tests` would be traversed twice as `tests::tests`!).
            (
                mt.enclosing_mod_for_offset(&sh.view(), file_id, node.byte_start),
                Vec::new(),
            )
        } else {
            (from_mod, Vec::new())
        };
        let eff_inline: &[String] = &fn_inline_owned;
        let enc_item = if let Some(of) = ov_file {
            of.enclosing_impl_or_trait_at(node.byte_start)
        } else if let (Some(sh), Some(mt)) = (shard.as_ref(), mod_tree.as_ref()) {
            mt.enclosing_impl_or_trait(&sh.view(), file_id, node.byte_start)
        } else {
            None
        };
        let fn_scope = Tier2Scope {
            crate_id,
            from_mod: fn_mod,
            inline_path: eff_inline,
            enclosing_item: enc_item,
            src,
        };
        let param_env = build_fn_param_env(&tree, nid as u32, &mut session, fn_scope);
        session.pending_fn_local_uses = collect_fn_local_use_texts(&tree, src, nid as u32);
        session.parsed_fn_local_uses = None;
        session.resolved_fn_local_traits = None;
        session.resolved_fn_local_items = None;
        let scope_slot = traits_by_inline
            .entry((fn_mod, fn_inline_owned.clone()))
            .or_insert(None);
        let mut ctx = FnInferCtx::new(
            &tree,
            &mut session,
            fn_scope,
            param_env,
            scope_slot,
            infer::FnInferOpts {
                collect_inlays: true,
                active_range: Some((start_byte, end_byte)),
                cursor_tok_opt: None,
            },
        );
        ctx.collect_param_hints = include_param_names;
        ctx.cancel = cancel;
        ctx.infer_step_budget = MAX_VIEWPORT_FN_INFER_STEPS;
        ctx.probe_budget = MAX_VIEWPORT_FN_PROBES;
        ctx.walk_fn(nid as u32);
        ctx.session.pending_fn_local_uses.clear();
        ctx.session.parsed_fn_local_uses = None;
        ctx.session.resolved_fn_local_traits = None;
        ctx.session.resolved_fn_local_items = None;
        for h in ctx.inlay_hints {
            if h.byte_offset >= start_byte && h.byte_offset <= end_byte {
                all_hints.push(h);
            }
        }
    }

    rsym_store::sort_unstable_by_cmp(&mut all_hints, |a, b| {
        (a.byte_offset, a.kind).cmp(&(b.byte_offset, b.kind))
    });
    all_hints.dedup_by_key(|h| (h.byte_offset, h.kind));
    all_hints
}

/// Ephemeral single-function Tier 2 dot-member completion (`recv.|` / `recv.pre|`).
/// Runs ONE `FnInferCtx` + ONE `Tier2Session` and drops 100% of IR/arena memory on exit.
pub(crate) fn complete_dot_members_in_tree(
    tree: &SyntaxTree,
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    scope: Tier2Scope<'_>,
    opts: DotCompleteOpts<'_>,
) -> CompletionResult {
    let DotCompleteOpts {
        dot_byte, cancel, ..
    } = opts;
    let src = scope.src;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return CompletionResult::default();
    }
    // Locate the tightest enclosing `FN` spanning `dot_byte`.
    let mut fn_node: Option<u32> = None;
    for (nid, node) in tree.nodes.iter().enumerate() {
        if node.kind == SyntaxKind::FN
            && node.byte_start != u32::MAX
            && node.byte_start <= dot_byte
            && dot_byte <= node.byte_end
            && fn_node.is_none_or(|best| node.byte_start >= tree.nodes[best as usize].byte_start)
        {
            fn_node = Some(nid as u32);
        }
    }
    let Some(fn_nid) = fn_node else {
        return CompletionResult::default();
    };

    let mut session = Tier2Session::new(resolver, overlay);
    session.check_trait_ambiguity = false;
    let mut in_scope_traits: Option<Vec<(String, Option<GlobalDefId>)>> = None;
    session.pending_fn_local_uses = collect_fn_local_use_texts(tree, src, fn_nid);
    let param_env = build_fn_param_env(tree, fn_nid, &mut session, scope);

    let (recv_ty, recv_node_opt, local_adt_hit): (
        Option<TypeExpr>,
        Option<u32>,
        Option<infer::LocalAdtInfo>,
    ) = {
        let mut ctx = FnInferCtx::new(
            tree,
            &mut session,
            scope,
            param_env.clone(),
            &mut in_scope_traits,
            infer::FnInferOpts {
                collect_inlays: false,
                active_range: Some((dot_byte, dot_byte)),
                cursor_tok_opt: None,
            },
        );
        ctx.stop_dot_byte = Some(dot_byte);
        ctx.need_method_hits = false;
        ctx.cancel = cancel;

        // Locate the direct receiver expression before `dot_byte` up-front so pure typed-parameter /
        // `self` receivers (e.g. `args.|`, `low.co|`, `args.walk_builder()?.build_pa|`, `self.m.|`)
        // infer directly without walking dozens of unrelated preceding statements in the fn body!
        let mut direct_recv_nid: Option<u32> = None;
        for (nid, node) in tree.nodes.iter().enumerate() {
            if !matches!(
                node.kind,
                SyntaxKind::METHOD_CALL_EXPR | SyntaxKind::FIELD_EXPR
            ) {
                continue;
            }
            let has_dot = node.children.iter().any(|ch| {
                matches!(*ch, Child::Tok(tid)
                    if tree.tokens[tid as usize].kind == SyntaxKind::DOT
                        && tree.tokens[tid as usize].byte_start == dot_byte)
            });
            if has_dot && let Some(recv_nid) = tree.first_non_attr_child(nid as u32) {
                direct_recv_nid = Some(recv_nid);
                break;
            }
        }
        if direct_recv_nid.is_none() {
            let mut end_idx = (dot_byte as usize).min(src.len());
            while end_idx > 0 && src.as_bytes()[end_idx - 1].is_ascii_whitespace() {
                end_idx -= 1;
            }
            let recv_end = end_idx as u32;
            if recv_end > 0 {
                let mut best: Option<(u32, u32)> = None;
                for (nid, n) in tree.nodes.iter().enumerate() {
                    if n.byte_end == recv_end
                        && n.byte_start < dot_byte
                        && matches!(
                            n.kind,
                            SyntaxKind::PATH_EXPR
                                | SyntaxKind::FIELD_EXPR
                                | SyntaxKind::METHOD_CALL_EXPR
                                | SyntaxKind::CALL_EXPR
                                | SyntaxKind::ARRAY_EXPR
                                | SyntaxKind::TRY_EXPR
                                | SyntaxKind::AWAIT_EXPR
                                | SyntaxKind::INDEX_EXPR
                                | SyntaxKind::PAREN_EXPR
                                | SyntaxKind::PREFIX_EXPR
                        )
                        && best.is_none_or(|(bs, _)| n.byte_start < bs)
                    {
                        best = Some((n.byte_start, nid as u32));
                    }
                }
                direct_recv_nid = best.map(|(_, nid)| nid);
            }
        }

        // Bind `fn_nid` parameters & ancestor local ADTs ONCE; if `direct_recv_nid` only
        // references unshadowed typed parameters / `self`, evaluate ONLY `direct_recv_nid` and
        // skip walking the function body!
        ctx.push_scope();
        ctx.register_ancestor_local_adts(fn_nid);
        ctx.bind_fn_params(fn_nid);

        let mut fast_hit: Option<TypeExpr> = None;
        if let Some(recv_nid) = direct_recv_nid
            && let Some(body_nid) = tree.find_child(fn_nid, SyntaxKind::BLOCK_EXPR)
        {
            let body_start = tree.nodes[body_nid as usize].byte_start;
            let body_end = tree.nodes[body_nid as usize].byte_end;
            // Note: function-local `use` items were already collected into `session.pending_fn_local_uses`
            // above, so only nested `fn` declarations need the full `walk_fn` path.
            let has_nested_fn = tree.nodes.iter().enumerate().any(|(idx, n)| {
                idx as u32 != fn_nid
                    && n.kind == SyntaxKind::FN
                    && n.byte_start != u32::MAX
                    && n.byte_start >= body_start
                    && n.byte_start < dot_byte
                    && n.byte_end <= body_end
            });
            if !has_nested_fn
                && let Some(used_params) = collect_pure_param_refs(tree, src, recv_nid, &ctx)
                && !any_ident_shadowed_before(tree, src, body_start, dot_byte, &used_params)
                && let Some(ty) = ctx.infer_expr(recv_nid, None)
                && !helpers::contains_wildcard(&ty)
            {
                fast_hit = Some(ty);
            }
        }

        let res = if let Some(ty) = fast_hit {
            (Some(ty), direct_recv_nid)
        } else {
            ctx.walk_fn_body_in_current_scope(fn_nid);

            // Primary: find the `METHOD_CALL_EXPR` or `FIELD_EXPR` owning the `.` token at `dot_byte`.
            let mut found: Option<TypeExpr> = None;
            let mut found_node: Option<u32> = direct_recv_nid;
            if let Some(recv_nid) = direct_recv_nid
                && let Some(ty) = ctx.expr_types.get(&recv_nid)
            {
                found = Some(ty.clone());
            }

            // Fallback (incomplete typing where `.` split into an error node): inspect the
            // expression ending immediately before `dot_byte`. Never substitute an inner argument
            // expression when `direct_recv_nid` is ALREADY a known unresolved `CALL_EXPR` or
            // `METHOD_CALL_EXPR` (e.g. `Self::checked_new(len).|` must NOT return `len`'s type!).
            let direct_is_known_call = direct_recv_nid.is_some_and(|rn| {
                matches!(
                    tree.nodes[rn as usize].kind,
                    SyntaxKind::CALL_EXPR | SyntaxKind::METHOD_CALL_EXPR
                )
            });
            if found.is_none() && !direct_is_known_call {
                let mut end_idx = (dot_byte as usize).min(src.len());
                while end_idx > 0 && src.as_bytes()[end_idx - 1].is_ascii_whitespace() {
                    end_idx -= 1;
                }
                let recv_end = end_idx as u32;
                if recv_end > 0 {
                    let mut best_span: Option<(u32, u32, TypeExpr)> = None;
                    for (&enid, ety) in &ctx.expr_types {
                        let n = &tree.nodes[enid as usize];
                        if n.byte_end == recv_end
                            && n.byte_start < dot_byte
                            && best_span
                                .as_ref()
                                .is_none_or(|(bs, _, _)| n.byte_start < *bs)
                        {
                            best_span = Some((n.byte_start, enid, ety.clone()));
                        }
                    }
                    if let Some((_, enid, ty)) = best_span {
                        found_node.get_or_insert(enid);
                        found = Some(ty);
                    }
                    if found.is_none()
                        && let Some(tid) = tree.find_token_at(recv_end.saturating_sub(1))
                        && let Some((_, ty, _, _)) = ctx.tok_locals.get(&tid)
                    {
                        found = Some(ty.clone());
                    }
                }
            }
            (found, found_node)
        };
        // If the inferred receiver is a function-local `struct`/`enum` (e.g. `struct Frame`
        // inside a fn body or nested block, or `struct Parser` shadowed by an external crate),
        // capture its local ADT info covering `dot_byte` (including blocks already popped by
        // `walk_fn_body_in_current_scope`) so we complete its real local fields & local `impl` methods!
        let local_adt_hit = res.0.as_ref().and_then(|rty| {
            let unref = helpers::unref_ty(rty);
            let peeled = unref.peel_smart_ptr();
            if !peeled.is_global && peeled.path.len() == 1 {
                let target_name = peeled.path[0].as_str();
                if let Some(hit) = ctx.lookup_local_adt(target_name) {
                    return Some(hit);
                }
                // Walk enclosing blocks covering `dot_byte` (innermost first), continuing past
                // nested `impl` methods into the enclosing outer `fn` block (e.g. `struct Wr`
                // declared inside a test `fn` with `impl AsyncWrite for Wr { fn poll_write(self: Pin<&mut Self>) { self.buf... } }`).
                let mut cur_nid = tree
                    .find_token_at(dot_byte)
                    .map(|tid| tree.tokens[tid as usize].parent);
                let mut hops = 0u16;
                while let Some(nid) = cur_nid {
                    if hops >= 128 {
                        break;
                    }
                    hops += 1;
                    let n = &tree.nodes[nid as usize];
                    if n.kind == SyntaxKind::STMT_LIST {
                        for ch in tree.child_nodes(nid) {
                            if matches!(
                                tree.nodes[ch as usize].kind,
                                SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION
                            ) && let Some(info) = ctx.parse_local_adt(ch)
                                && info.name == target_name
                            {
                                return Some(info);
                            }
                        }
                    }
                    if matches!(n.kind, SyntaxKind::SOURCE_FILE | SyntaxKind::MODULE) {
                        break;
                    }
                    cur_nid = (n.parent != u32::MAX).then_some(n.parent);
                }
                None
            } else {
                None
            }
        });
        ctx.pop_scope();
        (res.0, res.1, local_adt_hit)
    };

    let mut result = if let Some(ref ladt) = local_adt_hit {
        let mut local_res = collect_local_adt_dot_members(tree, src, fn_nid, ladt, opts);
        if let Some(ref recv_ty) = recv_ty
            && helpers::unref_ty(recv_ty).head_name() != Some(ladt.name.as_str())
        {
            let rank_ctx = extract_dot_rank_context(tree, src, fn_nid, dot_byte);
            let outer = session.collect_dot_members(
                scope.mod_scope(),
                &param_env,
                recv_ty,
                false,
                &mut in_scope_traits,
                opts,
                rank_ctx,
            );
            for item in outer.items {
                if !local_res.items.iter().any(|x| x.label == item.label) {
                    local_res.items.push(item);
                }
            }
        }
        local_res
    } else if let Some(ref recv_ty) = recv_ty {
        let in_async_ctx = tree.nodes[fn_nid as usize].children.iter().any(|ch| {
            matches!(*ch, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ASYNC_KW)
        }) || tree.nodes.iter().any(|n| {
            matches!(n.kind, SyntaxKind::BLOCK_EXPR | SyntaxKind::CLOSURE_EXPR)
                && n.byte_start != u32::MAX
                && n.byte_start <= dot_byte
                && dot_byte <= n.byte_end
                && n.children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ASYNC_KW)
                })
        });
        let rank_ctx = extract_dot_rank_context(tree, src, fn_nid, dot_byte);
        session.collect_dot_members(
            scope.mod_scope(),
            &param_env,
            recv_ty,
            in_async_ctx,
            &mut in_scope_traits,
            opts,
            rank_ctx,
        )
    } else {
        CompletionResult::default()
    };

    // Lightweight static postfix templates (`expr.dbg` -> `dbg!(expr)`, `.some`, `.ok`, `.err`,
    // `.box`, `.ref`, `.refm`, `.not`, `.if`, `.while`, `.match`, `.let`, `.letm`), reusing the
    // already-inferred `recv_ty` for zero-cost applicability filtering.
    append_static_postfix_templates(
        tree,
        src,
        recv_node_opt,
        recv_ty.as_ref(),
        &param_env,
        &mut session,
        scope,
        dot_byte,
        opts.prefix,
        opts.allow_snippet,
        &mut result,
    );
    result
}

/// Complete fields (named or tuple) and local `impl` methods on a function-local `struct`/`enum`
/// before falling back to crate-level / FST resolution (prevents same-name external structs like
/// `clap::Parser` from shadowing a local `struct Parser` inside a function body!).
fn collect_local_adt_dot_members(
    tree: &SyntaxTree,
    src: &str,
    fn_nid: u32,
    ladt: &infer::LocalAdtInfo,
    opts: DotCompleteOpts<'_>,
) -> CompletionResult {
    let prefix = opts.prefix;
    let allow_snippet = opts.allow_snippet;
    let cap = if opts.limit == 0 { 50 } else { opts.limit };
    let matches_prefix = |name: &str| {
        prefix.is_empty()
            || name.starts_with(prefix)
            || crate::completion::match_dot_member_rank(name, prefix).is_some()
    };

    let mut items: Vec<crate::types::CompletionCandidate> = Vec::new();
    let mut seen_fields: FxHashSet<String> = FxHashSet::default();
    let mut seen_methods: FxHashSet<String> = FxHashSet::default();

    for (fname, fty) in &ladt.named_fields {
        if matches_prefix(fname) && seen_fields.insert(fname.clone()) {
            let det = fty.display_string();
            items.push(crate::types::CompletionCandidate {
                label: fname.clone(),
                kind: "field".to_owned(),
                detail: Some(det.clone()),
                label_detail: Some(det),
                insert_snippet: None,
                sort_tier: 0,
                def_id: None,
                needs_import: false,
                text_edit: None,
            });
        }
    }
    if ladt.is_tuple_struct {
        for (idx, fty) in ladt.tuple_fields.iter().enumerate() {
            let lbl = idx.to_string();
            if matches_prefix(&lbl) && seen_fields.insert(lbl.clone()) {
                let det = fty.display_string();
                items.push(crate::types::CompletionCandidate {
                    label: lbl,
                    kind: "field".to_owned(),
                    detail: Some(det.clone()),
                    label_detail: Some(det),
                    insert_snippet: None,
                    sort_tier: 0,
                    def_id: None,
                    needs_import: false,
                    text_edit: None,
                });
            }
        }
    }

    // Scan enclosing `impl` and function/block(s) for local `impl LocalAdt { fn m(&self, ...) }` blocks!
    let mut impl_nodes: Vec<u32> = Vec::new();
    let mut blocks: Vec<u32> = Vec::new();
    if let Some(body) = tree.find_child(fn_nid, SyntaxKind::BLOCK_EXPR) {
        blocks.push(body);
    }
    for anc in tree.ancestors(fn_nid) {
        let ak = tree.nodes[anc as usize].kind;
        if ak == SyntaxKind::IMPL {
            impl_nodes.push(anc);
        } else if ak == SyntaxKind::BLOCK_EXPR {
            blocks.push(anc);
        }
    }
    for blk in blocks {
        let mut containers = vec![blk];
        if let Some(sl) = tree.find_child(blk, SyntaxKind::STMT_LIST) {
            containers.push(sl);
        }
        for c in containers {
            for ch in tree.child_nodes(c) {
                if tree.nodes[ch as usize].kind == SyntaxKind::IMPL && !impl_nodes.contains(&ch) {
                    impl_nodes.push(ch);
                }
            }
        }
    }
    for ch in impl_nodes {
        let impl_txt = tree.node_text(src, ch);
        let hdr_end = impl_txt.find('{').unwrap_or(impl_txt.len());
        let parsed_impl = crate::sig::parse_full_impl(&impl_txt[..hdr_end]);
        if parsed_impl.self_ty.as_ref().and_then(TypeExpr::head_name) != Some(ladt.name.as_str()) {
            continue;
        }
        if let Some(ail) = tree.find_child(ch, SyntaxKind::ASSOC_ITEM_LIST) {
            for item in tree.child_nodes(ail) {
                if tree.nodes[item as usize].kind != SyntaxKind::FN {
                    continue;
                }
                let Some(nn) = tree.find_child(item, SyntaxKind::NAME) else {
                    continue;
                };
                let Some(tid) = tree.first_ident_tok(nn) else {
                    continue;
                };
                let Some(pl) = tree.find_child(item, SyntaxKind::PARAM_LIST) else {
                    continue;
                };
                let pl_txt = tree.node_text(src, pl);
                if !pl_txt.contains("self") {
                    continue;
                }
                let mname = crate::sig::strip_raw_ident(tree.tok_text(src, tid));
                if !mname.is_empty()
                    && matches_prefix(mname)
                    && seen_methods.insert(mname.to_owned())
                {
                    let ret_txt = tree
                        .find_child(item, SyntaxKind::RET_TYPE)
                        .map(|r| tree.node_text(src, r).trim())
                        .unwrap_or("");
                    let sig = if ret_txt.is_empty() {
                        format!("fn {mname}{pl_txt}")
                    } else {
                        format!("fn {mname}{pl_txt} {ret_txt}")
                    };
                    let (label_detail, insert_snippet) =
                        crate::completion::completion_detail_and_snippet_with_cfg(
                            "method",
                            mname,
                            &sig,
                            allow_snippet,
                            true,
                            None,
                        );
                    items.push(crate::types::CompletionCandidate {
                        label: mname.to_owned(),
                        kind: "method".to_owned(),
                        detail: label_detail.clone(),
                        label_detail,
                        insert_snippet,
                        sort_tier: 1,
                        def_id: None,
                        needs_import: false,
                        text_edit: None,
                    });
                }
            }
        }
    }

    let is_incomplete = items.len() > cap;
    items.truncate(cap);
    CompletionResult {
        items,
        is_incomplete,
    }
}

/// Extract zero-allocation syntactic tie-breaking hints (`let` binding name, struct field init
/// name, explicit expected type head, and immediately following call argument count) from the
/// already-built `SyntaxTree` and source slice. Runs ONCE per dot-completion request.
fn extract_dot_rank_context<'a>(
    tree: &SyntaxTree,
    src: &'a str,
    fn_nid: u32,
    dot_byte: u32,
) -> DotRankContext<'a> {
    let call_arg_count = count_following_call_args(src, dot_byte);
    let mut expected_name: Option<&'a str> = None;
    let mut expected_ty_head: Option<&'a str> = None;

    let mut cur = tree
        .find_token_at(dot_byte)
        .map(|tid| tree.tokens[tid as usize].parent)
        .unwrap_or(u32::MAX);

    let mut hops = 0usize;
    let mut crossed_type_changing = false;
    let mut prev_node = u32::MAX;
    while cur != u32::MAX && (cur as usize) < tree.nodes.len() && hops < 12 {
        hops += 1;
        let node = &tree.nodes[cur as usize];
        match node.kind {
            SyntaxKind::LET_STMT => {
                // Only apply if `dot_byte` is on the initializer side (after `=`).
                let eq_pos = node.children.iter().find_map(|ch| match *ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                        Some(tree.tokens[tid as usize].byte_start)
                    }
                    _ => None,
                });
                if eq_pos.is_some_and(|eq| dot_byte > eq) {
                    if let Some(pat_nid) = tree.find_child(cur, SyntaxKind::IDENT_PAT)
                        && let Some(name_nid) = tree.find_child(pat_nid, SyntaxKind::NAME)
                        && let Some(tid) = tree.first_ident_tok(name_nid)
                    {
                        let ident = tree.tok_text(src, tid);
                        if !ident.is_empty() && ident != "_" {
                            expected_name = Some(ident);
                        }
                    }
                    if !crossed_type_changing {
                        let colon_pos = node.children.iter().find_map(|ch| match *ch {
                            Child::Tok(tid)
                                if tree.tokens[tid as usize].kind == SyntaxKind::COLON =>
                            {
                                Some(tree.tokens[tid as usize].byte_start)
                            }
                            _ => None,
                        });
                        if let (Some(cpos), Some(epos)) = (colon_pos, eq_pos)
                            && cpos < epos
                        {
                            expected_ty_head =
                                extract_simple_type_head(&src[(cpos as usize + 1)..epos as usize]);
                        } else if let Some(epos) = eq_pos {
                            expected_ty_head =
                                extract_pattern_enum_type_head(src, node.byte_start, epos);
                        }
                    }
                }
                break;
            }
            SyntaxKind::LET_EXPR => {
                // `if let Some(err) = builder.add_ignore(path)` / `while let Ok(v) = ...`
                let eq_pos = node.children.iter().find_map(|ch| match *ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                        Some(tree.tokens[tid as usize].byte_start)
                    }
                    _ => None,
                });
                if let Some(epos) = eq_pos
                    && dot_byte > epos
                    && !crossed_type_changing
                {
                    expected_ty_head = extract_pattern_enum_type_head(src, node.byte_start, epos);
                }
                break;
            }
            SyntaxKind::RECORD_EXPR_FIELD => {
                let colon_pos = node.children.iter().find_map(|ch| match *ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::COLON => {
                        Some(tree.tokens[tid as usize].byte_start)
                    }
                    _ => None,
                });
                if colon_pos.is_some_and(|c| dot_byte > c)
                    && let Some(nref) = tree.find_child(cur, SyntaxKind::NAME_REF)
                    && let Some(tid) = tree.first_ident_tok(nref)
                {
                    let ident = tree.tok_text(src, tid);
                    if !ident.is_empty() {
                        expected_name = Some(ident);
                    }
                }
                break;
            }
            SyntaxKind::RETURN_EXPR => {
                if !crossed_type_changing {
                    expected_ty_head = fn_return_type_head(tree, src, fn_nid);
                }
                break;
            }
            SyntaxKind::BLOCK_EXPR => {
                // Direct tail expression of the enclosing function body -> check fn return type.
                if !crossed_type_changing
                    && node.parent == fn_nid
                    && prev_node != u32::MAX
                    && tree.non_attr_child_nodes(cur).next_back() == Some(prev_node)
                {
                    let last_semi = node.children.iter().rev().find_map(|ch| match *ch {
                        Child::Tok(tid)
                            if tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON =>
                        {
                            Some(tree.tokens[tid as usize].byte_start)
                        }
                        _ => None,
                    });
                    let prev_end = tree.nodes[prev_node as usize].byte_end;
                    if last_semi.is_none_or(|s| s < prev_end) {
                        expected_ty_head = fn_return_type_head(tree, src, fn_nid);
                    }
                }
                break;
            }
            SyntaxKind::ARG_LIST
            | SyntaxKind::CLOSURE_EXPR
            | SyntaxKind::IF_EXPR
            | SyntaxKind::MATCH_EXPR
            | SyntaxKind::LOOP_EXPR
            | SyntaxKind::WHILE_EXPR
            | SyntaxKind::FOR_EXPR
            | SyntaxKind::TUPLE_EXPR
            | SyntaxKind::ARRAY_EXPR
            | SyntaxKind::BIN_EXPR
            | SyntaxKind::FN => {
                break;
            }
            SyntaxKind::METHOD_CALL_EXPR
            | SyntaxKind::FIELD_EXPR
            | SyntaxKind::CALL_EXPR
            | SyntaxKind::INDEX_EXPR
            | SyntaxKind::TRY_EXPR
            | SyntaxKind::AWAIT_EXPR => {
                // The first node directly owning `dot_byte` is the completion expression itself;
                // any outer chained call/field/try/await alters the type (e.g. `.unwrap_or(...)`),
                // while still preserving the enclosing `let` binding name hint.
                let owns_dot = node.children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid)
                        if tree.tokens[tid as usize].kind == SyntaxKind::DOT
                            && tree.tokens[tid as usize].byte_start == dot_byte)
                });
                if !owns_dot {
                    crossed_type_changing = true;
                }
            }
            _ => {}
        }
        prev_node = cur;
        cur = node.parent;
    }

    DotRankContext {
        expected_name,
        expected_ty_head,
        call_arg_count,
    }
}

fn fn_return_type_head<'a>(tree: &SyntaxTree, src: &'a str, fn_nid: u32) -> Option<&'a str> {
    let ret = tree.find_child(fn_nid, SyntaxKind::RET_TYPE)?;
    let text = tree.node_text(src, ret).trim();
    let after_arrow = text.strip_prefix("->").unwrap_or(text);
    extract_simple_type_head(after_arrow)
}

/// Infer expected stdlib enum type head (`"Option"` / `"Result"`) from a pattern preceding `=`
/// in `if let Some(...) = ...`, `while let Ok(...) = ...`, or `let Err(...) = ... else { ... }`.
fn extract_pattern_enum_type_head(src: &str, node_start: u32, eq_pos: u32) -> Option<&str> {
    let s = src.get(node_start as usize..eq_pos as usize)?.trim();
    let pat = s.strip_prefix("let")?.trim();
    let head = pat
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':')
        .next()?
        .rsplit("::")
        .next()?;
    match head {
        "Some" | "None" => Some("Option"),
        "Ok" | "Err" => Some("Result"),
        _ => None,
    }
}

fn type_expr_has_fn_param(ty: &TypeExpr, param_env: &FnParamEnv) -> bool {
    if !ty.is_global
        && ty.path.len() == 1
        && (ty.path[0] == "Self"
            || ty.path[0] == "_"
            || param_env.type_params.contains_key(&ty.path[0]))
    {
        return true;
    }
    ty.args.iter().any(|a| type_expr_has_fn_param(a, param_env))
}

/// Extract the simple type head identifier from a Rust type slice (`&mut Vec<T>` -> `Vec`,
/// `std::path::PathBuf` -> `PathBuf`, `()` -> `()`). Zero heap allocations.
pub(super) fn extract_simple_type_head(ty: &str) -> Option<&str> {
    let mut s = ty.trim();
    loop {
        if let Some(rest) = s.strip_prefix('&') {
            s = rest.trim_start();
            if s.starts_with('\'') {
                let end = s[1..]
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .map_or(s.len(), |i| i + 1);
                s = s[end..].trim_start();
            }
            if let Some(after_mut) = s
                .strip_prefix("mut")
                .filter(|r| r.starts_with(char::is_whitespace))
            {
                s = after_mut.trim_start();
            }
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("dyn")
            .or_else(|| s.strip_prefix("impl"))
            .filter(|r| r.starts_with(char::is_whitespace))
        {
            s = rest.trim_start();
            continue;
        }
        break;
    }
    if s.starts_with("()") {
        return Some("()");
    }
    let before_delim = s
        .split(|c: char| matches!(c, '<' | '(' | '[' | ',' | ';' | '{' | '}') || c.is_whitespace())
        .next()
        .unwrap_or("");
    let head = crate::sig::strip_raw_ident(
        before_delim
            .rsplit("::")
            .next()
            .unwrap_or(before_delim)
            .trim(),
    );
    if !head.is_empty()
        && head
            .as_bytes()
            .first()
            .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'_')
    {
        Some(head)
    } else {
        None
    }
}

/// Count top-level arguments inside an immediately following call list (`(...)` or `::<...>(...)`)
/// after the member identifier following `dot_byte`. Zero heap allocations, bounded to 256 bytes.
fn count_following_call_args(src: &str, dot_byte: u32) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut pos = (dot_byte as usize + 1).min(bytes.len());
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
        pos += 1;
    }
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
        pos += 1;
    }
    // Skip optional turbofish `::<...>`.
    if pos + 2 <= bytes.len() && bytes[pos] == b':' && bytes[pos + 1] == b':' {
        let mut tpos = pos + 2;
        while tpos < bytes.len() && matches!(bytes[tpos], b' ' | b'\t') {
            tpos += 1;
        }
        if bytes.get(tpos) == Some(&b'<') {
            let limit = (tpos + 128).min(bytes.len());
            let mut angle = 0i32;
            let mut found_end = None;
            while tpos < limit {
                match bytes[tpos] {
                    b'<' => angle += 1,
                    b'>' => {
                        angle -= 1;
                        if angle == 0 {
                            found_end = Some(tpos + 1);
                            break;
                        }
                    }
                    _ => {}
                }
                tpos += 1;
            }
            pos = found_end?;
            while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
                pos += 1;
            }
        }
    }
    if bytes.get(pos) != Some(&b'(') {
        return None;
    }
    let start = pos + 1;
    let limit = (start + 256).min(bytes.len());
    let mut i = start;
    let mut paren = 1i32;
    let mut brack = 0i32;
    let mut curly = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut commas = 0usize;
    let mut has_token_in_cur_arg = false;
    let mut non_empty_args = 0usize;

    while i < limit {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_str = true;
                if paren == 1 && brack == 0 && curly == 0 {
                    has_token_in_cur_arg = true;
                }
            }
            b'(' => {
                if paren == 1 && brack == 0 && curly == 0 {
                    has_token_in_cur_arg = true;
                }
                paren += 1;
            }
            b')' => {
                paren -= 1;
                if paren == 0 {
                    if has_token_in_cur_arg {
                        non_empty_args += 1;
                    }
                    return Some(if non_empty_args == 0 && commas == 0 {
                        0
                    } else {
                        non_empty_args
                    });
                }
            }
            b'[' => {
                if paren == 1 && brack == 0 && curly == 0 {
                    has_token_in_cur_arg = true;
                }
                brack += 1;
            }
            b']' => brack = (brack - 1).max(0),
            b'{' => {
                if paren == 1 && brack == 0 && curly == 0 {
                    has_token_in_cur_arg = true;
                }
                curly += 1;
            }
            b'}' => curly = (curly - 1).max(0),
            b',' if paren == 1 && brack == 0 && curly == 0 => {
                commas += 1;
                if has_token_in_cur_arg {
                    non_empty_args += 1;
                    has_token_in_cur_arg = false;
                }
            }
            _ if !b.is_ascii_whitespace() && paren == 1 && brack == 0 && curly == 0 => {
                has_token_in_cur_arg = true;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Check whether `recv_nid` only references already-bound concrete function parameters / `self`
/// (with no closures, blocks, macro calls, parser errors, or non-param local identifiers),
/// returning the list of referenced parameter names if so.
fn collect_pure_param_refs(
    tree: &SyntaxTree,
    src: &str,
    recv_nid: u32,
    ctx: &FnInferCtx<'_, '_>,
) -> Option<Vec<String>> {
    let mut used: Vec<String> = Vec::new();
    let mut stack = vec![recv_nid];
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        visited += 1;
        if visited > 64 {
            return None;
        }
        let node = &tree.nodes[cur as usize];
        match node.kind {
            SyntaxKind::CLOSURE_EXPR
            | SyntaxKind::BLOCK_EXPR
            | SyntaxKind::MACRO_CALL
            | SyntaxKind::ERROR
            | SyntaxKind::MATCH_EXPR
            | SyntaxKind::IF_EXPR
            | SyntaxKind::LOOP_EXPR
            | SyntaxKind::WHILE_EXPR
            | SyntaxKind::FOR_EXPR => return None,
            SyntaxKind::PATH_EXPR => {
                let raw = tree.node_text(src, cur).trim();
                if raw.is_empty() {
                    return None;
                }
                if raw.contains("::") {
                    if raw.contains('{') {
                        return None;
                    }
                } else {
                    let clean = crate::sig::strip_raw_ident(raw);
                    let entry = ctx.scopes.iter().rev().find_map(|s| s.get(clean))?;
                    if !entry.unresolved_params.is_empty() || helpers::contains_wildcard(&entry.ty)
                    {
                        return None;
                    }
                    if !used.iter().any(|u| u == clean) {
                        used.push(clean.to_owned());
                    }
                }
                continue;
            }
            _ => {}
        }
        for c in tree.child_nodes(cur) {
            stack.push(c);
        }
    }
    if used.is_empty() { None } else { Some(used) }
}

/// Conservative check: returns `true` if ANY `IDENT_PAT` inside `[body_start, dot_byte)` binds
/// a variable with the same name as any identifier in `names`.
fn any_ident_shadowed_before(
    tree: &SyntaxTree,
    src: &str,
    body_start: u32,
    dot_byte: u32,
    names: &[String],
) -> bool {
    for (nid, n) in tree.nodes.iter().enumerate() {
        if n.kind != SyntaxKind::IDENT_PAT
            || n.byte_start == u32::MAX
            || n.byte_start < body_start
            || n.byte_start >= dot_byte
        {
            continue;
        }
        if let Some(name_node) = tree.find_child(nid as u32, SyntaxKind::NAME)
            && let Some(tid) = tree.first_ident_tok(name_node)
        {
            let ident = crate::sig::strip_raw_ident(tree.tok_text(src, tid));
            if names.iter().any(|u| u == ident) {
                return true;
            }
        }
    }
    false
}

#[derive(Copy, Clone)]
enum PostfixKind {
    Call(&'static str),
    CallRef(&'static str),
    Prefix(&'static str),
    Block(&'static str),
    WrapCall,
    If,
    While,
    Match,
    Let { mutable: bool },
}

/// Static compile-time postfix completion templates (`label`, `detail`, `kind`).
const POSTFIX_TEMPLATES: &[(&str, &str, PostfixKind)] = &[
    ("dbg", "dbg!(expr)", PostfixKind::Call("dbg!")),
    ("dbgr", "dbg!(&expr)", PostfixKind::CallRef("dbg!")),
    ("some", "Some(expr)", PostfixKind::Call("Some")),
    ("ok", "Ok(expr)", PostfixKind::Call("Ok")),
    ("err", "Err(expr)", PostfixKind::Call("Err")),
    ("box", "Box::new(expr)", PostfixKind::Call("Box::new")),
    ("pinbox", "Box::pin(expr)", PostfixKind::Call("Box::pin")),
    (
        "arc",
        "std::sync::Arc::new(expr)",
        PostfixKind::Call("std::sync::Arc::new"),
    ),
    ("ref", "&expr", PostfixKind::Prefix("&")),
    ("refm", "&mut expr", PostfixKind::Prefix("&mut ")),
    ("not", "!expr", PostfixKind::Prefix("!")),
    ("return", "return expr", PostfixKind::Prefix("return ")),
    ("unsafe", "unsafe { expr }", PostfixKind::Block("unsafe")),
    ("const", "const { expr }", PostfixKind::Block("const")),
    ("call", "fn(expr)", PostfixKind::WrapCall),
    ("if", "if expr { ... }", PostfixKind::If),
    ("while", "while expr { ... }", PostfixKind::While),
    ("match", "match expr { ... }", PostfixKind::Match),
    (
        "let",
        "let name = expr;",
        PostfixKind::Let { mutable: false },
    ),
    (
        "letm",
        "let mut name = expr;",
        PostfixKind::Let { mutable: true },
    ),
];

fn escape_lsp_snippet(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '\\' | '$' | '}') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn line_indent_at(src: &str, byte_offset: usize) -> &str {
    let before = &src[..byte_offset.min(src.len())];
    let line_start = before.rfind('\n').map_or(0, |i| i + 1);
    let line = &src[line_start..byte_offset.min(src.len())];
    let ws_len = line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    &line[..ws_len]
}

fn is_clean_postfix_receiver(tree: &SyntaxTree, nid: u32, dot_byte: u32) -> Option<(u32, u32)> {
    let node = tree.nodes.get(nid as usize)?;
    if !matches!(
        node.kind,
        SyntaxKind::PATH_EXPR
            | SyntaxKind::FIELD_EXPR
            | SyntaxKind::METHOD_CALL_EXPR
            | SyntaxKind::CALL_EXPR
            | SyntaxKind::INDEX_EXPR
            | SyntaxKind::PAREN_EXPR
            | SyntaxKind::LITERAL
            | SyntaxKind::TUPLE_EXPR
            | SyntaxKind::ARRAY_EXPR
    ) {
        return None;
    }
    if node.byte_start == u32::MAX || node.byte_start >= node.byte_end || node.byte_end > dot_byte {
        return None;
    }
    // Reject receiver subtrees containing parser ERROR nodes so broken syntax is never rewritten.
    let mut stack = vec![nid];
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        visited += 1;
        if visited > 64 {
            return None;
        }
        let n = &tree.nodes[cur as usize];
        if n.kind == SyntaxKind::ERROR {
            return None;
        }
        for c in tree.child_nodes(cur) {
            stack.push(c);
        }
    }
    Some((node.byte_start, node.byte_end))
}

/// Return `true` when `ty` is definitively known to NOT be `bool` (or never `!`).
/// Expands type aliases and verifies canonical type identity so `type Flag = bool` stays valid
/// while any concrete primitive non-bool or concrete ADT (sysroot or user struct/enum) is filtered.
fn postfix_ty_is_definitely_non_bool(
    ty: &TypeExpr,
    param_env: &FnParamEnv,
    session: &mut Tier2Session<'_>,
    scope: Tier2Scope<'_>,
) -> bool {
    if helpers::contains_wildcard(ty) || ty.is_impl_trait {
        return false;
    }
    if ty.effective_outer_wrapper() != crate::sig::OuterWrapper::None {
        // `&bool` / `&mut bool` / `*const bool` are rejected by `if expr {}` (E0308).
        return true;
    }
    if ty.is_tuple() || ty.is_slice() || ty.is_closure() || ty.is_fn_ptr() || ty.is_dyn_trait {
        return true;
    }
    let expanded = session.expand_type_alias_in_scope(
        scope.crate_id,
        scope.from_mod,
        scope.inline_path,
        ty.clone(),
    );
    if expanded.effective_outer_wrapper() != crate::sig::OuterWrapper::None
        || expanded.is_tuple()
        || expanded.is_slice()
        || expanded.is_closure()
        || expanded.is_fn_ptr()
        || expanded.is_dyn_trait
    {
        return true;
    }
    let Some(head) = expanded.head_name() else {
        return false;
    };
    if matches!(head, "bool" | "!" | "_" | "Self") {
        return false;
    }
    if !expanded.is_global && expanded.path.len() == 1 && param_env.type_params.contains_key(head) {
        return false;
    }
    if matches!(
        head,
        "char"
            | "str"
            | "()"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
    ) {
        return true;
    }
    // Any resolved concrete Struct/Enum/Union (sysroot or user-defined) cannot be `bool`.
    if let Some((adt_gid, _)) =
        session.resolve_adt_for_bound(scope.crate_id, scope.from_mod, scope.inline_path, &expanded)
        && let Some(info) = session.resolver.def_info(adt_gid, session.overlay)
        && matches!(
            info.kind,
            rsym_store::DefKind::Struct | rsym_store::DefKind::Enum | rsym_store::DefKind::Union
        )
    {
        return true;
    }
    // Fallback for unindexed std types (`--no-std` mode) and generic concrete types (`Foo<T>`).
    if !session.has_sysroot_core
        && matches!(
            head,
            "String"
                | "Vec"
                | "VecDeque"
                | "Option"
                | "Result"
                | "Box"
                | "Rc"
                | "Arc"
                | "Path"
                | "PathBuf"
                | "OsStr"
                | "OsString"
                | "CStr"
                | "CString"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
                | "Duration"
                | "Instant"
                | "Range"
                | "RangeInclusive"
                | "RangeFrom"
                | "RangeTo"
                | "RangeToInclusive"
                | "RangeFull"
                | "File"
        )
    {
        return true;
    }
    !expanded.args.is_empty()
}

/// Return `true` when `ty` is definitively known to NOT implement `core::ops::Not` (`!expr`).
/// Verifies canonical sysroot crate identity (`core`/`alloc`/`std`) before applying stdlib
/// non-negatable rules so user-defined types shadowing stdlib names (e.g. `mod m { struct String;
/// impl std::ops::Not for String ... }`) are NEVER falsely filtered!
fn postfix_ty_is_definitely_not_negatable(
    ty: &TypeExpr,
    param_env: &FnParamEnv,
    session: &mut Tier2Session<'_>,
    scope: Tier2Scope<'_>,
) -> bool {
    match session.check_not_bound(
        ty,
        scope.crate_id,
        scope.from_mod,
        scope.inline_path,
        param_env,
    ) {
        session::BoundResult::Unsatisfied => true,
        session::BoundResult::Satisfied => false,
        session::BoundResult::Unknown => {
            // Unresolved fallback only when sysroot is unavailable (`--no-std` unit tests).
            if session.has_sysroot_core {
                return false;
            }
            let unref = helpers::unref_ty(ty);
            let expanded = session.expand_type_alias_in_scope(
                scope.crate_id,
                scope.from_mod,
                scope.inline_path,
                unref,
            );
            expanded
                .head_name()
                .is_some_and(session::is_known_std_non_not_adt)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_static_postfix_templates(
    tree: &SyntaxTree,
    src: &str,
    recv_node_opt: Option<u32>,
    recv_ty: Option<&TypeExpr>,
    param_env: &FnParamEnv,
    session: &mut Tier2Session<'_>,
    scope: Tier2Scope<'_>,
    dot_byte: u32,
    prefix: &str,
    allow_snippet: bool,
    result: &mut CompletionResult,
) {
    if prefix.is_empty() || !allow_snippet {
        return;
    }
    let any_match = POSTFIX_TEMPLATES
        .iter()
        .any(|(lbl, _, _)| crate::completion::prefix_matches(lbl, prefix));
    if !any_match {
        return;
    }
    let Some(recv_nid) = recv_node_opt else {
        return;
    };
    let Some((bs, be)) = is_clean_postfix_receiver(tree, recv_nid, dot_byte) else {
        return;
    };
    let Some(recv_raw) = src.get(bs as usize..be as usize) else {
        return;
    };
    let recv_text = recv_raw.trim();
    if recv_text.is_empty() || recv_text.len() > 256 || recv_text.contains('\n') {
        return;
    }
    let mut prefix_start = (dot_byte as usize).saturating_add(1).min(src.len());
    while prefix_start < src.len() && src.as_bytes()[prefix_start].is_ascii_whitespace() {
        prefix_start += 1;
    }
    let replace_end = prefix_start.saturating_add(prefix.len()).min(src.len()) as u32;
    let indent = line_indent_at(src, bs as usize);

    // Bounded forward scan after `replace_end` for an existing statement terminator `;` so
    // `args.letm;` / `args.let;` / `args.letm ;` / `args.letm /* c */ ;` never generate `;;`.
    let trailing_semi: Option<(u32, bool)> = {
        let bytes = src.as_bytes();
        let mut p = replace_end as usize;
        let limit = p.saturating_add(256).min(bytes.len());
        let mut saw_comment_or_nl = false;
        while p < limit {
            match bytes[p] {
                b' ' | b'\t' => p += 1,
                b'\r' | b'\n' => {
                    saw_comment_or_nl = true;
                    p += 1;
                }
                _ if let Some(next) = crate::text_scan::skip_rust_comment(&bytes[..limit], p) => {
                    saw_comment_or_nl = true;
                    p = next;
                }
                _ => break,
            }
        }
        if p < limit && bytes[p] == b';' {
            Some(((p + 1) as u32, saw_comment_or_nl))
        } else {
            None
        }
    };

    // Detect whether a higher-precedence postfix operator (`.`, `?`, `[`) follows `replace_end`
    // so prefix templates like `!expr` / `&expr` wrap as `(!expr)` / `(&expr)` to preserve exact
    // operator precedence without duplicating evaluation. Prefer existing `SyntaxTree` token
    // boundaries (skips arbitrarily long trivia/comments in O(log N)); fall back to a bounded
    // byte scanner and conservatively wrap if trivia exhausts the budget before the next token.
    let needs_prefix_parens = {
        let mut decided: Option<bool> = None;
        if !tree.tokens.is_empty() {
            let mut idx = tree.tokens.partition_point(|t| t.byte_end <= replace_end);
            while idx < tree.tokens.len()
                && (tree.tokens[idx].byte_start < replace_end || tree.tokens[idx].kind.is_trivia())
            {
                idx += 1;
            }
            if idx < tree.tokens.len() {
                decided = Some(matches!(
                    tree.tokens[idx].kind,
                    SyntaxKind::DOT | SyntaxKind::QUESTION | SyntaxKind::L_BRACK
                ));
            } else if tree
                .tokens
                .last()
                .is_some_and(|t| (t.byte_end as usize) >= src.len())
            {
                decided = Some(false);
            }
        }
        decided.unwrap_or_else(|| {
            let bytes = src.as_bytes();
            let mut p = replace_end as usize;
            let limit = p.saturating_add(4096).min(bytes.len());
            let mut unresolved_trivia = false;
            while p < limit {
                if matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
                    p += 1;
                } else if let Some(next) = crate::text_scan::skip_line_comment(&bytes[..limit], p) {
                    p = next;
                    if p >= limit && p < bytes.len() {
                        unresolved_trivia = true;
                    }
                } else if let Some((next, closed)) =
                    crate::text_scan::skip_block_comment(&bytes[..limit], p)
                {
                    p = next;
                    if !closed {
                        unresolved_trivia = true;
                        break;
                    }
                } else {
                    break;
                }
            }
            if unresolved_trivia || (p >= limit && p < bytes.len()) {
                true
            } else {
                p < bytes.len() && matches!(bytes[p], b'.' | b'?' | b'[')
            }
        })
    };

    for &(lbl, desc, kind) in POSTFIX_TEMPLATES {
        if !crate::completion::prefix_matches(lbl, prefix) {
            continue;
        }
        if let Some(rty) = recv_ty {
            match kind {
                PostfixKind::If | PostfixKind::While
                    if postfix_ty_is_definitely_non_bool(rty, param_env, session, scope) =>
                {
                    continue;
                }
                PostfixKind::Prefix("!")
                    if postfix_ty_is_definitely_not_negatable(rty, param_env, session, scope) =>
                {
                    continue;
                }
                _ => {}
            }
        }
        if matches!(kind, PostfixKind::Prefix("!")) {
            // Keep an already-in-scope `not` method (inherent or imported `Not`); otherwise prefer
            // the zero-import `!expr` template over any unimported `not` trait method.
            if result
                .items
                .iter()
                .any(|it| it.label == lbl && !it.needs_import)
            {
                continue;
            }
            result
                .items
                .retain(|it| !(it.label == lbl && it.needs_import));
        } else if result.items.iter().any(|it| it.label == lbl) {
            continue;
        }
        let mut edit_end = replace_end;
        let (new_text, is_snippet) = match kind {
            PostfixKind::Call(wrapper) => (format!("{wrapper}({recv_text})"), false),
            PostfixKind::CallRef(wrapper) => (format!("{wrapper}(&{recv_text})"), false),
            PostfixKind::Prefix(op) => {
                if needs_prefix_parens && matches!(op, "!" | "&" | "&mut ") {
                    (format!("({op}{recv_text})"), false)
                } else {
                    (format!("{op}{recv_text}"), false)
                }
            }
            PostfixKind::Block(kw) => (format!("{kw} {{ {recv_text} }}"), false),
            PostfixKind::WrapCall => {
                let esc = escape_lsp_snippet(recv_text);
                (format!("${{1}}({esc})$0"), true)
            }
            PostfixKind::If => {
                let esc = escape_lsp_snippet(recv_text);
                (format!("if {esc} {{\n{indent}    $0\n{indent}}}"), true)
            }
            PostfixKind::While => {
                let esc = escape_lsp_snippet(recv_text);
                (format!("while {esc} {{\n{indent}    $0\n{indent}}}"), true)
            }
            PostfixKind::Match => {
                let esc = escape_lsp_snippet(recv_text);
                (format!("match {esc} {{\n{indent}    $0\n{indent}}}"), true)
            }
            PostfixKind::Let { mutable } => {
                let esc = escape_lsp_snippet(recv_text);
                let kw = if mutable { "let mut" } else { "let" };
                match trailing_semi {
                    // Immediate `;` (with optional spaces/tabs): consume it so `$0` sits after `;`.
                    Some((semi_end, false)) => {
                        edit_end = semi_end;
                        (format!("{kw} ${{1:name}} = {esc};$0"), true)
                    }
                    // Comment or newline before `;`: keep existing trivia & `;`, omit extra `;`.
                    Some((_, true)) => (format!("{kw} ${{1:name}} = {esc}$0"), true),
                    None => (format!("{kw} ${{1:name}} = {esc};$0"), true),
                }
            }
        };
        result.items.push(crate::types::CompletionCandidate {
            label: lbl.to_owned(),
            kind: "snippet".to_owned(),
            detail: Some(desc.to_owned()),
            label_detail: Some(desc.to_owned()),
            insert_snippet: None,
            sort_tier: 3,
            def_id: None,
            needs_import: false,
            text_edit: Some(crate::types::CompletionTextEdit {
                byte_start: bs,
                byte_end: edit_end,
                new_text,
                is_snippet,
            }),
        });
    }
}

/// Format an instantiated generic method signature for Hover (e.g. `fn get(&self) -> User` when
/// hovering `box_user.get()` on `Wrapper<User>`).
pub(crate) fn format_instantiated_fn_display(
    sig: &str,
    subst: &FxHashMap<String, TypeExpr>,
    ret_override: Option<&TypeExpr>,
) -> Option<String> {
    if subst.is_empty() && ret_override.is_none() {
        return None;
    }
    let fsig = parse_fn_sig(sig);
    // Only show instantiated line when substitution actually changed a param or return type!
    let mut changed = false;
    let params_str: Vec<String> = fsig
        .params
        .iter()
        .map(|(n, t)| {
            let mut st = t.substitute_params(subst);
            if let Some(self_t) = subst.get("Self") {
                st = st.substitute_self(self_t);
            }
            if st != *t {
                changed = true;
            }
            format!("{n}: {}", st.display_string())
        })
        .collect();
    let ret_str = if let Some(ro) = ret_override {
        if fsig.ret_ty.as_ref() != Some(ro) {
            changed = true;
        }
        Some(ro.display_string())
    } else if let Some(ref rt) = fsig.ret_ty {
        let mut st = rt.substitute_params(subst);
        if let Some(self_t) = subst.get("Self") {
            st = st.substitute_self(self_t);
        }
        if st != *rt {
            changed = true;
        }
        Some(st.display_string())
    } else {
        None
    };
    if !changed {
        return None;
    }
    let async_kw = if fsig.is_async { "async " } else { "" };
    match ret_str {
        Some(r) => Some(format!("{async_kw}fn({}) -> {r}", params_str.join(", "))),
        None => Some(format!("{async_kw}fn({})", params_str.join(", "))),
    }
}
