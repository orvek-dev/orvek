//! Single-function bidirectional local type inference (`FnInferCtx`):
//! scopes, patterns, statements, blocks, paths, `.await`, indexing, fields, records, binops.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};

use ra_ap_rustc_ast_ir::UintTy;
use rsym_parser::SyntaxKind;
use rsym_store::DefKind;
use rsym_ty::world::{WorldArg, WorldTy};
use rsym_ty::{LocalTyVarOrigin, LocalTyVarTable, TyVid};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::sig::{
    TypeExpr, parse_adt_generics_and_tuple_fields, parse_field_type, parse_fn_sig, parse_type_expr,
};
use crate::syntax_tree::{Child, SyntaxTree};
use crate::types::{GlobalDefId, InlayHintInfo};

use super::helpers::{
    builtin_to_owned_type, collect_type_heads, contains_wildcard, extract_fn_header_text,
    extract_future_output_binding, extract_tuple_fields_from_sig, fill_wildcards,
    format_raw_type_syntax_for_display, is_std_iter_adapter_head, unify_type_pattern, unref_ty,
    wrap_impl_future,
};
use super::session::Tier2Session;
use super::{FnParamEnv, InferCertainty, InferOrigin, MethodProbeHit};

mod exprs;
mod macros_and_fmt;

pub(super) use macros_and_fmt::{
    CLOSURE_PARAM_PLACEHOLDER_PREFIX, branch_type_rank, expected_collect_item_type,
    extract_simple_local_name, format_fn_item_binding, format_type_replacing_wildcards,
    format_type_with_wrappers, format_wrapper_prefix, inlay_type_path, is_expected_sentinel,
    merge_branch_ty, type_expr_mentions_param, unwrap_iter_item_expected, wrap_iter_item_expected,
    wrap_unwrap_expected,
};
use macros_and_fmt::{
    eval_simple_const_u64, extract_closure_param_names, extract_first_macro_item,
    extract_format_arg_ident_at, format_type_for_inlay, infer_literal_str, is_simple_ident,
    make_impl_fn_mut, make_impl_fn_once, primitive_assoc_const_type,
    scrub_unrefined_none_placeholder, substitute_self_assoc_in_ty, tuple_field_is_pub_in_sig,
};

// ============================================================================
// Single-Function Bidirectional Local Type Inference (`FnInferCtx`)
// ============================================================================

/// Ephemeral sentinel placeholder for empty `vec![]` local back-propagation; replaced back with
/// `"_"` at the end of `walk_fn` if no subsequent `.push(...)`/`.extend(...)` unified it.
pub(super) const VEC_MACRO_ELEM_PLACEHOLDER: &str = "__RsymVecElem";

/// Ephemeral sentinel placeholder for uninitialized `let x;` bindings refined by a later `x = expr;`.
pub(super) const UNINIT_LOCAL_PLACEHOLDER: &str = "__RsymUninit";

/// Ephemeral sentinel placeholder for `let mut x = None;` refined by a later `x = Some(val);`;
/// replaced back with `"_"` (`Option<_>`) at end of `walk_fn` if never refined (honest uncertainty).
pub(super) const NONE_ELEM_PLACEHOLDER: &str = "__RsymNoneElem";

/// Hard per-function budget for dependent-expression re-evaluation in the local retry worklist.
pub(super) const MAX_LOCAL_RETRY_STEPS: u8 = 48;

/// Cached per-function `probe_method` entry preserving solver uncertainty across warm hits.
#[derive(Clone, Debug)]
pub(super) struct CachedMethodProbe {
    pub(super) hit: Option<MethodProbeHit>,
    pub(super) certainty: InferCertainty,
}

/// Internal expected-type wrapper propagated through `.unwrap()` / `.expect()` / `?` so generic
/// `Result<T, E>` / `Option<T>` producers (e.g. `serde_json::from_str(&s).expect(...)`) unify `T`.
/// Never stored into `expr_types` or `tok_locals`.
pub(super) const UNWRAP_EXPECTED_SENTINEL: &str = "__RsymUnwrapExpected";

/// Internal expected-type wrapper propagated backward from `.collect()` (e.g. `Vec<T>`,
/// `Result<Vec<T>, E>`) through iterator adapters into `.map`/`.filter_map`/`.flat_map` closures.
/// Never stored into `expr_types` or `tok_locals`.
pub(super) const ITER_ITEM_EXPECTED_SENTINEL: &str = "__RsymIterItemExpected";

pub(super) type LocalVariantInfo = (String, Vec<TypeExpr>, Vec<(String, TypeExpr)>);

#[derive(Clone, Debug)]
pub(super) struct LocalAdtInfo {
    pub(super) name: String,
    pub(super) is_enum: bool,
    pub(super) is_tuple_struct: bool,
    pub(super) type_params: Vec<String>,
    pub(super) tuple_fields: Vec<TypeExpr>,
    pub(super) named_fields: Vec<(String, TypeExpr)>,
    pub(super) variants: Vec<LocalVariantInfo>,
    /// Trait names listed in `#[derive(...)]` on this function-local ADT (e.g. `Parser`, `Default`).
    pub(super) derives: Vec<String>,
}

/// Ephemeral metadata for a function-item value expression (`let f = bar::<3>;`), enabling
/// APIT (`impl Trait`) parameter back-propagation when `f(true)` is later invoked.
#[derive(Clone, Debug)]
pub(super) struct FnItemBinding {
    pub(super) fn_name: String,
    pub(super) generic_args: Vec<String>,
    pub(super) param_tys: Vec<TypeExpr>,
    pub(super) apit_indices: Vec<usize>,
    pub(super) ret_ty: Option<TypeExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct LocalVarEntry {
    pub(super) ty: TypeExpr,
    pub(super) decl_start: u32,
    pub(super) decl_len: u32,
    /// Unresolved generic parameter placeholders (e.g. `["T"]` from `Vec::new()`, `["K", "V"]`
    /// from `HashMap::new()`) awaiting local bidirectional back-propagation. Empty in the common case.
    pub(super) unresolved_params: Vec<String>,
    /// Index into `FnInferCtx::inlay_hints` if a type inlay hint was emitted for this declaration.
    pub(super) inlay_hint_idx: Option<usize>,
    /// Initializer expression node id (for `let x = Vec::new();` / `let x = vec![];`) so
    /// `refine_local_var` also refines the initializer's `expr_types` & `expr_unresolved_params`.
    pub(super) init_expr_nid: Option<u32>,
    /// True iff this unresolved local overlaps `active_range` and therefore needs forward walking
    /// past `active_range.1` until its placeholders are unified.
    pub(super) tracked_unresolved: bool,
    /// Parameter names when this local was initialized directly from a closure expression
    /// (`let clo = |a: u8, b: u8| ...;`), used for call-site parameter inlay hints.
    pub(super) closure_param_names: Vec<String>,
    /// Earlier `PATH_EXPR` node ids referencing this local while it still had unresolved generic
    /// placeholders (e.g. `match_ranges` in `match_ranges.push(...)` or `exts` in `exts.insert(...)`),
    /// so `refine_local_var` also refreshes those `expr_types` entries! Empty for 99% of locals.
    pub(super) ref_expr_nids: Vec<u32>,
}

pub(super) struct FnInferCtx<'a, 'r> {
    pub(super) tree: &'a SyntaxTree,
    pub(super) src: &'a str,
    pub(super) session: &'a mut Tier2Session<'r>,
    pub(super) crate_id: u16,
    pub(super) from_mod: u32,
    pub(super) inline_path: Vec<String>,
    pub(super) enclosing_item: Option<u32>,
    pub(super) param_env: FnParamEnv,
    pub(super) in_scope_traits: &'a mut Option<Vec<(String, Option<GlobalDefId>)>>,
    /// Stack of lexical scopes (`name -> LocalVarEntry`).
    pub(super) scopes: Vec<FxHashMap<String, LocalVarEntry>>,
    /// Stack of nested local `fn` declarations (`name -> ParsedFnSig`) in active block scopes.
    /// Empty in 99% of blocks; zero resident memory.
    pub(super) local_fns: Vec<FxHashMap<String, crate::sig::ParsedFnSig>>,
    /// Stack of nested local `struct` / `enum` declarations in active block scopes.
    /// Empty in 99% of blocks; zero resident memory.
    pub(super) local_adts: Vec<FxHashMap<String, LocalAdtInfo>>,
    /// Stack of nested local inherent `impl LocalType { fn ... }` signatures (`(type_name, fn_name)`).
    /// Empty in 99% of blocks; zero resident memory.
    pub(super) local_impl_fns: Vec<FxHashMap<(String, String), crate::sig::ParsedFnSig>>,
    /// Symbolic array length labels (e.g. `nid -> "N"` for `[0; N]`) for inlay display.
    pub(super) array_len_labels: FxHashMap<u32, String>,
    /// Map local declaration `decl_start` -> symbolic array length label for inlay hints.
    pub(super) decl_array_len_labels: FxHashMap<u32, String>,
    /// Ephemeral expression display overrides (raw `*const`/`*mut`, multi-bound `impl`/`dyn`,
    /// explicit lifetime args `S<'static>`, `extern "C" fn()`, fn items, `()` from `Assoc = ()`).
    pub(super) expr_display_overrides: FxHashMap<u32, String>,
    /// Ephemeral local declaration display overrides keyed by `decl_start` (used for Hover & Inlay Hints).
    pub(super) decl_display_overrides: FxHashMap<u32, String>,
    /// Ephemeral fn-item metadata for expression nodes (`let f = bar::<3>;`) and local bindings.
    pub(super) expr_fn_items: FxHashMap<u32, FnItemBinding>,
    pub(super) local_fn_items: FxHashMap<String, (u32, FnItemBinding)>,
    /// Cursor-only uninitialized `let x;` binding captured before `scrub_unrefined_vec_placeholders`.
    pub(super) cursor_uninit_local: Option<(String, TypeExpr, u32, u32)>,
    /// Map token id -> `(name, ty, decl_start, decl_len)` for local decls and references.
    pub(super) tok_locals: FxHashMap<u32, (String, TypeExpr, u32, u32)>,
    /// Map node id -> inferred `TypeExpr`.
    pub(super) expr_types: FxHashMap<u32, TypeExpr>,
    /// Map `METHOD_CALL_EXPR` method name `byte_start` -> `(receiver_ty, probe_hit, ret_ty)`.
    pub(super) method_hits: FxHashMap<u32, (TypeExpr, Option<MethodProbeHit>, Option<TypeExpr>)>,
    /// Map `FIELD_EXPR` field name `byte_start` -> `(receiver_ty, resolved_field, field_ty)`.
    pub(super) field_hits: FxHashMap<u32, (TypeExpr, Option<GlobalDefId>, Option<TypeExpr>)>,
    /// Map `FIELD_EXPR` tuple-index `byte_start` -> `(tuple_struct_def_opt, idx, is_pub, field_ty)`.
    pub(super) tuple_field_hits: FxHashMap<u32, (Option<GlobalDefId>, usize, bool, TypeExpr)>,
    /// Map `CALL_EXPR` node id -> inferred generic substitution map (for generic `signatureHelp`).
    pub(super) call_substs: FxHashMap<u32, FxHashMap<String, TypeExpr>>,
    /// Ephemeral read-only inlay hints collected inside this function.
    pub(super) inlay_hints: Vec<InlayHintInfo>,
    pub(super) collect_inlays: bool,
    pub(super) collect_param_hints: bool,
    /// Optional byte range `(min_b, max_b)` of interest (viewport, cursor, or Stage 2 ref matches)
    /// used to skip statements strictly after `max_b` and closed blocks strictly outside `[min_b, max_b]`.
    pub(super) active_range: Option<(u32, u32)>,
    /// When set (dot-member completion), stop immediately after inferring the receiver of the
    /// `METHOD_CALL_EXPR` / `FIELD_EXPR` owning `dot_byte` so incomplete prefixes (`ge`, `upg`)
    /// never trigger wasted method/field probes or argument inference.
    pub(super) stop_dot_byte: Option<u32>,
    /// True when caller reads `method_hits` (F12, Hover, Refs, Call Hierarchy); false for dot
    /// completion, field-only Stage 2 Refs, and type-only inlay hints, enabling zero-probe std
    /// combinator fast paths.
    pub(super) need_method_hits: bool,
    /// When set (Stage 2 method Find-Refs without file-local aliases), only force `probe_method`
    /// on calls matching this exact method name; unrelated combinator calls stay on the O(1) path.
    pub(super) target_method_name: Option<&'a str>,
    /// Per-function memoization for `Tier2Session::probe_method` (`(receiver_ty_disp, method_name)`),
    /// preserving solver uncertainty so warm cache hits never drop `InferCertainty::Uncertain`.
    pub(super) method_probe_cache: FxHashMap<(String, String), CachedMethodProbe>,
    /// Per-function memoization for multi-segment callee path resolution (`FxHashMap::default`, `Vec::new`, etc.).
    pub(super) assoc_callee_cache: FxHashMap<(bool, Vec<String>), Vec<GlobalDefId>>,
    /// Optional cursor token `(tok_id, byte_offset)` for resolving locals inside macro `TOKEN_TREE`s!
    pub(super) cursor_tok_opt: Option<(u32, u32)>,
    pub(super) cursor_macro_local: Option<(String, TypeExpr, u32, u32)>,
    /// Active closure return-expression accumulator (`Some(slot)` when inside a closure body).
    pub(super) closure_return_ty: Option<Option<TypeExpr>>,
    /// Declared return type of the enclosing function/closure for `return <expr>` propagation.
    pub(super) fn_expected_ret: Option<TypeExpr>,
    /// Active `loop { ... break val; }` break-value accumulator (`Some(slot)` inside a `loop`).
    pub(super) loop_break_ty: Option<Option<TypeExpr>>,
    /// Expected result type of the innermost `loop` expression (for `break <expr>` propagation).
    pub(super) loop_expected_ty: Option<TypeExpr>,
    /// Unbound callee/impl generic params left in an expression's return type (keyed by expr node id).
    pub(super) expr_unresolved_params: FxHashMap<u32, Vec<String>>,
    /// Unbound generic params remaining on local variable declaration tokens (populated only when
    /// non-empty, updated in `refine_local_var`; read by `rsym stats`).
    pub(super) decl_unresolved_params: FxHashMap<u32, Vec<String>>,
    /// Same-scope shadowed unresolved locals sharing an `init_expr_nid` (e.g.
    /// `let (tx, rx) = channel(); let tx = tx.clone(); tx.send(v);`) so refining the shadowing
    /// binding also refines the shadowed outer declaration's `tok_locals` / `inlay_hints`.
    pub(super) shadowed_unresolved: FxHashMap<u32, Vec<LocalVarEntry>>,
    /// Cumulative nested local `fn` names declared in this function (read by `rsym stats`).
    pub(super) seen_local_fns: FxHashSet<String>,
    /// Per-function read-only telemetry counters for `rsym stats`.
    pub(super) method_probe_count: u64,
    pub(super) field_probe_count: u64,
    /// Optional cooperative cancellation token checked inside statement/expression inference.
    pub(super) cancel: Option<&'a AtomicBool>,
    /// Bounded inference step counter & budget (`u32::MAX` for exact F12/Hover/Refs/Rename;
    /// bounded for viewport inlay hints so one huge generic fn never monopolizes the worker).
    pub(super) infer_steps: u32,
    pub(super) infer_step_budget: u32,
    /// Bounded per-function method+field probe budget (`u64::MAX` for exact queries).
    pub(super) probe_budget: u64,
    /// Method/field byte offsets whose receiver or proof relied on `Certainty::Maybe` deep
    /// normalization or speculative fallback (usable for display/ranking, rejected by strict refs/rename).
    pub(super) uncertain_norm_offsets: FxHashSet<u32>,
    /// Expression nodes whose inferred type passed through an uncertain deep normalization.
    pub(super) uncertain_expr_nodes: FxHashSet<u32>,
    /// Local declaration byte offsets (`decl_start`) whose initializer passed through an
    /// uncertain deep normalization (`let x = ambig(); x.foo()`).
    pub(super) uncertain_local_decls: FxHashSet<u32>,
    /// Sparse non-`Verified` certainty & origin tags keyed by AST expr node id.
    pub(super) expr_certainty: FxHashMap<u32, (InferCertainty, InferOrigin)>,
    /// Sparse non-`Verified` certainty tags keyed by local declaration `decl_start`.
    pub(super) local_decl_certainty: FxHashMap<u32, InferCertainty>,
    /// Ephemeral per-function local type-variable unification table (`TyVid` -> `TypeExpr`)
    /// tracking dependent expression nodes to re-evaluate once a placeholder unifies.
    pub(super) ty_vars: LocalTyVarTable<TypeExpr>,
    /// Map placeholder name (e.g. `"__RsymVecElem"`, `"T"`, `"__RsymTyVid0"`) -> `TyVid`.
    pub(super) ty_var_names: FxHashMap<String, TyVid>,
    /// Lexically-scoped budgeted retry worklist stack (one queue per lexical block scope,
    /// drained BEFORE `pop_scope` so re-evaluated nodes see their exact enclosing bindings).
    pub(super) scope_retries: Vec<VecDeque<u32>>,
    pub(super) retry_queued: FxHashSet<u32>,
    pub(super) retry_steps: u8,
    /// Count of active locals in scope that still have unresolved generic placeholders.
    pub(super) unresolved_any_count: usize,
    /// Count of active unresolved locals overlapping `active_range` (requiring forward walk).
    pub(super) unresolved_tracked_count: usize,
    /// Remaining bounded budget of extra out-of-range statements to inspect for back-propagation.
    pub(super) backprop_extra_budget: u8,
    pub(super) ephemeral_macro_depth: u8,
}

#[derive(Copy, Clone)]
pub(super) struct FnInferOpts {
    pub collect_inlays: bool,
    pub active_range: Option<(u32, u32)>,
    pub cursor_tok_opt: Option<(u32, u32)>,
}

impl<'a, 'r> FnInferCtx<'a, 'r> {
    pub(super) fn new(
        tree: &'a SyntaxTree,
        session: &'a mut Tier2Session<'r>,
        scope: super::Tier2Scope<'a>,
        param_env: FnParamEnv,
        in_scope_traits: &'a mut Option<Vec<(String, Option<GlobalDefId>)>>,
        opts: FnInferOpts,
    ) -> Self {
        Self {
            tree,
            src: scope.src,
            session,
            crate_id: scope.crate_id,
            from_mod: scope.from_mod,
            inline_path: scope.inline_path.to_vec(),
            enclosing_item: scope.enclosing_item,
            param_env,
            in_scope_traits,
            scopes: vec![FxHashMap::default()],
            local_fns: vec![FxHashMap::default()],
            local_adts: vec![FxHashMap::default()],
            local_impl_fns: vec![FxHashMap::default()],
            array_len_labels: FxHashMap::default(),
            decl_array_len_labels: FxHashMap::default(),
            expr_display_overrides: FxHashMap::default(),
            decl_display_overrides: FxHashMap::default(),
            expr_fn_items: FxHashMap::default(),
            local_fn_items: FxHashMap::default(),
            cursor_uninit_local: None,
            tok_locals: FxHashMap::default(),
            expr_types: FxHashMap::default(),
            method_hits: FxHashMap::default(),
            field_hits: FxHashMap::default(),
            tuple_field_hits: FxHashMap::default(),
            call_substs: FxHashMap::default(),
            inlay_hints: Vec::new(),
            collect_inlays: opts.collect_inlays,
            collect_param_hints: false,
            active_range: opts.active_range,
            stop_dot_byte: None,
            need_method_hits: !opts.collect_inlays,
            target_method_name: None,
            method_probe_cache: FxHashMap::default(),
            assoc_callee_cache: FxHashMap::default(),
            cursor_tok_opt: opts.cursor_tok_opt,
            cursor_macro_local: None,
            closure_return_ty: None,
            fn_expected_ret: None,
            loop_break_ty: None,
            loop_expected_ty: None,
            expr_unresolved_params: FxHashMap::default(),
            decl_unresolved_params: FxHashMap::default(),
            shadowed_unresolved: FxHashMap::default(),
            seen_local_fns: FxHashSet::default(),
            method_probe_count: 0,
            field_probe_count: 0,
            cancel: None,
            infer_steps: 0,
            infer_step_budget: u32::MAX,
            probe_budget: u64::MAX,
            uncertain_norm_offsets: FxHashSet::default(),
            uncertain_expr_nodes: FxHashSet::default(),
            uncertain_local_decls: FxHashSet::default(),
            expr_certainty: FxHashMap::default(),
            local_decl_certainty: FxHashMap::default(),
            ty_vars: LocalTyVarTable::new(),
            ty_var_names: FxHashMap::default(),
            scope_retries: vec![VecDeque::new()],
            retry_queued: FxHashSet::default(),
            retry_steps: 0,
            unresolved_any_count: 0,
            unresolved_tracked_count: 0,
            backprop_extra_budget: 16,
            ephemeral_macro_depth: 0,
        }
    }

    /// Ensure a placeholder identifier (scoped to an optional `init_expr_nid` or local decl)
    /// has an entry in `self.ty_vars` (`rsym_ty::LocalTyVarTable<TypeExpr>`).
    pub(super) fn ensure_local_ty_var(&mut self, key: &str, origin: LocalTyVarOrigin) -> TyVid {
        if let Some(&vid) = self.ty_var_names.get(key) {
            return vid;
        }
        let vid = self.ty_vars.new_var(origin);
        self.ty_var_names.insert(key.to_owned(), vid);
        vid
    }

    /// Record that `expr_nid` depends on placeholder `key` so solving `key` schedules `expr_nid`
    /// onto `self.retry_worklist` within the per-function retry budget.
    pub(super) fn register_placeholder_dependent(&mut self, key: &str, expr_nid: u32) {
        let origin = if key.ends_with(VEC_MACRO_ELEM_PLACEHOLDER) {
            LocalTyVarOrigin::EmptyVecMacro
        } else if key.ends_with(NONE_ELEM_PLACEHOLDER) {
            LocalTyVarOrigin::OptionNone
        } else if key.ends_with(UNINIT_LOCAL_PLACEHOLDER) {
            LocalTyVarOrigin::UninitLocal
        } else {
            LocalTyVarOrigin::GenericParam
        };
        let vid = self.ensure_local_ty_var(key, origin);
        self.ty_vars.register_dependent(vid, expr_nid);
    }

    #[inline]
    pub(super) fn record_expr_certainty(
        &mut self,
        nid: u32,
        certainty: InferCertainty,
        origin: InferOrigin,
    ) {
        if certainty == InferCertainty::Verified {
            return;
        }
        self.uncertain_expr_nodes.insert(nid);
        self.expr_certainty
            .entry(nid)
            .and_modify(|(c, o)| {
                let merged = c.join(certainty);
                if merged != *c {
                    *c = merged;
                    *o = origin;
                }
            })
            .or_insert((certainty, origin));
    }

    #[inline]
    pub(super) fn expr_certainty_of(&self, nid: u32) -> InferCertainty {
        if let Some(&(c, _)) = self.expr_certainty.get(&nid) {
            c
        } else if self.uncertain_expr_nodes.contains(&nid) {
            InferCertainty::Uncertain
        } else {
            InferCertainty::Verified
        }
    }

    #[inline]
    pub(super) fn enqueue_retry_node(&mut self, nid: u32) {
        if (nid as usize) >= self.tree.nodes.len() {
            return;
        }
        // Only retry nodes that are still missing a concrete inferred type (never clobber
        // already-resolved expressions or method/field hits!).
        if self
            .expr_types
            .get(&nid)
            .is_some_and(|t| t.head_name() != Some("_"))
        {
            return;
        }
        if let Some(q) = self.scope_retries.last_mut()
            && q.len() < MAX_LOCAL_RETRY_STEPS as usize
            && self.retry_queued.insert(nid)
        {
            q.push_back(nid);
        }
    }

    /// Re-evaluate dependent expressions queued in the current lexical scope BEFORE that scope
    /// pops (strictly bounded by `MAX_LOCAL_RETRY_STEPS` so pathological functions never loop).
    pub(super) fn drain_current_scope_retries(&mut self) {
        while let Some(nid) = self.scope_retries.last_mut().and_then(VecDeque::pop_front) {
            if self.retry_steps >= MAX_LOCAL_RETRY_STEPS
                || self.should_stop_infer()
                || self.probe_budget_exhausted()
            {
                break;
            }
            if (nid as usize) >= self.tree.nodes.len() {
                continue;
            }
            let kind = self.tree.nodes[nid as usize].kind;
            if kind != SyntaxKind::LET_STMT
                && self
                    .expr_types
                    .get(&nid)
                    .is_some_and(|t| t.head_name() != Some("_"))
            {
                continue;
            }
            self.retry_steps = self.retry_steps.saturating_add(1);
            if kind == SyntaxKind::LET_STMT {
                self.infer_let_stmt(nid);
            } else {
                let new_ty = self.infer_expr(nid, None);
                if new_ty.is_some() {
                    let cert = self.expr_certainty_of(nid);
                    self.expr_certainty
                        .entry(nid)
                        .or_insert((cert, InferOrigin::ConstraintSolved));
                    let parent = self.tree.nodes[nid as usize].parent;
                    if parent != u32::MAX && (parent as usize) < self.tree.nodes.len() {
                        let pk = self.tree.nodes[parent as usize].kind;
                        if matches!(
                            pk,
                            SyntaxKind::METHOD_CALL_EXPR
                                | SyntaxKind::FIELD_EXPR
                                | SyntaxKind::TRY_EXPR
                                | SyntaxKind::AWAIT_EXPR
                                | SyntaxKind::INDEX_EXPR
                                | SyntaxKind::LET_STMT
                        ) {
                            self.enqueue_retry_node(parent);
                        }
                    }
                }
            }
        }
    }

    /// Cooperative cancellation and per-function step budget guard checked during inference.
    #[inline]
    pub(super) fn should_stop_infer(&mut self) -> bool {
        self.infer_steps = self.infer_steps.saturating_add(1);
        if self.infer_steps > self.infer_step_budget {
            return true;
        }
        if (self.infer_steps & 0xF) == 0 && self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn is_canceled(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }

    #[inline]
    pub(super) fn probe_budget_exhausted(&self) -> bool {
        self.probe_budget < u64::MAX
            && self
                .method_probe_count
                .saturating_add(self.field_probe_count)
                >= self.probe_budget
    }

    #[inline]
    pub(super) fn node_overlaps_active_range(&self, nid: u32) -> bool {
        let Some((min_b, max_b)) = self.active_range else {
            return true;
        };
        let n = &self.tree.nodes[nid as usize];
        if n.byte_start == u32::MAX {
            return true;
        }
        n.byte_end >= min_b && n.byte_start <= max_b
    }

    #[inline]
    pub(super) fn node_starts_after_active_range(&self, nid: u32) -> bool {
        let Some((_, max_b)) = self.active_range else {
            return false;
        };
        let n = &self.tree.nodes[nid as usize];
        n.byte_start != u32::MAX && n.byte_start > max_b
    }

    #[inline]
    pub(super) fn node_ends_before_active_range(&self, nid: u32) -> bool {
        let Some((min_b, _)) = self.active_range else {
            return false;
        };
        let n = &self.tree.nodes[nid as usize];
        n.byte_start != u32::MAX && n.byte_end < min_b
    }

    /// Fast O(1)-check / substring gate: true iff `nid`'s source span mentions at least one
    /// currently unresolved local variable (avoids walking unrelated statements outside `active_range`!).
    pub(super) fn node_mentions_unresolved_local(&self, nid: u32, tracked_only: bool) -> bool {
        if tracked_only && self.unresolved_tracked_count == 0 {
            return false;
        }
        if !tracked_only && self.unresolved_any_count == 0 {
            return false;
        }
        if self.backprop_extra_budget == 0 {
            return false;
        }
        let n = &self.tree.nodes[nid as usize];
        if n.byte_start == u32::MAX {
            return false;
        }
        let Some(txt) = self.src.get(n.byte_start as usize..n.byte_end as usize) else {
            return false;
        };
        for scope in self.scopes.iter().rev() {
            for (name, entry) in scope {
                if !entry.unresolved_params.is_empty()
                    && (!tracked_only || entry.tracked_unresolved)
                    && txt.contains(name.as_str())
                {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
        self.local_fns.push(FxHashMap::default());
        self.local_adts.push(FxHashMap::default());
        self.local_impl_fns.push(FxHashMap::default());
        self.scope_retries.push(VecDeque::new());
    }

    pub(super) fn pop_scope(&mut self) {
        self.drain_current_scope_retries();
        if self.scope_retries.len() > 1 {
            self.scope_retries.pop();
        }
        if self.local_fns.len() > 1 {
            self.local_fns.pop();
        }
        if self.local_adts.len() > 1 {
            self.local_adts.pop();
        }
        if self.local_impl_fns.len() > 1 {
            self.local_impl_fns.pop();
        }
        if self.scopes.len() > 1
            && let Some(popped) = self.scopes.pop()
        {
            for entry in popped.values() {
                if !entry.unresolved_params.is_empty() {
                    self.unresolved_any_count = self.unresolved_any_count.saturating_sub(1);
                }
                if entry.tracked_unresolved {
                    self.unresolved_tracked_count = self.unresolved_tracked_count.saturating_sub(1);
                }
            }
        }
    }

    pub(super) fn bind_var(&mut self, name: &str, ty: TypeExpr, tid: Option<u32>) {
        self.bind_var_with_unresolved(name, ty, tid, Vec::new(), None, None, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_var_with_unresolved(
        &mut self,
        name: &str,
        ty: TypeExpr,
        tid: Option<u32>,
        mut unresolved_params: Vec<String>,
        inlay_hint_idx: Option<usize>,
        init_expr_nid: Option<u32>,
        mut track_forward: bool,
    ) {
        if name.is_empty() || name == "_" {
            return;
        }
        // Automatically track empty `vec![]` placeholders (`Vec<__RsymVecElem>`,
        // `JSON<Vec<__RsymVecElem>>`, etc.) so downstream typed calls/methods refine them!
        if type_expr_mentions_param(&ty, VEC_MACRO_ELEM_PLACEHOLDER)
            && !unresolved_params
                .iter()
                .any(|p| p == VEC_MACRO_ELEM_PLACEHOLDER)
        {
            unresolved_params.push(VEC_MACRO_ELEM_PLACEHOLDER.to_owned());
            track_forward = true;
        }
        let (ds, dl) = tid
            .map(|t| {
                let tok = self.tree.tokens[t as usize];
                (tok.byte_start, tok.byte_end.saturating_sub(tok.byte_start))
            })
            .unwrap_or((0, 0));
        if let Some(t) = tid {
            self.tok_locals
                .insert(t, (name.to_owned(), ty.clone(), ds, dl));
            if !unresolved_params.is_empty() {
                self.decl_unresolved_params
                    .insert(t, unresolved_params.clone());
            } else {
                self.decl_unresolved_params.remove(&t);
            }
        }
        let has_unres = !unresolved_params.is_empty();
        let tracked = has_unres && track_forward;
        if let Some(top) = self.scopes.last_mut() {
            if let Some(prev) = top.insert(
                name.to_owned(),
                LocalVarEntry {
                    ty,
                    decl_start: ds,
                    decl_len: dl,
                    unresolved_params,
                    inlay_hint_idx,
                    init_expr_nid,
                    tracked_unresolved: tracked,
                    closure_param_names: Vec::new(),
                    ref_expr_nids: Vec::new(),
                },
            ) {
                if !prev.unresolved_params.is_empty() {
                    self.unresolved_any_count = self.unresolved_any_count.saturating_sub(1);
                }
                if prev.tracked_unresolved {
                    self.unresolved_tracked_count = self.unresolved_tracked_count.saturating_sub(1);
                }
                if !prev.unresolved_params.is_empty()
                    && let Some(prev_init) = prev.init_expr_nid
                    && prev.init_expr_nid == init_expr_nid
                {
                    self.shadowed_unresolved
                        .entry(prev_init)
                        .or_default()
                        .push(prev);
                }
            }
            if has_unres {
                self.unresolved_any_count += 1;
            }
            if tracked {
                self.unresolved_tracked_count += 1;
            }
        }
    }

    /// Back-propagate concrete generic type bindings (from subsequent method calls, typed
    /// argument/return contexts, or assignments) into a local variable's `LocalVarEntry`,
    /// updating `tok_locals` (for Hover) and deferred/recorded `inlay_hints` in place!
    pub(super) fn refine_local_var(&mut self, name: &str, backprop: &FxHashMap<String, TypeExpr>) {
        if backprop.is_empty() {
            return;
        }
        let mut updated: Vec<RefinedLocal> = Vec::new();
        let mut applied_filter: FxHashMap<String, TypeExpr> = FxHashMap::default();
        let mut shared_init_nid: Option<u32> = None;
        for scope in self.scopes.iter_mut().rev() {
            if let Some(entry) = scope.get_mut(name) {
                if entry.unresolved_params.is_empty() {
                    return;
                }
                let mut filtered: FxHashMap<String, TypeExpr> = FxHashMap::default();
                for (k, v) in backprop {
                    if !entry.unresolved_params.iter().any(|u| u == k) {
                        continue;
                    }
                    // Allow partial outer-concrete container types (e.g. `Vec<_>` from `vec![]`)
                    // to refine completely unknown placeholders so outer inherent methods work!
                    if v.head_name() == Some("_") {
                        continue;
                    }
                    if v.path.len() == 1
                        && !v.is_global
                        && entry.unresolved_params.iter().any(|u| u == &v.path[0])
                    {
                        continue;
                    }
                    filtered.insert(k.clone(), v.clone());
                }
                if filtered.is_empty() {
                    return;
                }
                entry.ty = entry.ty.substitute_params(&filtered);
                entry.unresolved_params.retain(|p| {
                    !filtered.contains_key(p) && type_expr_mentions_param(&entry.ty, p)
                });
                // If refining a container introduced an inner `vec![]` placeholder (e.g.
                // `exts.insert(ext.clone(), vec![])` -> `HashMap<Vec<u8>, Vec<__RsymVecElem>>`),
                // keep `VEC_MACRO_ELEM_PLACEHOLDER` tracked so subsequent `.push(...)` or tail
                // unification (`RequiredExtensionStrategy(exts)`) resolves the element type!
                if type_expr_mentions_param(&entry.ty, VEC_MACRO_ELEM_PLACEHOLDER)
                    && !entry
                        .unresolved_params
                        .iter()
                        .any(|p| p == VEC_MACRO_ELEM_PLACEHOLDER)
                {
                    entry
                        .unresolved_params
                        .push(VEC_MACRO_ELEM_PLACEHOLDER.to_owned());
                }
                if entry.unresolved_params.is_empty() {
                    self.unresolved_any_count = self.unresolved_any_count.saturating_sub(1);
                    if entry.tracked_unresolved {
                        entry.tracked_unresolved = false;
                        self.unresolved_tracked_count =
                            self.unresolved_tracked_count.saturating_sub(1);
                    }
                }
                shared_init_nid = entry.init_expr_nid;
                applied_filter = filtered;
                updated.push(RefinedLocal {
                    ty: entry.ty.clone(),
                    decl_start: entry.decl_start,
                    decl_len: entry.decl_len,
                    hint_idx: entry.inlay_hint_idx,
                    init_expr_nid: entry.init_expr_nid,
                    ref_expr_nids: if entry.unresolved_params.is_empty() {
                        std::mem::take(&mut entry.ref_expr_nids)
                    } else {
                        entry.ref_expr_nids.clone()
                    },
                    rem_unres: entry.unresolved_params.clone(),
                });
                break;
            }
        }
        // Also refine sibling tuple-destructured bindings sharing the exact same initializer
        // expression (e.g. `let (tx, rx) = oneshot::channel(); tx.send(());` refines `rx: Receiver<T>`
        // to `Receiver<()>` simultaneously!).
        if let Some(init_nid) = shared_init_nid
            && !applied_filter.is_empty()
        {
            let refined_decl_start = updated[0].decl_start;
            for scope in self.scopes.iter_mut().rev() {
                for sib in scope.values_mut() {
                    if sib.decl_start == refined_decl_start || sib.init_expr_nid != Some(init_nid) {
                        continue;
                    }
                    if let Some(ref_loc) = apply_sibling_local_refinement(
                        sib,
                        &applied_filter,
                        Some((
                            &mut self.unresolved_any_count,
                            &mut self.unresolved_tracked_count,
                        )),
                    ) {
                        updated.push(ref_loc);
                    }
                }
            }
            if let Some(shadowed) = self.shadowed_unresolved.get_mut(&init_nid) {
                for sib in shadowed.iter_mut() {
                    if let Some(ref_loc) =
                        apply_sibling_local_refinement(sib, &applied_filter, None)
                    {
                        updated.push(ref_loc);
                    }
                }
            }
        }
        for RefinedLocal {
            ty: new_ty,
            decl_start: ds,
            decl_len: dl,
            hint_idx,
            init_expr_nid,
            ref_expr_nids,
            rem_unres,
        } in updated
        {
            // Assign solved placeholders in `self.ty_vars` (scoped strictly to this binding's
            // `(init_expr_nid|decl_start, param)` key so unrelated locals never cross-trigger).
            for (k, v) in &applied_filter {
                let scoped_key = if let Some(inid) = init_expr_nid {
                    format!("{inid}:{k}")
                } else {
                    format!("{ds}:{k}")
                };
                if let Some(&vid) = self.ty_var_names.get(&scoped_key)
                    && let Some(deps) = self.ty_vars.assign(vid, v.clone())
                {
                    for dep_nid in deps {
                        self.enqueue_retry_node(dep_nid);
                    }
                }
            }
            if let Some(init_nid) = init_expr_nid {
                if let Some(et) = self.expr_types.get_mut(&init_nid) {
                    *et = et.substitute_params(&applied_filter);
                }
                if let Some(eu) = self.expr_unresolved_params.get_mut(&init_nid) {
                    let et_opt = self.expr_types.get(&init_nid);
                    eu.retain(|p| {
                        !applied_filter.contains_key(p)
                            && et_opt.is_some_and(|t| type_expr_mentions_param(t, p))
                    });
                    if eu.is_empty() {
                        self.expr_unresolved_params.remove(&init_nid);
                    }
                }
            }
            for rnid in ref_expr_nids {
                if (rnid as usize) >= self.tree.nodes.len() {
                    continue;
                }
                if let Some(et) = self.expr_types.get_mut(&rnid) {
                    *et = new_ty.clone();
                }
                if rem_unres.is_empty() {
                    self.expr_unresolved_params.remove(&rnid);
                } else {
                    self.expr_unresolved_params.insert(rnid, rem_unres.clone());
                }
                // If an enclosing dependent expression (`rnid.method()`, `rnid.field`, `rnid?`,
                // `rnid.await`) had no concrete type yet when `rnid` was first visited, schedule it
                // for budgeted local retry in the current scope now that `rnid` has a refined type!
                let parent = self.tree.nodes[rnid as usize].parent;
                if parent != u32::MAX && (parent as usize) < self.tree.nodes.len() {
                    let pk = self.tree.nodes[parent as usize].kind;
                    if matches!(
                        pk,
                        SyntaxKind::METHOD_CALL_EXPR
                            | SyntaxKind::FIELD_EXPR
                            | SyntaxKind::TRY_EXPR
                            | SyntaxKind::AWAIT_EXPR
                            | SyntaxKind::INDEX_EXPR
                    ) && !self.expr_types.contains_key(&parent)
                    {
                        self.enqueue_retry_node(parent);
                    }
                }
            }
            let mut updated_tids = Vec::new();
            for (&tid, (_n, t, tds, tdl)) in self.tok_locals.iter_mut() {
                if *tds == ds && *tdl == dl {
                    *t = new_ty.clone();
                    if self.tree.tokens[tid as usize].byte_start == ds {
                        updated_tids.push(tid);
                    }
                }
            }
            for tid in updated_tids {
                if rem_unres.is_empty() {
                    self.decl_unresolved_params.remove(&tid);
                } else {
                    self.decl_unresolved_params.insert(tid, rem_unres.clone());
                }
            }
            if let Some(idx) = hint_idx
                && idx < self.inlay_hints.len()
            {
                let sym_len = self.decl_array_len_labels.get(&ds).cloned();
                let disp = self.format_type_for_inlay_ctx(&new_ty, sym_len.as_deref(), true);
                if !disp.is_empty() && disp != "_" && disp != "()" {
                    self.inlay_hints[idx].label = format!(": {disp}");
                }
            }
        }
    }

    pub(super) fn lookup_var(&self, name: &str) -> Option<&LocalVarEntry> {
        for scope in self.scopes.iter().rev() {
            if let Some(entry) = scope.get(name) {
                return Some(entry);
            }
        }
        None
    }

    pub(super) fn lookup_local_fn(&self, name: &str) -> Option<crate::sig::ParsedFnSig> {
        for scope in self.local_fns.iter().rev() {
            if let Some(sig) = scope.get(name) {
                return Some(sig.clone());
            }
        }
        None
    }

    pub(super) fn lookup_local_adt(&self, name: &str) -> Option<LocalAdtInfo> {
        for scope in self.local_adts.iter().rev() {
            if let Some(info) = scope.get(name) {
                return Some(info.clone());
            }
        }
        None
    }

    pub(super) fn lookup_local_impl_fn(
        &self,
        ty_name: &str,
        fn_name: &str,
    ) -> Option<crate::sig::ParsedFnSig> {
        for scope in self.local_impl_fns.iter().rev() {
            if let Some(sig) = scope.get(&(ty_name.to_owned(), fn_name.to_owned())) {
                return Some(sig.clone());
            }
        }
        None
    }

    /// Register inherent methods & associated functions inside a function-local `impl LocalType { ... }`
    /// block (`fn test() { struct Foo; impl Foo { fn new() -> Self { ... } fn run(&mut self) { ... } } }`).
    pub(super) fn register_local_impl_fns(&mut self, impl_nid: u32) {
        let Some(assoc_list) = self.tree.find_child(impl_nid, SyntaxKind::ASSOC_ITEM_LIST) else {
            return;
        };
        let impl_n = &self.tree.nodes[impl_nid as usize];
        let hdr_end = self.tree.nodes[assoc_list as usize]
            .byte_start
            .min(impl_n.byte_end);
        let Some(hdr_txt) = self.src.get(impl_n.byte_start as usize..hdr_end as usize) else {
            return;
        };
        let parsed = crate::sig::parse_full_impl(hdr_txt);
        if parsed.trait_ty.is_some() {
            return;
        }
        let Some(ty_head) = parsed.self_ty.as_ref().and_then(TypeExpr::head_name) else {
            return;
        };
        let ty_name = ty_head.to_owned();
        for ch in self.tree.child_nodes(assoc_list) {
            if self.tree.nodes[ch as usize].kind == SyntaxKind::FN
                && let Some(name_node) = self.tree.find_child(ch, SyntaxKind::NAME)
                && let Some(tid) = self.tree.first_ident_tok(name_node)
            {
                let fname = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
                if !fname.is_empty() {
                    let hdr = extract_fn_header_text(self.tree, self.src, ch);
                    let fsig = parse_fn_sig(&hdr);
                    if let Some(top) = self.local_impl_fns.last_mut() {
                        top.insert((ty_name.clone(), fname.to_owned()), fsig);
                    }
                }
            }
        }
    }

    pub(super) fn set_local_closure_param_names(&mut self, name: &str, params: Vec<String>) {
        if params.is_empty() {
            return;
        }
        for scope in self.scopes.iter_mut().rev() {
            if let Some(entry) = scope.get_mut(name) {
                entry.closure_param_names = params;
                return;
            }
        }
    }

    /// Register nested `fn` / `struct` / `enum` items declared in enclosing `STMT_LIST` blocks
    /// (including `fn_node` itself when `fn_node` is a nested helper function!) so recursive
    /// nested functions (`fn walk(...) { ... walk(...) ... }`, `.map(node_to_json)`) and
    /// sibling block-local types resolve cleanly inside the nested function body.
    pub(super) fn register_enclosing_block_items(&mut self, fn_node: u32) {
        let mut enclosing_stmt_lists: Vec<u32> = Vec::new();
        let mut cur = self.tree.nodes[fn_node as usize].parent;
        while cur != u32::MAX && (cur as usize) < self.tree.nodes.len() {
            let k = self.tree.nodes[cur as usize].kind;
            if k == SyntaxKind::MODULE {
                break;
            }
            if k == SyntaxKind::STMT_LIST {
                enclosing_stmt_lists.push(cur);
            }
            cur = self.tree.nodes[cur as usize].parent;
        }
        // Outermost enclosing block first so inner sibling items shadow outer ones.
        for sl in enclosing_stmt_lists.into_iter().rev() {
            for c in self.tree.child_nodes(sl) {
                match self.tree.nodes[c as usize].kind {
                    SyntaxKind::FN => {
                        if let Some(name_node) = self.tree.find_child(c, SyntaxKind::NAME)
                            && let Some(tid) = self.tree.first_ident_tok(name_node)
                        {
                            let fname =
                                crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
                            if !fname.is_empty() {
                                let hdr = extract_fn_header_text(self.tree, self.src, c);
                                let fsig = parse_fn_sig(&hdr);
                                if let Some(top) = self.local_fns.last_mut() {
                                    top.insert(fname.to_owned(), fsig);
                                }
                                self.seen_local_fns.insert(fname.to_owned());
                            }
                        }
                    }
                    SyntaxKind::STRUCT | SyntaxKind::ENUM => {
                        if let Some(info) = self.parse_local_adt(c)
                            && let Some(top) = self.local_adts.last_mut()
                        {
                            top.insert(info.name.clone(), info);
                        }
                    }
                    SyntaxKind::IMPL => {
                        self.register_local_impl_fns(c);
                    }
                    SyntaxKind::CONST | SyntaxKind::STATIC => {
                        self.register_local_const_or_static(c);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Bind a block-local `const NAME: Ty = ...;` or `static NAME: Ty = ...;` into the current
    /// lexical scope using its explicit type annotation so expressions like `HEX[i]` / `ALPHABET[i]`
    /// infer their exact element types cleanly.
    pub(super) fn register_local_const_or_static(&mut self, item_nid: u32) {
        let Some(name_node) = self.tree.find_child(item_nid, SyntaxKind::NAME) else {
            return;
        };
        let Some(tid) = self.tree.first_ident_tok(name_node) else {
            return;
        };
        let cname = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
        if cname.is_empty() || cname == "_" {
            return;
        }
        let item_node = &self.tree.nodes[item_nid as usize];
        let name_end = self.tree.tokens[tid as usize].byte_end;
        let item_end = (item_node.byte_end as usize).min(self.src.len());
        let after_name = self
            .src
            .get((name_end as usize).min(item_end)..item_end)
            .unwrap_or("");
        let head_part = after_name.split('=').next().unwrap_or(after_name);
        if let Some((_, ty_str)) = head_part.split_once(':')
            && let Some(mut ty) = parse_type_expr(ty_str.trim().trim_end_matches(';'))
        {
            if let Some(ref st) = self.param_env.self_ty {
                ty = ty.substitute_self(st);
            }
            self.bind_var(cname, ty, Some(tid));
        }
    }

    /// Bind `const N: usize` generic parameters from a `GENERIC_PARAM_LIST` into lexical scope.
    fn bind_const_generic_params_in(&mut self, item_node: u32) {
        let Some(gpl) = self
            .tree
            .find_child(item_node, SyntaxKind::GENERIC_PARAM_LIST)
        else {
            return;
        };
        for child in self.tree.child_nodes(gpl) {
            if self.tree.nodes[child as usize].kind != SyntaxKind::CONST_PARAM {
                continue;
            }
            let Some(name_node) = self.tree.find_child(child, SyntaxKind::NAME) else {
                continue;
            };
            let Some(tid) = self.tree.first_ident_tok(name_node) else {
                continue;
            };
            let cname = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
            if cname.is_empty() {
                continue;
            }
            let mut seen_colon = false;
            let mut ty_opt: Option<TypeExpr> = None;
            for &ch in &self.tree.nodes[child as usize].children {
                match ch {
                    Child::Tok(t) if self.tree.tokens[t as usize].kind == SyntaxKind::COLON => {
                        seen_colon = true;
                    }
                    Child::Node(cid) if seen_colon => {
                        let ck = self.tree.nodes[cid as usize].kind;
                        if ck != SyntaxKind::ATTR && ck != SyntaxKind::NAME {
                            if let Some(mut ty) =
                                parse_type_expr(self.tree.node_text(self.src, cid))
                            {
                                if let Some(ref st) = self.param_env.self_ty {
                                    ty = ty.substitute_self(st);
                                }
                                ty_opt = Some(ty);
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(ty) = ty_opt {
                self.bind_var(cname, ty, Some(tid));
            }
        }
    }

    /// Bind `self` and explicit function parameters from `fn_node`'s `PARAM_LIST` into the
    /// current lexical scope (reused by both `walk_fn` and the zero-walk dot-completion fast path).
    pub(super) fn bind_fn_params(&mut self, fn_node: u32) {
        self.register_enclosing_block_items(fn_node);
        if let Some(enc) = self.tree.enclosing_impl_or_trait_node(fn_node) {
            self.bind_const_generic_params_in(enc);
        }
        self.bind_const_generic_params_in(fn_node);
        if let Some(pl) = self.tree.find_child(fn_node, SyntaxKind::PARAM_LIST) {
            for child in self.tree.child_nodes(pl) {
                match self.tree.nodes[child as usize].kind {
                    SyntaxKind::SELF_PARAM => {
                        let tid = self.tree.first_ident_tok(child);
                        // Support explicit arbitrary self types (`self: Arc<Foo>`, `self: Pin<&mut Self>`,
                        // `self: Box<Self>`) BEFORE falling back to shorthand `&self` / `&mut self` / `self`!
                        let mut explicit_self_ty: Option<TypeExpr> = None;
                        let mut seen_colon = false;
                        for &ch in &self.tree.nodes[child as usize].children {
                            match ch {
                                Child::Tok(t)
                                    if self.tree.tokens[t as usize].kind == SyntaxKind::COLON =>
                                {
                                    seen_colon = true;
                                }
                                Child::Node(cid) if seen_colon => {
                                    let ck = self.tree.nodes[cid as usize].kind;
                                    if ck != SyntaxKind::ATTR && ck != SyntaxKind::NAME {
                                        if let Some(mut pty) =
                                            parse_type_expr(self.tree.node_text(self.src, cid))
                                        {
                                            if let Some(ref st) = self.param_env.self_ty {
                                                pty = pty.substitute_self(st);
                                            }
                                            explicit_self_ty = Some(pty);
                                        }
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(ety) = explicit_self_ty {
                            self.bind_var("self", ety, tid);
                        } else if let Some(st) = self.param_env.self_ty.clone() {
                            let mut sty = st;
                            let txt = self.tree.node_text(self.src, child);
                            if txt.contains("&mut") {
                                sty.is_ref = true;
                                sty.is_mut_ref = true;
                            } else if txt.contains('&') {
                                sty.is_ref = true;
                            }
                            self.bind_var("self", sty, tid);
                        }
                    }
                    SyntaxKind::PARAM => {
                        let mut pat_node = None;
                        let mut ty_node = None;
                        let mut seen_colon = false;
                        for &ch in &self.tree.nodes[child as usize].children {
                            match ch {
                                Child::Tok(tid)
                                    if self.tree.tokens[tid as usize].kind == SyntaxKind::COLON =>
                                {
                                    seen_colon = true;
                                }
                                Child::Node(cid) => {
                                    let ck = self.tree.nodes[cid as usize].kind;
                                    if ck == SyntaxKind::ATTR {
                                        continue;
                                    }
                                    if !seen_colon && pat_node.is_none() {
                                        pat_node = Some(cid);
                                    } else if seen_colon && ty_node.is_none() {
                                        ty_node = Some(cid);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let (Some(pn), Some(tn)) = (pat_node, ty_node) {
                            let raw_ty = self.tree.node_text(self.src, tn).trim();
                            if let Some(mut pty) = parse_type_expr(raw_ty) {
                                if let Some(ref st) = self.param_env.self_ty {
                                    pty = pty.substitute_self(st);
                                }
                                self.bind_pattern(pn, &pty, false);
                                // Preserve rich raw type syntax (multi-bound `impl`/`dyn`,
                                // `*const`/`*mut`, `extern "C" fn()`, anon const args `{ 0 }`,
                                // no-core `?Sized`) for parameter hover & binding propagation!
                                if (self.collect_inlays || self.cursor_tok_opt.is_some())
                                    && (raw_ty.contains("impl ")
                                        || raw_ty.contains("dyn ")
                                        || raw_ty.contains("*const")
                                        || raw_ty.contains("*mut")
                                        || raw_ty.contains("extern "))
                                    && self.tree.nodes[pn as usize].kind == SyntaxKind::IDENT_PAT
                                    && let Some(name_node) =
                                        self.tree.find_child(pn, SyntaxKind::NAME)
                                    && let Some(tid) = self.tree.first_ident_tok(name_node)
                                {
                                    let has_sized = self.has_sized_trait_in_world();
                                    let fmt = format_raw_type_syntax_for_display(raw_ty, has_sized);
                                    if !fmt.is_empty() {
                                        let ds = self.tree.tokens[tid as usize].byte_start;
                                        self.decl_display_overrides.insert(ds, fmt);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub(super) fn walk_fn(&mut self, fn_node: u32) {
        self.push_scope();
        // When `fn_node` is a nested function or method inside an `impl` block declared within
        // an outer function body (e.g. `async fn test() { struct Wr { ... } impl AsyncWrite for Wr { fn poll_write(...) } }`
        // or `serde`'s `fn deserialize_in_place() { struct VecInPlaceVisitor(...); impl Visitor for VecInPlaceVisitor { ... } }`),
        // register sibling local ADTs from up to 4 enclosing `BLOCK_EXPR` / `STMT_LIST` ancestors.
        // Zero cost for top-level functions (parent is `SOURCE_FILE` / `ITEM_LIST` / top-level `IMPL`).
        self.register_ancestor_local_adts(fn_node);
        // Bind `self` and explicit function parameters (supporting pattern destructuring in params!).
        self.bind_fn_params(fn_node);
        self.walk_fn_body_in_current_scope(fn_node);
        self.pop_scope();
        self.scrub_unrefined_vec_placeholders();
    }

    pub(super) fn register_ancestor_local_adts(&mut self, fn_node: u32) {
        let mut cur = self.tree.nodes[fn_node as usize].parent;
        let mut anc_blocks: Vec<u32> = Vec::new();
        let mut hops = 0u8;
        while cur != u32::MAX && hops < 8 {
            hops += 1;
            let k = self.tree.nodes[cur as usize].kind;
            if matches!(k, SyntaxKind::SOURCE_FILE | SyntaxKind::MODULE) {
                break;
            }
            if matches!(k, SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR) {
                anc_blocks.push(cur);
                if anc_blocks.len() >= 4 {
                    break;
                }
            }
            cur = self.tree.nodes[cur as usize].parent;
        }
        // Register outermost-to-innermost so inner local ADTs shadow outer ones cleanly.
        for &blk in anc_blocks.iter().rev() {
            for ch in self.tree.child_nodes(blk) {
                let ck = self.tree.nodes[ch as usize].kind;
                if matches!(ck, SyntaxKind::STRUCT | SyntaxKind::ENUM)
                    && let Some(info) = self.parse_local_adt(ch)
                    && let Some(scope) = self.local_adts.last_mut()
                {
                    scope.insert(info.name.clone(), info);
                }
            }
        }
    }

    /// Replace any remaining unrefined `VEC_MACRO_ELEM_PLACEHOLDER` / `UNINIT_LOCAL_PLACEHOLDER`
    /// sentinels back to `_` (and drop unrefined `UNINIT_LOCAL_PLACEHOLDER` hints/locals) so
    /// internal placeholder names never leak to Hover, Inlay Hints, or `rsym stats`.
    pub(super) fn scrub_unrefined_vec_placeholders(&mut self) {
        if let Some((ctid, _)) = self.cursor_tok_opt
            && let Some((name, t, ds, dl)) = self.tok_locals.get(&ctid)
            && t.head_name() == Some(UNINIT_LOCAL_PLACEHOLDER)
        {
            self.cursor_uninit_local =
                Some((name.clone(), TypeExpr::simple("{unknown}"), *ds, *dl));
        }
        let mut sub = FxHashMap::default();
        sub.insert(VEC_MACRO_ELEM_PLACEHOLDER.to_owned(), TypeExpr::simple("_"));
        sub.insert(UNINIT_LOCAL_PLACEHOLDER.to_owned(), TypeExpr::simple("_"));
        self.tok_locals
            .retain(|_, (_, t, _, _)| t.head_name() != Some(UNINIT_LOCAL_PLACEHOLDER));
        for (_, t, _, _) in self.tok_locals.values_mut() {
            if type_expr_mentions_param(t, NONE_ELEM_PLACEHOLDER) {
                scrub_unrefined_none_placeholder(t);
            }
            if type_expr_mentions_param(t, VEC_MACRO_ELEM_PLACEHOLDER)
                || type_expr_mentions_param(t, UNINIT_LOCAL_PLACEHOLDER)
            {
                *t = t.substitute_params(&sub);
            }
        }
        self.expr_types
            .retain(|_, t| t.head_name() != Some(UNINIT_LOCAL_PLACEHOLDER));
        for t in self.expr_types.values_mut() {
            if type_expr_mentions_param(t, NONE_ELEM_PLACEHOLDER) {
                scrub_unrefined_none_placeholder(t);
            }
            if type_expr_mentions_param(t, VEC_MACRO_ELEM_PLACEHOLDER)
                || type_expr_mentions_param(t, UNINIT_LOCAL_PLACEHOLDER)
            {
                *t = t.substitute_params(&sub);
            }
        }
        self.expr_unresolved_params.retain(|_, v| {
            v.retain(|p| {
                p != VEC_MACRO_ELEM_PLACEHOLDER
                    && p != UNINIT_LOCAL_PLACEHOLDER
                    && p != NONE_ELEM_PLACEHOLDER
            });
            !v.is_empty()
        });
        self.decl_unresolved_params.retain(|_, v| {
            v.retain(|p| {
                p != VEC_MACRO_ELEM_PLACEHOLDER
                    && p != UNINIT_LOCAL_PLACEHOLDER
                    && p != NONE_ELEM_PLACEHOLDER
            });
            !v.is_empty()
        });
        self.inlay_hints
            .retain(|h| !h.label.contains(UNINIT_LOCAL_PLACEHOLDER));
        for h in &mut self.inlay_hints {
            if h.label.contains(VEC_MACRO_ELEM_PLACEHOLDER) {
                h.label = h.label.replace(VEC_MACRO_ELEM_PLACEHOLDER, "_");
            }
            if h.label.contains(NONE_ELEM_PLACEHOLDER) {
                h.label = h.label.replace(NONE_ELEM_PLACEHOLDER, "_");
            }
        }
    }

    pub(super) fn walk_fn_body_in_current_scope(&mut self, fn_node: u32) {
        let fn_sig_text = extract_fn_header_text(self.tree, self.src, fn_node);
        let parsed_sig = parse_fn_sig(&fn_sig_text);

        // Collect associated-type RHS aliases (`type Output = ...;`, `type Value = ...;`) from
        // the immediately enclosing `IMPL` block in the AST so `-> Poll<Self::Output>` /
        // `-> Result<Self::Value, E>` normalize directly even for macro-generated / local impls!
        let mut impl_assoc_map: FxHashMap<String, TypeExpr> = FxHashMap::default();
        let parent = self.tree.nodes[fn_node as usize].parent;
        if parent != u32::MAX
            && self.tree.nodes[parent as usize].kind == SyntaxKind::ASSOC_ITEM_LIST
        {
            for sib in self.tree.child_nodes(parent) {
                if self.tree.nodes[sib as usize].kind == SyntaxKind::TYPE_ALIAS
                    && let Some(nnode) = self.tree.find_child(sib, SyntaxKind::NAME)
                    && let Some(tid) = self.tree.first_ident_tok(nnode)
                {
                    let aname = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
                    let sig_txt = self.tree.node_text(self.src, sib);
                    if let Some(mut rhs) = crate::sig::parse_type_alias_target(sig_txt) {
                        if let Some(ref st) = self.param_env.self_ty {
                            rhs = rhs.substitute_self(st);
                        }
                        impl_assoc_map.insert(aname.to_owned(), rhs);
                    }
                }
            }
        }

        let expected_ret = parsed_sig.ret_ty.map(|t| {
            let mut sub = if let Some(ref st) = self.param_env.self_ty {
                t.substitute_self(st)
            } else {
                t
            };
            if !impl_assoc_map.is_empty() {
                sub = substitute_self_assoc_in_ty(&sub, &impl_assoc_map, 0);
            }
            self.expand_ret_result_aliases(sub, 0)
        });

        let prev_fn_ret = std::mem::replace(&mut self.fn_expected_ret, expected_ret.clone());
        if let Some(body) = self.tree.find_child(fn_node, SyntaxKind::BLOCK_EXPR) {
            self.infer_expr(body, expected_ret.as_ref());
        }
        self.drain_current_scope_retries();
        self.fn_expected_ret = prev_fn_ret;
    }

    /// Recursively expand 1-arg `Result<T>` / `io::Result<T>` / `fmt::Result` / `Option` aliases
    /// at the top level OR nested inside `Poll<...>` / `Option<...>` in expected return types.
    pub(super) fn expand_ret_result_aliases(&mut self, mut ty: TypeExpr, depth: u8) -> TypeExpr {
        if depth >= 3 {
            return ty;
        }
        let needs_alias_expand = ty.head_name().is_some_and(|h| {
            (h == "Result" && ty.args.len() < 2)
                || !matches!(
                    h,
                    "()" | "!"
                        | "bool"
                        | "char"
                        | "str"
                        | "i8"
                        | "i16"
                        | "i32"
                        | "i64"
                        | "i128"
                        | "isize"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "u128"
                        | "usize"
                        | "f32"
                        | "f64"
                        | "String"
                        | "Vec"
                        | "Option"
                        | "Result"
                        | "Poll"
                )
        });
        if needs_alias_expand {
            let expanded = self.session.expand_type_alias_in_scope(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                ty.clone(),
            );
            if matches!(expanded.head_name(), Some("Result" | "Option" | "Poll")) {
                ty = expanded;
            }
        }
        if matches!(ty.head_name(), Some("Poll" | "Option")) && !ty.args.is_empty() {
            let inner = self.expand_ret_result_aliases(ty.args[0].clone(), depth + 1);
            ty.args[0] = inner;
        }
        ty
    }

    pub(super) fn maybe_record_inlay_with_override(
        &mut self,
        byte_offset: u32,
        ty: &TypeExpr,
        sym_array_len: Option<&str>,
        display_override: Option<&str>,
    ) -> Option<usize> {
        if !self.collect_inlays {
            return None;
        }
        if let Some((min_b, max_b)) = self.active_range
            && (byte_offset < min_b || byte_offset > max_b)
        {
            return None;
        }
        if display_override.is_none() && ty.is_closure() {
            let all_unknown_params = ty.args.iter().all(|p| p.head_name() == Some("_"));
            let has_known_ret = ty
                .assoc_bindings
                .iter()
                .find(|(k, _)| k == "Output")
                .is_some_and(|(_, v)| v.head_name() != Some("_"));
            if all_unknown_params && !has_known_ret {
                return None;
            }
        }
        let disp = if let Some(ov) = display_override {
            ov.to_owned()
        } else {
            self.format_type_for_inlay_ctx(ty, sym_array_len, true)
        };
        let allow_unit = display_override == Some("()");
        if disp.is_empty() || disp == "_" || (disp == "()" && !allow_unit) {
            return None;
        }
        let target_type_head = inlay_type_path(ty);
        let idx = self.inlay_hints.len();
        self.inlay_hints.push(InlayHintInfo {
            byte_offset,
            label: format!(": {disp}"),
            kind: "type",
            padding_left: false,
            target_def: None,
            target_type_head,
            target_param: None,
        });
        Some(idx)
    }

    pub(super) fn has_sized_trait_in_world(&self) -> bool {
        if self.session.has_sysroot_core {
            return true;
        }
        if self
            .session
            .resolver
            .world()
            .lookup_exact_symbol("Sized")
            .iter()
            .any(|&(_, _, k)| k == DefKind::Trait)
        {
            return true;
        }
        if let Some(ov) = self.session.overlay {
            for of in ov.all_files() {
                if of
                    .defs
                    .iter()
                    .any(|d| d.kind == DefKind::Trait && d.name == "Sized")
                {
                    return true;
                }
            }
        }
        false
    }

    /// Format a `TypeExpr` for inlay/chaining hints with:
    /// - `FnParamEnv::assoc_bounds` collapse (`G::Assoc` -> `impl T2 + 'static`,
    ///   `L::Item` -> `impl ToString`, recursive `T::Assoc` -> `impl Baz<<<… as Foo>::Assoc as Bar>::Target> + Bar`)
    /// - `FnParamEnv::fn_assoc_trait` qualification (`T::Bar` -> `<T as Foo>::Bar`)
    /// - Selective iterator adapter shortening ONLY when `allow_shorten_iter == true`
    ///   (top-level hints and `Iterator::Item = ...`, never inside `SomeIter<Take<Repeat<i32>>>`).
    pub(super) fn format_type_for_inlay_ctx(
        &mut self,
        ty: &TypeExpr,
        sym_array_len: Option<&str>,
        allow_shorten_iter: bool,
    ) -> String {
        // 1. Associated-type bound collapse & `<T as Trait>::Assoc` qualification.
        if !ty.is_global && (ty.path.len() == 2 || ty.path.len() == 1) && ty.args.is_empty() {
            let (owner, assoc) = if ty.path.len() == 2 {
                (ty.path[0].as_str(), ty.path[1].as_str())
            } else {
                ("", ty.path[0].as_str())
            };
            let matched_bound: Option<(String, String)> = self
                .param_env
                .assoc_bounds
                .get(&(owner.to_owned(), assoc.to_owned()))
                .map(|b| (owner.to_owned(), b.clone()))
                .or_else(|| {
                    if owner.is_empty() || owner == "Self" {
                        self.param_env
                            .assoc_bounds
                            .get(&(String::new(), assoc.to_owned()))
                            .map(|b| (String::new(), b.clone()))
                            .or_else(|| {
                                // If all `(*, assoc)` bounds in `param_env` agree (e.g. `L::Item: ToString`,
                                // `R::Item: ToString`), use that unique bound!
                                let mut found: Option<(String, String)> = None;
                                for ((o, a), b) in &self.param_env.assoc_bounds {
                                    if a == assoc {
                                        if let Some((_, ref prev_b)) = found {
                                            if prev_b != b {
                                                return None;
                                            }
                                        } else {
                                            found = Some((o.clone(), b.clone()));
                                        }
                                    }
                                }
                                found
                            })
                    } else {
                        None
                    }
                });
            if let Some((b_owner, raw_bound)) = matched_bound {
                let mut formatted = raw_bound;
                // Cap self-referential recursive associated-type bounds (`regression_19007`):
                // `T::Assoc: Baz<<T::Assoc as Bar>::Target> + Bar` ->
                // `impl Baz<<<… as Foo>::Assoc as Bar>::Target> + Bar`.
                if !b_owner.is_empty() {
                    let needle = format!("{b_owner}::{assoc}");
                    if formatted.contains(&needle) {
                        let tname = self
                            .param_env
                            .fn_assoc_trait
                            .get(&(b_owner.clone(), assoc.to_owned()))
                            .cloned()
                            .unwrap_or_else(|| "…".to_owned());
                        let replacement = format!("<… as {tname}>::{assoc}");
                        formatted = formatted.replace(&needle, &replacement);
                    }
                }
                return format!("impl {formatted}");
            }
            if ty.path.len() == 2
                && let Some(tname) = self
                    .param_env
                    .fn_assoc_trait
                    .get(&(owner.to_owned(), assoc.to_owned()))
            {
                return format!("<{owner} as {tname}>::{assoc}");
            }
        }

        // 2. Fixed-size array display (`[T; N]`).
        if ty.is_array && ty.is_slice() {
            let mut prefix = String::new();
            if ty.is_ref {
                prefix.push('&');
                if ty.is_mut_ref {
                    prefix.push_str("mut ");
                }
            }
            let inner = ty
                .args
                .first()
                .map(|a| self.format_type_for_inlay_ctx(a, None, false))
                .unwrap_or_else(|| "_".to_owned());
            if let Some(n) = ty.array_len {
                return format!("{prefix}[{inner}; {n}]");
            }
            if let Some(lbl) = sym_array_len {
                return format!("{prefix}[{inner}; {lbl}]");
            }
        }

        // 3. `impl Iterator<Item = ...>`: recursively shorten `Item` when `allow_shorten_iter`.
        if ty.is_impl_trait
            && ty.head_name() == Some("Iterator")
            && let Some((_, item)) = ty.assoc_bindings.iter().find(|(k, _)| k == "Item")
        {
            let item_disp = self.format_type_for_inlay_ctx(item, None, allow_shorten_iter);
            return format!("impl Iterator<Item = {item_disp}>");
        }

        // 4. Concrete iterator adapter shortening (ONLY when `allow_shorten_iter == true`!).
        // Matches rust-analyzer's `hint_iterator`: strips `&mut` (since `&mut I: Iterator`) and
        // shortens both `core::iter` adapters and custom adapter ADTs whose generic parameters
        // carry an `Iterator` bound (e.g. `struct MergeBy<I: Iterator, ...>`).
        if allow_shorten_iter
            && (!ty.is_ref || ty.is_mut_ref)
            && !ty.is_raw_ptr
            && !ty.is_impl_trait
            && !ty.is_dyn_trait
            && !ty.is_tuple()
            && !ty.is_slice()
            && !ty.args.is_empty()
            && let Some(head) = ty.head_name()
            && (is_std_iter_adapter_head(head) || self.is_custom_iter_adapter(ty))
            && let Some(item_ty) = self.resolve_iterator_item(ty)
        {
            let item_disp = self.format_type_for_inlay_ctx(&item_ty, None, true);
            if !item_disp.is_empty() && item_disp != "_" {
                return format!("impl Iterator<Item = {item_disp}>");
            }
        }

        // 5. Generic ADT formatting: disable iterator shortening inside non-adapter type args
        //    (e.g. `SomeIter<Take<Repeat<i32>>>` preserves concrete `Take<Repeat<i32>>`!).
        if !ty.is_closure()
            && !ty.is_fn_ptr()
            && !ty.is_tuple()
            && !ty.is_slice()
            && !ty.args.is_empty()
        {
            let mut prefix = format_wrapper_prefix(ty);
            if ty.is_impl_trait {
                prefix.push_str("impl ");
            } else if ty.is_dyn_trait {
                prefix.push_str("dyn ");
            }
            let head = ty.head_name().unwrap_or("");
            let args: Vec<String> = ty
                .args
                .iter()
                .map(|a| self.format_type_for_inlay_ctx(a, None, false))
                .collect();
            return format!("{prefix}{head}<{}>", args.join(", "));
        }

        format_type_with_wrappers(ty)
    }

    /// Matches rust-analyzer's `hint_iterator`: returns the index of the first generic type
    /// parameter bounded by `Iterator` on a custom adapter ADT that also implements `Iterator`.
    pub(super) fn custom_iter_adapter_param_index(&mut self, ty: &TypeExpr) -> Option<usize> {
        let unref = unref_ty(ty);
        let (_, adt_gid) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &unref,
        )?;
        let info = self
            .session
            .resolver
            .def_info(adt_gid, self.session.overlay)?;
        if !matches!(info.kind, DefKind::Struct | DefKind::Enum) {
            return None;
        }
        let (gens, _) = parse_adt_generics_and_tuple_fields(&info.signature);
        let param_idx = gens.type_params.iter().position(|tp| {
            tp.bounds.iter().any(|b| b.head_name() == Some("Iterator"))
                || gens.where_preds.iter().any(|wp| {
                    !wp.bounded_ty.is_global
                        && wp.bounded_ty.path.len() == 1
                        && wp.bounded_ty.path[0] == tp.name
                        && wp.bounds.iter().any(|b| b.head_name() == Some("Iterator"))
                })
        })?;
        // Confirm the ADT actually implements `Iterator` (not merely holding an `I: Iterator` field).
        let adt_name = crate::sig::strip_raw_ident(&info.name);
        let iter_key = rsym_store::hash64_str("Iterator");
        let self_fp = rsym_store::hash64_str(adt_name);
        let has_world_impl = self
            .session
            .resolver
            .world()
            .impls_for_self_ty(self_fp)
            .iter()
            .any(|imp| imp.trait_key == iter_key);
        let has_overlay_impl = !has_world_impl
            && self.session.overlay.is_some_and(|ov| {
                ov.all_files().any(|of| {
                    of.impls.iter().any(|imp| {
                        !imp.is_inherent
                            && imp.self_type_head == adt_name
                            && imp
                                .trait_path
                                .as_deref()
                                .and_then(|p| p.last().map(String::as_str))
                                == Some("Iterator")
                    })
                })
            });
        (has_world_impl || has_overlay_impl).then_some(param_idx)
    }

    #[inline]
    pub(super) fn is_custom_iter_adapter(&mut self, ty: &TypeExpr) -> bool {
        self.custom_iter_adapter_param_index(ty).is_some()
    }

    /// Recursively bind a Rust pattern (`x`, `(a, b)`, `Foo { a, b: c }`, `Some(v)`, `[h, ..]`, `&x`)
    /// against `ty`, recording local types and optional inlay hints!
    pub(super) fn bind_pattern(&mut self, pat_node: u32, ty: &TypeExpr, emit_inlay: bool) {
        self.bind_pattern_with_unresolved(pat_node, ty, emit_inlay, &[], None, false);
    }

    pub(super) fn bind_pattern_with_unresolved(
        &mut self,
        pat_node: u32,
        ty: &TypeExpr,
        emit_inlay: bool,
        unresolved: &[String],
        init_expr_nid: Option<u32>,
        track_forward: bool,
    ) {
        let kind = self.tree.nodes[pat_node as usize].kind;
        match kind {
            SyntaxKind::IDENT_PAT => {
                let mut is_ref_pat = false;
                let mut is_mut_pat = false;
                for c in &self.tree.nodes[pat_node as usize].children {
                    if let Child::Tok(tid) = *c {
                        match self.tree.tokens[tid as usize].kind {
                            SyntaxKind::REF_KW => is_ref_pat = true,
                            SyntaxKind::MUT_KW => is_mut_pat = true,
                            _ => {}
                        }
                    }
                }
                let mut bound_ty = ty.clone();
                if is_ref_pat {
                    bound_ty.is_ref = true;
                    bound_ty.is_mut_ref = is_mut_pat;
                    bound_ty.outer_wrapper = if is_mut_pat {
                        crate::sig::OuterWrapper::MutableRef
                    } else {
                        crate::sig::OuterWrapper::SharedRef
                    };
                }
                if let Some(name_node) = self.tree.find_child(pat_node, SyntaxKind::NAME)
                    && let Some(tid) = self.tree.first_ident_tok(name_node)
                {
                    let name = self.tree.tok_text(self.src, tid).to_owned();
                    let has_binding_kw =
                        self.tree.nodes[pat_node as usize].children.iter().any(|c| {
                            matches!(
                                *c,
                                Child::Tok(t)
                                    if matches!(
                                        self.tree.tokens[t as usize].kind,
                                        SyntaxKind::MUT_KW | SyntaxKind::REF_KW
                                    )
                            )
                        });
                    // In `match` arms, bare uppercase identifiers without `mut`/`ref` (e.g. `None`,
                    // `MAX_SIZE`) are unit enum variants or constants, NOT local bindings!
                    let looks_like_variant_or_const =
                        !has_binding_kw && name.starts_with(|c: char| c.is_ascii_uppercase());
                    if !looks_like_variant_or_const {
                        let filtered_unres: Vec<String> = unresolved
                            .iter()
                            .filter(|p| {
                                !self.param_env.type_params.contains_key(p.as_str())
                                    && type_expr_mentions_param(&bound_ty, p)
                            })
                            .cloned()
                            .collect();
                        let sym_len = init_expr_nid
                            .and_then(|inid| self.array_len_labels.get(&inid).cloned());
                        let decl_start = self.tree.tokens[tid as usize].byte_start;
                        if let Some(ref sl) = sym_len {
                            self.decl_array_len_labels.insert(decl_start, sl.clone());
                        }
                        let disp_ov = init_expr_nid
                            .and_then(|inid| self.expr_display_overrides.get(&inid).cloned());
                        if let Some(ref ov) = disp_ov {
                            self.decl_display_overrides.insert(decl_start, ov.clone());
                        }
                        if let Some(inid) = init_expr_nid
                            && let Some(fitem) = self.expr_fn_items.get(&inid).cloned()
                        {
                            self.local_fn_items
                                .insert(name.clone(), (decl_start, fitem));
                        }
                        let hint_idx = if emit_inlay && name != "_" {
                            let end_off = self.tree.tokens[tid as usize].byte_end;
                            self.maybe_record_inlay_with_override(
                                end_off,
                                &bound_ty,
                                sym_len.as_deref(),
                                disp_ov.as_deref(),
                            )
                        } else {
                            None
                        };
                        let should_track = track_forward
                            && (self.collect_inlays
                                || self.cursor_tok_opt.is_some_and(|(ctid, _)| ctid == tid));
                        self.bind_var_with_unresolved(
                            &name,
                            bound_ty,
                            Some(tid),
                            filtered_unres,
                            hint_idx,
                            init_expr_nid,
                            should_track,
                        );
                    }
                }
                // `x @ SubPat`: propagate `emit_inlay` so nested bindings after `@` (e.g.
                // `let ref foo @ bar @ ref mut baz = 0;` and `let foo @ (bar, baz) = (3, 3);`)
                // receive type inlay hints!
                for c in self.tree.child_nodes(pat_node) {
                    if self.tree.nodes[c as usize].kind != SyntaxKind::NAME {
                        self.bind_pattern_with_unresolved(
                            c,
                            ty,
                            emit_inlay,
                            unresolved,
                            init_expr_nid,
                            track_forward,
                        );
                    }
                }
            }
            SyntaxKind::WILDCARD_PAT => {
                // Cursor-only hover on `_` pattern (`let _ = 0;`, `let (_,) = (0,);`).
                // Never adds `_` to lexical scopes and never runs during `rsym stats`.
                if let Some((ctid, _)) = self.cursor_tok_opt {
                    let tok = self.tree.tokens[ctid as usize];
                    let n = &self.tree.nodes[pat_node as usize];
                    if tok.kind == SyntaxKind::UNDERSCORE
                        && tok.byte_start >= n.byte_start
                        && tok.byte_end <= n.byte_end
                    {
                        self.tok_locals.insert(
                            ctid,
                            (
                                "_".to_owned(),
                                ty.clone(),
                                tok.byte_start,
                                tok.byte_end.saturating_sub(tok.byte_start),
                            ),
                        );
                    }
                }
            }
            SyntaxKind::LITERAL_PAT | SyntaxKind::RANGE_PAT => {
                // Type literal sub-expressions inside patterns (`Some(false) =>`, `0 =>`, `'?' =>`, `1..=5 =>`)
                // so `expr_types` covers pattern literals honestly!
                self.infer_pattern_literals(pat_node);
            }
            SyntaxKind::REF_PAT => {
                let mut inner_ty = ty.clone();
                inner_ty.is_ref = false;
                inner_ty.is_mut_ref = false;
                for c in self.tree.child_nodes(pat_node) {
                    self.bind_pattern_with_unresolved(
                        c,
                        &inner_ty,
                        emit_inlay,
                        unresolved,
                        init_expr_nid,
                        track_forward,
                    );
                }
            }
            SyntaxKind::PAREN_PAT | SyntaxKind::BOX_PAT | SyntaxKind::OR_PAT => {
                let inner_ty = if kind == SyntaxKind::BOX_PAT {
                    ty.peel_smart_ptr().clone()
                } else {
                    ty.clone()
                };
                for c in self.tree.child_nodes(pat_node) {
                    self.bind_pattern_with_unresolved(
                        c,
                        &inner_ty,
                        emit_inlay,
                        unresolved,
                        init_expr_nid,
                        track_forward,
                    );
                }
            }
            SyntaxKind::TUPLE_PAT => {
                let mut unref = unref_ty(ty);
                if !unref.is_tuple() && !unref.path.is_empty() {
                    unref = self.session.expand_type_alias_in_scope(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        unref,
                    );
                }
                let elems = if unref.is_tuple() {
                    &unref.args
                } else {
                    &[][..]
                };
                for (i, c) in self.tree.child_nodes(pat_node).enumerate() {
                    if let Some(et) = elems.get(i) {
                        let mut bound_et = et.clone();
                        if ty.is_ref {
                            bound_et.is_ref = true;
                            bound_et.is_mut_ref = ty.is_mut_ref;
                        }
                        self.bind_pattern_with_unresolved(
                            c,
                            &bound_et,
                            emit_inlay,
                            unresolved,
                            init_expr_nid,
                            track_forward,
                        );
                    }
                }
            }
            SyntaxKind::SLICE_PAT => {
                let unref = unref_ty(ty);
                let elem_ty = if unref.is_slice() || unref.head_name() == Some("Vec") {
                    unref.args.first().cloned()
                } else {
                    None
                };
                let slice_kids: Vec<u32> = self.tree.child_nodes(pat_node).collect();
                let non_rest_count = slice_kids
                    .iter()
                    .filter(|&&c| {
                        let ck = self.tree.nodes[c as usize].kind;
                        ck != SyntaxKind::REST_PAT
                            && !(ck == SyntaxKind::IDENT_PAT
                                && self.tree.find_child(c, SyntaxKind::REST_PAT).is_some())
                    })
                    .count() as u64;
                for c in slice_kids {
                    let ck = self.tree.nodes[c as usize].kind;
                    if ck == SyntaxKind::REST_PAT {
                        continue;
                    }
                    // `let [x @ ..] = [0];` / `let [first, rest @ ..] = arr;`:
                    // `IDENT_PAT` containing `REST_PAT` binds the sub-slice / remaining array!
                    if ck == SyntaxKind::IDENT_PAT
                        && self.tree.find_child(c, SyntaxKind::REST_PAT).is_some()
                    {
                        let mut sub_ty = ty.clone();
                        if sub_ty.is_array
                            && let Some(len) = sub_ty.array_len
                        {
                            sub_ty.array_len = Some(len.saturating_sub(non_rest_count));
                        }
                        self.bind_pattern_with_unresolved(
                            c,
                            &sub_ty,
                            emit_inlay,
                            unresolved,
                            init_expr_nid,
                            track_forward,
                        );
                    } else if let Some(ref et) = elem_ty {
                        self.bind_pattern_with_unresolved(
                            c,
                            et,
                            emit_inlay,
                            unresolved,
                            init_expr_nid,
                            track_forward,
                        );
                    }
                }
            }
            SyntaxKind::RECORD_PAT => {
                // `Foo { a, b: renamed, .. }` -> resolve `Foo` (from `ty` or pattern path) & substitute generics!
                let mut struct_ty = unref_ty(ty);
                let mut subst = self.build_adt_generic_subst(&struct_ty);
                let pat_parsed = self
                    .tree
                    .find_child(pat_node, SyntaxKind::PATH)
                    .and_then(|pn| parse_type_expr(self.tree.node_text(self.src, pn)));
                let pat_head_opt = pat_parsed
                    .as_ref()
                    .and_then(TypeExpr::head_name)
                    .map(str::to_owned);
                // Check function-local / `pin_project!` synthetic structs & enums first
                // (e.g. `match self.project() { MaybeDoneProj::Future { future } => ... }`)!
                if let Some(ladt) = (!struct_ty.is_global && struct_ty.path.len() == 1)
                    .then(|| self.lookup_local_adt(&struct_ty.path[0]))
                    .flatten()
                {
                    let mut lsubst = FxHashMap::default();
                    for (gp, arg) in ladt.type_params.iter().zip(struct_ty.args.iter()) {
                        lsubst.insert(gp.clone(), arg.clone());
                    }
                    let fields_slice: Option<&[(String, TypeExpr)]> = if ladt.is_enum {
                        pat_head_opt.as_deref().and_then(|vname| {
                            ladt.variants
                                .iter()
                                .find(|(vn, _, _)| vn == vname)
                                .map(|(_, _, nf)| nf.as_slice())
                        })
                    } else {
                        Some(ladt.named_fields.as_slice())
                    };
                    if let Some(fields) = fields_slice
                        && let Some(fl) = self
                            .tree
                            .find_child(pat_node, SyntaxKind::RECORD_PAT_FIELD_LIST)
                    {
                        for f in self.tree.child_nodes(fl) {
                            if self.tree.nodes[f as usize].kind != SyntaxKind::RECORD_PAT_FIELD {
                                continue;
                            }
                            let explicit_name = self
                                .tree
                                .find_child(f, SyntaxKind::NAME_REF)
                                .and_then(|nr| self.tree.first_ident_tok(nr))
                                .map(|tid| self.tree.tok_text(self.src, tid).to_owned());
                            let sub_pat = self.tree.child_nodes(f).find(|&c| {
                                !matches!(
                                    self.tree.nodes[c as usize].kind,
                                    SyntaxKind::NAME_REF | SyntaxKind::ATTR
                                )
                            });
                            let Some(sp) = sub_pat else {
                                continue;
                            };
                            let field_name = explicit_name.or_else(|| {
                                if self.tree.nodes[sp as usize].kind == SyntaxKind::IDENT_PAT {
                                    self.tree
                                        .find_child(sp, SyntaxKind::NAME)
                                        .and_then(|n| self.tree.first_ident_tok(n))
                                        .map(|tid| self.tree.tok_text(self.src, tid).to_owned())
                                } else {
                                    None
                                }
                            });
                            if let Some(fname) = field_name
                                && let Some((_, raw_fty)) =
                                    fields.iter().find(|(fnm, _)| fnm == &fname)
                            {
                                let mut fty = raw_fty.substitute_params(&lsubst);
                                if ty.is_ref {
                                    fty.is_ref = true;
                                    fty.is_mut_ref = ty.is_mut_ref;
                                }
                                self.bind_pattern(sp, &fty, emit_inlay);
                            }
                        }
                        return;
                    }
                }
                // Prefer scrutinee enum variant for single-segment patterns (`use MyEnum::*; match x { Var { a } => ... }`)
                // so an unrelated struct with the same name never shadows the enum variant!
                let scrutinee_variant_def = if pat_parsed
                    .as_ref()
                    .is_some_and(|pt| !pt.is_global && pt.path.len() == 1)
                    && let Some(ref phead) = pat_head_opt
                    && Some(phead.as_str()) != struct_ty.head_name()
                {
                    self.find_enum_variant_on_type(&struct_ty, phead)
                } else {
                    None
                };
                // Otherwise check pattern path (handles `MyEnum::StructVariant { x }` & qualified paths)!
                let pat_path_def = scrutinee_variant_def.or_else(|| {
                    pat_parsed.as_ref().and_then(|pt| {
                        self.session
                            .resolve_type_cached(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                pt,
                            )
                            .map(|(raw, _)| raw)
                    })
                });
                let adt_def = pat_path_def.or_else(|| {
                    self.session
                        .resolve_type_cached(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            self.enclosing_item,
                            &struct_ty,
                        )
                        .map(|(raw, _)| raw)
                });
                if let Some(ad) = adt_def {
                    if subst.is_empty() && !struct_ty.args.is_empty() {
                        subst = self.build_adt_generic_subst(&struct_ty);
                    }
                    struct_ty.is_ref = ty.is_ref;
                    if let Some(fl) = self
                        .tree
                        .find_child(pat_node, SyntaxKind::RECORD_PAT_FIELD_LIST)
                    {
                        let mut bound_field_names: FxHashSet<String> = FxHashSet::default();
                        let mut rest_pat_nid: Option<u32> = None;
                        for f in self.tree.child_nodes(fl) {
                            let fk = self.tree.nodes[f as usize].kind;
                            if fk == SyntaxKind::REST_PAT {
                                rest_pat_nid = Some(f);
                                continue;
                            }
                            if fk != SyntaxKind::RECORD_PAT_FIELD {
                                continue;
                            }
                            let explicit_name_tok = self
                                .tree
                                .find_child(f, SyntaxKind::NAME_REF)
                                .and_then(|nr| {
                                    self.tree.first_ident_tok(nr).or_else(|| {
                                        self.tree.nodes[nr as usize].children.iter().find_map(
                                            |ch| match *ch {
                                                Child::Tok(t)
                                                    if self.tree.tokens[t as usize].kind
                                                        == SyntaxKind::INT_NUMBER =>
                                                {
                                                    Some(t)
                                                }
                                                _ => None,
                                            },
                                        )
                                    })
                                });
                            let explicit_name = explicit_name_tok
                                .map(|tid| self.tree.tok_text(self.src, tid).to_owned());
                            if let Some(ntid) = explicit_name_tok
                                && self.tree.tokens[ntid as usize].kind == SyntaxKind::INT_NUMBER
                                && let Ok(fidx) =
                                    self.tree.tok_text(self.src, ntid).parse::<usize>()
                                && let Some(info) =
                                    self.session.resolver.def_info(ad, self.session.overlay)
                            {
                                let (_, tfields) =
                                    parse_adt_generics_and_tuple_fields(&info.signature);
                                if let Some(fty) = tfields.get(fidx) {
                                    let inst = fty.substitute_params(&subst);
                                    let is_pub = tuple_field_is_pub_in_sig(&info.signature, fidx);
                                    let tok_start = self.tree.tokens[ntid as usize].byte_start;
                                    self.tuple_field_hits
                                        .insert(tok_start, (Some(ad), fidx, is_pub, inst));
                                }
                            }
                            let sub_pat = self.tree.child_nodes(f).find(|&c| {
                                !matches!(
                                    self.tree.nodes[c as usize].kind,
                                    SyntaxKind::NAME_REF | SyntaxKind::ATTR
                                )
                            });
                            let Some(sp) = sub_pat else {
                                continue;
                            };
                            let field_name = explicit_name.or_else(|| {
                                if self.tree.nodes[sp as usize].kind == SyntaxKind::IDENT_PAT {
                                    self.tree
                                        .find_child(sp, SyntaxKind::NAME)
                                        .and_then(|n| self.tree.first_ident_tok(n))
                                        .map(|tid| self.tree.tok_text(self.src, tid).to_owned())
                                } else {
                                    None
                                }
                            });
                            if let Some(fname) = field_name {
                                bound_field_names.insert(fname.clone());
                                if let Some(mut fty) =
                                    self.resolve_field_type_on_def(ad, &fname, &subst)
                                {
                                    if !subst.is_empty() && fty.path.len() == 2 && !fty.is_global {
                                        let owner_def = self
                                            .session
                                            .resolver
                                            .def_info(ad, self.session.overlay)
                                            .and_then(|i| {
                                                if i.kind == DefKind::Variant {
                                                    i.parent_def
                                                } else {
                                                    Some(ad)
                                                }
                                            })
                                            .unwrap_or(ad);
                                        let owner_gen = self
                                            .session
                                            .resolver
                                            .def_info(owner_def, self.session.overlay)
                                            .map(|oi| {
                                                (
                                                    parse_adt_generics_and_tuple_fields(
                                                        &oi.signature,
                                                    )
                                                    .0,
                                                    owner_def.crate_id,
                                                    oi.owner_mod,
                                                )
                                            });
                                        fty = self.normalize_assoc_projections_with_bounds(
                                            &fty,
                                            Some(owner_def),
                                            None,
                                            Some(&struct_ty),
                                            &subst,
                                            owner_gen.as_ref().map(|(pg, c, m)| (pg, *c, *m)),
                                            0,
                                        );
                                    }
                                    if ty.is_ref {
                                        fty.is_ref = true;
                                        fty.is_mut_ref = ty.is_mut_ref;
                                    }
                                    self.bind_pattern(sp, &fty, emit_inlay);
                                }
                            }
                        }
                        // Cursor-only hover on `..` rest pattern in `let Struct { a, c, .. } = ...`
                        // (`hover_rest_pat`): list remaining omitted fields & instantiated types!
                        if let Some(rp) = rest_pat_nid
                            && let Some((ctid, _)) = self.cursor_tok_opt
                        {
                            let ctok = self.tree.tokens[ctid as usize];
                            let rn = &self.tree.nodes[rp as usize];
                            if ctok.kind == SyntaxKind::DOT2
                                && ctok.byte_start >= rn.byte_start
                                && ctok.byte_end <= rn.byte_end
                            {
                                let mut omitted = Vec::new();
                                for child in
                                    self.session.resolver.def_children(ad, self.session.overlay)
                                {
                                    if let Some(fi) =
                                        self.session.resolver.def_info(child, self.session.overlay)
                                        && fi.kind == DefKind::Field
                                    {
                                        let fnm = crate::sig::strip_raw_ident(&fi.name);
                                        if !fnm.is_empty()
                                            && !bound_field_names.contains(fnm)
                                            && let Some(fty) = parse_field_type(&fi.signature)
                                        {
                                            let inst = fty.substitute_params(&subst);
                                            omitted
                                                .push(format!("{fnm}: {}", inst.display_string()));
                                        }
                                    }
                                }
                                let disp = if omitted.is_empty() {
                                    "..".to_owned()
                                } else {
                                    format!(".., {}", omitted.join(", "))
                                };
                                self.tok_locals.insert(
                                    ctid,
                                    (
                                        "..".to_owned(),
                                        TypeExpr::simple(disp),
                                        ctok.byte_start,
                                        ctok.byte_end.saturating_sub(ctok.byte_start),
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            SyntaxKind::TUPLE_STRUCT_PAT => {
                let mut unref = unref_ty(ty);
                let pat_head = self
                    .tree
                    .find_child(pat_node, SyntaxKind::PATH)
                    .map(|pn| {
                        let txt = self.tree.node_text(self.src, pn);
                        txt.rsplit("::").next().unwrap_or(txt).trim().to_owned()
                    })
                    .unwrap_or_default();
                if matches!(pat_head.as_str(), "Some" | "Ok" | "Err" | "Ready")
                    && (!matches!(unref.head_name(), Some("Option" | "Result" | "Poll"))
                        || (unref.head_name() == Some("Result") && unref.args.len() < 2))
                {
                    unref = self.session.expand_type_alias_in_scope(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        unref,
                    );
                }

                let sub_pats: Vec<u32> = self
                    .tree
                    .child_nodes(pat_node)
                    .filter(|&c| self.tree.nodes[c as usize].kind != SyntaxKind::PATH)
                    .collect();

                // Fast built-in enum variants: `Some(x)`, `Ok(v)`, `Err(e)`, `Poll::Ready(v)`, `Cow::Borrowed(b)`, `Cow::Owned(o)`.
                match pat_head.as_str() {
                    "Ready" if unref.head_name() == Some("Poll") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.first()) {
                            let mut t = inner.clone();
                            if ty.is_ref {
                                t.is_ref = true;
                                t.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    "Some" if unref.head_name() == Some("Option") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.first()) {
                            let mut t = inner.clone();
                            if ty.is_ref {
                                t.is_ref = true;
                                t.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    "Ok" if unref.head_name() == Some("Result") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.first()) {
                            let mut t = inner.clone();
                            if ty.is_ref {
                                t.is_ref = true;
                                t.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    "Err" if unref.head_name() == Some("Result") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.get(1)) {
                            let mut t = inner.clone();
                            if ty.is_ref {
                                t.is_ref = true;
                                t.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    "Borrowed" if unref.head_name() == Some("Cow") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.first()) {
                            let mut t = inner.clone();
                            t.is_ref = true;
                            t.is_mut_ref = false;
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    "Owned" if unref.head_name() == Some("Cow") => {
                        if let (Some(&sp), Some(inner)) = (sub_pats.first(), unref.args.first()) {
                            let mut t =
                                builtin_to_owned_type(inner).unwrap_or_else(|| inner.clone());
                            if ty.is_ref {
                                t.is_ref = true;
                                t.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &t,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                            return;
                        }
                    }
                    _ => {}
                }

                // Check function-local / `pin_project!` tuple structs & enum variants first!
                if !unref.is_global
                    && unref.path.len() == 1
                    && let Some(ladt) = self.lookup_local_adt(&unref.path[0])
                {
                    let mut lsubst = FxHashMap::default();
                    for (gp, arg) in ladt.type_params.iter().zip(unref.args.iter()) {
                        lsubst.insert(gp.clone(), arg.clone());
                    }
                    let tfields: Option<&[TypeExpr]> = if ladt.is_enum {
                        ladt.variants
                            .iter()
                            .find(|(vn, _, _)| vn == &pat_head)
                            .map(|(_, tf, _)| tf.as_slice())
                    } else {
                        Some(ladt.tuple_fields.as_slice())
                    };
                    if let Some(tf) = tfields
                        && !tf.is_empty()
                    {
                        for (&sp, fty) in sub_pats.iter().zip(tf.iter()) {
                            let mut concrete_fty = fty.substitute_params(&lsubst);
                            if ty.is_ref {
                                concrete_fty.is_ref = true;
                                concrete_fty.is_mut_ref = ty.is_mut_ref;
                            }
                            self.bind_pattern_with_unresolved(
                                sp,
                                &concrete_fty,
                                emit_inlay,
                                unresolved,
                                init_expr_nid,
                                track_forward,
                            );
                        }
                        return;
                    }
                }

                // General tuple struct or tuple enum variant: parse tuple field types & substitute generics!
                let subst = self.build_adt_generic_subst(&unref);
                let pat_parsed = self
                    .tree
                    .find_child(pat_node, SyntaxKind::PATH)
                    .and_then(|pn| parse_type_expr(self.tree.node_text(self.src, pn)));
                // When scrutinee is an enum and pattern is single-segment (`use Strategy::*; Regex(ref s)`),
                // check enum variants on the scrutinee FIRST so unrelated structs (like `regex::Regex`)
                // cannot shadow the variant!
                let enum_var_first = if pat_parsed
                    .as_ref()
                    .is_some_and(|pt| !pt.is_global && pt.path.len() == 1)
                    && !pat_head.is_empty()
                {
                    self.find_enum_variant_on_type(&unref, &pat_head)
                } else {
                    None
                };
                let resolved_def = enum_var_first
                    .or_else(|| {
                        pat_parsed.as_ref().and_then(|pt| {
                            self.session
                                .resolve_type_cached(
                                    self.crate_id,
                                    self.from_mod,
                                    &self.inline_path,
                                    self.enclosing_item,
                                    pt,
                                )
                                .map(|(def_id, _)| def_id)
                                .filter(|&d| {
                                    matches!(
                                        self.session.resolver.def_kind(d, self.session.overlay),
                                        Some(DefKind::Variant | DefKind::Struct)
                                    )
                                })
                        })
                    })
                    .or_else(|| {
                        if !pat_head.is_empty() {
                            self.find_enum_variant_on_type(&unref, &pat_head)
                        } else {
                            None
                        }
                    });
                if let Some(def_id) = resolved_def
                    && let Some(info) = self.session.resolver.def_info(def_id, self.session.overlay)
                {
                    let tuple_fields = extract_tuple_fields_from_sig(&info.signature);
                    let mut owner_gen_cache: Option<
                        Option<(crate::sig::ParsedGenerics, u16, u32, GlobalDefId)>,
                    > = None;
                    for (&sp, fty) in sub_pats.iter().zip(tuple_fields.iter()) {
                        let mut stamped = fty.clone();
                        if (def_id.crate_id, info.owner_mod) != (self.crate_id, self.from_mod) {
                            stamped.stamp_origin_with(def_id.crate_id, info.owner_mod, &|n| {
                                subst.contains_key(n)
                            });
                        }
                        if !subst.is_empty()
                            && stamped.path.len() == 2
                            && !stamped.is_global
                            && subst.contains_key(&stamped.path[0])
                        {
                            let og = owner_gen_cache.get_or_insert_with(|| {
                                let owner_def = if info.kind == DefKind::Variant {
                                    info.parent_def.unwrap_or(def_id)
                                } else {
                                    def_id
                                };
                                let oi = self
                                    .session
                                    .resolver
                                    .def_info(owner_def, self.session.overlay)?;
                                Some((
                                    parse_adt_generics_and_tuple_fields(&oi.signature).0,
                                    owner_def.crate_id,
                                    oi.owner_mod,
                                    owner_def,
                                ))
                            });
                            stamped = self.normalize_assoc_projections_with_bounds(
                                &stamped,
                                og.as_ref().map(|t| t.3),
                                None,
                                Some(&unref),
                                &subst,
                                og.as_ref().map(|(pg, c, m, _)| (pg, *c, *m)),
                                0,
                            );
                        }
                        let mut concrete_fty = stamped.substitute_params(&subst);
                        if ty.is_ref {
                            concrete_fty.is_ref = true;
                            concrete_fty.is_mut_ref = ty.is_mut_ref;
                        }
                        self.bind_pattern_with_unresolved(
                            sp,
                            &concrete_fty,
                            emit_inlay,
                            unresolved,
                            init_expr_nid,
                            track_forward,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    /// Bind sub-patterns of concrete non-generic tuple-struct / enum-variant / record patterns
    /// (e.g. `ast::Pat::TuplePat(pat)`, `ast::TypeAlias(it)`, `Foo { bar }`) even when the
    /// scrutinee expression's type could not be inferred (`scrutinee_ty == None`).
    /// Never binds fields whose types mention any generic parameter of the owning ADT.
    pub(super) fn bind_pattern_without_scrutinee(&mut self, pat_node: u32, emit_inlay: bool) {
        let kind = self.tree.nodes[pat_node as usize].kind;
        match kind {
            SyntaxKind::PAREN_PAT | SyntaxKind::OR_PAT | SyntaxKind::REF_PAT => {
                for c in self.tree.child_nodes(pat_node) {
                    self.bind_pattern_without_scrutinee(c, emit_inlay);
                }
            }
            SyntaxKind::TUPLE_STRUCT_PAT => {
                let Some(path_nid) = self.tree.find_child(pat_node, SyntaxKind::PATH) else {
                    return;
                };
                let Some(pat_parsed) = parse_type_expr(self.tree.node_text(self.src, path_nid))
                else {
                    return;
                };
                let pat_head = pat_parsed.head_name().unwrap_or("");
                if matches!(
                    pat_head,
                    "" | "Some" | "Ok" | "Err" | "Ready" | "Borrowed" | "Owned"
                ) {
                    return;
                }
                let Some((def_id, info, owner_params)) =
                    self.resolve_pat_adt_owner_params(&pat_parsed)
                else {
                    return;
                };
                let tuple_fields = extract_tuple_fields_from_sig(&info.signature);
                let sub_pats: Vec<u32> = self
                    .tree
                    .child_nodes(pat_node)
                    .filter(|&c| self.tree.nodes[c as usize].kind != SyntaxKind::PATH)
                    .collect();
                for (&sp, fty) in sub_pats.iter().zip(tuple_fields.iter()) {
                    if owner_params
                        .iter()
                        .any(|gp| type_expr_mentions_param(fty, gp))
                    {
                        continue;
                    }
                    let mut stamped = fty.clone();
                    if (def_id.crate_id, info.owner_mod) != (self.crate_id, self.from_mod) {
                        stamped.stamp_origin_with(def_id.crate_id, info.owner_mod, &|_| false);
                    }
                    self.bind_pattern(sp, &stamped, emit_inlay);
                }
            }
            SyntaxKind::RECORD_PAT => {
                let Some(path_nid) = self.tree.find_child(pat_node, SyntaxKind::PATH) else {
                    return;
                };
                let Some(pat_parsed) = parse_type_expr(self.tree.node_text(self.src, path_nid))
                else {
                    return;
                };
                let Some((def_id, _info, owner_params)) =
                    self.resolve_pat_adt_owner_params(&pat_parsed)
                else {
                    return;
                };
                let empty_subst = FxHashMap::default();
                if let Some(fl) = self
                    .tree
                    .find_child(pat_node, SyntaxKind::RECORD_PAT_FIELD_LIST)
                {
                    for f in self.tree.child_nodes(fl) {
                        if self.tree.nodes[f as usize].kind != SyntaxKind::RECORD_PAT_FIELD {
                            continue;
                        }
                        let explicit_name = self
                            .tree
                            .find_child(f, SyntaxKind::NAME_REF)
                            .and_then(|nr| self.tree.first_ident_tok(nr))
                            .map(|tid| self.tree.tok_text(self.src, tid).to_owned());
                        let Some(sp) = self.tree.child_nodes(f).find(|&c| {
                            !matches!(
                                self.tree.nodes[c as usize].kind,
                                SyntaxKind::NAME_REF | SyntaxKind::ATTR
                            )
                        }) else {
                            continue;
                        };
                        let field_name = explicit_name.or_else(|| {
                            if self.tree.nodes[sp as usize].kind == SyntaxKind::IDENT_PAT {
                                self.tree
                                    .find_child(sp, SyntaxKind::NAME)
                                    .and_then(|n| self.tree.first_ident_tok(n))
                                    .map(|tid| self.tree.tok_text(self.src, tid).to_owned())
                            } else {
                                None
                            }
                        });
                        if let Some(fname) = field_name
                            && let Some(fty) =
                                self.resolve_field_type_on_def(def_id, &fname, &empty_subst)
                            && !owner_params
                                .iter()
                                .any(|gp| type_expr_mentions_param(&fty, gp))
                        {
                            self.bind_pattern(sp, &fty, emit_inlay);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Locate an enum variant child by name on a resolved scrutinee enum type (handles
    /// wildcard enum imports `use MyEnum::*; match x { Variant(v) => ... }`).
    pub(super) fn find_enum_variant_on_type(
        &mut self,
        ty: &TypeExpr,
        variant_name: &str,
    ) -> Option<GlobalDefId> {
        let enum_def = self
            .session
            .resolve_type_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                ty,
            )
            .map(|(_, unwrapped)| unwrapped)
            .or_else(|| self.session.resolve_type_fallback_fst(self.crate_id, ty))?;
        if self
            .session
            .resolver
            .def_kind(enum_def, self.session.overlay)
            != Some(DefKind::Enum)
        {
            return None;
        }
        let children = self
            .session
            .resolver
            .def_children(enum_def, self.session.overlay);
        for child in children {
            if let Some(ci) = self.session.resolver.def_info(child, self.session.overlay)
                && ci.kind == DefKind::Variant
                && crate::sig::strip_raw_ident(&ci.name) == variant_name
            {
                return Some(child);
            }
        }
        None
    }

    pub(super) fn build_adt_generic_subst(&mut self, ty: &TypeExpr) -> FxHashMap<String, TypeExpr> {
        let mut subst = FxHashMap::default();
        if ty.args.is_empty() {
            return subst;
        }
        let resolved = self
            .session
            .resolve_type_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                ty,
            )
            .map(|(_, unwrapped)| unwrapped)
            .or_else(|| self.session.resolve_type_fallback_fst(self.crate_id, ty));
        if let Some(gid) = resolved
            && let Some(info) = self.session.resolver.def_info(gid, self.session.overlay)
        {
            let (pg, _) = parse_adt_generics_and_tuple_fields(&info.signature);
            for (gp, arg) in pg.type_params.iter().zip(ty.args.iter()) {
                subst.insert(gp.name.clone(), arg.clone());
            }
        }
        subst
    }

    pub(super) fn resolve_field_type_on_def(
        &self,
        adt_def: GlobalDefId,
        field_name: &str,
        subst: &FxHashMap<String, TypeExpr>,
    ) -> Option<TypeExpr> {
        let field_def = self
            .session
            .resolver
            .resolve_field_with_overlay(adt_def, field_name, self.session.overlay)
            .into_iter()
            .next()?;
        let finfo = self
            .session
            .resolver
            .def_info(field_def, self.session.overlay)?;
        let mut fty = parse_field_type(&finfo.signature)?;
        if (field_def.crate_id, finfo.owner_mod) != (self.crate_id, self.from_mod) {
            fty.stamp_origin_with(field_def.crate_id, finfo.owner_mod, &|n| {
                subst.contains_key(n)
            });
        }
        Some(fty.substitute_params(subst))
    }

    pub(super) fn try_infer_qualified_method_value(
        &mut self,
        nid: u32,
        owner_ty: &TypeExpr,
        mname: &str,
    ) -> Option<TypeExpr> {
        let scope = crate::tier2::ModScope {
            crate_id: self.crate_id,
            from_mod: self.from_mod,
            inline_path: &self.inline_path,
            enclosing_item: self.enclosing_item,
        };
        let hit = self.session.probe_method(
            scope,
            &self.param_env,
            owner_ty,
            mname,
            self.in_scope_traits,
        )?;
        let minfo = self
            .session
            .resolver
            .def_info(hit.method_def, self.session.overlay)?;
        let fsig = parse_fn_sig(&minfo.signature);
        let owner_disp = format_type_replacing_wildcards(owner_ty);
        let mut subst = hit.subst.clone();
        subst.insert("Self".to_owned(), owner_ty.clone());
        subst
            .entry("Rhs".to_owned())
            .or_insert_with(|| owner_ty.clone());
        let mut params: Vec<TypeExpr> = Vec::new();
        let mut param_strs: Vec<String> = Vec::new();
        if minfo.has_self_param {
            let mut self_p = owner_ty.clone();
            if minfo.signature.contains("&mut self") {
                self_p.is_ref = true;
                self_p.is_mut_ref = true;
            } else if minfo.signature.contains("&self") {
                self_p.is_ref = true;
            }
            param_strs.push(format_type_replacing_wildcards(&self_p));
            params.push(self_p);
        }
        for (_, pt) in &fsig.params {
            let inst = pt.substitute_params(&subst).substitute_self(owner_ty);
            param_strs.push(format_type_replacing_wildcards(&inst));
            params.push(inst);
        }
        let ret = fsig
            .ret_ty
            .map(|r| r.substitute_params(&subst).substitute_self(owner_ty));
        let ret_str = ret
            .as_ref()
            .map(format_type_replacing_wildcards)
            .filter(|s| !s.is_empty() && s != "()");
        let disp = match ret_str {
            Some(r) => format!(
                "fn {}<{owner_disp}>({}) -> {r}",
                minfo.name,
                param_strs.join(", ")
            ),
            None => format!("fn {}<{owner_disp}>({})", minfo.name, param_strs.join(", ")),
        };
        self.expr_display_overrides.insert(nid, disp);
        Some(TypeExpr::fn_ptr(params, ret))
    }

    fn resolve_pat_adt_owner_params(
        &mut self,
        pat_parsed: &TypeExpr,
    ) -> Option<(GlobalDefId, crate::resolver::DefSummary, Vec<String>)> {
        let (def_id, _) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            pat_parsed,
        )?;
        let info = self
            .session
            .resolver
            .def_info(def_id, self.session.overlay)?;
        if !matches!(info.kind, DefKind::Variant | DefKind::Struct) {
            return None;
        }
        let owner_def = if info.kind == DefKind::Variant {
            info.parent_def.unwrap_or(def_id)
        } else {
            def_id
        };
        let owner_params: Vec<String> = self
            .session
            .resolver
            .def_info(owner_def, self.session.overlay)
            .map(|oi| {
                parse_adt_generics_and_tuple_fields(&oi.signature)
                    .0
                    .type_params
                    .into_iter()
                    .map(|p| p.name)
                    .collect()
            })
            .unwrap_or_default();
        Some((def_id, info, owner_params))
    }
}

struct RefinedLocal {
    ty: TypeExpr,
    decl_start: u32,
    decl_len: u32,
    hint_idx: Option<usize>,
    init_expr_nid: Option<u32>,
    ref_expr_nids: Vec<u32>,
    rem_unres: Vec<String>,
}

fn apply_sibling_local_refinement(
    sib: &mut LocalVarEntry,
    applied_filter: &FxHashMap<String, TypeExpr>,
    counters: Option<(&mut usize, &mut usize)>,
) -> Option<RefinedLocal> {
    if sib.unresolved_params.is_empty() {
        return None;
    }
    let mut sib_filter = FxHashMap::default();
    for (k, v) in applied_filter {
        if sib.unresolved_params.iter().any(|u| u == k) {
            sib_filter.insert(k.clone(), v.clone());
        }
    }
    if sib_filter.is_empty() {
        return None;
    }
    sib.ty = sib.ty.substitute_params(&sib_filter);
    sib.unresolved_params
        .retain(|p| !sib_filter.contains_key(p) && type_expr_mentions_param(&sib.ty, p));
    if let Some((any_count, tracked_count)) = counters
        && sib.unresolved_params.is_empty()
    {
        *any_count = any_count.saturating_sub(1);
        if sib.tracked_unresolved {
            sib.tracked_unresolved = false;
            *tracked_count = tracked_count.saturating_sub(1);
        }
    }
    Some(RefinedLocal {
        ty: sib.ty.clone(),
        decl_start: sib.decl_start,
        decl_len: sib.decl_len,
        hint_idx: sib.inlay_hint_idx,
        init_expr_nid: None,
        ref_expr_nids: if sib.unresolved_params.is_empty() {
            std::mem::take(&mut sib.ref_expr_nids)
        } else {
            sib.ref_expr_nids.clone()
        },
        rem_unres: sib.unresolved_params.clone(),
    })
}
