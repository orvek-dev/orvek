//! `SolverContext<'a>` implementing `rustc_next_trait_solver::delegate::SolverDelegate`,
//! plus ergonomic entrypoints for trait proving, alias normalization, and inference solving.

use std::ops::Deref;

use ra_ap_rustc_next_trait_solver::delegate::SolverDelegate;
use ra_ap_rustc_next_trait_solver::normalize::NormalizationFolder;
use ra_ap_rustc_next_trait_solver::solve::{GoalEvaluation, SolverDelegateEvalExt};
use ra_ap_rustc_type_ir as ty;
use ra_ap_rustc_type_ir::inherent::{IntoKind, SliceLike, Term as _};
use ra_ap_rustc_type_ir::lang_items::{
    SolverAdtLangItem, SolverProjectionLangItem, SolverTraitLangItem,
};
use ra_ap_rustc_type_ir::solve::{
    Certainty, FetchEligibleAssocItemResponse, NoSolution, VisibleForLeakCheck,
};
use ra_ap_rustc_type_ir::{
    AliasRelationDirection, AliasTyKind, Canonical, CanonicalQueryInput, CanonicalVarKind,
    CanonicalVarValues, GenericArgKind, InferCtxtLike, Interner, TypeFoldable, TypeFolder,
    TypeSuperFoldable, TypingMode, UniverseIndex, Unnormalized,
};

use crate::def_id::{DefId, Span};
use crate::infer::InferCtxt;
use crate::interner::ArenaInterner;
use crate::types::{
    AliasTerm, AliasTy, Clause, ClauseKind, Const, GenericArg, GenericArgs, Goal, ParamEnv,
    Predicate, PredicateKind, ProjectionPredicate, Term, TraitRef, Ty,
};
use crate::world::DefRecord;

/// Guard `rustc_next_trait_solver`'s `NormalizesTo` preconditions: builtin lang-item traits
/// without associated types (e.g. `Copy`, `Clone`, `Sized`) and unsupported projection shapes
/// (e.g. `ProjectionConst`, missing `AsyncFn` env region, `UnsafeBinder` on `Pointee`/`DiscriminantKind`)
/// panic inside the solver if normalized.
pub(crate) fn projection_term_is_normalizable<'a>(
    cx: ArenaInterner<'a>,
    alias: AliasTerm<'a>,
) -> bool {
    let def_id = match alias.kind {
        ty::AliasTermKind::ProjectionTy { def_id } => def_id,
        ty::AliasTermKind::ProjectionConst { .. } => return false,
        _ => return true,
    };
    let DefRecord::AssocTy(rec) = cx.world().def(def_id) else {
        return false;
    };
    let parent_trait = rec.parent;
    if cx.trait_is_alias(parent_trait) || cx.world().trait_forbids_assoc_types(parent_trait) {
        return false;
    }
    let self_ty = alias.args.as_slice().first().and_then(|a| match a.kind() {
        GenericArgKind::Type(t) => Some(t),
        _ => None,
    });
    match cx.as_trait_lang_item(parent_trait) {
        Some(SolverTraitLangItem::AsyncFn | SolverTraitLangItem::AsyncFnMut) => {
            let has_env_region = alias
                .args
                .as_slice()
                .get(2)
                .is_some_and(|a| matches!(a.kind(), GenericArgKind::Lifetime(_)));
            has_env_region
                && (cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CallOnceFuture)
                    || cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CallRefFuture)
                    || cx.is_projection_lang_item(
                        def_id,
                        SolverProjectionLangItem::AsyncFnOnceOutput,
                    ))
        }
        Some(SolverTraitLangItem::AsyncFnOnce) => {
            cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CallOnceFuture)
                || cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CallRefFuture)
                || cx.is_projection_lang_item(def_id, SolverProjectionLangItem::AsyncFnOnceOutput)
        }
        Some(SolverTraitLangItem::PointeeTrait) => {
            if !cx.is_projection_lang_item(def_id, SolverProjectionLangItem::Metadata) {
                return false;
            }
            match self_ty.map(|t| t.kind()) {
                Some(ty::TyKind::UnsafeBinder(_)) => false,
                Some(ty::TyKind::Dynamic(..)) => cx
                    .world()
                    .adt_lang_item(SolverAdtLangItem::DynMetadata)
                    .is_some(),
                _ => true,
            }
        }
        Some(SolverTraitLangItem::DiscriminantKind) => {
            !matches!(self_ty.map(|t| t.kind()), Some(ty::TyKind::UnsafeBinder(_)))
        }
        Some(SolverTraitLangItem::Coroutine) => {
            cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CoroutineYield)
                || cx.is_projection_lang_item(def_id, SolverProjectionLangItem::CoroutineReturn)
        }
        Some(SolverTraitLangItem::Field) => {
            cx.is_projection_lang_item(def_id, SolverProjectionLangItem::FieldBase)
                || cx.is_projection_lang_item(def_id, SolverProjectionLangItem::FieldType)
        }
        _ => true,
    }
}

/// `SolverDelegate` wrapper over `InferCtxt<'a>`.
#[repr(transparent)]
pub struct SolverContext<'a>(pub InferCtxt<'a>);

impl<'a> SolverContext<'a> {
    pub fn new(cx: ArenaInterner<'a>) -> Self {
        Self(InferCtxt::new(cx, TypingMode::non_body_analysis()))
    }

    /// Evaluate a root goal through `rustc_next_trait_solver::solve::evaluate_root_goal`,
    /// iterating if inference progress occurs until fixpoint or completion.
    pub fn evaluate_goal(&self, goal: Goal<'a, Predicate<'a>>) -> Result<Certainty, NoSolution> {
        let mut current = goal;
        let mut stalled_on = None;
        for _ in 0..32 {
            let GoalEvaluation {
                goal: next_goal,
                certainty,
                has_changed,
                stalled_on: next_stalled,
            } = self.evaluate_root_goal(current, Span, stalled_on)?;
            match certainty {
                Certainty::Yes => return Ok(Certainty::Yes),
                Certainty::Maybe(_) => {
                    if has_changed == ra_ap_rustc_next_trait_solver::solve::HasChanged::No {
                        return Ok(certainty);
                    }
                    current = next_goal;
                    stalled_on = next_stalled;
                }
            }
        }
        Ok(Certainty::AMBIGUOUS)
    }

    /// Prove a `TraitRef` goal (`Self: Trait<Args...>`).
    pub fn prove_trait(
        &self,
        param_env: ParamEnv<'a>,
        trait_ref: TraitRef<'a>,
    ) -> Result<Certainty, NoSolution> {
        let goal = Goal::new(self.cx(), param_env, trait_ref);
        self.evaluate_goal(goal)
    }

    /// Prove a `ProjectionPredicate` (`<T as Trait>::Assoc == Expected`), unifying inference vars.
    pub fn prove_projection(
        &self,
        param_env: ParamEnv<'a>,
        proj: ProjectionPredicate<'a>,
    ) -> Result<Certainty, NoSolution> {
        if !projection_term_is_normalizable(self.cx(), proj.projection_term) {
            return Err(NoSolution);
        }
        let goal = Goal::new(self.cx(), param_env, proj);
        self.evaluate_goal(goal)
    }

    /// Structurally normalize a single step of an `AliasTy` via `NormalizesTo`, or deeply
    /// normalize all aliases inside `ty` using `rustc_next_trait_solver::normalize::NormalizationFolder`.
    pub fn deeply_normalize_ty(
        &self,
        param_env: ParamEnv<'a>,
        ty: Ty<'a>,
    ) -> Result<(Ty<'a>, Certainty), NoSolution> {
        let cx = self.cx();
        let mut overall = Certainty::Yes;
        let mut folder = NormalizationFolder::new(
            &self.0,
            Vec::new(),
            Vec::new(),
            |alias_term: Term<'a>| -> Result<(Term<'a>, Option<Goal<'a, Predicate<'a>>>), NoSolution> {
                let alias = alias_term.to_alias_term().expect("NormalizationFolder passes alias term");
                if !projection_term_is_normalizable(cx, alias) {
                    return Ok((alias_term, None));
                }
                let infer_term: Term<'a> = match alias_term {
                    Term::Ty(_) => self.0.next_ty_infer().into(),
                    Term::Const(_) => self.0.next_const_infer().into(),
                };
                // Use AliasRelate(alias, ?infer, Equate) -> triggers NormalizesTo + deep relating!
                let goal = Goal::new(
                    cx,
                    param_env,
                    PredicateKind::AliasRelate(
                        alias.to_term(cx),
                        infer_term,
                        AliasRelationDirection::Equate,
                    ),
                );
                let certainty = self.evaluate_goal(goal)?;
                let resolved = self.0.resolve_vars_if_possible(infer_term);
                match certainty {
                    Certainty::Yes => Ok((resolved, None)),
                    Certainty::Maybe(_) => {
                        overall = overall.and(certainty);
                        Ok((resolved, Some(goal)))
                    }
                }
            },
        );
        let normalized = ty.try_fold_with(&mut folder)?;
        let normalized = self.0.resolve_vars_if_possible(normalized);
        Ok((normalized, overall))
    }

    /// Single-step alias normalization via `AliasRelate` root goal.
    ///
    /// Note: `rustc_next_trait_solver::solve::EvalCtxt::evaluate_goal` asserts that top-level root
    /// goals never produce nested normalization goals, which `NormalizesTo` does whenever a
    /// matching impl has `where` clauses. Using `AliasRelate(alias, ?out, Equate)` is the official
    /// root-goal entry point that drives `NormalizesTo` and drains all nested goals cleanly.
    pub fn normalize_alias_one_step(
        &self,
        param_env: ParamEnv<'a>,
        alias: AliasTy<'a>,
    ) -> Result<(Ty<'a>, Certainty), NoSolution> {
        let cx = self.cx();
        let alias_term: AliasTerm<'a> = alias.into();
        if !projection_term_is_normalizable(cx, alias_term) {
            return Err(NoSolution);
        }
        let out_var = self.0.next_ty_infer();
        let goal = Goal::new(
            cx,
            param_env,
            PredicateKind::AliasRelate(
                alias_term.to_term(cx),
                out_var.into(),
                AliasRelationDirection::Equate,
            ),
        );
        let cert = self.evaluate_goal(goal)?;
        let resolved = self.0.resolve_vars_if_possible(out_var);
        Ok((resolved, cert))
    }
}

impl<'a> Deref for SolverContext<'a> {
    type Target = InferCtxt<'a>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> SolverDelegate for SolverContext<'a> {
    type Infcx = InferCtxt<'a>;
    type Interner = ArenaInterner<'a>;

    fn build_with_canonical<V>(
        cx: ArenaInterner<'a>,
        canonical: &CanonicalQueryInput<ArenaInterner<'a>, V>,
    ) -> (Self, V, CanonicalVarValues<ArenaInterner<'a>>)
    where
        V: TypeFoldable<ArenaInterner<'a>>,
    {
        let (infcx, value, vars) = InferCtxt::build_with_canonical(cx, canonical);
        (SolverContext(infcx), value, vars)
    }

    fn compute_goal_fast_path(
        &self,
        _goal: Goal<'a, Predicate<'a>>,
        _span: Span,
    ) -> Option<Certainty> {
        // Deliberately disabled in Spike 1 so 100% of goals exercise the full
        // rustc_next_trait_solver canonicalization, search graph, and candidate assembly.
        None
    }

    fn fresh_var_for_kind_with_span(&self, arg: GenericArg<'a>, _span: Span) -> GenericArg<'a> {
        match arg.kind() {
            GenericArgKind::Lifetime(_) => self.0.next_region_infer().into(),
            GenericArgKind::Type(_) => self.0.next_ty_infer().into(),
            GenericArgKind::Const(_) => self.0.next_const_infer().into(),
        }
    }

    fn leak_check(&self, _max_input_universe: UniverseIndex) -> Result<(), NoSolution> {
        Ok(())
    }

    fn evaluate_const(
        &self,
        _param_env: ParamEnv<'a>,
        _uv: ty::UnevaluatedConst<ArenaInterner<'a>>,
    ) -> Option<Const<'a>> {
        None
    }

    fn well_formed_goals(
        &self,
        _param_env: ParamEnv<'a>,
        _term: Term<'a>,
    ) -> Option<Vec<Goal<'a, Predicate<'a>>>> {
        Some(Vec::new())
    }

    fn make_deduplicated_region_constraints(
        &self,
    ) -> Vec<(ty::RegionConstraint<ArenaInterner<'a>>, VisibleForLeakCheck)> {
        Vec::new()
    }

    fn instantiate_canonical<V>(
        &self,
        canonical: Canonical<ArenaInterner<'a>, V>,
        values: CanonicalVarValues<ArenaInterner<'a>>,
    ) -> V
    where
        V: TypeFoldable<ArenaInterner<'a>>,
    {
        self.0
            .instantiate_canonical_with_values(canonical.value, &values)
    }

    fn instantiate_canonical_var(
        &self,
        kind: CanonicalVarKind<ArenaInterner<'a>>,
        _span: Span,
        var_values: &[GenericArg<'a>],
        universe_map: impl Fn(UniverseIndex) -> UniverseIndex,
    ) -> GenericArg<'a> {
        self.0
            .instantiate_canonical_var(kind, var_values, universe_map)
    }

    fn add_item_bounds_for_hidden_type(
        &self,
        def_id: DefId,
        args: GenericArgs<'a>,
        param_env: ParamEnv<'a>,
        hidden_ty: Ty<'a>,
        goals: &mut Vec<Goal<'a, Predicate<'a>>>,
    ) {
        let cx = self.cx();
        goals.push(Goal::new(
            cx,
            param_env,
            ClauseKind::WellFormed(hidden_ty.into()),
        ));

        struct ReplaceOpaque<'a> {
            cx: ArenaInterner<'a>,
            def_id: DefId,
            args: GenericArgs<'a>,
            hidden_ty: Ty<'a>,
        }
        impl<'a> TypeFolder<ArenaInterner<'a>> for ReplaceOpaque<'a> {
            fn cx(&self) -> ArenaInterner<'a> {
                self.cx
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                let t = t.super_fold_with(self);
                match t.kind() {
                    ty::TyKind::Alias(AliasTy {
                        kind: AliasTyKind::Opaque { def_id },
                        args,
                        ..
                    }) if def_id == self.def_id && args == self.args => self.hidden_ty,
                    _ => t,
                }
            }
        }
        let mut replacer = ReplaceOpaque {
            cx,
            def_id,
            args,
            hidden_ty,
        };
        for clause in cx
            .item_bounds(def_id)
            .iter_instantiated(cx, args)
            .map(Unnormalized::skip_norm_wip)
        {
            let clause: Clause<'a> = clause.fold_with(&mut replacer);
            goals.push(Goal::new(cx, param_env, clause));
        }
    }

    fn fetch_eligible_assoc_item(
        &self,
        _goal_trait_ref: TraitRef<'a>,
        trait_assoc_def_id: DefId,
        impl_def_id: DefId,
    ) -> FetchEligibleAssocItemResponse<ArenaInterner<'a>> {
        let world = self.cx().world();
        let imp = world.impl_rec(impl_def_id);
        if let Some(&(_, impl_assoc_id)) = imp
            .assoc_items
            .iter()
            .find(|&&(ta, _)| ta == trait_assoc_def_id)
        {
            return FetchEligibleAssocItemResponse::Found(impl_assoc_id);
        }
        // Check if the trait itself defines a default associated type.
        if world.assoc_ty(trait_assoc_def_id).ty.is_some() {
            return FetchEligibleAssocItemResponse::Found(trait_assoc_def_id);
        }
        match self.0.typing_mode_raw() {
            TypingMode::ErasedNotCoherence(_) => {
                FetchEligibleAssocItemResponse::NotFoundBecauseErased
            }
            tm => FetchEligibleAssocItemResponse::NotFound(tm.assert_not_erased()),
        }
    }

    fn is_transmutable(
        &self,
        _src: Ty<'a>,
        _dst: Ty<'a>,
        _assume: Const<'a>,
    ) -> Result<Certainty, NoSolution> {
        Ok(Certainty::Yes)
    }
}
