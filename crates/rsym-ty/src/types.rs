//! Arena-backed type IR (`Ty<'a>`, `Predicate<'a>`, `Clause<'a>`, `Clauses<'a>`, etc.).
//!
//! Every interned IR node is an 8-byte `Copy` pointer into the per-query `bumpalo::Bump`
//! arena (or `ExternalConstraintArena` for `ExternalConstraintsData`). ZERO `'static`
//! transmutes, ZERO global GC interners, ZERO `Arc` cycles.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;

use ra_ap_rustc_ast_ir::Mutability;
use ra_ap_rustc_ast_ir::visit::VisitorResult;
use ra_ap_rustc_type_ir as ty;
use ra_ap_rustc_type_ir::elaborate::Elaboratable;
use ra_ap_rustc_type_ir::error::{ExpectedFound, TypeError};
use ra_ap_rustc_type_ir::inherent::{self, IntoKind, SliceLike};
use ra_ap_rustc_type_ir::ir_print::IrPrint;
use ra_ap_rustc_type_ir::relate::{Relate, RelateResult, TypeRelation};
use ra_ap_rustc_type_ir::solve::ExternalConstraintsData;
use ra_ap_rustc_type_ir::{
    BoundVarIndexKind, CollectAndApply, DebruijnIndex, EarlyBinder, FallibleTypeFolder, Flags,
    Interner, PredicatePolarity, TypeFlags, TypeFoldable, TypeFolder, TypeSuperFoldable,
    TypeSuperVisitable, TypeVisitable, TypeVisitor, Upcast, UpcastFrom, WithCachedTypeInfo,
};

use crate::def_id::{
    AdtDef, DefId, EarlyParamRegion, ErrorGuaranteed, ExprConst, GenericParamKind, LateParamRegion,
    ParamConst, ParamTy, Pat, Symbol,
};
use crate::interner::ArenaInterner;

pub type Binder<'a, T> = ty::Binder<ArenaInterner<'a>, T>;
pub type TraitRef<'a> = ty::TraitRef<ArenaInterner<'a>>;
pub type TraitPredicate<'a> = ty::TraitPredicate<ArenaInterner<'a>>;
pub type ProjectionPredicate<'a> = ty::ProjectionPredicate<ArenaInterner<'a>>;
pub type NormalizesTo<'a> = ty::NormalizesTo<ArenaInterner<'a>>;
pub type AliasTy<'a> = ty::AliasTy<ArenaInterner<'a>>;
pub type AliasTerm<'a> = ty::AliasTerm<ArenaInterner<'a>>;
pub type PredicateKind<'a> = ty::PredicateKind<ArenaInterner<'a>>;
pub type ClauseKind<'a> = ty::ClauseKind<ArenaInterner<'a>>;
pub type Goal<'a, P> = ty::solve::Goal<ArenaInterner<'a>, P>;

// ---------------------------------------------------------------------------
// Ty<'a> — 8-byte Copy pointer into bumpalo arena
// ---------------------------------------------------------------------------

pub type TyData<'a> = WithCachedTypeInfo<ty::TyKind<ArenaInterner<'a>>>;

#[derive(Copy, Clone)]
pub struct Ty<'a>(pub(crate) &'a TyData<'a>);

const _: () = {
    assert!(std::mem::size_of::<Ty<'static>>() == std::mem::size_of::<usize>());
};

impl<'a> PartialEq for Ty<'a> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}
impl<'a> Eq for Ty<'a> {}

impl<'a> Hash for Ty<'a> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0 as *const TyData<'a>).hash(state);
    }
}

impl<'a> fmt::Debug for Ty<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.internee.fmt(f)
    }
}

impl<'a> IntoKind for Ty<'a> {
    type Kind = ty::TyKind<ArenaInterner<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.0.internee
    }
}

impl<'a> Flags for Ty<'a> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.flags
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.outer_exclusive_binder
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Ty<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_ty(*self)
    }
}

impl<'a> TypeSuperVisitable<ArenaInterner<'a>> for Ty<'a> {
    fn super_visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        use ty::TyKind;
        match self.kind() {
            TyKind::RawPtr(t, _) => t.visit_with(visitor),
            TyKind::Array(t, sz) => {
                ty::try_visit!(t.visit_with(visitor));
                sz.visit_with(visitor)
            }
            TyKind::Slice(t) => t.visit_with(visitor),
            TyKind::Adt(_, args)
            | TyKind::FnDef(_, args)
            | TyKind::Coroutine(_, args)
            | TyKind::CoroutineWitness(_, args)
            | TyKind::Closure(_, args)
            | TyKind::CoroutineClosure(_, args) => args.visit_with(visitor),
            TyKind::Dynamic(preds, r) => {
                ty::try_visit!(preds.visit_with(visitor));
                r.visit_with(visitor)
            }
            TyKind::Tuple(ts) => ts.visit_with(visitor),
            TyKind::FnPtr(sig_tys, _) => sig_tys.visit_with(visitor),
            TyKind::UnsafeBinder(b) => b.visit_with(visitor),
            TyKind::Ref(r, t, _) => {
                ty::try_visit!(r.visit_with(visitor));
                t.visit_with(visitor)
            }
            TyKind::Alias(a) => a.visit_with(visitor),
            TyKind::Pat(t, p) => {
                ty::try_visit!(t.visit_with(visitor));
                p.visit_with(visitor)
            }
            TyKind::Bool
            | TyKind::Char
            | TyKind::Str
            | TyKind::Int(_)
            | TyKind::Uint(_)
            | TyKind::Float(_)
            | TyKind::Infer(_)
            | TyKind::Bound(..)
            | TyKind::Placeholder(_)
            | TyKind::Param(_)
            | TyKind::Never
            | TyKind::Foreign(_)
            | TyKind::Error(_) => V::Result::output(),
        }
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Ty<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        folder.try_fold_ty(self)
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        folder.fold_ty(self)
    }
}

impl<'a> TypeSuperFoldable<ArenaInterner<'a>> for Ty<'a> {
    fn try_super_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        use ty::TyKind;
        let kind = match self.kind() {
            TyKind::RawPtr(t, m) => TyKind::RawPtr(t.try_fold_with(folder)?, m),
            TyKind::Array(t, sz) => {
                TyKind::Array(t.try_fold_with(folder)?, sz.try_fold_with(folder)?)
            }
            TyKind::Slice(t) => TyKind::Slice(t.try_fold_with(folder)?),
            TyKind::Adt(def, args) => TyKind::Adt(def, args.try_fold_with(folder)?),
            TyKind::Dynamic(preds, r) => {
                TyKind::Dynamic(preds.try_fold_with(folder)?, r.try_fold_with(folder)?)
            }
            TyKind::Tuple(ts) => TyKind::Tuple(ts.try_fold_with(folder)?),
            TyKind::FnDef(did, args) => TyKind::FnDef(did, args.try_fold_with(folder)?),
            TyKind::FnPtr(sig_tys, hdr) => TyKind::FnPtr(sig_tys.try_fold_with(folder)?, hdr),
            TyKind::UnsafeBinder(b) => TyKind::UnsafeBinder(b.try_fold_with(folder)?),
            TyKind::Ref(r, t, m) => {
                TyKind::Ref(r.try_fold_with(folder)?, t.try_fold_with(folder)?, m)
            }
            TyKind::Coroutine(did, args) => TyKind::Coroutine(did, args.try_fold_with(folder)?),
            TyKind::CoroutineWitness(did, args) => {
                TyKind::CoroutineWitness(did, args.try_fold_with(folder)?)
            }
            TyKind::Closure(did, args) => TyKind::Closure(did, args.try_fold_with(folder)?),
            TyKind::CoroutineClosure(did, args) => {
                TyKind::CoroutineClosure(did, args.try_fold_with(folder)?)
            }
            TyKind::Alias(a) => TyKind::Alias(a.try_fold_with(folder)?),
            TyKind::Pat(t, p) => TyKind::Pat(t.try_fold_with(folder)?, p.try_fold_with(folder)?),
            TyKind::Bool
            | TyKind::Char
            | TyKind::Str
            | TyKind::Int(_)
            | TyKind::Uint(_)
            | TyKind::Float(_)
            | TyKind::Error(_)
            | TyKind::Infer(_)
            | TyKind::Param(_)
            | TyKind::Bound(..)
            | TyKind::Placeholder(_)
            | TyKind::Never
            | TyKind::Foreign(_) => return Ok(self),
        };
        Ok(if kind == self.kind() {
            self
        } else {
            folder.cx().intern_ty(kind)
        })
    }

    fn super_fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        use ty::TyKind;
        let kind = match self.kind() {
            TyKind::RawPtr(t, m) => TyKind::RawPtr(t.fold_with(folder), m),
            TyKind::Array(t, sz) => TyKind::Array(t.fold_with(folder), sz.fold_with(folder)),
            TyKind::Slice(t) => TyKind::Slice(t.fold_with(folder)),
            TyKind::Adt(def, args) => TyKind::Adt(def, args.fold_with(folder)),
            TyKind::Dynamic(preds, r) => {
                TyKind::Dynamic(preds.fold_with(folder), r.fold_with(folder))
            }
            TyKind::Tuple(ts) => TyKind::Tuple(ts.fold_with(folder)),
            TyKind::FnDef(did, args) => TyKind::FnDef(did, args.fold_with(folder)),
            TyKind::FnPtr(sig_tys, hdr) => TyKind::FnPtr(sig_tys.fold_with(folder), hdr),
            TyKind::UnsafeBinder(b) => TyKind::UnsafeBinder(b.fold_with(folder)),
            TyKind::Ref(r, t, m) => TyKind::Ref(r.fold_with(folder), t.fold_with(folder), m),
            TyKind::Coroutine(did, args) => TyKind::Coroutine(did, args.fold_with(folder)),
            TyKind::CoroutineWitness(did, args) => {
                TyKind::CoroutineWitness(did, args.fold_with(folder))
            }
            TyKind::Closure(did, args) => TyKind::Closure(did, args.fold_with(folder)),
            TyKind::CoroutineClosure(did, args) => {
                TyKind::CoroutineClosure(did, args.fold_with(folder))
            }
            TyKind::Alias(a) => TyKind::Alias(a.fold_with(folder)),
            TyKind::Pat(t, p) => TyKind::Pat(t.fold_with(folder), p.fold_with(folder)),
            TyKind::Bool
            | TyKind::Char
            | TyKind::Str
            | TyKind::Int(_)
            | TyKind::Uint(_)
            | TyKind::Float(_)
            | TyKind::Error(_)
            | TyKind::Infer(_)
            | TyKind::Param(_)
            | TyKind::Bound(..)
            | TyKind::Placeholder(_)
            | TyKind::Never
            | TyKind::Foreign(_) => return self,
        };
        if kind == self.kind() {
            self
        } else {
            folder.cx().intern_ty(kind)
        }
    }
}

impl<'a> Relate<ArenaInterner<'a>> for Ty<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        relation.tys(a, b)
    }
}

impl<'a> inherent::Ty<ArenaInterner<'a>> for Ty<'a> {
    fn new_unit(interner: ArenaInterner<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Tuple(Tys::default()))
    }

    fn new_bool(interner: ArenaInterner<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Bool)
    }

    fn new_u8(interner: ArenaInterner<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Uint(ty::UintTy::U8))
    }

    fn new_usize(interner: ArenaInterner<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Uint(ty::UintTy::Usize))
    }

    fn new_infer(interner: ArenaInterner<'a>, var: ty::InferTy) -> Self {
        interner.intern_ty(ty::TyKind::Infer(var))
    }

    fn new_var(interner: ArenaInterner<'a>, var: ty::TyVid) -> Self {
        interner.intern_ty(ty::TyKind::Infer(ty::InferTy::TyVar(var)))
    }

    fn new_param(interner: ArenaInterner<'a>, param: ParamTy<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Param(param))
    }

    fn new_placeholder(
        interner: ArenaInterner<'a>,
        param: ty::PlaceholderType<ArenaInterner<'a>>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::Placeholder(param))
    }

    fn new_bound(
        interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        var: ty::BoundTy<ArenaInterner<'a>>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::Bound(BoundVarIndexKind::Bound(debruijn), var))
    }

    fn new_anon_bound(
        interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        var: ty::BoundVar,
    ) -> Self {
        interner.intern_ty(ty::TyKind::Bound(
            BoundVarIndexKind::Bound(debruijn),
            ty::BoundTy {
                var,
                kind: ty::BoundTyKind::Anon,
            },
        ))
    }

    fn new_canonical_bound(interner: ArenaInterner<'a>, var: ty::BoundVar) -> Self {
        interner.intern_ty(ty::TyKind::Bound(
            BoundVarIndexKind::Canonical,
            ty::BoundTy {
                var,
                kind: ty::BoundTyKind::Anon,
            },
        ))
    }

    fn new_alias(interner: ArenaInterner<'a>, alias_ty: AliasTy<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Alias(alias_ty))
    }

    fn new_error(interner: ArenaInterner<'a>, guar: ErrorGuaranteed) -> Self {
        interner.intern_ty(ty::TyKind::Error(guar))
    }

    fn new_adt(interner: ArenaInterner<'a>, adt_def: AdtDef, args: GenericArgs<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Adt(adt_def, args))
    }

    fn new_foreign(interner: ArenaInterner<'a>, def_id: DefId) -> Self {
        interner.intern_ty(ty::TyKind::Foreign(def_id))
    }

    fn new_dynamic(
        interner: ArenaInterner<'a>,
        preds: BoundExistentialPredicates<'a>,
        region: Region<'a>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::Dynamic(preds, region))
    }

    fn new_coroutine(interner: ArenaInterner<'a>, def_id: DefId, args: GenericArgs<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Coroutine(def_id, args))
    }

    fn new_coroutine_closure(
        interner: ArenaInterner<'a>,
        def_id: DefId,
        args: GenericArgs<'a>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::CoroutineClosure(def_id, args))
    }

    fn new_closure(interner: ArenaInterner<'a>, def_id: DefId, args: GenericArgs<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Closure(def_id, args))
    }

    fn new_coroutine_witness(
        interner: ArenaInterner<'a>,
        def_id: DefId,
        args: GenericArgs<'a>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::CoroutineWitness(def_id, args))
    }

    fn new_coroutine_witness_for_coroutine(
        interner: ArenaInterner<'a>,
        def_id: DefId,
        coroutine_args: GenericArgs<'a>,
    ) -> Self {
        interner.intern_ty(ty::TyKind::CoroutineWitness(def_id, coroutine_args))
    }

    fn new_ptr(interner: ArenaInterner<'a>, ty: Self, mutbl: Mutability) -> Self {
        interner.intern_ty(ty::TyKind::RawPtr(ty, mutbl))
    }

    fn new_ref(
        interner: ArenaInterner<'a>,
        region: Region<'a>,
        ty: Self,
        mutbl: Mutability,
    ) -> Self {
        interner.intern_ty(ty::TyKind::Ref(region, ty, mutbl))
    }

    fn new_array_with_const_len(interner: ArenaInterner<'a>, ty: Self, len: Const<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Array(ty, len))
    }

    fn new_slice(interner: ArenaInterner<'a>, ty: Self) -> Self {
        interner.intern_ty(ty::TyKind::Slice(ty))
    }

    fn new_tup(interner: ArenaInterner<'a>, tys: &[Ty<'a>]) -> Self {
        let list = interner.intern_tys(tys);
        interner.intern_ty(ty::TyKind::Tuple(list))
    }

    fn new_tup_from_iter<It, T>(interner: ArenaInterner<'a>, iter: It) -> T::Output
    where
        It: Iterator<Item = T>,
        T: CollectAndApply<Self, Self>,
    {
        T::collect_and_apply(iter, |tys| {
            <Self as inherent::Ty<_>>::new_tup(interner, tys)
        })
    }

    fn new_fn_def(interner: ArenaInterner<'a>, def_id: DefId, args: GenericArgs<'a>) -> Self {
        interner.intern_ty(ty::TyKind::FnDef(def_id, args))
    }

    fn new_fn_ptr(
        interner: ArenaInterner<'a>,
        sig: Binder<'a, ty::FnSig<ArenaInterner<'a>>>,
    ) -> Self {
        let (sig_tys, hdr) = sig.split();
        interner.intern_ty(ty::TyKind::FnPtr(sig_tys, hdr))
    }

    fn new_pat(interner: ArenaInterner<'a>, ty: Self, pat: Pat<'a>) -> Self {
        interner.intern_ty(ty::TyKind::Pat(ty, pat))
    }

    fn new_unsafe_binder(interner: ArenaInterner<'a>, ty: Binder<'a, Ty<'a>>) -> Self {
        interner.intern_ty(ty::TyKind::UnsafeBinder(ty.into()))
    }

    fn tuple_fields(self) -> Tys<'a> {
        match self.kind() {
            ty::TyKind::Tuple(tys) => tys,
            other => panic!("expected Tuple, found {other:?}"),
        }
    }

    fn to_opt_closure_kind(self) -> Option<ty::ClosureKind> {
        match self.kind() {
            ty::TyKind::Int(ty::IntTy::I8) => Some(ty::ClosureKind::Fn),
            ty::TyKind::Int(ty::IntTy::I16) => Some(ty::ClosureKind::FnMut),
            ty::TyKind::Int(ty::IntTy::I32) => Some(ty::ClosureKind::FnOnce),
            _ => None,
        }
    }

    fn from_closure_kind(interner: ArenaInterner<'a>, kind: ty::ClosureKind) -> Self {
        match kind {
            ty::ClosureKind::Fn => interner.intern_ty(ty::TyKind::Int(ty::IntTy::I8)),
            ty::ClosureKind::FnMut => interner.intern_ty(ty::TyKind::Int(ty::IntTy::I16)),
            ty::ClosureKind::FnOnce => interner.intern_ty(ty::TyKind::Int(ty::IntTy::I32)),
        }
    }

    fn from_coroutine_closure_kind(interner: ArenaInterner<'a>, kind: ty::ClosureKind) -> Self {
        <Self as inherent::Ty<_>>::from_closure_kind(interner, kind)
    }

    fn has_unsafe_fields(self) -> bool {
        false
    }

    fn discriminant_ty(self, interner: ArenaInterner<'a>) -> Ty<'a> {
        interner.intern_ty(ty::TyKind::Uint(ty::UintTy::Usize))
    }
}

// ---------------------------------------------------------------------------
// Region<'a> — compact inline Copy wrapper (no bump allocation needed!)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Region<'a>(pub ty::RegionKind<ArenaInterner<'a>>);

impl<'a> Region<'a> {
    #[inline]
    pub fn new_early_param(param: EarlyParamRegion<'a>) -> Self {
        Region(ty::RegionKind::ReEarlyParam(param))
    }

    #[inline]
    pub fn new_late_param(param: LateParamRegion) -> Self {
        Region(ty::RegionKind::ReLateParam(param))
    }

    #[inline]
    pub fn new_var(vid: ty::RegionVid) -> Self {
        Region(ty::RegionKind::ReVar(vid))
    }

    #[inline]
    pub fn new_erased() -> Self {
        Region(ty::RegionKind::ReErased)
    }

    #[inline]
    pub fn new_error(guar: ErrorGuaranteed) -> Self {
        Region(ty::RegionKind::ReError(guar))
    }
}

impl<'a> fmt::Debug for Region<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<'a> IntoKind for Region<'a> {
    type Kind = ty::RegionKind<ArenaInterner<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.0
    }
}

impl<'a> Flags for Region<'a> {
    fn flags(&self) -> TypeFlags {
        match self.0 {
            ty::RegionKind::ReEarlyParam(_) => {
                TypeFlags::HAS_RE_PARAM
                    | TypeFlags::HAS_FREE_REGIONS
                    | TypeFlags::HAS_FREE_LOCAL_REGIONS
            }
            ty::RegionKind::ReLateParam(_) => {
                TypeFlags::HAS_FREE_REGIONS | TypeFlags::HAS_FREE_LOCAL_REGIONS
            }
            ty::RegionKind::ReStatic => TypeFlags::HAS_FREE_REGIONS,
            ty::RegionKind::ReVar(_) => {
                TypeFlags::HAS_RE_INFER
                    | TypeFlags::HAS_FREE_REGIONS
                    | TypeFlags::HAS_FREE_LOCAL_REGIONS
            }
            ty::RegionKind::RePlaceholder(_) => {
                TypeFlags::HAS_RE_PLACEHOLDER
                    | TypeFlags::HAS_FREE_REGIONS
                    | TypeFlags::HAS_FREE_LOCAL_REGIONS
            }
            ty::RegionKind::ReBound(BoundVarIndexKind::Bound(_), _) => TypeFlags::HAS_RE_BOUND,
            ty::RegionKind::ReBound(BoundVarIndexKind::Canonical, _) => {
                TypeFlags::HAS_RE_BOUND | TypeFlags::HAS_CANONICAL_BOUND
            }
            ty::RegionKind::ReErased => TypeFlags::HAS_RE_ERASED,
            ty::RegionKind::ReError(_) => TypeFlags::HAS_RE_ERROR | TypeFlags::HAS_FREE_REGIONS,
        }
    }

    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        match self.0 {
            ty::RegionKind::ReBound(BoundVarIndexKind::Bound(debruijn), _) => {
                debruijn.shifted_in(1)
            }
            _ => ty::INNERMOST,
        }
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Region<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_region(*self)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Region<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        folder.try_fold_region(self)
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        folder.fold_region(self)
    }
}

impl<'a> Relate<ArenaInterner<'a>> for Region<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        relation.regions(a, b)
    }
}

impl<'a> inherent::Region<ArenaInterner<'a>> for Region<'a> {
    fn new_bound(
        _interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        var: ty::BoundRegion<ArenaInterner<'a>>,
    ) -> Self {
        Region(ty::RegionKind::ReBound(
            BoundVarIndexKind::Bound(debruijn),
            var,
        ))
    }

    fn new_anon_bound(
        _interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        var: ty::BoundVar,
    ) -> Self {
        Region(ty::RegionKind::ReBound(
            BoundVarIndexKind::Bound(debruijn),
            ty::BoundRegion {
                var,
                kind: ty::BoundRegionKind::Anon,
            },
        ))
    }

    fn new_canonical_bound(_interner: ArenaInterner<'a>, var: ty::BoundVar) -> Self {
        Region(ty::RegionKind::ReBound(
            BoundVarIndexKind::Canonical,
            ty::BoundRegion {
                var,
                kind: ty::BoundRegionKind::Anon,
            },
        ))
    }

    fn new_static(_interner: ArenaInterner<'a>) -> Self {
        Region(ty::RegionKind::ReStatic)
    }

    fn new_placeholder(
        _interner: ArenaInterner<'a>,
        var: ty::PlaceholderRegion<ArenaInterner<'a>>,
    ) -> Self {
        Region(ty::RegionKind::RePlaceholder(var))
    }
}

// ---------------------------------------------------------------------------
// Const<'a> — 8-byte Copy pointer into bumpalo arena
// ---------------------------------------------------------------------------

pub type ConstData<'a> = WithCachedTypeInfo<ty::ConstKind<ArenaInterner<'a>>>;

#[derive(Copy, Clone)]
pub struct Const<'a>(pub(crate) &'a ConstData<'a>);

impl<'a> Const<'a> {
    pub fn new_param(interner: ArenaInterner<'a>, p: ParamConst<'a>) -> Self {
        interner.intern_const(ty::ConstKind::Param(p))
    }
}

impl<'a> PartialEq for Const<'a> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}
impl<'a> Eq for Const<'a> {}

impl<'a> Hash for Const<'a> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0 as *const ConstData<'a>).hash(state);
    }
}

impl<'a> fmt::Debug for Const<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.internee.fmt(f)
    }
}

impl<'a> IntoKind for Const<'a> {
    type Kind = ty::ConstKind<ArenaInterner<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.0.internee
    }
}

impl<'a> Flags for Const<'a> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.flags
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.outer_exclusive_binder
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Const<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_const(*self)
    }
}

impl<'a> TypeSuperVisitable<ArenaInterner<'a>> for Const<'a> {
    fn super_visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        match self.kind() {
            ty::ConstKind::Unevaluated(uv) => uv.visit_with(visitor),
            ty::ConstKind::Value(v) => v.visit_with(visitor),
            ty::ConstKind::Expr(e) => e.visit_with(visitor),
            ty::ConstKind::Param(_)
            | ty::ConstKind::Infer(_)
            | ty::ConstKind::Bound(..)
            | ty::ConstKind::Placeholder(_)
            | ty::ConstKind::Error(_) => V::Result::output(),
        }
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Const<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        folder.try_fold_const(self)
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        folder.fold_const(self)
    }
}

impl<'a> TypeSuperFoldable<ArenaInterner<'a>> for Const<'a> {
    fn try_super_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        let kind = match self.kind() {
            ty::ConstKind::Unevaluated(uv) => ty::ConstKind::Unevaluated(uv.try_fold_with(folder)?),
            ty::ConstKind::Value(v) => ty::ConstKind::Value(v.try_fold_with(folder)?),
            ty::ConstKind::Expr(e) => ty::ConstKind::Expr(e.try_fold_with(folder)?),
            ty::ConstKind::Param(_)
            | ty::ConstKind::Infer(_)
            | ty::ConstKind::Bound(..)
            | ty::ConstKind::Placeholder(_)
            | ty::ConstKind::Error(_) => return Ok(self),
        };
        Ok(if kind == self.kind() {
            self
        } else {
            folder.cx().intern_const(kind)
        })
    }

    fn super_fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        let kind = match self.kind() {
            ty::ConstKind::Unevaluated(uv) => ty::ConstKind::Unevaluated(uv.fold_with(folder)),
            ty::ConstKind::Value(v) => ty::ConstKind::Value(v.fold_with(folder)),
            ty::ConstKind::Expr(e) => ty::ConstKind::Expr(e.fold_with(folder)),
            ty::ConstKind::Param(_)
            | ty::ConstKind::Infer(_)
            | ty::ConstKind::Bound(..)
            | ty::ConstKind::Placeholder(_)
            | ty::ConstKind::Error(_) => return self,
        };
        if kind == self.kind() {
            self
        } else {
            folder.cx().intern_const(kind)
        }
    }
}

impl<'a> Relate<ArenaInterner<'a>> for Const<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        relation.consts(a, b)
    }
}

impl<'a> inherent::Const<ArenaInterner<'a>> for Const<'a> {
    fn new_infer(interner: ArenaInterner<'a>, var: ty::InferConst) -> Self {
        interner.intern_const(ty::ConstKind::Infer(var))
    }

    fn new_var(interner: ArenaInterner<'a>, var: ty::ConstVid) -> Self {
        interner.intern_const(ty::ConstKind::Infer(ty::InferConst::Var(var)))
    }

    fn new_bound(
        interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        bound_const: ty::BoundConst<ArenaInterner<'a>>,
    ) -> Self {
        interner.intern_const(ty::ConstKind::Bound(
            BoundVarIndexKind::Bound(debruijn),
            bound_const,
        ))
    }

    fn new_anon_bound(
        interner: ArenaInterner<'a>,
        debruijn: DebruijnIndex,
        var: ty::BoundVar,
    ) -> Self {
        interner.intern_const(ty::ConstKind::Bound(
            BoundVarIndexKind::Bound(debruijn),
            ty::BoundConst::new(var),
        ))
    }

    fn new_canonical_bound(interner: ArenaInterner<'a>, var: ty::BoundVar) -> Self {
        interner.intern_const(ty::ConstKind::Bound(
            BoundVarIndexKind::Canonical,
            ty::BoundConst::new(var),
        ))
    }

    fn new_placeholder(
        interner: ArenaInterner<'a>,
        param: ty::PlaceholderConst<ArenaInterner<'a>>,
    ) -> Self {
        interner.intern_const(ty::ConstKind::Placeholder(param))
    }

    fn new_unevaluated(
        interner: ArenaInterner<'a>,
        uv: ty::UnevaluatedConst<ArenaInterner<'a>>,
    ) -> Self {
        interner.intern_const(ty::ConstKind::Unevaluated(uv))
    }

    fn new_expr(interner: ArenaInterner<'a>, expr: ExprConst<'a>) -> Self {
        interner.intern_const(ty::ConstKind::Expr(expr))
    }

    fn new_error(interner: ArenaInterner<'a>, guar: ErrorGuaranteed) -> Self {
        interner.intern_const(ty::ConstKind::Error(guar))
    }
}

// ---------------------------------------------------------------------------
// GenericArg<'a> & Term<'a>
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub enum GenericArg<'a> {
    Type(Ty<'a>),
    Lifetime(Region<'a>),
    Const(Const<'a>),
}

impl<'a> fmt::Debug for GenericArg<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenericArg::Type(t) => t.fmt(f),
            GenericArg::Lifetime(r) => r.fmt(f),
            GenericArg::Const(c) => c.fmt(f),
        }
    }
}

impl<'a> From<Ty<'a>> for GenericArg<'a> {
    #[inline]
    fn from(t: Ty<'a>) -> Self {
        GenericArg::Type(t)
    }
}

impl<'a> From<Region<'a>> for GenericArg<'a> {
    #[inline]
    fn from(r: Region<'a>) -> Self {
        GenericArg::Lifetime(r)
    }
}

impl<'a> From<Const<'a>> for GenericArg<'a> {
    #[inline]
    fn from(c: Const<'a>) -> Self {
        GenericArg::Const(c)
    }
}

impl<'a> From<Term<'a>> for GenericArg<'a> {
    #[inline]
    fn from(t: Term<'a>) -> Self {
        match t {
            Term::Ty(t) => GenericArg::Type(t),
            Term::Const(c) => GenericArg::Const(c),
        }
    }
}

impl<'a> IntoKind for GenericArg<'a> {
    type Kind = ty::GenericArgKind<ArenaInterner<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        match self {
            GenericArg::Type(t) => ty::GenericArgKind::Type(t),
            GenericArg::Lifetime(r) => ty::GenericArgKind::Lifetime(r),
            GenericArg::Const(c) => ty::GenericArgKind::Const(c),
        }
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for GenericArg<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        match self {
            GenericArg::Type(t) => t.visit_with(visitor),
            GenericArg::Lifetime(r) => r.visit_with(visitor),
            GenericArg::Const(c) => c.visit_with(visitor),
        }
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for GenericArg<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(match self {
            GenericArg::Type(t) => GenericArg::Type(t.try_fold_with(folder)?),
            GenericArg::Lifetime(r) => GenericArg::Lifetime(r.try_fold_with(folder)?),
            GenericArg::Const(c) => GenericArg::Const(c.try_fold_with(folder)?),
        })
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        match self {
            GenericArg::Type(t) => GenericArg::Type(t.fold_with(folder)),
            GenericArg::Lifetime(r) => GenericArg::Lifetime(r.fold_with(folder)),
            GenericArg::Const(c) => GenericArg::Const(c.fold_with(folder)),
        }
    }
}

impl<'a> Relate<ArenaInterner<'a>> for GenericArg<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        match (a, b) {
            (GenericArg::Type(a), GenericArg::Type(b)) => Ok(relation.relate(a, b)?.into()),
            (GenericArg::Lifetime(a), GenericArg::Lifetime(b)) => Ok(relation.relate(a, b)?.into()),
            (GenericArg::Const(a), GenericArg::Const(b)) => Ok(relation.relate(a, b)?.into()),
            _ => panic!("mismatched generic arg kinds: {a:?} vs {b:?}"),
        }
    }
}

impl<'a> inherent::GenericArg<ArenaInterner<'a>> for GenericArg<'a> {}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub enum Term<'a> {
    Ty(Ty<'a>),
    Const(Const<'a>),
}

impl<'a> fmt::Debug for Term<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Ty(t) => t.fmt(f),
            Term::Const(c) => c.fmt(f),
        }
    }
}

impl<'a> From<Ty<'a>> for Term<'a> {
    #[inline]
    fn from(t: Ty<'a>) -> Self {
        Term::Ty(t)
    }
}

impl<'a> From<Const<'a>> for Term<'a> {
    #[inline]
    fn from(c: Const<'a>) -> Self {
        Term::Const(c)
    }
}

impl<'a> IntoKind for Term<'a> {
    type Kind = ty::TermKind<ArenaInterner<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        match self {
            Term::Ty(t) => ty::TermKind::Ty(t),
            Term::Const(c) => ty::TermKind::Const(c),
        }
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Term<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        match self {
            Term::Ty(t) => t.visit_with(visitor),
            Term::Const(c) => c.visit_with(visitor),
        }
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Term<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(match self {
            Term::Ty(t) => Term::Ty(t.try_fold_with(folder)?),
            Term::Const(c) => Term::Const(c.try_fold_with(folder)?),
        })
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        match self {
            Term::Ty(t) => Term::Ty(t.fold_with(folder)),
            Term::Const(c) => Term::Const(c.fold_with(folder)),
        }
    }
}

impl<'a> Relate<ArenaInterner<'a>> for Term<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        match (a, b) {
            (Term::Ty(a), Term::Ty(b)) => Ok(relation.relate(a, b)?.into()),
            (Term::Const(a), Term::Const(b)) => Ok(relation.relate(a, b)?.into()),
            _ => panic!("mismatched term kinds: {a:?} vs {b:?}"),
        }
    }
}

impl<'a> inherent::Term<ArenaInterner<'a>> for Term<'a> {}

// ---------------------------------------------------------------------------
// Interned slice wrappers (all live in bumpalo::Bump; empty is const `&[]`)
// ---------------------------------------------------------------------------

macro_rules! define_arena_slice {
    ($name:ident, $elem:ty, $intern_fn:ident) => {
        #[derive(Copy, Clone, PartialEq, Eq, Hash)]
        pub struct $name<'a>(pub &'a [$elem]);

        impl<'a> Default for $name<'a> {
            #[inline]
            fn default() -> Self {
                Self(&[])
            }
        }

        impl<'a> fmt::Debug for $name<'a> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }

        impl<'a> SliceLike for $name<'a> {
            type Item = $elem;
            type IntoIter = std::iter::Copied<std::slice::Iter<'a, $elem>>;

            #[inline]
            fn iter(self) -> Self::IntoIter {
                self.0.iter().copied()
            }

            #[inline]
            fn as_slice(&self) -> &[Self::Item] {
                self.0
            }
        }

        impl<'a> $name<'a> {
            #[inline]
            pub fn as_arena_slice(self) -> &'a [$elem] {
                self.0
            }
        }
    };
}

macro_rules! impl_visitable_for_slice {
    ($name:ident) => {
        impl<'a> TypeVisitable<ArenaInterner<'a>> for $name<'a> {
            fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
                for item in self.0 {
                    ty::try_visit!(item.visit_with(visitor));
                }
                V::Result::output()
            }
        }
    };
}

macro_rules! impl_foldable_for_slice {
    ($name:ident, $intern_fn:ident) => {
        impl<'a> TypeFoldable<ArenaInterner<'a>> for $name<'a> {
            fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
                self,
                folder: &mut F,
            ) -> Result<Self, F::Error> {
                if self.0.is_empty() {
                    return Ok(self);
                }
                let mut changed = false;
                let mut out = Vec::with_capacity(self.0.len());
                for &item in self.0 {
                    let folded = item.try_fold_with(folder)?;
                    if folded != item {
                        changed = true;
                    }
                    out.push(folded);
                }
                if changed {
                    Ok(folder.cx().$intern_fn(&out))
                } else {
                    Ok(self)
                }
            }

            fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
                if self.0.is_empty() {
                    return self;
                }
                let mut changed = false;
                let mut out = Vec::with_capacity(self.0.len());
                for &item in self.0 {
                    let folded = item.fold_with(folder);
                    if folded != item {
                        changed = true;
                    }
                    out.push(folded);
                }
                if changed {
                    folder.cx().$intern_fn(&out)
                } else {
                    self
                }
            }
        }
    };
}

define_arena_slice!(GenericArgs, GenericArg<'a>, intern_args);
impl_visitable_for_slice!(GenericArgs);
impl_foldable_for_slice!(GenericArgs, intern_args);

impl<'a> Relate<ArenaInterner<'a>> for GenericArgs<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        let cx = relation.cx();
        if a.0.len() != b.0.len() {
            return Err(TypeError::Mismatch);
        }
        let mut out = Vec::with_capacity(a.0.len());
        for (&ga, &gb) in a.0.iter().zip(b.0.iter()) {
            out.push(relation.relate(ga, gb)?);
        }
        Ok(cx.intern_args(&out))
    }
}

impl<'a> inherent::GenericArgs<ArenaInterner<'a>> for GenericArgs<'a> {
    fn rebase_onto(
        self,
        interner: ArenaInterner<'a>,
        source_def_id: DefId,
        target: GenericArgs<'a>,
    ) -> GenericArgs<'a> {
        let source_count = interner.generics_of(source_def_id).count;
        let tail = &self.0[source_count..];
        if tail.is_empty() {
            return target;
        }
        let mut out = Vec::with_capacity(target.0.len() + tail.len());
        out.extend_from_slice(target.0);
        out.extend_from_slice(tail);
        interner.intern_args(&out)
    }

    fn type_at(self, i: usize) -> Ty<'a> {
        match self.0[i] {
            GenericArg::Type(t) => t,
            other => panic!("expected type at arg {i}, found {other:?}"),
        }
    }

    fn region_at(self, i: usize) -> Region<'a> {
        match self.0[i] {
            GenericArg::Lifetime(r) => r,
            other => panic!("expected region at arg {i}, found {other:?}"),
        }
    }

    fn const_at(self, i: usize) -> Const<'a> {
        match self.0[i] {
            GenericArg::Const(c) => c,
            other => panic!("expected const at arg {i}, found {other:?}"),
        }
    }

    fn identity_for_item(interner: ArenaInterner<'a>, def_id: DefId) -> GenericArgs<'a> {
        let params = interner.world().generics(def_id);
        let args: Vec<GenericArg<'a>> = params
            .iter()
            .map(|p| match p.kind {
                GenericParamKind::Type => <Ty<'a> as inherent::Ty<_>>::new_param(
                    interner,
                    ParamTy {
                        index: p.index,
                        name: Symbol(p.name.as_str()),
                    },
                )
                .into(),
                GenericParamKind::Lifetime => Region::new_early_param(EarlyParamRegion {
                    index: p.index,
                    name: Symbol(p.name.as_str()),
                })
                .into(),
                GenericParamKind::Const => Const::new_param(
                    interner,
                    ParamConst {
                        index: p.index,
                        name: Symbol(p.name.as_str()),
                    },
                )
                .into(),
            })
            .collect();
        interner.intern_args(&args)
    }

    fn extend_with_error(
        interner: ArenaInterner<'a>,
        def_id: DefId,
        original_args: &[GenericArg<'a>],
    ) -> GenericArgs<'a> {
        let params = interner.world().generics(def_id);
        let mut out = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            if let Some(&arg) = original_args.get(i) {
                out.push(arg);
            } else {
                let err_arg = match p.kind {
                    GenericParamKind::Type => {
                        <Ty<'a> as inherent::Ty<_>>::new_error(interner, ErrorGuaranteed).into()
                    }
                    GenericParamKind::Lifetime => Region::new_error(ErrorGuaranteed).into(),
                    GenericParamKind::Const => {
                        <Const<'a> as inherent::Const<_>>::new_error(interner, ErrorGuaranteed)
                            .into()
                    }
                };
                out.push(err_arg);
            }
        }
        interner.intern_args(&out)
    }

    fn split_closure_args(self) -> ty::ClosureArgsParts<ArenaInterner<'a>> {
        use inherent::GenericArg as _;
        match self.0 {
            [
                parent_args @ ..,
                closure_kind_ty,
                closure_sig_as_fn_ptr_ty,
                tupled_upvars_ty,
            ] => ty::ClosureArgsParts {
                parent_args,
                closure_kind_ty: closure_kind_ty.expect_ty(),
                closure_sig_as_fn_ptr_ty: closure_sig_as_fn_ptr_ty.expect_ty(),
                tupled_upvars_ty: tupled_upvars_ty.expect_ty(),
            },
            _ => panic!("invalid closure args: {self:?}"),
        }
    }

    fn split_coroutine_closure_args(self) -> ty::CoroutineClosureArgsParts<ArenaInterner<'a>> {
        use inherent::GenericArg as _;
        match self.0 {
            [
                parent_args @ ..,
                closure_kind_ty,
                signature_parts_ty,
                tupled_upvars_ty,
                coroutine_captures_by_ref_ty,
            ] => ty::CoroutineClosureArgsParts {
                parent_args,
                closure_kind_ty: closure_kind_ty.expect_ty(),
                signature_parts_ty: signature_parts_ty.expect_ty(),
                tupled_upvars_ty: tupled_upvars_ty.expect_ty(),
                coroutine_captures_by_ref_ty: coroutine_captures_by_ref_ty.expect_ty(),
            },
            _ => panic!("invalid coroutine closure args: {self:?}"),
        }
    }

    fn split_coroutine_args(self) -> ty::CoroutineArgsParts<ArenaInterner<'a>> {
        use inherent::GenericArg as _;
        match self.0 {
            [
                parent_args @ ..,
                kind_ty,
                resume_ty,
                yield_ty,
                return_ty,
                tupled_upvars_ty,
            ] => ty::CoroutineArgsParts {
                parent_args,
                kind_ty: kind_ty.expect_ty(),
                resume_ty: resume_ty.expect_ty(),
                yield_ty: yield_ty.expect_ty(),
                return_ty: return_ty.expect_ty(),
                tupled_upvars_ty: tupled_upvars_ty.expect_ty(),
            },
            _ => panic!("invalid coroutine args: {self:?}"),
        }
    }
}

define_arena_slice!(Tys, Ty<'a>, intern_tys);
impl_visitable_for_slice!(Tys);
impl_foldable_for_slice!(Tys, intern_tys);

define_arena_slice!(FnInputTys, Ty<'a>, intern_fn_input_tys);
impl_visitable_for_slice!(FnInputTys);

impl<'a> inherent::Tys<ArenaInterner<'a>> for Tys<'a> {
    fn inputs(self) -> FnInputTys<'a> {
        FnInputTys(&self.0[..self.0.len().saturating_sub(1)])
    }

    fn output(self) -> Ty<'a> {
        *self.0.last().expect("FnSig Tys must have output")
    }
}

define_arena_slice!(
    BoundVarKinds,
    ty::BoundVariableKind<ArenaInterner<'a>>,
    intern_bound_var_kinds
);

impl<'a> inherent::BoundVarKinds<ArenaInterner<'a>> for BoundVarKinds<'a> {
    fn from_vars(
        cx: ArenaInterner<'a>,
        iter: impl IntoIterator<Item = ty::BoundVariableKind<ArenaInterner<'a>>>,
    ) -> Self {
        let v: Vec<_> = iter.into_iter().collect();
        cx.intern_bound_var_kinds(&v)
    }
}

define_arena_slice!(
    CanonicalVarKinds,
    ty::CanonicalVarKind<ArenaInterner<'a>>,
    intern_canonical_var_kinds
);

define_arena_slice!(
    PredefinedOpaques,
    (ty::OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>),
    intern_predefined_opaques
);
impl_visitable_for_slice!(PredefinedOpaques);
impl_foldable_for_slice!(PredefinedOpaques, intern_predefined_opaques);

define_arena_slice!(LocalDefIds, DefId, intern_local_def_ids);
impl_visitable_for_slice!(LocalDefIds);

define_arena_slice!(PatList, Pat<'a>, intern_pat_list);
impl_visitable_for_slice!(PatList);
impl_foldable_for_slice!(PatList, intern_pat_list);

define_arena_slice!(Consts, Const<'a>, intern_consts);
impl_visitable_for_slice!(Consts);
impl_foldable_for_slice!(Consts, intern_consts);

define_arena_slice!(
    RegionAssumptions,
    ty::OutlivesPredicate<ArenaInterner<'a>, GenericArg<'a>>,
    intern_region_assumptions
);
impl_visitable_for_slice!(RegionAssumptions);
impl_foldable_for_slice!(RegionAssumptions, intern_region_assumptions);

define_arena_slice!(
    BoundExistentialPredicates,
    Binder<'a, ty::ExistentialPredicate<ArenaInterner<'a>>>,
    intern_bound_existential_predicates
);
impl_visitable_for_slice!(BoundExistentialPredicates);
impl_foldable_for_slice!(
    BoundExistentialPredicates,
    intern_bound_existential_predicates
);

impl<'a> inherent::BoundExistentialPredicates<ArenaInterner<'a>>
    for BoundExistentialPredicates<'a>
{
    fn principal_def_id(self) -> Option<DefId> {
        self.principal().map(|tr| tr.skip_binder().def_id)
    }

    fn principal(self) -> Option<Binder<'a, ty::ExistentialTraitRef<ArenaInterner<'a>>>> {
        self.0.first().and_then(|first| {
            first
                .map_bound(|ep| match ep {
                    ty::ExistentialPredicate::Trait(tr) => Some(tr),
                    _ => None,
                })
                .transpose()
        })
    }

    fn auto_traits(self) -> impl IntoIterator<Item = DefId> {
        self.0.iter().filter_map(|p| match p.skip_binder() {
            ty::ExistentialPredicate::AutoTrait(did) => Some(did),
            _ => None,
        })
    }

    fn projection_bounds(
        self,
    ) -> impl IntoIterator<Item = Binder<'a, ty::ExistentialProjection<ArenaInterner<'a>>>> {
        self.0.iter().filter_map(|p| {
            p.map_bound(|ep| match ep {
                ty::ExistentialPredicate::Projection(proj) => Some(proj),
                _ => None,
            })
            .transpose()
        })
    }
}

impl<'a> Relate<ArenaInterner<'a>> for BoundExistentialPredicates<'a> {
    fn relate<R: TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> RelateResult<ArenaInterner<'a>, Self> {
        if a.0.len() != b.0.len() {
            return Err(TypeError::ExistentialMismatch(ExpectedFound::new(a, b)));
        }
        let mut out = Vec::with_capacity(a.0.len());
        for (&pa, &pb) in a.0.iter().zip(b.0.iter()) {
            let related = match (pa.skip_binder(), pb.skip_binder()) {
                (ty::ExistentialPredicate::Trait(ta), ty::ExistentialPredicate::Trait(tb)) => pa
                    .rebind(ty::ExistentialPredicate::Trait(
                        relation.relate(pa.rebind(ta), pb.rebind(tb))?.skip_binder(),
                    )),
                (
                    ty::ExistentialPredicate::Projection(xa),
                    ty::ExistentialPredicate::Projection(xb),
                ) => pa.rebind(ty::ExistentialPredicate::Projection(
                    relation.relate(pa.rebind(xa), pb.rebind(xb))?.skip_binder(),
                )),
                (
                    ty::ExistentialPredicate::AutoTrait(aa),
                    ty::ExistentialPredicate::AutoTrait(ab),
                ) if aa == ab => pa,
                _ => return Err(TypeError::ExistentialMismatch(ExpectedFound::new(a, b))),
            };
            out.push(related);
        }
        Ok(relation.cx().intern_bound_existential_predicates(&out))
    }
}

// ---------------------------------------------------------------------------
// Predicate<'a>, Clause<'a>, Clauses<'a>, ParamEnv<'a>
// ---------------------------------------------------------------------------

pub type PredicateData<'a> = WithCachedTypeInfo<Binder<'a, PredicateKind<'a>>>;

#[derive(Copy, Clone)]
pub struct Predicate<'a>(pub(crate) &'a PredicateData<'a>);

impl<'a> PartialEq for Predicate<'a> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}
impl<'a> Eq for Predicate<'a> {}

impl<'a> Hash for Predicate<'a> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0 as *const PredicateData<'a>).hash(state);
    }
}

impl<'a> fmt::Debug for Predicate<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.internee.fmt(f)
    }
}

impl<'a> IntoKind for Predicate<'a> {
    type Kind = Binder<'a, PredicateKind<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.0.internee
    }
}

impl<'a> Flags for Predicate<'a> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.flags
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.outer_exclusive_binder
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Predicate<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_predicate(*self)
    }
}

impl<'a> TypeSuperVisitable<ArenaInterner<'a>> for Predicate<'a> {
    fn super_visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.kind().visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Predicate<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        folder.try_fold_predicate(self)
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        folder.fold_predicate(self)
    }
}

impl<'a> TypeSuperFoldable<ArenaInterner<'a>> for Predicate<'a> {
    fn try_super_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        let kind = self.kind().try_fold_with(folder)?;
        Ok(folder.cx().intern_predicate(kind))
    }

    fn super_fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        let kind = self.kind().fold_with(folder);
        folder.cx().intern_predicate(kind)
    }
}

impl<'a> Elaboratable<ArenaInterner<'a>> for Predicate<'a> {
    fn predicate(&self) -> Predicate<'a> {
        *self
    }

    fn child(&self, clause: Clause<'a>) -> Self {
        clause.0
    }

    fn child_with_derived_cause(
        &self,
        clause: Clause<'a>,
        _span: crate::def_id::Span,
        _parent_trait_pred: Binder<'a, TraitPredicate<'a>>,
        _index: usize,
    ) -> Self {
        clause.0
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, PredicateKind<'a>> for Predicate<'a> {
    fn upcast_from(from: PredicateKind<'a>, cx: ArenaInterner<'a>) -> Self {
        Binder::dummy(from).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, PredicateKind<'a>>> for Predicate<'a> {
    fn upcast_from(from: Binder<'a, PredicateKind<'a>>, cx: ArenaInterner<'a>) -> Self {
        cx.intern_predicate(from)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ClauseKind<'a>> for Predicate<'a> {
    fn upcast_from(from: ClauseKind<'a>, cx: ArenaInterner<'a>) -> Self {
        Binder::dummy(PredicateKind::Clause(from)).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, ClauseKind<'a>>> for Predicate<'a> {
    fn upcast_from(from: Binder<'a, ClauseKind<'a>>, cx: ArenaInterner<'a>) -> Self {
        from.map_bound(PredicateKind::Clause).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Clause<'a>> for Predicate<'a> {
    fn upcast_from(from: Clause<'a>, _cx: ArenaInterner<'a>) -> Self {
        from.0
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, NormalizesTo<'a>> for Predicate<'a> {
    fn upcast_from(from: NormalizesTo<'a>, cx: ArenaInterner<'a>) -> Self {
        PredicateKind::NormalizesTo(from).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, TraitRef<'a>> for Predicate<'a> {
    fn upcast_from(from: TraitRef<'a>, cx: ArenaInterner<'a>) -> Self {
        Binder::dummy(from).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, TraitRef<'a>>> for Predicate<'a> {
    fn upcast_from(from: Binder<'a, TraitRef<'a>>, cx: ArenaInterner<'a>) -> Self {
        from.map_bound(|trait_ref| TraitPredicate {
            trait_ref,
            polarity: PredicatePolarity::Positive,
        })
        .upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, TraitPredicate<'a>> for Predicate<'a> {
    fn upcast_from(from: TraitPredicate<'a>, cx: ArenaInterner<'a>) -> Self {
        PredicateKind::Clause(ClauseKind::Trait(from)).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, TraitPredicate<'a>>> for Predicate<'a> {
    fn upcast_from(from: Binder<'a, TraitPredicate<'a>>, cx: ArenaInterner<'a>) -> Self {
        from.map_bound(|tp| PredicateKind::Clause(ClauseKind::Trait(tp)))
            .upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ProjectionPredicate<'a>> for Predicate<'a> {
    fn upcast_from(from: ProjectionPredicate<'a>, cx: ArenaInterner<'a>) -> Self {
        PredicateKind::Clause(ClauseKind::Projection(from)).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, ProjectionPredicate<'a>>> for Predicate<'a> {
    fn upcast_from(from: Binder<'a, ProjectionPredicate<'a>>, cx: ArenaInterner<'a>) -> Self {
        from.map_bound(|pp| PredicateKind::Clause(ClauseKind::Projection(pp)))
            .upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ty::OutlivesPredicate<ArenaInterner<'a>, Ty<'a>>>
    for Predicate<'a>
{
    fn upcast_from(
        from: ty::OutlivesPredicate<ArenaInterner<'a>, Ty<'a>>,
        cx: ArenaInterner<'a>,
    ) -> Self {
        PredicateKind::Clause(ClauseKind::TypeOutlives(from)).upcast(cx)
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ty::OutlivesPredicate<ArenaInterner<'a>, Region<'a>>>
    for Predicate<'a>
{
    fn upcast_from(
        from: ty::OutlivesPredicate<ArenaInterner<'a>, Region<'a>>,
        cx: ArenaInterner<'a>,
    ) -> Self {
        PredicateKind::Clause(ClauseKind::RegionOutlives(from)).upcast(cx)
    }
}

impl<'a> inherent::Predicate<ArenaInterner<'a>> for Predicate<'a> {
    fn as_clause(self) -> Option<Clause<'a>> {
        match self.kind().skip_binder() {
            PredicateKind::Clause(_) => Some(Clause(self)),
            _ => None,
        }
    }
}

/// Clause: a `Predicate<'a>` guaranteed to wrap `PredicateKind::Clause(..)`.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Clause<'a>(pub Predicate<'a>);

impl<'a> fmt::Debug for Clause<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<'a> IntoKind for Clause<'a> {
    type Kind = Binder<'a, ClauseKind<'a>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.0.kind().map_bound(|pk| match pk {
            PredicateKind::Clause(ck) => ck,
            other => panic!("expected Clause inside Clause wrapper, found {other:?}"),
        })
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Clause<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.0.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Clause<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(Clause(self.0.try_fold_with(folder)?))
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        Clause(self.0.fold_with(folder))
    }
}

impl<'a> Elaboratable<ArenaInterner<'a>> for Clause<'a> {
    fn predicate(&self) -> Predicate<'a> {
        self.0
    }

    fn child(&self, clause: Clause<'a>) -> Self {
        clause
    }

    fn child_with_derived_cause(
        &self,
        clause: Clause<'a>,
        _span: crate::def_id::Span,
        _parent_trait_pred: Binder<'a, TraitPredicate<'a>>,
        _index: usize,
    ) -> Self {
        clause
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ClauseKind<'a>> for Clause<'a> {
    fn upcast_from(from: ClauseKind<'a>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, ClauseKind<'a>>> for Clause<'a> {
    fn upcast_from(from: Binder<'a, ClauseKind<'a>>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, TraitRef<'a>> for Clause<'a> {
    fn upcast_from(from: TraitRef<'a>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, TraitRef<'a>>> for Clause<'a> {
    fn upcast_from(from: Binder<'a, TraitRef<'a>>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, TraitPredicate<'a>> for Clause<'a> {
    fn upcast_from(from: TraitPredicate<'a>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, TraitPredicate<'a>>> for Clause<'a> {
    fn upcast_from(from: Binder<'a, TraitPredicate<'a>>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, ProjectionPredicate<'a>> for Clause<'a> {
    fn upcast_from(from: ProjectionPredicate<'a>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> UpcastFrom<ArenaInterner<'a>, Binder<'a, ProjectionPredicate<'a>>> for Clause<'a> {
    fn upcast_from(from: Binder<'a, ProjectionPredicate<'a>>, cx: ArenaInterner<'a>) -> Self {
        Clause(from.upcast(cx))
    }
}

impl<'a> inherent::Clause<ArenaInterner<'a>> for Clause<'a> {
    #[inline]
    fn as_predicate(self) -> Predicate<'a> {
        self.0
    }

    fn instantiate_supertrait(
        self,
        cx: ArenaInterner<'a>,
        trait_ref: Binder<'a, TraitRef<'a>>,
    ) -> Self {
        let bound_pred = self.kind();
        let pred_bound_vars = bound_pred.bound_vars();
        let trait_bound_vars = trait_ref.bound_vars();
        let shifted = if trait_bound_vars.is_empty() {
            bound_pred.skip_binder()
        } else {
            cx.shift_bound_var_indices(trait_bound_vars.len(), bound_pred.skip_binder())
        };
        let instantiated = EarlyBinder::bind(shifted)
            .instantiate(cx, trait_ref.skip_binder().args)
            .skip_norm_wip();
        let mut combined_vars = Vec::with_capacity(trait_bound_vars.len() + pred_bound_vars.len());
        combined_vars.extend(trait_bound_vars.iter());
        combined_vars.extend(pred_bound_vars.iter());
        let bound_vars = cx.intern_bound_var_kinds(&combined_vars);
        let pred: Predicate<'a> =
            Binder::bind_with_vars(PredicateKind::Clause(instantiated), bound_vars).upcast(cx);
        Clause(pred)
    }
}

/// Interned slice of clauses with cached `TypeFlags` and `outer_exclusive_binder`.
pub struct ClausesData<'a> {
    pub clauses: &'a [Clause<'a>],
    pub flags: TypeFlags,
    pub outer_exclusive_binder: DebruijnIndex,
}

#[derive(Copy, Clone)]
pub struct Clauses<'a>(pub(crate) &'a ClausesData<'a>);

impl<'a> PartialEq for Clauses<'a> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.clauses == other.0.clauses
    }
}
impl<'a> Eq for Clauses<'a> {}

impl<'a> Hash for Clauses<'a> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.clauses.hash(state);
    }
}

impl<'a> fmt::Debug for Clauses<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.clauses.fmt(f)
    }
}

impl<'a> Flags for Clauses<'a> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.flags
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.outer_exclusive_binder
    }
}

impl<'a> SliceLike for Clauses<'a> {
    type Item = Clause<'a>;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, Clause<'a>>>;

    #[inline]
    fn iter(self) -> Self::IntoIter {
        self.0.clauses.iter().copied()
    }

    #[inline]
    fn as_slice(&self) -> &[Self::Item] {
        self.0.clauses
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Clauses<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_clauses(*self)
    }
}

impl<'a> TypeSuperVisitable<ArenaInterner<'a>> for Clauses<'a> {
    fn super_visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        for c in self.0.clauses {
            ty::try_visit!(c.visit_with(visitor));
        }
        V::Result::output()
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Clauses<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        folder.try_fold_clauses(self)
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        folder.fold_clauses(self)
    }
}

impl<'a> TypeSuperFoldable<ArenaInterner<'a>> for Clauses<'a> {
    fn try_super_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        if self.0.clauses.is_empty() {
            return Ok(self);
        }
        let mut changed = false;
        let mut out = Vec::with_capacity(self.0.clauses.len());
        for &c in self.0.clauses {
            let folded = c.try_fold_with(folder)?;
            if folded != c {
                changed = true;
            }
            out.push(folded);
        }
        if changed {
            Ok(folder.cx().intern_clauses(&out))
        } else {
            Ok(self)
        }
    }

    fn super_fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        if self.0.clauses.is_empty() {
            return self;
        }
        let mut changed = false;
        let mut out = Vec::with_capacity(self.0.clauses.len());
        for &c in self.0.clauses {
            let folded = c.fold_with(folder);
            if folded != c {
                changed = true;
            }
            out.push(folded);
        }
        if changed {
            folder.cx().intern_clauses(&out)
        } else {
            self
        }
    }
}

impl<'a> inherent::Clauses<ArenaInterner<'a>> for Clauses<'a> {}

/// `ParamEnv<'a>` holding elaborated caller bounds.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParamEnv<'a> {
    pub clauses: Clauses<'a>,
}

impl<'a> ParamEnv<'a> {
    pub fn empty(cx: ArenaInterner<'a>) -> Self {
        Self {
            clauses: cx.empty_clauses(),
        }
    }

    pub fn new(cx: ArenaInterner<'a>, clauses: &[Clause<'a>]) -> Self {
        let elaborated: Vec<Clause<'a>> =
            ty::elaborate::elaborate(cx, clauses.iter().copied()).collect();
        Self {
            clauses: cx.intern_clauses(&elaborated),
        }
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ParamEnv<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.clauses.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ParamEnv<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(ParamEnv {
            clauses: self.clauses.try_fold_with(folder)?,
        })
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        ParamEnv {
            clauses: self.clauses.fold_with(folder),
        }
    }
}

impl<'a> inherent::ParamEnv<ArenaInterner<'a>> for ParamEnv<'a> {
    fn caller_bounds(self) -> impl SliceLike<Item = Clause<'a>> {
        self.clauses
    }
}

// ---------------------------------------------------------------------------
// ExternalConstraints<'a> — Copy handle to drop-tracked ExternalConstraintsData
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
pub struct ExternalConstraints<'a>(pub(crate) &'a ExternalConstraintsData<ArenaInterner<'a>>);

impl<'a> Deref for ExternalConstraints<'a> {
    type Target = ExternalConstraintsData<ArenaInterner<'a>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<'a> PartialEq for ExternalConstraints<'a> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0) || *self.0 == *other.0
    }
}
impl<'a> Eq for ExternalConstraints<'a> {}

impl<'a> Hash for ExternalConstraints<'a> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<'a> fmt::Debug for ExternalConstraints<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ExternalConstraints<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.0.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ExternalConstraints<'a> {
    fn try_fold_with<F: FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        let folded = self.0.clone().try_fold_with(folder)?;
        Ok(folder.cx().mk_external_constraints(folded))
    }

    fn fold_with<F: TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        let folded = self.0.clone().fold_with(folder);
        folder.cx().mk_external_constraints(folded)
    }
}

// ---------------------------------------------------------------------------
// IrPrint impls for ArenaInterner<'a>
// ---------------------------------------------------------------------------

impl<'a> IrPrint<AliasTy<'a>> for ArenaInterner<'a> {
    fn print(t: &AliasTy<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "Alias({:?}, {:?})", t.kind, t.args)
    }
    fn print_debug(t: &AliasTy<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<AliasTerm<'a>> for ArenaInterner<'a> {
    fn print(t: &AliasTerm<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "AliasTerm({:?}, {:?})", t.kind, t.args)
    }
    fn print_debug(t: &AliasTerm<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<TraitRef<'a>> for ArenaInterner<'a> {
    fn print(t: &TraitRef<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            fmt,
            "{:?}: Trait({:?}, {:?})",
            t.args.0.first(),
            t.def_id,
            t.args
        )
    }
    fn print_debug(t: &TraitRef<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<TraitPredicate<'a>> for ArenaInterner<'a> {
    fn print(t: &TraitPredicate<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "{:?}({:?})", t.polarity, t.trait_ref)
    }
    fn print_debug(t: &TraitPredicate<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::HostEffectPredicate<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(
        t: &ty::HostEffectPredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(fmt, "HostEffect({:?})", t.trait_ref)
    }
    fn print_debug(
        t: &ty::HostEffectPredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::ExistentialTraitRef<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(
        t: &ty::ExistentialTraitRef<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(fmt, "ExistentialTrait({:?}, {:?})", t.def_id, t.args)
    }
    fn print_debug(
        t: &ty::ExistentialTraitRef<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::ExistentialProjection<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(
        t: &ty::ExistentialProjection<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(
            fmt,
            "ExistentialProj({:?}, {:?} = {:?})",
            t.def_id, t.args, t.term
        )
    }
    fn print_debug(
        t: &ty::ExistentialProjection<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ProjectionPredicate<'a>> for ArenaInterner<'a> {
    fn print(t: &ProjectionPredicate<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "{:?} == {:?}", t.projection_term, t.term)
    }
    fn print_debug(t: &ProjectionPredicate<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<NormalizesTo<'a>> for ArenaInterner<'a> {
    fn print(t: &NormalizesTo<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "{:?} normalizes-to {:?}", t.alias, t.term)
    }
    fn print_debug(t: &NormalizesTo<'a>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::SubtypePredicate<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(
        t: &ty::SubtypePredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(fmt, "{:?} <: {:?}", t.a, t.b)
    }
    fn print_debug(
        t: &ty::SubtypePredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::CoercePredicate<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(
        t: &ty::CoercePredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(fmt, "{:?} -> {:?}", t.a, t.b)
    }
    fn print_debug(
        t: &ty::CoercePredicate<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::FnSig<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(t: &ty::FnSig<ArenaInterner<'a>>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(fmt, "fn({:?}) -> {:?}", t.inputs(), t.output())
    }
    fn print_debug(t: &ty::FnSig<ArenaInterner<'a>>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        Self::print(t, fmt)
    }
}

impl<'a> IrPrint<ty::PatternKind<ArenaInterner<'a>>> for ArenaInterner<'a> {
    fn print(t: &ty::PatternKind<ArenaInterner<'a>>, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            ty::PatternKind::Range { start, end } => write!(fmt, "{start:?}..={end:?}"),
            ty::PatternKind::NotNull => write!(fmt, "!null"),
            ty::PatternKind::Or(list) => write!(fmt, "Or({list:?})"),
        }
    }
    fn print_debug(
        t: &ty::PatternKind<ArenaInterner<'a>>,
        fmt: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        Self::print(t, fmt)
    }
}
