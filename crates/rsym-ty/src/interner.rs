//! Ephemeral per-query `QueryArena` + `ArenaInterner<'a>` implementing `rustc_type_ir::Interner`.
//!
//! Architecture:
//! - `QueryArena` owns a single `bumpalo::Bump`.
//! - `QueryArena::enter(&self, world, |cx| ...)` creates a stack-scoped `QueryCtx<'a>` with
//!   per-query deduplication tables (`hashbrown::HashTable`), an ephemeral `GlobalCache`,
//!   and a drop-tracked `ExternalConstraintArena` (for `ExternalConstraintsData`, which holds `Vec`s).
//! - Every `Ty<'a>`, `Predicate<'a>`, `Const<'a>`, and slice lives strictly inside `'a` with
//!   a compile-time `const { assert!(!std::mem::needs_drop::<T>()) }` guard on bump allocations.
//! - HRTB `for<'a> FnOnce(ArenaInterner<'a>) -> R` statically forbids any arena reference from
//!   escaping `enter()`; when `enter()` returns, `QueryCtx` drops cleanly, and `drop(arena)`
//!   releases 100% of query memory back to `mimalloc`.

use std::cell::RefCell;
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::ptr::NonNull;

use bumpalo::Bump;
use hashbrown::HashTable;
use ra_ap_rustc_ast_ir::Movability;
use ra_ap_rustc_ast_ir::visit::VisitorResult;
use ra_ap_rustc_index::bit_set::DenseBitSet;
use ra_ap_rustc_type_ir as ty;
use ra_ap_rustc_type_ir::inherent::{self, IntoKind, SliceLike};
use ra_ap_rustc_type_ir::lang_items::{
    SolverAdtLangItem, SolverProjectionLangItem, SolverTraitLangItem,
};
use ra_ap_rustc_type_ir::search_graph;
use ra_ap_rustc_type_ir::solve::{CanonicalInput, ExternalConstraintsData, QueryResult, inspect};
use ra_ap_rustc_type_ir::{
    BoundVarIndexKind, CanonicalParamEnvCacheEntry, CollectAndApply, DebruijnIndex, EarlyBinder,
    FlagComputation, Interner, TypeFlags, TypeFoldable, TypeFolder, TypeSuperFoldable,
    TypeVisitableExt, Upcast, WithCachedTypeInfo,
};
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::def_id::{
    AdtDef, AllocId, DefId, EarlyParamRegion, ErrorGuaranteed, ExprConst, Features, GenericsOf,
    LateParamRegion, ParamConst, ParamTy, Pat, Safety, ScalarInt, Span, Symbol, ValTree,
    ValueConst,
};
use crate::types::{
    AliasTerm, AliasTy, Binder, BoundExistentialPredicates, BoundVarKinds, CanonicalVarKinds,
    Clause, ClauseKind, Clauses, ClausesData, Const, Consts, ExternalConstraints, FnInputTys,
    GenericArg, GenericArgs, LocalDefIds, ParamEnv, PatList, PredefinedOpaques, Predicate,
    PredicateKind, ProjectionPredicate, Region, RegionAssumptions, Term, TraitPredicate, TraitRef,
    Ty, Tys,
};
use crate::world::{
    DefRecord, ImplSelfKey, SolverWorld, WorldArg, WorldClause, WorldRegion, WorldTraitRef, WorldTy,
};

#[inline]
fn fx_hash<T: Hash + ?Sized>(val: &T) -> u64 {
    FxBuildHasher.hash_one(val)
}

/// Allocate a non-Drop value in `bumpalo::Bump`, statically verified at compile time.
#[inline]
fn bump_alloc_copy<T>(bump: &Bump, val: T) -> &T {
    const {
        assert!(
            !std::mem::needs_drop::<T>(),
            "only !needs_drop types may be allocated directly into bumpalo::Bump"
        );
    }
    bump.alloc(val)
}

/// Allocate a `Copy` slice in `bumpalo::Bump`, statically verified at compile time.
#[inline]
fn bump_alloc_slice<'a, T: Copy>(bump: &'a Bump, slice: &[T]) -> &'a [T] {
    const {
        assert!(
            !std::mem::needs_drop::<T>(),
            "only !needs_drop slices may be allocated directly into bumpalo::Bump"
        );
    }
    if slice.is_empty() {
        return &[];
    }
    bump.alloc_slice_copy(slice)
}

/// Drop-tracked arena for `ExternalConstraintsData` (which contains heap `Vec`s!).
///
/// Using raw `Box::into_raw` pointers guarantees pointer stability for the lifetime `'a`
/// of `QueryArena::enter` and ensures every inner `Vec` is properly dropped when `QueryCtx` drops.
struct ExternalConstraintArena<'a> {
    owned: Vec<*mut ExternalConstraintsData<ArenaInterner<'a>>>,
    dedup: HashTable<&'a ExternalConstraintsData<ArenaInterner<'a>>>,
}

impl<'a> Default for ExternalConstraintArena<'a> {
    fn default() -> Self {
        Self {
            owned: Vec::new(),
            dedup: HashTable::new(),
        }
    }
}

impl<'a> ExternalConstraintArena<'a> {
    fn intern(
        &mut self,
        data: ExternalConstraintsData<ArenaInterner<'a>>,
    ) -> ExternalConstraints<'a> {
        let hash = fx_hash(&data);
        if let Some(&existing) = self.dedup.find(hash, |&entry| *entry == data) {
            return ExternalConstraints(existing);
        }
        let raw = Box::into_raw(Box::new(data));
        self.owned.push(raw);
        // SAFETY: `raw` points to a heap allocation owned by `self.owned` which is never
        // mutated or freed until `ExternalConstraintArena::drop` runs AFTER `'a` ends.
        let r: &'a ExternalConstraintsData<ArenaInterner<'a>> = unsafe { &*raw };
        self.dedup.insert_unique(hash, r, |&entry| fx_hash(entry));
        ExternalConstraints(r)
    }
}

impl<'a> Drop for ExternalConstraintArena<'a> {
    fn drop(&mut self) {
        self.dedup.clear();
        for ptr in self.owned.drain(..) {
            // SAFETY: every pointer in `self.owned` came from `Box::into_raw` and `'a` has ended.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

/// Per-query deduplication tables for all bump-allocated IR nodes.
struct InternerTables<'a> {
    tys: HashTable<Ty<'a>>,
    consts: HashTable<Const<'a>>,
    predicates: HashTable<Predicate<'a>>,
    clauses: HashTable<Clauses<'a>>,
    args: HashTable<GenericArgs<'a>>,
    ty_slices: HashTable<Tys<'a>>,
    bound_var_kinds: HashTable<BoundVarKinds<'a>>,
    canonical_var_kinds: HashTable<CanonicalVarKinds<'a>>,
    predefined_opaques: HashTable<PredefinedOpaques<'a>>,
    local_def_ids: HashTable<LocalDefIds<'a>>,
    pat_lists: HashTable<PatList<'a>>,
    const_slices: HashTable<Consts<'a>>,
    region_assumptions: HashTable<RegionAssumptions<'a>>,
    existential_preds: HashTable<BoundExistentialPredicates<'a>>,
    pats: HashTable<Pat<'a>>,
    valtrees: HashTable<ValTree<'a>>,
    empty_clauses: Option<Clauses<'a>>,
    external_constraints: ExternalConstraintArena<'a>,
}

impl<'a> Default for InternerTables<'a> {
    fn default() -> Self {
        Self {
            tys: HashTable::new(),
            consts: HashTable::new(),
            predicates: HashTable::new(),
            clauses: HashTable::new(),
            args: HashTable::new(),
            ty_slices: HashTable::new(),
            bound_var_kinds: HashTable::new(),
            canonical_var_kinds: HashTable::new(),
            predefined_opaques: HashTable::new(),
            local_def_ids: HashTable::new(),
            pat_lists: HashTable::new(),
            const_slices: HashTable::new(),
            region_assumptions: HashTable::new(),
            existential_preds: HashTable::new(),
            pats: HashTable::new(),
            valtrees: HashTable::new(),
            empty_clauses: None,
            external_constraints: ExternalConstraintArena::default(),
        }
    }
}

/// Stack-scoped per-query state (caches + dedup tables) tied to an ephemeral `QueryArena`.
pub struct QueryCtx<'a> {
    world: &'a SolverWorld,
    bump: &'a Bump,
    tables: RefCell<InternerTables<'a>>,
    global_cache: RefCell<search_graph::GlobalCache<ArenaInterner<'a>>>,
    param_env_cache:
        RefCell<FxHashMap<ParamEnv<'a>, CanonicalParamEnvCacheEntry<ArenaInterner<'a>>>>,
}

impl<'a> QueryCtx<'a> {
    fn new(world: &'a SolverWorld, bump: &'a Bump) -> Self {
        Self {
            world,
            bump,
            tables: RefCell::new(InternerTables::default()),
            global_cache: RefCell::new(search_graph::GlobalCache::new()),
            param_env_cache: RefCell::new(FxHashMap::default()),
        }
    }
}

/// Ephemeral per-query memory arena. Drop this to free 100% of query IR memory.
pub struct QueryArena {
    bump: Bump,
}

impl QueryArena {
    pub fn new() -> Self {
        Self { bump: Bump::new() }
    }

    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bump: Bump::with_capacity(bytes),
        }
    }

    /// Bytes currently allocated inside this query's `bumpalo::Bump`.
    pub fn allocated_bytes(&self) -> usize {
        self.bump.allocated_bytes()
    }

    /// Enter a scoped solver query with a fresh `ArenaInterner<'a>`.
    ///
    /// The HRTB `for<'a>` guarantees no `Ty<'a>`, `GenericArgs<'a>`, `InferCtxt<'a>`, or
    /// `ArenaInterner<'a>` can escape the closure. When the closure returns, `QueryCtx` is
    /// dropped cleanly (releasing all `HashTable`, `GlobalCache`, and `ExternalConstraintsData`
    /// heap allocations), while `self.bump` remains valid until `drop(arena)`.
    pub fn enter<R>(
        &self,
        world: &SolverWorld,
        f: impl for<'a> FnOnce(ArenaInterner<'a>) -> R,
    ) -> R {
        let ctx = QueryCtx::new(world, &self.bump);
        let ctx_ptr = NonNull::from(&ctx);
        // SAFETY:
        // 1. `ctx` is pinned on this stack frame for the entire duration of `f`.
        // 2. `ArenaInterner<'a>` only accesses `ctx` via shared references (`&QueryCtx<'a>`),
        //    using `RefCell` for interior mutability.
        // 3. `f`'s HRTB `for<'a>` guarantees no `'a` reference or `ArenaInterner<'a>` escapes `f`.
        // 4. After `f` returns, zero borrows of `ctx` remain, and `self.bump` & `world` strictly
        //    outlive `ctx`, so `drop(ctx)` runs cleanly with zero dangling references.
        let interner = ArenaInterner { ctx: ctx_ptr };
        let res = f(interner);
        drop(ctx);
        res
    }
}

impl Default for QueryArena {
    fn default() -> Self {
        Self::new()
    }
}

/// 8-byte `Copy` interner handle implementing `rustc_type_ir::Interner`.
pub struct ArenaInterner<'a> {
    ctx: NonNull<QueryCtx<'a>>,
}

impl<'a> Copy for ArenaInterner<'a> {}
impl<'a> Clone for ArenaInterner<'a> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a> fmt::Debug for ArenaInterner<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ArenaInterner")
    }
}

impl<'a> ArenaInterner<'a> {
    #[inline]
    fn ctx(&self) -> &QueryCtx<'a> {
        // SAFETY: `ArenaInterner<'a>` cannot outlive `QueryArena::enter`, where `ctx` lives on stack.
        unsafe { self.ctx.as_ref() }
    }

    #[inline]
    pub fn world(self) -> &'a SolverWorld {
        self.ctx().world
    }

    #[inline]
    pub fn bump(self) -> &'a Bump {
        self.ctx().bump
    }

    pub fn intern_ty(self, kind: ty::TyKind<Self>) -> Ty<'a> {
        let hash = fx_hash(&kind);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&ty) = tables.tys.find(hash, |t| t.0.internee == kind) {
            return ty;
        }
        let fc = FlagComputation::<Self>::for_kind(&kind);
        let data = bump_alloc_copy(
            ctx.bump,
            WithCachedTypeInfo {
                internee: kind,
                flags: fc.flags,
                outer_exclusive_binder: fc.outer_exclusive_binder,
            },
        );
        let ty = Ty(data);
        tables
            .tys
            .insert_unique(hash, ty, |t| fx_hash(&t.0.internee));
        ty
    }

    pub fn intern_const(self, kind: ty::ConstKind<Self>) -> Const<'a> {
        let hash = fx_hash(&kind);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&ct) = tables.consts.find(hash, |c| c.0.internee == kind) {
            return ct;
        }
        let fc = FlagComputation::<Self>::for_const_kind(&kind);
        let data = bump_alloc_copy(
            ctx.bump,
            WithCachedTypeInfo {
                internee: kind,
                flags: fc.flags,
                outer_exclusive_binder: fc.outer_exclusive_binder,
            },
        );
        let ct = Const(data);
        tables
            .consts
            .insert_unique(hash, ct, |c| fx_hash(&c.0.internee));
        ct
    }

    pub fn intern_predicate(self, binder: Binder<'a, PredicateKind<'a>>) -> Predicate<'a> {
        let hash = fx_hash(&binder);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&pred) = tables.predicates.find(hash, |p| p.0.internee == binder) {
            return pred;
        }
        let fc = FlagComputation::<Self>::for_predicate(binder);
        let data = bump_alloc_copy(
            ctx.bump,
            WithCachedTypeInfo {
                internee: binder,
                flags: fc.flags,
                outer_exclusive_binder: fc.outer_exclusive_binder,
            },
        );
        let pred = Predicate(data);
        tables
            .predicates
            .insert_unique(hash, pred, |p| fx_hash(&p.0.internee));
        pred
    }

    pub fn empty_clauses(self) -> Clauses<'a> {
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(c) = tables.empty_clauses {
            return c;
        }
        let data = bump_alloc_copy(
            ctx.bump,
            ClausesData {
                clauses: &[],
                flags: TypeFlags::empty(),
                outer_exclusive_binder: ty::INNERMOST,
            },
        );
        let c = Clauses(data);
        tables.empty_clauses = Some(c);
        c
    }

    pub fn intern_clauses(self, slice: &[Clause<'a>]) -> Clauses<'a> {
        if slice.is_empty() {
            return self.empty_clauses();
        }
        let hash = fx_hash(slice);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&c) = tables.clauses.find(hash, |c| c.0.clauses == slice) {
            return c;
        }
        let fc = FlagComputation::<Self>::for_clauses(slice);
        let arena_slice = bump_alloc_slice(ctx.bump, slice);
        let data = bump_alloc_copy(
            ctx.bump,
            ClausesData {
                clauses: arena_slice,
                flags: fc.flags,
                outer_exclusive_binder: fc.outer_exclusive_binder,
            },
        );
        let c = Clauses(data);
        tables
            .clauses
            .insert_unique(hash, c, |c| fx_hash(c.0.clauses));
        c
    }

    pub fn intern_args(self, slice: &[GenericArg<'a>]) -> GenericArgs<'a> {
        self.intern_slice(slice, |t| &mut t.args, GenericArgs, |a| a.0)
    }

    pub fn intern_tys(self, slice: &[Ty<'a>]) -> Tys<'a> {
        self.intern_slice(slice, |t| &mut t.ty_slices, Tys, |a| a.0)
    }

    pub fn intern_bound_var_kinds(
        self,
        slice: &[ty::BoundVariableKind<Self>],
    ) -> BoundVarKinds<'a> {
        self.intern_slice(slice, |t| &mut t.bound_var_kinds, BoundVarKinds, |a| a.0)
    }

    pub fn intern_canonical_var_kinds(
        self,
        slice: &[ty::CanonicalVarKind<Self>],
    ) -> CanonicalVarKinds<'a> {
        self.intern_slice(
            slice,
            |t| &mut t.canonical_var_kinds,
            CanonicalVarKinds,
            |a| a.0,
        )
    }

    pub fn intern_predefined_opaques(
        self,
        slice: &[(ty::OpaqueTypeKey<Self>, Ty<'a>)],
    ) -> PredefinedOpaques<'a> {
        self.intern_slice(
            slice,
            |t| &mut t.predefined_opaques,
            PredefinedOpaques,
            |a| a.0,
        )
    }

    pub fn intern_local_def_ids(self, slice: &[DefId]) -> LocalDefIds<'a> {
        self.intern_slice(slice, |t| &mut t.local_def_ids, LocalDefIds, |a| a.0)
    }

    pub fn intern_pat_list(self, slice: &[Pat<'a>]) -> PatList<'a> {
        self.intern_slice(slice, |t| &mut t.pat_lists, PatList, |a| a.0)
    }

    pub fn intern_consts(self, slice: &[Const<'a>]) -> Consts<'a> {
        self.intern_slice(slice, |t| &mut t.const_slices, Consts, |a| a.0)
    }

    pub fn intern_region_assumptions(
        self,
        slice: &[ty::OutlivesPredicate<Self, GenericArg<'a>>],
    ) -> RegionAssumptions<'a> {
        self.intern_slice(
            slice,
            |t| &mut t.region_assumptions,
            RegionAssumptions,
            |a| a.0,
        )
    }

    pub fn intern_bound_existential_predicates(
        self,
        slice: &[Binder<'a, ty::ExistentialPredicate<Self>>],
    ) -> BoundExistentialPredicates<'a> {
        self.intern_slice(
            slice,
            |t| &mut t.existential_preds,
            BoundExistentialPredicates,
            |a| a.0,
        )
    }

    fn intern_slice<T: Copy + Eq + Hash + 'a, W: Copy + Default>(
        self,
        slice: &[T],
        table: impl for<'b> FnOnce(&'b mut InternerTables<'a>) -> &'b mut HashTable<W>,
        wrap: impl FnOnce(&'a [T]) -> W,
        unwrap: impl Fn(&W) -> &'a [T],
    ) -> W {
        if slice.is_empty() {
            return W::default();
        }
        let hash = fx_hash(slice);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        let tbl = table(&mut tables);
        if let Some(&existing) = tbl.find(hash, |w| unwrap(w) == slice) {
            return existing;
        }
        let w = wrap(bump_alloc_slice(ctx.bump, slice));
        tbl.insert_unique(hash, w, |w| fx_hash(unwrap(w)));
        w
    }

    pub fn intern_pat(self, kind: ty::PatternKind<Self>) -> Pat<'a> {
        let hash = fx_hash(&kind);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&p) = tables.pats.find(hash, |p| *p.0 == kind) {
            return p;
        }
        let p = Pat(bump_alloc_copy(ctx.bump, kind));
        tables.pats.insert_unique(hash, p, |p| fx_hash(p.0));
        p
    }

    pub fn intern_valtree(self, kind: ty::ValTreeKind<Self>) -> ValTree<'a> {
        let hash = fx_hash(&kind);
        let ctx = self.ctx();
        let mut tables = ctx.tables.borrow_mut();
        if let Some(&v) = tables.valtrees.find(hash, |v| *v.0 == kind) {
            return v;
        }
        let v = ValTree(bump_alloc_copy(ctx.bump, kind));
        tables.valtrees.insert_unique(hash, v, |v| fx_hash(v.0));
        v
    }

    /// Shift bound variable indices at the outermost binder level by `shift`.
    pub fn shift_bound_var_indices<T: TypeFoldable<Self>>(self, shift: usize, value: T) -> T {
        if shift == 0 || !value.has_escaping_bound_vars() {
            return value;
        }
        struct Shifter<'a> {
            cx: ArenaInterner<'a>,
            current_index: DebruijnIndex,
            shift: usize,
        }
        impl<'a> TypeFolder<ArenaInterner<'a>> for Shifter<'a> {
            fn cx(&self) -> ArenaInterner<'a> {
                self.cx
            }
            fn fold_binder<T: TypeFoldable<ArenaInterner<'a>>>(
                &mut self,
                t: Binder<'a, T>,
            ) -> Binder<'a, T> {
                self.current_index.shift_in(1);
                let t = t.super_fold_with(self);
                self.current_index.shift_out(1);
                t
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                match t.kind() {
                    ty::TyKind::Bound(BoundVarIndexKind::Bound(db), mut b)
                        if db == self.current_index =>
                    {
                        b.var = ty::BoundVar::from_usize(b.var.as_usize() + self.shift);
                        <Ty<'a> as inherent::Ty<_>>::new_bound(self.cx, db, b)
                    }
                    _ => {
                        if t.has_vars_bound_at_or_above(self.current_index) {
                            t.super_fold_with(self)
                        } else {
                            t
                        }
                    }
                }
            }
            fn fold_region(&mut self, r: Region<'a>) -> Region<'a> {
                match r.kind() {
                    ty::RegionKind::ReBound(BoundVarIndexKind::Bound(db), mut b)
                        if db == self.current_index =>
                    {
                        b.var = ty::BoundVar::from_usize(b.var.as_usize() + self.shift);
                        <Region<'a> as inherent::Region<_>>::new_bound(self.cx, db, b)
                    }
                    _ => r,
                }
            }
            fn fold_const(&mut self, c: Const<'a>) -> Const<'a> {
                match c.kind() {
                    ty::ConstKind::Bound(BoundVarIndexKind::Bound(db), mut b)
                        if db == self.current_index =>
                    {
                        b.var = ty::BoundVar::from_usize(b.var.as_usize() + self.shift);
                        <Const<'a> as inherent::Const<_>>::new_bound(self.cx, db, b)
                    }
                    _ => {
                        if c.has_vars_bound_at_or_above(self.current_index) {
                            c.super_fold_with(self)
                        } else {
                            c
                        }
                    }
                }
            }
        }
        value.fold_with(&mut Shifter {
            cx: self,
            current_index: ty::INNERMOST,
            shift,
        })
    }

    // -----------------------------------------------------------------------
    // Lowering from flat read-only `MockWorld` descriptors into arena IR
    // -----------------------------------------------------------------------

    pub fn lower_region(self, r: &WorldRegion) -> Region<'a> {
        match r {
            WorldRegion::Static => <Region<'a> as inherent::Region<_>>::new_static(self),
            WorldRegion::Erased => Region::new_erased(),
            WorldRegion::EarlyParam { index, name } => {
                let interned = self.bump().alloc_str(name);
                Region::new_early_param(EarlyParamRegion {
                    index: *index,
                    name: Symbol(interned),
                })
            }
            WorldRegion::LateParam { scope, index } => Region::new_late_param(LateParamRegion {
                scope: *scope,
                index: *index,
            }),
            WorldRegion::Bound { debruijn, var } => {
                <Region<'a> as inherent::Region<_>>::new_anon_bound(
                    self,
                    DebruijnIndex::from_u32(*debruijn),
                    ty::BoundVar::from_u32(*var),
                )
            }
        }
    }

    pub fn lower_arg(self, arg: &WorldArg) -> GenericArg<'a> {
        match arg {
            WorldArg::Ty(t) => self.lower_ty(t).into(),
            WorldArg::Region(r) => self.lower_region(r).into(),
        }
    }

    pub fn lower_args(self, args: &[WorldArg]) -> GenericArgs<'a> {
        let lowered: Vec<GenericArg<'a>> = args.iter().map(|a| self.lower_arg(a)).collect();
        self.intern_args(&lowered)
    }

    pub fn lower_ty(self, wt: &WorldTy) -> Ty<'a> {
        match wt {
            WorldTy::Bool => self.intern_ty(ty::TyKind::Bool),
            WorldTy::Char => self.intern_ty(ty::TyKind::Char),
            WorldTy::Str => self.intern_ty(ty::TyKind::Str),
            WorldTy::Never => self.intern_ty(ty::TyKind::Never),
            WorldTy::Int(i) => self.intern_ty(ty::TyKind::Int(*i)),
            WorldTy::Uint(u) => self.intern_ty(ty::TyKind::Uint(*u)),
            WorldTy::Float(f) => self.intern_ty(ty::TyKind::Float(*f)),
            WorldTy::Adt(def_id, args) => {
                let adt = self.world().adt_def(*def_id);
                let args = self.lower_args(args);
                <Ty<'a> as inherent::Ty<_>>::new_adt(self, adt, args)
            }
            WorldTy::Ref(r, inner, mutbl) => {
                let r = self.lower_region(r);
                let inner = self.lower_ty(inner);
                <Ty<'a> as inherent::Ty<_>>::new_ref(self, r, inner, *mutbl)
            }
            WorldTy::RawPtr(inner, mutbl) => {
                let inner = self.lower_ty(inner);
                <Ty<'a> as inherent::Ty<_>>::new_ptr(self, inner, *mutbl)
            }
            WorldTy::Slice(inner) => {
                let inner = self.lower_ty(inner);
                <Ty<'a> as inherent::Ty<_>>::new_slice(self, inner)
            }
            WorldTy::Tuple(elems) => {
                let tys: Vec<Ty<'a>> = elems.iter().map(|t| self.lower_ty(t)).collect();
                <Ty<'a> as inherent::Ty<_>>::new_tup(self, &tys)
            }
            WorldTy::Param { index, name } => {
                let interned = self.bump().alloc_str(name);
                <Ty<'a> as inherent::Ty<_>>::new_param(
                    self,
                    ParamTy {
                        index: *index,
                        name: Symbol(interned),
                    },
                )
            }
            WorldTy::Projection { assoc_def_id, args } => {
                let args = self.lower_args(args);
                <Ty<'a> as inherent::Ty<_>>::new_projection_from_args(self, *assoc_def_id, args)
            }
            WorldTy::Opaque { def_id, args } => {
                let args = self.lower_args(args);
                let alias =
                    AliasTy::new_from_args(self, ty::AliasTyKind::Opaque { def_id: *def_id }, args);
                <Ty<'a> as inherent::Ty<_>>::new_alias(self, alias)
            }
            WorldTy::FnDef(def_id, args) => {
                let args = self.lower_args(args);
                <Ty<'a> as inherent::Ty<_>>::new_fn_def(self, *def_id, args)
            }
        }
    }

    pub fn lower_trait_ref(self, tr: &WorldTraitRef) -> TraitRef<'a> {
        let args = self.lower_args(&tr.args);
        TraitRef::new_from_args(self, tr.trait_id, args)
    }

    pub fn lower_clause(self, c: &WorldClause) -> Clause<'a> {
        match c {
            WorldClause::Trait {
                trait_ref,
                polarity,
            } => {
                let tr = self.lower_trait_ref(trait_ref);
                TraitPredicate {
                    trait_ref: tr,
                    polarity: *polarity,
                }
                .upcast(self)
            }
            WorldClause::Projection {
                assoc_def_id,
                args,
                term,
            } => {
                let args = self.lower_args(args);
                let term = self.lower_ty(term);
                let alias = AliasTerm::new_from_args(
                    self,
                    ty::AliasTermKind::ProjectionTy {
                        def_id: *assoc_def_id,
                    },
                    args,
                );
                ProjectionPredicate {
                    projection_term: alias,
                    term: term.into(),
                }
                .upcast(self)
            }
            WorldClause::TypeOutlives { ty, region } => {
                let ty = self.lower_ty(ty);
                let region = self.lower_region(region);
                ClauseKind::TypeOutlives(ty::OutlivesPredicate(ty, region)).upcast(self)
            }
            WorldClause::RegionOutlives { a, b } => {
                let a = self.lower_region(a);
                let b = self.lower_region(b);
                ClauseKind::RegionOutlives(ty::OutlivesPredicate(a, b)).upcast(self)
            }
        }
    }
}

impl<'a> Interner for ArenaInterner<'a> {
    type DefId = DefId;
    type LocalDefId = DefId;
    type TraitId = DefId;
    type ForeignId = DefId;
    type FunctionId = DefId;
    type ClosureId = DefId;
    type CoroutineClosureId = DefId;
    type CoroutineId = DefId;
    type AdtId = DefId;
    type ImplId = DefId;
    type UnevaluatedConstId = DefId;
    type TraitAssocTyId = DefId;
    type TraitAssocConstId = DefId;
    type TraitAssocTermId = DefId;
    type OpaqueTyId = DefId;
    type LocalOpaqueTyId = DefId;
    type FreeTyAliasId = DefId;
    type FreeConstAliasId = DefId;
    type FreeTermAliasId = DefId;
    type ImplOrTraitAssocTyId = DefId;
    type ImplOrTraitAssocConstId = DefId;
    type ImplOrTraitAssocTermId = DefId;
    type InherentAssocTyId = DefId;
    type InherentAssocConstId = DefId;
    type InherentAssocTermId = DefId;
    type Span = Span;

    type GenericArgs = GenericArgs<'a>;
    type GenericArgsSlice = &'a [GenericArg<'a>];
    type GenericArg = GenericArg<'a>;
    type Term = Term<'a>;

    type BoundVarKinds = BoundVarKinds<'a>;

    type PredefinedOpaques = PredefinedOpaques<'a>;
    fn mk_predefined_opaques_in_body(
        self,
        data: &[(ty::OpaqueTypeKey<Self>, Self::Ty)],
    ) -> Self::PredefinedOpaques {
        self.intern_predefined_opaques(data)
    }

    type LocalDefIds = LocalDefIds<'a>;

    type CanonicalVarKinds = CanonicalVarKinds<'a>;
    fn mk_canonical_var_kinds(
        self,
        kinds: &[ty::CanonicalVarKind<Self>],
    ) -> Self::CanonicalVarKinds {
        self.intern_canonical_var_kinds(kinds)
    }

    type ExternalConstraints = ExternalConstraints<'a>;
    fn mk_external_constraints(
        self,
        data: ExternalConstraintsData<Self>,
    ) -> Self::ExternalConstraints {
        self.ctx()
            .tables
            .borrow_mut()
            .external_constraints
            .intern(data)
    }

    type DepNodeIndex = ();
    type Tracked<T: fmt::Debug + Clone> = T;
    fn mk_tracked<T: fmt::Debug + Clone>(self, data: T, _dep_node: Self::DepNodeIndex) -> T {
        data
    }
    fn get_tracked<T: fmt::Debug + Clone>(self, tracked: &T) -> T {
        tracked.clone()
    }
    fn with_cached_task<T>(self, task: impl FnOnce() -> T) -> (T, Self::DepNodeIndex) {
        (task(), ())
    }

    type Ty = Ty<'a>;
    type Tys = Tys<'a>;
    type FnInputTys = FnInputTys<'a>;
    type ParamTy = ParamTy<'a>;
    type Symbol = Symbol<'a>;

    type ErrorGuaranteed = ErrorGuaranteed;
    type BoundExistentialPredicates = BoundExistentialPredicates<'a>;
    type AllocId = AllocId;
    type Pat = Pat<'a>;
    type PatList = PatList<'a>;
    type Safety = Safety;

    type Const = Const<'a>;
    type Consts = Consts<'a>;
    type ParamConst = ParamConst<'a>;
    type ValueConst = ValueConst<'a>;
    type ExprConst = ExprConst<'a>;
    type ValTree = ValTree<'a>;
    type ScalarInt = ScalarInt;

    type Region = Region<'a>;
    type EarlyParamRegion = EarlyParamRegion<'a>;
    type LateParamRegion = LateParamRegion;
    type RegionAssumptions = RegionAssumptions<'a>;

    type ParamEnv = ParamEnv<'a>;
    type Predicate = Predicate<'a>;
    type Clause = Clause<'a>;
    type Clauses = Clauses<'a>;

    fn with_global_cache<R>(self, f: impl FnOnce(&mut search_graph::GlobalCache<Self>) -> R) -> R {
        f(&mut self.ctx().global_cache.borrow_mut())
    }

    fn canonical_param_env_cache_get_or_insert<R>(
        self,
        param_env: Self::ParamEnv,
        f: impl FnOnce() -> CanonicalParamEnvCacheEntry<Self>,
        from_entry: impl FnOnce(&CanonicalParamEnvCacheEntry<Self>) -> R,
    ) -> R {
        let mut cache = self.ctx().param_env_cache.borrow_mut();
        let entry = cache.entry(param_env).or_insert_with(f);
        from_entry(entry)
    }

    fn assert_evaluation_is_concurrent(&self) {
        // Single-threaded per-query ephemeral cache.
    }

    fn expand_abstract_consts<T: TypeFoldable<Self>>(self, t: T) -> T {
        t
    }

    type GenericsOf = GenericsOf;
    fn generics_of(self, def_id: DefId) -> GenericsOf {
        GenericsOf {
            count: self.world().generics(def_id).len(),
        }
    }

    type VariancesOf = &'a [ty::Variance];
    fn variances_of(self, def_id: DefId) -> &'a [ty::Variance] {
        static INVARIANTS: [ty::Variance; 32] = [ty::Variance::Invariant; 32];
        match self.world().def(def_id) {
            DefRecord::Adt(rec) => &rec.variances,
            _ => &INVARIANTS[..self.world().generics(def_id).len()],
        }
    }

    fn opt_alias_variances(
        self,
        _kind: impl Into<ty::AliasTermKind<Self>>,
    ) -> Option<Self::VariancesOf> {
        None
    }

    fn type_of(self, def_id: DefId) -> EarlyBinder<Self, Ty<'a>> {
        match self.world().def(def_id) {
            DefRecord::AssocTy(rec) => {
                let wt = rec.ty.as_ref().expect("assoc ty has no RHS definition");
                EarlyBinder::bind(self.lower_ty(wt))
            }
            DefRecord::OpaqueTy(rec) => {
                let ty = match &rec.hidden_ty {
                    Some(wt) => self.lower_ty(wt),
                    None => <Ty<'a> as inherent::Ty<_>>::new_error(self, ErrorGuaranteed),
                };
                EarlyBinder::bind(ty)
            }
            other => panic!("type_of called on unsupported def: {other:?}"),
        }
    }

    fn type_of_opaque_hir_typeck(self, def_id: DefId) -> EarlyBinder<Self, Ty<'a>> {
        self.type_of(def_id)
    }

    fn is_type_const(self, _def_id: DefId) -> bool {
        false
    }

    fn const_of_item(self, _def_id: DefId) -> EarlyBinder<Self, Const<'a>> {
        EarlyBinder::bind(<Const<'a> as inherent::Const<_>>::new_error(
            self,
            ErrorGuaranteed,
        ))
    }

    fn anon_const_kind(self, _def_id: DefId) -> ty::AnonConstKind {
        ty::AnonConstKind::GCE
    }

    type AdtDef = AdtDef;
    fn adt_def(self, adt_def_id: DefId) -> AdtDef {
        self.world().adt_def(adt_def_id)
    }

    fn alias_ty_kind_from_def_id(self, def_id: DefId) -> ty::AliasTyKind<Self> {
        match self.world().def(def_id) {
            DefRecord::AssocTy(_) => ty::AliasTyKind::Projection { def_id },
            DefRecord::OpaqueTy(_) => ty::AliasTyKind::Opaque { def_id },
            other => panic!("alias_ty_kind_from_def_id on {other:?}"),
        }
    }

    fn unevaluated_const_kind_from_def_id(self, def_id: DefId) -> ty::UnevaluatedConstKind<Self> {
        ty::UnevaluatedConstKind::Anon { def_id }
    }

    fn alias_term_kind_from_def_id(self, def_id: DefId) -> ty::AliasTermKind<Self> {
        match self.world().def(def_id) {
            DefRecord::AssocTy(_) => ty::AliasTermKind::ProjectionTy { def_id },
            DefRecord::OpaqueTy(_) => ty::AliasTermKind::OpaqueTy { def_id },
            other => panic!("alias_term_kind_from_def_id on {other:?}"),
        }
    }

    fn trait_ref_and_own_args_for_alias(
        self,
        def_id: DefId,
        args: GenericArgs<'a>,
    ) -> (TraitRef<'a>, &'a [GenericArg<'a>]) {
        let trait_id = self.projection_parent(def_id);
        let trait_generics = self.generics_of(trait_id).count;
        let full = args.as_arena_slice();
        let trait_args = self.intern_args(&full[..trait_generics]);
        let own_args = &full[trait_generics..];
        (
            TraitRef::new_from_args(self, trait_id, trait_args),
            own_args,
        )
    }

    fn mk_args(self, args: &[GenericArg<'a>]) -> GenericArgs<'a> {
        self.intern_args(args)
    }

    fn mk_args_from_iter<I, T>(self, args: I) -> T::Output
    where
        I: Iterator<Item = T>,
        T: CollectAndApply<GenericArg<'a>, GenericArgs<'a>>,
    {
        T::collect_and_apply(args, |slice| self.intern_args(slice))
    }

    fn check_args_compatible(self, def_id: DefId, args: GenericArgs<'a>) -> bool {
        let params = self.world().generics(def_id);
        if params.len() != args.len() {
            return false;
        }
        params.iter().zip(args.iter()).all(|(p, a)| {
            matches!(
                (p.kind, a),
                (crate::def_id::GenericParamKind::Type, GenericArg::Type(_))
                    | (
                        crate::def_id::GenericParamKind::Lifetime,
                        GenericArg::Lifetime(_)
                    )
                    | (crate::def_id::GenericParamKind::Const, GenericArg::Const(_))
            )
        })
    }

    fn debug_assert_args_compatible(self, def_id: DefId, args: GenericArgs<'a>) {
        debug_assert!(
            self.check_args_compatible(def_id, args),
            "incompatible args for {def_id:?}: expected {:?}, got {args:?}",
            self.world().generics(def_id)
        );
    }

    fn debug_assert_existential_args_compatible(self, _def_id: DefId, _args: GenericArgs<'a>) {}

    fn mk_type_list_from_iter<I, T>(self, args: I) -> T::Output
    where
        I: Iterator<Item = T>,
        T: CollectAndApply<Ty<'a>, Tys<'a>>,
    {
        T::collect_and_apply(args, |slice| self.intern_tys(slice))
    }

    fn projection_parent(self, def_id: DefId) -> DefId {
        self.world().assoc_ty(def_id).parent
    }

    fn impl_or_trait_assoc_term_parent(self, def_id: DefId) -> DefId {
        self.world().assoc_ty(def_id).parent
    }

    fn inherent_alias_term_parent(self, def_id: DefId) -> DefId {
        self.world().assoc_ty(def_id).parent
    }

    fn recursion_limit(self) -> usize {
        128
    }

    type Features = Features;
    fn features(self) -> Features {
        Features
    }

    fn assumptions_on_binders(self) -> bool {
        false
    }

    fn coroutine_hidden_types(
        self,
        _def_id: DefId,
    ) -> EarlyBinder<Self, Binder<'a, ty::CoroutineWitnessTypes<Self>>> {
        unimplemented!("coroutine_hidden_types")
    }

    fn fn_sig(self, def_id: DefId) -> EarlyBinder<Self, Binder<'a, ty::FnSig<Self>>> {
        let rec = self.world().fn_rec(def_id);
        let mut tys: Vec<Ty<'a>> = rec.inputs.iter().map(|t| self.lower_ty(t)).collect();
        tys.push(self.lower_ty(&rec.output));
        let sig = ty::FnSig {
            inputs_and_output: self.intern_tys(&tys),
            fn_sig_kind: ty::FnSigKind::new(ra_ap_rustc_abi::ExternAbi::Rust, Safety::Safe, false),
        };
        EarlyBinder::bind(Binder::dummy(sig))
    }

    fn coroutine_movability(self, _def_id: DefId) -> Movability {
        Movability::Movable
    }

    fn coroutine_for_closure(self, def_id: DefId) -> DefId {
        def_id
    }

    fn generics_require_sized_self(self, _def_id: DefId) -> bool {
        false
    }

    fn item_bounds(self, def_id: DefId) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        let raw: Vec<Clause<'a>> = match self.world().def(def_id) {
            DefRecord::AssocTy(rec) => rec
                .item_bounds
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            DefRecord::OpaqueTy(rec) => rec
                .item_bounds
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            _ => Vec::new(),
        };
        let elaborated: Vec<Clause<'a>> = ty::elaborate::elaborate(self, raw).collect();
        EarlyBinder::bind(elaborated)
    }

    fn item_self_bounds(
        self,
        def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        let raw: Vec<Clause<'a>> = match self.world().def(def_id) {
            DefRecord::AssocTy(rec) => rec
                .item_bounds
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            DefRecord::OpaqueTy(rec) => rec
                .item_bounds
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            _ => Vec::new(),
        };
        let elaborated: Vec<Clause<'a>> = ty::elaborate::elaborate(self, raw)
            .filter_only_self()
            .collect();
        EarlyBinder::bind(elaborated)
    }

    fn item_non_self_bounds(
        self,
        _def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        EarlyBinder::bind(std::iter::empty::<Clause<'a>>())
    }

    fn predicates_of(
        self,
        def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        let clauses: Vec<Clause<'a>> = match self.world().def(def_id) {
            DefRecord::Impl(rec) => rec
                .predicates
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            DefRecord::Trait(rec) => rec
                .super_predicates
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            DefRecord::AssocTy(rec) => rec
                .own_predicates
                .iter()
                .map(|c| self.lower_clause(c))
                .collect(),
            _ => Vec::new(),
        };
        EarlyBinder::bind(clauses)
    }

    fn own_predicates_of(
        self,
        def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        self.predicates_of(def_id)
    }

    fn explicit_super_predicates_of(
        self,
        def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = (Clause<'a>, Span)>> {
        let clauses: Vec<(Clause<'a>, Span)> = self
            .world()
            .trait_rec(def_id)
            .super_predicates
            .iter()
            .map(|c| (self.lower_clause(c), Span))
            .collect();
        EarlyBinder::bind(clauses)
    }

    fn explicit_implied_predicates_of(
        self,
        def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = (Clause<'a>, Span)>> {
        let clauses: Vec<(Clause<'a>, Span)> = match self.world().def(def_id) {
            DefRecord::Trait(rec) => rec
                .implied_predicates
                .iter()
                .map(|c| (self.lower_clause(c), Span))
                .collect(),
            _ => Vec::new(),
        };
        EarlyBinder::bind(clauses)
    }

    fn impl_super_outlives(
        self,
        _impl_def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Clause<'a>>> {
        EarlyBinder::bind(std::iter::empty::<Clause<'a>>())
    }

    fn impl_is_const(self, _def_id: DefId) -> bool {
        false
    }
    fn fn_is_const(self, _def_id: DefId) -> bool {
        false
    }
    fn closure_is_const(self, _def_id: DefId) -> bool {
        false
    }
    fn alias_has_const_conditions(self, _def_id: DefId) -> bool {
        false
    }
    fn const_conditions(
        self,
        _def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Binder<'a, TraitRef<'a>>>> {
        EarlyBinder::bind(std::iter::empty::<Binder<'a, TraitRef<'a>>>())
    }
    fn explicit_implied_const_bounds(
        self,
        _def_id: DefId,
    ) -> EarlyBinder<Self, impl IntoIterator<Item = Binder<'a, TraitRef<'a>>>> {
        EarlyBinder::bind(std::iter::empty::<Binder<'a, TraitRef<'a>>>())
    }

    fn impl_self_is_guaranteed_unsized(self, _def_id: DefId) -> bool {
        false
    }

    fn has_target_features(self, _def_id: DefId) -> bool {
        false
    }

    fn require_projection_lang_item(self, lang_item: SolverProjectionLangItem) -> DefId {
        self.world()
            .proj_lang_item(lang_item)
            .unwrap_or_else(|| panic!("missing projection lang item {lang_item:?}"))
    }

    fn require_trait_lang_item(self, lang_item: SolverTraitLangItem) -> DefId {
        self.world()
            .trait_lang_item(lang_item)
            .unwrap_or_else(|| panic!("missing trait lang item {lang_item:?}"))
    }

    fn require_adt_lang_item(self, lang_item: SolverAdtLangItem) -> DefId {
        self.world()
            .adt_lang_item(lang_item)
            .unwrap_or_else(|| panic!("missing adt lang item {lang_item:?}"))
    }

    fn is_projection_lang_item(self, def_id: DefId, lang_item: SolverProjectionLangItem) -> bool {
        self.world().as_proj_lang_item(def_id) == Some(lang_item)
    }

    fn is_trait_lang_item(self, def_id: DefId, lang_item: SolverTraitLangItem) -> bool {
        self.world().as_trait_lang_item(def_id) == Some(lang_item)
    }

    fn is_adt_lang_item(self, def_id: DefId, lang_item: SolverAdtLangItem) -> bool {
        self.world().as_adt_lang_item(def_id) == Some(lang_item)
    }

    fn is_default_trait(self, _def_id: DefId) -> bool {
        false
    }

    fn is_sizedness_trait(self, def_id: DefId) -> bool {
        matches!(
            self.world().as_trait_lang_item(def_id),
            Some(
                SolverTraitLangItem::Sized
                    | SolverTraitLangItem::MetaSized
                    | SolverTraitLangItem::PointeeSized
            )
        )
    }

    fn as_projection_lang_item(self, def_id: DefId) -> Option<SolverProjectionLangItem> {
        self.world().as_proj_lang_item(def_id)
    }

    fn as_trait_lang_item(self, def_id: DefId) -> Option<SolverTraitLangItem> {
        self.world().as_trait_lang_item(def_id)
    }

    fn as_adt_lang_item(self, def_id: DefId) -> Option<SolverAdtLangItem> {
        self.world().as_adt_lang_item(def_id)
    }

    fn associated_type_def_ids(self, def_id: DefId) -> impl IntoIterator<Item = DefId> {
        self.world().trait_rec(def_id).assoc_types.iter().copied()
    }

    fn for_each_relevant_impl<R: VisitorResult>(
        self,
        trait_def_id: DefId,
        self_ty: Ty<'a>,
        mut f: impl FnMut(DefId) -> R,
    ) -> R {
        let Some(index) = self.world().trait_impl_index(trait_def_id) else {
            return R::output();
        };
        // Always visit blanket impls first.
        for &imp in &index.blanket {
            ty::try_visit!(f(imp));
        }
        // Fast-dispatch by rigid head type, or visit all impls if self_ty is non-rigid.
        let key = match self_ty.kind() {
            ty::TyKind::Adt(def, _) => Some(ImplSelfKey::Adt(def.def_id)),
            ty::TyKind::Int(i) => Some(ImplSelfKey::Int(i)),
            ty::TyKind::Uint(u) => Some(ImplSelfKey::Uint(u)),
            ty::TyKind::Float(fl) => Some(ImplSelfKey::Float(fl)),
            ty::TyKind::Bool => Some(ImplSelfKey::Bool),
            ty::TyKind::Char => Some(ImplSelfKey::Char),
            ty::TyKind::Str => Some(ImplSelfKey::Str),
            ty::TyKind::Ref(..) => Some(ImplSelfKey::Ref),
            ty::TyKind::RawPtr(..) => Some(ImplSelfKey::RawPtr),
            ty::TyKind::Slice(..) => Some(ImplSelfKey::Slice),
            ty::TyKind::Tuple(..) => Some(ImplSelfKey::Tuple),
            _ => None,
        };
        if let Some(k) = key {
            if let Some(list) = index.by_key.get(&k) {
                for &imp in list {
                    ty::try_visit!(f(imp));
                }
            }
        } else {
            for list in index.by_key.values() {
                for &imp in list {
                    ty::try_visit!(f(imp));
                }
            }
        }
        R::output()
    }

    fn for_each_blanket_impl<R: VisitorResult>(
        self,
        trait_def_id: DefId,
        mut f: impl FnMut(DefId) -> R,
    ) -> R {
        if let Some(index) = self.world().trait_impl_index(trait_def_id) {
            for &imp in &index.blanket {
                ty::try_visit!(f(imp));
            }
        }
        R::output()
    }

    fn has_item_definition(self, def_id: DefId) -> bool {
        self.world().assoc_ty(def_id).ty.is_some()
    }

    fn impl_specializes(self, _impl_def_id: DefId, _victim_def_id: DefId) -> bool {
        false
    }

    fn impl_is_default(self, impl_def_id: DefId) -> bool {
        self.world().impl_rec(impl_def_id).is_default
    }

    fn impl_trait_ref(self, impl_def_id: DefId) -> EarlyBinder<Self, TraitRef<'a>> {
        let tr = self.lower_trait_ref(&self.world().impl_rec(impl_def_id).trait_ref);
        EarlyBinder::bind(tr)
    }

    fn impl_polarity(self, impl_def_id: DefId) -> ty::ImplPolarity {
        self.world().impl_rec(impl_def_id).polarity
    }

    fn trait_is_auto(self, trait_def_id: DefId) -> bool {
        self.world().trait_rec(trait_def_id).is_auto
    }

    fn trait_is_coinductive(self, trait_def_id: DefId) -> bool {
        self.world().trait_rec(trait_def_id).is_coinductive
    }

    fn trait_is_alias(self, _trait_def_id: DefId) -> bool {
        false
    }

    fn trait_is_dyn_compatible(self, trait_def_id: DefId) -> bool {
        self.world().trait_rec(trait_def_id).is_dyn_compatible
    }

    fn trait_is_fundamental(self, def_id: DefId) -> bool {
        self.world().trait_rec(def_id).is_fundamental
    }

    fn trait_is_unsafe(self, trait_def_id: DefId) -> bool {
        self.world().trait_rec(trait_def_id).is_unsafe
    }

    fn is_impl_trait_in_trait(self, _def_id: DefId) -> bool {
        false
    }

    fn delay_bug(self, _msg: impl ToString) -> ErrorGuaranteed {
        ErrorGuaranteed
    }

    fn is_general_coroutine(self, _coroutine_def_id: DefId) -> bool {
        false
    }
    fn coroutine_is_async(self, _coroutine_def_id: DefId) -> bool {
        false
    }
    fn coroutine_is_gen(self, _coroutine_def_id: DefId) -> bool {
        false
    }
    fn coroutine_is_async_gen(self, _coroutine_def_id: DefId) -> bool {
        false
    }

    type UnsizingParams = Box<DenseBitSet<u32>>;
    fn unsizing_params_for_adt(self, _adt_def_id: DefId) -> Box<DenseBitSet<u32>> {
        Box::new(DenseBitSet::new_empty(0))
    }

    fn anonymize_bound_vars<T: TypeFoldable<Self>>(self, binder: Binder<'a, T>) -> Binder<'a, T> {
        if binder.bound_vars().is_empty() {
            return binder;
        }
        struct Anonymizer<'a> {
            cx: ArenaInterner<'a>,
            debruijn: DebruijnIndex,
            map: FxHashMap<ty::BoundVar, ty::BoundVar>,
            new_vars: Vec<ty::BoundVariableKind<ArenaInterner<'a>>>,
        }
        impl<'a> Anonymizer<'a> {
            fn map_var(
                &mut self,
                var: ty::BoundVar,
                kind: ty::BoundVariableKind<ArenaInterner<'a>>,
            ) -> ty::BoundVar {
                *self.map.entry(var).or_insert_with(|| {
                    let idx = ty::BoundVar::from_usize(self.new_vars.len());
                    self.new_vars.push(kind);
                    idx
                })
            }
        }
        impl<'a> TypeFolder<ArenaInterner<'a>> for Anonymizer<'a> {
            fn cx(&self) -> ArenaInterner<'a> {
                self.cx
            }
            fn fold_binder<T: TypeFoldable<ArenaInterner<'a>>>(
                &mut self,
                t: Binder<'a, T>,
            ) -> Binder<'a, T> {
                self.debruijn.shift_in(1);
                let res = t.super_fold_with(self);
                self.debruijn.shift_out(1);
                res
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                match t.kind() {
                    ty::TyKind::Bound(BoundVarIndexKind::Bound(db), bt) if db == self.debruijn => {
                        let var =
                            self.map_var(bt.var, ty::BoundVariableKind::Ty(ty::BoundTyKind::Anon));
                        <Ty<'a> as inherent::Ty<_>>::new_anon_bound(self.cx, db, var)
                    }
                    _ => {
                        if t.has_vars_bound_at_or_above(self.debruijn) {
                            t.super_fold_with(self)
                        } else {
                            t
                        }
                    }
                }
            }
            fn fold_region(&mut self, r: Region<'a>) -> Region<'a> {
                match r.kind() {
                    ty::RegionKind::ReBound(BoundVarIndexKind::Bound(db), br)
                        if db == self.debruijn =>
                    {
                        let var = self.map_var(
                            br.var,
                            ty::BoundVariableKind::Region(ty::BoundRegionKind::Anon),
                        );
                        <Region<'a> as inherent::Region<_>>::new_anon_bound(self.cx, db, var)
                    }
                    _ => r,
                }
            }
            fn fold_const(&mut self, c: Const<'a>) -> Const<'a> {
                match c.kind() {
                    ty::ConstKind::Bound(BoundVarIndexKind::Bound(db), bc)
                        if db == self.debruijn =>
                    {
                        let var = self.map_var(bc.var, ty::BoundVariableKind::Const);
                        <Const<'a> as inherent::Const<_>>::new_anon_bound(self.cx, db, var)
                    }
                    _ => {
                        if c.has_vars_bound_at_or_above(self.debruijn) {
                            c.super_fold_with(self)
                        } else {
                            c
                        }
                    }
                }
            }
        }
        let mut anon = Anonymizer {
            cx: self,
            debruijn: ty::INNERMOST,
            map: FxHashMap::default(),
            new_vars: Vec::new(),
        };
        let value = binder.skip_binder().fold_with(&mut anon);
        let bound_vars = self.intern_bound_var_kinds(&anon.new_vars);
        Binder::bind_with_vars(value, bound_vars)
    }

    fn opaque_types_defined_by(self, _defining_anchor: DefId) -> LocalDefIds<'a> {
        LocalDefIds::default()
    }

    fn opaque_types_and_coroutines_defined_by(self, _defining_anchor: DefId) -> LocalDefIds<'a> {
        LocalDefIds::default()
    }

    type Probe = Box<inspect::Probe<Self>>;
    fn mk_probe(self, probe: inspect::Probe<Self>) -> Self::Probe {
        Box::new(probe)
    }

    fn evaluate_root_goal_for_proof_tree_raw(
        self,
        canonical_goal: CanonicalInput<Self>,
    ) -> (QueryResult<Self>, Self::Probe) {
        ra_ap_rustc_next_trait_solver::solve::evaluate_root_goal_for_proof_tree_raw_provider::<
            crate::solver::SolverContext<'a>,
            Self,
        >(self, canonical_goal)
    }

    fn item_name(self, item_index: DefId) -> Symbol<'a> {
        self.world().item_name(item_index)
    }
}
