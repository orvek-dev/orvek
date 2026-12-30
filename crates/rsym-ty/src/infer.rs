//! Ephemeral per-query `InferCtxt<'a>` implementing `rustc_type_ir::InferCtxtLike`.
//!
//! Uses `ena` unification tables with a unified snapshot/rollback `UndoLog` for
//! `TyVid` (eq + sub-unification), `IntVid`, `FloatVid`, `ConstVid`, `RegionVid`,
//! and `OpaqueTypeStorage`. Lives strictly inside `'a` and drops cleanly at query end.

use std::cell::{Cell, RefCell};
use std::cmp;
use std::marker::PhantomData;
use std::mem;

use ena::snapshot_vec as sv;
use ena::undo_log::{Rollback, UndoLogs};
use ena::unify::{self as ut, UnifyKey, UnifyValue};
use ra_ap_rustc_index::IndexVec;
use ra_ap_rustc_type_ir as ty;
use ra_ap_rustc_type_ir::error::TypeError;
use ra_ap_rustc_type_ir::inherent::{self, GenericArg as _, IntoKind, SliceLike, Ty as _};
use ra_ap_rustc_type_ir::relate::combine::PredicateEmittingRelation;
use ra_ap_rustc_type_ir::relate::{
    self, Relate, RelateResult, StructurallyRelateAliases, TypeRelation, VarianceDiagInfo,
};
use ra_ap_rustc_type_ir::solve::VisibleForLeakCheck;
use ra_ap_rustc_type_ir::{
    AliasRelationDirection, BoundVarIndexKind, Canonical, CanonicalQueryInput, CanonicalVarKind,
    CanonicalVarValues, ConstKind, ConstVid, DebruijnIndex, FloatVarValue, FloatVid,
    GenericArgKind, InferConst, InferCtxtLike, InferTy, IntVarValue, IntVid, Interner,
    OpaqueTypeKey, RegionKind, RegionVid, TyKind, TyVid, TypeFlags, TypeFoldable, TypeFolder,
    TypeSuperFoldable, TypeVisitableExt, TypingMode, UniverseIndex, Variance,
};
use rustc_hash::FxHashMap;

use crate::def_id::{DefId, ErrorGuaranteed, GenericParamKind, Span};
use crate::interner::ArenaInterner;
use crate::types::{
    AliasTy, Binder, ClauseKind, Clauses, Const, GenericArg, GenericArgs, Predicate, PredicateKind,
    Region, Term, Ty,
};

// ---------------------------------------------------------------------------
// Unification keys & values
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub enum TypeVariableValue<'a> {
    Known { value: Ty<'a> },
    Unknown { universe: UniverseIndex },
}

impl<'a> UnifyValue for TypeVariableValue<'a> {
    type Error = ut::NoError;

    fn unify_values(v1: &Self, v2: &Self) -> Result<Self, ut::NoError> {
        match (*v1, *v2) {
            (TypeVariableValue::Known { .. }, TypeVariableValue::Known { .. }) => {
                panic!("equating two type variables both with known values")
            }
            (TypeVariableValue::Known { value }, TypeVariableValue::Unknown { .. })
            | (TypeVariableValue::Unknown { .. }, TypeVariableValue::Known { value }) => {
                Ok(TypeVariableValue::Known { value })
            }
            (
                TypeVariableValue::Unknown { universe: u1 },
                TypeVariableValue::Unknown { universe: u2 },
            ) => Ok(TypeVariableValue::Unknown {
                universe: cmp::min(u1, u2),
            }),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TyVidEqKey<'a> {
    pub vid: TyVid,
    _marker: PhantomData<TypeVariableValue<'a>>,
}

impl<'a> From<TyVid> for TyVidEqKey<'a> {
    #[inline]
    fn from(vid: TyVid) -> Self {
        Self {
            vid,
            _marker: PhantomData,
        }
    }
}

impl<'a> UnifyKey for TyVidEqKey<'a> {
    type Value = TypeVariableValue<'a>;
    #[inline]
    fn index(&self) -> u32 {
        self.vid.as_u32()
    }
    #[inline]
    fn from_index(i: u32) -> Self {
        Self::from(TyVid::from_u32(i))
    }
    fn tag() -> &'static str {
        "TyVidEqKey"
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TyVidSubKey {
    pub vid: TyVid,
}

impl From<TyVid> for TyVidSubKey {
    #[inline]
    fn from(vid: TyVid) -> Self {
        Self { vid }
    }
}

impl UnifyKey for TyVidSubKey {
    type Value = ();
    #[inline]
    fn index(&self) -> u32 {
        self.vid.as_u32()
    }
    #[inline]
    fn from_index(i: u32) -> Self {
        Self {
            vid: TyVid::from_u32(i),
        }
    }
    fn tag() -> &'static str {
        "TyVidSubKey"
    }
}

#[derive(Copy, Clone, Debug)]
pub enum ConstVariableValue<'a> {
    Known { value: Const<'a> },
    Unknown { universe: UniverseIndex },
}

impl<'a> UnifyValue for ConstVariableValue<'a> {
    type Error = ut::NoError;

    fn unify_values(v1: &Self, v2: &Self) -> Result<Self, ut::NoError> {
        match (*v1, *v2) {
            (ConstVariableValue::Known { .. }, ConstVariableValue::Known { .. }) => {
                panic!("equating two const variables both with known values")
            }
            (ConstVariableValue::Known { value }, ConstVariableValue::Unknown { .. })
            | (ConstVariableValue::Unknown { .. }, ConstVariableValue::Known { value }) => {
                Ok(ConstVariableValue::Known { value })
            }
            (
                ConstVariableValue::Unknown { universe: u1 },
                ConstVariableValue::Unknown { universe: u2 },
            ) => Ok(ConstVariableValue::Unknown {
                universe: cmp::min(u1, u2),
            }),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ConstVidKey<'a> {
    pub vid: ConstVid,
    _marker: PhantomData<ConstVariableValue<'a>>,
}

impl<'a> From<ConstVid> for ConstVidKey<'a> {
    #[inline]
    fn from(vid: ConstVid) -> Self {
        Self {
            vid,
            _marker: PhantomData,
        }
    }
}

impl<'a> UnifyKey for ConstVidKey<'a> {
    type Value = ConstVariableValue<'a>;
    #[inline]
    fn index(&self) -> u32 {
        self.vid.as_u32()
    }
    #[inline]
    fn from_index(i: u32) -> Self {
        Self::from(ConstVid::from_u32(i))
    }
    fn tag() -> &'static str {
        "ConstVidKey"
    }
}

#[derive(Copy, Clone, Debug)]
pub enum RegionVariableValue<'a> {
    Known { value: Region<'a> },
    Unknown { universe: UniverseIndex },
}

impl<'a> UnifyValue for RegionVariableValue<'a> {
    type Error = ut::NoError;

    fn unify_values(v1: &Self, v2: &Self) -> Result<Self, ut::NoError> {
        match (*v1, *v2) {
            (RegionVariableValue::Known { value }, _)
            | (_, RegionVariableValue::Known { value }) => Ok(RegionVariableValue::Known { value }),
            (
                RegionVariableValue::Unknown { universe: u1 },
                RegionVariableValue::Unknown { universe: u2 },
            ) => Ok(RegionVariableValue::Unknown {
                universe: cmp::min(u1, u2),
            }),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RegionVidKey<'a> {
    pub vid: RegionVid,
    _marker: PhantomData<RegionVariableValue<'a>>,
}

impl<'a> From<RegionVid> for RegionVidKey<'a> {
    #[inline]
    fn from(vid: RegionVid) -> Self {
        Self {
            vid,
            _marker: PhantomData,
        }
    }
}

impl<'a> UnifyKey for RegionVidKey<'a> {
    type Value = RegionVariableValue<'a>;
    #[inline]
    fn index(&self) -> u32 {
        self.vid.as_u32()
    }
    #[inline]
    fn from_index(i: u32) -> Self {
        Self::from(RegionVid::from_u32(i))
    }
    fn tag() -> &'static str {
        "RegionVidKey"
    }
}

// ---------------------------------------------------------------------------
// Opaque type storage
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct OpaqueTypeStorageEntries {
    pub opaque_types: usize,
    pub duplicate_entries: usize,
}

impl inherent::OpaqueTypeStorageEntries for OpaqueTypeStorageEntries {
    fn needs_reevaluation(self, canonicalized: usize) -> bool {
        self.opaque_types != canonicalized
    }
}

#[derive(Default, Clone)]
pub struct OpaqueTypeStorage<'a> {
    opaque_types: Vec<(OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>)>,
    duplicate_entries: Vec<(OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>)>,
}

impl<'a> OpaqueTypeStorage<'a> {
    fn num_entries(&self) -> OpaqueTypeStorageEntries {
        OpaqueTypeStorageEntries {
            opaque_types: self.opaque_types.len(),
            duplicate_entries: self.duplicate_entries.len(),
        }
    }

    fn register(
        &mut self,
        key: OpaqueTypeKey<ArenaInterner<'a>>,
        ty: Ty<'a>,
        undo: &mut InferUndoLogs<'a>,
    ) -> Option<Ty<'a>> {
        if let Some((_, existing)) = self.opaque_types.iter_mut().find(|(k, _)| *k == key) {
            let prev = mem::replace(existing, ty);
            undo.push(UndoEntry::OpaqueUpdate(key, Some(prev)));
            Some(prev)
        } else {
            self.opaque_types.push((key, ty));
            undo.push(UndoEntry::OpaqueUpdate(key, None));
            None
        }
    }

    fn add_duplicate(
        &mut self,
        key: OpaqueTypeKey<ArenaInterner<'a>>,
        ty: Ty<'a>,
        undo: &mut InferUndoLogs<'a>,
    ) {
        self.duplicate_entries.push((key, ty));
        undo.push(UndoEntry::OpaqueDuplicate);
    }

    fn revert_update(&mut self, key: OpaqueTypeKey<ArenaInterner<'a>>, prev: Option<Ty<'a>>) {
        if let Some(prev_ty) = prev {
            if let Some((_, existing)) = self.opaque_types.iter_mut().find(|(k, _)| *k == key) {
                *existing = prev_ty;
            }
        } else if let Some(pos) = self.opaque_types.iter().position(|(k, _)| *k == key) {
            self.opaque_types.remove(pos);
        }
    }
}

// ---------------------------------------------------------------------------
// Unified snapshot / rollback undo log
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum UndoEntry<'a> {
    TyEq(sv::UndoLog<ut::Delegate<TyVidEqKey<'a>>>),
    TySub(sv::UndoLog<ut::Delegate<TyVidSubKey>>),
    Int(sv::UndoLog<ut::Delegate<IntVid>>),
    Float(sv::UndoLog<ut::Delegate<FloatVid>>),
    Const(sv::UndoLog<ut::Delegate<ConstVidKey<'a>>>),
    Region(sv::UndoLog<ut::Delegate<RegionVidKey<'a>>>),
    OpaqueUpdate(OpaqueTypeKey<ArenaInterner<'a>>, Option<Ty<'a>>),
    OpaqueDuplicate,
}

impl<'a> From<sv::UndoLog<ut::Delegate<TyVidEqKey<'a>>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<TyVidEqKey<'a>>>) -> Self {
        UndoEntry::TyEq(v)
    }
}
impl<'a> From<sv::UndoLog<ut::Delegate<TyVidSubKey>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<TyVidSubKey>>) -> Self {
        UndoEntry::TySub(v)
    }
}
impl<'a> From<sv::UndoLog<ut::Delegate<IntVid>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<IntVid>>) -> Self {
        UndoEntry::Int(v)
    }
}
impl<'a> From<sv::UndoLog<ut::Delegate<FloatVid>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<FloatVid>>) -> Self {
        UndoEntry::Float(v)
    }
}
impl<'a> From<sv::UndoLog<ut::Delegate<ConstVidKey<'a>>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<ConstVidKey<'a>>>) -> Self {
        UndoEntry::Const(v)
    }
}
impl<'a> From<sv::UndoLog<ut::Delegate<RegionVidKey<'a>>>> for UndoEntry<'a> {
    fn from(v: sv::UndoLog<ut::Delegate<RegionVidKey<'a>>>) -> Self {
        UndoEntry::Region(v)
    }
}

#[derive(Default, Clone)]
pub struct InferUndoLogs<'a> {
    logs: Vec<UndoEntry<'a>>,
    num_open_snapshots: usize,
}

impl<'a, T> UndoLogs<T> for InferUndoLogs<'a>
where
    UndoEntry<'a>: From<T>,
{
    #[inline]
    fn num_open_snapshots(&self) -> usize {
        self.num_open_snapshots
    }

    #[inline]
    fn push(&mut self, undo: T) {
        if self.in_snapshot() {
            self.logs.push(undo.into());
        }
    }

    fn clear(&mut self) {
        self.logs.clear();
        self.num_open_snapshots = 0;
    }

    fn extend<J>(&mut self, undos: J)
    where
        Self: Sized,
        J: IntoIterator<Item = T>,
    {
        if self.in_snapshot() {
            self.logs.extend(undos.into_iter().map(UndoEntry::from));
        }
    }
}

pub struct Snapshot {
    undo_len: usize,
}

#[derive(Default)]
pub struct InferCtxtInner<'a> {
    undo_log: InferUndoLogs<'a>,
    ty_eq: ut::UnificationTableStorage<TyVidEqKey<'a>>,
    ty_sub: ut::UnificationTableStorage<TyVidSubKey>,
    int_table: ut::UnificationTableStorage<IntVid>,
    float_table: ut::UnificationTableStorage<FloatVid>,
    const_table: ut::UnificationTableStorage<ConstVidKey<'a>>,
    region_table: ut::UnificationTableStorage<RegionVidKey<'a>>,
    opaques: OpaqueTypeStorage<'a>,
}

type Table<'i, 'a, K> = ut::UnificationTable<
    ut::InPlace<K, &'i mut ut::UnificationStorage<K>, &'i mut InferUndoLogs<'a>>,
>;

impl<'a> InferCtxtInner<'a> {
    #[inline]
    fn ty_eq(&mut self) -> Table<'_, 'a, TyVidEqKey<'a>> {
        self.ty_eq.with_log(&mut self.undo_log)
    }

    #[inline]
    fn ty_sub(&mut self) -> Table<'_, 'a, TyVidSubKey> {
        self.ty_sub.with_log(&mut self.undo_log)
    }

    #[inline]
    fn int_table(&mut self) -> Table<'_, 'a, IntVid> {
        self.int_table.with_log(&mut self.undo_log)
    }

    #[inline]
    fn float_table(&mut self) -> Table<'_, 'a, FloatVid> {
        self.float_table.with_log(&mut self.undo_log)
    }

    #[inline]
    fn const_table(&mut self) -> Table<'_, 'a, ConstVidKey<'a>> {
        self.const_table.with_log(&mut self.undo_log)
    }

    #[inline]
    fn region_table(&mut self) -> Table<'_, 'a, RegionVidKey<'a>> {
        self.region_table.with_log(&mut self.undo_log)
    }

    fn start_snapshot(&mut self) -> Snapshot {
        self.undo_log.num_open_snapshots += 1;
        Snapshot {
            undo_len: self.undo_log.logs.len(),
        }
    }

    fn rollback_to(&mut self, snapshot: Snapshot) {
        while self.undo_log.logs.len() > snapshot.undo_len {
            let entry = self.undo_log.logs.pop().unwrap();
            match entry {
                UndoEntry::TyEq(u) => self.ty_eq.reverse(u),
                UndoEntry::TySub(u) => self.ty_sub.reverse(u),
                UndoEntry::Int(u) => self.int_table.reverse(u),
                UndoEntry::Float(u) => self.float_table.reverse(u),
                UndoEntry::Const(u) => self.const_table.reverse(u),
                UndoEntry::Region(u) => self.region_table.reverse(u),
                UndoEntry::OpaqueUpdate(k, prev) => self.opaques.revert_update(k, prev),
                UndoEntry::OpaqueDuplicate => {
                    self.opaques.duplicate_entries.pop();
                }
            }
        }
        self.undo_log.num_open_snapshots -= 1;
    }
}

// ---------------------------------------------------------------------------
// InferCtxt<'a>
// ---------------------------------------------------------------------------

pub struct InferCtxt<'a> {
    pub interner: ArenaInterner<'a>,
    typing_mode: TypingMode<ArenaInterner<'a>>,
    pub inner: RefCell<InferCtxtInner<'a>>,
    universe: Cell<UniverseIndex>,
    tainted: Cell<Option<ErrorGuaranteed>>,
}

impl<'a> InferCtxt<'a> {
    pub fn new(interner: ArenaInterner<'a>, typing_mode: TypingMode<ArenaInterner<'a>>) -> Self {
        Self {
            interner,
            typing_mode,
            inner: RefCell::new(InferCtxtInner::default()),
            universe: Cell::new(UniverseIndex::ROOT),
            tainted: Cell::new(None),
        }
    }

    pub fn build_with_canonical<V: TypeFoldable<ArenaInterner<'a>>>(
        interner: ArenaInterner<'a>,
        input: &CanonicalQueryInput<ArenaInterner<'a>, V>,
    ) -> (Self, V, CanonicalVarValues<ArenaInterner<'a>>) {
        let infcx = Self::new(interner, input.typing_mode.0);
        let (val, args) = infcx.instantiate_canonical_input(&input.canonical);
        (infcx, val, args)
    }

    pub fn next_ty_vid_in_universe(&self, universe: UniverseIndex) -> TyVid {
        let mut inner = self.inner.borrow_mut();
        let k = inner
            .ty_eq()
            .new_key(TypeVariableValue::Unknown { universe });
        let s = inner.ty_sub().new_key(());
        debug_assert_eq!(k.vid, s.vid);
        k.vid
    }

    pub fn next_ty_var_in_universe(&self, universe: UniverseIndex) -> Ty<'a> {
        Ty::new_var(self.interner, self.next_ty_vid_in_universe(universe))
    }

    pub fn next_int_var(&self) -> Ty<'a> {
        let mut inner = self.inner.borrow_mut();
        let vid = inner.int_table().new_key(IntVarValue::Unknown);
        Ty::new_infer(self.interner, InferTy::IntVar(vid))
    }

    pub fn next_float_var(&self) -> Ty<'a> {
        let mut inner = self.inner.borrow_mut();
        let vid = inner.float_table().new_key(FloatVarValue::Unknown);
        Ty::new_infer(self.interner, InferTy::FloatVar(vid))
    }

    pub fn next_const_var_in_universe(&self, universe: UniverseIndex) -> Const<'a> {
        let mut inner = self.inner.borrow_mut();
        let k = inner
            .const_table()
            .new_key(ConstVariableValue::Unknown { universe });
        <Const<'a> as inherent::Const<_>>::new_var(self.interner, k.vid)
    }

    pub fn next_region_var_in_universe(&self, universe: UniverseIndex) -> Region<'a> {
        let mut inner = self.inner.borrow_mut();
        let k = inner
            .region_table()
            .new_key(RegionVariableValue::Unknown { universe });
        Region::new_var(k.vid)
    }

    pub fn try_resolve_ty_var(&self, vid: TyVid) -> Result<Ty<'a>, UniverseIndex> {
        let mut inner = self.inner.borrow_mut();
        match inner.ty_eq().probe_value(vid) {
            TypeVariableValue::Known { value } => Ok(value),
            TypeVariableValue::Unknown { universe } => Err(universe),
        }
    }

    pub fn try_resolve_const_var(&self, vid: ConstVid) -> Result<Const<'a>, UniverseIndex> {
        let mut inner = self.inner.borrow_mut();
        match inner.const_table().probe_value(vid) {
            ConstVariableValue::Known { value } => Ok(value),
            ConstVariableValue::Unknown { universe } => Err(universe),
        }
    }

    pub fn try_resolve_region_var(&self, vid: RegionVid) -> Result<Region<'a>, UniverseIndex> {
        let mut inner = self.inner.borrow_mut();
        match inner.region_table().probe_value(vid) {
            RegionVariableValue::Known { value } => Ok(value),
            RegionVariableValue::Unknown { universe } => Err(universe),
        }
    }

    pub fn universe_of_region(&self, r: Region<'a>) -> UniverseIndex {
        match r.kind() {
            RegionKind::ReStatic
            | RegionKind::ReErased
            | RegionKind::ReError(_)
            | RegionKind::ReEarlyParam(_)
            | RegionKind::ReLateParam(_)
            | RegionKind::ReBound(..) => UniverseIndex::ROOT,
            RegionKind::RePlaceholder(p) => p.universe,
            RegionKind::ReVar(vid) => match self.try_resolve_region_var(vid) {
                Ok(resolved) => self.universe_of_region(resolved),
                Err(u) => u,
            },
        }
    }

    pub fn instantiate_canonical_input<V: TypeFoldable<ArenaInterner<'a>>>(
        &self,
        canonical: &Canonical<ArenaInterner<'a>, V>,
    ) -> (V, CanonicalVarValues<ArenaInterner<'a>>) {
        let universes: IndexVec<UniverseIndex, UniverseIndex> = std::iter::once(self.universe())
            .chain((1..=canonical.max_universe.as_u32()).map(|_| self.create_next_universe()))
            .collect();
        let var_values = CanonicalVarValues::instantiate(
            self.interner,
            canonical.var_kinds,
            |prev_values, kind| {
                self.instantiate_canonical_var(kind, prev_values, |ui| universes[ui])
            },
        );
        let value = self.instantiate_canonical_with_values(canonical.value.clone(), &var_values);
        (value, var_values)
    }

    pub fn instantiate_canonical_var(
        &self,
        kind: CanonicalVarKind<ArenaInterner<'a>>,
        prev_var_values: &[GenericArg<'a>],
        universe_map: impl Fn(UniverseIndex) -> UniverseIndex,
    ) -> GenericArg<'a> {
        match kind {
            CanonicalVarKind::Ty { ui, sub_root } => {
                let vid = self.next_ty_vid_in_universe(universe_map(ui));
                if let Some(prev) = prev_var_values.get(sub_root.as_usize())
                    && let TyKind::Infer(InferTy::TyVar(sub_vid)) = prev.expect_ty().kind()
                {
                    self.sub_unify_ty_vids_raw(vid, sub_vid);
                }
                Ty::new_var(self.interner, vid).into()
            }
            CanonicalVarKind::Int => self.next_int_var().into(),
            CanonicalVarKind::Float => self.next_float_var().into(),
            CanonicalVarKind::PlaceholderTy(ty::PlaceholderType {
                universe, bound, ..
            }) => Ty::new_placeholder(
                self.interner,
                ty::PlaceholderType::new(universe_map(universe), bound),
            )
            .into(),
            CanonicalVarKind::Region(ui) => {
                self.next_region_var_in_universe(universe_map(ui)).into()
            }
            CanonicalVarKind::PlaceholderRegion(ty::PlaceholderRegion {
                universe, bound, ..
            }) => <Region<'a> as inherent::Region<_>>::new_placeholder(
                self.interner,
                ty::PlaceholderRegion::new(universe_map(universe), bound),
            )
            .into(),
            CanonicalVarKind::Const(ui) => self.next_const_var_in_universe(universe_map(ui)).into(),
            CanonicalVarKind::PlaceholderConst(ty::PlaceholderConst {
                universe, bound, ..
            }) => <Const<'a> as inherent::Const<_>>::new_placeholder(
                self.interner,
                ty::PlaceholderConst::new(universe_map(universe), bound),
            )
            .into(),
        }
    }

    pub fn instantiate_canonical_with_values<V: TypeFoldable<ArenaInterner<'a>>>(
        &self,
        value: V,
        values: &CanonicalVarValues<ArenaInterner<'a>>,
    ) -> V {
        if values.var_values.is_empty() {
            return value;
        }
        struct CanonicalInstantiator<'a, 'v> {
            cx: ArenaInterner<'a>,
            values: &'v [GenericArg<'a>],
        }
        impl<'a> TypeFolder<ArenaInterner<'a>> for CanonicalInstantiator<'a, '_> {
            fn cx(&self) -> ArenaInterner<'a> {
                self.cx
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                match t.kind() {
                    TyKind::Bound(BoundVarIndexKind::Canonical, bt) => {
                        self.values[bt.var.as_usize()].expect_ty()
                    }
                    _ => {
                        if t.has_type_flags(TypeFlags::HAS_CANONICAL_BOUND) {
                            t.super_fold_with(self)
                        } else {
                            t
                        }
                    }
                }
            }
            fn fold_region(&mut self, r: Region<'a>) -> Region<'a> {
                match r.kind() {
                    RegionKind::ReBound(BoundVarIndexKind::Canonical, br) => {
                        self.values[br.var.as_usize()].expect_region()
                    }
                    _ => r,
                }
            }
            fn fold_const(&mut self, c: Const<'a>) -> Const<'a> {
                match c.kind() {
                    ConstKind::Bound(BoundVarIndexKind::Canonical, bc) => {
                        self.values[bc.var.as_usize()].expect_const()
                    }
                    _ => {
                        if c.has_type_flags(TypeFlags::HAS_CANONICAL_BOUND) {
                            c.super_fold_with(self)
                        } else {
                            c
                        }
                    }
                }
            }
            fn fold_predicate(&mut self, p: Predicate<'a>) -> Predicate<'a> {
                if p.has_type_flags(TypeFlags::HAS_CANONICAL_BOUND) {
                    p.super_fold_with(self)
                } else {
                    p
                }
            }
            fn fold_clauses(&mut self, c: Clauses<'a>) -> Clauses<'a> {
                if c.has_type_flags(TypeFlags::HAS_CANONICAL_BOUND) {
                    c.super_fold_with(self)
                } else {
                    c
                }
            }
        }
        value.fold_with(&mut CanonicalInstantiator {
            cx: self.interner,
            values: values.var_values.as_slice(),
        })
    }

    fn replace_outermost_bound_vars<T: TypeFoldable<ArenaInterner<'a>>>(
        &self,
        value: T,
        replace_region: impl FnMut(ty::BoundRegion<ArenaInterner<'a>>) -> Region<'a>,
        replace_ty: impl FnMut(ty::BoundTy<ArenaInterner<'a>>) -> Ty<'a>,
        replace_const: impl FnMut(ty::BoundConst<ArenaInterner<'a>>) -> Const<'a>,
    ) -> T {
        if !value.has_escaping_bound_vars() {
            return value;
        }
        struct Replacer<'a, FR, FT, FC> {
            cx: ArenaInterner<'a>,
            current: DebruijnIndex,
            replace_region: FR,
            replace_ty: FT,
            replace_const: FC,
        }
        impl<'a, FR, FT, FC> TypeFolder<ArenaInterner<'a>> for Replacer<'a, FR, FT, FC>
        where
            FR: FnMut(ty::BoundRegion<ArenaInterner<'a>>) -> Region<'a>,
            FT: FnMut(ty::BoundTy<ArenaInterner<'a>>) -> Ty<'a>,
            FC: FnMut(ty::BoundConst<ArenaInterner<'a>>) -> Const<'a>,
        {
            fn cx(&self) -> ArenaInterner<'a> {
                self.cx
            }
            fn fold_binder<U: TypeFoldable<ArenaInterner<'a>>>(
                &mut self,
                t: Binder<'a, U>,
            ) -> Binder<'a, U> {
                self.current.shift_in(1);
                let out = t.super_fold_with(self);
                self.current.shift_out(1);
                out
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                match t.kind() {
                    TyKind::Bound(BoundVarIndexKind::Bound(db), bt) if db == self.current => {
                        let rep = (self.replace_ty)(bt);
                        ty::shift_vars(self.cx, rep, self.current.as_u32())
                    }
                    _ => {
                        if t.has_vars_bound_at_or_above(self.current) {
                            t.super_fold_with(self)
                        } else {
                            t
                        }
                    }
                }
            }
            fn fold_region(&mut self, r: Region<'a>) -> Region<'a> {
                match r.kind() {
                    RegionKind::ReBound(BoundVarIndexKind::Bound(db), br) if db == self.current => {
                        (self.replace_region)(br)
                    }
                    _ => r,
                }
            }
            fn fold_const(&mut self, c: Const<'a>) -> Const<'a> {
                match c.kind() {
                    ConstKind::Bound(BoundVarIndexKind::Bound(db), bc) if db == self.current => {
                        let rep = (self.replace_const)(bc);
                        ty::shift_vars(self.cx, rep, self.current.as_u32())
                    }
                    _ => {
                        if c.has_vars_bound_at_or_above(self.current) {
                            c.super_fold_with(self)
                        } else {
                            c
                        }
                    }
                }
            }
            fn fold_predicate(&mut self, p: Predicate<'a>) -> Predicate<'a> {
                if p.has_vars_bound_at_or_above(self.current) {
                    p.super_fold_with(self)
                } else {
                    p
                }
            }
        }
        value.fold_with(&mut Replacer {
            cx: self.interner,
            current: ty::INNERMOST,
            replace_region,
            replace_ty,
            replace_const,
        })
    }
}

// ---------------------------------------------------------------------------
// Generalizer (occurs check + universe check + alias generalization)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum TermVid {
    Ty(TyVid),
    Const(ConstVid),
}

struct Generalization<T> {
    value: T,
    has_unconstrained_ty_var: bool,
}

struct Generalizer<'me, 'a> {
    infcx: &'me InferCtxt<'a>,
    structurally_relate_aliases: StructurallyRelateAliases,
    root_vid: TermVid,
    for_universe: UniverseIndex,
    root_term: Term<'a>,
    ambient_variance: Variance,
    in_alias: bool,
    cache: FxHashMap<(Ty<'a>, Variance, bool), Ty<'a>>,
    has_unconstrained_ty_var: bool,
}

impl<'me, 'a> Generalizer<'me, 'a> {
    fn cyclic_error(&self) -> TypeError<ArenaInterner<'a>> {
        match self.root_term {
            Term::Ty(t) => TypeError::CyclicTy(t),
            Term::Const(c) => TypeError::CyclicConst(c),
        }
    }

    fn next_ty_var_for_alias(&mut self) -> Ty<'a> {
        self.has_unconstrained_ty_var |= self.ambient_variance == Variance::Bivariant;
        self.infcx.next_ty_var_in_universe(self.for_universe)
    }

    fn generalize_alias_ty(
        &mut self,
        alias: AliasTy<'a>,
    ) -> RelateResult<ArenaInterner<'a>, Ty<'a>> {
        if !alias.has_escaping_bound_vars() && !self.in_alias {
            return Ok(self.next_ty_var_for_alias());
        }
        let was_in_alias = mem::replace(&mut self.in_alias, true);
        let res = match self.relate(alias, alias) {
            Ok(a) => Ok(a.to_ty(self.cx())),
            Err(e) => {
                if was_in_alias {
                    Err(e)
                } else {
                    Ok(self.next_ty_var_for_alias())
                }
            }
        };
        self.in_alias = was_in_alias;
        res
    }
}

impl<'a> TypeRelation<ArenaInterner<'a>> for Generalizer<'_, 'a> {
    fn cx(&self) -> ArenaInterner<'a> {
        self.infcx.interner
    }

    fn relate_ty_args(
        &mut self,
        a_ty: Ty<'a>,
        _: Ty<'a>,
        def_id: DefId,
        a_args: GenericArgs<'a>,
        b_args: GenericArgs<'a>,
        mk: impl FnOnce(GenericArgs<'a>) -> Ty<'a>,
    ) -> RelateResult<ArenaInterner<'a>, Ty<'a>> {
        let args = if self.ambient_variance == Variance::Invariant {
            relate::relate_args_invariantly(self, a_args, b_args)?
        } else {
            let variances = self.cx().variances_of(def_id);
            relate::relate_args_with_variances(self, variances, a_args, b_args)?
        };
        if args == a_args {
            Ok(a_ty)
        } else {
            Ok(mk(args))
        }
    }

    fn relate_with_variance<T: Relate<ArenaInterner<'a>>>(
        &mut self,
        variance: Variance,
        _info: VarianceDiagInfo<ArenaInterner<'a>>,
        a: T,
        b: T,
    ) -> RelateResult<ArenaInterner<'a>, T> {
        let old = self.ambient_variance;
        self.ambient_variance = self.ambient_variance.xform(variance);
        let res = self.relate(a, b);
        self.ambient_variance = old;
        res
    }

    fn tys(&mut self, t: Ty<'a>, t2: Ty<'a>) -> RelateResult<ArenaInterner<'a>, Ty<'a>> {
        debug_assert_eq!(t, t2);
        if let Some(&cached) = self.cache.get(&(t, self.ambient_variance, self.in_alias)) {
            return Ok(cached);
        }
        let g = match t.kind() {
            TyKind::Infer(InferTy::TyVar(vid)) => {
                let root = self.infcx.root_ty_var(vid);
                if TermVid::Ty(root) == self.root_vid {
                    return Err(self.cyclic_error());
                }
                match self.infcx.try_resolve_ty_var(root) {
                    Ok(known) => self.relate(known, known)?,
                    Err(universe) => {
                        match self.ambient_variance {
                            Variance::Invariant if self.for_universe.can_name(universe) => {
                                return Ok(t);
                            }
                            Variance::Bivariant => self.has_unconstrained_ty_var = true,
                            _ => {}
                        }
                        let new_vid = self.infcx.next_ty_vid_in_universe(self.for_universe);
                        if !matches!(self.infcx.typing_mode, TypingMode::Coherence) && self.in_alias
                        {
                            self.infcx.equate_ty_vids_raw(root, new_vid);
                        }
                        Ty::new_var(self.cx(), new_vid)
                    }
                }
            }
            TyKind::Infer(InferTy::IntVar(_) | InferTy::FloatVar(_)) => t,
            TyKind::Infer(
                InferTy::FreshTy(_) | InferTy::FreshIntTy(_) | InferTy::FreshFloatTy(_),
            ) => panic!("unexpected fresh infer ty in generalizer: {t:?}"),
            TyKind::Placeholder(p) => {
                if self.for_universe.can_name(p.universe) {
                    t
                } else {
                    return Err(TypeError::Mismatch);
                }
            }
            TyKind::Alias(alias) => match self.structurally_relate_aliases {
                StructurallyRelateAliases::No => self.generalize_alias_ty(alias)?,
                StructurallyRelateAliases::Yes => relate::structurally_relate_tys(self, t, t)?,
            },
            _ => relate::structurally_relate_tys(self, t, t)?,
        };
        self.cache
            .insert((t, self.ambient_variance, self.in_alias), g);
        Ok(g)
    }

    fn regions(
        &mut self,
        r: Region<'a>,
        r2: Region<'a>,
    ) -> RelateResult<ArenaInterner<'a>, Region<'a>> {
        debug_assert_eq!(r, r2);
        match r.kind() {
            RegionKind::ReBound(..) | RegionKind::ReErased | RegionKind::ReError(_) => {
                return Ok(r);
            }
            _ => {}
        }
        if let Variance::Invariant = self.ambient_variance {
            let u = self.infcx.universe_of_region(r);
            if self.for_universe.can_name(u) {
                return Ok(r);
            }
        }
        Ok(self.infcx.next_region_var_in_universe(self.for_universe))
    }

    fn consts(
        &mut self,
        c: Const<'a>,
        c2: Const<'a>,
    ) -> RelateResult<ArenaInterner<'a>, Const<'a>> {
        debug_assert_eq!(c, c2);
        match c.kind() {
            ConstKind::Infer(InferConst::Var(vid)) => {
                let root = self.infcx.root_const_var(vid);
                if TermVid::Const(root) == self.root_vid {
                    return Err(self.cyclic_error());
                }
                match self.infcx.try_resolve_const_var(root) {
                    Ok(known) => self.relate(known, known),
                    Err(u) => {
                        if self.for_universe.can_name(u) {
                            Ok(c)
                        } else {
                            let new_ct = self.infcx.next_const_var_in_universe(self.for_universe);
                            if !matches!(self.infcx.typing_mode, TypingMode::Coherence)
                                && self.in_alias
                                && let ConstKind::Infer(InferConst::Var(new_vid)) = new_ct.kind()
                            {
                                self.infcx.equate_const_vids_raw(root, new_vid);
                            }
                            Ok(new_ct)
                        }
                    }
                }
            }
            ConstKind::Placeholder(p) => {
                if self.for_universe.can_name(p.universe) {
                    Ok(c)
                } else {
                    Err(TypeError::Mismatch)
                }
            }
            _ => relate::structurally_relate_consts(self, c, c),
        }
    }

    fn binders<T: Relate<ArenaInterner<'a>>>(
        &mut self,
        a: Binder<'a, T>,
        _: Binder<'a, T>,
    ) -> RelateResult<ArenaInterner<'a>, Binder<'a, T>> {
        let res = self.relate(a.skip_binder(), a.skip_binder())?;
        Ok(a.rebind(res))
    }
}

impl<'a> InferCtxt<'a> {
    fn generalize<T: Into<Term<'a>> + Relate<ArenaInterner<'a>>>(
        &self,
        structurally_relate_aliases: StructurallyRelateAliases,
        root_vid: TermVid,
        for_universe: UniverseIndex,
        ambient_variance: Variance,
        source: T,
    ) -> RelateResult<ArenaInterner<'a>, Generalization<T>> {
        let mut g = Generalizer {
            infcx: self,
            structurally_relate_aliases,
            root_vid,
            for_universe,
            root_term: source.into(),
            ambient_variance,
            in_alias: false,
            cache: FxHashMap::default(),
            has_unconstrained_ty_var: false,
        };
        let value = g.relate(source, source)?;
        Ok(Generalization {
            value,
            has_unconstrained_ty_var: g.has_unconstrained_ty_var,
        })
    }
}

// ---------------------------------------------------------------------------
// InferCtxtLike implementation
// ---------------------------------------------------------------------------

impl<'a> InferCtxtLike for InferCtxt<'a> {
    type Interner = ArenaInterner<'a>;

    #[inline]
    fn cx(&self) -> ArenaInterner<'a> {
        self.interner
    }

    fn disable_trait_solver_fast_paths(&self) -> bool {
        false
    }

    fn typing_mode_raw(&self) -> TypingMode<ArenaInterner<'a>> {
        self.typing_mode
    }

    fn universe(&self) -> UniverseIndex {
        self.universe.get()
    }

    fn create_next_universe(&self) -> UniverseIndex {
        let next = self.universe.get().next_universe();
        self.universe.set(next);
        next
    }

    fn insert_placeholder_assumptions(
        &self,
        _u: UniverseIndex,
        _assumptions: Option<ty::region_constraint::Assumptions<ArenaInterner<'a>>>,
    ) {
    }

    fn get_placeholder_assumptions(
        &self,
        _u: UniverseIndex,
    ) -> Option<ty::region_constraint::Assumptions<ArenaInterner<'a>>> {
        None
    }

    fn get_solver_region_constraint(
        &self,
    ) -> ty::region_constraint::RegionConstraint<ArenaInterner<'a>> {
        ty::region_constraint::RegionConstraint::default()
    }

    fn overwrite_solver_region_constraint(
        &self,
        _constraint: ty::region_constraint::RegionConstraint<ArenaInterner<'a>>,
    ) {
    }

    fn universe_of_ty(&self, ty: TyVid) -> Option<UniverseIndex> {
        self.try_resolve_ty_var(ty).err()
    }

    fn universe_of_lt(&self, lt: RegionVid) -> Option<UniverseIndex> {
        self.try_resolve_region_var(lt).err()
    }

    fn universe_of_ct(&self, ct: ConstVid) -> Option<UniverseIndex> {
        self.try_resolve_const_var(ct).err()
    }

    fn root_ty_var(&self, var: TyVid) -> TyVid {
        let mut inner = self.inner.borrow_mut();
        inner.ty_eq().find(var).vid
    }

    fn sub_unification_table_root_var(&self, var: TyVid) -> TyVid {
        let mut inner = self.inner.borrow_mut();
        inner.ty_sub().find(var).vid
    }

    fn root_const_var(&self, var: ConstVid) -> ConstVid {
        let mut inner = self.inner.borrow_mut();
        inner.const_table().find(var).vid
    }

    fn opportunistic_resolve_ty_var(&self, vid: TyVid) -> Ty<'a> {
        match self.try_resolve_ty_var(vid) {
            Ok(ty) => ty,
            Err(_) => Ty::new_var(self.interner, self.root_ty_var(vid)),
        }
    }

    fn opportunistic_resolve_int_var(&self, vid: IntVid) -> Ty<'a> {
        let mut inner = self.inner.borrow_mut();
        let val = inner.int_table().probe_value(vid);
        match val {
            IntVarValue::IntType(i) => self.interner.intern_ty(TyKind::Int(i)),
            IntVarValue::UintType(u) => self.interner.intern_ty(TyKind::Uint(u)),
            IntVarValue::Unknown => {
                let root = inner.int_table().find(vid);
                Ty::new_infer(self.interner, InferTy::IntVar(root))
            }
        }
    }

    fn opportunistic_resolve_float_var(&self, vid: FloatVid) -> Ty<'a> {
        let mut inner = self.inner.borrow_mut();
        let val = inner.float_table().probe_value(vid);
        match val {
            FloatVarValue::Known(f) => self.interner.intern_ty(TyKind::Float(f)),
            FloatVarValue::Unknown => {
                let root = inner.float_table().find(vid);
                Ty::new_infer(self.interner, InferTy::FloatVar(root))
            }
        }
    }

    fn opportunistic_resolve_ct_var(&self, vid: ConstVid) -> Const<'a> {
        match self.try_resolve_const_var(vid) {
            Ok(ct) => ct,
            Err(_) => {
                <Const<'a> as inherent::Const<_>>::new_var(self.interner, self.root_const_var(vid))
            }
        }
    }

    fn opportunistic_resolve_lt_var(&self, vid: RegionVid) -> Region<'a> {
        let mut inner = self.inner.borrow_mut();
        match inner.region_table().probe_value(vid) {
            RegionVariableValue::Known { value } => value,
            RegionVariableValue::Unknown { .. } => {
                let root = inner.region_table().find(vid).vid;
                Region::new_var(root)
            }
        }
    }

    fn is_changed_arg(&self, arg: GenericArg<'a>) -> bool {
        match arg.kind() {
            GenericArgKind::Lifetime(_) => false,
            GenericArgKind::Type(ty) => match ty.kind() {
                TyKind::Infer(InferTy::TyVar(vid)) => {
                    !(self.try_resolve_ty_var(vid).is_err() && self.root_ty_var(vid) == vid)
                }
                TyKind::Infer(InferTy::IntVar(vid)) => {
                    let mut inner = self.inner.borrow_mut();
                    let val = inner.int_table().probe_value(vid);
                    let root = inner.int_table().find(vid);
                    !(matches!(val, IntVarValue::Unknown) && root == vid)
                }
                TyKind::Infer(InferTy::FloatVar(vid)) => {
                    let mut inner = self.inner.borrow_mut();
                    let val = inner.float_table().probe_value(vid);
                    let root = inner.float_table().find(vid);
                    !(matches!(val, FloatVarValue::Unknown) && root == vid)
                }
                _ => true,
            },
            GenericArgKind::Const(ct) => match ct.kind() {
                ConstKind::Infer(InferConst::Var(vid)) => {
                    !(self.try_resolve_const_var(vid).is_err() && self.root_const_var(vid) == vid)
                }
                _ => true,
            },
        }
    }

    fn next_region_infer(&self) -> Region<'a> {
        self.next_region_var_in_universe(self.universe())
    }

    fn next_ty_infer(&self) -> Ty<'a> {
        self.next_ty_var_in_universe(self.universe())
    }

    fn next_const_infer(&self) -> Const<'a> {
        self.next_const_var_in_universe(self.universe())
    }

    fn fresh_args_for_item(&self, def_id: DefId) -> GenericArgs<'a> {
        let params = self.interner.world().generics(def_id);
        let args: Vec<GenericArg<'a>> = params
            .iter()
            .map(|p| match p.kind {
                GenericParamKind::Type => self.next_ty_infer().into(),
                GenericParamKind::Lifetime => self.next_region_infer().into(),
                GenericParamKind::Const => self.next_const_infer().into(),
            })
            .collect();
        self.interner.intern_args(&args)
    }

    fn instantiate_binder_with_infer<T: TypeFoldable<ArenaInterner<'a>> + Copy>(
        &self,
        value: Binder<'a, T>,
    ) -> T {
        let bound_vars = value.bound_vars();
        let inner = value.skip_binder();
        if bound_vars.is_empty() {
            return inner;
        }
        let replacements: Vec<GenericArg<'a>> = bound_vars
            .iter()
            .map(|bv| match bv {
                ty::BoundVariableKind::Region(_) => self.next_region_infer().into(),
                ty::BoundVariableKind::Ty(_) => self.next_ty_infer().into(),
                ty::BoundVariableKind::Const => self.next_const_infer().into(),
            })
            .collect();
        self.replace_outermost_bound_vars(
            inner,
            |br| replacements[br.var.as_usize()].expect_region(),
            |bt| replacements[bt.var.as_usize()].expect_ty(),
            |bc| replacements[bc.var.as_usize()].expect_const(),
        )
    }

    fn enter_forall<T: TypeFoldable<ArenaInterner<'a>>, U>(
        &self,
        value: Binder<'a, T>,
        f: impl FnOnce(T) -> U,
    ) -> U {
        let bound_vars = value.bound_vars();
        let inner = value.skip_binder();
        if bound_vars.is_empty() {
            return f(inner);
        }
        let universe = self.create_next_universe();
        let instantiated = self.replace_outermost_bound_vars(
            inner,
            |br| {
                <Region<'a> as inherent::Region<_>>::new_placeholder(
                    self.interner,
                    ty::PlaceholderRegion::new(universe, br),
                )
            },
            |bt| Ty::new_placeholder(self.interner, ty::PlaceholderType::new(universe, bt)),
            |bc| {
                <Const<'a> as inherent::Const<_>>::new_placeholder(
                    self.interner,
                    ty::PlaceholderConst::new(universe, bc),
                )
            },
        );
        f(instantiated)
    }

    fn equate_ty_vids_raw(&self, a: TyVid, b: TyVid) {
        let mut inner = self.inner.borrow_mut();
        inner.ty_eq().union(a, b);
        inner.ty_sub().union(a, b);
    }

    fn sub_unify_ty_vids_raw(&self, a: TyVid, b: TyVid) {
        let mut inner = self.inner.borrow_mut();
        inner.ty_sub().union(a, b);
    }

    fn equate_int_vids_raw(&self, a: IntVid, b: IntVid) {
        let mut inner = self.inner.borrow_mut();
        inner.int_table().union(a, b);
    }

    fn equate_float_vids_raw(&self, a: FloatVid, b: FloatVid) {
        let mut inner = self.inner.borrow_mut();
        inner.float_table().union(a, b);
    }

    fn equate_const_vids_raw(&self, a: ConstVid, b: ConstVid) {
        let mut inner = self.inner.borrow_mut();
        inner.const_table().union(a, b);
    }

    fn instantiate_ty_var_raw<R: PredicateEmittingRelation<Self>>(
        &self,
        relation: &mut R,
        target_is_expected: bool,
        target_vid: TyVid,
        instantiation_variance: Variance,
        source_ty: Ty<'a>,
    ) -> RelateResult<ArenaInterner<'a>, ()> {
        let root_vid = self.root_ty_var(target_vid);
        let for_universe = self
            .try_resolve_ty_var(root_vid)
            .expect_err("target_vid already known");
        let Generalization {
            value: generalized_ty,
            has_unconstrained_ty_var,
        } = self.generalize(
            relation.structurally_relate_aliases(),
            TermVid::Ty(root_vid),
            for_universe,
            instantiation_variance,
            source_ty,
        )?;

        if let TyKind::Infer(InferTy::TyVar(gen_vid)) = generalized_ty.kind() {
            self.equate_ty_vids_raw(root_vid, gen_vid);
        } else {
            let mut inner = self.inner.borrow_mut();
            inner.ty_eq().union_value(
                root_vid,
                TypeVariableValue::Known {
                    value: generalized_ty,
                },
            );
        }

        if has_unconstrained_ty_var {
            relation.register_predicates([ClauseKind::WellFormed(generalized_ty.into())]);
        }

        if generalized_ty.is_ty_var() {
            let (lhs, rhs, dir) = match instantiation_variance {
                Variance::Invariant => (
                    generalized_ty.into(),
                    source_ty.into(),
                    AliasRelationDirection::Equate,
                ),
                Variance::Covariant => (
                    generalized_ty.into(),
                    source_ty.into(),
                    AliasRelationDirection::Subtype,
                ),
                Variance::Contravariant => (
                    source_ty.into(),
                    generalized_ty.into(),
                    AliasRelationDirection::Subtype,
                ),
                Variance::Bivariant => unreachable!("bivariant generalization"),
            };
            relation.register_predicates([PredicateKind::AliasRelate(lhs, rhs, dir)]);
        } else if target_is_expected {
            relation.relate(generalized_ty, source_ty)?;
        } else {
            relation.relate(source_ty, generalized_ty)?;
        }
        Ok(())
    }

    fn instantiate_int_var_raw(&self, vid: IntVid, value: IntVarValue) {
        let mut inner = self.inner.borrow_mut();
        inner.int_table().union_value(vid, value);
    }

    fn instantiate_float_var_raw(&self, vid: FloatVid, value: FloatVarValue) {
        let mut inner = self.inner.borrow_mut();
        inner.float_table().union_value(vid, value);
    }

    fn instantiate_const_var_raw<R: PredicateEmittingRelation<Self>>(
        &self,
        relation: &mut R,
        target_is_expected: bool,
        target_vid: ConstVid,
        source_ct: Const<'a>,
    ) -> RelateResult<ArenaInterner<'a>, ()> {
        let root_vid = self.root_const_var(target_vid);
        let for_universe = self
            .try_resolve_const_var(root_vid)
            .expect_err("target_vid already known");
        let Generalization {
            value: generalized_ct,
            ..
        } = self.generalize(
            relation.structurally_relate_aliases(),
            TermVid::Const(root_vid),
            for_universe,
            Variance::Invariant,
            source_ct,
        )?;
        {
            let mut inner = self.inner.borrow_mut();
            inner.const_table().union_value(
                root_vid,
                ConstVariableValue::Known {
                    value: generalized_ct,
                },
            );
        }
        if target_is_expected {
            relation.relate_with_variance(
                Variance::Invariant,
                VarianceDiagInfo::default(),
                generalized_ct,
                source_ct,
            )?;
        } else {
            relation.relate_with_variance(
                Variance::Invariant,
                VarianceDiagInfo::default(),
                source_ct,
                generalized_ct,
            )?;
        }
        Ok(())
    }

    fn set_tainted_by_errors(&self, e: ErrorGuaranteed) {
        self.tainted.set(Some(e));
    }

    fn shallow_resolve(&self, ty: Ty<'a>) -> Ty<'a> {
        match ty.kind() {
            TyKind::Infer(InferTy::TyVar(vid)) => match self.try_resolve_ty_var(vid) {
                Ok(t) => t,
                Err(_) => ty,
            },
            TyKind::Infer(InferTy::IntVar(vid)) => self.opportunistic_resolve_int_var(vid),
            TyKind::Infer(InferTy::FloatVar(vid)) => self.opportunistic_resolve_float_var(vid),
            _ => ty,
        }
    }

    fn shallow_resolve_const(&self, ct: Const<'a>) -> Const<'a> {
        match ct.kind() {
            ConstKind::Infer(InferConst::Var(vid)) => match self.try_resolve_const_var(vid) {
                Ok(c) => c,
                Err(_) => ct,
            },
            _ => ct,
        }
    }

    fn resolve_vars_if_possible<T: TypeFoldable<ArenaInterner<'a>>>(&self, value: T) -> T {
        if !value.has_infer() {
            return value;
        }
        struct OpportunisticResolver<'me, 'a> {
            infcx: &'me InferCtxt<'a>,
        }
        impl<'a> TypeFolder<ArenaInterner<'a>> for OpportunisticResolver<'_, 'a> {
            fn cx(&self) -> ArenaInterner<'a> {
                self.infcx.interner
            }
            fn fold_ty(&mut self, t: Ty<'a>) -> Ty<'a> {
                if !t.has_infer() {
                    return t;
                }
                let t = self.infcx.shallow_resolve(t);
                if t.has_infer() {
                    t.super_fold_with(self)
                } else {
                    t
                }
            }
            fn fold_const(&mut self, c: Const<'a>) -> Const<'a> {
                if !c.has_infer() {
                    return c;
                }
                let c = self.infcx.shallow_resolve_const(c);
                if c.has_infer() {
                    c.super_fold_with(self)
                } else {
                    c
                }
            }
            fn fold_region(&mut self, r: Region<'a>) -> Region<'a> {
                match r.kind() {
                    RegionKind::ReVar(vid) => self.infcx.opportunistic_resolve_lt_var(vid),
                    _ => r,
                }
            }
        }
        value.fold_with(&mut OpportunisticResolver { infcx: self })
    }

    fn probe<T>(&self, probe: impl FnOnce() -> T) -> T {
        let snapshot = self.inner.borrow_mut().start_snapshot();
        let saved_universe = self.universe.get();
        let result = probe();
        self.universe.set(saved_universe);
        self.inner.borrow_mut().rollback_to(snapshot);
        result
    }

    fn sub_regions(
        &self,
        _sub: Region<'a>,
        _sup: Region<'a>,
        _vis: VisibleForLeakCheck,
        _span: Span,
    ) {
    }

    fn equate_regions(&self, a: Region<'a>, b: Region<'a>, _vis: VisibleForLeakCheck, _span: Span) {
        let mut inner = self.inner.borrow_mut();
        match (a.kind(), b.kind()) {
            (RegionKind::ReVar(va), RegionKind::ReVar(vb)) => {
                inner.region_table().union(va, vb);
            }
            (RegionKind::ReVar(va), _) => {
                inner
                    .region_table()
                    .union_value(va, RegionVariableValue::Known { value: b });
            }
            (_, RegionKind::ReVar(vb)) => {
                inner
                    .region_table()
                    .union_value(vb, RegionVariableValue::Known { value: a });
            }
            _ => {}
        }
    }

    fn register_solver_region_constraint(
        &self,
        _c: ty::region_constraint::RegionConstraint<ArenaInterner<'a>>,
    ) {
    }

    fn register_ty_outlives(&self, _ty: Ty<'a>, _r: Region<'a>, _span: Span) {}

    type OpaqueTypeStorageEntries = OpaqueTypeStorageEntries;

    fn opaque_types_storage_num_entries(&self) -> OpaqueTypeStorageEntries {
        self.inner.borrow().opaques.num_entries()
    }

    fn clone_opaque_types_lookup_table(&self) -> Vec<(OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>)> {
        self.inner.borrow().opaques.opaque_types.clone()
    }

    fn clone_duplicate_opaque_types(&self) -> Vec<(OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>)> {
        self.inner.borrow().opaques.duplicate_entries.clone()
    }

    fn clone_opaque_types_added_since(
        &self,
        prev_entries: OpaqueTypeStorageEntries,
    ) -> Vec<(OpaqueTypeKey<ArenaInterner<'a>>, Ty<'a>)> {
        let inner = self.inner.borrow();
        inner
            .opaques
            .opaque_types
            .iter()
            .skip(prev_entries.opaque_types)
            .chain(
                inner
                    .opaques
                    .duplicate_entries
                    .iter()
                    .skip(prev_entries.duplicate_entries),
            )
            .copied()
            .collect()
    }

    fn opaques_with_sub_unified_hidden_type(&self, ty_vid: TyVid) -> Vec<AliasTy<'a>> {
        let target_sub = self.sub_unification_table_root_var(ty_vid);
        let opaques = self.inner.borrow().opaques.opaque_types.clone();
        opaques
            .into_iter()
            .filter_map(|(key, hidden)| {
                if let TyKind::Infer(InferTy::TyVar(h_vid)) = hidden.kind()
                    && self.sub_unification_table_root_var(h_vid) == target_sub
                {
                    Some(AliasTy::new_from_args(
                        self.interner,
                        ty::AliasTyKind::Opaque { def_id: key.def_id },
                        key.args,
                    ))
                } else {
                    None
                }
            })
            .collect()
    }

    fn register_hidden_type_in_storage(
        &self,
        opaque_type_key: OpaqueTypeKey<ArenaInterner<'a>>,
        hidden_ty: Ty<'a>,
        _span: Span,
    ) -> Option<Ty<'a>> {
        let mut inner = self.inner.borrow_mut();
        let inner = &mut *inner;
        inner
            .opaques
            .register(opaque_type_key, hidden_ty, &mut inner.undo_log)
    }

    fn add_duplicate_opaque_type(
        &self,
        opaque_type_key: OpaqueTypeKey<ArenaInterner<'a>>,
        hidden_ty: Ty<'a>,
        _span: Span,
    ) {
        let mut inner = self.inner.borrow_mut();
        let inner = &mut *inner;
        inner
            .opaques
            .add_duplicate(opaque_type_key, hidden_ty, &mut inner.undo_log);
    }

    fn reset_opaque_types(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.opaques.opaque_types.clear();
        inner.opaques.duplicate_entries.clear();
    }
}

// ---------------------------------------------------------------------------
// Single-function ephemeral `TyVid` constraint table (`LocalTyVarTable<T>`)
// ---------------------------------------------------------------------------

/// Origin of a single-function local inference variable (`TyVid`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LocalTyVarOrigin {
    /// Uninitialized `let x;` awaiting later assignment.
    UninitLocal,
    /// Unbound generic type parameter from a constructor/callee (`Vec::new()`, `channel()`, etc.).
    GenericParam,
    /// Unconstrained `None` literal (`Option<?v>`).
    OptionNone,
    /// Empty `vec![]` macro literal (`Vec<?v>`).
    EmptyVecMacro,
    /// Untyped closure parameter (`|x| ...`).
    ClosureParam,
    /// Deferred expression awaiting upstream constraint resolution.
    DeferredExpr,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LocalVarSlot {
    Unknown,
    Known(u32),
}

impl UnifyValue for LocalVarSlot {
    type Error = ut::NoError;

    fn unify_values(v1: &Self, v2: &Self) -> Result<Self, ut::NoError> {
        match (*v1, *v2) {
            (LocalVarSlot::Known(a), LocalVarSlot::Unknown)
            | (LocalVarSlot::Unknown, LocalVarSlot::Known(a)) => Ok(LocalVarSlot::Known(a)),
            (LocalVarSlot::Known(a), LocalVarSlot::Known(_)) => Ok(LocalVarSlot::Known(a)),
            (LocalVarSlot::Unknown, LocalVarSlot::Unknown) => Ok(LocalVarSlot::Unknown),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct LocalTyVidKey(TyVid);

impl UnifyKey for LocalTyVidKey {
    type Value = LocalVarSlot;

    #[inline]
    fn index(&self) -> u32 {
        self.0.as_u32()
    }

    #[inline]
    fn from_index(i: u32) -> Self {
        Self(TyVid::from_u32(i))
    }

    fn tag() -> &'static str {
        "LocalTyVidKey"
    }
}

/// Ephemeral single-function union-find constraint table keyed by `TyVid`, storing arbitrary
/// resolved type representations `T` plus bounded dependent expression node IDs for worklist
/// re-evaluation when variables unify. Drops to 0 bytes as soon as function inference finishes.
pub struct LocalTyVarTable<T> {
    table: ut::InPlaceUnificationTable<LocalTyVidKey>,
    values: Vec<T>,
    origins: Vec<LocalTyVarOrigin>,
    dependents: FxHashMap<u32, Vec<u32>>,
}

impl<T> Default for LocalTyVarTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> LocalTyVarTable<T> {
    const MAX_DEPENDENTS_PER_VAR: usize = 24;

    pub fn new() -> Self {
        Self {
            table: ut::InPlaceUnificationTable::new(),
            values: Vec::new(),
            origins: Vec::new(),
            dependents: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.origins.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.origins.is_empty()
    }

    /// Allocate a fresh identified unknown type variable (`TyVid`).
    pub fn new_var(&mut self, origin: LocalTyVarOrigin) -> TyVid {
        let key = self.table.new_key(LocalVarSlot::Unknown);
        self.origins.push(origin);
        key.0
    }

    #[inline]
    pub fn origin(&self, vid: TyVid) -> Option<LocalTyVarOrigin> {
        self.origins.get(vid.as_usize()).copied()
    }

    /// Return the canonical union-find root for `vid`.
    #[inline]
    pub fn root(&mut self, vid: TyVid) -> TyVid {
        if vid.as_usize() >= self.origins.len() {
            return vid;
        }
        self.table.find(LocalTyVidKey(vid)).0
    }

    /// Look up the resolved value bound to `vid`'s equivalence class, if known.
    pub fn probe(&mut self, vid: TyVid) -> Option<&T> {
        if vid.as_usize() >= self.origins.len() {
            return None;
        }
        match self.table.probe_value(LocalTyVidKey(vid)) {
            LocalVarSlot::Known(idx) => self.values.get(idx as usize),
            LocalVarSlot::Unknown => None,
        }
    }

    /// Record that `expr_nid` depends on `vid` being constrained so it can be retried once resolved.
    pub fn register_dependent(&mut self, vid: TyVid, expr_nid: u32) {
        if vid.as_usize() >= self.origins.len() {
            return;
        }
        let root = self.table.find(LocalTyVidKey(vid)).0.as_u32();
        let list = self.dependents.entry(root).or_default();
        if list.len() < Self::MAX_DEPENDENTS_PER_VAR && !list.contains(&expr_nid) {
            list.push(expr_nid);
        }
    }

    /// Unify two type variables `a` and `b`. If one class was already known and the other
    /// unknown, returns the newly unblocked dependent expression node IDs from the unknown side.
    pub fn unify_vars(&mut self, a: TyVid, b: TyVid) -> Vec<u32> {
        if a.as_usize() >= self.origins.len() || b.as_usize() >= self.origins.len() {
            return Vec::new();
        }
        let ra = self.table.find(LocalTyVidKey(a)).0;
        let rb = self.table.find(LocalTyVidKey(b)).0;
        if ra == rb {
            return Vec::new();
        }
        let va = self.table.probe_value(LocalTyVidKey(ra));
        let vb = self.table.probe_value(LocalTyVidKey(rb));
        let deps_a = self.dependents.remove(&ra.as_u32()).unwrap_or_default();
        let deps_b = self.dependents.remove(&rb.as_u32()).unwrap_or_default();
        let _ = self
            .table
            .unify_var_var(LocalTyVidKey(ra), LocalTyVidKey(rb));
        let new_root = self.table.find(LocalTyVidKey(ra)).0.as_u32();
        match (va, vb) {
            (LocalVarSlot::Known(_), LocalVarSlot::Unknown) => deps_b,
            (LocalVarSlot::Unknown, LocalVarSlot::Known(_)) => deps_a,
            (LocalVarSlot::Unknown, LocalVarSlot::Unknown) => {
                let mut merged = deps_a;
                for n in deps_b {
                    if merged.len() >= Self::MAX_DEPENDENTS_PER_VAR {
                        break;
                    }
                    if !merged.contains(&n) {
                        merged.push(n);
                    }
                }
                if !merged.is_empty() {
                    self.dependents.insert(new_root, merged);
                }
                Vec::new()
            }
            (LocalVarSlot::Known(_), LocalVarSlot::Known(_)) => Vec::new(),
        }
    }

    /// Bind `vid`'s equivalence class to `value` if currently unknown, returning all dependent
    /// expression node IDs newly unblocked for the local retry worklist queue.
    pub fn assign(&mut self, vid: TyVid, value: T) -> Option<Vec<u32>> {
        if vid.as_usize() >= self.origins.len() {
            return None;
        }
        let root = self.table.find(LocalTyVidKey(vid)).0;
        if matches!(
            self.table.probe_value(LocalTyVidKey(root)),
            LocalVarSlot::Known(_)
        ) {
            return None;
        }
        let idx = self.values.len() as u32;
        self.values.push(value);
        let _ = self
            .table
            .unify_var_value(LocalTyVidKey(root), LocalVarSlot::Known(idx));
        Some(self.dependents.remove(&root.as_u32()).unwrap_or_default())
    }
}
