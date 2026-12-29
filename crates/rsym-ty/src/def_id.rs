//! Compact 64-bit `DefId` and primitive IR wrapper types for `ArenaInterner`.

use std::fmt;

use ra_ap_rustc_type_ir as ty;
use ra_ap_rustc_type_ir::inherent::{self, SliceLike};
use ra_ap_rustc_type_ir::{
    DebruijnIndex, Flags, TypeFlags, TypeFoldable, TypeVisitable, TypeVisitor,
};

use crate::interner::ArenaInterner;

/// Compact 64-bit definition identifier matching `rsym`'s flat index design.
///
/// Just like `rustc`, we use one `DefId` type for all specific `DefId` associated
/// types on `rustc_type_ir::Interner`.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct DefId(pub u64);

impl DefId {
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Debug for DefId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DefId({})", self.0)
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for DefId {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, _visitor: &mut V) -> V::Result {
        use ra_ap_rustc_ast_ir::visit::VisitorResult;
        V::Result::output()
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for DefId {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        _folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(self)
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, _folder: &mut F) -> Self {
        self
    }
}

impl<'a> inherent::DefId<ArenaInterner<'a>> for DefId {
    fn is_local(self) -> bool {
        true
    }

    fn as_local(self) -> Option<DefId> {
        Some(self)
    }
}

/// Dummy span (compact ZST).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Span;

impl<'a> TypeVisitable<ArenaInterner<'a>> for Span {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, _visitor: &mut V) -> V::Result {
        use ra_ap_rustc_ast_ir::visit::VisitorResult;
        V::Result::output()
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Span {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        _folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(self)
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, _folder: &mut F) -> Self {
        self
    }
}

impl<'a> inherent::Span<ArenaInterner<'a>> for Span {
    fn dummy() -> Self {
        Span
    }
}

/// Compact interned symbol identifier borrowing strictly from the query arena / world `'a`.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Symbol<'a>(pub &'a str);

impl fmt::Debug for Symbol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl<'a> inherent::Symbol<ArenaInterner<'a>> for Symbol<'a> {
    fn is_kw_underscore_lifetime(self) -> bool {
        self.0 == "'_"
    }
}

/// Proof that an error was reported.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ErrorGuaranteed;

/// Constant allocation identifier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AllocId(pub u64);

/// Generic type parameter (`ParamTy`).
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct ParamTy<'a> {
    pub index: u32,
    pub name: Symbol<'a>,
}

impl fmt::Debug for ParamTy<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.name.0, self.index)
    }
}

impl inherent::ParamLike for ParamTy<'_> {
    fn index(self) -> u32 {
        self.index
    }
}

/// Generic const parameter (`ParamConst`).
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct ParamConst<'a> {
    pub index: u32,
    pub name: Symbol<'a>,
}

impl fmt::Debug for ParamConst<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.name.0, self.index)
    }
}

impl inherent::ParamLike for ParamConst<'_> {
    fn index(self) -> u32 {
        self.index
    }
}

/// Early-bound lifetime parameter (`EarlyParamRegion`).
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct EarlyParamRegion<'a> {
    pub index: u32,
    pub name: Symbol<'a>,
}

impl fmt::Debug for EarlyParamRegion<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.name.0, self.index)
    }
}

impl inherent::ParamLike for EarlyParamRegion<'_> {
    fn index(self) -> u32 {
        self.index
    }
}

/// Late-bound liberated lifetime parameter (`LateParamRegion`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LateParamRegion {
    pub scope: DefId,
    pub index: u32,
}

/// Function safety.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Safety {
    Safe,
    Unsafe,
}

impl<'a> inherent::Safety<ArenaInterner<'a>> for Safety {
    fn safe() -> Self {
        Safety::Safe
    }

    fn unsafe_mode() -> Self {
        Safety::Unsafe
    }

    fn is_safe(self) -> bool {
        matches!(self, Safety::Safe)
    }

    fn prefix_str(self) -> &'static str {
        match self {
            Safety::Safe => "",
            Safety::Unsafe => "unsafe ",
        }
    }
}

/// Feature flags exposed to the solver.
#[derive(Copy, Clone, Debug, Default)]
pub struct Features;

impl<'a> inherent::Features<ArenaInterner<'a>> for Features {
    fn generic_const_exprs(self) -> bool {
        false
    }

    fn generic_const_args(self) -> bool {
        false
    }

    fn coroutine_clone(self) -> bool {
        false
    }

    fn feature_bound_holds_in_crate(self, _symbol: Symbol<'a>) -> bool {
        false
    }
}

/// Generics descriptor for an item (parent + own generic param kinds).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GenericParamKind {
    Type,
    Lifetime,
    Const,
}

#[derive(Copy, Clone, Debug)]
pub struct GenericsOf {
    pub count: usize,
}

impl<'a> inherent::GenericsOf<ArenaInterner<'a>> for GenericsOf {
    fn count(&self) -> usize {
        self.count
    }
}

/// Scalar integer value for consts.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScalarInt {
    pub data: u128,
    pub size: u8,
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ScalarInt {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, _visitor: &mut V) -> V::Result {
        use ra_ap_rustc_ast_ir::visit::VisitorResult;
        V::Result::output()
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ScalarInt {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        _folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(self)
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, _folder: &mut F) -> Self {
        self
    }
}

/// Minimal `Pat` (pattern type) wrapper.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pat<'a>(pub &'a ty::PatternKind<ArenaInterner<'a>>);

impl<'a> inherent::IntoKind for Pat<'a> {
    type Kind = ty::PatternKind<ArenaInterner<'a>>;

    fn kind(self) -> Self::Kind {
        *self.0
    }
}

impl<'a> Flags for Pat<'a> {
    fn flags(&self) -> TypeFlags {
        TypeFlags::empty()
    }

    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        ty::INNERMOST
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for Pat<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.0.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for Pat<'a> {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        let folded = self.0.try_fold_with(folder)?;
        Ok(folder.cx().intern_pat(folded))
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        let folded = self.0.fold_with(folder);
        folder.cx().intern_pat(folded)
    }
}

impl<'a> ty::relate::Relate<ArenaInterner<'a>> for Pat<'a> {
    fn relate<R: ty::relate::TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> ty::relate::RelateResult<ArenaInterner<'a>, Self> {
        let kind = match (*a.0, *b.0) {
            (
                ty::PatternKind::Range { start: s1, end: e1 },
                ty::PatternKind::Range { start: s2, end: e2 },
            ) => ty::PatternKind::Range {
                start: relation.relate(s1, s2)?,
                end: relation.relate(e1, e2)?,
            },
            (ty::PatternKind::NotNull, ty::PatternKind::NotNull) => ty::PatternKind::NotNull,
            (ty::PatternKind::Or(l1), ty::PatternKind::Or(l2)) if l1.len() == l2.len() => {
                let mut out = Vec::with_capacity(l1.len());
                for (p1, p2) in l1.iter().zip(l2.iter()) {
                    out.push(relation.relate(p1, p2)?);
                }
                ty::PatternKind::Or(relation.cx().intern_pat_list(&out))
            }
            _ => return Err(ty::error::TypeError::Mismatch),
        };
        Ok(relation.cx().intern_pat(kind))
    }
}

/// Const `ValTree` wrapper.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValTree<'a>(pub &'a ty::ValTreeKind<ArenaInterner<'a>>);

impl<'a> inherent::IntoKind for ValTree<'a> {
    type Kind = ty::ValTreeKind<ArenaInterner<'a>>;

    fn kind(self) -> Self::Kind {
        *self.0
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ValTree<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.0.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ValTree<'a> {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        let folded = self.0.try_fold_with(folder)?;
        Ok(folder.cx().intern_valtree(folded))
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        let folded = self.0.fold_with(folder);
        folder.cx().intern_valtree(folded)
    }
}

/// Constant value (`ValueConst`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueConst<'a> {
    pub ty: crate::types::Ty<'a>,
    pub valtree: ValTree<'a>,
}

impl<'a> inherent::ValueConst<ArenaInterner<'a>> for ValueConst<'a> {
    fn ty(self) -> crate::types::Ty<'a> {
        self.ty
    }

    fn valtree(self) -> ValTree<'a> {
        self.valtree
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ValueConst<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        ty::try_visit!(self.ty.visit_with(visitor));
        self.valtree.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ValueConst<'a> {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(ValueConst {
            ty: self.ty.try_fold_with(folder)?,
            valtree: self.valtree.try_fold_with(folder)?,
        })
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        ValueConst {
            ty: self.ty.fold_with(folder),
            valtree: self.valtree.fold_with(folder),
        }
    }
}

/// Unevaluated const expression (`ExprConst`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExprConst<'a> {
    pub args: crate::types::GenericArgs<'a>,
}

impl<'a> inherent::ExprConst<ArenaInterner<'a>> for ExprConst<'a> {
    fn args(self) -> crate::types::GenericArgs<'a> {
        self.args
    }
}

impl<'a> TypeVisitable<ArenaInterner<'a>> for ExprConst<'a> {
    fn visit_with<V: TypeVisitor<ArenaInterner<'a>>>(&self, visitor: &mut V) -> V::Result {
        self.args.visit_with(visitor)
    }
}

impl<'a> TypeFoldable<ArenaInterner<'a>> for ExprConst<'a> {
    fn try_fold_with<F: ty::FallibleTypeFolder<ArenaInterner<'a>>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        Ok(ExprConst {
            args: self.args.try_fold_with(folder)?,
        })
    }

    fn fold_with<F: ty::TypeFolder<ArenaInterner<'a>>>(self, folder: &mut F) -> Self {
        ExprConst {
            args: self.args.fold_with(folder),
        }
    }
}

impl<'a> ty::relate::Relate<ArenaInterner<'a>> for ExprConst<'a> {
    fn relate<R: ty::relate::TypeRelation<ArenaInterner<'a>>>(
        relation: &mut R,
        a: Self,
        b: Self,
    ) -> ty::relate::RelateResult<ArenaInterner<'a>, Self> {
        let args = ty::relate::Relate::relate(relation, a.args, b.args)?;
        Ok(ExprConst { args })
    }
}

/// Compact `AdtDef` handle carrying only the ADT's `DefId` and flags.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AdtDef {
    pub def_id: DefId,
    pub is_struct: bool,
    pub is_phantom_data: bool,
    pub is_manually_drop: bool,
    pub is_fundamental: bool,
}

impl<'a> inherent::AdtDef<ArenaInterner<'a>> for AdtDef {
    fn def_id(self) -> DefId {
        self.def_id
    }

    fn is_struct(self) -> bool {
        self.is_struct
    }

    fn is_packed(self) -> bool {
        false
    }

    fn struct_tail_ty(
        self,
        interner: ArenaInterner<'a>,
    ) -> Option<ty::EarlyBinder<ArenaInterner<'a>, crate::types::Ty<'a>>> {
        let rec = interner.world().adt(self.def_id);
        rec.fields
            .last()
            .map(|f| ty::EarlyBinder::bind(interner.lower_ty(f)))
    }

    fn is_phantom_data(self) -> bool {
        self.is_phantom_data
    }

    fn is_manually_drop(self) -> bool {
        self.is_manually_drop
    }

    fn field_representing_type_info(
        self,
        _interner: ArenaInterner<'a>,
        _args: crate::types::GenericArgs<'a>,
    ) -> Option<ty::FieldInfo<ArenaInterner<'a>>> {
        None
    }

    fn all_field_tys(
        self,
        interner: ArenaInterner<'a>,
    ) -> ty::EarlyBinder<ArenaInterner<'a>, impl IntoIterator<Item = crate::types::Ty<'a>>> {
        let rec = interner.world().adt(self.def_id);
        let tys: Vec<_> = rec.fields.iter().map(|f| interner.lower_ty(f)).collect();
        ty::EarlyBinder::bind(tys)
    }

    fn sizedness_constraint(
        self,
        interner: ArenaInterner<'a>,
        _sizedness: ty::solve::SizedTraitKind,
    ) -> Option<ty::EarlyBinder<ArenaInterner<'a>, crate::types::Ty<'a>>> {
        let rec = interner.world().adt(self.def_id);
        rec.fields
            .last()
            .map(|f| ty::EarlyBinder::bind(interner.lower_ty(f)))
    }

    fn is_fundamental(self) -> bool {
        self.is_fundamental
    }

    fn destructor(self, _interner: ArenaInterner<'a>) -> Option<ty::solve::AdtDestructorKind> {
        None
    }
}
