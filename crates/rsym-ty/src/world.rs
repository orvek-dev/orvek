//! Flat, read-only `MockWorld` tables representing `rsym`'s future `mmap` index.
//!
//! Completely decoupled from any solver lifetime `'a`, zero `salsa`, zero `Arc` cycles,
//! zero global interners. An ephemeral `ArenaInterner<'a>` borrows `&'a MockWorld` and
//! materializes only the types/clauses touched by a single query into its `bumpalo::Bump`.

use ra_ap_rustc_ast_ir::{FloatTy, IntTy, Mutability, UintTy};
use ra_ap_rustc_type_ir::lang_items::{
    SolverAdtLangItem, SolverProjectionLangItem, SolverTraitLangItem,
};
use ra_ap_rustc_type_ir::{ImplPolarity, PredicatePolarity, Variance};
use rustc_hash::FxHashMap;

use crate::def_id::{AdtDef, DefId, GenericParamKind, Symbol};

/// Flat, arena-independent generic parameter descriptor.
#[derive(Clone, Debug)]
pub struct GenericParamDesc {
    pub index: u32,
    pub name: String,
    pub kind: GenericParamKind,
}

/// Flat, arena-independent region descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldRegion {
    Static,
    Erased,
    EarlyParam { index: u32, name: String },
    LateParam { scope: DefId, index: u32 },
    Bound { debruijn: u32, var: u32 },
}

/// Flat, arena-independent generic argument descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldArg {
    Ty(WorldTy),
    Region(WorldRegion),
}

/// Flat, arena-independent type descriptor (analogous to on-disk flat signature bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldTy {
    Bool,
    Char,
    Str,
    Never,
    Int(IntTy),
    Uint(UintTy),
    Float(FloatTy),
    Adt(DefId, Vec<WorldArg>),
    Ref(WorldRegion, Box<WorldTy>, Mutability),
    RawPtr(Box<WorldTy>, Mutability),
    Slice(Box<WorldTy>),
    Tuple(Vec<WorldTy>),
    Param {
        index: u32,
        name: String,
    },
    Projection {
        assoc_def_id: DefId,
        args: Vec<WorldArg>,
    },
    Opaque {
        def_id: DefId,
        args: Vec<WorldArg>,
    },
    FnDef(DefId, Vec<WorldArg>),
}

/// Flat trait reference descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldTraitRef {
    pub trait_id: DefId,
    pub args: Vec<WorldArg>,
}

/// Flat clause descriptor (trait bound, projection bound, outlives bound).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldClause {
    Trait {
        trait_ref: WorldTraitRef,
        polarity: PredicatePolarity,
    },
    Projection {
        assoc_def_id: DefId,
        args: Vec<WorldArg>,
        term: WorldTy,
    },
    TypeOutlives {
        ty: WorldTy,
        region: WorldRegion,
    },
    RegionOutlives {
        a: WorldRegion,
        b: WorldRegion,
    },
}

/// Fast-dispatch self-type key for `for_each_relevant_impl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImplSelfKey {
    Blanket,
    Adt(DefId),
    Int(IntTy),
    Uint(UintTy),
    Float(FloatTy),
    Bool,
    Char,
    Str,
    Ref,
    RawPtr,
    Slice,
    Tuple,
}

#[derive(Clone, Debug)]
pub struct AdtRecord {
    pub def_id: DefId,
    pub name: String,
    pub is_struct: bool,
    pub is_phantom_data: bool,
    pub is_manually_drop: bool,
    pub is_fundamental: bool,
    pub generics: Vec<GenericParamDesc>,
    pub variances: Vec<Variance>,
    pub fields: Vec<WorldTy>,
    pub lang_item: Option<SolverAdtLangItem>,
}

#[derive(Clone, Debug)]
pub struct TraitRecord {
    pub def_id: DefId,
    pub name: String,
    pub generics: Vec<GenericParamDesc>, // includes Self at index 0
    pub is_auto: bool,
    pub is_coinductive: bool,
    pub is_dyn_compatible: bool,
    pub is_unsafe: bool,
    pub is_fundamental: bool,
    pub super_predicates: Vec<WorldClause>,
    pub implied_predicates: Vec<WorldClause>,
    pub assoc_types: Vec<DefId>,
    pub lang_item: Option<SolverTraitLangItem>,
}

#[derive(Clone, Debug)]
pub struct AssocTyRecord {
    pub def_id: DefId,
    pub name: String,
    /// Parent trait (for trait assoc ty) or impl (for impl assoc ty).
    pub parent: DefId,
    pub is_trait_item: bool,
    /// Full generics (parent generics ++ own generics).
    pub generics: Vec<GenericParamDesc>,
    /// Own generic count (for GATs > 0).
    pub own_generics_count: usize,
    /// Own predicates (e.g. `where Self: 'a` on a GAT).
    pub own_predicates: Vec<WorldClause>,
    /// Item bounds (e.g. `type CallFuture<'a>: Future<Output = Response>`).
    pub item_bounds: Vec<WorldClause>,
    /// Concrete RHS type (for impl assoc ty or default assoc ty).
    pub ty: Option<WorldTy>,
    pub lang_item: Option<SolverProjectionLangItem>,
}

#[derive(Clone, Debug)]
pub struct OpaqueTyRecord {
    pub def_id: DefId,
    pub name: String,
    pub generics: Vec<GenericParamDesc>,
    pub item_bounds: Vec<WorldClause>,
    pub hidden_ty: Option<WorldTy>,
}

#[derive(Clone, Debug)]
pub struct ImplRecord {
    pub def_id: DefId,
    pub trait_id: DefId,
    pub self_key: ImplSelfKey,
    pub generics: Vec<GenericParamDesc>,
    pub trait_ref: WorldTraitRef,
    pub predicates: Vec<WorldClause>,
    pub polarity: ImplPolarity,
    pub is_default: bool,
    /// Map from `trait_assoc_ty_def_id` -> `impl_assoc_ty_def_id`.
    pub assoc_items: Vec<(DefId, DefId)>,
}

#[derive(Clone, Debug)]
pub struct FnRecord {
    pub def_id: DefId,
    pub name: String,
    pub generics: Vec<GenericParamDesc>,
    pub inputs: Vec<WorldTy>,
    pub output: WorldTy,
}

#[derive(Clone, Debug)]
pub enum DefRecord {
    Adt(AdtRecord),
    Trait(TraitRecord),
    AssocTy(AssocTyRecord),
    OpaqueTy(OpaqueTyRecord),
    Impl(ImplRecord),
    Fn(FnRecord),
}

#[derive(Default, Clone, Debug)]
pub struct TraitImplIndex {
    pub blanket: Vec<DefId>,
    pub by_key: FxHashMap<ImplSelfKey, Vec<DefId>>,
}

/// Flat read-only world table — lives outside all query arenas, shared immutably.
#[derive(Default, Debug)]
pub struct SolverWorld {
    defs: Vec<DefRecord>,
    impls_by_trait: FxHashMap<DefId, TraitImplIndex>,
    trait_lang_items: FxHashMap<SolverTraitLangItem, DefId>,
    adt_lang_items: FxHashMap<SolverAdtLangItem, DefId>,
    proj_lang_items: FxHashMap<SolverProjectionLangItem, DefId>,
}

impl SolverWorld {
    pub fn new() -> Self {
        Self::default()
    }

    fn push_def(&mut self, make: impl FnOnce(DefId) -> DefRecord) -> DefId {
        let id = DefId::new(self.defs.len() as u64);
        let rec = make(id);
        self.defs.push(rec);
        id
    }

    pub fn add_adt(
        &mut self,
        name: impl Into<String>,
        generics: Vec<GenericParamDesc>,
        fields: Vec<WorldTy>,
        lang_item: Option<SolverAdtLangItem>,
    ) -> DefId {
        let name = name.into();
        let variances = vec![Variance::Invariant; generics.len()];
        let id = self.push_def(|def_id| {
            DefRecord::Adt(AdtRecord {
                def_id,
                name,
                is_struct: true,
                is_phantom_data: false,
                is_manually_drop: false,
                is_fundamental: false,
                generics,
                variances,
                fields,
                lang_item,
            })
        });
        if let Some(li) = lang_item {
            self.adt_lang_items.insert(li, id);
        }
        id
    }

    pub fn set_adt_variances(&mut self, adt_id: DefId, variances: Vec<Variance>) {
        if let DefRecord::Adt(rec) = &mut self.defs[adt_id.index()] {
            rec.variances = variances;
        }
    }

    pub fn add_trait(
        &mut self,
        name: impl Into<String>,
        extra_generics: Vec<GenericParamDesc>,
        is_auto: bool,
        lang_item: Option<SolverTraitLangItem>,
    ) -> DefId {
        let name = name.into();
        let mut generics = Vec::with_capacity(1 + extra_generics.len());
        generics.push(GenericParamDesc {
            index: 0,
            name: "Self".to_owned(),
            kind: GenericParamKind::Type,
        });
        generics.extend(extra_generics);

        let is_coinductive = is_auto
            || matches!(
                lang_item,
                Some(
                    SolverTraitLangItem::Sized
                        | SolverTraitLangItem::MetaSized
                        | SolverTraitLangItem::PointeeSized
                )
            );
        let id = self.push_def(|def_id| {
            DefRecord::Trait(TraitRecord {
                def_id,
                name,
                generics,
                is_auto,
                is_coinductive,
                is_dyn_compatible: true,
                is_unsafe: false,
                is_fundamental: false,
                super_predicates: Vec::new(),
                implied_predicates: Vec::new(),
                assoc_types: Vec::new(),
                lang_item,
            })
        });
        if let Some(li) = lang_item {
            self.trait_lang_items.insert(li, id);
        }
        id
    }

    pub fn set_trait_super_predicates(
        &mut self,
        trait_id: DefId,
        super_predicates: Vec<WorldClause>,
    ) {
        if let DefRecord::Trait(rec) = &mut self.defs[trait_id.index()] {
            rec.implied_predicates = super_predicates.clone();
            rec.super_predicates = super_predicates;
        }
    }

    pub fn add_trait_assoc_ty(
        &mut self,
        trait_id: DefId,
        name: impl Into<String>,
        own_generics: Vec<GenericParamDesc>,
        own_predicates: Vec<WorldClause>,
        item_bounds: Vec<WorldClause>,
        lang_item: Option<SolverProjectionLangItem>,
    ) -> DefId {
        let name = name.into();
        let parent_generics = self.trait_rec(trait_id).generics.clone();
        let own_generics_count = own_generics.len();
        let mut generics = parent_generics;
        generics.extend(own_generics);

        let id = self.push_def(|def_id| {
            DefRecord::AssocTy(AssocTyRecord {
                def_id,
                name,
                parent: trait_id,
                is_trait_item: true,
                generics,
                own_generics_count,
                own_predicates,
                item_bounds,
                ty: None,
                lang_item,
            })
        });
        if let DefRecord::Trait(t) = &mut self.defs[trait_id.index()] {
            t.assoc_types.push(id);
        }
        if let Some(li) = lang_item {
            self.proj_lang_items.insert(li, id);
        }
        id
    }

    pub fn set_assoc_ty_item_bounds(&mut self, assoc_id: DefId, item_bounds: Vec<WorldClause>) {
        if let DefRecord::AssocTy(rec) = &mut self.defs[assoc_id.index()] {
            rec.item_bounds = item_bounds;
        }
    }

    pub fn add_opaque_ty(
        &mut self,
        name: impl Into<String>,
        generics: Vec<GenericParamDesc>,
        item_bounds: Vec<WorldClause>,
        hidden_ty: Option<WorldTy>,
    ) -> DefId {
        let name = name.into();
        self.push_def(|def_id| {
            DefRecord::OpaqueTy(OpaqueTyRecord {
                def_id,
                name,
                generics,
                item_bounds,
                hidden_ty,
            })
        })
    }

    pub fn set_opaque_item_bounds(&mut self, opaque_id: DefId, item_bounds: Vec<WorldClause>) {
        if let DefRecord::OpaqueTy(rec) = &mut self.defs[opaque_id.index()] {
            rec.item_bounds = item_bounds;
        }
    }

    pub fn add_impl(
        &mut self,
        trait_id: DefId,
        generics: Vec<GenericParamDesc>,
        trait_ref: WorldTraitRef,
        predicates: Vec<WorldClause>,
        polarity: ImplPolarity,
    ) -> DefId {
        let self_key = Self::classify_self_ty(&trait_ref.args[0]);
        let id = self.push_def(|def_id| {
            DefRecord::Impl(ImplRecord {
                def_id,
                trait_id,
                self_key,
                generics,
                trait_ref,
                predicates,
                polarity,
                is_default: false,
                assoc_items: Vec::new(),
            })
        });
        let idx = self.impls_by_trait.entry(trait_id).or_default();
        if self_key == ImplSelfKey::Blanket {
            idx.blanket.push(id);
        } else {
            idx.by_key.entry(self_key).or_default().push(id);
        }
        id
    }

    pub fn add_impl_assoc_ty(
        &mut self,
        impl_id: DefId,
        trait_assoc_id: DefId,
        name: impl Into<String>,
        own_generics: Vec<GenericParamDesc>,
        ty: WorldTy,
    ) -> DefId {
        let name = name.into();
        let parent_generics = self.impl_rec(impl_id).generics.clone();
        let own_generics_count = own_generics.len();
        let mut generics = parent_generics;
        generics.extend(own_generics);

        let id = self.push_def(|def_id| {
            DefRecord::AssocTy(AssocTyRecord {
                def_id,
                name,
                parent: impl_id,
                is_trait_item: false,
                generics,
                own_generics_count,
                own_predicates: Vec::new(),
                item_bounds: Vec::new(),
                ty: Some(ty),
                lang_item: None,
            })
        });
        if let DefRecord::Impl(imp) = &mut self.defs[impl_id.index()] {
            imp.assoc_items.push((trait_assoc_id, id));
        }
        id
    }

    fn classify_self_ty(arg: &WorldArg) -> ImplSelfKey {
        match arg {
            WorldArg::Ty(ty) => match ty {
                WorldTy::Adt(id, _) => ImplSelfKey::Adt(*id),
                WorldTy::Int(i) => ImplSelfKey::Int(*i),
                WorldTy::Uint(u) => ImplSelfKey::Uint(*u),
                WorldTy::Float(f) => ImplSelfKey::Float(*f),
                WorldTy::Bool => ImplSelfKey::Bool,
                WorldTy::Char => ImplSelfKey::Char,
                WorldTy::Str => ImplSelfKey::Str,
                WorldTy::Ref(..) => ImplSelfKey::Ref,
                WorldTy::RawPtr(..) => ImplSelfKey::RawPtr,
                WorldTy::Slice(..) => ImplSelfKey::Slice,
                WorldTy::Tuple(..) => ImplSelfKey::Tuple,
                WorldTy::Param { .. }
                | WorldTy::Projection { .. }
                | WorldTy::Opaque { .. }
                | WorldTy::Never
                | WorldTy::FnDef(..) => ImplSelfKey::Blanket,
            },
            WorldArg::Region(_) => ImplSelfKey::Blanket,
        }
    }

    #[inline]
    pub fn def(&self, id: DefId) -> &DefRecord {
        &self.defs[id.index()]
    }

    #[inline]
    pub fn adt(&self, id: DefId) -> &AdtRecord {
        match self.def(id) {
            DefRecord::Adt(r) => r,
            other => panic!("expected Adt for {id:?}, found {other:?}"),
        }
    }

    #[inline]
    pub fn adt_def(&self, id: DefId) -> AdtDef {
        let r = self.adt(id);
        AdtDef {
            def_id: r.def_id,
            is_struct: r.is_struct,
            is_phantom_data: r.is_phantom_data,
            is_manually_drop: r.is_manually_drop,
            is_fundamental: r.is_fundamental,
        }
    }

    #[inline]
    pub fn trait_rec(&self, id: DefId) -> &TraitRecord {
        match self.def(id) {
            DefRecord::Trait(r) => r,
            other => panic!("expected Trait for {id:?}, found {other:?}"),
        }
    }

    #[inline]
    pub fn assoc_ty(&self, id: DefId) -> &AssocTyRecord {
        match self.def(id) {
            DefRecord::AssocTy(r) => r,
            other => panic!("expected AssocTy for {id:?}, found {other:?}"),
        }
    }

    #[inline]
    pub fn opaque_ty(&self, id: DefId) -> &OpaqueTyRecord {
        match self.def(id) {
            DefRecord::OpaqueTy(r) => r,
            other => panic!("expected OpaqueTy for {id:?}, found {other:?}"),
        }
    }

    #[inline]
    pub fn impl_rec(&self, id: DefId) -> &ImplRecord {
        match self.def(id) {
            DefRecord::Impl(r) => r,
            other => panic!("expected Impl for {id:?}, found {other:?}"),
        }
    }

    #[inline]
    pub fn fn_rec(&self, id: DefId) -> &FnRecord {
        match self.def(id) {
            DefRecord::Fn(r) => r,
            other => panic!("expected Fn for {id:?}, found {other:?}"),
        }
    }

    pub fn generics(&self, id: DefId) -> &[GenericParamDesc] {
        match self.def(id) {
            DefRecord::Adt(r) => &r.generics,
            DefRecord::Trait(r) => &r.generics,
            DefRecord::AssocTy(r) => &r.generics,
            DefRecord::OpaqueTy(r) => &r.generics,
            DefRecord::Impl(r) => &r.generics,
            DefRecord::Fn(r) => &r.generics,
        }
    }

    pub fn item_name(&self, id: DefId) -> Symbol<'_> {
        let name = match self.def(id) {
            DefRecord::Adt(r) => r.name.as_str(),
            DefRecord::Trait(r) => r.name.as_str(),
            DefRecord::AssocTy(r) => r.name.as_str(),
            DefRecord::OpaqueTy(r) => r.name.as_str(),
            DefRecord::Impl(_) => "impl",
            DefRecord::Fn(r) => r.name.as_str(),
        };
        Symbol(name)
    }

    pub fn trait_impl_index(&self, trait_id: DefId) -> Option<&TraitImplIndex> {
        self.impls_by_trait.get(&trait_id)
    }

    pub fn trait_lang_item(&self, item: SolverTraitLangItem) -> Option<DefId> {
        self.trait_lang_items.get(&item).copied()
    }

    pub fn adt_lang_item(&self, item: SolverAdtLangItem) -> Option<DefId> {
        self.adt_lang_items.get(&item).copied()
    }

    pub fn proj_lang_item(&self, item: SolverProjectionLangItem) -> Option<DefId> {
        self.proj_lang_items.get(&item).copied()
    }

    pub fn as_trait_lang_item(&self, id: DefId) -> Option<SolverTraitLangItem> {
        match self.def(id) {
            DefRecord::Trait(r) => r.lang_item,
            _ => None,
        }
    }

    /// Returns `true` if `trait_id` is an auto trait or a builtin compiler lang-item trait
    /// that cannot own associated types (passing a `NormalizesTo` goal for such a trait to
    /// `rustc_next_trait_solver` panics).
    pub fn trait_forbids_assoc_types(&self, trait_id: DefId) -> bool {
        match self.def(trait_id) {
            DefRecord::Trait(r) => {
                r.is_auto
                    || matches!(
                        r.lang_item,
                        Some(
                            SolverTraitLangItem::Sized
                                | SolverTraitLangItem::MetaSized
                                | SolverTraitLangItem::PointeeSized
                                | SolverTraitLangItem::Copy
                                | SolverTraitLangItem::Clone
                                | SolverTraitLangItem::TrivialClone
                                | SolverTraitLangItem::FnPtrTrait
                                | SolverTraitLangItem::Tuple
                                | SolverTraitLangItem::FusedIterator
                                | SolverTraitLangItem::Unsize
                                | SolverTraitLangItem::Destruct
                                | SolverTraitLangItem::TransmuteTrait
                                | SolverTraitLangItem::BikeshedGuaranteedNoDrop
                                | SolverTraitLangItem::AsyncFnKindHelper
                        )
                    )
            }
            _ => true,
        }
    }

    pub fn as_adt_lang_item(&self, id: DefId) -> Option<SolverAdtLangItem> {
        match self.def(id) {
            DefRecord::Adt(r) => r.lang_item,
            _ => None,
        }
    }

    pub fn as_proj_lang_item(&self, id: DefId) -> Option<SolverProjectionLangItem> {
        match self.def(id) {
            DefRecord::AssocTy(r) => r.lang_item,
            _ => None,
        }
    }

    pub fn num_defs(&self) -> usize {
        self.defs.len()
    }
}
