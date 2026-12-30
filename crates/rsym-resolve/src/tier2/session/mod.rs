//! Lazy `Tier2Session` bridging `Resolver`/`DirtyOverlay` <-> ephemeral `rsym_ty::SolverWorld`
//! and `ra-ap-rustc_next_trait_solver` trait/projection goals.

use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use ra_ap_rustc_ast_ir::Mutability;
use ra_ap_rustc_type_ir::lang_items::{SolverProjectionLangItem, SolverTraitLangItem};
use ra_ap_rustc_type_ir::solve::Certainty;
use ra_ap_rustc_type_ir::{AliasTyKind, ImplPolarity, PredicatePolarity};
use ra_ap_rustc_type_ir::{InferCtxtLike, Interner};
use rsym_store::{DefKind, SHARD_KIND_SYSROOT, hash64_str, unpack_kind};
use rsym_ty::def_id::GenericParamKind;
use rsym_ty::types::{AliasTy, GenericArg, ParamEnv, TraitRef};
use rsym_ty::world::{
    GenericParamDesc, WorldArg, WorldClause, WorldRegion, WorldTraitRef, WorldTy,
};
use rsym_ty::{DefId as TyDefId, QueryArena, SolverContext, SolverWorld};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::resolver::Resolver;
use crate::sig::{
    OuterWrapper, ParsedFullImpl, ParsedTraitBound, TypeExpr, parse_adt_generics_and_tuple_fields,
    parse_full_impl, parse_impl_header, parse_trait_header, parse_type_alias_target,
    strip_raw_ident,
};
use crate::types::GlobalDefId;

use super::helpers::{
    collect_type_heads, lift_solver_to_world_ty, lift_solver_ty, pad_args_to_len,
    primitive_world_ty, self_ty_fps_for_head, unify_type_pattern,
};
use super::{FnParamEnv, MAX_IMPLS_PER_TRAIT, MAX_LOAD_TRAIT_DEPTH, MethodTraitsEntry};

mod auto_bounds;
mod bounds;
mod iter_bounds;
mod solver_bridge;

use auto_bounds::{
    adt_leading_attrs_are_trait_benign, classify_explicit_sysroot_trait_path,
    classify_macro_rules_shape, classify_std_special_trait_name,
    file_has_suspicious_macro_for_ident, is_callable_trait_name, is_known_non_copy_sysroot_adt,
    is_known_non_display_sysroot_adt, is_non_alias_builtin_head, with_canonical_head, wrap_ref_ty,
};
pub(super) use auto_bounds::{is_auto_trait_name, primitive_satisfies_std_trait};

/// Lightweight `Copy` lexical scope for bound verification and scoped type comparisons.
#[derive(Clone, Copy)]
pub(crate) struct BoundScope<'a> {
    pub crate_id: u16,
    pub mod_id: u32,
    pub inline: &'a [String],
}

impl<'a> BoundScope<'a> {
    #[inline]
    pub(in crate::tier2) const fn new(crate_id: u16, mod_id: u32, inline: &'a [String]) -> Self {
        Self {
            crate_id,
            mod_id,
            inline,
        }
    }
}

/// Lightweight `Copy` context pairing the impl definition scope, query evaluation scope, and
/// generic parameter environment for bound verification.
#[derive(Clone, Copy)]
pub(in crate::tier2) struct BoundCtx<'a> {
    pub impl_scope: BoundScope<'a>,
    pub query_scope: BoundScope<'a>,
    pub param_env: &'a FnParamEnv,
}

impl<'a> BoundCtx<'a> {
    #[inline]
    pub(in crate::tier2) const fn new(
        impl_scope: BoundScope<'a>,
        query_scope: BoundScope<'a>,
        param_env: &'a FnParamEnv,
    ) -> Self {
        Self {
            impl_scope,
            query_scope,
            param_env,
        }
    }

    #[inline]
    pub(super) const fn with_impl_scope(self, impl_scope: BoundScope<'a>) -> Self {
        Self { impl_scope, ..self }
    }

    #[inline]
    pub(super) const fn as_scoped_cmp(self) -> ScopedTypeCmp<'a> {
        ScopedTypeCmp::new(self.query_scope, self.impl_scope, self.param_env)
    }
}

/// Lightweight `Copy` context bundling the two lexical scopes and generic parameter environment
/// for [`Tier2Session::compare_scoped_types`].
#[derive(Clone, Copy)]
pub(super) struct ScopedTypeCmp<'a> {
    pub a: BoundScope<'a>,
    pub b: BoundScope<'a>,
    pub param_env: &'a FnParamEnv,
}

impl<'a> ScopedTypeCmp<'a> {
    #[inline]
    pub(super) const fn new(
        a: BoundScope<'a>,
        b: BoundScope<'a>,
        param_env: &'a FnParamEnv,
    ) -> Self {
        Self { a, b, param_env }
    }
}

#[derive(Clone)]
pub(super) struct AdtDefaultsEntry {
    pub crate_id: u16,
    pub owner_mod: u32,
    pub param_names: Vec<String>,
    pub defaults: Vec<Option<TypeExpr>>,
}

pub(super) struct PathResolveEntry {
    crate_id: u16,
    from_mod: u32,
    enclosing_item: Option<u32>,
    is_global: bool,
    inline_path: Vec<String>,
    segments: Vec<String>,
    defs: Vec<GlobalDefId>,
    unwrapped_first: Option<Option<GlobalDefId>>,
}

#[inline]
fn hash_path_resolve_key<S: AsRef<str>>(
    crate_id: u16,
    from_mod: u32,
    enclosing_item: Option<u32>,
    is_global: bool,
    inline_path: &[String],
    segments: &[S],
) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    crate_id.hash(&mut h);
    from_mod.hash(&mut h);
    enclosing_item.hash(&mut h);
    is_global.hash(&mut h);
    inline_path.len().hash(&mut h);
    for s in inline_path {
        s.as_str().hash(&mut h);
    }
    segments.len().hash(&mut h);
    for s in segments {
        s.as_ref().hash(&mut h);
    }
    h.finish()
}

#[inline]
fn entry_matches<S: AsRef<str>>(
    e: &PathResolveEntry,
    crate_id: u16,
    from_mod: u32,
    enclosing_item: Option<u32>,
    is_global: bool,
    inline_path: &[String],
    segments: &[S],
) -> bool {
    e.crate_id == crate_id
        && e.from_mod == from_mod
        && e.enclosing_item == enclosing_item
        && e.is_global == is_global
        && e.inline_path.len() == inline_path.len()
        && e.segments.len() == segments.len()
        && e.inline_path
            .iter()
            .zip(inline_path.iter())
            .all(|(a, b)| a == b)
        && e.segments
            .iter()
            .zip(segments.iter())
            .all(|(a, b)| a.as_str() == b.as_ref())
}

/// Request-scoped path lookup memoization shared across all Tier 2 lookups in one query.
/// Zero-allocation hash lookup on hits; caches both resolved targets and empty failures so
/// identical `(scope, path)` queries never repeat failed or deep re-export searches within one
/// request; dropped 100% with `Tier2Session`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_path_with_cache(
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    cache: &mut FxHashMap<u64, Vec<PathResolveEntry>>,
    from_crate: u16,
    from_mod: u32,
    inline_path: &[String],
    enclosing_item: Option<u32>,
    segments: &[&str],
    is_global: bool,
) -> Vec<GlobalDefId> {
    if segments.is_empty() {
        return Vec::new();
    }
    let h = hash_path_resolve_key(
        from_crate,
        from_mod,
        enclosing_item,
        is_global,
        inline_path,
        segments,
    );
    if let Some(bucket) = cache.get(&h)
        && let Some(e) = bucket.iter().find(|e| {
            entry_matches(
                e,
                from_crate,
                from_mod,
                enclosing_item,
                is_global,
                inline_path,
                segments,
            )
        })
    {
        return e.defs.clone();
    }
    let resolved = resolver.resolve_path_with_overlay(
        from_crate,
        from_mod,
        inline_path,
        enclosing_item,
        segments,
        is_global,
        0,
        overlay,
    );
    cache.entry(h).or_default().push(PathResolveEntry {
        crate_id: from_crate,
        from_mod,
        enclosing_item,
        is_global,
        inline_path: inline_path.to_vec(),
        segments: segments.iter().map(|s| (*s).to_owned()).collect(),
        defs: resolved.clone(),
        unwrapped_first: None,
    });
    resolved
}

/// Conservative three-state trait bound result for lightweight auto-trait / negative-impl /
/// `Copy` checks: only `Unsatisfied` excludes a candidate; `Satisfied` and `Unknown` preserve it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BoundResult {
    Satisfied,
    Unsatisfied,
    Unknown,
}

pub(super) type FnLocalUsesMap = FxHashMap<String, Vec<(Vec<String>, bool)>>;
pub(super) type DerefChainCacheKey = (u16, u32, Option<u32>, String);

/// Verified canonical standard library trait identity for special lightweight bound checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum StdSpecialTrait {
    Auto(&'static str),
    Copy,
    Clone,
    Display,
    Debug,
    AsRef,
    IntoIterator,
    Iterator,
    Step,
    Not,
}

struct AdtTraitImplInfo {
    has_derive: bool,
    has_negative: bool,
    explicit_sigs: Vec<(u16, u32, Vec<String>, String)>,
}

struct OverlayTraitImplCand {
    crate_id: u16,
    owning_mod: u32,
    inline_path: Vec<String>,
    trait_path: Option<Vec<String>>,
    trait_is_global: bool,
    signature: String,
    is_derived: bool,
}

#[derive(Clone, Debug)]
pub(super) enum SameCrateMacroShape {
    /// Every inspected arm expands to an enum variant of one fixed type (e.g. `rsym-parser`'s `T!` -> `SyntaxKind`).
    FixedType(TypeExpr),
    /// Statement/assertion macro returning `()` (e.g. `assert_eq_printed!`, `assert_clean!`).
    Unit,
}

pub(super) type TraitAssocBoundsEntry =
    ((u16, u32), Vec<(String, Vec<crate::sig::ParsedTraitBound>)>);

/// Certainty propagated from `ra-ap-rustc_next_trait_solver` deep alias normalization.
/// Display/ranking may still use a partially normalized `Maybe` type, while strict reference
/// verification & rename require `Yes`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum NormCertainty {
    Yes,
    Maybe,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedAssocTy {
    pub(crate) ty: TypeExpr,
    pub(crate) world_ty: Option<WorldTy>,
    pub(crate) certainty: NormCertainty,
}

pub(crate) struct Tier2Session<'r> {
    pub(super) resolver: &'r Resolver,
    pub(super) overlay: Option<&'r DirtyOverlay>,
    pub(super) world: SolverWorld,
    pub(super) adt_map: FxHashMap<GlobalDefId, TyDefId>,
    pub(super) adt_rev: FxHashMap<TyDefId, GlobalDefId>,
    /// Trait `GlobalDefId`s already materialized with `impl Trait / SuperTrait for dyn Trait`.
    pub(super) materialized_dyn_adts: FxHashSet<GlobalDefId>,
    /// Synthetic opaque/dyn-with-assoc ADTs -> `(original TypeExpr, ordered param names)`
    /// for lossless lift restoration (including generic-param-dependent `impl Trait<Assoc = T>`).
    pub(super) opaque_rev: FxHashMap<TyDefId, (TypeExpr, Vec<String>)>,
    /// Ephemeral per-query generic parameter defaults for interned ADTs (e.g. `Vec<T, A = Global>`).
    pub(super) adt_defaults: FxHashMap<GlobalDefId, AdtDefaultsEntry>,
    pub(super) trait_map: FxHashMap<GlobalDefId, TyDefId>,
    pub(super) trait_rev: FxHashMap<TyDefId, GlobalDefId>,
    pub(super) assoc_map: FxHashMap<(TyDefId, String), TyDefId>,
    pub(super) synth_adts: FxHashMap<String, TyDefId>,
    pub(super) synth_traits: FxHashMap<String, TyDefId>,
    /// `(trait_ty_id, head_key)` pairs already materialized in `SolverWorld` (head_key `""` = blanket loaded).
    pub(super) loaded_trait_heads: FxHashSet<(TyDefId, String)>,
    /// Dependency traits discovered when materializing blanket (`self_head == ""`) or generic
    /// wrapper (`self_head == "Blocking" | "Range" | ...`) impls of `trait_id` so subsequent
    /// `ensure_impls_loaded(trait_id, ..., target_heads)` calls ALSO load dep traits for newly
    /// introduced inner type heads (e.g. `Blocking<Stdout>` after `Blocking<Stderr>`, or
    /// `Range<u16>` after `Range<usize>`) on a warm `Tier2Session`!
    pub(super) trait_dep_traits: FxHashMap<(TyDefId, String), Vec<(TyDefId, String)>>,
    /// `(trait_id, impl_or_derived_adt_gid)` so multiple `#[derive(A, B)]` on the same ADT
    /// each materialize into `SolverWorld` independently!
    pub(super) loaded_impl_defs: FxHashSet<(TyDefId, GlobalDefId)>,
    /// Ephemeral per-query FST index: `clean_method_name -> (trait_gid -> method_gid, prelude_trait_name -> (trait_gid, method_gid))`.
    /// Eliminates `CrateModTree::build` thrashing inside `find_in_scope_trait_method`!
    pub(super) method_traits_cache: FxHashMap<String, MethodTraitsEntry>,
    /// Ephemeral per-query cache of immediate super-traits (`trait_gid -> Vec<super_trait_gid>`).
    pub(super) super_traits_cache: FxHashMap<GlobalDefId, Vec<GlobalDefId>>,
    /// Ephemeral per-query cache of resolved canonical lang traits (`"Deref"`, `"Iterator"`, ...).
    pub(super) lang_traits_cache: FxHashMap<String, TyDefId>,
    /// Ephemeral per-query unified cache of `resolve_path_with_overlay` (hits + negative empty
    /// results + lazily computed alias unwrap), bucketed by zero-alloc `u64` hash.
    pub(super) path_resolve_cache: FxHashMap<u64, Vec<PathResolveEntry>>,
    /// Ephemeral per-query cache of concrete `deref_chain` results alongside whether any step
    /// depended on `Certainty::Maybe` deep normalization (so warm hits never drop uncertainty!).
    pub(super) deref_chain_cache: FxHashMap<DerefChainCacheKey, (Vec<TypeExpr>, bool)>,
    /// Ephemeral per-query cache of concrete 0-extra-arg trait goals (e.g. `Global: Allocator`)
    /// so repeated `Vec`/`Arc`/`Box` method probes inside one function don't re-run the solver.
    pub(super) concrete_trait_goal_cache: FxHashMap<(TyDefId, TyDefId), bool>,
    /// Lazy fn-local `use ...;` texts for the currently analyzed function (empty 99% of the time;
    /// only resolved on demand when a method call or type lookup needs them!).
    pub(super) pending_fn_local_uses: Vec<String>,
    pub(super) parsed_fn_local_uses: Option<FnLocalUsesMap>,
    pub(super) resolved_fn_local_traits: Option<Vec<(String, Option<GlobalDefId>)>>,
    pub(super) resolved_fn_local_items: Option<FxHashMap<String, Vec<GlobalDefId>>>,
    /// Per-query cache for `unwrap_type_alias_with_overlay` (eliminates repeated alias-chain
    /// resolutions on `std`/`external` aliases like `LockResult` or `io::Result` within one query).
    pub(super) unwrap_alias_cache: FxHashMap<GlobalDefId, GlobalDefId>,
    /// Per-query cache for zero-copy FST fallback resolution of unimported concrete ADT names
    /// returned by dependency methods (e.g. `termcolor::Buffer`, `std::sync::RwLockWriteGuard`).
    pub(super) fst_type_fallback_cache: FxHashMap<(u16, String), Option<GlobalDefId>>,
    /// Per-query cache for lightweight auto-trait negative-impl lookups on concrete ADTs.
    pub(super) auto_trait_adt_cache: FxHashMap<(GlobalDefId, u64), Option<bool>>,
    /// Per-query cache for local ADT hidden-impl absence checks `(adt_gid, trait_name_hash) -> bool`.
    pub(super) local_adt_no_hidden_impl_cache: FxHashMap<(GlobalDefId, u64), bool>,
    /// Per-query cache for concrete local-trait completion bound checks `(trait_gid, actual_ty_key)`.
    pub(super) local_trait_bound_cache: FxHashMap<(GlobalDefId, String), BoundResult>,
    /// Per-query cache for `is_shard_file_active_with_overlay` (avoids repeated parent-mod walks
    /// across dirty buffers when scanning dozens of impls in the same crate).
    pub(super) shard_file_active_cache: FxHashMap<(u16, u16), bool>,
    /// Per-query cache for `is_overlay_file_active`.
    pub(super) overlay_file_active_cache: FxHashMap<(u16, u16), bool>,
    /// Lazy per-query set of `hash64_str(name)` for every trait definition AND non-wildcard
    /// renamed import alias in active `DirtyOverlay` files. Eliminates O(defs) scans inside
    /// `is_std_only_trait_key` and `has_other_reachable_non_sysroot_trait`.
    pub(super) overlay_trait_or_alias_hashes: Option<FxHashSet<u64>>,
    /// Per-query memoization for `is_std_only_trait_key(from_crate, trait_key)`.
    pub(super) std_only_trait_key_cache: FxHashMap<(u16, u64), bool>,
    /// Per-query memoization for `has_other_reachable_non_sysroot_trait(from_crate, in_scope_gid)`.
    pub(super) other_non_sysroot_trait_cache: FxHashMap<(u16, GlobalDefId), bool>,
    /// Ephemeral per-query cache of same-crate `macro_rules!` return shapes (`T!` -> `SyntaxKind`,
    /// `assert_eq_printed!` -> `()`), bounded to macros actually invoked in this query.
    pub(super) same_crate_macro_ret_cache: FxHashMap<GlobalDefId, Option<SameCrateMacroShape>>,
    /// Ephemeral per-query cache of parsed workspace `macro_rules!` definitions for expression
    /// macro expansion (`assert_request_eq!`, helper expression macros), dropped after each query.
    pub(super) macro_def_cache: FxHashMap<(GlobalDefId, bool), Option<rsym_mbe::MacroDef>>,
    /// Ephemeral per-query cache of parent-module `thread_local!` / `tokio_thread_local!` static
    /// types (e.g. `use super::CONTEXT;` in `tokio::runtime::context::*`).
    pub(super) parent_tls_cache: FxHashMap<(u16, u32, String), Option<TypeExpr>>,
    /// Per-query cache of `(trait_origin_scope, Vec<(assoc_name, parsed_bounds)>)` for a trait
    /// `GlobalDefId`, avoiding repeated shard opens & child scans in `build_fn_param_env`!
    pub(super) trait_assoc_bounds_cache: FxHashMap<GlobalDefId, TraitAssocBoundsEntry>,
    /// When true (default for F12/Hover/Refs/Calls), check all distinct trait methods in scope
    /// at a deref step to detect `rustc E0034` ambiguities. Disabled for inlay hints & completion
    /// where only the first proved trait return type is needed.
    pub(super) check_trait_ambiguity: bool,
    /// Recursion depth guard & active-alias cycle set for `lower_type_expr_with_param_bounds`
    /// so self-referential / mutually-recursive type aliases can never overflow the stack.
    pub(super) lower_depth: u8,
    pub(super) active_lower_aliases: Vec<GlobalDefId>,
    pub(super) sized_trait: TyDefId,
    /// True iff a genuine `SHARD_KIND_SYSROOT` `core` crate is indexed in this world.
    pub(super) has_sysroot_core: bool,
    /// Set whenever deep alias normalization returns `Certainty::Maybe` (or fails to deeply
    /// normalize) so strict callers (`refs/verify`, `rename`) know the partial type is not `Yes`.
    pub(super) had_uncertain_norm: Cell<bool>,
}

static SOLVER_PANIC_COUNT: AtomicU64 = AtomicU64::new(0);
static SOLVER_ARENA_INVOCATIONS: AtomicU64 = AtomicU64::new(0);

/// Total number of upstream trait-solver panics caught by `Tier2Session`'s unwind guard
/// in the current process (used by regression tests to verify zero recovered panics).
#[inline]
pub fn solver_panic_count() -> u64 {
    SOLVER_PANIC_COUNT.load(Ordering::Relaxed)
}

/// Cumulative count of ephemeral `ra-ap-rustc_next_trait_solver` arena invocations
/// executed in this process (used by `rsym stats` engine telemetry).
#[inline]
pub fn solver_arena_invocations() -> u64 {
    SOLVER_ARENA_INVOCATIONS.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SolverOutcome<T> {
    Done(T),
    #[cfg(not(test))]
    Panicked,
}

impl<'r> Tier2Session<'r> {
    pub(crate) fn new(resolver: &'r Resolver, overlay: Option<&'r DirtyOverlay>) -> Self {
        let mut world = SolverWorld::new();
        let sized_trait = world.add_trait("Sized", vec![], false, Some(SolverTraitLangItem::Sized));
        let mut synth_traits = FxHashMap::default();
        synth_traits.insert("Sized".to_owned(), sized_trait);
        let mworld = resolver.world();
        let has_sysroot_core = mworld.crates().iter().enumerate().any(|(i, c)| {
            c.shard_kind == SHARD_KIND_SYSROOT && mworld.crate_name(i as u16) == "core"
        });

        Self {
            resolver,
            overlay,
            world,
            adt_map: FxHashMap::default(),
            adt_rev: FxHashMap::default(),
            materialized_dyn_adts: FxHashSet::default(),
            opaque_rev: FxHashMap::default(),
            adt_defaults: FxHashMap::default(),
            trait_map: FxHashMap::default(),
            trait_rev: FxHashMap::default(),
            assoc_map: FxHashMap::default(),
            synth_adts: FxHashMap::default(),
            synth_traits,
            loaded_trait_heads: FxHashSet::default(),
            trait_dep_traits: FxHashMap::default(),
            loaded_impl_defs: FxHashSet::default(),
            method_traits_cache: FxHashMap::default(),
            super_traits_cache: FxHashMap::default(),
            lang_traits_cache: FxHashMap::default(),
            path_resolve_cache: FxHashMap::default(),
            deref_chain_cache: FxHashMap::default(),
            concrete_trait_goal_cache: FxHashMap::default(),
            pending_fn_local_uses: Vec::new(),
            parsed_fn_local_uses: None,
            resolved_fn_local_traits: None,
            resolved_fn_local_items: None,
            unwrap_alias_cache: FxHashMap::default(),
            fst_type_fallback_cache: FxHashMap::default(),
            auto_trait_adt_cache: FxHashMap::default(),
            local_adt_no_hidden_impl_cache: FxHashMap::default(),
            local_trait_bound_cache: FxHashMap::default(),
            shard_file_active_cache: FxHashMap::default(),
            overlay_file_active_cache: FxHashMap::default(),
            overlay_trait_or_alias_hashes: None,
            std_only_trait_key_cache: FxHashMap::default(),
            other_non_sysroot_trait_cache: FxHashMap::default(),
            same_crate_macro_ret_cache: FxHashMap::default(),
            macro_def_cache: FxHashMap::default(),
            parent_tls_cache: FxHashMap::default(),
            trait_assoc_bounds_cache: FxHashMap::default(),
            check_trait_ambiguity: true,
            lower_depth: 0,
            active_lower_aliases: Vec::new(),
            sized_trait,
            has_sysroot_core,
            had_uncertain_norm: Cell::new(false),
        }
    }

    #[inline]
    pub(crate) fn had_uncertain_norm(&self) -> bool {
        self.had_uncertain_norm.get()
    }

    #[inline]
    pub(crate) fn set_uncertain_norm(&self, val: bool) {
        self.had_uncertain_norm.set(val);
    }

    /// Execute an ephemeral solver query inside a fresh `QueryArena`.
    /// In non-unit-test builds, unwinds from upstream solver panics are caught (and counted via
    /// `solver_panic_count()`) so a single exotic item never crashes the CLI or LSP daemon;
    /// in `#[cfg(test)]` panics propagate directly.
    pub(super) fn run_in_arena<T>(
        &self,
        f: impl FnOnce(rsym_ty::ArenaInterner<'_>) -> T,
    ) -> SolverOutcome<T> {
        SOLVER_ARENA_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
        let arena = QueryArena::new();
        #[cfg(test)]
        let outcome = SolverOutcome::Done(arena.enter(&self.world, f));
        #[cfg(not(test))]
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            arena.enter(&self.world, f)
        })) {
            Ok(v) => SolverOutcome::Done(v),
            Err(_) => {
                SOLVER_PANIC_COUNT.fetch_add(1, Ordering::Relaxed);
                SolverOutcome::Panicked
            }
        };
        drop(arena);
        outcome
    }

    /// Per-request cached wrapper around `Resolver::unwrap_type_alias_with_overlay` with an O(1)
    /// fast-return for non-`TypeAlias` defs (avoids allocating `ResolveState` on concrete ADTs).
    #[inline]
    pub(super) fn unwrap_type_alias_cached(&mut self, def_id: GlobalDefId) -> GlobalDefId {
        if let Some(&cached) = self.unwrap_alias_cache.get(&def_id) {
            return cached;
        }
        let out = if self.resolver.def_kind(def_id, self.overlay) != Some(DefKind::TypeAlias) {
            def_id
        } else {
            self.resolver
                .unwrap_type_alias_with_overlay(def_id, 0, self.overlay)
        };
        self.unwrap_alias_cache.insert(def_id, out);
        out
    }

    /// Request-scoped memoized check whether a shard file `(crate_id, file_id)` remains active
    /// under any dirty parent-module buffers in `overlay` (O(1) when overlay is absent or cached).
    #[inline]
    pub(super) fn is_shard_file_active(&mut self, crate_id: u16, file_id: u16) -> bool {
        let Some(ov) = self.overlay else {
            return true;
        };
        if ov.is_empty() {
            return true;
        }
        if let Some(&cached) = self.shard_file_active_cache.get(&(crate_id, file_id)) {
            return cached;
        }
        let active =
            self.resolver
                .is_shard_file_active_with_overlay(crate_id, file_id, self.overlay);
        self.shard_file_active_cache
            .insert((crate_id, file_id), active);
        active
    }

    /// Request-scoped memoized check whether an unsaved `OverlayFile` is cfg-active.
    #[inline]
    pub(super) fn is_overlay_file_active(&mut self, of: &crate::overlay::OverlayFile) -> bool {
        let key = (of.crate_id, of.file_id);
        if let Some(&cached) = self.overlay_file_active_cache.get(&key) {
            return cached;
        }
        let active = self.resolver.is_overlay_file_active(of, self.overlay);
        self.overlay_file_active_cache.insert(key, active);
        active
    }

    /// Read-only helper for `rsym stats`: whether sysroot `core` is indexed in this world.
    #[inline]
    pub(crate) fn has_sysroot_core(&self) -> bool {
        self.has_sysroot_core
    }

    /// Read-only helper for `rsym stats`: resolve a `TypeExpr` to its target ADT/type `GlobalDefId`
    /// using the exact same cached lookup + bounded FST fallback used by `probe_method`.
    pub(crate) fn resolve_type_for_stats(
        &mut self,
        scope: super::ModScope<'_>,
        ty: &TypeExpr,
    ) -> Option<GlobalDefId> {
        self.resolve_type_cached(
            scope.crate_id,
            scope.from_mod,
            scope.inline_path,
            scope.enclosing_item,
            ty,
        )
        .map(|(_, unwrapped)| unwrapped)
        .or_else(|| self.resolve_type_fallback_fst(scope.crate_id, ty))
    }

    /// Read-only helper for `rsym stats`: return `true` iff `adt_gid` has at least one indexed
    /// `#[derive(Trait)]` record for a non-builtin (proc-macro) derive trait.
    pub(crate) fn adt_has_non_builtin_derive(&self, adt_gid: GlobalDefId, head: &str) -> bool {
        if head.is_empty() {
            return false;
        }
        let world = self.resolver.world();
        let Some(sh) = self.resolver.cache().get_shard(adt_gid.crate_id) else {
            return false;
        };
        let view = sh.view();
        let builtin_keys: [u64; 9] = [
            hash64_str("Debug"),
            hash64_str("Clone"),
            hash64_str("Copy"),
            hash64_str("PartialEq"),
            hash64_str("Eq"),
            hash64_str("PartialOrd"),
            hash64_str("Ord"),
            hash64_str("Hash"),
            hash64_str("Default"),
        ];
        for fp in self_ty_fps_for_head(head).into_iter().flatten() {
            for r in world.impls_for_self_ty(fp) {
                if r.trait_key == 0 || r.crate_idx() != adt_gid.crate_id {
                    continue;
                }
                if r.local_def_id() != adt_gid.local_def {
                    continue;
                }
                if !world.is_cfg_active(r.crate_idx(), r.cfg_id()) {
                    continue;
                }
                // Derived trait records point directly to the ADT (`Struct`/`Enum`/`Union`), not `DefKind::Impl`.
                let is_adt_rec = view
                    .defs()
                    .get(r.local_def_id() as usize)
                    .is_some_and(|d| unpack_kind(d.kind_flags) != DefKind::Impl);
                if is_adt_rec && !builtin_keys.contains(&r.trait_key) {
                    return true;
                }
            }
        }
        false
    }

    /// Read-only helper for `rsym stats`: return `true` iff `ty`'s head type has an active
    /// `impl Deref for Head` record in `world.ridx`.
    pub(crate) fn ty_has_deref_impl_in_world(&self, ty: &TypeExpr) -> bool {
        let Some(head) = ty.head_name() else {
            return false;
        };
        if head.is_empty() {
            return false;
        }
        let deref_key = hash64_str("Deref");
        let world = self.resolver.world();
        self_ty_fps_for_head(head).into_iter().flatten().any(|fp| {
            world
                .impls_for_self_ty(fp)
                .iter()
                .any(|r| r.trait_key == deref_key && world.is_cfg_active(r.crate_idx(), r.cfg_id()))
        })
    }

    /// Per-query cache of same-crate `macro_rules!` return shapes (`T!` -> `SyntaxKind`,
    /// `assert_eq_printed!` -> `()`), reading the real `macro_rules!` source span at most once.
    pub(super) fn same_crate_macro_shape(
        &mut self,
        macro_gid: GlobalDefId,
    ) -> Option<SameCrateMacroShape> {
        if let Some(cached) = self.same_crate_macro_ret_cache.get(&macro_gid) {
            return cached.clone();
        }
        let shape = (|| {
            if crate::overlay::is_overlay_def(macro_gid.local_def) {
                return None;
            }
            let sh = self.resolver.cache().get_shard(macro_gid.crate_id)?;
            let view = sh.view();
            let rec = view.defs().get(macro_gid.local_def as usize)?;
            let fp = std::path::Path::new(view.file_path(rec.file_id));
            let text = std::fs::read_to_string(fp).ok()?;
            let start = rec.span_start as usize;
            let end = start.saturating_add(rec.span_len as usize).min(text.len());
            let slice = text.get(start..end)?;
            let owner_mod = Resolver::def_owner_mod_fast(&view, macro_gid.local_def);
            classify_macro_rules_shape(slice, macro_gid.crate_id, owner_mod)
        })();
        self.same_crate_macro_ret_cache
            .insert(macro_gid, shape.clone());
        shape
    }

    /// Ephemeral per-query cache of a parsed workspace `macro_rules!` definition (`<= 16 KiB`)
    /// for bounded expression-macro expansion in Tier 2.
    pub(super) fn macro_rules_def(
        &mut self,
        macro_gid: GlobalDefId,
        same_crate: bool,
    ) -> Option<rsym_mbe::MacroDef> {
        let key = (macro_gid, same_crate);
        if let Some(cached) = self.macro_def_cache.get(&key) {
            return cached.clone();
        }
        let parsed = (|| {
            let world = self.resolver.world();
            let crate_path = if same_crate {
                "crate".to_owned()
            } else {
                world.crate_name(macro_gid.crate_id).to_owned()
            };
            if crate::overlay::is_overlay_def(macro_gid.local_def) {
                let ov = self.overlay?;
                let (of, odef) = ov.get_def(macro_gid)?;
                if odef.span_len == 0 || odef.span_len > 16_384 || odef.name.is_empty() {
                    return None;
                }
                let (_, src) = of.source_for_def(odef);
                let start = odef.span_start as usize;
                let end = start.saturating_add(odef.span_len as usize).min(src.len());
                let slice = src.get(start..end)?;
                return rsym_mbe::MacroDef::parse(
                    odef.name.clone(),
                    slice,
                    crate_path,
                    !same_crate,
                );
            }
            let ce = world.crates().get(macro_gid.crate_id as usize)?;
            // Only expand workspace `macro_rules!` expressions on demand (keeps external/sysroot
            // files untouched and fast).
            if ce.shard_kind != rsym_store::SHARD_KIND_WORKSPACE {
                return None;
            }
            let sh = self.resolver.cache().get_shard(macro_gid.crate_id)?;
            let view = sh.view();
            let rec = view.defs().get(macro_gid.local_def as usize)?;
            if rec.span_len == 0 || rec.span_len > 16_384 {
                return None;
            }
            let name = view.def_name(rec).to_owned();
            if name.is_empty() {
                return None;
            }
            let fp = std::path::Path::new(view.file_path(rec.file_id));
            let text = std::fs::read_to_string(fp).ok()?;
            let start = rec.span_start as usize;
            let end = start.saturating_add(rec.span_len as usize).min(text.len());
            let slice = text.get(start..end)?;
            rsym_mbe::MacroDef::parse(name, slice, crate_path, !same_crate)
        })();
        self.macro_def_cache.insert(key, parsed.clone());
        parsed
    }

    /// Look up `static NAME: TY = ...` inside a parent module's `thread_local!` /
    /// `tokio_thread_local!` block (e.g. `use super::CONTEXT;` in `tokio::runtime::context::*`),
    /// synthesizing `std::thread::LocalKey<TY>` cached per `(crate_id, from_mod, name)`.
    pub(super) fn resolve_parent_module_thread_local(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        name: &str,
    ) -> Option<TypeExpr> {
        if !name.bytes().next().is_some_and(|b| b.is_ascii_uppercase()) {
            return None;
        }
        let key = (from_crate, from_mod, name.to_owned());
        if let Some(cached) = self.parent_tls_cache.get(&key) {
            return cached.clone();
        }
        let result = (|| {
            let sh = self.resolver.cache().get_shard(from_crate)?;
            let view = sh.view();
            let cur_file_id = view
                .files()
                .iter()
                .enumerate()
                .find(|(_, f)| f.parent_mod_def == from_mod)
                .map(|(i, _)| i as u16)
                .or_else(|| view.defs().get(from_mod as usize).map(|r| r.file_id))?;
            let cur_path = std::path::Path::new(view.file_path(cur_file_id));
            let parent_dir = cur_path.parent()?;
            let parent_stem = parent_dir.file_name()?.to_str()?;
            let mut candidates = Vec::new();
            if let Some(gp) = parent_dir.parent() {
                candidates.push(gp.join(format!("{parent_stem}.rs")));
            }
            candidates.push(parent_dir.join("mod.rs"));
            let needle = format!("static {name}:");
            for cand in candidates {
                let Ok(text) = std::fs::read_to_string(&cand) else {
                    continue;
                };
                if !text.contains("thread_local!") {
                    continue;
                }
                let Some(pos) = text.find(&needle) else {
                    continue;
                };
                let after = &text[pos + needle.len()..];
                let Some(eq) = after.find('=') else {
                    continue;
                };
                let ty_str = after[..eq].trim();
                let Some(mut inner) = crate::sig::parse_type_expr(ty_str) else {
                    continue;
                };
                let cand_str = cand.to_string_lossy();
                if let Some((_, f)) = view
                    .files()
                    .iter()
                    .enumerate()
                    .find(|(i, _)| view.file_path(*i as u16) == cand_str.as_ref())
                {
                    inner.origin = Some((from_crate, f.parent_mod_def));
                }
                let mut lk = TypeExpr::from_path(
                    vec!["std".to_owned(), "thread".to_owned(), "LocalKey".to_owned()],
                    false,
                );
                lk.args = vec![inner];
                return Some(lk);
            }
            None
        })();
        self.parent_tls_cache.insert(key, result.clone());
        result
    }

    /// Lazily resolve paths whose leading segment was imported via a function-local `use ...;`
    /// statement (e.g. `use std::sync::atomic::{AtomicBool, Ordering};` followed by
    /// `AtomicBool::new(false)` or `Ordering::SeqCst`). Zero work when `pending_fn_local_uses`
    /// is empty!
    pub(super) fn resolve_fn_local_path(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        segments: &[&str],
    ) -> Vec<GlobalDefId> {
        if self.pending_fn_local_uses.is_empty() || segments.is_empty() {
            return Vec::new();
        }
        if self.parsed_fn_local_uses.is_none() {
            let mut active_map: FxHashMap<String, Vec<(Vec<String>, bool)>> = FxHashMap::default();
            let mut not_test_fallback: FxHashMap<String, Vec<(Vec<String>, bool)>> =
                FxHashMap::default();
            for text in &self.pending_fn_local_uses {
                let is_active = if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(text)
                {
                    if self.resolver.is_overlay_cfg_active(from_crate, &cfg_expr) {
                        true
                    } else if cfg_expr.trim() == "not(test)" {
                        for imp in crate::overlay::parse_use_statement_text(text, false) {
                            if imp.is_glob || imp.path.is_empty() || imp.alias == "_" {
                                continue;
                            }
                            if let Some(local_name) = imp.local_name() {
                                not_test_fallback
                                    .entry(local_name.to_owned())
                                    .or_default()
                                    .push((imp.path, imp.is_global));
                            }
                        }
                        continue;
                    } else {
                        false
                    }
                } else {
                    true
                };
                if !is_active {
                    continue;
                }
                for imp in crate::overlay::parse_use_statement_text(text, false) {
                    if imp.path.is_empty() || imp.alias == "_" {
                        continue;
                    }
                    if imp.is_glob {
                        active_map
                            .entry("*".to_owned())
                            .or_default()
                            .push((imp.path, imp.is_global));
                        continue;
                    }
                    let Some(local_name) = imp.local_name() else {
                        continue;
                    };
                    active_map
                        .entry(local_name.to_owned())
                        .or_default()
                        .push((imp.path, imp.is_global));
                }
            }
            // Append `#[cfg(not(test))]` import aliases AFTER any active `#[cfg(test)]` sibling
            // so real test mocks always win while unexpanded proc-macro mocks (`mockall::mock!`)
            // fall back cleanly to the production `#[cfg(not(test))]` alias (e.g. `StdFile -> std::fs::File`).
            for (k, v) in not_test_fallback {
                active_map.entry(k).or_default().extend(v);
            }
            self.parsed_fn_local_uses = Some(active_map);
        }
        let exact_targets = self
            .parsed_fn_local_uses
            .as_ref()
            .and_then(|m| m.get(segments[0]))
            .cloned();
        let glob_targets = self
            .parsed_fn_local_uses
            .as_ref()
            .and_then(|m| m.get("*"))
            .cloned();
        if exact_targets.is_none() && glob_targets.is_none() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(targets) = exact_targets {
            for (base_path, is_global) in targets {
                let mut full: Vec<&str> = base_path.iter().map(String::as_str).collect();
                full.extend_from_slice(&segments[1..]);
                let defs = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    from_crate,
                    from_mod,
                    inline_path,
                    None,
                    &full,
                    is_global,
                );
                for d in defs {
                    if !out.contains(&d) {
                        out.push(d);
                    }
                }
            }
        }
        if out.is_empty()
            && let Some(globs) = glob_targets
        {
            for (base_path, is_global) in globs {
                let mut full: Vec<&str> = base_path.iter().map(String::as_str).collect();
                full.extend_from_slice(segments);
                let defs = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    from_crate,
                    from_mod,
                    inline_path,
                    None,
                    &full,
                    is_global,
                );
                for d in defs {
                    if !out.contains(&d) {
                        out.push(d);
                    }
                }
            }
        }
        out
    }

    /// Lazily resolve single-segment items imported via function-local `use ...;` statements
    /// (e.g. `use std::fs::Metadata;` inside a function body). Zero work when `pending_fn_local_uses`
    /// is empty!
    pub(super) fn resolve_fn_local_item(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        name: &str,
    ) -> Vec<GlobalDefId> {
        if self.pending_fn_local_uses.is_empty() {
            return Vec::new();
        }
        if let Some(cached) = self
            .resolved_fn_local_items
            .as_ref()
            .and_then(|m| m.get(name))
        {
            return cached.clone();
        }
        let defs = self.resolve_fn_local_path(from_crate, from_mod, inline_path, &[name]);
        self.resolved_fn_local_items
            .get_or_insert_with(FxHashMap::default)
            .insert(name.to_owned(), defs.clone());
        defs
    }

    /// Bounded zero-copy FST fallback for concrete single-segment type names returned by
    /// dependency methods without being directly imported into the caller's module (e.g.
    /// `termcolor::Buffer`, `std::sync::RwLockWriteGuard`, `regex_automata::util::pool::PoolGuard`).
    /// Only succeeds when a unique reachable type definition exists in the highest-priority crate tier.
    pub(super) fn resolve_type_fallback_fst(
        &mut self,
        from_crate: u16,
        ty: &TypeExpr,
    ) -> Option<GlobalDefId> {
        if ty.path.is_empty() {
            return None;
        }
        let head = ty.path.last()?.as_str();
        if head.is_empty()
            || head == "_"
            || head == "Self"
            || head == "(tuple)"
            || head == "slice"
            || head == "(closure)"
            || head == "(async closure)"
            || head == "(fn)"
            || primitive_world_ty(head).is_some()
            || (ty.path.len() == 1
                && !ty.is_global
                && head.len() == 1
                && head.as_bytes()[0].is_ascii_uppercase())
        {
            return None;
        }
        // Multi-segment crate-qualified FST fallback (e.g. `mio::net::TcpListener`,
        // `mio::unix::pipe::Sender`, `std::io::ErrorKind`, `io::ErrorKind`) when a re-export
        // lives behind an unexpanded `cfg_net!`-style macro!
        if ty.path.len() >= 2 {
            let first = ty.path[0].as_str();
            let world = self.resolver.world();
            let target_crate_filter: Option<&str> = if first == "crate" {
                Some(world.crate_name(from_crate))
            } else if matches!(first, "std" | "core" | "alloc" | "io") {
                Some("__sysroot__")
            } else if (0..world.crates().len()).any(|ci| {
                let c = ci as u16;
                world.crate_name(c) == first
                    && (c == from_crate || world.crate_reaches(c, from_crate))
            }) {
                Some(first)
            } else {
                None
            };
            let target_crate_filter = target_crate_filter?;
            let cache_k = (from_crate, format!("{target_crate_filter}::{head}"));
            if let Some(&cached) = self.fst_type_fallback_cache.get(&cache_k) {
                return cached;
            }
            let mut cands: Vec<GlobalDefId> = Vec::new();
            for (cid, ldef, kind) in world.lookup_exact_symbol(head) {
                if !matches!(
                    kind,
                    DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::TypeAlias
                ) {
                    continue;
                }
                let cname = world.crate_name(cid);
                let crate_ok = if target_crate_filter == "__sysroot__" {
                    matches!(cname, "core" | "alloc" | "std")
                } else {
                    cname == target_crate_filter
                };
                if !crate_ok {
                    continue;
                }
                if !self.is_shard_def_visible_active(cid, ldef, from_crate, false) {
                    continue;
                }
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if !cands.contains(&gid) {
                    cands.push(gid);
                }
            }
            let chosen = if cands.len() == 1 {
                Some(cands[0])
            } else if cands.len() > 1 {
                // Disambiguate using intermediate path segments (`mio::net::TcpListener` -> file path contains `net/`).
                let mid_segs: Vec<&str> = ty.path[..ty.path.len() - 1]
                    .iter()
                    .map(String::as_str)
                    .filter(|s| {
                        !matches!(*s, "crate" | "super" | "self" | "std" | "core" | "alloc")
                    })
                    .collect();
                let filtered: Vec<GlobalDefId> = cands
                    .iter()
                    .copied()
                    .filter(|g| {
                        self.resolver
                            .cache()
                            .get_shard(g.crate_id)
                            .and_then(|sh| {
                                let v = sh.view();
                                let r = v.defs().get(g.local_def as usize)?;
                                let fp = v.file_path(r.file_id);
                                Some(
                                    !fp.contains("/sys/")
                                        && !fp.contains("\\sys\\")
                                        && mid_segs.iter().all(|seg| fp.contains(seg)),
                                )
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                if filtered.len() == 1 {
                    Some(filtered[0])
                } else {
                    None
                }
            } else {
                None
            };
            self.fst_type_fallback_cache.insert(cache_k, chosen);
            return chosen;
        }
        if ty.is_global {
            return None;
        }
        // Cache lookup (encode explicit type-arg arity when present so same-crate same-name
        // types with distinct arities, e.g. `h1::Conn<I, B, T>` vs `h2::Conn<T, B>`, disambiguate).
        let key = if ty.args.is_empty() {
            (from_crate, head.to_owned())
        } else {
            (from_crate, format!("{head}/{}", ty.args.len()))
        };
        if let Some(&cached) = self.fst_type_fallback_cache.get(&key) {
            return cached;
        }

        let world = self.resolver.world();
        // Priority tiers: 0 = same crate, 1 = direct/reachable workspace or external crate, 2 = sysroot.
        let mut best_tier: u8 = u8::MAX;
        let mut best_defs: Vec<GlobalDefId> = Vec::new();
        // 1. Live `DirtyOverlay` defs first (so edited files supply their live overlay `GlobalDefId`,
        //    matching overlay `impl` records in `rustc_next_trait_solver`!).
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                let cid = of.crate_id;
                let tier = if cid == from_crate {
                    0
                } else if matches!(
                    world.crate_name(cid),
                    "core" | "alloc" | "std" | "proc_macro"
                ) {
                    2
                } else {
                    1
                };
                if tier > best_tier {
                    continue;
                }
                if cid != from_crate && !world.crate_reaches(cid, from_crate) {
                    continue;
                }
                for od in &of.defs {
                    if !matches!(
                        od.kind,
                        DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::TypeAlias
                    ) {
                        continue;
                    }
                    if crate::sig::strip_raw_ident(&od.name) != head {
                        continue;
                    }
                    if cid != from_crate && od.vis != rsym_store::Visibility::Pub {
                        continue;
                    }
                    if !self.resolver.is_overlay_def_cfg_active(of, od) {
                        continue;
                    }
                    if tier < best_tier {
                        best_tier = tier;
                        best_defs.clear();
                    }
                    if tier == best_tier {
                        let gid = of.global_def_id(od.idx);
                        if !best_defs.contains(&gid) {
                            best_defs.push(gid);
                        }
                    }
                }
            }
        }
        // 2. Indexed `world.ridx` defs, skipping files shadowed by `DirtyOverlay`.
        for (cid, ldef, kind) in world.lookup_exact_symbol(head) {
            if !matches!(
                kind,
                DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::TypeAlias
            ) {
                continue;
            }
            let tier = if cid == from_crate {
                0
            } else if matches!(
                world.crate_name(cid),
                "core" | "alloc" | "std" | "proc_macro"
            ) {
                2
            } else {
                1
            };
            if tier > best_tier {
                continue;
            }
            if !self.is_shard_def_visible_active(cid, ldef, from_crate, true) {
                continue;
            }
            if tier < best_tier {
                best_tier = tier;
                best_defs.clear();
            }
            if tier == best_tier {
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if !best_defs.contains(&gid) {
                    best_defs.push(gid);
                }
            }
        }
        let chosen = if best_defs.len() == 1 {
            Some(best_defs[0])
        } else if best_defs.len() > 1 && !ty.args.is_empty() {
            // Disambiguate same-crate / same-tier ADTs by generic parameter count
            // (e.g. `hyper::proto::h1::Conn<I, B, T>` vs `hyper::proto::h2::client::Conn<T, B>`).
            let arity_matched: Vec<GlobalDefId> = best_defs
                .iter()
                .copied()
                .filter(|&g| {
                    self.resolver.def_info(g, self.overlay).is_some_and(|info| {
                        let (pg, _) =
                            crate::sig::parse_adt_generics_and_tuple_fields(&info.signature);
                        let min_req = pg
                            .type_params
                            .iter()
                            .filter(|p| p.default.is_none())
                            .count();
                        ty.args.len() >= min_req && ty.args.len() <= pg.type_params.len()
                    })
                })
                .collect();
            if arity_matched.len() == 1 {
                Some(arity_matched[0])
            } else {
                None
            }
        } else if best_defs.len() > 1 && best_tier == 2 {
            // In sysroot stdlib, prefer the primary `std`/`alloc`/`core` definition when duplicates
            // exist (e.g. `std::sync::RwLock` vs internal `std::sys::sync::rwlock::RwLock`).
            let non_sys: Vec<GlobalDefId> = best_defs
                .iter()
                .copied()
                .filter(|g| {
                    self.resolver
                        .cache()
                        .get_shard(g.crate_id)
                        .and_then(|sh| {
                            let v = sh.view();
                            let r = v.defs().get(g.local_def as usize)?;
                            let fp = v.file_path(r.file_id);
                            Some(!fp.contains("/sys/") && !fp.contains("\\sys\\"))
                        })
                        .unwrap_or(true)
                })
                .collect();
            if non_sys.len() == 1 {
                Some(non_sys[0])
            } else {
                None
            }
        } else {
            None
        };
        self.fst_type_fallback_cache.insert(key, chosen);
        chosen
    }

    /// Expand a `DefKind::TypeAlias` `TypeExpr` (e.g. `LockResult<RwLockWriteGuard<'_, T>>` ->
    /// `Result<RwLockWriteGuard<'_, T>, PoisonError<...>>`, `io::Result<Metadata>` ->
    /// `Result<Metadata, Error>`) in the given scope, preserving outer `&` / `&mut` reference flags.
    pub(super) fn expand_type_alias_in_scope(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        ty: TypeExpr,
    ) -> TypeExpr {
        self.expand_type_alias_inner(from_crate, from_mod, inline_path, ty, true)
    }

    /// Same as `expand_type_alias_in_scope`, without cross-crate FST fallback (used on the hot
    /// call-return path where `(from_crate, from_mod)` is already the callee's own defining scope,
    /// avoiding wasteful FST scans on unresolvable generic parameters or non-alias types).
    pub(super) fn expand_type_alias_in_origin(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        ty: TypeExpr,
    ) -> TypeExpr {
        // Fast O(1) negative check: if `head` exists in `world.ridx` with ZERO `DefKind::TypeAlias`
        // defs (and zero overlay aliases), `ty` is a concrete struct/enum/primitive and does NOT
        // need path resolution or `CrateModTree` lookup on the speculative call-return path.
        // IMPORTANT: When `exact_syms` is EMPTY, `head` may be an import alias (`use crate::error::Result as ClapResult;`)
        // pointing to a `DefKind::TypeAlias` under another name, so we MUST NOT skip expansion!
        if let Some(head) = ty.head_name()
            && !is_non_alias_builtin_head(head)
        {
            let world = self.resolver.world();
            let exact_syms = world.lookup_exact_symbol(head);
            let has_world_alias = exact_syms.iter().any(|&(_, _, k)| k == DefKind::TypeAlias);
            if !exact_syms.is_empty() && !has_world_alias {
                let has_ov_alias = self.overlay.is_some_and(|ov| {
                    ov.all_files().any(|of| {
                        of.defs.iter().any(|d| {
                            d.kind == DefKind::TypeAlias && strip_raw_ident(&d.name) == head
                        })
                    })
                });
                if !has_ov_alias {
                    return ty;
                }
            }
        }
        self.expand_type_alias_inner(from_crate, from_mod, inline_path, ty, false)
    }

    pub(super) fn expand_type_alias_inner(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        ty: TypeExpr,
        allow_fst_fallback: bool,
    ) -> TypeExpr {
        if ty.path.is_empty()
            || ty.is_tuple()
            || ty.is_slice()
            || ty.is_closure()
            || ty.is_fn_ptr()
            || (!ty.is_global
                && ty.path.len() == 1
                && is_non_alias_builtin_head(&ty.path[0])
                && !self.has_primitive_shadow_candidate(&ty.path[0]))
        {
            return ty;
        }
        let unref = super::helpers::unref_ty(&ty);
        let raw_opt = self
            .resolve_type_cached(from_crate, from_mod, inline_path, None, &unref)
            .map(|(raw, _)| raw)
            .or_else(|| {
                allow_fst_fallback
                    .then(|| self.resolve_type_fallback_fst(from_crate, &unref))
                    .flatten()
            });
        let Some(raw) = raw_opt else {
            return ty;
        };
        if self.resolver.def_kind(raw, self.overlay) != Some(DefKind::TypeAlias) {
            return ty;
        }
        // Preserve public type aliases that rename a distinct underlying type AND carry their
        // own inherent `impl AliasName { ... }` in the same defining file (e.g. Rust 1.99+
        // `pub type AtomicBool = Atomic<bool>; impl AtomicBool { fn new/load/store }`), while
        // still expanding same-named result aliases like `core::io::Result<T> = result::Result<T, Error>`!
        if !crate::overlay::is_overlay_def(raw.local_def)
            && let Some(info) = self.resolver.def_info(raw, self.overlay)
        {
            let alias_name = strip_raw_ident(&info.name);
            let target_differs = parse_type_alias_target(&info.signature)
                .and_then(|t| t.head_name().map(str::to_owned))
                .is_some_and(|th| th != alias_name);
            if target_differs
                && !alias_name.is_empty()
                && let Some(sh) = self.resolver.cache().get_shard(raw.crate_id)
            {
                let view = sh.view();
                if let Some(raw_rec) = view.defs().get(raw.local_def as usize) {
                    let raw_file = raw_rec.file_id;
                    if self
                        .resolver
                        .world()
                        .impls_for_self_ty(rsym_store::hash64_str(alias_name))
                        .iter()
                        .any(|r| {
                            r.trait_key == 0
                                && r.crate_idx() == raw.crate_id
                                && self
                                    .resolver
                                    .world()
                                    .is_cfg_active(raw.crate_id, r.cfg_id())
                                && view
                                    .defs()
                                    .get(r.local_def_id() as usize)
                                    .is_some_and(|ir| ir.file_id == raw_file)
                        })
                    {
                        return ty;
                    }
                }
            }
        }
        let (_, mut expanded, _) = self.expand_type_alias_for_step(raw, unref);
        expanded.prepend_wrappers_from(&ty);
        expanded
    }

    /// Per-request cached path lookup (positive + negative results; zero global resident memory).
    pub(super) fn resolve_path_cached(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        segments: &[&str],
        is_global: bool,
    ) -> Vec<GlobalDefId> {
        let mut defs = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            segments,
            is_global,
        );
        if defs.is_empty()
            && !is_global
            && !segments.is_empty()
            && !self.pending_fn_local_uses.is_empty()
        {
            defs = self.resolve_fn_local_path(from_crate, from_mod, inline_path, segments);
        }
        defs
    }

    /// Per-request cached `TypeExpr` lookup returning `Option<(raw_def, unwrapped_def)>`.
    /// When `ty.origin` carries the defining `(crate_id, owner_mod)` from a cross-module/cross-crate
    /// return type or alias expansion, resolves lazily in that origin scope first (zero cost for
    /// types never probed!). Zero heap allocations on cache hit.
    pub(super) fn resolve_type_cached(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
    ) -> Option<(GlobalDefId, GlobalDefId)> {
        if ty.path.is_empty()
            || ty.is_tuple()
            || ty.is_slice()
            || ty.is_closure()
            || ty.is_fn_ptr()
            || (!ty.is_global
                && ty.path.len() == 1
                && is_non_alias_builtin_head(&ty.path[0])
                && !self.has_primitive_shadow_candidate(&ty.path[0]))
        {
            return None;
        }
        if let Some((orig_crate, raw_orig_mod)) = ty.origin {
            let (orig_crate, orig_mod, orig_inline) =
                Resolver::decode_origin_scope(orig_crate, raw_orig_mod, self.overlay);
            if ((orig_crate, orig_mod) != (from_crate, from_mod) || orig_inline != inline_path)
                && let Some(pair) =
                    self.resolve_type_in_scope(orig_crate, orig_mod, orig_inline, None, ty, false)
            {
                return Some(pair);
            }
        }
        self.resolve_type_in_scope(from_crate, from_mod, inline_path, enclosing_item, ty, true)
    }

    pub(super) fn resolve_type_in_scope(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
        allow_fn_local: bool,
    ) -> Option<(GlobalDefId, GlobalDefId)> {
        let h = hash_path_resolve_key(
            from_crate,
            from_mod,
            enclosing_item,
            ty.is_global,
            inline_path,
            &ty.path,
        );
        if let Some(bucket) = self.path_resolve_cache.get_mut(&h)
            && let Some(e) = bucket.iter_mut().find(|e| {
                entry_matches(
                    e,
                    from_crate,
                    from_mod,
                    enclosing_item,
                    ty.is_global,
                    inline_path,
                    &ty.path,
                )
            })
        {
            let raw_opt = e.defs.iter().copied().find(|&d| {
                self.resolver.def_kind(d, self.overlay).is_some_and(|k| {
                    matches!(
                        k,
                        DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::TypeAlias
                            | DefKind::Trait
                            | DefKind::Variant
                    )
                })
            });
            if let Some(raw) = raw_opt {
                let unwrapped = match e.unwrapped_first {
                    Some(Some(u)) => u,
                    _ => {
                        let u = self
                            .resolver
                            .unwrap_type_alias_with_overlay(raw, 0, self.overlay);
                        e.unwrapped_first = Some(Some(u));
                        u
                    }
                };
                return Some((raw, unwrapped));
            }
            // If cached module-level lookup was empty, STILL check active fn-local / file-cfg
            // `use ... as Alias;` statements without poisoning the module-level cache!
            if allow_fn_local
                && !ty.is_global
                && !ty.path.is_empty()
                && !self.pending_fn_local_uses.is_empty()
            {
                let segs: Vec<&str> = ty.path.iter().map(String::as_str).collect();
                let fn_defs = if ty.path.len() == 1 {
                    self.resolve_fn_local_item(from_crate, from_mod, inline_path, &ty.path[0])
                } else {
                    self.resolve_fn_local_path(from_crate, from_mod, inline_path, &segs)
                };
                return fn_defs
                    .iter()
                    .copied()
                    .find(|&d| {
                        self.resolver.def_kind(d, self.overlay).is_some_and(|k| {
                            matches!(
                                k,
                                DefKind::Struct
                                    | DefKind::Enum
                                    | DefKind::Union
                                    | DefKind::TypeAlias
                                    | DefKind::Trait
                                    | DefKind::Variant
                            )
                        })
                    })
                    .map(|raw| {
                        let u = self.unwrap_type_alias_cached(raw);
                        (raw, u)
                    });
            }
            return None;
        }
        let segs: Vec<&str> = ty.path.iter().map(String::as_str).collect();
        let mut defs = if enclosing_item.is_none()
            && inline_path.is_empty()
            && matches!(
                self.resolver.world().crate_name(from_crate),
                "core" | "alloc" | "std"
            ) {
            let direct = if !ty.is_global && segs.len() == 1 {
                self.resolver.lookup_direct_type_in_mod_fast(
                    from_crate,
                    from_mod,
                    segs[0],
                    self.overlay,
                )
            } else {
                None
            };
            direct
                .or_else(|| {
                    self.resolver
                        .lookup_sysroot_type_in_origin_fast(from_crate, &segs)
                })
                .unwrap_or_else(|| {
                    self.resolver.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &segs,
                        ty.is_global,
                        0,
                        self.overlay,
                    )
                })
        } else {
            self.resolver.resolve_path_with_overlay(
                from_crate,
                from_mod,
                inline_path,
                enclosing_item,
                &segs,
                ty.is_global,
                0,
                self.overlay,
            )
        };
        let used_fn_local = if allow_fn_local
            && defs.is_empty()
            && !ty.is_global
            && !ty.path.is_empty()
            && !self.pending_fn_local_uses.is_empty()
        {
            defs = if ty.path.len() == 1 {
                self.resolve_fn_local_item(from_crate, from_mod, inline_path, &ty.path[0])
            } else {
                self.resolve_fn_local_path(from_crate, from_mod, inline_path, &segs)
            };
            !defs.is_empty()
        } else {
            false
        };
        let pair = defs
            .iter()
            .copied()
            .find(|&d| {
                self.resolver.def_kind(d, self.overlay).is_some_and(|k| {
                    matches!(
                        k,
                        DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::TypeAlias
                            | DefKind::Trait
                            | DefKind::Variant
                    )
                })
            })
            .map(|raw| {
                let u = self.unwrap_type_alias_cached(raw);
                (raw, u)
            });
        // Never cache function-local `use` resolutions into the module-level `path_resolve_cache`,
        // so other functions in the same module without that local `use` never see stale hits.
        if !used_fn_local {
            self.path_resolve_cache
                .entry(h)
                .or_default()
                .push(PathResolveEntry {
                    crate_id: from_crate,
                    from_mod,
                    enclosing_item,
                    is_global: ty.is_global,
                    inline_path: inline_path.to_vec(),
                    segments: ty.path.clone(),
                    defs,
                    unwrapped_first: Some(pair.map(|(_, u)| u)),
                });
        }
        pair
    }

    /// Per-request cached `TypeExpr` lookup returning all resolved definitions.
    /// Honors `ty.origin` (trying origin module first before falling back to caller scope, so
    /// unimported `dyn Trait` / `impl Trait` types from other modules like `&dyn Flag` resolve
    /// cleanly) and never caches function-local `use` hits into the module-level cache.
    pub(super) fn resolve_type_all_cached(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
    ) -> Vec<GlobalDefId> {
        if ty.path.is_empty()
            || ty.is_tuple()
            || ty.is_slice()
            || ty.is_closure()
            || ty.is_fn_ptr()
            || (!ty.is_global
                && ty.path.len() == 1
                && is_non_alias_builtin_head(&ty.path[0])
                && !self.has_primitive_shadow_candidate(&ty.path[0]))
        {
            return Vec::new();
        }
        if let Some((raw_oc, raw_om)) = ty.origin {
            let (oc, om, o_inline) = Resolver::decode_origin_scope(raw_oc, raw_om, self.overlay);
            if oc != from_crate || om != from_mod || o_inline != inline_path {
                let mut no_origin = ty.clone();
                no_origin.origin = None;
                let from_origin = self.resolve_type_all_cached(oc, om, o_inline, None, &no_origin);
                if !from_origin.is_empty() {
                    return from_origin;
                }
            }
        }
        let h = hash_path_resolve_key(
            from_crate,
            from_mod,
            enclosing_item,
            ty.is_global,
            inline_path,
            &ty.path,
        );
        if let Some(bucket) = self.path_resolve_cache.get(&h)
            && let Some(e) = bucket.iter().find(|e| {
                entry_matches(
                    e,
                    from_crate,
                    from_mod,
                    enclosing_item,
                    ty.is_global,
                    inline_path,
                    &ty.path,
                )
            })
        {
            if !e.defs.is_empty()
                || self.pending_fn_local_uses.is_empty()
                || ty.is_global
                || ty.path.is_empty()
            {
                return e.defs.clone();
            }
            let segs: Vec<&str> = ty.path.iter().map(String::as_str).collect();
            return if ty.path.len() == 1 {
                self.resolve_fn_local_item(from_crate, from_mod, inline_path, &ty.path[0])
            } else {
                self.resolve_fn_local_path(from_crate, from_mod, inline_path, &segs)
            };
        }
        let segs: Vec<&str> = ty.path.iter().map(String::as_str).collect();
        let mut resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            ty.is_global,
            0,
            self.overlay,
        );
        let used_fn_local = if resolved.is_empty()
            && !ty.is_global
            && !ty.path.is_empty()
            && !self.pending_fn_local_uses.is_empty()
        {
            resolved = if ty.path.len() == 1 {
                self.resolve_fn_local_item(from_crate, from_mod, inline_path, &ty.path[0])
            } else {
                self.resolve_fn_local_path(from_crate, from_mod, inline_path, &segs)
            };
            !resolved.is_empty()
        } else {
            false
        };
        if !used_fn_local {
            self.path_resolve_cache
                .entry(h)
                .or_default()
                .push(PathResolveEntry {
                    crate_id: from_crate,
                    from_mod,
                    enclosing_item,
                    is_global: ty.is_global,
                    inline_path: inline_path.to_vec(),
                    segments: ty.path.clone(),
                    defs: resolved.clone(),
                    unwrapped_first: None,
                });
        }
        resolved
    }

    fn is_shard_def_visible_active(
        &mut self,
        cid: u16,
        ldef: u32,
        from_crate: u16,
        skip_dirty: bool,
    ) -> bool {
        let world = self.resolver.world();
        if cid != from_crate && !world.crate_reaches(cid, from_crate) {
            return false;
        }
        let Some(sh) = self.resolver.cache().get_shard(cid) else {
            return false;
        };
        let view = sh.view();
        let Some(rec) = view.defs().get(ldef as usize) else {
            return false;
        };
        if cid != from_crate
            && rsym_store::unpack_vis(rec.kind_flags) != rsym_store::Visibility::Pub
        {
            return false;
        }
        if skip_dirty
            && self
                .overlay
                .is_some_and(|ov| ov.is_file_dirty(cid, rec.file_id))
        {
            return false;
        }
        let (cfg_id, _) = view.def_sig(rec);
        world.is_cfg_active(cid, cfg_id) && self.is_shard_file_active(cid, rec.file_id)
    }
}

/// Standard-library ADTs known to never implement `core::ops::Not`.
pub(in crate::tier2) fn is_known_std_non_not_adt(name: &str) -> bool {
    matches!(
        name,
        "String"
            | "Vec"
            | "VecDeque"
            | "LinkedList"
            | "BinaryHeap"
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
            | "Cow"
            | "Duration"
            | "Instant"
            | "SystemTime"
            | "Range"
            | "RangeInclusive"
            | "RangeFrom"
            | "RangeTo"
            | "RangeToInclusive"
            | "RangeFull"
            | "File"
            | "Metadata"
            | "FileType"
    )
}
