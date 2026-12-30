//! Strict Rust Autoderef ladder, inherent-vs-trait-in-scope Method Probe, and
//! `find_impls` blanket/`where`-clause solver verification.

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};

use super::session::BoundScope;

/// Return `true` iff `parsed` is a blanket `impl<T: Principal> Trait for T` (either inline
/// or via `where T: Principal`) whose self type is a single generic parameter bounded by `principal_head`.
fn impl_blanket_matches_bound(parsed: &crate::sig::ParsedFullImpl, principal_head: &str) -> bool {
    let Some(ref st) = parsed.self_ty else {
        return false;
    };
    if st.path.len() != 1 || st.is_global {
        return false;
    }
    let Some(gp) = parsed
        .generics
        .type_params
        .iter()
        .find(|g| g.name == st.path[0])
    else {
        return false;
    };
    gp.bounds
        .iter()
        .any(|b| b.head_name() == Some(principal_head))
        || parsed.generics.where_preds.iter().any(|wp| {
            wp.bounded_ty.path.len() == 1
                && wp.bounded_ty.path[0] == gp.name
                && wp
                    .bounds
                    .iter()
                    .any(|b| b.head_name() == Some(principal_head))
        })
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DotProbeCounters {
    pub deref_steps: usize,
    pub overlay_impls_iter: usize,
    pub overlay_unimp_inspected: usize,
    pub overlay_unimp_std_skipped: usize,
    pub world_impls_iter: usize,
    pub world_unimp_inspected: usize,
    pub world_unimp_std_skipped: usize,
    pub unimported_hits: usize,
}

#[cfg(test)]
pub(super) mod probe_counters {
    use super::{AtomicUsize, DotProbeCounters, Ordering};

    pub(in super::super) static DEREF_STEPS: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static OVERLAY_IMPLS_ITER: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static OVERLAY_UNIMP_INSPECTED: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static OVERLAY_UNIMP_STD_SKIPPED: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static WORLD_IMPLS_ITER: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static WORLD_UNIMP_INSPECTED: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static WORLD_UNIMP_STD_SKIPPED: AtomicUsize = AtomicUsize::new(0);
    pub(in super::super) static UNIMPORTED_HITS: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn reset() {
        DEREF_STEPS.store(0, Ordering::Relaxed);
        OVERLAY_IMPLS_ITER.store(0, Ordering::Relaxed);
        OVERLAY_UNIMP_INSPECTED.store(0, Ordering::Relaxed);
        OVERLAY_UNIMP_STD_SKIPPED.store(0, Ordering::Relaxed);
        WORLD_IMPLS_ITER.store(0, Ordering::Relaxed);
        WORLD_UNIMP_INSPECTED.store(0, Ordering::Relaxed);
        WORLD_UNIMP_STD_SKIPPED.store(0, Ordering::Relaxed);
        UNIMPORTED_HITS.store(0, Ordering::Relaxed);
    }

    pub(crate) fn snapshot() -> DotProbeCounters {
        DotProbeCounters {
            deref_steps: DEREF_STEPS.load(Ordering::Relaxed),
            overlay_impls_iter: OVERLAY_IMPLS_ITER.load(Ordering::Relaxed),
            overlay_unimp_inspected: OVERLAY_UNIMP_INSPECTED.load(Ordering::Relaxed),
            overlay_unimp_std_skipped: OVERLAY_UNIMP_STD_SKIPPED.load(Ordering::Relaxed),
            world_impls_iter: WORLD_IMPLS_ITER.load(Ordering::Relaxed),
            world_unimp_inspected: WORLD_UNIMP_INSPECTED.load(Ordering::Relaxed),
            world_unimp_std_skipped: WORLD_UNIMP_STD_SKIPPED.load(Ordering::Relaxed),
            unimported_hits: UNIMPORTED_HITS.load(Ordering::Relaxed),
        }
    }
}

use ra_ap_rustc_ast_ir::Mutability;
use ra_ap_rustc_type_ir::solve::Certainty;
use rsym_store::{
    DEF_FLAG_HAS_SELF_PARAM, DefKind, IMPORT_FLAG_GLOB, IMPORT_FLAG_PUB, Visibility, hash64_str,
    import_cfg_id, unpack_kind, unpack_vis,
};
use rsym_ty::world::{WorldRegion, WorldTy};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::resolver::Resolver;
use crate::sig::{
    TypeExpr, parse_full_impl, parse_impl_header, parse_trait_header, parse_type_expr,
    strip_raw_ident,
};
use crate::types::GlobalDefId;

use super::helpers::{
    builtin_deref_step, collect_type_heads, self_ty_fps_for_head, type_mentions_param,
};
use super::session::{Tier2Session, primitive_satisfies_std_trait, resolve_path_with_cache};
use super::{FnParamEnv, MAX_DEREF_STEPS, MethodProbeHit};

impl<'r> Tier2Session<'r> {
    /// Compute the full Autoderef ladder `[T0, T1, T2, ...]` for `start_ty`, combining:
    /// 1. Reference stripping (`&T` / `&mut T` -> `T`)
    /// 2. Built-in smart pointers & std unsized coercions (`Box`/`Arc`/`Rc`/`Pin`/`Ref`/`MutexGuard`/`Vec->[T]`/`String->str`)
    /// 3. Custom `<T as Deref>::Target` normalization via `ra-ap-rustc_next_trait_solver`!
    pub(crate) fn deref_chain(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        param_env: &FnParamEnv,
        start_ty: &TypeExpr,
    ) -> Vec<TypeExpr> {
        let can_cache =
            inline_path.is_empty() && !type_mentions_param(start_ty, &param_env.type_params);
        let cache_key =
            can_cache.then(|| (from_crate, from_mod, enclosing_item, start_ty.cache_key()));
        if let Some(ref k) = cache_key
            && let Some((cached, cached_uncertain)) = self.deref_chain_cache.get(k)
        {
            if *cached_uncertain {
                self.set_uncertain_norm(true);
            }
            return cached.clone();
        }

        let prev_uncertain = self.had_uncertain_norm();
        self.set_uncertain_norm(false);
        let mut chain = Vec::new();
        let mut seen: FxHashSet<(String, Option<(u16, u32)>)> = FxHashSet::default();
        let mut cur = start_ty.clone();
        let mut cur_wty: Option<WorldTy> = None;

        for _ in 0..MAX_DEREF_STEPS {
            let key = (cur.cache_key(), cur.origin);
            if !seen.insert(key) {
                break;
            }
            chain.push(cur.clone());

            // Step 1: Peel ONE outer `&` / `&mut` / raw-pointer wrapper layer at a time so
            // `&&bool` dereferences step-by-step (`&&bool` -> `&bool` -> `bool`) and explicit
            // `(*x)` reflects the exact peeled ref depth instead of keeping stale `ref_depth`.
            if cur.is_ref || cur.effective_outer_wrapper() != crate::sig::OuterWrapper::None {
                cur = cur.peel_one_wrapper();
                cur_wty = match cur_wty {
                    Some(WorldTy::Ref(_, inner, _)) | Some(WorldTy::RawPtr(inner, _)) => {
                        Some(*inner)
                    }
                    _ => None,
                };
                continue;
            }

            // Step 1b: Rust unsizing coercion from fixed-size array `[T; N]` to slice `[T]`
            // so slice inherent methods (`.len()`, `.iter()`, `.as_slice()`, `.split_at()`) resolve!
            if cur.is_slice() && cur.is_array {
                let elem = cur
                    .args
                    .first()
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                cur = TypeExpr::slice(elem, false);
                cur_wty = None;
                continue;
            }

            // Step 2: Built-in std Deref targets (`Box<T>`, `Arc<T>`, `Rc<T>`, `Vec<T> -> [T]`,
            // `String -> str`, etc.), verified not to be shadowed by a user-defined type of the
            // same name (e.g. `mod m { pub struct String; }`).
            if let Some(next) = builtin_deref_step(&cur) {
                let is_user_shadow = if !self.has_sysroot_core
                    || cur.origin.is_some_and(|(c, _)| {
                        matches!(
                            self.resolver.world().crate_name(c),
                            "core" | "alloc" | "std" | "lock_api" | "parking_lot"
                        )
                    }) {
                    false
                } else if let Some((_, unwrapped)) = self.resolve_type_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &cur,
                ) {
                    !matches!(
                        self.resolver.world().crate_name(unwrapped.crate_id),
                        "core" | "alloc" | "std" | "lock_api" | "parking_lot"
                    )
                } else {
                    false
                };
                if !is_user_shadow {
                    cur = next;
                    cur_wty = None;
                    continue;
                }
            }

            // Step 3: Generic param `T: Deref<Target = U>` syntactic projection fast-check,
            // plus `P: Deref` / `P: DerefMut` -> `P::Target` so `(**self).method()` hits
            // `where P::Target: Trait` bounds (e.g. `impl<P: DerefMut> AsyncWrite for Pin<P>`)!
            if cur.path.len() == 1
                && let Some(bounds) = param_env.bounds_by_param.get(&cur.path[0])
            {
                if let Some(target) = bounds.iter().find_map(|b| {
                    if matches!(b.head_name(), Some("Deref" | "DerefMut")) {
                        b.assoc_bindings
                            .iter()
                            .find(|(k, _)| k == "Target")
                            .map(|(_, v)| v.clone())
                    } else {
                        None
                    }
                }) {
                    cur = target;
                    cur_wty = None;
                    continue;
                }
                if bounds
                    .iter()
                    .any(|b| matches!(b.head_name(), Some("Deref" | "DerefMut")))
                {
                    cur =
                        TypeExpr::from_path(vec![cur.path[0].clone(), "Target".to_owned()], false);
                    cur_wty = None;
                    continue;
                }
            }

            // Step 3b: Expand `DefKind::TypeAlias` before checking `Deref` impls so aliased
            // smart pointers / guards (e.g. `type MyGuard = PoolGuard<...>`) deref cleanly.
            // Fast path: when `raw == unwrapped`, `raw` is not an alias to a named type (skip `def_kind`).
            let resolved_cur =
                self.resolve_type_cached(from_crate, from_mod, inline_path, enclosing_item, &cur);
            if let Some((raw, unwrapped)) = resolved_cur
                && raw != unwrapped
            {
                let (_, expanded, _) = self.expand_type_alias_for_step(raw, cur.clone());
                if expanded != cur {
                    cur = expanded;
                    cur_wty = None;
                    continue;
                }
            }

            // Step 4: Fast pre-check before invoking `rustc_next_trait_solver` for `<T as Deref>::Target`:
            // Built-in `&T`/`&mut T`, `Box`/`Arc`/`Rc`/`Vec`/`String`, and direct `ParamEnv` bounds
            // were already handled in Steps 1-3 above. Only invoke the solver if `cur` is a generic
            // param with bounds (e.g. supertrait `Deref`) OR actually has an active, orphan-rule-valid
            // `Deref` impl in the world index or live `DirtyOverlay`!
            let cur_head = cur.head_name().unwrap_or("");
            let is_bounded_param =
                cur.path.len() == 1 && param_env.bounds_by_param.contains_key(&cur.path[0]);
            let cur_adt_def = if is_bounded_param {
                None
            } else {
                resolved_cur
                    .map(|(_, unwrapped)| unwrapped)
                    .or_else(|| self.resolve_type_fallback_fst(from_crate, &cur))
            };
            let world_ref = self.resolver.world();
            let has_sysroot_core = self.has_sysroot_core;
            let deref_crate_allowed = |impl_crate: u16| -> bool {
                let Some(td) = cur_adt_def else {
                    return true;
                };
                if !has_sysroot_core || matches!(cur_head, "Box" | "Pin") {
                    return impl_crate == td.crate_id
                        || world_ref.crate_reaches(td.crate_id, impl_crate);
                }
                if matches!(world_ref.crate_name(td.crate_id), "core" | "alloc" | "std") {
                    matches!(world_ref.crate_name(impl_crate), "core" | "alloc" | "std")
                } else {
                    impl_crate == td.crate_id
                }
            };
            let mut has_deref_impl = is_bounded_param
                || (!cur_head.is_empty() && {
                    let deref_key = hash64_str("Deref");
                    self_ty_fps_for_head(cur_head)
                        .into_iter()
                        .flatten()
                        .any(|fp| {
                            world_ref.impls_for_self_ty(fp).iter().any(|r| {
                                r.trait_key == deref_key
                                    && world_ref.is_cfg_active(r.crate_idx(), r.cfg_id())
                                    && deref_crate_allowed(r.crate_idx())
                            })
                        })
                });
            if !has_deref_impl
                && !cur_head.is_empty()
                && let Some(ov) = self.overlay
            {
                for of in ov.all_files() {
                    if !deref_crate_allowed(of.crate_id) || !self.is_overlay_file_active(of) {
                        continue;
                    }
                    if of.impls.iter().any(|i| {
                        i.self_type_head == cur_head
                            && i.trait_head.as_deref() == Some("Deref")
                            && self.resolver.is_overlay_impl_cfg_active(of, i)
                    }) {
                        has_deref_impl = true;
                        break;
                    }
                }
            }
            if !has_deref_impl {
                break;
            }

            // Real `rustc_next_trait_solver` `<T as Deref>::Target` normalization!
            let deref_tid =
                self.get_or_create_lang_trait(from_crate, from_mod, "Deref", Some("Target"));
            let mut heads = Vec::new();
            collect_type_heads(&cur, &mut heads);
            self.ensure_impls_loaded(deref_tid, "Deref", &heads, 0);
            let wty = cur_wty.clone().unwrap_or_else(|| {
                self.lower_type_expr(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &cur,
                    &param_env.type_params,
                )
            });
            if let Some((target_ty, next_wty)) = self.normalize_assoc_ty_full(
                &param_env.world_clauses,
                &wty,
                deref_tid,
                "Target",
                &[],
                &param_env.param_names,
            ) {
                cur = target_ty;
                cur_wty = next_wty;
                continue;
            }

            break;
        }
        let chain_uncertain = self.had_uncertain_norm();
        self.set_uncertain_norm(prev_uncertain || chain_uncertain);
        if let Some(k) = cache_key {
            self.deref_chain_cache
                .insert(k, (chain.clone(), chain_uncertain));
        }
        chain
    }

    /// Strict Rust Method Probe (matching `rustc` `probe.rs`):
    /// Walk the Autoderef ladder `[T0, T1, ...]` step by step. At EACH deref step `S`, check:
    /// 1. Principal `dyn Trait` / `impl Trait` methods on `S`.
    /// 2. **Inherent methods** on `S` (with `where`-clause verification, `self`-receiving only).
    /// 3. `ParamEnv` generic bounds & **traits visibly in scope** proved via `rustc_next_trait_solver`
    ///    for `S`, `&S`, `&mut S`.
    ///
    /// Only if nothing matched at step `S`, advance to the next deref step `*S`!
    pub(crate) fn probe_method(
        &mut self,
        scope: super::ModScope<'_>,
        param_env: &FnParamEnv,
        receiver_ty: &TypeExpr,
        method_name: &str,
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
    ) -> Option<MethodProbeHit> {
        self.probe_method_with_placeholders(
            scope,
            param_env,
            receiver_ty,
            method_name,
            in_scope_traits,
            &[],
        )
    }

    pub(crate) fn probe_method_with_placeholders(
        &mut self,
        scope: super::ModScope<'_>,
        param_env: &FnParamEnv,
        receiver_ty: &TypeExpr,
        method_name: &str,
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
        unresolved_placeholders: &[String],
    ) -> Option<MethodProbeHit> {
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            enclosing_item,
        } = scope;
        let clean_method = strip_raw_ident(method_name);
        let ladder = self.deref_chain(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            param_env,
            receiver_ty,
        );

        let mut saw_pin_prefix = false;
        for (step_idx, step_ty) in ladder.iter().enumerate() {
            let allow_pin_self = saw_pin_prefix;
            if step_ty.head_name() == Some("Pin") {
                saw_pin_prefix = true;
            }
            // 0. Inherent methods on raw pointers `*const T` / `*mut T` (`.cast()`, `.write_bytes()`,
            // `.copy_from_nonoverlapping()`, `.is_null()`, `.add()`, `.read()`, `.write()`, `.offset()`),
            // indexed in `core` under `(trait_key = 0, self_ty_fp = 0)`!
            if matches!(
                step_ty.effective_outer_wrapper(),
                crate::sig::OuterWrapper::ConstPtr | crate::sig::OuterWrapper::MutablePtr
            ) && let Some(hit) = self.find_raw_ptr_inherent_method(step_ty, clean_method)
            {
                return Some(hit);
            }

            let mut unref_step = step_ty.clone();
            unref_step.is_ref = false;
            unref_step.is_mut_ref = false;

            // 1. Principal `impl`/`dyn Trait` methods on `step_ty`.
            if step_ty.is_impl_trait || step_ty.is_dyn_trait {
                let mut trait_defs = self.resolve_type_all_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &unref_step,
                );
                if trait_defs.is_empty() && !unref_step.is_global && unref_step.path.len() == 1 {
                    let thead = unref_step.path[0].as_str();
                    let world_ref = self.resolver.world();
                    for (cid, ldef, kind) in world_ref.lookup_exact_symbol(thead) {
                        if kind == DefKind::Trait
                            && (cid == from_crate || world_ref.crate_reaches(cid, from_crate))
                        {
                            let gid = GlobalDefId {
                                crate_id: cid,
                                local_def: ldef,
                            };
                            if !trait_defs.contains(&gid) {
                                trait_defs.push(gid);
                            }
                        }
                    }
                }
                // BFS through super-traits of `impl Trait` / `dyn Trait` (e.g.
                // `impl DoubleEndedIterator<Item = u32>` -> `Iterator::find`/`filter`/`map`).
                let mut visited_t: FxHashSet<GlobalDefId> = FxHashSet::default();
                let mut queue_t: std::collections::VecDeque<GlobalDefId> =
                    std::collections::VecDeque::new();
                for td in trait_defs {
                    if visited_t.insert(td) {
                        queue_t.push_back(td);
                    }
                }
                let principal_td = queue_t.front().copied();
                while let Some(td) = queue_t.pop_front() {
                    if let Some(mdef) = self
                        .resolver
                        .find_trait_assoc_item(td, clean_method, true, self.overlay)
                        .into_iter()
                        .find(|&d| {
                            self.resolver
                                .def_info(d, self.overlay)
                                .is_some_and(|i| i.has_self_param)
                        })
                    {
                        let mut subst = FxHashMap::default();
                        subst.insert("Self".to_owned(), unref_step.clone());
                        if Some(td) == principal_td
                            && let Some(tinfo) = self.resolver.def_info(td, self.overlay)
                        {
                            let thdr = crate::sig::parse_trait_header(&tinfo.signature);
                            for (tp, arg) in
                                thdr.generics.type_params.iter().zip(unref_step.args.iter())
                            {
                                subst.insert(tp.name.clone(), arg.clone());
                            }
                        }
                        for (k, v) in &unref_step.assoc_bindings {
                            subst.insert(format!("Self::{k}"), v.clone());
                        }
                        return Some(MethodProbeHit::verified(
                            mdef,
                            Some(td),
                            step_ty.clone(),
                            subst,
                        ));
                    }
                    if visited_t.len() < 16 {
                        for sup in self.super_traits_cached(td) {
                            if visited_t.insert(sup) {
                                queue_t.push_back(sup);
                            }
                        }
                    }
                }
            }

            let is_fn_type_param = unref_step.path.len() == 1
                && !unref_step.is_global
                && param_env.is_type_param(&unref_step.path[0]);
            let raw_ty_def = if unref_step.is_slice() || is_fn_type_param {
                None
            } else {
                self.resolve_type_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &unref_step,
                )
                .map(|(raw, _)| raw)
                .or_else(|| self.resolve_type_fallback_fst(from_crate, &unref_step))
            };

            let mut orig_unref_step: Option<TypeExpr> = None;
            let (ty_def, unref_step, alias_origin) = match raw_ty_def {
                Some(d) => {
                    let is_alias = self
                        .resolver
                        .def_info(d, self.overlay)
                        .is_some_and(|i| i.kind == DefKind::TypeAlias);
                    if is_alias {
                        orig_unref_step = Some(unref_step.clone());
                        let (unwrapped_def, expanded_ty, origin) =
                            self.expand_type_alias_for_step(d, unref_step);
                        (Some(unwrapped_def), expanded_ty, origin)
                    } else {
                        (Some(d), unref_step, None)
                    }
                }
                None => (None, unref_step, None),
            };

            let ty_head = if let Some(d) = ty_def
                && let Some(info) = self.resolver.def_info(d, self.overlay)
            {
                info.name
            } else {
                unref_step.head_name().unwrap_or("").to_owned()
            };
            if ty_head == "Pin" {
                saw_pin_prefix = true;
            }
            // Canonicalize import-aliased receiver heads (e.g. `use std::fs::File as StdFile;`
            // where `ty_def` resolved to `std::fs::File` with `ty_head = "File"` while
            // `unref_step.path` still holds `["StdFile"]`) so `unify_type_pattern(impl File, ...)`
            // matches inherent and trait impls cleanly!
            let mut unref_step = unref_step;
            if ty_def.is_some()
                && !ty_head.is_empty()
                && !unref_step.is_tuple()
                && !unref_step.is_slice()
                && !unref_step.is_closure()
                && !unref_step.is_fn_ptr()
                && unref_step.head_name() != Some(ty_head.as_str())
            {
                unref_step.path = vec![ty_head.clone()];
                unref_step.is_global = false;
                if let Some(d) = ty_def
                    && let Some(info) = self.resolver.def_info(d, self.overlay)
                {
                    let (oc, om) =
                        self.resolver
                            .origin_scope_for_def(d, info.owner_mod, self.overlay);
                    unref_step.origin = Some((oc, om));
                }
            }

            // 2. Inherent methods on this deref step (shadow trait methods on the SAME step).
            if !ty_head.is_empty()
                && let Some(hit) = self.find_inherent_method(
                    from_crate,
                    from_mod,
                    alias_origin,
                    param_env,
                    &unref_step,
                    ty_def,
                    &ty_head,
                    clean_method,
                    unresolved_placeholders,
                    allow_pin_self,
                )
            {
                return Some(hit);
            }
            // Rust allows inherent impls written directly on a type alias (`impl AtomicBool`
            // for `pub type AtomicBool = Atomic<bool>`). If the unwrapped target had no match,
            // probe inherent methods directly on the alias name (both when `raw_ty_def` was the
            // alias AND when `rustc_next_trait_solver` already expanded the alias through
            // `Deref::Target` / generic projection to `Atomic<usize>`!).
            if let Some(raw_def) = raw_ty_def
                && let Some(ref orig_step) = orig_unref_step
                && ty_def != Some(raw_def)
                && let Some(raw_info) = self.resolver.def_info(raw_def, self.overlay)
            {
                let raw_head = strip_raw_ident(&raw_info.name);
                if !raw_head.is_empty()
                    && raw_head != ty_head
                    && let Some(hit) = self.find_inherent_method(
                        from_crate,
                        from_mod,
                        None,
                        param_env,
                        orig_step,
                        Some(raw_def),
                        raw_head,
                        clean_method,
                        unresolved_placeholders,
                        allow_pin_self,
                    )
                {
                    return Some(hit);
                }
            } else if let Some(td) = ty_def
                && !unref_step.args.is_empty()
                && let Some((alias_def, alias_name, alias_step)) =
                    self.find_matching_same_mod_type_alias_for_adt(td, &ty_head, &unref_step)
                && let Some(hit) = self.find_inherent_method(
                    from_crate,
                    from_mod,
                    None,
                    param_env,
                    &alias_step,
                    Some(alias_def),
                    &alias_name,
                    clean_method,
                    unresolved_placeholders,
                    allow_pin_self,
                )
            {
                return Some(hit);
            }

            // 3. `ParamEnv` generic bounds on this deref step (direct type params `T: Trait`,
            // projected/composite `where` clauses in `extra_preds` like `P::Target: AsyncWrite`,
            // AND associated-type trait bounds like `S::SerializeMap` where `trait Serializer { type SerializeMap: SerializeMap; }`!).
            let param_bounds: Vec<crate::sig::ParsedTraitBound> = if unref_step.path.len() == 1
                && !unref_step.is_global
                && let Some(bounds) = param_env.bounds_by_param.get(&unref_step.path[0])
            {
                bounds.clone()
            } else {
                let mut extra = Vec::new();
                if !param_env.extra_preds.is_empty() {
                    for (bty, bds) in &param_env.extra_preds {
                        if bty.path == unref_step.path && bty.args == unref_step.args {
                            extra.extend(bds.iter().cloned());
                        }
                    }
                }
                if extra.is_empty()
                    && !unref_step.is_global
                    && (unref_step.path.len() == 2 || unref_step.path.len() == 1)
                {
                    // Probe associated-type trait bounds for BOTH `S::SerializeMap` / `Self::Captures`
                    // (2-segment) AND stripped 1-segment projections (`SerializeMap`, `SerializeStruct`,
                    // `Captures`) when a bound trait in `param_env` declares `type <Assoc>: <Bounds>;`!
                    let (owner_candidates, assoc_name): (
                        Vec<&[crate::sig::ParsedTraitBound]>,
                        &str,
                    ) = if unref_step.path.len() == 2 {
                        (
                            param_env
                                .bounds_by_param
                                .get(&unref_step.path[0])
                                .map(|v| vec![v.as_slice()])
                                .unwrap_or_default(),
                            unref_step.path[1].as_str(),
                        )
                    } else if !param_env.is_type_param(&unref_step.path[0])
                        && self
                            .resolve_type_cached(
                                from_crate,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &unref_step,
                            )
                            .is_none_or(|(_, d)| {
                                self.resolver.def_kind(d, self.overlay) == Some(DefKind::Trait)
                            })
                    {
                        (
                            param_env
                                .bounds_by_param
                                .values()
                                .map(Vec::as_slice)
                                .collect(),
                            unref_step.path[0].as_str(),
                        )
                    } else {
                        (Vec::new(), "")
                    };
                    for owner_bounds in owner_candidates {
                        for ob in owner_bounds {
                            let osegs: Vec<&str> =
                                ob.trait_path.iter().map(String::as_str).collect();
                            let otdefs = self.resolve_path_cached(
                                from_crate,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &osegs,
                                ob.is_global,
                            );
                            for otd in otdefs {
                                for aid in self.resolver.find_trait_assoc_item_by_kind(
                                    otd,
                                    assoc_name,
                                    |k| k == DefKind::TypeAlias,
                                    self.overlay,
                                ) {
                                    if let Some(ainfo) = self.resolver.def_info(aid, self.overlay)
                                        && ainfo.kind == DefKind::TypeAlias
                                    {
                                        for sb in
                                            crate::sig::parse_assoc_type_bounds(&ainfo.signature)
                                        {
                                            // Resolve bound traits inside the declaring trait's module scope!
                                            let bsegs: Vec<&str> =
                                                sb.trait_path.iter().map(String::as_str).collect();
                                            let btdefs = self.resolve_path_cached(
                                                aid.crate_id,
                                                ainfo.owner_mod,
                                                &[],
                                                None,
                                                &bsegs,
                                                sb.is_global,
                                            );
                                            for btd in btdefs {
                                                if let Some(mdef) = self
                                                    .resolver
                                                    .find_trait_assoc_item(
                                                        btd,
                                                        clean_method,
                                                        true,
                                                        self.overlay,
                                                    )
                                                    .into_iter()
                                                    .find(|&d| {
                                                        self.resolver
                                                            .def_info(d, self.overlay)
                                                            .is_some_and(|i| i.has_self_param)
                                                    })
                                                {
                                                    let mut subst = FxHashMap::default();
                                                    subst.insert(
                                                        "Self".to_owned(),
                                                        unref_step.clone(),
                                                    );
                                                    // Propagate assoc-type bindings on the bound trait
                                                    // (e.g. `type SerializeStruct: SerializeStruct<Ok = Self::Ok, Error = Self::Error>`
                                                    // so `state.serialize_field(...)` normalizes `Self::Error` -> `S::Error`!).
                                                    let owner_param_ty =
                                                        (unref_step.path.len() == 2).then(|| {
                                                            TypeExpr::simple(&unref_step.path[0])
                                                        });
                                                    for (ak, av) in &sb.assoc_bindings {
                                                        let mut mapped = av.clone();
                                                        if let Some(ref op) = owner_param_ty {
                                                            if mapped.path.len() == 2
                                                                && !mapped.is_global
                                                                && mapped.path[0] == "Self"
                                                            {
                                                                mapped.path[0] = op.path[0].clone();
                                                            } else {
                                                                mapped = mapped.substitute_self(op);
                                                            }
                                                        }
                                                        subst.insert(
                                                            format!("__Assoc_{ak}"),
                                                            mapped,
                                                        );
                                                    }
                                                    return Some(MethodProbeHit::verified(
                                                        mdef,
                                                        Some(btd),
                                                        step_ty.clone(),
                                                        subst,
                                                    ));
                                                }
                                            }
                                            extra.push(sb);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                extra
            };
            if !param_bounds.is_empty() {
                let mut bound_hits: Vec<MethodProbeHit> = Vec::new();
                for b in &param_bounds {
                    let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                    let tdefs = self.resolve_path_cached(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &segs,
                        b.is_global,
                    );
                    for td in tdefs {
                        if bound_hits.iter().any(|h| h.trait_def == Some(td)) {
                            continue;
                        }
                        if let Some(mdef) = self
                            .resolver
                            .find_trait_assoc_item(td, clean_method, true, self.overlay)
                            .into_iter()
                            .find(|&d| {
                                self.resolver
                                    .def_info(d, self.overlay)
                                    .is_some_and(|i| i.has_self_param)
                            })
                        {
                            let mut subst = FxHashMap::default();
                            subst.insert("Self".to_owned(), unref_step.clone());
                            // Bind trait generic args (e.g. `T: MyTrait<User>` -> `A = User`)
                            if let Some(ti) = self.resolver.def_info(td, self.overlay) {
                                let thdr = parse_trait_header(&ti.signature);
                                for (gp, arg) in thdr.generics.type_params.iter().zip(b.args.iter())
                                {
                                    subst.insert(gp.name.clone(), arg.clone());
                                }
                            }
                            bound_hits.push(MethodProbeHit::verified(
                                mdef,
                                Some(td),
                                step_ty.clone(),
                                subst,
                            ));
                        }
                    }
                }
                if bound_hits.len() == 1 {
                    return bound_hits.into_iter().next();
                } else if bound_hits.len() >= 2 {
                    let mut amb: Vec<GlobalDefId> =
                        bound_hits.iter().map(|h| h.method_def).collect();
                    amb.sort_unstable();
                    amb.dedup();
                    let mut first = bound_hits.into_iter().next().unwrap();
                    first.ambiguous_defs = amb;
                    return Some(first);
                }
            }

            // 4. In-scope trait methods on this deref step (before advancing to `*step_ty`!).
            let base_traits = in_scope_traits.get_or_insert_with(|| {
                self.resolver.collect_in_scope_traits(
                    from_crate,
                    from_mod,
                    inline_path,
                    self.overlay,
                )
            });
            let merged_with_fn_uses: Option<Vec<(String, Option<GlobalDefId>)>> =
                if !self.pending_fn_local_uses.is_empty()
                    || param_env.enclosing_impl_trait.is_some()
                {
                    let mut combined: Option<Vec<(String, Option<GlobalDefId>)>> = None;
                    if !self.pending_fn_local_uses.is_empty() {
                        let local_traits =
                            self.resolve_pending_fn_local_traits(from_crate, from_mod, inline_path);
                        if !local_traits.is_empty() {
                            let c = combined.get_or_insert_with(|| base_traits.clone());
                            for (name, gid_opt) in local_traits {
                                if !c.iter().any(|(_, g)| *g == gid_opt) {
                                    c.push((name, gid_opt));
                                }
                            }
                        }
                    }
                    if let Some((ref enc_tname, enc_tgid)) = param_env.enclosing_impl_trait {
                        let already = combined
                            .as_deref()
                            .unwrap_or(base_traits.as_slice())
                            .iter()
                            .any(|(n, g)| {
                                (enc_tgid.is_some() && *g == enc_tgid)
                                    || (enc_tgid.is_none() && n == enc_tname)
                            });
                        if !already {
                            let c = combined.get_or_insert_with(|| base_traits.clone());
                            c.push((enc_tname.clone(), enc_tgid));
                        }
                    }
                    combined
                } else {
                    None
                };
            let traits: &[(String, Option<GlobalDefId>)] = merged_with_fn_uses
                .as_deref()
                .unwrap_or(base_traits.as_slice());
            if let Some(hit) = self.find_in_scope_trait_method(
                from_crate,
                from_mod,
                inline_path,
                enclosing_item,
                param_env,
                step_ty,
                &unref_step,
                ty_def,
                &ty_head,
                clean_method,
                traits,
                step_idx == 0,
                allow_pin_self,
            ) {
                return Some(hit);
            }
        }

        None
    }

    /// Expand a generic `DefKind::TypeAlias` step (e.g. `parking_lot::RwLock<T> = lock_api::RwLock<RawRwLock, T>`)
    /// by substituting its declared generic params with `applied.args` so inherent methods & deref chains
    /// see the exact underlying type and arity. Zero overhead on non-`TypeAlias` defs.
    pub(super) fn expand_type_alias_for_step(
        &mut self,
        mut cur_def: GlobalDefId,
        mut cur_ty: TypeExpr,
    ) -> (GlobalDefId, TypeExpr, Option<(u16, u32)>) {
        if self.resolver.def_kind(cur_def, self.overlay) != Some(DefKind::TypeAlias) {
            return (cur_def, cur_ty, None);
        }
        let mut alias_origin: Option<(u16, u32)> = None;
        let mut visited: [GlobalDefId; 6] = [GlobalDefId {
            crate_id: u16::MAX,
            local_def: u32::MAX,
        }; 6];
        for visited_len in 0..6 {
            if visited[..visited_len].contains(&cur_def) {
                break;
            }
            visited[visited_len] = cur_def;
            let Some(info) = self.resolver.def_info(cur_def, self.overlay) else {
                break;
            };
            if info.kind != DefKind::TypeAlias {
                break;
            }
            let Some((params, mut target_ty)) =
                crate::sig::parse_type_alias_params_and_target(&info.signature)
            else {
                break;
            };
            let (orig_crate, orig_tag) =
                self.resolver
                    .origin_scope_for_def(cur_def, info.owner_mod, self.overlay);
            alias_origin = Some((orig_crate, orig_tag));
            target_ty.stamp_origin_with(orig_crate, orig_tag, &|name| {
                params.iter().any(|p| p.name == name)
            });
            let mut subst = FxHashMap::default();
            let mut args_iter = cur_ty.args.into_iter();
            for p in params {
                if let Some(arg) = args_iter.next().or_else(|| {
                    p.default.map(|mut def| {
                        def.stamp_origin_with(orig_crate, orig_tag, &|_| false);
                        def
                    })
                }) {
                    subst.insert(p.name, arg);
                }
            }
            let next_ty = if subst.is_empty() {
                target_ty
            } else {
                target_ty.substitute_params(&subst)
            };
            cur_ty = next_ty;
            // Step ONE alias at a time when `cur_ty` is a nominal path so multi-hop alias chains
            // (e.g. `type A = B; type B = Vec<Element>;` or `type A = B; type B = &mut Range<u8>;`)
            // fully expand their target `TypeExpr` instead of stopping after hop 1.
            if cur_ty.effective_outer_wrapper() == crate::sig::OuterWrapper::None
                && !cur_ty.is_slice()
                && !cur_ty.is_tuple()
                && !cur_ty.is_fn_ptr()
                && !cur_ty.path.is_empty()
            {
                let (dc, dm, di) =
                    Resolver::decode_origin_scope(orig_crate, orig_tag, self.overlay);
                if let Some((step_raw, step_unwrapped)) =
                    self.resolve_type_cached(dc, dm, di, None, &cur_ty)
                {
                    if step_raw != cur_def
                        && self.resolver.def_kind(step_raw, self.overlay)
                            == Some(DefKind::TypeAlias)
                    {
                        cur_def = step_raw;
                        continue;
                    }
                    cur_def = step_unwrapped;
                    // Canonicalize import-aliased std `Result`/`Option` heads (e.g.
                    // `use std::result::Result as StdResult; pub type Result<T, E = Error> = StdResult<T, E>;`)
                    // so downstream combinators, `?`, and `Ok`/`Err` patterns recognize `Result`/`Option`.
                    if let Some(uinfo) = self.resolver.def_info(step_unwrapped, self.overlay)
                        && matches!(uinfo.name.as_str(), "Result" | "Option")
                        && matches!(
                            self.resolver.world().crate_name(step_unwrapped.crate_id),
                            "core" | "std"
                        )
                        && cur_ty.head_name() != Some(uinfo.name.as_str())
                    {
                        cur_ty.path = vec![uinfo.name];
                        cur_ty.is_global = false;
                    }
                    break;
                }
            }
            let next_def = self.unwrap_type_alias_cached(cur_def);
            cur_def = next_def;
            break;
        }
        (cur_def, cur_ty, alias_origin)
    }

    pub(super) fn resolve_pending_fn_local_traits(
        &mut self,
        crate_id: u16,
        from_mod: u32,
        inline_path: &[String],
    ) -> Vec<(String, Option<GlobalDefId>)> {
        if let Some(ref cached) = self.resolved_fn_local_traits {
            return cached.clone();
        }
        let mut extra: Vec<(String, Option<GlobalDefId>)> = Vec::new();
        let world_ref = self.resolver.world();
        for text in &self.pending_fn_local_uses {
            if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(text)
                && !self.resolver.is_overlay_cfg_active(crate_id, &cfg_expr)
            {
                continue;
            }
            for imp in crate::overlay::parse_use_statement_text(text, false) {
                if imp.is_glob || imp.path.is_empty() {
                    continue;
                }
                let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                // Fast O(1) negative check for stdlib non-trait imports (e.g. `AtomicBool`, `Ordering`,
                // `ExitCode`, `Instant`, `HashMap`) so we never walk `std`/`core` `CrateModTree`s for
                // structs/enums/modules that cannot be traits!
                if matches!(segs[0], "std" | "core" | "alloc")
                    && let Some(&leaf) = segs.last()
                    && !world_ref
                        .lookup_exact_symbol(leaf)
                        .iter()
                        .any(|&(_, _, k)| k == DefKind::Trait)
                {
                    continue;
                }
                let defs = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    crate_id,
                    from_mod,
                    inline_path,
                    None,
                    &segs,
                    imp.is_global,
                );
                for gid in defs {
                    if let Some(info) = self.resolver.def_info(gid, self.overlay)
                        && info.kind == DefKind::Trait
                        && !extra.iter().any(|(_, g)| *g == Some(gid))
                    {
                        extra.push((info.name, Some(gid)));
                    }
                }
            }
        }
        self.resolved_fn_local_traits = Some(extra.clone());
        extra
    }

    /// Verify that a `DirtyOverlay` inherent impl's `Self` type resolves to `td` (rather than
    /// a different same-named type in another module of the same crate, e.g. `channel::Sender`
    /// vs `counter::Sender` when `channel.rs` is dirty).
    pub(super) fn overlay_inherent_impl_matches_target_def(
        &mut self,
        td: GlobalDefId,
        icid: u16,
        ifile: u16,
        imod: u32,
        imp_inline: &[String],
        imp_sig: &str,
    ) -> bool {
        if crate::overlay::is_overlay_def(td.local_def)
            && let Some((td_of, td_def)) = self.overlay.and_then(|ov| ov.get_def(td))
            && td_of.crate_id == icid
            && td_of.file_id == ifile
            && td_def.inline_mod_path == imp_inline
        {
            return true;
        }
        let hdr = parse_impl_header(imp_sig);
        if hdr.self_type_path.is_empty() {
            return true;
        }
        let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
        let resolved_self = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            icid,
            imod,
            imp_inline,
            None,
            &segs,
            hdr.self_type_is_global,
        );
        let td_shard_identity = (!crate::overlay::is_overlay_def(td.local_def))
            .then(|| {
                let sh = self.resolver.cache().get_shard(td.crate_id)?;
                let v = sh.view();
                let r = v.defs().get(td.local_def as usize)?;
                let td_mod = Resolver::def_owner_mod_fast(&v, td.local_def);
                Some((
                    r.file_id,
                    strip_raw_ident(v.def_name(r)).to_owned(),
                    Resolver::module_path_fast(&v, td_mod),
                ))
            })
            .flatten();
        resolved_self.is_empty()
            || resolved_self.iter().any(|&d| {
                let u = self
                    .resolver
                    .unwrap_type_alias_with_overlay(d, 0, self.overlay);
                if d == td || u == td {
                    return true;
                }
                if u.crate_id == td.crate_id
                    && crate::overlay::is_overlay_def(u.local_def)
                    && let Some((td_file, ref td_name, ref td_mod_path)) = td_shard_identity
                    && let Some((u_of, u_def)) = self.overlay.and_then(|ov| ov.get_def(u))
                    && u_of.file_id == td_file
                    && strip_raw_ident(&u_def.name) == td_name
                {
                    let base = self.resolver.cache().get_shard(u.crate_id).map_or_else(
                        || "crate".to_owned(),
                        |s| Resolver::module_path_fast(&s.view(), u_of.owning_mod),
                    );
                    let u_mod_path = if u_def.inline_mod_path.is_empty() {
                        base
                    } else {
                        format!("{base}::{}", u_def.inline_mod_path.join("::"))
                    };
                    return u_mod_path == *td_mod_path;
                }
                false
            })
    }

    /// When `unref_step` is an instantiated generic ADT `Adt<Arg0, ...>` (e.g. Rust 1.100+
    /// `core::sync::atomic::Atomic<usize>` after `rustc_next_trait_solver` normalizes
    /// `<T as Deref>::Target = AtomicUsize`), find a cfg-active same-module `DefKind::TypeAlias`
    /// that has an inherent `impl` and whose RHS matches `unref_step` (`pub type AtomicUsize = Atomic<usize>`).
    pub(super) fn find_matching_same_mod_type_alias_for_adt(
        &self,
        ty_def: GlobalDefId,
        ty_head: &str,
        unref_step: &TypeExpr,
    ) -> Option<(GlobalDefId, String, TypeExpr)> {
        if unref_step.args.is_empty() || ty_head.is_empty() {
            return None;
        }
        let match_alias_sig = |alias_name: &str, asig: &str| -> Option<Vec<TypeExpr>> {
            if alias_name.is_empty() || alias_name == ty_head || !asig.contains(ty_head) {
                return None;
            }
            let (lhs, rhs) = asig.split_once('=')?;
            let rhs_clean = rhs.trim().trim_end_matches(';').trim();
            if rhs_clean.is_empty() {
                return None;
            }
            let rhs_ty = parse_type_expr(rhs_clean)?;
            if rhs_ty.head_name() != Some(ty_head) || rhs_ty.args.len() != unref_step.args.len() {
                return None;
            }
            // Parse optional generic type params on the alias (`pub type AtomicPtr<T> = Atomic<*mut T>`).
            let mut alias_params: Vec<&str> = Vec::new();
            if let Some(lt) = lhs.find('<')
                && let Some(gt) = lhs.rfind('>')
                && lt < gt
            {
                for part in lhs[lt + 1..gt].split(',') {
                    let pname = part.trim().split([':', '=']).next().unwrap_or("").trim();
                    if !pname.is_empty() && !pname.starts_with('\'') && !pname.starts_with("const ")
                    {
                        alias_params.push(pname);
                    }
                }
            }
            let mut bound_args: Vec<Option<TypeExpr>> = vec![None; alias_params.len()];
            for (ra, ua) in rhs_ty.args.iter().zip(unref_step.args.iter()) {
                if ra == ua {
                    continue;
                }
                if !alias_params.is_empty()
                    && ra.is_raw_ptr == ua.is_raw_ptr
                    && ra.is_mut_ref == ua.is_mut_ref
                    && ra.is_ref == ua.is_ref
                    && ra.path.len() == 1
                    && !ra.is_global
                    && let Some(pidx) = alias_params.iter().position(|&p| p == ra.path[0])
                {
                    let mut inner = ua.clone();
                    if ra.is_raw_ptr || ra.is_ref {
                        inner = inner.peel_one_wrapper();
                    }
                    bound_args[pidx] = Some(inner);
                    continue;
                }
                return None;
            }
            let mut alias_args = Vec::with_capacity(bound_args.len());
            for ba in bound_args {
                alias_args.push(ba?);
            }
            Some(alias_args)
        };

        if is_overlay_def(ty_def.local_def) {
            let ov = self.overlay?;
            let (of, td_od) = ov.get_def(ty_def)?;
            let world = self.resolver.world();
            for od in &of.defs {
                if od.kind != DefKind::TypeAlias || od.inline_mod_path != td_od.inline_mod_path {
                    continue;
                }
                if !self.resolver.is_overlay_def_cfg_active(of, od) {
                    continue;
                }
                let alias_name = strip_raw_ident(&od.name);
                let has_inherent = of.impls.iter().any(|imp| {
                    imp.is_inherent
                        && imp.self_type_head == alias_name
                        && self.resolver.is_overlay_impl_cfg_active(of, imp)
                }) || world
                    .impls_for_self_ty(hash64_str(alias_name))
                    .iter()
                    .any(|r| r.trait_key == 0 && r.crate_idx() == ty_def.crate_id);
                if !has_inherent {
                    continue;
                }
                if let Some(alias_args) = match_alias_sig(alias_name, &od.signature) {
                    let mut alias_step = TypeExpr::from_path(vec![alias_name.to_owned()], false);
                    alias_step.args = alias_args;
                    alias_step.origin = Some((ty_def.crate_id, of.owning_mod));
                    return Some((of.global_def_id(od.idx), alias_name.to_owned(), alias_step));
                }
            }
            return None;
        }
        let shard = self.resolver.cache().get_shard(ty_def.crate_id)?;
        let view = shard.view();
        let defs = view.defs();
        let tdef = defs.get(ty_def.local_def as usize)?;
        let td_file = tdef.file_id;
        let td_mod = Resolver::def_owner_mod_fast(&view, ty_def.local_def);
        let world = self.resolver.world();

        let match_alias = |cidx: u32| -> Option<(GlobalDefId, String, TypeExpr)> {
            let cdef = defs.get(cidx as usize)?;
            if unpack_kind(cdef.kind_flags) != DefKind::TypeAlias {
                return None;
            }
            let alias_name = strip_raw_ident(view.def_name(cdef));
            if alias_name.is_empty() || alias_name == ty_head {
                return None;
            }
            let alias_fp = hash64_str(alias_name);
            let has_inherent = world
                .impls_for_self_ty(alias_fp)
                .iter()
                .any(|r| r.trait_key == 0 && r.crate_idx() == ty_def.crate_id);
            if !has_inherent {
                return None;
            }
            let (acfg, asig) = view.def_sig(cdef);
            if !world.is_cfg_active(ty_def.crate_id, acfg) {
                return None;
            }
            let alias_args = match_alias_sig(alias_name, asig)?;
            let mut alias_step = TypeExpr::from_path(vec![alias_name.to_owned()], false);
            alias_step.args = alias_args;
            alias_step.origin = Some((ty_def.crate_id, td_mod));
            Some((
                GlobalDefId {
                    crate_id: ty_def.crate_id,
                    local_def: cidx,
                },
                alias_name.to_owned(),
                alias_step,
            ))
        };

        if let Some(mt) = self.resolver.get_cached_mod_tree(ty_def.crate_id) {
            for (_, dids) in mt.mod_items_iter(td_mod) {
                for &cidx in dids {
                    if let Some(hit) = match_alias(cidx) {
                        return Some(hit);
                    }
                }
            }
        } else {
            for (idx, d) in defs.iter().enumerate() {
                if d.file_id == td_file
                    && unpack_kind(d.kind_flags) == DefKind::TypeAlias
                    && let Some(hit) = match_alias(idx as u32)
                {
                    return Some(hit);
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_inherent_method(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        alias_origin: Option<(u16, u32)>,
        param_env: &FnParamEnv,
        unref_step: &TypeExpr,
        ty_def: Option<GlobalDefId>,
        ty_head: &str,
        clean_method: &str,
        unresolved_placeholders: &[String],
        allow_pin_self: bool,
    ) -> Option<MethodProbeHit> {
        // 1. Live DirtyOverlay inherent impls first!
        if let Some(ov) = self.overlay {
            let mut ov_candidates = Vec::new();
            for of in ov.all_files() {
                if !self.resolver.is_overlay_file_active(of, self.overlay) {
                    continue;
                }
                for imp in &of.impls {
                    if !imp.is_inherent || imp.self_type_head != ty_head {
                        continue;
                    }
                    if let Some(td) = ty_def
                        && of.crate_id != td.crate_id
                    {
                        continue;
                    }
                    if !self.resolver.is_overlay_impl_cfg_active(of, imp) {
                        continue;
                    }
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && cd.has_self_param
                            && strip_raw_ident(&cd.name) == clean_method
                            && self.resolver.is_overlay_def_cfg_active(of, cd)
                            && (allow_pin_self || !method_sig_requires_pin_self(&cd.signature))
                        {
                            let inline_p = of
                                .defs
                                .get(imp.overlay_def_idx as usize)
                                .map(|d| d.inline_mod_path.clone())
                                .unwrap_or_default();
                            ov_candidates.push((
                                of.crate_id,
                                of.file_id,
                                of.owning_mod,
                                inline_p,
                                imp.signature.clone(),
                                of.global_def_id(cidx),
                            ));
                        }
                    }
                }
            }
            for (icid, ifile, imod, ipath, isig, mgid) in ov_candidates {
                if let Some(td) = ty_def
                    && !self.overlay_inherent_impl_matches_target_def(
                        td, icid, ifile, imod, &ipath, &isig,
                    )
                {
                    continue;
                }
                if let Some(mut subst) = self.prove_impl_applies_to_type_with_placeholders(
                    BoundScope {
                        crate_id: icid,
                        mod_id: imod,
                        inline: &ipath,
                    },
                    &isig,
                    unref_step,
                    (from_crate, from_mod, alias_origin),
                    param_env,
                    unresolved_placeholders,
                ) {
                    subst.insert("Self".to_owned(), unref_step.clone());
                    return Some(MethodProbeHit::verified(
                        mgid,
                        None,
                        unref_step.clone(),
                        subst,
                    ));
                }
            }
        }

        // 2. Indexed `world.ridx` inherent impls (`trait_key == 0`) — zero-copy FST lookup, ZERO `CrateModTree` builds!
        let world_ref = self.resolver.world();
        let has_sysroot = self.has_sysroot_core;
        let target_crate_filter = ty_def.map(|d| d.crate_id);
        let target_is_sysroot = (unref_step.is_slice() && has_sysroot)
            || target_crate_filter
                .is_some_and(|tc| matches!(world_ref.crate_name(tc), "core" | "alloc" | "std"));
        let crate_matches_target = |cid: u16| -> bool {
            if unref_step.is_slice() && has_sysroot {
                return matches!(world_ref.crate_name(cid), "core" | "alloc" | "std");
            }
            match target_crate_filter {
                None => {
                    cid == from_crate
                        || world_ref.crate_reaches(cid, from_crate)
                        || alias_origin
                            .is_some_and(|(oc, _)| cid == oc || world_ref.crate_reaches(cid, oc))
                }
                Some(tc) if cid == tc => true,
                Some(_) if target_is_sysroot => {
                    // Rust stdlib uses `#[rustc_allow_incoherent_impl]` across `core`, `alloc`, and `std`
                    // (e.g. `core::io::Error` has inherent impls in `alloc` and `std`; `str`/`[T]` in `core` & `alloc`).
                    matches!(world_ref.crate_name(cid), "core" | "alloc" | "std")
                }
                Some(_) => false,
            }
        };
        let mut method_defs_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(clean_method) {
            if kind == DefKind::Fn && crate_matches_target(cid) {
                method_defs_by_crate.entry(cid).or_default().push(ldef);
            }
        }
        let raw_method = format!("r#{clean_method}");
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(&raw_method) {
            if kind == DefKind::Fn && crate_matches_target(cid) {
                method_defs_by_crate.entry(cid).or_default().push(ldef);
            }
        }
        if method_defs_by_crate.is_empty() {
            return None;
        }

        let mut shard_candidates: Vec<(u16, u32, String, GlobalDefId)> = Vec::new();
        let mut seen_impls: FxHashSet<(u16, u32)> = FxHashSet::default();
        let td_file_mod: Option<(u16, u32)> = ty_def.and_then(|td| {
            if crate::overlay::is_overlay_def(td.local_def) {
                None
            } else {
                let sh = self.resolver.cache().get_shard(td.crate_id)?;
                let v = sh.view();
                let r = v.defs().get(td.local_def as usize)?;
                Some((r.file_id, Resolver::def_owner_mod_fast(&v, td.local_def)))
            }
        });
        let mut needs_same_crate_disambig: Option<bool> = None;

        let dyn_fp = (unref_step.is_dyn_trait
            || ty_def.is_some_and(|td| {
                self.resolver.def_kind(td, self.overlay) == Some(DefKind::Trait)
            }))
        .then(|| hash64_str(&format!("dyn {ty_head}")));
        for fp in self_ty_fps_for_head(ty_head)
            .into_iter()
            .flatten()
            .chain(dyn_fp)
        {
            for rec in world_ref.impls_for_self_ty(fp) {
                if rec.trait_key != 0 {
                    continue;
                }
                let icid = rec.crate_idx();
                let impl_idx = rec.local_def_id();
                let Some(cand_cidxs) = method_defs_by_crate.get(&icid) else {
                    continue;
                };
                if !crate_matches_target(icid) {
                    continue;
                }
                if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                    continue;
                }
                if !seen_impls.insert((icid, impl_idx)) {
                    continue;
                }
                let Some(shard) = self.resolver.cache().get_shard(icid) else {
                    continue;
                };
                let view = shard.view();
                let defs = view.defs();
                // Fast pre-filter: check `cand_cidxs` parent match BEFORE lexing `parse_impl_header(isig)`!
                // Skips >95% of `impl` blocks on large types (`[T]`, `Vec`, `str`, `Path`).
                let has_child_match = cand_cidxs.iter().any(|&cidx| {
                    defs.get(cidx as usize).is_some_and(|cdef| {
                        cdef.parent_def == impl_idx
                            && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                    })
                });
                if !has_child_match {
                    continue;
                }
                let Some(idef) = defs.get(impl_idx as usize) else {
                    continue;
                };
                if self
                    .overlay
                    .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                    || !self.is_shard_file_active(icid, idef.file_id)
                {
                    continue;
                }
                if unpack_kind(idef.kind_flags) != DefKind::Impl {
                    continue;
                }
                let (icfg, isig) = view.def_sig(idef);
                if !world_ref.is_cfg_active(icid, icfg) {
                    continue;
                }
                let hdr = parse_impl_header(isig);
                if !hdr.self_type_head.is_empty() && hdr.self_type_head != ty_head {
                    continue;
                }
                let imod = Resolver::def_owner_mod_fast(&view, impl_idx);
                if let (Some(td), Some((td_file, td_mod))) = (ty_def, td_file_mod)
                    && (icid != td.crate_id || idef.file_id != td_file || imod != td_mod)
                    && !hdr.self_type_path.is_empty()
                {
                    let disambig = icid != td.crate_id
                        || *needs_same_crate_disambig.get_or_insert_with(|| {
                            world_ref
                                .lookup_exact_symbol(ty_head)
                                .into_iter()
                                .filter(|&(cid, _, k)| {
                                    cid == td.crate_id
                                        && matches!(
                                            k,
                                            DefKind::Struct
                                                | DefKind::Enum
                                                | DefKind::Union
                                                | DefKind::TypeAlias
                                        )
                                })
                                .nth(1)
                                .is_some()
                        });
                    if disambig
                        && !self.impl_self_path_matches_adt(
                            td,
                            icid,
                            imod,
                            &[],
                            &hdr.self_type_path,
                            hdr.self_type_is_global,
                        )
                    {
                        continue;
                    }
                }
                for &cidx in cand_cidxs {
                    if let Some(cdef) = defs.get(cidx as usize)
                        && cdef.parent_def == impl_idx
                        && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                    {
                        let (ccfg, csig) = view.def_sig(cdef);
                        if world_ref.is_cfg_active(icid, ccfg)
                            && (allow_pin_self || !method_sig_requires_pin_self(csig))
                        {
                            shard_candidates.push((
                                icid,
                                imod,
                                isig.to_owned(),
                                GlobalDefId {
                                    crate_id: icid,
                                    local_def: cidx,
                                },
                            ));
                        }
                    }
                }
            }
        }

        // First try strict solver-verified match (checks generic pattern & `where` bounds).
        for (icid, imod, isig, mgid) in &shard_candidates {
            if let Some(mut subst) = self.prove_impl_applies_to_type_with_placeholders(
                BoundScope {
                    crate_id: *icid,
                    mod_id: *imod,
                    inline: &[],
                },
                isig,
                unref_step,
                (from_crate, from_mod, alias_origin),
                param_env,
                unresolved_placeholders,
            ) {
                subst.insert("Self".to_owned(), unref_step.clone());
                return Some(MethodProbeHit::verified(
                    *mgid,
                    None,
                    unref_step.clone(),
                    subst,
                ));
            }
        }

        // Only fall back when the receiver itself has NO explicit generic args (`Foo` with uninferred
        // args) AND the single impl is genuinely parameterized (NOT a concrete specialization like
        // `impl Wrap<u8>` which must NEVER match `Wrap<u16>`!).
        if shard_candidates.len() == 1 && unref_step.args.is_empty() {
            let (_, _, ref isig, mgid) = shard_candidates[0];
            let parsed = parse_full_impl(isig);
            let has_bounds = parsed
                .generics
                .type_params
                .iter()
                .any(|p| !p.bounds.is_empty())
                || !parsed.generics.where_preds.is_empty();
            let self_args_all_params = parsed.self_ty.as_ref().is_some_and(|st| {
                st.args.iter().all(|a| {
                    a.path.len() == 1
                        && parsed
                            .generics
                            .type_params
                            .iter()
                            .any(|p| p.name == a.path[0])
                })
            });
            if !has_bounds && self_args_all_params {
                let mut subst = FxHashMap::default();
                subst.insert("Self".to_owned(), unref_step.clone());
                return Some(MethodProbeHit::verified(
                    mgid,
                    None,
                    unref_step.clone(),
                    subst,
                ));
            }
        }

        None
    }

    /// Resolve inherent methods on raw pointers (`*const T` / `*mut T`) from `core::ptr`
    /// (`impl<T: ?Sized> *const T` / `impl<T: ?Sized> *mut T`, indexed under `trait_key == 0, self_ty_fp == 0`).
    fn find_raw_ptr_inherent_method(
        &mut self,
        step_ty: &TypeExpr,
        clean_method: &str,
    ) -> Option<MethodProbeHit> {
        let is_mut = step_ty.effective_outer_wrapper() == crate::sig::OuterWrapper::MutablePtr;
        let world_ref = self.resolver.world();
        let core_cids: Vec<u16> = self
            .resolver
            .sysroot_crate_ids()
            .into_iter()
            .flatten()
            .filter(|&c| matches!(world_ref.crate_name(c), "core" | "std"))
            .collect();
        if core_cids.is_empty() {
            return None;
        }
        let mut method_defs_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(clean_method) {
            if kind == DefKind::Fn && core_cids.contains(&cid) {
                method_defs_by_crate.entry(cid).or_default().push(ldef);
            }
        }
        if method_defs_by_crate.is_empty() {
            return None;
        }
        let pointee = step_ty.peel_one_wrapper();
        for rec in world_ref.impls_for_self_ty(0) {
            if rec.trait_key != 0 {
                continue;
            }
            let icid = rec.crate_idx();
            let Some(cand_cidxs) = method_defs_by_crate.get(&icid) else {
                continue;
            };
            if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                continue;
            }
            let impl_idx = rec.local_def_id();
            let Some(shard) = self.resolver.cache().get_shard(icid) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let matching_cidx = cand_cidxs.iter().copied().find(|&cidx| {
                defs.get(cidx as usize).is_some_and(|cdef| {
                    cdef.parent_def == impl_idx && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                })
            });
            let Some(cidx) = matching_cidx else {
                continue;
            };
            let Some(idef) = defs.get(impl_idx as usize) else {
                continue;
            };
            if unpack_kind(idef.kind_flags) != DefKind::Impl {
                continue;
            }
            let (icfg, isig) = view.def_sig(idef);
            if !world_ref.is_cfg_active(icid, icfg) {
                continue;
            }
            let wants_mut = isig.contains("*mut ");
            let wants_const = isig.contains("*const ");
            if !wants_mut && !wants_const {
                continue;
            }
            if (is_mut && !wants_mut) || (!is_mut && !wants_const) {
                continue;
            }
            let mut subst = FxHashMap::default();
            subst.insert("Self".to_owned(), step_ty.clone());
            subst.insert("T".to_owned(), pointee);
            return Some(MethodProbeHit::verified(
                GlobalDefId {
                    crate_id: icid,
                    local_def: cidx,
                },
                None,
                step_ty.clone(),
                subst,
            ));
        }
        None
    }

    pub(super) fn ensure_method_traits_indexed_for_crates(
        &mut self,
        clean_method: &str,
        allowed_crates: &FxHashSet<u16>,
    ) {
        let needs_work = match self.method_traits_cache.get(clean_method) {
            Some(entry) => {
                !entry.overlay_scanned
                    || allowed_crates
                        .iter()
                        .any(|c| !entry.scanned_crates.contains(c))
            }
            None => true,
        };
        if !needs_work {
            return;
        }

        let entry = self
            .method_traits_cache
            .entry(clean_method.to_owned())
            .or_default();

        // 1. Live DirtyOverlay trait methods (scanned at most once per method name).
        if !entry.overlay_scanned {
            entry.overlay_scanned = true;
            if let Some(ov) = self.overlay {
                for of in ov.all_files() {
                    if !self.resolver.is_overlay_file_active(of, self.overlay) {
                        continue;
                    }
                    for d in &of.defs {
                        if d.kind == DefKind::Fn
                            && d.has_self_param
                            && strip_raw_ident(&d.name) == clean_method
                            && self.resolver.is_overlay_def_cfg_active(of, d)
                            && let Some(pidx) = d.parent_overlay
                            && let Some(pd) = of.defs.get(pidx as usize)
                            && pd.kind == DefKind::Trait
                        {
                            entry
                                .by_trait_id
                                .insert(of.global_def_id(pidx), of.global_def_id(d.idx));
                        }
                    }
                }
            }
        }

        let missing_crates: FxHashSet<u16> = allowed_crates
            .iter()
            .copied()
            .filter(|c| !entry.scanned_crates.contains(c))
            .collect();
        if missing_crates.is_empty() {
            return;
        }
        entry.scanned_crates.extend(missing_crates.iter().copied());

        // 2. Zero-copy FST lookup restricted strictly to `missing_crates` (NEVER opens unrelated
        //    external crate shards -> eliminates ShardCache LRU thrashing on common method names!).
        let world = self.resolver.world();
        let raw_method = format!("r#{clean_method}");
        for lookup in [clean_method, raw_method.as_str()] {
            for (cid, local_def, kind) in world.lookup_exact_symbol(lookup) {
                if kind != DefKind::Fn || !missing_crates.contains(&cid) {
                    continue;
                }
                let Some(shard) = self.resolver.cache().get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let defs = view.defs();
                let Some(def) = defs.get(local_def as usize) else {
                    continue;
                };
                if self
                    .overlay
                    .is_some_and(|ov| ov.is_file_dirty(cid, def.file_id))
                {
                    continue;
                }
                if def.parent_def == u32::MAX || (def.kind_flags & DEF_FLAG_HAS_SELF_PARAM) == 0 {
                    continue;
                }
                let (cfg_id, _) = view.def_sig(def);
                if !world.is_cfg_active(cid, cfg_id) {
                    continue;
                }
                if let Some(pdef) = defs.get(def.parent_def as usize)
                    && unpack_kind(pdef.kind_flags) == DefKind::Trait
                {
                    let tgid = GlobalDefId {
                        crate_id: cid,
                        local_def: def.parent_def,
                    };
                    let mgid = GlobalDefId {
                        crate_id: cid,
                        local_def,
                    };
                    entry.by_trait_id.entry(tgid).or_insert(mgid);
                    if matches!(world.crate_name(cid), "core" | "alloc" | "std") {
                        let pname = strip_raw_ident(view.def_name(pdef)).to_owned();
                        entry.prelude_by_name.entry(pname).or_insert((tgid, mgid));
                    }
                }
            }
        }
    }

    pub(super) fn super_traits_cached(&mut self, trait_gid: GlobalDefId) -> Vec<GlobalDefId> {
        if let Some(cached) = self.super_traits_cache.get(&trait_gid) {
            return cached.clone();
        }
        // Fast skip for std leaf marker/builtin traits that never carry method-bearing super-traits.
        let cname = self.resolver.world().crate_name(trait_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std")
            && !crate::overlay::is_overlay_def(trait_gid.local_def)
            && let Some(sh) = self.resolver.cache().get_shard(trait_gid.crate_id)
            && let Some(rec) = sh.view().defs().get(trait_gid.local_def as usize)
            && matches!(
                strip_raw_ident(sh.view().def_name(rec)),
                "Sized"
                    | "MetaSized"
                    | "PointeeSized"
                    | "Destruct"
                    | "Send"
                    | "Sync"
                    | "Unpin"
                    | "Debug"
                    | "Display"
                    | "Hash"
                    | "Default"
                    | "Clone"
                    | "Drop"
                    | "PartialEq"
                    | "From"
                    | "Into"
                    | "TryFrom"
                    | "TryInto"
                    | "AsRef"
                    | "AsMut"
                    | "ToOwned"
                    | "ToString"
                    | "Extend"
                    | "IntoIterator"
                    | "Iterator"
                    | "FromIterator"
                    | "Future"
                    | "IntoFuture"
            )
        {
            self.super_traits_cache.insert(trait_gid, Vec::new());
            return Vec::new();
        }
        let supers = self.resolver.trait_super_traits(trait_gid, self.overlay);
        self.super_traits_cache.insert(trait_gid, supers.clone());
        supers
    }

    /// Bounded BFS over transitive `GlobalDefId` super-traits starting from `seeds`.
    /// When `include_seeds` is true, the seed traits themselves appear first in BFS order.
    pub(super) fn collect_super_traits_bfs(
        &mut self,
        seeds: &[GlobalDefId],
        include_seeds: bool,
        max_visited: usize,
    ) -> Vec<GlobalDefId> {
        let mut out = Vec::new();
        let mut visited: FxHashSet<GlobalDefId> = FxHashSet::default();
        let mut queue: VecDeque<GlobalDefId> = VecDeque::new();
        for &s in seeds {
            if visited.insert(s) {
                if include_seeds {
                    out.push(s);
                }
                queue.push_back(s);
            }
        }
        while let Some(cur) = queue.pop_front() {
            if visited.len() >= max_visited {
                break;
            }
            for sup in self.super_traits_cached(cur) {
                if visited.insert(sup) {
                    out.push(sup);
                    if visited.len() < max_visited {
                        queue.push_back(sup);
                    }
                }
            }
        }
        out
    }

    /// Zero-allocation fast pre-check: returns `true` iff `root_trait` (or its transitive
    /// super-traits up to depth 3) defines at least one `&self` method whose name matches
    /// `(prefix, want_fuzzy)`. Avoids expensive `SelfTy` path resolution and shard/method
    /// construction for traits like `From`/`Default`/`Clone`/`PartialEq` when no method can match.
    pub(super) fn trait_has_matching_method(
        &mut self,
        root_trait: GlobalDefId,
        prefix: &str,
        want_fuzzy: bool,
    ) -> bool {
        let mut queue: VecDeque<(GlobalDefId, u8)> = VecDeque::new();
        let mut visited: FxHashSet<GlobalDefId> = FxHashSet::default();
        queue.push_back((root_trait, 0));
        visited.insert(root_trait);

        while let Some((td, depth)) = queue.pop_front() {
            if crate::overlay::is_overlay_def(td.local_def) {
                if let Some(ov) = self.overlay
                    && let Some((of, tdef)) = ov.get_def(td)
                {
                    for cdef in of.children_of(tdef.idx) {
                        if cdef.kind == DefKind::Fn && cdef.has_self_param {
                            let cname = strip_raw_ident(&cdef.name);
                            if !cname.is_empty()
                                && Self::rank_dot_name(cname, prefix, want_fuzzy).is_some()
                            {
                                return true;
                            }
                        }
                    }
                }
            } else if let Some(sh) = self.resolver.cache().get_shard(td.crate_id) {
                let view = sh.view();
                let defs = view.defs();
                if let Some(pdef) = defs.get(td.local_def as usize) {
                    let p_file = pdef.file_id;
                    let p_end = pdef.span_start.saturating_add(pdef.span_len);
                    for cdef in defs.iter().skip(td.local_def as usize + 1) {
                        if cdef.file_id != p_file || cdef.span_start >= p_end {
                            break;
                        }
                        if cdef.parent_def == td.local_def
                            && unpack_kind(cdef.kind_flags) == DefKind::Fn
                            && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                        {
                            let cname = strip_raw_ident(view.def_name(cdef));
                            if !cname.is_empty()
                                && Self::rank_dot_name(cname, prefix, want_fuzzy).is_some()
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            if depth < 3 {
                for sup in self.super_traits_cached(td) {
                    if visited.insert(sup) {
                        queue.push_back((sup, depth + 1));
                    }
                }
            }
        }
        false
    }

    #[inline]
    pub(super) fn rank_dot_name(name: &str, prefix: &str, want_fuzzy: bool) -> Option<u8> {
        if want_fuzzy {
            crate::completion::match_dot_member_rank(name, prefix)
        } else if prefix.is_empty() || name == prefix {
            Some(0)
        } else if name.starts_with(prefix) {
            Some(1)
        } else if name
            .as_bytes()
            .get(..prefix.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(prefix.as_bytes()))
        {
            Some(2)
        } else {
            None
        }
    }

    /// Verify that an unimported trait `utd` is genuinely publicly importable from
    /// `(from_crate, from_mod, inline_path)` WITHOUT building `CrateModTree` on the common path.
    /// Rejects traits inside private or hidden (`__*`) ancestor modules (such as
    /// `anyhow::__private::not::Bool`) and unreachable transitive dependencies unless publicly
    /// re-exported from an accessible crate root.
    pub(super) fn is_unimported_trait_importable(
        &mut self,
        utd: GlobalDefId,
        tvis: Visibility,
        tname: &str,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
    ) -> bool {
        let world_ref = self.resolver.world();
        if utd.crate_id == from_crate {
            if is_overlay_def(utd.local_def) {
                let Some((of, od)) = self.overlay.and_then(|ov| ov.get_def(utd)) else {
                    return false;
                };
                let same_file_mod = of.owning_mod == from_mod;
                // Check leaf visibility first.
                let leaf_ok = match tvis {
                    Visibility::Pub | Visibility::PubCrate | Visibility::PubIn => true,
                    Visibility::PubSuper => {
                        same_file_mod
                            && (od.inline_mod_path.is_empty()
                                || inline_path.starts_with(
                                    &od.inline_mod_path[..od.inline_mod_path.len() - 1],
                                ))
                    }
                    Visibility::Private | Visibility::PubSelf => {
                        same_file_mod && inline_path.starts_with(&od.inline_mod_path)
                    }
                };
                if !leaf_ok {
                    return false;
                }
                // Check inline ancestor module visibility.
                for depth_i in 0..od.inline_mod_path.len() {
                    let mname = &od.inline_mod_path[depth_i];
                    let parent_slice = &od.inline_mod_path[..depth_i];
                    let mvis = of
                        .defs
                        .iter()
                        .find(|d| {
                            d.kind == DefKind::Module
                                && d.inline_mod_path.as_slice() == parent_slice
                                && strip_raw_ident(&d.name) == mname.as_str()
                        })
                        .map(|d| d.vis)
                        .unwrap_or(Visibility::Private);
                    let hop_ok = match mvis {
                        Visibility::Pub | Visibility::PubCrate | Visibility::PubIn => true,
                        Visibility::PubSuper => {
                            same_file_mod
                                && (parent_slice.is_empty()
                                    || inline_path
                                        .starts_with(&parent_slice[..parent_slice.len() - 1]))
                        }
                        Visibility::Private | Visibility::PubSelf => {
                            same_file_mod && inline_path.starts_with(parent_slice)
                        }
                    };
                    if !hop_ok {
                        return false;
                    }
                }
                if of.owning_mod == MOD_ROOT || same_file_mod {
                    return true;
                }
                return self.shard_ancestors_visible_same_crate(
                    from_crate,
                    of.owning_mod,
                    from_mod,
                );
            }
            let Some(sh) = self.resolver.cache().get_shard(from_crate) else {
                return false;
            };
            let view = sh.view();
            let owner_mod = Resolver::def_owner_mod_fast(&view, utd.local_def);
            let leaf_ok = match tvis {
                Visibility::Pub | Visibility::PubCrate | Visibility::PubIn => true,
                Visibility::PubSuper => {
                    let parent = if owner_mod == MOD_ROOT {
                        MOD_ROOT
                    } else {
                        Resolver::def_owner_mod_fast(&view, owner_mod)
                    };
                    parent == from_mod || self.is_shard_mod_descendant(from_crate, from_mod, parent)
                }
                Visibility::Private | Visibility::PubSelf => {
                    owner_mod == from_mod
                        || self.is_shard_mod_descendant(from_crate, from_mod, owner_mod)
                }
            };
            if leaf_ok
                && (owner_mod == MOD_ROOT
                    || self.shard_ancestors_visible_same_crate(from_crate, owner_mod, from_mod))
            {
                return true;
            }
            // Fallback: check crate-root re-export (`pub use ...::Trait` / `pub(crate) use`).
            return resolve_path_with_cache(
                self.resolver,
                self.overlay,
                &mut self.path_resolve_cache,
                from_crate,
                from_mod,
                inline_path,
                None,
                &["crate", tname],
                false,
            )
            .contains(&utd);
        }

        // Cross-crate trait: must be non-sysroot, `pub`, and reachable.
        if matches!(world_ref.crate_name(utd.crate_id), "core" | "alloc" | "std") {
            return false;
        }
        if tvis != Visibility::Pub || !world_ref.crate_reaches(utd.crate_id, from_crate) {
            return false;
        }
        let direct_dep = world_ref
            .crate_deps(from_crate)
            .iter()
            .any(|d| d.to_crate == utd.crate_id);
        let mut all_pub_non_hidden = true;
        if is_overlay_def(utd.local_def) {
            if let Some((of, od)) = self.overlay.and_then(|ov| ov.get_def(utd)) {
                for depth_i in 0..od.inline_mod_path.len() {
                    let mname = &od.inline_mod_path[depth_i];
                    if mname.starts_with("__") {
                        all_pub_non_hidden = false;
                        break;
                    }
                    let parent_slice = &od.inline_mod_path[..depth_i];
                    let mvis = of
                        .defs
                        .iter()
                        .find(|d| {
                            d.kind == DefKind::Module
                                && d.inline_mod_path.as_slice() == parent_slice
                                && strip_raw_ident(&d.name) == mname.as_str()
                        })
                        .map(|d| d.vis)
                        .unwrap_or(Visibility::Private);
                    if mvis != Visibility::Pub {
                        all_pub_non_hidden = false;
                        break;
                    }
                }
                if all_pub_non_hidden && of.owning_mod != MOD_ROOT {
                    all_pub_non_hidden =
                        self.shard_ancestors_all_pub_non_hidden(utd.crate_id, of.owning_mod);
                }
            } else {
                all_pub_non_hidden = false;
            }
        } else if let Some(sh) = self.resolver.cache().get_shard(utd.crate_id) {
            let owner_mod = Resolver::def_owner_mod_fast(&sh.view(), utd.local_def);
            if owner_mod != MOD_ROOT {
                all_pub_non_hidden =
                    self.shard_ancestors_all_pub_non_hidden(utd.crate_id, owner_mod);
            }
        } else {
            return false;
        }

        if direct_dep && all_pub_non_hidden {
            return true;
        }

        // Hidden/private ancestor module or transitive dep: only allow if publicly re-exported at
        // the crate root of a direct dependency of `from_crate`.
        let mut candidate_roots: Vec<(u16, String)> = Vec::new();
        for dep in world_ref.crate_deps(from_crate) {
            if dep.to_crate == utd.crate_id || world_ref.crate_reaches(utd.crate_id, dep.to_crate) {
                let ename = world_ref.str_at(dep.extern_name_off);
                if !ename.is_empty() && !candidate_roots.iter().any(|(c, _)| *c == dep.to_crate) {
                    candidate_roots.push((dep.to_crate, ename.to_owned()));
                }
            }
        }
        for (dep_cid, ename) in candidate_roots {
            let has_root_pub_edge = self.resolver.cache().get_shard(dep_cid).is_some_and(|sh| {
                let view = sh.view();
                view.imports().iter().any(|edge| {
                    if (edge.flags_cfg & IMPORT_FLAG_PUB) == 0
                        || !world_ref.is_cfg_active(dep_cid, import_cfg_id(edge.flags_cfg))
                    {
                        return false;
                    }
                    let is_root = edge.src_mod == MOD_ROOT
                        || ((edge.src_mod & 0x8000_0000) != 0
                            && view
                                .files()
                                .get((edge.src_mod & 0x7FFF_FFFF) as usize)
                                .is_some_and(|f| f.parent_mod_def == MOD_ROOT));
                    if !is_root {
                        return false;
                    }
                    if (edge.flags_cfg & IMPORT_FLAG_GLOB) != 0 {
                        return true;
                    }
                    let lname = if edge.alias_name != 0 {
                        strip_raw_ident(view.str_at(edge.alias_name))
                    } else {
                        let raw = view.str_at(edge.path_off);
                        strip_raw_ident(raw.rsplit("::").next().unwrap_or(raw))
                    };
                    lname == tname
                })
            });
            if has_root_pub_edge
                && resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    from_crate,
                    from_mod,
                    inline_path,
                    None,
                    &[ename.as_str(), tname],
                    false,
                )
                .contains(&utd)
            {
                return true;
            }
        }
        false
    }

    /// Lazily populate and query the per-session set of `hash64_str(name)` for every active
    /// `DirtyOverlay` trait definition AND every non-wildcard renamed import alias (`use ... as X;`).
    /// O(1) lookup after the first call in a query (zero repeated `of.defs` scans across impls).
    fn overlay_defines_trait_or_alias_hash(&mut self, name_hash: u64) -> bool {
        let Some(ov) = self.overlay else {
            return false;
        };
        if self.overlay_trait_or_alias_hashes.is_none() {
            let mut set: FxHashSet<u64> = FxHashSet::default();
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for d in &of.defs {
                    if d.kind == DefKind::Trait && self.resolver.is_overlay_def_cfg_active(of, d) {
                        set.insert(hash64_str(strip_raw_ident(&d.name)));
                    }
                }
                for (imp_idx, (_, imp)) in of.imports.iter().enumerate() {
                    if !imp.alias.is_empty()
                        && imp.alias != "_"
                        && self.resolver.is_overlay_import_cfg_active(of, imp_idx)
                    {
                        set.insert(hash64_str(strip_raw_ident(&imp.alias)));
                    }
                }
            }
            self.overlay_trait_or_alias_hashes = Some(set);
        }
        self.overlay_trait_or_alias_hashes
            .as_ref()
            .is_some_and(|s| s.contains(&name_hash))
    }

    /// Returns `true` iff any non-sysroot crate reachable from `from_crate` (or active
    /// `DirtyOverlay`) declares a `DefKind::Trait` named `trait_name` with a different
    /// `GlobalDefId` than `in_scope_gid`. Fast O(1) FST + per-session memoized check with zero
    /// shard opens so non-shadowed traits stay on the zero-overhead fast path.
    pub(super) fn has_other_reachable_non_sysroot_trait(
        &mut self,
        from_crate: u16,
        trait_name: &str,
        in_scope_gid: GlobalDefId,
    ) -> bool {
        let cache_key = (from_crate, in_scope_gid);
        if let Some(&cached) = self.other_non_sysroot_trait_cache.get(&cache_key) {
            return cached;
        }
        let world_ref = self.resolver.world();
        let mut found = false;
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(trait_name) {
            if kind != DefKind::Trait {
                continue;
            }
            let gid = GlobalDefId {
                crate_id: cid,
                local_def: ldef,
            };
            if gid == in_scope_gid {
                continue;
            }
            if matches!(world_ref.crate_name(cid), "core" | "alloc" | "std") {
                continue;
            }
            if cid == from_crate || world_ref.crate_reaches(cid, from_crate) {
                found = true;
                break;
            }
        }
        if !found
            && self.overlay_defines_trait_or_alias_hash(hash64_str(trait_name))
            && let Some(ov) = self.overlay
        {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                if of.crate_id != from_crate && !world_ref.crate_reaches(of.crate_id, from_crate) {
                    continue;
                }
                if of.defs.iter().any(|d| {
                    d.kind == DefKind::Trait
                        && strip_raw_ident(&d.name) == trait_name
                        && of.global_def_id(d.idx) != in_scope_gid
                        && self.resolver.is_overlay_def_cfg_active(of, d)
                }) {
                    found = true;
                    break;
                }
            }
        }
        self.other_non_sysroot_trait_cache.insert(cache_key, found);
        found
    }

    /// Fast zero-shard-fault filter for common canonical standard-library trait keys (`Debug`,
    /// `Display`, `Write`, `Read`, `TryFrom`, `FromIterator`, `FusedIterator`, `Drop`, `Hash`,
    /// `Deref`, etc.). Returns `true` iff `trait_key` matches a known stdlib trait name AND no
    /// reachable non-sysroot crate or live overlay defines a trait or renamed import alias with
    /// that name, allowing Steps 5a & 5b to skip sysroot trait impls without opening impl shards
    /// or resolving `std`/`core` re-export chains.
    pub(super) fn is_std_only_trait_key(&mut self, from_crate: u16, trait_key: u64) -> bool {
        let cache_key = (from_crate, trait_key);
        if let Some(&cached) = self.std_only_trait_key_cache.get(&cache_key) {
            return cached;
        }
        static KNOWN_STD_TRAIT_KEYS: std::sync::OnceLock<FxHashMap<u64, &'static str>> =
            std::sync::OnceLock::new();
        let table = KNOWN_STD_TRAIT_KEYS.get_or_init(|| {
            const NAMES: &[&str] = &[
                "Debug",
                "Display",
                "LowerHex",
                "UpperHex",
                "Binary",
                "Octal",
                "Pointer",
                "LowerExp",
                "UpperExp",
                "Write",
                "Read",
                "BufRead",
                "Seek",
                "Hash",
                "Hasher",
                "BuildHasher",
                "Deref",
                "DerefMut",
                "Index",
                "IndexMut",
                "RangeBounds",
                "SliceIndex",
                "Drop",
                "Send",
                "Sync",
                "Copy",
                "Unpin",
                "Sized",
                "UnwindSafe",
                "RefUnwindSafe",
                "Not",
                "Neg",
                "Add",
                "Sub",
                "Mul",
                "Div",
                "Rem",
                "BitAnd",
                "BitOr",
                "BitXor",
                "Shl",
                "Shr",
                "AddAssign",
                "SubAssign",
                "MulAssign",
                "DivAssign",
                "RemAssign",
                "BitAndAssign",
                "BitOrAssign",
                "BitXorAssign",
                "ShlAssign",
                "ShrAssign",
                "Any",
                "Error",
                "FusedIterator",
                "DoubleEndedIterator",
                "ExactSizeIterator",
                "TrustedLen",
                "Termination",
                "FromResidual",
                "Try",
                "Eq",
                "PartialEq",
                "Ord",
                "PartialOrd",
                "Default",
                "Clone",
                "From",
                "Into",
                "TryFrom",
                "TryInto",
                "AsRef",
                "AsMut",
                "Borrow",
                "BorrowMut",
                "ToOwned",
                "ToString",
                "Iterator",
                "IntoIterator",
                "FromIterator",
                "Extend",
                "Fn",
                "FnMut",
                "FnOnce",
                "AsyncFn",
                "AsyncFnMut",
                "AsyncFnOnce",
                "Future",
                "IntoFuture",
                "FromStr",
                "Step",
                "Pattern",
                "Allocator",
                "AllocatorNightly",
                "GlobalAlloc",
                "ToSocketAddrs",
                "AsFd",
                "AsRawFd",
                "IntoRawFd",
                "FromRawFd",
                "AsHandle",
                "AsRawHandle",
                "IntoRawHandle",
                "FromRawHandle",
                "AsSocket",
                "AsRawSocket",
                "IntoRawSocket",
                "FromRawSocket",
            ];
            let mut map = FxHashMap::default();
            for &n in NAMES {
                map.insert(hash64_str(n), n);
            }
            map
        });
        let Some(&tname) = table.get(&trait_key) else {
            self.std_only_trait_key_cache.insert(cache_key, false);
            return false;
        };
        if self.overlay_defines_trait_or_alias_hash(trait_key) {
            self.std_only_trait_key_cache.insert(cache_key, false);
            return false;
        }
        let world_ref = self.resolver.world();
        let res = !world_ref
            .lookup_exact_symbol(tname)
            .iter()
            .any(|&(cid, _, k)| {
                k == DefKind::Trait
                    && !matches!(world_ref.crate_name(cid), "core" | "alloc" | "std")
                    && (cid == from_crate || world_ref.crate_reaches(cid, from_crate))
            });
        self.std_only_trait_key_cache.insert(cache_key, res);
        res
    }

    fn shard_ancestors_all_pub_non_hidden(&self, crate_id: u16, owner_mod: u32) -> bool {
        let Some(sh) = self.resolver.cache().get_shard(crate_id) else {
            return false;
        };
        let view = sh.view();
        let defs = view.defs();
        let files = view.files();
        let mut cur = owner_mod;
        for _ in 0..32 {
            if cur == MOD_ROOT {
                return true;
            }
            let Some(rec) = defs.get(cur as usize) else {
                return false;
            };
            if unpack_kind(rec.kind_flags) == DefKind::Module {
                if unpack_vis(rec.kind_flags) != Visibility::Pub {
                    return false;
                }
                let nm = strip_raw_ident(view.def_name(rec));
                if nm.starts_with("__") {
                    return false;
                }
            }
            let next = if rec.parent_def != u32::MAX {
                rec.parent_def
            } else {
                files
                    .get(rec.file_id as usize)
                    .map_or(MOD_ROOT, |f| f.parent_mod_def)
            };
            if next == cur {
                break;
            }
            cur = next;
        }
        false
    }

    fn is_shard_mod_descendant(&self, crate_id: u16, maybe_child: u32, ancestor: u32) -> bool {
        if maybe_child == ancestor {
            return true;
        }
        if ancestor == MOD_ROOT {
            return true;
        }
        let Some(sh) = self.resolver.cache().get_shard(crate_id) else {
            return false;
        };
        let view = sh.view();
        let defs = view.defs();
        let files = view.files();
        let mut cur = maybe_child;
        for _ in 0..32 {
            if cur == ancestor {
                return true;
            }
            if cur == MOD_ROOT {
                return false;
            }
            let Some(rec) = defs.get(cur as usize) else {
                return false;
            };
            let next = if rec.parent_def != u32::MAX {
                rec.parent_def
            } else {
                files
                    .get(rec.file_id as usize)
                    .map_or(MOD_ROOT, |f| f.parent_mod_def)
            };
            if next == cur {
                break;
            }
            cur = next;
        }
        false
    }

    fn shard_ancestors_visible_same_crate(
        &self,
        crate_id: u16,
        owner_mod: u32,
        from_mod: u32,
    ) -> bool {
        let Some(sh) = self.resolver.cache().get_shard(crate_id) else {
            return false;
        };
        let view = sh.view();
        let defs = view.defs();
        let files = view.files();
        let mut cur = owner_mod;
        for _ in 0..32 {
            if cur == MOD_ROOT {
                return true;
            }
            let Some(rec) = defs.get(cur as usize) else {
                return false;
            };
            let next = if rec.parent_def != u32::MAX {
                rec.parent_def
            } else {
                files
                    .get(rec.file_id as usize)
                    .map_or(MOD_ROOT, |f| f.parent_mod_def)
            };
            if unpack_kind(rec.kind_flags) == DefKind::Module {
                let mvis = unpack_vis(rec.kind_flags);
                let ok = match mvis {
                    Visibility::Pub | Visibility::PubCrate | Visibility::PubIn => true,
                    Visibility::PubSuper => {
                        let parent = if next == MOD_ROOT {
                            MOD_ROOT
                        } else {
                            Resolver::def_owner_mod_fast(&view, next)
                        };
                        self.is_shard_mod_descendant(crate_id, from_mod, parent)
                    }
                    Visibility::Private | Visibility::PubSelf => {
                        self.is_shard_mod_descendant(crate_id, from_mod, next)
                    }
                };
                if !ok {
                    return false;
                }
            }
            if next == cur {
                break;
            }
            cur = next;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_in_scope_trait_method(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        param_env: &FnParamEnv,
        step_ty: &TypeExpr,
        unref_step: &TypeExpr,
        ty_def: Option<GlobalDefId>,
        ty_head: &str,
        clean_method: &str,
        in_scope_traits: &[(String, Option<GlobalDefId>)],
        is_top_step: bool,
        allow_pin_self: bool,
    ) -> Option<MethodProbeHit> {
        // Collect the tiny set of crates actually reachable from `in_scope_traits` (+ super-traits)
        // so we NEVER open/mmap unrelated external shards during FST lookup!
        let mut allowed_crates: FxHashSet<u16> = FxHashSet::default();
        let mut expanded_supers: Vec<Vec<GlobalDefId>> = Vec::with_capacity(in_scope_traits.len());
        let mut has_prelude_entry = false;
        for (_, trait_gid_opt) in in_scope_traits {
            if let Some(tgid) = *trait_gid_opt {
                allowed_crates.insert(tgid.crate_id);
                let supers = self.collect_super_traits_bfs(&[tgid], false, 16);
                for &sup in &supers {
                    allowed_crates.insert(sup.crate_id);
                }
                expanded_supers.push(supers);
            } else {
                has_prelude_entry = true;
                expanded_supers.push(Vec::new());
            }
        }
        if has_prelude_entry {
            for cid in self.resolver.sysroot_crate_ids().into_iter().flatten() {
                allowed_crates.insert(cid);
            }
        }

        self.ensure_method_traits_indexed_for_crates(clean_method, &allowed_crates);
        let has_any_trait_method = self
            .method_traits_cache
            .get(clean_method)
            .is_some_and(|e| !e.by_trait_id.is_empty() || !e.prelude_by_name.is_empty());
        if !has_any_trait_method {
            return None;
        }

        let mut heads_opt: Option<Vec<String>> = None;

        // Check distinct traits visibly in scope (plus transitive super-traits) at this receiver
        // step: prioritize directly-defining traits & prelude traits BEFORE sub-traits inheriting
        // a super-trait method (e.g. `Iterator::flat_map` before `Itertools: Iterator`), and
        // deduplicate by `default_method_gid` BEFORE calling `ensure_impls_loaded` so sub-traits
        // like `Itertools` never redundantly load external shards or re-run the trait solver!
        let has_by_id = self
            .method_traits_cache
            .get(clean_method)
            .is_some_and(|e| !e.by_trait_id.is_empty());
        let mut ordered_candidates: Vec<(&str, GlobalDefId, GlobalDefId, bool)> = Vec::new();
        {
            let entry = self.method_traits_cache.get(clean_method);
            for ((trait_name, trait_gid_opt), supers) in
                in_scope_traits.iter().zip(expanded_supers.iter())
            {
                if let Some(tgid) = *trait_gid_opt {
                    if !has_by_id {
                        continue;
                    }
                    if let Some(&dm) = entry.and_then(|e| e.by_trait_id.get(&tgid)) {
                        ordered_candidates.push((trait_name.as_str(), tgid, dm, false));
                    } else if let Some(dm) = supers
                        .iter()
                        .find_map(|sup| entry.and_then(|e| e.by_trait_id.get(sup).copied()))
                    {
                        ordered_candidates.push((trait_name.as_str(), tgid, dm, true));
                    }
                } else if let Some(&(tgid, dm)) =
                    entry.and_then(|e| e.prelude_by_name.get(trait_name.as_str()))
                {
                    ordered_candidates.push((trait_name.as_str(), tgid, dm, false));
                }
            }
        }
        let mut super_candidates = Vec::new();
        ordered_candidates.retain(|&c| {
            if c.3 {
                super_candidates.push(c);
                false
            } else {
                true
            }
        });
        ordered_candidates.extend(super_candidates);

        let mut matched_hits: Vec<MethodProbeHit> = Vec::new();
        let mut matched_default_methods: Vec<GlobalDefId> = Vec::new();
        for (trait_name, trait_gid, default_method_gid, _is_super) in ordered_candidates {
            // Same trait imported twice OR sub-trait inheriting an already-proved super-trait
            // method (`Itertools` inheriting `Iterator::flat_map`) can NEVER create an E0034
            // ambiguity — skip BEFORE loading shards or invoking `rustc_next_trait_solver`!
            if matched_hits.iter().any(|h| h.trait_def == Some(trait_gid))
                || matched_default_methods.contains(&default_method_gid)
            {
                continue;
            }
            // A trait method with `self: Pin<&mut Self>` / `self: Pin<&Self>` receiver can ONLY
            // be dispatched when an outer `Pin<...>` layer was peeled earlier in the autoderef
            // ladder (`allow_pin_self == true`). This prevents BOTH double-Pin self-recursion at
            // `step_idx == 0` (`Pin<P>::poll_write` on `Pin<&mut P>`) AND non-Pin false matches
            // (`Spawn<ChunksTimeout<...>>::poll_next()` matching `Stream::poll_next`).
            if (!allow_pin_self || (is_top_step && ty_head == "Pin"))
                && self
                    .resolver
                    .def_info(default_method_gid, self.overlay)
                    .is_some_and(|di| method_sig_requires_pin_self(&di.signature))
            {
                continue;
            }

            let heads = heads_opt.get_or_insert_with(|| {
                let mut h = Vec::new();
                self.collect_type_heads_with_defaults(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    unref_step,
                    &mut h,
                );
                if !ty_head.is_empty() && !h.iter().any(|x| x == ty_head) {
                    h.push(ty_head.to_owned());
                }
                h
            });

            let trait_is_sysroot = matches!(
                self.resolver.world().crate_name(trait_gid.crate_id),
                "core" | "alloc" | "std"
            );
            let trait_ty_id = self.intern_trait(trait_gid);
            self.ensure_impls_loaded(trait_ty_id, trait_name, heads, 0);
            let base_wty = self.lower_type_expr(
                from_crate,
                from_mod,
                inline_path,
                enclosing_item,
                unref_step,
                &param_env.type_params,
            );
            let candidates_wty = [
                base_wty.clone(),
                WorldTy::Ref(
                    WorldRegion::Erased,
                    Box::new(base_wty.clone()),
                    Mutability::Not,
                ),
                WorldTy::Ref(WorldRegion::Erased, Box::new(base_wty), Mutability::Mut),
            ];
            let prim_proved = trait_is_sysroot
                && candidates_wty.iter().any(|w| {
                    primitive_satisfies_std_trait(w, trait_name)
                        || self.structural_ty_satisfies_std_trait(
                            &param_env.world_clauses,
                            w,
                            trait_ty_id,
                            trait_name,
                            0,
                        )
                });

            // Blanket trait impls on `impl Trait` / `dyn Trait` receivers (e.g.
            // `impl<I: Iterator> Itertools for I {}` called on `[1, 2, 3].into_iter()` which
            // has receiver `impl Iterator<Item = i32>` -> `custom_iterator_adapter_chaining`)!
            // Run BEFORE the `trait_impl_index().is_none()` early skip because `heads` for
            // `impl Iterator` only lists `"Iterator"`, which may not load blanket impls on `I`!
            let mut proved_yes = prim_proved;
            if !proved_yes
                && (unref_step.is_impl_trait || unref_step.is_dyn_trait)
                && let Some(principal_head) = unref_step.head_name()
            {
                let mut has_blanket_match = false;
                if let Some(ov) = self.overlay {
                    'ov_blanket: for of in ov.all_files() {
                        if !self.resolver.is_overlay_file_active(of, self.overlay) {
                            continue;
                        }
                        for imp in &of.impls {
                            if imp.is_inherent
                                || imp
                                    .trait_path
                                    .as_deref()
                                    .and_then(|p| p.last().map(String::as_str))
                                    != Some(trait_name)
                                || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                            {
                                continue;
                            }
                            let parsed = parse_full_impl(&imp.signature);
                            if impl_blanket_matches_bound(&parsed, principal_head) {
                                has_blanket_match = true;
                                break 'ov_blanket;
                            }
                        }
                    }
                }
                if !has_blanket_match {
                    let trait_fp = rsym_store::hash64_str(trait_name);
                    let world_ref = self.resolver.world();
                    for &rec in world_ref.impls_for_trait(trait_fp) {
                        if rec.self_ty_fp != 0 {
                            continue;
                        }
                        let icid = rec.crate_idx();
                        if icid != from_crate && !world_ref.crate_reaches(icid, from_crate) {
                            continue;
                        }
                        if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                            continue;
                        }
                        let Some(sh) = self.resolver.cache().get_shard(icid) else {
                            continue;
                        };
                        let view = sh.view();
                        let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                            continue;
                        };
                        let (_, isig) = view.def_sig(idef);
                        let parsed = parse_full_impl(isig);
                        if impl_blanket_matches_bound(&parsed, principal_head) {
                            has_blanket_match = true;
                            break;
                        }
                    }
                }
                if has_blanket_match {
                    proved_yes = true;
                }
            }

            // Derived super-trait satisfaction (e.g. `#[derive(Parser)]` on `Opt` satisfies
            // `Parser`'s super-traits `CommandFactory` and `FromArgMatches` for method calls
            // such as `opt.try_update_from(...)`!).
            if !proved_yes
                && let Some(adt_gid) = ty_def
                && !ty_head.is_empty()
            {
                let mut derived_trait_fps: Vec<u64> = Vec::new();
                for rec in self.resolver.world().impls_for_self_ty(hash64_str(ty_head)) {
                    if rec.crate_idx() == adt_gid.crate_id
                        && rec.local_def_id() == adt_gid.local_def
                        && rec.trait_key != 0
                        && !derived_trait_fps.contains(&rec.trait_key)
                    {
                        derived_trait_fps.push(rec.trait_key);
                    }
                }
                if !derived_trait_fps.is_empty() {
                    let target_fp = hash64_str(trait_name);
                    if derived_trait_fps.contains(&target_fp) {
                        proved_yes = true;
                    } else {
                        // Check if any in-scope trait that `adt_gid` derives has `trait_gid` as a super-trait.
                        'derived_super: for (in_name, in_gid_opt) in in_scope_traits {
                            if let Some(in_gid) = *in_gid_opt
                                && derived_trait_fps.contains(&hash64_str(in_name))
                            {
                                let mut vis = FxHashSet::default();
                                let mut q = VecDeque::new();
                                vis.insert(in_gid);
                                q.push_back(in_gid);
                                while let Some(cur) = q.pop_front() {
                                    for sup in self.super_traits_cached(cur) {
                                        if sup == trait_gid {
                                            proved_yes = true;
                                            break 'derived_super;
                                        }
                                        if vis.len() < 12 && vis.insert(sup) {
                                            q.push_back(sup);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let has_world_blanket = !trait_is_sysroot
                && self
                    .resolver
                    .world()
                    .impls_for_trait(hash64_str(trait_name))
                    .first()
                    .is_some_and(|r| r.self_ty_fp == 0);
            if !proved_yes
                && !has_world_blanket
                && param_env.world_clauses.is_empty()
                && self.world.trait_impl_index(trait_ty_id).is_none()
                && self.world.as_trait_lang_item(trait_ty_id).is_none()
            {
                continue;
            }

            // Try proving `unref_step: Trait`, `&unref_step: Trait`, `&mut unref_step: Trait`!
            let mut proved_maybe = false;
            let mut proved_cand_idx: Option<usize> = None;
            if !proved_yes {
                for (ci, w) in candidates_wty.iter().enumerate() {
                    match self.prove_trait_goal_existential(
                        &param_env.world_clauses,
                        w,
                        trait_ty_id,
                    ) {
                        Some(Certainty::Yes) => {
                            proved_yes = true;
                            proved_cand_idx = Some(ci);
                            break;
                        }
                        Some(Certainty::Maybe(_)) => {
                            proved_maybe = true;
                        }
                        None => {}
                    }
                }
            }

            // When an ADT carries genuinely unbound inference placeholder arguments (e.g.
            // `let mut buf = Vec::with_capacity(1024);` / `Vec::new()` producing `Vec<T>` / `Vec<_>`
            // where `T` is NOT a rigid generic param of the enclosing function/impl and does NOT
            // resolve to a real type in scope), let `rustc_next_trait_solver` unify those slots
            // with fresh inference variables and accept ONLY a unique `Certainty::Yes` solution
            // (e.g. `impl MySqlBufMutExt for Vec<u8>`, `impl Write for Vec<u8>`).
            let mut refined_unref_step: Option<TypeExpr> = None;
            if !proved_yes
                && !proved_maybe
                && !unref_step.args.is_empty()
                && matches!(candidates_wty[0], WorldTy::Adt(..))
            {
                let mut unbound_mask: Vec<bool> = Vec::with_capacity(unref_step.args.len());
                let mut any_unbound = false;
                for arg in &unref_step.args {
                    let is_unbound = !arg.is_ref
                        && !arg.is_raw_ptr
                        && !arg.is_global
                        && arg.args.is_empty()
                        && arg.path.len() == 1
                        && (arg.path[0] == "_"
                            || (arg.path[0].len() == 1
                                && arg.path[0].as_bytes()[0].is_ascii_uppercase()
                                && !param_env.type_params.contains_key(&arg.path[0])
                                && self
                                    .resolve_type_cached(
                                        from_crate,
                                        from_mod,
                                        inline_path,
                                        enclosing_item,
                                        arg,
                                    )
                                    .is_none()));
                    any_unbound |= is_unbound;
                    unbound_mask.push(is_unbound);
                }
                if any_unbound
                    && let Some(lifted_slots) = self.prove_trait_goal_with_infer_adt_args(
                        &param_env.world_clauses,
                        &candidates_wty[0],
                        trait_ty_id,
                        &unbound_mask,
                        &param_env.param_names,
                    )
                {
                    proved_yes = true;
                    if !lifted_slots.is_empty() {
                        let mut refined = unref_step.clone();
                        for (slot_idx, slot_ty) in lifted_slots {
                            if let Some(dst) = refined.args.get_mut(slot_idx) {
                                *dst = slot_ty;
                            }
                        }
                        refined_unref_step = Some(refined);
                    }
                }
            }

            // Existential `exists<U> T: Into<U>` / `TryInto<U>` is legitimately `Maybe(Ambiguous)`
            // whenever multiple `From<T>` impls exist (including reflexive `From<T> for T`); the
            // trait method `core::convert::Into::into` / `TryInto::try_into` applies to every `Sized` receiver!
            if !proved_yes
                && proved_maybe
                && trait_is_sysroot
                && matches!(trait_name, "Into" | "TryInto")
            {
                proved_yes = true;
            }

            // Sound blanket extension trait verification (`impl<T: Bound> ExtTrait for T`, e.g.
            // `AsyncWriteExt`, `AsyncReadExt`, `StreamExt`, `FutureExt`, `ServiceExt`): when the
            // solver did not load all transitive super-bounds, verify every non-trivial bound of
            // the in-scope trait's blanket impls (`self_ty_fp == 0`) directly against `unref_step`.
            if !proved_yes && !proved_maybe && !trait_is_sysroot {
                let trait_fp = hash64_str(trait_name);
                let blanket_recs: Vec<(u16, u32)> = {
                    let wr = self.resolver.world();
                    wr.impls_for_trait(trait_fp)
                        .iter()
                        .take_while(|r| r.self_ty_fp == 0)
                        .filter(|r| {
                            wr.is_cfg_active(r.crate_idx(), r.cfg_id())
                                && (r.crate_idx() == from_crate
                                    || wr.crate_reaches(r.crate_idx(), from_crate))
                        })
                        .take(8)
                        .map(|r| (r.crate_idx(), r.local_def_id()))
                        .collect()
                };
                for (icid, ldef) in blanket_recs {
                    let Some((imod, isig)) = self.resolver.cache().get_shard(icid).and_then(|sh| {
                        let view = sh.view();
                        let idef = view.defs().get(ldef as usize)?;
                        if unpack_kind(idef.kind_flags) != DefKind::Impl {
                            return None;
                        }
                        let imod = Resolver::def_owner_mod_fast(&view, ldef);
                        let (_, sig) = view.def_sig(idef);
                        Some((imod, sig.to_owned()))
                    }) else {
                        continue;
                    };
                    let ihdr = parse_impl_header(&isig);
                    if let Some(ref tp) = ihdr.trait_path {
                        let tsegs: Vec<&str> = tp.iter().map(String::as_str).collect();
                        let rt = resolve_path_with_cache(
                            self.resolver,
                            self.overlay,
                            &mut self.path_resolve_cache,
                            icid,
                            imod,
                            &[],
                            None,
                            &tsegs,
                            ihdr.trait_is_global,
                        );
                        if !rt.is_empty() && !rt.contains(&trait_gid) {
                            continue;
                        }
                    }
                    if self.blanket_impl_satisfies_completion_bounds(
                        super::session::BoundCtx::new(
                            super::session::BoundScope::new(icid, imod, &[]),
                            super::session::BoundScope::new(from_crate, from_mod, inline_path),
                            param_env,
                        ),
                        &isig,
                        unref_step,
                        ty_def,
                    ) {
                        proved_yes = true;
                        break;
                    }
                }
            }

            // For non-sysroot parameterized traits (e.g. `tower_service::Service<Request<B>>`
            // where `impl<B: HttpBody, E> Service<Request<B>> for Route<E>` has existential `?B`
            // whose bounds weren't pre-loaded into the solver), allow concrete non-blanket override
            // matching (which still strictly proves all `SelfTy` generic bounds!).
            let try_param_trait_concrete = !proved_yes
                && !proved_maybe
                && !trait_is_sysroot
                && !ty_head.is_empty()
                && self
                    .resolver
                    .def_info(trait_gid, self.overlay)
                    .is_some_and(|ti| {
                        !parse_trait_header(&ti.signature)
                            .generics
                            .type_params
                            .is_empty()
                    })
                && {
                    let head_fps = self_ty_fps_for_head(ty_head);
                    self.resolver
                        .world()
                        .impls_for_trait(hash64_str(trait_name))
                        .iter()
                        .any(|r| {
                            r.self_ty_fp != 0
                                && head_fps.iter().flatten().any(|&fp| fp == r.self_ty_fp)
                                && self
                                    .resolver
                                    .world()
                                    .is_cfg_active(r.crate_idx(), r.cfg_id())
                        })
                };

            if !proved_yes && !proved_maybe && !try_param_trait_concrete {
                continue;
            }

            // Trait IS proved by `rustc_next_trait_solver`! Prefer a concrete impl's method override
            // (if one applies cleanly to `unref_step`), otherwise record the trait's declaration/default
            // when uniquely proved (`Certainty::Yes`).
            let eff_unref = refined_unref_step.as_ref().unwrap_or(unref_step);
            if let Some((override_gid, mut subst)) = self.find_matching_trait_impl_override(
                from_crate,
                from_mod,
                param_env,
                trait_name,
                Some(trait_gid),
                step_ty,
                eff_unref,
                ty_def,
                ty_head,
                clean_method,
            ) {
                subst.insert("Self".to_owned(), eff_unref.clone());
                let hit =
                    MethodProbeHit::verified(override_gid, Some(trait_gid), step_ty.clone(), subst);
                if !self.check_trait_ambiguity {
                    return Some(hit);
                }
                matched_default_methods.push(default_method_gid);
                matched_hits.push(hit);
                if matched_hits.len() >= 8 {
                    break;
                }
                continue;
            }

            if !proved_yes {
                continue;
            }

            let mut subst = FxHashMap::default();
            // When `&unref_step` (`ci == 1`) or `&mut unref_step` (`ci == 2`) proved the trait
            // while `unref_step` itself did NOT (e.g. `impl AsyncBufRead for &[u8]`), preserve that
            // reference layer on `Self` so methods returning `Lines<Self>` / `Take<Self>` produce
            // `Lines<&[u8]>` / `Take<&[u8]>` instead of un-reified `Lines<[u8]>`!
            let effective_self_ty = match proved_cand_idx {
                Some(1) => {
                    let mut s = unref_step.clone();
                    s.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                    s
                }
                Some(2) => {
                    let mut s = unref_step.clone();
                    s.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                    s
                }
                _ => unref_step.clone(),
            };
            subst.insert("Self".to_owned(), effective_self_ty);
            self.bind_generic_trait_default_args(
                from_crate, from_mod, param_env, trait_name, trait_gid, unref_step, ty_def,
                ty_head, &mut subst,
            );
            let hit = MethodProbeHit::verified(
                default_method_gid,
                Some(trait_gid),
                step_ty.clone(),
                subst,
            );
            if !self.check_trait_ambiguity {
                return Some(hit);
            }
            matched_default_methods.push(default_method_gid);
            matched_hits.push(hit);
            if matched_hits.len() >= 8 {
                break;
            }
        }

        if matched_hits.is_empty() {
            return None;
        }
        if matched_hits.len() == 1 {
            return matched_hits.into_iter().next();
        }
        let mut amb: Vec<GlobalDefId> = matched_hits.iter().map(|h| h.method_def).collect();
        amb.sort_unstable();
        amb.dedup();
        if amb.len() <= 1 {
            return matched_hits.into_iter().next();
        }
        let mut first = matched_hits.into_iter().next().unwrap();
        first.ambiguous_defs = amb;
        Some(first)
    }

    /// For a generic trait default method inherited by an empty `impl Trait<Args> for Type {}`
    /// block (e.g. `impl Codec<u32> for Device {}`), bind the trait's type parameters (`T -> u32`)
    /// into `subst` so Hover shows instantiated signatures and return types propagate accurately.
    #[allow(clippy::too_many_arguments)]
    fn bind_generic_trait_default_args(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        param_env: &FnParamEnv,
        trait_name: &str,
        trait_gid: GlobalDefId,
        unref_step: &TypeExpr,
        ty_def: Option<GlobalDefId>,
        ty_head: &str,
        subst: &mut FxHashMap<String, TypeExpr>,
    ) {
        let Some(tinfo) = self.resolver.def_info(trait_gid, self.overlay) else {
            return;
        };
        let thdr = parse_trait_header(&tinfo.signature);
        if thdr.generics.type_params.is_empty() {
            return;
        }
        let mut try_bind = |isig: &str, impl_subst: &FxHashMap<String, TypeExpr>| -> bool {
            let parsed = parse_full_impl(isig);
            let Some(ref trait_ty) = parsed.trait_ty else {
                return false;
            };
            if trait_ty.args.is_empty() {
                return false;
            }
            for (gp, arg) in thdr.generics.type_params.iter().zip(trait_ty.args.iter()) {
                subst.insert(gp.name.clone(), arg.substitute_params(impl_subst));
            }
            true
        };

        // 1. Check live `DirtyOverlay` impls first.
        if let Some(ov) = self.overlay {
            let mut ov_cands = Vec::new();
            for of in ov.all_files() {
                if !self.resolver.is_overlay_file_active(of, self.overlay) {
                    continue;
                }
                if !self
                    .resolver
                    .world()
                    .crate_reaches(trait_gid.crate_id, of.crate_id)
                {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.trait_head.as_deref() != Some(trait_name)
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    if !imp.self_type_head.is_empty() && imp.self_type_head != ty_head {
                        continue;
                    }
                    let inline_p = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    ov_cands.push((of.crate_id, of.owning_mod, inline_p, imp.signature.clone()));
                }
            }
            for (icid, imod, ipath, isig) in ov_cands {
                if let Some(impl_subst) = self.prove_impl_applies_to_type(
                    BoundScope {
                        crate_id: icid,
                        mod_id: imod,
                        inline: &ipath,
                    },
                    &isig,
                    unref_step,
                    (from_crate, from_mod),
                    param_env,
                ) && try_bind(&isig, &impl_subst)
                {
                    return;
                }
            }
        }

        // 2. Check concrete impls in `world.ridx`.
        let world_ref = self.resolver.world();
        let head_fps = self_ty_fps_for_head(ty_head);
        let mut cands: Vec<(u16, u32, String)> = Vec::new();
        for &rec in world_ref.impls_for_trait(hash64_str(trait_name)) {
            if rec.self_ty_fp != 0 && !head_fps.iter().flatten().any(|&fp| fp == rec.self_ty_fp) {
                continue;
            }
            let icid = rec.crate_idx();
            if rec.self_ty_fp != 0
                && let Some(td) = ty_def
                && !world_ref.crate_reaches(td.crate_id, icid)
            {
                continue;
            }
            if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                continue;
            }
            let Some(shard) = self.resolver.cache().get_shard(icid) else {
                continue;
            };
            let view = shard.view();
            let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                continue;
            };
            if unpack_kind(idef.kind_flags) != DefKind::Impl
                || self
                    .overlay
                    .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                || !self.is_shard_file_active(icid, idef.file_id)
            {
                continue;
            }
            let (icfg, isig) = view.def_sig(idef);
            if !world_ref.is_cfg_active(icid, icfg) {
                continue;
            }
            let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
            cands.push((icid, imod, isig.to_owned()));
        }
        for (icid, imod, isig) in cands {
            if let Some(impl_subst) = self.prove_impl_applies_to_type(
                BoundScope {
                    crate_id: icid,
                    mod_id: imod,
                    inline: &[],
                },
                &isig,
                unref_step,
                (from_crate, from_mod),
                param_env,
            ) && try_bind(&isig, &impl_subst)
            {
                return;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_matching_trait_impl_override(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        param_env: &FnParamEnv,
        trait_name: &str,
        trait_gid: Option<GlobalDefId>,
        step_ty: &TypeExpr,
        unref_step: &TypeExpr,
        ty_def: Option<GlobalDefId>,
        ty_head: &str,
        clean_method: &str,
    ) -> Option<(GlobalDefId, FxHashMap<String, TypeExpr>)> {
        let mut ov_non_overriding_concrete: Vec<(u16, u32, Vec<String>, String)> = Vec::new();
        // 1. Check live `DirtyOverlay` trait impls first.
        if let Some(ov) = self.overlay {
            let mut ov_cands = Vec::new();
            for of in ov.all_files() {
                if !self.resolver.is_overlay_file_active(of, self.overlay) {
                    continue;
                }
                if let Some(tg) = trait_gid
                    && !self
                        .resolver
                        .world()
                        .crate_reaches(tg.crate_id, of.crate_id)
                {
                    continue;
                }
                for imp in &of.impls {
                    if imp.trait_head.as_deref() != Some(trait_name)
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let inline_p = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    if let Some(tg) = trait_gid
                        && let Some(ref tpath) = imp.trait_path
                    {
                        let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                        let resolved = resolve_path_with_cache(
                            self.resolver,
                            self.overlay,
                            &mut self.path_resolve_cache,
                            of.crate_id,
                            of.owning_mod,
                            &inline_p,
                            None,
                            &segs,
                            imp.trait_is_global,
                        );
                        if !resolved.is_empty() && !resolved.contains(&tg) {
                            continue;
                        }
                    }
                    let mut matched_override = false;
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && cd.has_self_param
                            && strip_raw_ident(&cd.name) == clean_method
                            && self.resolver.is_overlay_def_cfg_active(of, cd)
                        {
                            matched_override = true;
                            ov_cands.push((
                                of.crate_id,
                                of.owning_mod,
                                inline_p.clone(),
                                imp.signature.clone(),
                                of.global_def_id(cidx),
                            ));
                        }
                    }
                    if !matched_override
                        && !imp.self_type_head.is_empty()
                        && imp.self_type_head == ty_head
                    {
                        ov_non_overriding_concrete.push((
                            of.crate_id,
                            of.owning_mod,
                            inline_p,
                            imp.signature.clone(),
                        ));
                    }
                }
            }
            for (icid, imod, ipath, isig, mgid) in ov_cands {
                if let Some(subst) = self.prove_impl_applies_to_type(
                    BoundScope {
                        crate_id: icid,
                        mod_id: imod,
                        inline: &ipath,
                    },
                    &isig,
                    unref_step,
                    (from_crate, from_mod),
                    param_env,
                ) {
                    return Some((mgid, subst));
                }
            }
        }

        // 2. Check concrete + blanket trait impls in `world.ridx` — zero-copy FST lookup, ZERO `CrateModTree` builds!
        let world_ref = self.resolver.world();
        let mut method_defs_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(clean_method) {
            if kind == DefKind::Fn {
                method_defs_by_crate.entry(cid).or_default().push(ldef);
            }
        }
        let raw_method = format!("r#{clean_method}");
        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(&raw_method) {
            if kind == DefKind::Fn {
                method_defs_by_crate.entry(cid).or_default().push(ldef);
            }
        }
        if method_defs_by_crate.is_empty() {
            return None;
        }

        let canonical_tkey = hash64_str(trait_name);
        let recs = world_ref.impls_for_trait(canonical_tkey);
        let head_fps = self_ty_fps_for_head(ty_head);
        let mut aliased_recs: Vec<rsym_store::ImplRecord> = Vec::new();
        if trait_gid.is_some() {
            for fp in head_fps.iter().flatten().copied() {
                for rec in world_ref.impls_for_self_ty(fp) {
                    if rec.trait_key != 0 && rec.trait_key != canonical_tkey {
                        aliased_recs.push(rec);
                    }
                }
            }
        }
        let mut concrete_cands: Vec<(u16, u32, String, GlobalDefId)> = Vec::new();
        let mut blanket_cands: Vec<(u16, u32, String, GlobalDefId)> = Vec::new();
        let mut non_overriding_concrete_impls: Vec<(u16, u32, String)> = Vec::new();

        for &rec in recs.iter().chain(aliased_recs.iter()) {
            let is_aliased_cand = rec.trait_key != canonical_tkey;
            if rec.self_ty_fp != 0 && !head_fps.iter().flatten().any(|&fp| fp == rec.self_ty_fp) {
                continue;
            }
            let icid = rec.crate_idx();
            // O(1) crate-reachability filter on concrete impls: if `ty_def` is known (e.g.
            // `alloc::vec::into_iter::IntoIter`), skip shards like `core` that cannot name `ty_def`!
            if rec.self_ty_fp != 0
                && let Some(td) = ty_def
                && !world_ref.crate_reaches(td.crate_id, icid)
            {
                continue;
            }
            let cand_cidxs_opt = method_defs_by_crate.get(&icid);
            if rec.self_ty_fp == 0 && cand_cidxs_opt.is_none() {
                continue;
            }
            if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                continue;
            }
            let Some(shard) = self.resolver.cache().get_shard(icid) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let impl_idx = rec.local_def_id();
            // Fast pre-filter: check `cand_cidxs` parent match BEFORE lexing `parse_impl_header`
            // and resolving trait paths! For concrete impls (`self_ty_fp != 0`), still track
            // non-overriding impls so owned `T` inheriting a default trait method wins over
            // autoref blanket impls (`impl<M: Trait> Trait for &M`)!
            let has_child_match = cand_cidxs_opt.is_some_and(|cand_cidxs| {
                cand_cidxs.iter().any(|&cidx| {
                    defs.get(cidx as usize).is_some_and(|cdef| {
                        cdef.parent_def == impl_idx
                            && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                    })
                })
            });
            if rec.self_ty_fp == 0 && !has_child_match {
                continue;
            }
            let Some(idef) = defs.get(impl_idx as usize) else {
                continue;
            };
            if self
                .overlay
                .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
            {
                continue;
            }
            if unpack_kind(idef.kind_flags) != DefKind::Impl {
                continue;
            }
            let (icfg, isig) = view.def_sig(idef);
            if !world_ref.is_cfg_active(icid, icfg) {
                continue;
            }
            let hdr = parse_impl_header(isig);
            if is_aliased_cand {
                let Some(ref thead) = hdr.trait_head else {
                    continue;
                };
                if thead == trait_name
                    || world_ref
                        .lookup_exact_symbol(thead)
                        .iter()
                        .any(|&(_, _, k)| k == DefKind::Trait)
                {
                    continue;
                }
            } else if hdr.trait_head.as_deref() != Some(trait_name) {
                continue;
            }
            let imod = Resolver::def_owner_mod_fast(&view, impl_idx);
            if rec.self_ty_fp != 0
                && let Some(td) = ty_def
                && !self.impl_self_path_matches_adt(
                    td,
                    icid,
                    imod,
                    &[],
                    &hdr.self_type_path,
                    hdr.self_type_is_global,
                )
            {
                continue;
            }
            if let Some(tg) = trait_gid {
                if !world_ref.crate_reaches(tg.crate_id, icid) {
                    continue;
                }
                if let Some(ref tpath) = hdr.trait_path {
                    let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                    let resolved = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        icid,
                        imod,
                        &[],
                        None,
                        &segs,
                        hdr.trait_is_global,
                    );
                    if is_aliased_cand {
                        if !resolved.contains(&tg) {
                            continue;
                        }
                    } else if !resolved.is_empty() && !resolved.contains(&tg) {
                        continue;
                    }
                } else if is_aliased_cand {
                    continue;
                }
            }
            if !has_child_match {
                if rec.self_ty_fp != 0 {
                    non_overriding_concrete_impls.push((icid, imod, isig.to_owned()));
                }
                continue;
            }
            if let Some(cand_cidxs) = cand_cidxs_opt {
                for &cidx in cand_cidxs {
                    if let Some(cdef) = defs.get(cidx as usize)
                        && cdef.parent_def == impl_idx
                        && (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0
                    {
                        let (ccfg, _) = view.def_sig(cdef);
                        if world_ref.is_cfg_active(icid, ccfg) {
                            let item = (
                                icid,
                                imod,
                                isig.to_owned(),
                                GlobalDefId {
                                    crate_id: icid,
                                    local_def: cidx,
                                },
                            );
                            if rec.self_ty_fp == 0 {
                                blanket_cands.push(item);
                            } else {
                                concrete_cands.push(item);
                            }
                        }
                    }
                }
            }
        }

        // Prefer concrete impls over blanket impls, matching Rust's receiver lookup order:
        // 1. Concrete impl overrides on `T`, `&T`, `&mut T`.
        // 2. Blanket impl overrides on exact `step_ty` (e.g. receiver is already `&M` or `Box<M>`).
        // 3. Before trying autoref (`&T`, `&mut T`) on blanket impls (`impl<M: Trait> Trait for &M`),
        //    check whether owned `T` has a direct concrete `impl Trait for T` inheriting the
        //    trait's default method — in Rust by-value `T` matches BEFORE autoref `&T`!
        let mut ref_step = unref_step.clone();
        ref_step.is_ref = true;
        ref_step.is_mut_ref = false;
        let mut mut_ref_step = unref_step.clone();
        mut_ref_step.is_ref = true;
        mut_ref_step.is_mut_ref = true;

        for (icid, imod, isig, mgid) in concrete_cands {
            for cand_ty in [unref_step, &ref_step, &mut_ref_step] {
                if let Some(subst) = self.prove_impl_applies_to_type(
                    BoundScope {
                        crate_id: icid,
                        mod_id: imod,
                        inline: &[],
                    },
                    &isig,
                    cand_ty,
                    (from_crate, from_mod),
                    param_env,
                ) {
                    return Some((mgid, subst));
                }
            }
        }
        if !blanket_cands.is_empty() {
            for (icid, imod, isig, mgid) in &blanket_cands {
                if let Some(subst) = self.prove_impl_applies_to_type(
                    BoundScope {
                        crate_id: *icid,
                        mod_id: *imod,
                        inline: &[],
                    },
                    isig,
                    step_ty,
                    (from_crate, from_mod),
                    param_env,
                ) {
                    return Some((*mgid, subst));
                }
            }
            let has_direct_concrete_impl = !step_ty.is_ref
                && (ov_non_overriding_concrete
                    .iter()
                    .any(|(icid, imod, ipath, isig)| {
                        self.prove_impl_applies_to_type(
                            BoundScope {
                                crate_id: *icid,
                                mod_id: *imod,
                                inline: ipath,
                            },
                            isig,
                            unref_step,
                            (from_crate, from_mod),
                            param_env,
                        )
                        .is_some()
                    })
                    || non_overriding_concrete_impls
                        .iter()
                        .any(|(icid, imod, isig)| {
                            self.prove_impl_applies_to_type(
                                BoundScope {
                                    crate_id: *icid,
                                    mod_id: *imod,
                                    inline: &[],
                                },
                                isig,
                                unref_step,
                                (from_crate, from_mod),
                                param_env,
                            )
                            .is_some()
                        }));
            if has_direct_concrete_impl {
                return None;
            }
            for (icid, imod, isig, mgid) in blanket_cands {
                for cand_ty in [unref_step, &ref_step, &mut_ref_step] {
                    if let Some(subst) = self.prove_impl_applies_to_type(
                        BoundScope {
                            crate_id: icid,
                            mod_id: imod,
                            inline: &[],
                        },
                        &isig,
                        cand_ty,
                        (from_crate, from_mod),
                        param_env,
                    ) {
                        return Some((mgid, subst));
                    }
                }
            }
        }
        None
    }
}

// ============================================================================
// Standalone Helper for `find_impls` Blanket & `where` Clause Filtering
// ============================================================================

/// Zero-allocation slice lookup of `impls_by_self` indices matching `self_ty_fp`.
#[inline]
fn impls_by_self_slice(world: &rsym_store::MmapWorld, self_ty_fp: u64) -> &[u32] {
    let impls = world.impls();
    let by_self = world.impls_by_self();
    let lo = by_self.partition_point(|&idx| impls[idx as usize].self_ty_fp < self_ty_fp);
    let hi = by_self[lo..].partition_point(|&idx| impls[idx as usize].self_ty_fp == self_ty_fp);
    &by_self[lo..lo + hi]
}

#[inline]
fn is_std_builtin_prefilter_skip_trait(name: &str) -> bool {
    matches!(
        name,
        "Sized"
            | "Send"
            | "Sync"
            | "Unpin"
            | "Copy"
            | "Clone"
            | "Debug"
            | "PartialEq"
            | "Eq"
            | "PartialOrd"
            | "Ord"
            | "Hash"
            | "Default"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "AsRef"
            | "AsMut"
            | "Deref"
            | "DerefMut"
            | "Drop"
            | "Any"
            | "Borrow"
            | "BorrowMut"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "ToOwned"
            | "ToString"
    )
}

/// Filter candidate trait/inherent impls for `ForType` query (`MyStruct` or `MyStruct<i32>`),
/// verifying `where` clauses and evaluating blanket impls (`impl<T: Bound> Trait for T`) via
/// `ra-ap-rustc_next_trait_solver` with cooperative cancellation, shape prefiltering, and
/// per-query bound-proof caching!
pub(crate) fn filter_and_match_impls_for_type(
    resolver: &Resolver,
    overlay: Option<&DirtyOverlay>,
    query_ty_str: &str,
    target_def: Option<GlobalDefId>,
    limit: usize,
    cancel: Option<&AtomicBool>,
) -> Vec<(u16, u32, u64, bool)> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Vec::new();
    }
    let Some(concrete_ty) = parse_type_expr(query_ty_str) else {
        return Vec::new();
    };
    let Some(head) = concrete_ty.head_name() else {
        return Vec::new();
    };
    let head_str = head.to_owned();
    let world = resolver.world();

    // Find the crate defining `head` so we can resolve `concrete_ty` in its home crate (zero `CrateModTree`).
    let (query_crate, query_mod) = if let Some(td) = target_def {
        let qmod = resolver
            .cache()
            .get_shard(td.crate_id)
            .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), td.local_def))
            .unwrap_or(MOD_ROOT);
        (td.crate_id, qmod)
    } else {
        world
            .lookup_exact_symbol(&head_str)
            .into_iter()
            .find_map(|(cid, ldef, kind)| {
                if matches!(kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                    let shard = resolver.cache().get_shard(cid)?;
                    Some((cid, Resolver::def_owner_mod_fast(&shard.view(), ldef)))
                } else {
                    None
                }
            })
            .unwrap_or((0, MOD_ROOT))
    };

    let mut session = Tier2Session::new(resolver, overlay);
    let empty_env = FnParamEnv::default();
    let mut matched: Vec<(u16, u32, u64, bool)> = Vec::new(); // (crate_id, local_def, trait_key, is_blanket)
    let mut seen: FxHashSet<(u16, u32, u64)> = FxHashSet::default();

    // 1. Direct impls on `self_ty_fp` (zero-alloc slice iteration over `impls_by_self`).
    let unwrapped_td = target_def.map(|td| resolver.unwrap_type_alias_with_overlay(td, 0, overlay));
    let unwrapped_head: Option<String> = unwrapped_td.and_then(|utd| {
        if Some(utd) == target_def {
            None
        } else {
            resolver
                .def_info(utd, overlay)
                .map(|i| strip_raw_ident(&i.name).to_owned())
                .filter(|n| !n.is_empty() && n != &head_str)
        }
    });
    let has_explicit_args = !concrete_ty.args.is_empty();
    let mut direct_fps: Vec<u64> = self_ty_fps_for_head(&head_str)
        .into_iter()
        .flatten()
        .collect();
    if let Some(ref uh) = unwrapped_head {
        for fp in self_ty_fps_for_head(uh).into_iter().flatten() {
            if !direct_fps.contains(&fp) {
                direct_fps.push(fp);
            }
        }
    }
    let all_impls = world.impls();
    'direct_outer: for fp in direct_fps {
        for &imp_idx in impls_by_self_slice(world, fp) {
            if (limit > 0 && matched.len() >= limit)
                || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
            {
                break 'direct_outer;
            }
            let rec = all_impls[imp_idx as usize];
            let cid = rec.crate_idx();
            let ldef = rec.local_def_id();
            let trait_key = rec.trait_key;
            if !world.is_cfg_active(cid, rec.cfg_id()) || !seen.insert((cid, ldef, trait_key)) {
                continue;
            }
            let Some(shard) = resolver.cache().get_shard(cid) else {
                continue;
            };
            let view = shard.view();
            let Some(def) = view.defs().get(ldef as usize) else {
                continue;
            };
            let (def_cfg, sig) = view.def_sig(def);
            if !world.is_cfg_active(cid, def_cfg) {
                continue;
            }
            let kind = unpack_kind(def.kind_flags);
            if kind != DefKind::Impl {
                if let Some(td) = target_def
                    && (cid != td.crate_id || ldef != td.local_def)
                    && unwrapped_td.is_none_or(|utd| cid != utd.crate_id || ldef != utd.local_def)
                {
                    continue;
                }
                matched.push((cid, ldef, trait_key, false));
                continue;
            }
            let hdr = parse_impl_header(sig);
            if !hdr.self_type_head.is_empty()
                && hdr.self_type_head != head_str
                && unwrapped_head.as_deref() != Some(hdr.self_type_head.as_str())
            {
                continue;
            }
            let imod = Resolver::def_owner_mod_fast(&view, ldef);
            if let Some(td) = target_def {
                let eff_td = unwrapped_td.unwrap_or(td);
                let sysroot_incoherent = matches!(world.crate_name(cid), "core" | "alloc" | "std")
                    && (matches!(world.crate_name(td.crate_id), "core" | "alloc" | "std")
                        || matches!(world.crate_name(eff_td.crate_id), "core" | "alloc" | "std"));
                if hdr.trait_head.is_none()
                    && cid != td.crate_id
                    && cid != eff_td.crate_id
                    && !sysroot_incoherent
                {
                    continue;
                }
                if !world.crate_reaches(td.crate_id, cid)
                    && !world.crate_reaches(eff_td.crate_id, cid)
                {
                    continue;
                }
                let parsed_imp = parse_full_impl(sig);
                if let Some(ref sty) = parsed_imp.self_ty {
                    let resolved_self = resolver.resolve_type_expr_with_overlay(
                        cid,
                        imod,
                        &[],
                        None,
                        sty,
                        0,
                        overlay,
                    );
                    if !resolved_self.is_empty()
                        && !resolved_self.iter().any(|&d| {
                            d == td
                                || d == eff_td
                                || resolver.unwrap_type_alias_with_overlay(d, 0, overlay) == eff_td
                        })
                    {
                        continue;
                    }
                }
            }
            if has_explicit_args
                && session
                    .prove_impl_applies_to_type(
                        BoundScope {
                            crate_id: cid,
                            mod_id: imod,
                            inline: &[],
                        },
                        sig,
                        &concrete_ty,
                        (query_crate, query_mod),
                        &empty_env,
                    )
                    .is_none()
            {
                continue;
            }
            matched.push((cid, ldef, trait_key, false));
        }
    }

    // 2. Blanket impls (`self_ty_fp == 0`): prefilter by self-type shape/head and cache repeated
    //    trait-bound proofs for `concrete_ty` across the query before running full solver proofs.
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return matched;
    }
    let blanket_indices = impls_by_self_slice(world, 0);
    let mut blanket_bound_cache: FxHashMap<GlobalDefId, bool> = FxHashMap::default();
    let mut lowered_query_wty: Option<rsym_ty::world::WorldTy> = None;
    let mut checked_blankets = 0usize;
    let mut scanned_blankets = 0usize;
    for &imp_idx in blanket_indices {
        if (limit > 0 && matched.len() >= limit)
            || checked_blankets >= 256
            || scanned_blankets >= 2048
            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            break;
        }
        let rec = all_impls[imp_idx as usize];
        if rec.trait_key == 0 {
            continue;
        }
        let cid = rec.crate_idx();
        let ldef = rec.local_def_id();
        let trait_key = rec.trait_key;
        if !world.is_cfg_active(cid, rec.cfg_id()) {
            continue;
        }
        // Only inspect workspace crates (or same crate) for blanket impls unless small repo.
        let is_ws = world
            .crates()
            .get(cid as usize)
            .is_some_and(|c| c.is_workspace != 0);
        if !is_ws && cid != query_crate {
            continue;
        }
        if !seen.insert((cid, ldef, trait_key)) {
            continue;
        }
        let Some(shard) = resolver.cache().get_shard(cid) else {
            continue;
        };
        let view = shard.view();
        let Some(def) = view.defs().get(ldef as usize) else {
            continue;
        };
        if unpack_kind(def.kind_flags) != DefKind::Impl {
            continue;
        }
        let (def_cfg, sig) = view.def_sig(def);
        if !world.is_cfg_active(cid, def_cfg) {
            continue;
        }
        scanned_blankets += 1;

        // Cheap syntactic self-type prefilter (zero solver/arena cost):
        // reject blanket impls whose self-type outer wrapper (`&T`, `*const T`, `(T, U)`, `[T]`,
        // `fn(...)`, or non-param wrapper ADT like `Box<T>`/`Arc<T>`) cannot match `concrete_ty`.
        let parsed_imp = parse_full_impl(sig);
        let Some(ref imp_sty) = parsed_imp.self_ty else {
            continue;
        };
        if (imp_sty.is_ref && !concrete_ty.is_ref)
            || (imp_sty.is_raw_ptr && !concrete_ty.is_raw_ptr)
            || (imp_sty.is_tuple() && !concrete_ty.is_tuple())
            || ((imp_sty.is_slice() || imp_sty.is_array)
                && !concrete_ty.is_slice()
                && !concrete_ty.is_array)
            || (imp_sty.is_fn_ptr() && !concrete_ty.is_fn_ptr())
        {
            continue;
        }
        let is_bare_ty_param = !imp_sty.is_ref
            && !imp_sty.is_raw_ptr
            && !imp_sty.is_tuple()
            && !imp_sty.is_slice()
            && !imp_sty.is_array
            && !imp_sty.is_fn_ptr()
            && !imp_sty.is_global
            && imp_sty.path.len() == 1
            && imp_sty.args.is_empty()
            && parsed_imp
                .generics
                .type_params
                .iter()
                .any(|gp| gp.name == imp_sty.path[0]);
        if !is_bare_ty_param
            && !imp_sty.is_ref
            && !imp_sty.is_raw_ptr
            && !imp_sty.is_tuple()
            && !imp_sty.is_slice()
            && !imp_sty.is_array
            && !imp_sty.is_fn_ptr()
        {
            let sty_head = imp_sty.head_name().unwrap_or("");
            let is_any_param = !sty_head.is_empty()
                && parsed_imp
                    .generics
                    .type_params
                    .iter()
                    .any(|gp| gp.name == sty_head);
            if !is_any_param && sty_head != head_str && unwrapped_head.as_deref() != Some(sty_head)
            {
                continue;
            }
        }

        let imod = Resolver::def_owner_mod_fast(&view, ldef);

        // Per-query bound-proof reuse for bare-param blanket impls (`impl<T: Bound> Trait for T`):
        // prove each simple 0-arg trait bound on `concrete_ty` AT MOST ONCE across the entire
        // blanket scan (avoiding repeated solver proofs of `DbInterner: AstNode` etc.).
        if is_bare_ty_param {
            let param_name = &imp_sty.path[0];
            let mut bound_failed = false;
            let inline_bounds = parsed_imp
                .generics
                .type_params
                .iter()
                .find(|gp| &gp.name == param_name)
                .map(|gp| gp.bounds.as_slice())
                .unwrap_or(&[]);
            let where_bounds_iter = parsed_imp
                .generics
                .where_preds
                .iter()
                .filter(|wp| {
                    !wp.bounded_ty.is_global
                        && wp.bounded_ty.path.len() == 1
                        && &wp.bounded_ty.path[0] == param_name
                })
                .flat_map(|wp| wp.bounds.iter());
            for b in inline_bounds.iter().chain(where_bounds_iter) {
                if !b.args.is_empty() || !b.assoc_bindings.is_empty() {
                    continue;
                }
                let Some(bhead) = b.head_name() else {
                    continue;
                };
                if is_std_builtin_prefilter_skip_trait(bhead) {
                    continue;
                }
                let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                let resolved =
                    session.resolve_path_cached(cid, imod, &[], None, &segs, b.is_global);
                let Some(bound_tr_gid) = resolved.into_iter().find_map(|d| {
                    let u = session.unwrap_type_alias_cached(d);
                    (resolver.def_kind(u, overlay) == Some(DefKind::Trait)).then_some(u)
                }) else {
                    continue;
                };
                let ok = if let Some(&cached) = blanket_bound_cache.get(&bound_tr_gid) {
                    cached
                } else {
                    let tr_name = resolver
                        .def_info(bound_tr_gid, overlay)
                        .map(|i| i.name)
                        .unwrap_or_else(|| bhead.to_owned());
                    let proven = if overlay.is_none()
                        && world.impls_for_trait(hash64_str(&tr_name)).is_empty()
                    {
                        false
                    } else {
                        let wty = lowered_query_wty.get_or_insert_with(|| {
                            session.lower_type_expr(
                                query_crate,
                                query_mod,
                                &[],
                                None,
                                &concrete_ty,
                                &empty_env.type_params,
                            )
                        });
                        let wty_cloned = wty.clone();
                        let tid = session.intern_trait(bound_tr_gid);
                        let mut heads = Vec::new();
                        collect_type_heads(&concrete_ty, &mut heads);
                        session.ensure_impls_loaded(tid, &tr_name, &heads, 0);
                        matches!(
                            session.prove_trait_goal_checked(
                                &empty_env.world_clauses,
                                &wty_cloned,
                                tid,
                                &[],
                            ),
                            super::session::SolverOutcome::Done(true)
                        )
                    };
                    blanket_bound_cache.insert(bound_tr_gid, proven);
                    proven
                };
                if !ok {
                    bound_failed = true;
                    break;
                }
            }
            if bound_failed {
                continue;
            }
        }

        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        checked_blankets += 1;
        if session
            .prove_impl_applies_to_type(
                BoundScope {
                    crate_id: cid,
                    mod_id: imod,
                    inline: &[],
                },
                sig,
                &concrete_ty,
                (query_crate, query_mod),
                &empty_env,
            )
            .is_some()
        {
            matched.push((cid, ldef, trait_key, true));
        }
    }

    matched
}

/// Return `true` iff a method signature declares an arbitrary `self: Pin<...>` receiver
/// (e.g. `fn poll_write(self: Pin<&mut Self>, ...)` or `fn poll<F: Fn()>(mut self: core::pin::Pin<&mut Self>, ...)`).
fn method_sig_requires_pin_self(sig: &str) -> bool {
    let bytes = sig.as_bytes();
    let mut i = 0usize;
    let mut angle = 0i32;
    let mut paren_in_gen = 0i32;
    let mut open_pos = None;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => angle += 1,
            b'>' if angle > 0 && !(i > 0 && bytes[i - 1] == b'-') => angle -= 1,
            b'(' if angle == 0 => {
                open_pos = Some(i);
                break;
            }
            b'(' => paren_in_gen += 1,
            b')' if paren_in_gen > 0 => paren_in_gen -= 1,
            _ => {}
        }
        i += 1;
    }
    let Some(open) = open_pos else {
        return false;
    };
    // Slice first parameter up to top-level `,` or `)` (respecting `<>()[]`).
    let rest = &sig[open + 1..];
    let rbytes = rest.as_bytes();
    let mut end = rbytes.len();
    let mut d_angle = 0i32;
    let mut d_paren = 0i32;
    let mut d_brack = 0i32;
    for (j, &b) in rbytes.iter().enumerate() {
        match b {
            b'<' => d_angle += 1,
            b'>' if d_angle > 0 && !(j > 0 && rbytes[j - 1] == b'-') => d_angle -= 1,
            b'(' => d_paren += 1,
            b')' => {
                if d_paren == 0 && d_angle == 0 && d_brack == 0 {
                    end = j;
                    break;
                }
                d_paren = (d_paren - 1).max(0);
            }
            b'[' => d_brack += 1,
            b']' => d_brack = (d_brack - 1).max(0),
            b',' if d_angle == 0 && d_paren == 0 && d_brack == 0 => {
                end = j;
                break;
            }
            _ => {}
        }
    }
    let first_param = rest[..end].trim();
    let Some((lhs, rhs)) = first_param.split_once(':') else {
        return false;
    };
    let lhs_ident = lhs.split_whitespace().last().unwrap_or("");
    if lhs_ident != "self" {
        return false;
    }
    crate::sig::parse_type_expr(rhs.trim()).is_some_and(|ty| {
        ty.effective_outer_wrapper() == crate::sig::OuterWrapper::None
            && ty.head_name() == Some("Pin")
    })
}

#[cfg(test)]
mod tests {
    use super::probe_counters;
    use crate::{DirtyOverlay, NavEngine};
    use rsym_index::{IndexOptions, index_workspace};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("rsym-probe-test-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn dirty_overlay_skips_std_only_trait_impls_in_o1_without_losing_user_traits() {
        let dir = TempDir::new("std-skip-counters");
        let ws = dir.0.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"probe_perf\"\nversion = \"0.1.0\"\nedition = \"2018\"\n",
        )
        .unwrap();
        let lib_rs = ws.join("src/lib.rs");
        let base_src = r#"use std::ops::{Deref, DerefMut};
use std::borrow::{Borrow, BorrowMut};
use std::hash::Hash;
use std::fmt;
use std::io;
use std::iter;

mod ext {
    pub trait LocalExt {
        fn push_ext(&self) {}
    }
}

pub struct MyVec<T>(Vec<T>);
impl<T> MyVec<T> {
    pub fn push_one(&self) {}
}
impl<T> Drop for MyVec<T> { fn drop(&mut self) {} }
impl<T> Deref for MyVec<T> { type Target = [T]; fn deref(&self) -> &[T] { &self.0 } }
impl<T> DerefMut for MyVec<T> { fn deref_mut(&mut self) -> &mut [T] { &mut self.0 } }
impl<T> std::convert::TryFrom<&[T]> for MyVec<T> { type Error = (); fn try_from(_: &[T]) -> Result<Self, ()> { Err(()) } }
impl<T> iter::FromIterator<T> for MyVec<T> { fn from_iter<I: IntoIterator<Item = T>>(_: I) -> Self { MyVec(Vec::new()) } }
impl<T> fmt::Debug for MyVec<T> { fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result { Ok(()) } }
impl io::Write for MyVec<u8> { fn write(&mut self, b: &[u8]) -> io::Result<usize> { Ok(b.len()) } fn flush(&mut self) -> io::Result<()> { Ok(()) } }
impl<T> ext::LocalExt for MyVec<T> {}

pub fn use_vec(v: &MyVec<u8>) {
    v.push_
}
"#;
        fs::write(&lib_rs, base_src).unwrap();

        let world_p = ws.join(".rsym/world.ridx");
        let shards_dir = dir.0.join("shards");
        index_workspace(&IndexOptions {
            manifest_path: ws.join("Cargo.toml"),
            world_path: world_p.clone(),
            shards_dir,
            include_std: true,
            threads: 2,
            ..Default::default()
        })
        .unwrap();

        let engine = NavEngine::open(&world_p).unwrap();
        let dirty_src = format!("{base_src}// dirty edit\n");
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_rs, Arc::from(dirty_src.as_str()))
                .unwrap(),
        );
        let off = (dirty_src.find("v.push_").unwrap() + "v.push_".len()) as u32;

        probe_counters::reset();
        let res = engine
            .complete_with_overlay_cancel(&lib_rs, off, Some(&dirty_src), Some(&ov), 64, None)
            .unwrap();
        let c = probe_counters::snapshot();

        let labels: Vec<&str> = res.items.iter().map(|i| i.label.as_str()).collect();
        assert!(
            labels.contains(&"push_one"),
            "inherent method must remain present: {labels:?}"
        );
        assert!(
            labels.contains(&"push_ext"),
            "unimported non-sysroot trait method must still be discovered: {labels:?}"
        );
        assert!(
            c.overlay_unimp_std_skipped >= 5,
            "Drop/TryFrom/FromIterator/Debug/Write in DirtyOverlay must be skipped in O(1), counters={c:?}"
        );
        assert_eq!(
            c.overlay_unimp_inspected, 1,
            "ONLY the non-sysroot `ext::LocalExt` trait should consume overlay unimported inspection budget, counters={c:?}"
        );
        assert_eq!(
            c.unimported_hits, 1,
            "expected exactly 1 unimported hit (ext::LocalExt), counters={c:?}"
        );
    }

    #[test]
    fn pin_self_inherent_method_on_bounded_generic_impl() {
        let dir = TempDir::new("pin_self_bounded_impl");
        let ws = dir.0.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"pin_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let lib_rs = ws.join("src/lib.rs");
        let src = r#"
mod unrelated_alias {
    // Regression guard: an unimported single-letter `type W = ...` in another module/crate
    // must NEVER hijack the caller's generic type param `W: AsyncWrite` via FST alias fallback!
    #[allow(dead_code)]
    pub type W = (u32, u8);
}

mod async_write {
    use std::ops::DerefMut;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    pub trait AsyncWrite {
        fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()>;
    }

    impl<T: ?Sized + AsyncWrite + Unpin> AsyncWrite for &mut T {
        fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            Pin::new(&mut **self.get_mut()).poll_flush(cx)
        }
    }

    impl<P> AsyncWrite for Pin<P>
    where
        P: DerefMut + Unpin,
        P::Target: AsyncWrite,
    {
        fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            self.get_mut().as_mut().poll_flush(cx)
        }
    }
}

mod util {
    use crate::async_write::AsyncWrite;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    pin_project! {
        pub struct BufWriter<W> {
            #[pin]
            pub(super) inner: W,
        }
    }

    impl<W: AsyncWrite> BufWriter<W> {
        fn flush_buf(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
        pub fn get_pin_mut(self: Pin<&mut Self>) -> Pin<&mut W> {
            self.project().inner
        }
    }

    impl<W: AsyncWrite> AsyncWrite for BufWriter<W> {
        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            let _ = self.as_mut().flush_buf(cx);
            self.get_pin_mut().poll_flush(cx)
        }
    }
}
"#;
        fs::write(&lib_rs, src).unwrap();
        let world_p = ws.join(".rsym/world.ridx");
        index_workspace(&IndexOptions {
            manifest_path: ws.join("Cargo.toml"),
            world_path: world_p.clone(),
            shards_dir: dir.0.join("shards"),
            include_std: true,
            threads: 2,
            ..Default::default()
        })
        .unwrap();
        let engine = NavEngine::open(&world_p).unwrap();
        let off_flush = (src.find("flush_buf(cx)").unwrap() + 1) as u32;
        let defs_flush = engine.goto_def_at_offset(&lib_rs, off_flush, None).unwrap();
        assert!(
            defs_flush.iter().any(|d| d.name == "flush_buf"),
            "flush_buf must resolve: {defs_flush:?}"
        );
        let off_gpm = (src.find("get_pin_mut().poll_flush").unwrap() + 1) as u32;
        let defs_gpm = engine.goto_def_at_offset(&lib_rs, off_gpm, None).unwrap();
        assert!(
            defs_gpm.iter().any(|d| d.name == "get_pin_mut"),
            "get_pin_mut must resolve: {defs_gpm:?}"
        );
        let off_pf =
            (src.find("get_pin_mut().poll_flush").unwrap() + "get_pin_mut().".len() + 1) as u32;
        let defs_pf = engine.goto_def_at_offset(&lib_rs, off_pf, None).unwrap();
        assert!(
            defs_pf.iter().any(|d| d.name == "poll_flush"),
            "poll_flush must resolve: {defs_pf:?}"
        );
    }
}
