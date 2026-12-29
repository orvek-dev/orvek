//! Completion and impl-block trait bound verification (local traits, Copy, Clone, Display, Debug).

use super::*;

impl<'r> Tier2Session<'r> {
    /// Lightweight conservative check for dot-completion inherent `impl` blocks:
    /// fast-returns `true` for non-generic / unbounded impls; only returns `false` when a
    /// concrete specialized type arg mismatches or a verified standard trait bound (auto trait /
    /// negative impl) is definitively proved `BoundResult::Unsatisfied`.
    pub(in crate::tier2) fn impl_satisfies_completion_bounds(
        &mut self,
        ctx: BoundCtx<'_>,
        impl_sig: &str,
        concrete_ty: &TypeExpr,
        concrete_adt_def: Option<GlobalDefId>,
    ) -> bool {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: inline_path,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: query_crate,
            mod_id: query_mod,
            inline: query_inline_path,
        } = ctx.query_scope;
        let _ = (
            impl_crate,
            impl_mod,
            inline_path,
            query_crate,
            query_mod,
            query_inline_path,
        );
        if (!impl_sig.contains('<') && !impl_sig.contains("where")) || concrete_ty.args.is_empty() {
            return true;
        }
        let parsed = parse_full_impl(impl_sig);
        let Some(impl_self_ty) = parsed.self_ty.as_ref() else {
            return true;
        };
        let impl_param_set: FxHashSet<String> = parsed
            .generics
            .type_params
            .iter()
            .map(|p| p.name.clone())
            .collect();
        let has_any_bound = parsed
            .generics
            .type_params
            .iter()
            .any(|gp| !gp.bounds.is_empty())
            || parsed
                .generics
                .where_preds
                .iter()
                .any(|wp| !wp.bounds.is_empty());
        let has_specialized_arg = impl_self_ty
            .args
            .iter()
            .any(|a| !(a.path.len() == 1 && !a.is_global && impl_param_set.contains(&a.path[0])));
        if !has_any_bound && !has_specialized_arg {
            return true;
        }

        // Pad omitted ADT defaults if the impl signature has more args (e.g. `Vec<T, A>`),
        // reusing `concrete_adt_def` from the caller to avoid constructing `CrateModTree(alloc/std)`.
        let mut padded_concrete;
        let eff_concrete = if impl_self_ty.args.len() > concrete_ty.args.len()
            && !concrete_ty.is_tuple()
            && !concrete_ty.is_slice()
        {
            padded_concrete = concrete_ty.clone();
            let adt_gid_opt = concrete_adt_def.or_else(|| {
                self.resolve_type_cached(impl_crate, impl_mod, inline_path, None, impl_self_ty)
                    .map(|(_, g)| g)
            });
            if let Some(adt_gid) = adt_gid_opt {
                self.intern_adt(adt_gid);
                if let Some(entry) = self.adt_defaults.get(&adt_gid).cloned() {
                    let orig_len = padded_concrete.args.len();
                    for def_ty in entry
                        .defaults
                        .iter()
                        .skip(orig_len)
                        .take(impl_self_ty.args.len().saturating_sub(orig_len))
                        .flatten()
                    {
                        padded_concrete.args.push(def_ty.clone());
                    }
                }
            }
            &padded_concrete
        } else {
            concrete_ty
        };

        let mut subst = FxHashMap::default();
        let unref_impl_self;
        let eff_impl_self = if impl_self_ty.is_ref && !eff_concrete.is_ref {
            let mut stripped = impl_self_ty.clone();
            stripped.is_ref = false;
            stripped.is_mut_ref = false;
            stripped.outer_wrapper = OuterWrapper::None;
            unref_impl_self = stripped;
            &unref_impl_self
        } else {
            impl_self_ty
        };
        if !unify_type_pattern(eff_impl_self, eff_concrete, &impl_param_set, &mut subst) {
            // Only reject on concrete mismatch when arities matched (never reject partial wildcards).
            return eff_impl_self.args.len() != eff_concrete.args.len();
        }
        if !has_any_bound {
            return true;
        }

        for gp in &parsed.generics.type_params {
            if gp.bounds.is_empty() {
                continue;
            }
            let Some(actual) = subst.get(&gp.name) else {
                continue;
            };
            if crate::tier2::helpers::contains_wildcard(actual) {
                continue;
            }
            for b in &gp.bounds {
                if self.check_completion_trait_bound(ctx, b, actual, &subst)
                    == BoundResult::Unsatisfied
                {
                    return false;
                }
            }
        }
        for wp in &parsed.generics.where_preds {
            let actual = wp.bounded_ty.substitute_params(&subst);
            if crate::tier2::helpers::contains_wildcard(&actual) {
                continue;
            }
            for b in &wp.bounds {
                if self.check_completion_trait_bound(ctx, b, &actual, &subst)
                    == BoundResult::Unsatisfied
                {
                    return false;
                }
            }
        }
        true
    }

    /// Sound positive check for blanket extension trait completion (`impl<T: Bound> ExtTrait for T`,
    /// e.g. `AsyncWriteExt`, `AsyncReadExt`, `StreamExt`, `FutureExt`, `ServiceExt`, `Itertools`).
    /// Returns `true` ONLY when `impl_sig` is a bare type-param blanket `impl<P: ...> Trait for P`
    /// and EVERY non-trivial trait bound on `P` is positively proved on `concrete_ty`.
    pub(in crate::tier2) fn blanket_impl_satisfies_completion_bounds(
        &mut self,
        ctx: BoundCtx<'_>,
        impl_sig: &str,
        concrete_ty: &TypeExpr,
        concrete_adt_def: Option<GlobalDefId>,
    ) -> bool {
        if parse_impl_header(impl_sig).is_negative {
            return false;
        }
        let parsed = parse_full_impl(impl_sig);
        let Some(impl_self_ty) = parsed.self_ty.as_ref() else {
            return false;
        };
        if impl_self_ty.is_global
            || impl_self_ty.path.len() != 1
            || !impl_self_ty.args.is_empty()
            || impl_self_ty.effective_outer_wrapper() != OuterWrapper::None
        {
            return false;
        }
        let self_param = impl_self_ty.path[0].as_str();
        if !parsed
            .generics
            .type_params
            .iter()
            .any(|gp| gp.name == self_param)
        {
            return false;
        }

        // Collect all non-trivial trait bounds constraining `self_param`.
        // Reject if any other type param or compound `where` subject (`Option<T>: Foo`,
        // `&'a T: IntoIterator`, `T::Target: AsyncRead`, `U: Bar`) carries an unchecked bound!
        let mut bounds: Vec<&ParsedTraitBound> = Vec::new();
        let is_trivial_bound = |b: &ParsedTraitBound| -> bool {
            let h = b.trait_path.last().map(String::as_str).unwrap_or("");
            h.is_empty()
                || h.starts_with('\'')
                || matches!(
                    h,
                    "Sized"
                        | "?Sized"
                        | "Send"
                        | "Sync"
                        | "Unpin"
                        | "Destruct"
                        | "MetaSized"
                        | "PointeeSized"
                )
        };
        for gp in &parsed.generics.type_params {
            if gp.name == self_param {
                for b in &gp.bounds {
                    if !is_trivial_bound(b) {
                        bounds.push(b);
                    }
                }
            } else if gp.bounds.iter().any(|b| !is_trivial_bound(b)) {
                return false;
            }
        }
        for wp in &parsed.generics.where_preds {
            if !wp.bounded_ty.is_global
                && wp.bounded_ty.path.len() == 1
                && wp.bounded_ty.path[0] == self_param
                && wp.bounded_ty.effective_outer_wrapper() == OuterWrapper::None
            {
                for b in &wp.bounds {
                    if !is_trivial_bound(b) {
                        bounds.push(b);
                    }
                }
            } else if wp.bounds.iter().any(|b| !is_trivial_bound(b)) {
                return false;
            }
        }
        if bounds.is_empty() {
            // Unconstrained blanket (`impl<T> MyExt for T`): allow only for non-sysroot crates.
            let cname = self.resolver.world().crate_name(ctx.impl_scope.crate_id);
            return !matches!(cname, "core" | "alloc" | "std");
        }

        let mut subst = FxHashMap::default();
        subst.insert(self_param.to_owned(), concrete_ty.clone());
        let impl_param_names: FxHashSet<&str> = parsed
            .generics
            .type_params
            .iter()
            .map(|gp| gp.name.as_str())
            .collect();
        for b in bounds {
            // Never bypass associated-type equality bounds (`T: Source<Item = u32>`),
            // concrete generic trait args (`T: From<u32>`), or self-referential args (`T: Foo<T>`);
            // allow only bare trait bounds (`W: AsyncWrite`, `S: Stream`) or distinct unconstrained
            // existential impl-param args (`T: Service<Req>` where `Req != T`).
            let has_concrete_arg = b.args.iter().any(|a| {
                !(a.path.len() == 1
                    && !a.is_global
                    && a.args.is_empty()
                    && a.effective_outer_wrapper() == OuterWrapper::None
                    && a.path[0] != self_param
                    && impl_param_names.contains(a.path[0].as_str()))
            });
            if !b.assoc_bindings.is_empty() || has_concrete_arg {
                return false;
            }
            if !self.ty_positively_implements_bound_for_blanket(
                ctx,
                b,
                concrete_ty,
                concrete_adt_def,
                &subst,
                0,
            ) {
                return false;
            }
        }
        true
    }

    fn ty_positively_implements_bound_for_blanket(
        &mut self,
        ctx: BoundCtx<'_>,
        bound: &ParsedTraitBound,
        actual: &TypeExpr,
        actual_adt_def: Option<GlobalDefId>,
        subst: &FxHashMap<String, TypeExpr>,
        depth: u8,
    ) -> bool {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: inline_path,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: query_crate,
            mod_id: query_mod,
            inline: query_inline_path,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        if depth > 3 {
            return false;
        }
        let Some(bhead_raw) = bound.trait_path.last().map(String::as_str) else {
            return false;
        };
        let bhead = strip_raw_ident(bhead_raw);
        if bhead.is_empty() {
            return false;
        }
        if matches!(
            bhead,
            "Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce"
        ) {
            let inner = actual.peel_smart_ptr();
            if inner.is_callable_sig() {
                return true;
            }
            if !inner.is_global
                && inner.path.len() == 1
                && inner.effective_outer_wrapper() == OuterWrapper::None
                && let Some(bs) = param_env.bounds_by_param.get(&inner.path[0])
            {
                return bs.iter().any(|pb| {
                    pb.trait_path.last().is_some_and(|n| {
                        matches!(
                            strip_raw_ident(n),
                            "Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce"
                        )
                    })
                });
            }
            return false;
        }
        match bhead {
            "Display" => {
                return self.check_display_bound(
                    actual,
                    query_crate,
                    query_mod,
                    query_inline_path,
                    param_env,
                    0,
                ) == BoundResult::Satisfied;
            }
            "Iterator" => {
                return self.check_iterator_bound(actual, &bound.assoc_bindings, subst, ctx, 0)
                    == BoundResult::Satisfied;
            }
            "IntoIterator" => {
                return self.check_into_iterator_bound(
                    actual,
                    &bound.assoc_bindings,
                    subst,
                    ctx,
                    0,
                ) == BoundResult::Satisfied;
            }
            _ => {}
        }

        if (actual.is_impl_trait || actual.is_dyn_trait)
            && actual
                .head_name()
                .is_some_and(|h| strip_raw_ident(h) == bhead)
        {
            return true;
        }
        let resolved_bound_trait: Option<GlobalDefId> = {
            let bsegs: Vec<&str> = bound.trait_path.iter().map(String::as_str).collect();
            let hits = resolve_path_with_cache(
                self.resolver,
                self.overlay,
                &mut self.path_resolve_cache,
                impl_crate,
                impl_mod,
                inline_path,
                None,
                &bsegs,
                bound.is_global,
            );
            (hits.len() == 1).then(|| hits[0])
        };

        if !actual.is_global
            && actual.path.len() == 1
            && actual.effective_outer_wrapper() == OuterWrapper::None
            && let Some(bs) = param_env.bounds_by_param.get(&actual.path[0])
        {
            if bs.iter().any(|pb| {
                pb.trait_path
                    .last()
                    .is_some_and(|n| strip_raw_ident(n) == bhead)
            }) {
                return true;
            }
            // Also check transitive supertraits of `param_env` bounds (e.g. `T: AsyncBufRead`
            // satisfies `AsyncRead`, `T: FusedStream` satisfies `Stream`).
            if let Some(bt_gid) = resolved_bound_trait {
                let mut vis: FxHashSet<GlobalDefId> = FxHashSet::default();
                let mut q: std::collections::VecDeque<GlobalDefId> =
                    std::collections::VecDeque::new();
                for pb in bs {
                    let psegs: Vec<&str> = pb.trait_path.iter().map(String::as_str).collect();
                    let hits = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        query_crate,
                        query_mod,
                        query_inline_path,
                        None,
                        &psegs,
                        pb.is_global,
                    );
                    for g in hits {
                        if g == bt_gid {
                            return true;
                        }
                        if vis.insert(g) {
                            q.push_back(g);
                        }
                    }
                }
                while let Some(cur) = q.pop_front() {
                    for sup in self.super_traits_cached(cur) {
                        if sup == bt_gid {
                            return true;
                        }
                        if vis.len() < 16 && vis.insert(sup) {
                            q.push_back(sup);
                        }
                    }
                }
            }
        }

        let actual_head = actual.head_name().unwrap_or("");
        if actual_head.is_empty() || actual_head == "(tuple)" || actual_head == "_" {
            return false;
        }
        let bkey = hash64_str(bhead);

        let concrete_args_compatible = |isig: &str| -> bool {
            let pf = parse_full_impl(isig);
            let Some(ref iself) = pf.self_ty else {
                return true;
            };
            if iself.args.is_empty() || actual.args.is_empty() {
                return true;
            }
            let iparams: FxHashSet<&str> = pf
                .generics
                .type_params
                .iter()
                .map(|gp| gp.name.as_str())
                .collect();
            for (iarg, aarg) in iself.args.iter().zip(actual.args.iter()) {
                let is_iparam = !iarg.is_global
                    && iarg.path.len() == 1
                    && iarg.args.is_empty()
                    && iarg.effective_outer_wrapper() == OuterWrapper::None
                    && iparams.contains(iarg.path[0].as_str());
                if is_iparam {
                    continue;
                }
                // Concrete impl arg (e.g. `impl AsyncWrite for Vec<u8>`): reject mismatched
                // concrete actual args like `Vec<String>`!
                let ih = iarg.head_name().unwrap_or("");
                let ah = aarg.head_name().unwrap_or("");
                if !ih.is_empty()
                    && !ah.is_empty()
                    && ih != "_"
                    && ah != "_"
                    && !param_env.is_type_param(ah)
                    && ih != ah
                {
                    return false;
                }
            }
            true
        };

        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if !imp.is_inherent
                        && imp.self_type_head == actual_head
                        && imp.trait_head.as_deref() == Some(bhead)
                        && self.resolver.is_overlay_impl_cfg_active(of, imp)
                        && !parse_impl_header(&imp.signature).is_negative
                        && concrete_args_compatible(&imp.signature)
                    {
                        return true;
                    }
                }
            }
        }

        let world_ref = self.resolver.world();
        for fp in self_ty_fps_for_head(actual_head).into_iter().flatten() {
            for rec in world_ref.impls_for_self_ty(fp) {
                if rec.trait_key != bkey
                    || !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                    || !world_ref.crate_reaches(rec.crate_idx(), query_crate)
                {
                    continue;
                }
                let icid = rec.crate_idx();
                let Some(sh) = self.resolver.cache().get_shard(icid) else {
                    continue;
                };
                let view = sh.view();
                let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                    continue;
                };
                let (_, isig) = view.def_sig(idef);
                let hdr = parse_impl_header(isig);
                if hdr.is_negative {
                    continue;
                }
                if !concrete_args_compatible(isig) {
                    continue;
                }
                if let Some(bt_gid) = resolved_bound_trait
                    && let Some(ref tp) = hdr.trait_path
                {
                    let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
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
                        hdr.trait_is_global,
                    );
                    if !rt.is_empty() && !rt.contains(&bt_gid) {
                        continue;
                    }
                }
                if let Some(adt_gid) = actual_adt_def
                    && !hdr.self_type_path.is_empty()
                {
                    let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                    let ssegs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                    let rs = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        icid,
                        imod,
                        &[],
                        None,
                        &ssegs,
                        hdr.self_type_is_global,
                    );
                    if !rs.is_empty()
                        && !rs
                            .iter()
                            .any(|&d| d == adt_gid || self.unwrap_type_alias_cached(d) == adt_gid)
                    {
                        continue;
                    }
                }
                return true;
            }
        }
        false
    }

    pub(super) fn check_completion_trait_bound(
        &mut self,
        ctx: BoundCtx<'_>,
        bound: &ParsedTraitBound,
        actual: &TypeExpr,
        subst: &FxHashMap<String, TypeExpr>,
    ) -> BoundResult {
        let mut active_local_bounds = FxHashSet::default();
        self.check_completion_trait_bound_inner(
            ctx,
            bound,
            actual,
            subst,
            0,
            &mut active_local_bounds,
        )
    }

    pub(super) fn check_completion_trait_bound_inner(
        &mut self,
        ctx: BoundCtx<'_>,
        bound: &ParsedTraitBound,
        actual: &TypeExpr,
        subst: &FxHashMap<String, TypeExpr>,
        depth: u8,
        active_local_bounds: &mut FxHashSet<(GlobalDefId, String)>,
    ) -> BoundResult {
        if depth > 4 {
            return BoundResult::Unknown;
        }
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: impl_inline,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: query_crate,
            mod_id: query_mod,
            inline: query_inline_path,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        match self.resolve_std_special_trait_in_scope(
            impl_crate,
            impl_mod,
            impl_inline,
            &bound.trait_path,
            bound.is_global,
        ) {
            Some(StdSpecialTrait::Auto(canonical_name)) => self.check_auto_trait_bound(
                canonical_name,
                actual,
                query_crate,
                query_mod,
                query_inline_path,
                param_env,
                0,
            ),
            Some(StdSpecialTrait::Copy) => self.check_copy_bound(
                actual,
                query_crate,
                query_mod,
                query_inline_path,
                param_env,
                0,
            ),
            Some(StdSpecialTrait::Clone) => self.check_clone_bound(
                actual,
                query_crate,
                query_mod,
                query_inline_path,
                param_env,
                0,
            ),
            Some(StdSpecialTrait::Display) => self.check_display_bound(
                actual,
                query_crate,
                query_mod,
                query_inline_path,
                param_env,
                0,
            ),
            Some(StdSpecialTrait::Debug) => self.check_debug_bound(
                actual,
                query_crate,
                query_mod,
                query_inline_path,
                param_env,
                0,
            ),
            Some(StdSpecialTrait::IntoIterator) => {
                self.check_into_iterator_bound(actual, &bound.assoc_bindings, subst, ctx, 0)
            }
            Some(StdSpecialTrait::Iterator) => {
                self.check_iterator_bound(actual, &bound.assoc_bindings, subst, ctx, 0)
            }
            Some(StdSpecialTrait::AsRef) => {
                self.check_as_ref_bound(actual, &bound.args, subst, ctx, 0)
            }
            Some(StdSpecialTrait::Step) => {
                self.check_step_bound(actual, query_crate, query_mod, query_inline_path, param_env)
            }
            Some(StdSpecialTrait::Not) => {
                self.check_not_bound(actual, query_crate, query_mod, query_inline_path, param_env)
            }
            None => self.check_local_trait_bound(ctx, bound, actual, depth, active_local_bounds),
        }
    }

    /// Verify a workspace/local non-stdlib trait bound (`where T: MyTrait`) against active
    /// overlay and indexed `world.impls_for_trait(...)` impls. Returns `BoundResult::Unsatisfied`
    /// ONLY when the trait and receiver ADT are concrete workspace definitions with complete
    /// negative evidence (no active concrete impl, no satisfied/unknown blanket impl, and no
    /// suspicious macro that could synthesize an impl).
    pub(super) fn check_local_trait_bound(
        &mut self,
        ctx: BoundCtx<'_>,
        bound: &ParsedTraitBound,
        actual: &TypeExpr,
        depth: u8,
        active_local_bounds: &mut FxHashSet<(GlobalDefId, String)>,
    ) -> BoundResult {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: impl_inline,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: query_crate,
            mod_id: query_mod,
            inline: query_inline_path,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        // Non-workspace crates (such as `std::collections::HashMap` or `alloc::vec::Vec`) can
        // never depend on workspace-local traits; skip immediately before touching path resolution.
        if !self
            .resolver
            .world()
            .crates()
            .get(impl_crate as usize)
            .is_some_and(|c| c.is_workspace != 0)
        {
            return BoundResult::Unknown;
        }
        // Keep generic trait bounds or associated-type bounds conservative for now.
        if bound.trait_path.is_empty() || !bound.args.is_empty() || !bound.assoc_bindings.is_empty()
        {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual)
            || actual.is_closure()
            || actual.is_impl_trait
            || actual.is_dyn_trait
        {
            return BoundResult::Unknown;
        }
        let tsegs: Vec<&str> = bound.trait_path.iter().map(String::as_str).collect();
        let resolved_trait = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            impl_crate,
            impl_mod,
            impl_inline,
            None,
            &tsegs,
            bound.is_global,
        );
        if resolved_trait.len() != 1 {
            return BoundResult::Unknown;
        }
        let trait_gid = resolved_trait[0];
        let Some(tinfo) = self.resolver.def_info(trait_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        if tinfo.kind != DefKind::Trait {
            return BoundResult::Unknown;
        }
        let trait_is_ws = is_overlay_def(trait_gid.local_def)
            || self
                .resolver
                .world()
                .crates()
                .get(trait_gid.crate_id as usize)
                .is_some_and(|c| c.is_workspace != 0);
        if !trait_is_ws {
            return BoundResult::Unknown;
        }
        let trait_name = strip_raw_ident(&tinfo.name).to_owned();
        if trait_name.is_empty() {
            return BoundResult::Unknown;
        }

        // Type parameter: satisfied if `param_env` explicitly bounds it with `trait_gid`.
        if !actual.is_global
            && actual.path.len() == 1
            && actual.effective_outer_wrapper() == OuterWrapper::None
        {
            let h = actual.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                if let Some(bs) = param_env.bounds_by_param.get(h).cloned() {
                    for b in &bs {
                        let bsegs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                        if resolve_path_with_cache(
                            self.resolver,
                            self.overlay,
                            &mut self.path_resolve_cache,
                            query_crate,
                            query_mod,
                            query_inline_path,
                            None,
                            &bsegs,
                            b.is_global,
                        )
                        .contains(&trait_gid)
                        {
                            return BoundResult::Satisfied;
                        }
                    }
                }
                return BoundResult::Unknown;
            }
        }

        let actual_expanded = self.expand_type_alias_in_scope(
            query_crate,
            query_mod,
            query_inline_path,
            actual.clone(),
        );
        if crate::tier2::helpers::contains_wildcard(&actual_expanded)
            || actual_expanded.is_closure()
            || actual_expanded.is_impl_trait
            || actual_expanded.is_dyn_trait
        {
            return BoundResult::Unknown;
        }

        let actual_outer = actual_expanded.effective_outer_wrapper();
        let actual_base = crate::tier2::helpers::unref_ty(&actual_expanded);
        let (adt_gid, adt_head) = match self.resolve_adt_for_bound(
            query_crate,
            query_mod,
            query_inline_path,
            &actual_base,
        ) {
            Some((gid, _)) => match self.resolver.def_info(gid, self.overlay) {
                Some(info)
                    if matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) =>
                {
                    (gid, strip_raw_ident(&info.name).to_owned())
                }
                _ => return BoundResult::Unknown,
            },
            None => return BoundResult::Unknown,
        };

        // Collect all active candidate impls of `trait_gid` from overlay + indexed
        // `world.impls_for_trait(hash64_str(&trait_name))` (bounded to keep worst-case O(1)).
        const MAX_LOCAL_TRAIT_IMPLS: usize = 64;
        let mut cands: Vec<(u16, u32, Vec<String>, String)> = Vec::new();
        let trait_hash = hash64_str(&trait_name);
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.trait_head.as_deref() != Some(trait_name.as_str())
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let imp_def = of.defs.get(imp.overlay_def_idx as usize);
                    // Derive macro on `adt_gid` itself (e.g. `#[derive(MyTrait)]`).
                    if imp_def.is_some_and(|d| d.kind != DefKind::Impl) {
                        if of.global_def_id(imp.overlay_def_idx) == adt_gid
                            && actual_outer == OuterWrapper::None
                        {
                            return BoundResult::Satisfied;
                        }
                        continue;
                    }
                    let imp_inline = imp_def
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    cands.push((
                        of.crate_id,
                        of.owning_mod,
                        imp_inline,
                        imp.signature.clone(),
                    ));
                    if cands.len() > MAX_LOCAL_TRAIT_IMPLS {
                        return BoundResult::Unknown;
                    }
                }
            }
        }
        let world_ref = self.resolver.world();
        for rec in world_ref.impls_for_trait(trait_hash) {
            let icid = rec.crate_idx();
            if !world_ref.is_cfg_active(icid, rec.cfg_id())
                || !world_ref.crate_reaches(icid, query_crate)
                || !world_ref.crate_reaches(trait_gid.crate_id, icid)
                || (tinfo.vis != rsym_store::Visibility::Pub && icid != trait_gid.crate_id)
            {
                continue;
            }
            let Some(sh) = self.resolver.cache().get_shard(icid) else {
                continue;
            };
            let view = sh.view();
            let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                continue;
            };
            if self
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
            if unpack_kind(idef.kind_flags) != DefKind::Impl {
                if icid == adt_gid.crate_id
                    && rec.local_def_id() == adt_gid.local_def
                    && actual_outer == OuterWrapper::None
                {
                    return BoundResult::Satisfied;
                }
                continue;
            }
            let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
            cands.push((icid, imod, Vec::new(), isig.to_owned()));
            if cands.len() > MAX_LOCAL_TRAIT_IMPLS {
                return BoundResult::Unknown;
            }
        }

        let mut saw_unknown_blanket = false;
        let mut saw_unsatisfied_matching_impl = false;
        let cycle_key = (trait_gid, actual_expanded.cache_key());
        if active_local_bounds.is_empty()
            && let Some(&cached) = self.local_trait_bound_cache.get(&cycle_key)
        {
            return cached;
        }
        if !active_local_bounds.insert(cycle_key.clone()) {
            return BoundResult::Unknown;
        }
        let mut final_decision: Option<BoundResult> = None;

        for (icid, imod, imp_inline, psig) in cands {
            let parsed = parse_full_impl(&psig);
            let Some(ref tty) = parsed.trait_ty else {
                continue;
            };
            let tpath_segs: Vec<&str> = tty.path.iter().map(String::as_str).collect();
            let resolved_t = resolve_path_with_cache(
                self.resolver,
                self.overlay,
                &mut self.path_resolve_cache,
                icid,
                imod,
                &imp_inline,
                None,
                &tpath_segs,
                tty.is_global,
            );
            if !resolved_t.contains(&trait_gid) {
                continue;
            }
            let Some(ref iself) = parsed.self_ty else {
                continue;
            };
            let pset: FxHashSet<String> = parsed
                .generics
                .type_params
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let iself_base = crate::tier2::helpers::unref_ty(iself);
            let matched_subst: Option<FxHashMap<String, TypeExpr>> = if !iself_base.is_global
                && iself_base.path.len() == 1
                && pset.contains(&iself_base.path[0])
            {
                // Blanket impl (e.g. `impl<T> Draw for T {}` or `impl<T: Clone> Draw for T {}`
                // or `impl<T: Draw> Draw for &T {}`): match wrapper shape and bind type params.
                let mut bsubst = FxHashMap::default();
                unify_type_pattern(iself, &actual_expanded, &pset, &mut bsubst).then_some(bsubst)
            } else if iself.effective_wrapper_layers() == actual_expanded.effective_wrapper_layers()
                && let Some((self_gid, _)) =
                    self.resolve_adt_for_bound(icid, imod, &imp_inline, &iself_base)
                && self_gid == adt_gid
            {
                // Concrete or parameterized ADT impl (e.g. `impl Draw for Record {}` or
                // `impl<T: Clone> Draw for Boxy<T> {}`): unify args and verify impl bounds!
                let mut isubst = FxHashMap::default();
                let mut canon_actual = actual_expanded.clone();
                canon_actual.path = vec![adt_head.clone()];
                canon_actual.is_global = false;
                let mut canon_iself = iself.clone();
                canon_iself.path = vec![adt_head.clone()];
                canon_iself.is_global = false;
                unify_type_pattern(&canon_iself, &canon_actual, &pset, &mut isubst)
                    .then_some(isubst)
            } else {
                None
            };
            let Some(subst_map) = matched_subst else {
                continue;
            };

            let mut prereqs: Vec<(TypeExpr, &ParsedTraitBound)> = Vec::new();
            for gp in &parsed.generics.type_params {
                if !gp.bounds.is_empty()
                    && let Some(sub_ty) = subst_map.get(&gp.name)
                {
                    for b in &gp.bounds {
                        prereqs.push((sub_ty.clone(), b));
                    }
                }
            }
            for wp in &parsed.generics.where_preds {
                let sub_ty = wp.bounded_ty.substitute_params(&subst_map);
                for b in &wp.bounds {
                    prereqs.push((sub_ty.clone(), b));
                }
            }
            if prereqs.is_empty() {
                final_decision = Some(if parsed.is_negative {
                    BoundResult::Unsatisfied
                } else {
                    BoundResult::Satisfied
                });
                break;
            }
            if depth >= 4 {
                saw_unknown_blanket = true;
                continue;
            }
            let mut any_unsatisfied = false;
            let mut any_unknown = false;
            for (sub_ty, prereq) in prereqs {
                match self.check_completion_trait_bound_inner(
                    ctx.with_impl_scope(BoundScope::new(icid, imod, &imp_inline)),
                    prereq,
                    &sub_ty,
                    &subst_map,
                    depth + 1,
                    active_local_bounds,
                ) {
                    BoundResult::Satisfied => {}
                    BoundResult::Unsatisfied => {
                        any_unsatisfied = true;
                        break;
                    }
                    BoundResult::Unknown => {
                        any_unknown = true;
                    }
                }
            }
            if any_unsatisfied {
                saw_unsatisfied_matching_impl = true;
                continue;
            }
            if any_unknown {
                saw_unknown_blanket = true;
                continue;
            }
            final_decision = Some(if parsed.is_negative {
                BoundResult::Unsatisfied
            } else {
                BoundResult::Satisfied
            });
            break;
        }
        active_local_bounds.remove(&cycle_key);
        let result = if let Some(res) = final_decision {
            res
        } else if saw_unknown_blanket {
            BoundResult::Unknown
        } else {
            let (receiver_clean, has_local_adt) = self.check_receiver_clean_for_local_trait(
                adt_gid,
                &adt_head,
                &actual_expanded,
                ctx.query_scope,
                &trait_name,
                0,
            );
            if !receiver_clean || (!has_local_adt && !saw_unsatisfied_matching_impl) {
                BoundResult::Unknown
            } else {
                // Also verify the trait's defining file has no suspicious macro mentioning `trait_name`.
                let trait_file_clean = if is_overlay_def(trait_gid.local_def) {
                    self.overlay
                        .and_then(|ov| ov.get_def(trait_gid))
                        .is_some_and(|(of, _)| {
                            !file_has_suspicious_macro_for_ident(&of.src, &trait_name)
                        })
                } else if let Some(sh) = self.resolver.cache().get_shard(trait_gid.crate_id) {
                    let view = sh.view();
                    view.defs()
                        .get(trait_gid.local_def as usize)
                        .and_then(|rec| {
                            let fp = std::path::Path::new(view.file_path(rec.file_id));
                            let md = std::fs::metadata(fp).ok()?;
                            if md.len() > 256 * 1024 {
                                return None;
                            }
                            let text = std::fs::read_to_string(fp).ok()?;
                            Some(!file_has_suspicious_macro_for_ident(&text, &trait_name))
                        })
                        .unwrap_or(false)
                } else {
                    false
                };
                if trait_file_clean {
                    BoundResult::Unsatisfied
                } else {
                    BoundResult::Unknown
                }
            }
        };
        if active_local_bounds.is_empty() {
            self.local_trait_bound_cache.insert(cycle_key, result);
        }
        result
    }

    /// Return `(clean, has_local_adt)`:
    /// - `clean` is `true` when no hidden macro-synthesized impl of workspace-local `trait_name`
    ///   can exist on the receiver or its concrete type arguments.
    /// - `has_local_adt` is `true` when the receiver itself or any nested concrete type argument
    ///   is a workspace-local ADT (e.g. `Record` inside `Vec<Record>`), distinguishing
    ///   workspace-coupled containers from pure sysroot types like `String` or `Rc<u32>`.
    pub(super) fn check_receiver_clean_for_local_trait(
        &mut self,
        adt_gid: GlobalDefId,
        adt_head: &str,
        actual_expanded: &TypeExpr,
        query_scope: BoundScope<'_>,
        trait_name: &str,
        depth: u8,
    ) -> (bool, bool) {
        let BoundScope {
            crate_id: query_crate,
            mod_id: query_mod,
            inline: query_inline_path,
        } = query_scope;
        if depth > 4 {
            return (false, false);
        }
        let is_ws = is_overlay_def(adt_gid.local_def)
            || self
                .resolver
                .world()
                .crates()
                .get(adt_gid.crate_id as usize)
                .is_some_and(|c| c.is_workspace != 0);
        if is_ws {
            return (
                self.is_local_adt_without_hidden_trait_impl(adt_gid, adt_head, trait_name),
                true,
            );
        }
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if !matches!(cname, "core" | "alloc" | "std") {
            return (false, false);
        }
        // `core`/`alloc`/`std` cannot depend on a workspace-local trait; verify any concrete
        // inner type arguments (e.g. `Record` in `Vec<Record>`) have no hidden local macros.
        let mut has_local = false;
        for arg in &actual_expanded.args {
            let arg_base = crate::tier2::helpers::unref_ty(arg);
            if arg_base.is_tuple() || arg_base.is_slice() || arg_base.is_fn_ptr() {
                continue;
            }
            if !arg_base.is_global
                && arg_base.path.len() == 1
                && (arg_base.path[0] == "()"
                    || arg_base.path[0] == "str"
                    || primitive_world_ty(&arg_base.path[0]).is_some())
            {
                continue;
            }
            let Some((arg_gid, arg_exp)) =
                self.resolve_adt_for_bound(query_crate, query_mod, query_inline_path, &arg_base)
            else {
                return (false, has_local);
            };
            let Some(arg_info) = self.resolver.def_info(arg_gid, self.overlay) else {
                return (false, has_local);
            };
            let arg_head = strip_raw_ident(&arg_info.name).to_owned();
            let (arg_clean, arg_local) = self.check_receiver_clean_for_local_trait(
                arg_gid,
                &arg_head,
                &arg_exp,
                query_scope,
                trait_name,
                depth + 1,
            );
            if !arg_clean {
                return (false, has_local);
            }
            has_local |= arg_local;
        }
        (true, has_local)
    }

    /// Resolve a concrete ADT for lightweight bound checks without triggering `CrateModTree`
    /// construction on sysroot crates (`core` / `alloc` / `std`) during recursive field walks.
    pub(in crate::tier2) fn resolve_adt_for_bound(
        &mut self,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        actual_ty: &TypeExpr,
    ) -> Option<(GlobalDefId, TypeExpr)> {
        let world_ref = self.resolver.world();
        if !actual_ty.is_global
            && actual_ty.path.len() == 1
            && matches!(world_ref.crate_name(eff_crate), "core" | "alloc" | "std")
        {
            let head = actual_ty.path[0].as_str();
            let mut has_alias = false;
            let mut same_crate_hit: Option<GlobalDefId> = None;
            let mut same_crate_ambig = false;
            let mut sys_hit: Option<GlobalDefId> = None;
            let mut sys_ambig = false;
            for (cid, ldef, kind) in world_ref.lookup_exact_symbol(head) {
                if cid == eff_crate && kind == DefKind::TypeAlias {
                    has_alias = true;
                    break;
                }
                if !matches!(kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                    continue;
                }
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if cid == eff_crate {
                    if same_crate_hit.is_some() {
                        same_crate_ambig = true;
                    } else {
                        same_crate_hit = Some(gid);
                    }
                } else if matches!(world_ref.crate_name(cid), "core" | "alloc" | "std") {
                    if sys_hit.is_some() {
                        sys_ambig = true;
                    } else {
                        sys_hit = Some(gid);
                    }
                }
            }
            if !has_alias {
                if !same_crate_ambig && let Some(gid) = same_crate_hit {
                    return Some((gid, actual_ty.clone()));
                }
                if same_crate_hit.is_none()
                    && !sys_ambig
                    && let Some(gid) = sys_hit
                {
                    return Some((gid, actual_ty.clone()));
                }
            }
        }
        let expanded =
            self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, actual_ty.clone());
        let resolved_raw = self
            .resolve_type_cached(eff_crate, eff_mod, eff_inline, None, &expanded)
            .map(|(_, unwrapped)| unwrapped)
            .or_else(|| {
                self.resolve_type_fallback_fst(eff_crate, &expanded)
                    .map(|raw| {
                        self.resolver
                            .unwrap_type_alias_with_overlay(raw, 0, self.overlay)
                    })
            })?;
        Some((resolved_raw, expanded))
    }

    /// Verify whether a syntactic trait path in `(scope_crate, scope_mod, scope_inline)` refers to
    /// canonical `core::ops::Drop` / `std::ops::Drop` (used to prove `!Copy` via Rust E0184).
    pub(super) fn is_std_drop_trait_in_scope(
        &mut self,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        trait_path: &[String],
        is_global: bool,
    ) -> bool {
        let Some(head) = trait_path.last().map(String::as_str) else {
            return false;
        };
        if head != "Drop" {
            return false;
        }
        if matches!(
            self.resolver.world().crate_name(scope_crate),
            "core" | "alloc" | "std"
        ) {
            return true;
        }
        let segs: Vec<&str> = trait_path.iter().map(String::as_str).collect();
        if segs.len() == 3
            && matches!(segs[0], "core" | "std")
            && segs[1] == "ops"
            && segs[2] == "Drop"
            && (is_global
                || !self.is_name_locally_shadowed(scope_crate, scope_mod, scope_inline, segs[0]))
        {
            return true;
        }
        let resolved = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            scope_crate,
            scope_mod,
            scope_inline,
            None,
            &segs,
            is_global,
        );
        if !resolved.is_empty() {
            return resolved.into_iter().any(|gid| {
                matches!(
                    self.resolver.world().crate_name(gid.crate_id),
                    "core" | "std"
                ) && self
                    .resolver
                    .def_info(gid, self.overlay)
                    .is_some_and(|i| i.kind == DefKind::Trait && strip_raw_ident(&i.name) == "Drop")
            });
        }
        let has_sysroot = self
            .resolver
            .sysroot_crate_ids()
            .iter()
            .any(|x| x.is_some());
        !has_sysroot && !is_global && segs.len() == 1
    }

    /// Conservative three-state `core::marker::Copy` bound checker for completion filtering.
    ///
    /// Strictly obeys Rust's `Copy` semantics without ever assuming "no indexed `impl Copy` =>
    /// `!Copy`" (which would cause false negatives on macro-generated `Copy` impls):
    /// - Primitives, `*const T`/`*mut T`, `&T` (including `&String`), and `fn(...)` -> `Satisfied`.
    /// - `&mut T`, unsized `str`, unsized `dyn Trait` -> `Unsatisfied`.
    /// - Tuples -> `Unsatisfied` if any element is `Unsatisfied`, `Satisfied` if all `Satisfied`.
    /// - Slices/arrays (`TypeExpr::slice`) -> `Unsatisfied` if element is `Unsatisfied`, else `Unknown`.
    /// - Explicit `impl Copy` / `#[derive(Copy)]` on an ADT -> evaluate generic `Copy` bounds.
    /// - ADTs implementing `core::ops::Drop` (Rust E0184: `Copy` & `Drop` are mutually exclusive)
    ///   or structs/unions with any definitively `!Copy` field (Rust E0204, e.g. `String { vec: Vec<u8> }`)
    ///   -> `Unsatisfied`.
    /// - Everything else -> `Unknown` (conservatively preserved).
    pub(in crate::tier2) fn check_copy_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        // Check OUTERMOST wrapper first so nested wrappers (`& &mut u8` -> `SharedRef` = Copy,
        // `&mut *const u8` -> `MutableRef` = !Copy, `*const &mut u8` -> `ConstPtr` = Copy) obey
        // Rust's exact Copy rules without inner modifiers polluting outer semantics.
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::SharedRef | OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => {
                return BoundResult::Satisfied;
            }
            OuterWrapper::MutableRef => {
                return BoundResult::Unsatisfied;
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_fn_ptr() {
            return BoundResult::Satisfied;
        }
        if actual_ty.is_dyn_trait {
            return BoundResult::Unsatisfied;
        }
        if actual_ty.is_slice() {
            // Unsized slice `[T]` is never `Copy`; fixed-size array `[T; N]` is `Copy` iff `T: Copy`.
            if !actual_ty.is_array {
                return BoundResult::Unsatisfied;
            }
            if actual_ty.args.is_empty() {
                return BoundResult::Unknown;
            }
            return self.check_all_bound_args(&actual_ty.args, |this, elem| {
                this.check_copy_bound(elem, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if actual_ty.is_tuple() {
            return self.check_all_bound_args(&actual_ty.args, |this, elem| {
                this.check_copy_bound(elem, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                return if self.param_has_std_special_trait_bound(
                    h,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    |t| t == StdSpecialTrait::Copy,
                ) {
                    BoundResult::Satisfied
                } else {
                    BoundResult::Unknown
                };
            }
            if h == "str" {
                return BoundResult::Unsatisfied;
            }
            if primitive_world_ty(h).is_some() || h == "()" || h == "!" {
                return BoundResult::Satisfied;
            }
        }

        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, actual_ty)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        if !matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) {
            return BoundResult::Unknown;
        }
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        if adt_head.is_empty() {
            return BoundResult::Unknown;
        }

        // Fast per-query cache for ADTs already proven `!Copy` via `Drop` (holds for any type args).
        let drop_cache_key = hash64_str("Drop");
        if self.auto_trait_adt_cache.get(&(adt_gid, drop_cache_key)) == Some(&Some(false)) {
            return BoundResult::Unsatisfied;
        }

        let copy_hash = hash64_str("Copy");
        let mut has_derive_copy = false;
        let mut explicit_neg_copy = false;
        let mut explicit_copy_sigs: Vec<(u16, u32, Vec<String>, String)> = Vec::new();
        let mut has_drop = false;

        // 1a. Inspect overlay impls & derives for `Copy` and `Drop`.
        let mut ov_copy_cands: Vec<OverlayTraitImplCand> = Vec::new();
        let mut ov_drop_cands: Vec<OverlayTraitImplCand> = Vec::new();
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.self_type_head != adt_head
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let Some(th) = imp.trait_head.as_deref() else {
                        continue;
                    };
                    if th != "Copy" && th != "Drop" {
                        continue;
                    }
                    let imp_def = of.defs.get(imp.overlay_def_idx as usize);
                    let is_derived = imp_def.is_some_and(|d| d.kind != DefKind::Impl);
                    if is_derived && of.global_def_id(imp.overlay_def_idx) != adt_gid {
                        continue;
                    }
                    let imp_inline = imp_def
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    let cand = OverlayTraitImplCand {
                        crate_id: of.crate_id,
                        owning_mod: of.owning_mod,
                        inline_path: imp_inline,
                        trait_path: imp.trait_path.clone(),
                        trait_is_global: imp.trait_is_global,
                        signature: imp.signature.clone(),
                        is_derived,
                    };
                    if th == "Copy" {
                        ov_copy_cands.push(cand);
                    } else if !is_derived {
                        ov_drop_cands.push(cand);
                    }
                }
            }
        }
        for cand in ov_copy_cands {
            if let Some(ref tpath) = cand.trait_path
                && self.resolve_std_special_trait_in_scope(
                    cand.crate_id,
                    cand.owning_mod,
                    &cand.inline_path,
                    tpath,
                    cand.trait_is_global,
                ) != Some(StdSpecialTrait::Copy)
            {
                continue;
            }
            if cand.is_derived {
                has_derive_copy = true;
            } else {
                let hdr = parse_impl_header(&cand.signature);
                if hdr.is_negative {
                    explicit_neg_copy = true;
                    break;
                }
                explicit_copy_sigs.push((
                    cand.crate_id,
                    cand.owning_mod,
                    cand.inline_path,
                    cand.signature,
                ));
            }
        }
        if explicit_neg_copy {
            return BoundResult::Unsatisfied;
        }
        for cand in ov_drop_cands {
            if let Some(ref tpath) = cand.trait_path
                && !self.is_std_drop_trait_in_scope(
                    cand.crate_id,
                    cand.owning_mod,
                    &cand.inline_path,
                    tpath,
                    cand.trait_is_global,
                )
            {
                continue;
            }
            has_drop = true;
            break;
        }

        // 1b. Inspect indexed shard impls & derives for `(adt_head, Copy | Drop)`.
        // By Rust's orphan/coherence rules, `Copy` and `Drop` for a non-fundamental ADT can only
        // live in the ADT's defining crate (or sysroot crates for sysroot ADTs).
        let world_ref = self.resolver.world();
        let adt_is_sys = matches!(
            world_ref.crate_name(adt_gid.crate_id),
            "core" | "alloc" | "std"
        );
        let adt_is_fundamental = matches!(adt_head.as_str(), "Box" | "Pin");
        for fp in self_ty_fps_for_head(&adt_head).into_iter().flatten() {
            for rec in world_ref.impls_for_self_ty(fp) {
                if (rec.trait_key != copy_hash && rec.trait_key != drop_cache_key)
                    || !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                {
                    continue;
                }
                let icid = rec.crate_idx();
                if !adt_is_fundamental {
                    let allowed = if adt_is_sys {
                        matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                    } else {
                        icid == adt_gid.crate_id
                    };
                    if !allowed {
                        continue;
                    }
                } else if !world_ref.crate_reaches(adt_gid.crate_id, icid) {
                    continue;
                }
                let Some(sh) = self.resolver.cache().get_shard(icid) else {
                    continue;
                };
                let view = sh.view();
                let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                    continue;
                };
                if self
                    .overlay
                    .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                {
                    continue;
                }
                let (icfg, isig) = view.def_sig(idef);
                if !world_ref.is_cfg_active(icid, icfg) {
                    continue;
                }
                let ikind = unpack_kind(idef.kind_flags);
                if ikind != DefKind::Impl {
                    // Derived trait record (`#[derive(Copy)]`): `rec.local_def_id()` is the ADT itself.
                    if rec.trait_key == copy_hash
                        && icid == adt_gid.crate_id
                        && rec.local_def_id() == adt_gid.local_def
                    {
                        has_derive_copy = true;
                    }
                    continue;
                }
                let hdr = parse_impl_header(isig);
                if !hdr.self_type_head.is_empty() && hdr.self_type_head != adt_head {
                    continue;
                }
                let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                let is_sys = matches!(world_ref.crate_name(icid), "core" | "alloc" | "std");
                if rec.trait_key == copy_hash {
                    if !is_sys
                        && let Some(ref tpath) = hdr.trait_path
                        && self.resolve_std_special_trait_in_scope(
                            icid,
                            imod,
                            &[],
                            tpath,
                            hdr.trait_is_global,
                        ) != Some(StdSpecialTrait::Copy)
                    {
                        continue;
                    }
                } else if !is_sys
                    && let Some(ref tpath) = hdr.trait_path
                    && !self.is_std_drop_trait_in_scope(icid, imod, &[], tpath, hdr.trait_is_global)
                {
                    continue;
                }
                // Verify target ADT identity when impl is in a different crate or module.
                if (icid != adt_gid.crate_id || imod != adt_info.owner_mod)
                    && !hdr.self_type_path.is_empty()
                {
                    let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                    let resolved_self = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        icid,
                        imod,
                        &[],
                        None,
                        &segs,
                        hdr.self_type_is_global,
                    );
                    if !resolved_self.is_empty()
                        && !resolved_self.iter().any(|&d| {
                            d == adt_gid
                                || self
                                    .resolver
                                    .unwrap_type_alias_with_overlay(d, 0, self.overlay)
                                    == adt_gid
                        })
                    {
                        continue;
                    }
                }
                if rec.trait_key == drop_cache_key {
                    if !hdr.is_negative {
                        has_drop = true;
                    }
                } else if hdr.is_negative {
                    explicit_neg_copy = true;
                    break;
                } else {
                    explicit_copy_sigs.push((icid, imod, Vec::new(), isig.to_owned()));
                }
            }
            if explicit_neg_copy {
                break;
            }
        }

        if explicit_neg_copy {
            return BoundResult::Unsatisfied;
        }
        if has_drop {
            self.auto_trait_adt_cache
                .insert((adt_gid, drop_cache_key), Some(false));
            return BoundResult::Unsatisfied;
        }

        // 2. Evaluate explicit positive `impl Copy` blocks (e.g. `Option<T>`, `PhantomData<T>`).
        if let Some(res) = self.eval_explicit_std_trait_impls(
            &explicit_copy_sigs,
            &with_canonical_head(&expanded, &adt_head),
            StdSpecialTrait::Copy,
            true,
            has_derive_copy,
            |this, arg_ty| {
                this.check_copy_bound(arg_ty, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            },
        ) {
            return res;
        }

        // 3. Evaluate `#[derive(Copy)]`: rustc generates `impl<T: Copy> Copy for Adt<T>`.
        if has_derive_copy {
            return self.check_all_bound_args(&expanded.args, |this, arg| {
                this.check_copy_bound(arg, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }

        // 3b. External/sysroot shards intentionally prune private fields (such as `String { vec: Vec<u8> }`)
        //     to keep shard size and RSS tiny. For canonical non-`Copy` sysroot owning/cell/atomic/IO
        //     types verified to live in `core`/`alloc`/`std` with no `Copy` impl above, return `Unsatisfied`.
        if is_known_non_copy_sysroot_adt(world_ref.crate_name(adt_gid.crate_id), &adt_head) {
            self.auto_trait_adt_cache
                .insert((adt_gid, drop_cache_key), Some(false));
            return BoundResult::Unsatisfied;
        }

        // 4. No `Copy` impl and no direct `Drop` impl: perform bounded structural field check.
        //    By Rust E0204, if ANY field is definitively `!Copy` (e.g. `String { vec: Vec<u8> }`),
        //    the struct/union CANNOT implement `Copy`!
        if depth < 3 && matches!(adt_info.kind, DefKind::Struct | DefKind::Union) {
            let (adt_inline, field_tys) =
                self.collect_adt_substituted_field_tys(adt_gid, &adt_info, &expanded.args, 12);
            for fty in field_tys {
                if self.check_copy_bound(
                    &fty,
                    adt_gid.crate_id,
                    adt_info.owner_mod,
                    &adt_inline,
                    param_env,
                    depth + 1,
                ) == BoundResult::Unsatisfied
                {
                    return BoundResult::Unsatisfied;
                }
            }
        }
        // 5. Tighten for complete local workspace/overlay ADTs (`Struct`/`Enum`/`Union`) with no
        //    `#[derive(Copy)]`, no `impl Copy`, no custom attribute/derive macros, and no macro
        //    calls mentioning the type in its defining file (e.g. `struct Value(u32);`).
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Copy")
        {
            self.auto_trait_adt_cache
                .insert((adt_gid, copy_hash), Some(false));
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    /// Unified overlay + shard collector for explicit trait impls and derives of a canonical
    /// standard trait (`Debug`, `Display`, `Clone`, `AsRef`, `IntoIterator`, `Iterator`) on
    /// `adt_gid`. Verifies both canonical trait identity (never conflating user-defined traits of
    /// the same name) and target ADT identity across modules/crates.
    ///
    /// For `StdSpecialTrait::AsRef`, `as_ref_scope` optionally supplies
    /// `(query_crate, exact_non_generic_target_crate, skip_sysroot_impls)` so Rust's orphan rules
    /// prevent scanning unrelated dependency shards (e.g. `serde`/`memchr`/`crossbeam-*`) when
    /// checking `impl AsRef<LocalMarker> for String`.
    pub(super) fn collect_adt_trait_impls_and_derives(
        &mut self,
        adt_gid: GlobalDefId,
        adt_head: &str,
        adt_owner_mod: u32,
        target_trait: StdSpecialTrait,
        trait_name: &str,
        as_ref_scope: Option<(u16, Option<u16>, bool)>,
    ) -> AdtTraitImplInfo {
        let trait_hash = hash64_str(trait_name);
        let mut info = AdtTraitImplInfo {
            has_derive: false,
            has_negative: false,
            explicit_sigs: Vec::new(),
        };

        // 1a. Collect overlay impls & derives.
        let mut ov_cands: Vec<OverlayTraitImplCand> = Vec::new();
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.self_type_head != adt_head
                        || imp.trait_head.as_deref() != Some(trait_name)
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let imp_def = of.defs.get(imp.overlay_def_idx as usize);
                    let is_derived = imp_def.is_some_and(|d| d.kind != DefKind::Impl);
                    if is_derived && of.global_def_id(imp.overlay_def_idx) != adt_gid {
                        continue;
                    }
                    let imp_inline = imp_def
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    ov_cands.push(OverlayTraitImplCand {
                        crate_id: of.crate_id,
                        owning_mod: of.owning_mod,
                        inline_path: imp_inline,
                        trait_path: imp.trait_path.clone(),
                        trait_is_global: imp.trait_is_global,
                        signature: imp.signature.clone(),
                        is_derived,
                    });
                }
            }
        }
        for cand in ov_cands {
            if cand.is_derived {
                // Built-in prelude derive macros (`#[derive(Debug)]`, `#[derive(Clone)]`,
                // `#[derive(Copy)]`) always expand to the canonical `core::*` trait even when the
                // trait itself is not imported into scope (e.g. `Debug` is in the macro prelude
                // rather than the trait prelude).
                let is_canonical_derive = match cand.trait_path.as_deref() {
                    None => true,
                    Some([single]) if single == trait_name => true,
                    Some(path) => {
                        let segs: Vec<&str> = path.iter().map(String::as_str).collect();
                        classify_explicit_sysroot_trait_path(&segs) == Some(target_trait)
                            || self.resolve_std_special_trait_in_scope(
                                cand.crate_id,
                                cand.owning_mod,
                                &cand.inline_path,
                                path,
                                cand.trait_is_global,
                            ) == Some(target_trait)
                    }
                };
                if is_canonical_derive {
                    info.has_derive = true;
                }
                continue;
            }
            if let Some(ref tpath) = cand.trait_path
                && self.resolve_std_special_trait_in_scope(
                    cand.crate_id,
                    cand.owning_mod,
                    &cand.inline_path,
                    tpath,
                    cand.trait_is_global,
                ) != Some(target_trait)
            {
                continue;
            }
            let hdr = parse_impl_header(&cand.signature);
            if !hdr.self_type_path.is_empty() {
                let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                let resolved_self = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    cand.crate_id,
                    cand.owning_mod,
                    &cand.inline_path,
                    None,
                    &segs,
                    hdr.self_type_is_global,
                );
                if !resolved_self.is_empty()
                    && !resolved_self
                        .iter()
                        .any(|&d| d == adt_gid || self.unwrap_type_alias_cached(d) == adt_gid)
                {
                    continue;
                }
            }
            if hdr.is_negative {
                info.has_negative = true;
            } else {
                info.explicit_sigs.push((
                    cand.crate_id,
                    cand.owning_mod,
                    cand.inline_path,
                    cand.signature,
                ));
            }
        }

        // 1b. Collect indexed shard impls & derives.
        // By Rust's orphan rules, foreign standard traits other than `AsRef<LocalTarget>` can only
        // be implemented on a non-fundamental ADT in the ADT's defining crate (or sysroot crates
        // for sysroot ADTs). Narrowing `icid` here avoids opening unrelated same-name ADT shards.
        let world_ref = self.resolver.world();
        let adt_is_sys = matches!(
            world_ref.crate_name(adt_gid.crate_id),
            "core" | "alloc" | "std"
        );
        let orphan_local_only =
            target_trait != StdSpecialTrait::AsRef && !matches!(adt_head, "Box" | "Pin");
        for fp in self_ty_fps_for_head(adt_head).into_iter().flatten() {
            for rec in world_ref.impls_for_self_ty(fp) {
                if rec.trait_key != trait_hash
                    || !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                {
                    continue;
                }
                let icid = rec.crate_idx();
                if orphan_local_only {
                    let allowed = if adt_is_sys {
                        matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                    } else {
                        icid == adt_gid.crate_id
                    };
                    if !allowed {
                        continue;
                    }
                } else {
                    if let Some((query_crate, target_crate_opt, skip_sysroot)) = as_ref_scope {
                        let icid_is_sys =
                            matches!(world_ref.crate_name(icid), "core" | "alloc" | "std");
                        if skip_sysroot && icid_is_sys {
                            continue;
                        }
                        if !world_ref.crate_reaches(icid, query_crate) {
                            continue;
                        }
                        if let Some(tc) = target_crate_opt {
                            let allowed_self = if adt_is_sys {
                                icid_is_sys
                            } else {
                                icid == adt_gid.crate_id
                            };
                            if !allowed_self && icid != tc {
                                continue;
                            }
                        }
                    }
                    if !world_ref.crate_reaches(adt_gid.crate_id, icid) {
                        continue;
                    }
                }
                let Some(sh) = self.resolver.cache().get_shard(icid) else {
                    continue;
                };
                let view = sh.view();
                let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                    continue;
                };
                if self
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
                let ikind = unpack_kind(idef.kind_flags);
                if ikind != DefKind::Impl {
                    if icid == adt_gid.crate_id && rec.local_def_id() == adt_gid.local_def {
                        info.has_derive = true;
                    }
                    continue;
                }
                let hdr = parse_impl_header(isig);
                if !hdr.self_type_head.is_empty() && hdr.self_type_head != adt_head {
                    continue;
                }
                let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                let is_sys = matches!(world_ref.crate_name(icid), "core" | "alloc" | "std");
                if !is_sys
                    && let Some(ref tpath) = hdr.trait_path
                    && self.resolve_std_special_trait_in_scope(
                        icid,
                        imod,
                        &[],
                        tpath,
                        hdr.trait_is_global,
                    ) != Some(target_trait)
                {
                    continue;
                }
                if (icid != adt_gid.crate_id || imod != adt_owner_mod)
                    && !hdr.self_type_path.is_empty()
                {
                    let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                    let resolved_self = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        icid,
                        imod,
                        &[],
                        None,
                        &segs,
                        hdr.self_type_is_global,
                    );
                    if !resolved_self.is_empty()
                        && !resolved_self
                            .iter()
                            .any(|&d| d == adt_gid || self.unwrap_type_alias_cached(d) == adt_gid)
                    {
                        continue;
                    }
                }
                if hdr.is_negative {
                    info.has_negative = true;
                } else {
                    info.explicit_sigs
                        .push((icid, imod, Vec::new(), isig.to_owned()));
                }
            }
        }
        info
    }

    /// Return `true` only when `adt_gid` is a complete workspace/overlay `Struct`/`Enum`/`Union`
    /// with no unknown/proc-macro attributes on the definition that could synthesize `target_trait`
    /// and no non-standard macro invocation mentioning `adt_head` in its defining source file.
    pub(super) fn is_local_adt_without_hidden_trait_impl(
        &mut self,
        adt_gid: GlobalDefId,
        adt_head: &str,
        target_trait: &str,
    ) -> bool {
        let thash = hash64_str(target_trait);
        if let Some(&cached) = self.local_adt_no_hidden_impl_cache.get(&(adt_gid, thash)) {
            return cached;
        }
        let is_ws = self
            .resolver
            .world()
            .crates()
            .get(adt_gid.crate_id as usize)
            .is_some_and(|c| c.is_workspace != 0);
        if !is_ws && !is_overlay_def(adt_gid.local_def) {
            self.local_adt_no_hidden_impl_cache
                .insert((adt_gid, thash), false);
            return false;
        }
        let owned_src: String;
        let (src, span_start): (&str, usize) = if is_overlay_def(adt_gid.local_def) {
            let Some((of, odef)) = self.overlay.and_then(|ov| ov.get_def(adt_gid)) else {
                return false;
            };
            (of.src.as_ref(), odef.span_start as usize)
        } else {
            let Some(sh) = self.resolver.cache().get_shard(adt_gid.crate_id) else {
                return false;
            };
            let view = sh.view();
            let Some(rec) = view.defs().get(adt_gid.local_def as usize) else {
                return false;
            };
            let fp = std::path::Path::new(view.file_path(rec.file_id));
            let Ok(md) = std::fs::metadata(fp) else {
                return false;
            };
            if md.len() > 256 * 1024 {
                return false;
            }
            let Ok(text) = std::fs::read_to_string(fp) else {
                return false;
            };
            owned_src = text;
            (&owned_src, rec.span_start as usize)
        };
        let ok = adt_leading_attrs_are_trait_benign(src, span_start, target_trait)
            && !file_has_suspicious_macro_for_ident(src, adt_head);
        self.local_adt_no_hidden_impl_cache
            .insert((adt_gid, thash), ok);
        ok
    }

    pub(in crate::tier2) fn check_clone_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr | OuterWrapper::SharedRef => {
                // `&T`, `*const T`, `*mut T` are always `Copy` and therefore `Clone`!
                return BoundResult::Satisfied;
            }
            OuterWrapper::MutableRef => return BoundResult::Unsatisfied,
            OuterWrapper::None => {}
        }
        if actual_ty.is_fn_ptr() {
            return BoundResult::Satisfied;
        }
        if actual_ty.is_slice() {
            if !actual_ty.is_array {
                return BoundResult::Unsatisfied;
            }
            return match actual_ty.args.first() {
                Some(elem) => self.check_clone_bound(
                    elem,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                ),
                None => BoundResult::Unknown,
            };
        }
        if actual_ty.is_tuple() {
            return self.check_all_bound_args(&actual_ty.args, |this, elem| {
                this.check_clone_bound(elem, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if actual_ty.is_dyn_trait {
            return BoundResult::Unsatisfied;
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                return if self.param_has_std_special_trait_bound(
                    h,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    |t| matches!(t, StdSpecialTrait::Clone | StdSpecialTrait::Copy),
                ) {
                    BoundResult::Satisfied
                } else {
                    BoundResult::Unknown
                };
            }
            if h == "str" {
                return BoundResult::Unsatisfied;
            }
            if h == "()" || h == "!" || primitive_world_ty(h).is_some() {
                return BoundResult::Satisfied;
            }
        }
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, actual_ty)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            if matches!(
                adt_head.as_str(),
                "String"
                    | "PathBuf"
                    | "OsString"
                    | "CString"
                    | "Arc"
                    | "Rc"
                    | "Weak"
                    | "PhantomData"
                    | "Duration"
                    | "Instant"
                    | "SystemTime"
                    | "IpAddr"
                    | "Ipv4Addr"
                    | "Ipv6Addr"
                    | "SocketAddr"
                    | "SocketAddrV4"
                    | "SocketAddrV6"
                    | "Ordering"
                    | "TypeId"
                    | "Layout"
                    | "RangeFull"
            ) {
                return BoundResult::Satisfied;
            }
            if matches!(
                adt_head.as_str(),
                "Vec"
                    | "VecDeque"
                    | "LinkedList"
                    | "BinaryHeap"
                    | "BTreeSet"
                    | "HashSet"
                    | "Option"
                    | "Box"
                    | "Range"
                    | "RangeInclusive"
                    | "RangeFrom"
                    | "RangeTo"
                    | "RangeToInclusive"
                    | "Wrapping"
                    | "Saturating"
                    | "Reverse"
                    | "ManuallyDrop"
            ) {
                return match expanded.args.first() {
                    Some(a) => self.check_clone_bound(
                        a,
                        eff_crate,
                        eff_mod,
                        eff_inline,
                        param_env,
                        depth + 1,
                    ),
                    None => BoundResult::Unknown,
                };
            }
            if matches!(adt_head.as_str(), "Result" | "HashMap" | "BTreeMap") {
                return self.check_all_bound_args(
                    &expanded.args[..expanded.args.len().min(2)],
                    |this, a| {
                        this.check_clone_bound(
                            a,
                            eff_crate,
                            eff_mod,
                            eff_inline,
                            param_env,
                            depth + 1,
                        )
                    },
                );
            }
            if matches!(
                adt_head.as_str(),
                "Path"
                    | "OsStr"
                    | "CStr"
                    | "File"
                    | "Mutex"
                    | "RwLock"
                    | "MutexGuard"
                    | "RwLockReadGuard"
                    | "RwLockWriteGuard"
                    | "Condvar"
                    | "Barrier"
                    | "Once"
                    | "JoinHandle"
                    | "Command"
                    | "Child"
                    | "TcpStream"
                    | "TcpListener"
                    | "UdpSocket"
                    | "BufReader"
                    | "BufWriter"
                    | "Receiver"
                    | "AtomicBool"
                    | "AtomicUsize"
                    | "AtomicIsize"
            ) {
                return BoundResult::Unsatisfied;
            }
        }
        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Clone,
            "Clone",
            None,
        );
        if impls.has_negative {
            return BoundResult::Unsatisfied;
        }
        if !impls.explicit_sigs.is_empty() {
            let match_ty = with_canonical_head(&expanded, &adt_head);
            for (_, _, _, psig) in &impls.explicit_sigs {
                let parsed = parse_full_impl(psig);
                let Some(ref iself) = parsed.self_ty else {
                    continue;
                };
                let pset: FxHashSet<String> = parsed
                    .generics
                    .type_params
                    .iter()
                    .map(|p| p.name.clone())
                    .collect();
                let mut subst = FxHashMap::default();
                if unify_type_pattern(iself, &match_ty, &pset, &mut subst) {
                    return BoundResult::Satisfied;
                }
            }
        }
        if impls.has_derive {
            return self.check_all_bound_args(&expanded.args, |this, a| {
                this.check_clone_bound(a, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Clone")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    pub(in crate::tier2) fn check_display_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => return BoundResult::Unsatisfied,
            OuterWrapper::SharedRef | OuterWrapper::MutableRef => {
                let inner = crate::tier2::helpers::unref_ty(actual_ty);
                return self.check_display_bound(
                    &inner,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                );
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_fn_ptr() || actual_ty.is_tuple() || actual_ty.is_slice() {
            return BoundResult::Unsatisfied;
        }
        if actual_ty.is_dyn_trait {
            return if actual_ty.head_name() == Some("Display") {
                BoundResult::Satisfied
            } else {
                BoundResult::Unknown
            };
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                return if self.param_has_std_special_trait_bound(
                    h,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    |t| t == StdSpecialTrait::Display,
                ) {
                    BoundResult::Satisfied
                } else {
                    BoundResult::Unknown
                };
            }
            if h == "()" {
                return BoundResult::Unsatisfied;
            }
            if h == "!" || h == "str" || primitive_world_ty(h).is_some() {
                return BoundResult::Satisfied;
            }
        }
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, actual_ty)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            if matches!(
                adt_head.as_str(),
                "Box" | "Rc" | "Arc" | "Cow" | "Wrapping" | "Saturating"
            ) && let Some(inner) = expanded.args.first()
            {
                return self.check_display_bound(
                    inner,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                );
            }
            if matches!(
                adt_head.as_str(),
                "String"
                    | "IpAddr"
                    | "Ipv4Addr"
                    | "Ipv6Addr"
                    | "SocketAddr"
                    | "SocketAddrV4"
                    | "SocketAddrV6"
            ) || crate::std_tables::is_nonzero_prim_alias(&adt_head)
            {
                return BoundResult::Satisfied;
            }
            if is_known_non_display_sysroot_adt(cname, &adt_head) {
                return BoundResult::Unsatisfied;
            }
        }
        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Display,
            "Display",
            None,
        );
        if impls.has_negative {
            return BoundResult::Unsatisfied;
        }
        if let Some(res) = self.eval_explicit_std_trait_impls(
            &impls.explicit_sigs,
            &with_canonical_head(&expanded, &adt_head),
            StdSpecialTrait::Display,
            false,
            false,
            |this, arg_ty| {
                this.check_display_bound(
                    arg_ty,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                )
            },
        ) {
            return res;
        }
        if impls.has_derive {
            return BoundResult::Satisfied;
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Display")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    pub(in crate::tier2) fn check_debug_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => return BoundResult::Satisfied,
            OuterWrapper::SharedRef | OuterWrapper::MutableRef => {
                let inner = crate::tier2::helpers::unref_ty(actual_ty);
                return self.check_debug_bound(
                    &inner,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                );
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_fn_ptr() {
            return BoundResult::Satisfied;
        }
        if actual_ty.is_tuple() || actual_ty.is_slice() {
            return self.check_all_bound_args(&actual_ty.args, |this, elem| {
                this.check_debug_bound(elem, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if actual_ty.is_dyn_trait {
            return if actual_ty.head_name() == Some("Debug") {
                BoundResult::Satisfied
            } else {
                BoundResult::Unknown
            };
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                return if self.param_has_std_special_trait_bound(
                    h,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    |t| t == StdSpecialTrait::Debug,
                ) {
                    BoundResult::Satisfied
                } else {
                    BoundResult::Unknown
                };
            }
            if h == "()" || h == "!" || h == "str" || primitive_world_ty(h).is_some() {
                return BoundResult::Satisfied;
            }
        }
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, actual_ty)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            if matches!(
                adt_head.as_str(),
                "String"
                    | "Path"
                    | "PathBuf"
                    | "OsStr"
                    | "OsString"
                    | "CStr"
                    | "CString"
                    | "Duration"
                    | "Instant"
                    | "SystemTime"
                    | "File"
                    | "Metadata"
                    | "FileType"
                    | "IpAddr"
                    | "Ipv4Addr"
                    | "Ipv6Addr"
                    | "SocketAddr"
                    | "SocketAddrV4"
                    | "SocketAddrV6"
                    | "Ordering"
                    | "TypeId"
                    | "Layout"
                    | "PhantomData"
                    | "Weak"
                    | "UnsafeCell"
                    | "RangeFull"
            ) || crate::std_tables::is_atomic_type_name(&adt_head)
                || crate::std_tables::is_nonzero_prim_alias(&adt_head)
            {
                return BoundResult::Satisfied;
            }
            if matches!(
                adt_head.as_str(),
                "Vec"
                    | "VecDeque"
                    | "LinkedList"
                    | "BinaryHeap"
                    | "BTreeSet"
                    | "HashSet"
                    | "Option"
                    | "Box"
                    | "Arc"
                    | "Rc"
                    | "Cow"
                    | "Cell"
                    | "RefCell"
                    | "OnceCell"
                    | "OnceLock"
                    | "Mutex"
                    | "RwLock"
                    | "MutexGuard"
                    | "RwLockReadGuard"
                    | "RwLockWriteGuard"
                    | "Range"
                    | "RangeInclusive"
                    | "RangeFrom"
                    | "RangeTo"
                    | "RangeToInclusive"
                    | "Wrapping"
                    | "Saturating"
                    | "Reverse"
                    | "ManuallyDrop"
            ) {
                return match expanded.args.first() {
                    Some(a) => self.check_debug_bound(
                        a,
                        eff_crate,
                        eff_mod,
                        eff_inline,
                        param_env,
                        depth + 1,
                    ),
                    None => BoundResult::Unknown,
                };
            }
            if matches!(adt_head.as_str(), "Result" | "HashMap" | "BTreeMap") {
                return self.check_all_bound_args(
                    &expanded.args[..expanded.args.len().min(2)],
                    |this, a| {
                        this.check_debug_bound(
                            a,
                            eff_crate,
                            eff_mod,
                            eff_inline,
                            param_env,
                            depth + 1,
                        )
                    },
                );
            }
            if adt_head == "MaybeUninit" {
                return BoundResult::Unsatisfied;
            }
        }

        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Debug,
            "Debug",
            None,
        );
        if impls.has_negative {
            return BoundResult::Unsatisfied;
        }
        if let Some(res) = self.eval_explicit_std_trait_impls(
            &impls.explicit_sigs,
            &with_canonical_head(&expanded, &adt_head),
            StdSpecialTrait::Debug,
            true,
            impls.has_derive,
            |this, arg_ty| {
                this.check_debug_bound(arg_ty, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            },
        ) {
            return res;
        }
        if impls.has_derive {
            return self.check_all_bound_args(&expanded.args, |this, arg| {
                this.check_debug_bound(arg, eff_crate, eff_mod, eff_inline, param_env, depth + 1)
            });
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Debug")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    pub(super) fn check_all_bound_args<T>(
        &mut self,
        items: &[T],
        mut check: impl FnMut(&mut Self, &T) -> BoundResult,
    ) -> BoundResult {
        let mut all_sat = true;
        for item in items {
            match check(self, item) {
                BoundResult::Unsatisfied => return BoundResult::Unsatisfied,
                BoundResult::Unknown => all_sat = false,
                BoundResult::Satisfied => {}
            }
        }
        if all_sat {
            BoundResult::Satisfied
        } else {
            BoundResult::Unknown
        }
    }

    pub(super) fn param_has_std_special_trait_bound(
        &mut self,
        param_name: &str,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        matches_trait: impl Fn(StdSpecialTrait) -> bool,
    ) -> bool {
        if let Some(bs) = param_env.bounds_by_param.get(param_name).cloned() {
            for b in &bs {
                if self
                    .resolve_std_special_trait_in_scope(
                        eff_crate,
                        eff_mod,
                        eff_inline,
                        &b.trait_path,
                        b.is_global,
                    )
                    .is_some_and(&matches_trait)
                {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn eval_explicit_std_trait_impls(
        &mut self,
        explicit_sigs: &[(u16, u32, Vec<String>, String)],
        match_ty: &TypeExpr,
        target_trait: StdSpecialTrait,
        check_where_preds: bool,
        fallback_to_derive: bool,
        mut check_bound: impl FnMut(&mut Self, &TypeExpr) -> BoundResult,
    ) -> Option<BoundResult> {
        if explicit_sigs.is_empty() {
            return None;
        }
        let mut any_unknown = false;
        for (icid, imod, imp_inline, psig) in explicit_sigs {
            let parsed = parse_full_impl(psig);
            let Some(ref iself) = parsed.self_ty else {
                any_unknown = true;
                continue;
            };
            let pset: FxHashSet<String> = parsed
                .generics
                .type_params
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let mut subst = FxHashMap::default();
            if !unify_type_pattern(iself, match_ty, &pset, &mut subst) {
                continue;
            }
            let mut this_unsat = false;
            let mut this_unknown = false;
            for gp in &parsed.generics.type_params {
                let Some(arg_ty) = subst.get(&gp.name) else {
                    continue;
                };
                for b in &gp.bounds {
                    if self.resolve_std_special_trait_in_scope(
                        *icid,
                        *imod,
                        imp_inline,
                        &b.trait_path,
                        b.is_global,
                    ) == Some(target_trait)
                    {
                        match check_bound(self, arg_ty) {
                            BoundResult::Unsatisfied => {
                                this_unsat = true;
                                break;
                            }
                            BoundResult::Unknown => this_unknown = true,
                            BoundResult::Satisfied => {}
                        }
                    }
                }
                if this_unsat {
                    break;
                }
            }
            if !this_unsat && check_where_preds {
                for wp in &parsed.generics.where_preds {
                    let arg_ty = wp.bounded_ty.substitute_params(&subst);
                    for b in &wp.bounds {
                        if self.resolve_std_special_trait_in_scope(
                            *icid,
                            *imod,
                            imp_inline,
                            &b.trait_path,
                            b.is_global,
                        ) == Some(target_trait)
                        {
                            match check_bound(self, &arg_ty) {
                                BoundResult::Unsatisfied => {
                                    this_unsat = true;
                                    break;
                                }
                                BoundResult::Unknown => this_unknown = true,
                                BoundResult::Satisfied => {}
                            }
                        }
                    }
                    if this_unsat {
                        break;
                    }
                }
            }
            if !this_unsat {
                if this_unknown {
                    any_unknown = true;
                } else {
                    return Some(BoundResult::Satisfied);
                }
            }
        }
        if any_unknown {
            Some(BoundResult::Unknown)
        } else if fallback_to_derive {
            None
        } else {
            Some(BoundResult::Unsatisfied)
        }
    }

    pub(super) fn collect_adt_substituted_field_tys(
        &self,
        adt_gid: GlobalDefId,
        adt_info: &crate::resolver::DefSummary,
        type_args: &[TypeExpr],
        max_fields: usize,
    ) -> (Vec<String>, Vec<TypeExpr>) {
        let adt_inline: Vec<String> = if is_overlay_def(adt_gid.local_def) {
            self.overlay
                .and_then(|ov| ov.get_def(adt_gid))
                .map(|(_, d)| d.inline_mod_path.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let (pg, tuple_fields) =
            crate::sig::parse_adt_generics_and_tuple_fields(&adt_info.signature);
        let mut field_subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
        for (gp, arg) in pg.type_params.iter().zip(type_args.iter()) {
            field_subst.insert(gp.name.clone(), arg.clone());
        }
        let mut field_tys: Vec<TypeExpr> = Vec::new();
        if !tuple_fields.is_empty() {
            for fty in tuple_fields.into_iter().take(max_fields) {
                field_tys.push(fty.substitute_params(&field_subst));
            }
        } else if matches!(adt_info.kind, DefKind::Struct | DefKind::Union) {
            for child in self
                .resolver
                .direct_children_fast(adt_gid, self.overlay)
                .into_iter()
                .take(max_fields)
            {
                if let Some(fi) = self.resolver.def_info(child, self.overlay)
                    && fi.kind == DefKind::Field
                    && let Some(fty) = crate::sig::parse_field_type(&fi.signature)
                {
                    field_tys.push(fty.substitute_params(&field_subst));
                }
            }
        }
        (adt_inline, field_tys)
    }
}
