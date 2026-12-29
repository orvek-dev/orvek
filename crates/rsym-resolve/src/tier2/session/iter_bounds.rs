//! Iterator, IntoIterator, scoped-type comparison, and AsRef bound verification.

use super::*;

impl<'r> Tier2Session<'r> {
    pub(super) fn check_iterator_bound(
        &mut self,
        actual_ty: &TypeExpr,
        assoc_bindings: &[(String, TypeExpr)],
        subst: &FxHashMap<String, TypeExpr>,
        ctx: BoundCtx<'_>,
        depth: u8,
    ) -> BoundResult {
        if depth > 4 {
            return BoundResult::Unknown;
        }
        let BoundScope {
            crate_id: eff_crate,
            mod_id: eff_mod,
            inline: eff_inline,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
            || actual_ty.is_dyn_trait
        {
            return BoundResult::Unknown;
        }
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => {
                return BoundResult::Unsatisfied;
            }
            OuterWrapper::SharedRef => {
                // In Rust's stdlib `&T` never implements `Iterator`; only allow `Unknown` if
                // `T` involves a local ADT (orphan-rule legal `impl Iterator for &MyType`).
                if !self.type_may_involve_local_adt(actual_ty, eff_crate, eff_mod, eff_inline, 0) {
                    return BoundResult::Unsatisfied;
                }
                return BoundResult::Unknown;
            }
            OuterWrapper::MutableRef => {
                // `core::iter`: `impl<I: Iterator + ?Sized> Iterator for &mut I { type Item = I::Item; }`
                let inner = actual_ty.peel_one_wrapper();
                return self.check_iterator_bound(&inner, assoc_bindings, subst, ctx, depth + 1);
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_slice() || actual_ty.is_tuple() || actual_ty.is_fn_ptr() {
            return BoundResult::Unsatisfied;
        }
        let cmp = ctx.as_scoped_cmp();
        let expected_item = assoc_bindings
            .iter()
            .find(|(k, _)| k == "Item")
            .map(|(_, v)| v.substitute_params(subst));
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                if let Some(bs) = param_env.bounds_by_param.get(h).cloned() {
                    for b in &bs {
                        if self.resolve_std_special_trait_in_scope(
                            eff_crate,
                            eff_mod,
                            eff_inline,
                            &b.trait_path,
                            b.is_global,
                        ) == Some(StdSpecialTrait::Iterator)
                        {
                            if let Some(ref exp_item) = expected_item
                                && let Some((_, bound_item)) =
                                    b.assoc_bindings.iter().find(|(k, _)| k == "Item")
                            {
                                return self.compare_scoped_types(bound_item, exp_item, cmp, 0);
                            }
                            return BoundResult::Satisfied;
                        }
                    }
                }
                return BoundResult::Unknown;
            }
            if h == "()" || h == "str" || primitive_world_ty(h).is_some() {
                return BoundResult::Unsatisfied;
            }
        }
        let actual_expanded =
            self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, actual_ty.clone());
        if actual_expanded.effective_outer_wrapper() != OuterWrapper::None {
            return self.check_iterator_bound(
                &actual_expanded,
                assoc_bindings,
                subst,
                ctx,
                depth + 1,
            );
        }
        if actual_expanded.is_slice()
            || actual_expanded.is_tuple()
            || actual_expanded.is_fn_ptr()
            || self
                .resolve_builtin_primitive_in_scope(
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    &actual_expanded,
                )
                .is_some()
        {
            return BoundResult::Unsatisfied;
        }
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &actual_expanded)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            if matches!(adt_head.as_str(), "Range" | "RangeInclusive" | "RangeFrom") {
                return match expanded.args.first() {
                    Some(idx_ty) => {
                        let step_res = self
                            .check_step_bound(idx_ty, eff_crate, eff_mod, eff_inline, param_env);
                        if step_res == BoundResult::Unsatisfied {
                            return BoundResult::Unsatisfied;
                        }
                        if let Some(ref exp_item) = expected_item {
                            let item_res = self.compare_scoped_types(idx_ty, exp_item, cmp, 0);
                            if item_res == BoundResult::Unsatisfied {
                                return BoundResult::Unsatisfied;
                            }
                            if step_res == BoundResult::Satisfied {
                                return item_res;
                            }
                            return BoundResult::Unknown;
                        }
                        step_res
                    }
                    None => BoundResult::Unknown,
                };
            }
            if matches!(adt_head.as_str(), "Rev") {
                return match expanded.args.first() {
                    Some(inner_iter) => {
                        self.check_iterator_bound(inner_iter, assoc_bindings, subst, ctx, depth + 1)
                    }
                    None => BoundResult::Unknown,
                };
            }
            if matches!(
                adt_head.as_str(),
                "Take" | "Skip" | "StepBy" | "Filter" | "Fuse" | "Peekable" | "Cycle"
            ) {
                return match expanded.args.first() {
                    Some(inner_iter) => {
                        self.check_iterator_bound(inner_iter, assoc_bindings, subst, ctx, depth + 1)
                    }
                    None => BoundResult::Unknown,
                };
            }
            if matches!(adt_head.as_str(), "Iter" | "IterMut" | "IntoIter")
                && let Some(elem_ty) = expanded.args.first()
            {
                let mod_path = self
                    .resolver
                    .cache()
                    .get_shard(adt_gid.crate_id)
                    .map(|sh| Resolver::module_path_fast(&sh.view(), adt_info.owner_mod))
                    .unwrap_or_default();
                let is_single_elem_container = mod_path.contains("slice")
                    || mod_path.contains("vec")
                    || mod_path.contains("array")
                    || mod_path.contains("option")
                    || mod_path.contains("result")
                    || mod_path.contains("linked_list")
                    || mod_path.contains("binary_heap")
                    || mod_path.contains("set");
                if is_single_elem_container {
                    let item_ty = match adt_head.as_str() {
                        "Iter" => wrap_ref_ty(elem_ty, false),
                        "IterMut" => wrap_ref_ty(elem_ty, true),
                        _ => elem_ty.clone(),
                    };
                    return match expected_item {
                        Some(ref exp_item) => self.compare_scoped_types(&item_ty, exp_item, cmp, 0),
                        None => BoundResult::Satisfied,
                    };
                }
            }
            if matches!(
                adt_head.as_str(),
                "Vec"
                    | "String"
                    | "Option"
                    | "Result"
                    | "HashMap"
                    | "HashSet"
                    | "BTreeMap"
                    | "BTreeSet"
                    | "Path"
                    | "PathBuf"
                    | "OsStr"
                    | "OsString"
                    | "RangeTo"
                    | "RangeToInclusive"
                    | "RangeFull"
            ) {
                return BoundResult::Unsatisfied;
            }
        }
        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Iterator,
            "Iterator",
            None,
        );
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
                let mut isubst = FxHashMap::default();
                if unify_type_pattern(iself, &match_ty, &pset, &mut isubst) {
                    return if expected_item.is_none() {
                        BoundResult::Satisfied
                    } else {
                        BoundResult::Unknown
                    };
                }
            }
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Iterator")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    pub(super) fn check_into_iterator_bound(
        &mut self,
        actual_ty: &TypeExpr,
        assoc_bindings: &[(String, TypeExpr)],
        subst: &FxHashMap<String, TypeExpr>,
        ctx: BoundCtx<'_>,
        depth: u8,
    ) -> BoundResult {
        if depth > 4 {
            return BoundResult::Unknown;
        }
        let BoundScope {
            crate_id: eff_crate,
            mod_id: eff_mod,
            inline: eff_inline,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
            || actual_ty.is_dyn_trait
        {
            return BoundResult::Unknown;
        }
        let cmp = ctx.as_scoped_cmp();
        let expected_item = assoc_bindings
            .iter()
            .find(|(k, _)| k == "Item")
            .map(|(_, v)| v.substitute_params(subst));

        let check_item_eq = |sess: &mut Self, yielded: &TypeExpr| -> BoundResult {
            match expected_item.as_ref() {
                Some(exp) => sess.compare_scoped_types(yielded, exp, cmp, 0),
                None => BoundResult::Satisfied,
            }
        };

        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => return BoundResult::Unsatisfied,
            OuterWrapper::SharedRef => {
                let inner_raw = actual_ty.peel_one_wrapper();
                if inner_raw.effective_outer_wrapper() == OuterWrapper::None && inner_raw.is_slice()
                {
                    return match inner_raw.args.first() {
                        Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, false)),
                        None => BoundResult::Satisfied,
                    };
                }
                let inner =
                    self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, inner_raw);
                if inner.effective_outer_wrapper() == OuterWrapper::None && inner.is_slice() {
                    return match inner.args.first() {
                        Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, false)),
                        None => BoundResult::Satisfied,
                    };
                }
                if inner.effective_outer_wrapper() != OuterWrapper::None {
                    // `&&T` / `&&mut T` never implement `IntoIterator` in stdlib.
                    if !self.type_may_involve_local_adt(&inner, eff_crate, eff_mod, eff_inline, 0) {
                        return BoundResult::Unsatisfied;
                    }
                    return BoundResult::Unknown;
                }
                if inner.is_tuple()
                    || inner.is_fn_ptr()
                    || self
                        .resolve_builtin_primitive_in_scope(eff_crate, eff_mod, eff_inline, &inner)
                        .is_some()
                {
                    return BoundResult::Unsatisfied;
                }
                if let Some((adt_gid, expanded)) =
                    self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &inner)
                    && let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay)
                {
                    let cname = self.resolver.world().crate_name(adt_gid.crate_id);
                    let ahead = strip_raw_ident(&adt_info.name);
                    if matches!(cname, "core" | "alloc" | "std") {
                        if matches!(
                            ahead,
                            "Vec"
                                | "VecDeque"
                                | "LinkedList"
                                | "BinaryHeap"
                                | "HashSet"
                                | "BTreeSet"
                                | "Option"
                                | "Result"
                        ) {
                            return match expanded.args.first() {
                                Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, false)),
                                None => BoundResult::Satisfied,
                            };
                        }
                        if matches!(ahead, "HashMap" | "BTreeMap") {
                            if let (Some(k), Some(v)) =
                                (expanded.args.first(), expanded.args.get(1))
                            {
                                let pair = TypeExpr::tuple(vec![
                                    wrap_ref_ty(k, false),
                                    wrap_ref_ty(v, false),
                                ]);
                                return check_item_eq(self, &pair);
                            }
                            return BoundResult::Satisfied;
                        }
                        if matches!(
                            ahead,
                            "String"
                                | "Path"
                                | "PathBuf"
                                | "OsStr"
                                | "OsString"
                                | "CStr"
                                | "CString"
                                | "Range"
                                | "RangeInclusive"
                                | "RangeFrom"
                                | "RangeTo"
                                | "RangeToInclusive"
                                | "RangeFull"
                                | "Iter"
                                | "IterMut"
                                | "IntoIter"
                                | "Rev"
                                | "Map"
                                | "Filter"
                                | "FilterMap"
                                | "FlatMap"
                                | "Flatten"
                                | "Chain"
                                | "Zip"
                                | "Enumerate"
                                | "Peekable"
                                | "Skip"
                                | "Take"
                                | "SkipWhile"
                                | "TakeWhile"
                                | "StepBy"
                                | "Cloned"
                                | "Copied"
                                | "Cycle"
                                | "Fuse"
                                | "Inspect"
                                | "Scan"
                                | "Drain"
                                | "Chars"
                                | "CharIndices"
                                | "Bytes"
                                | "Lines"
                                | "Split"
                                | "Keys"
                                | "Values"
                                | "ValuesMut"
                                | "Once"
                                | "Empty"
                                | "Repeat"
                                | "FromFn"
                                | "Successors"
                        ) {
                            return BoundResult::Unsatisfied;
                        }
                    }
                }
                return BoundResult::Unknown;
            }
            OuterWrapper::MutableRef => {
                let inner_raw = actual_ty.peel_one_wrapper();
                if inner_raw.effective_outer_wrapper() == OuterWrapper::None && inner_raw.is_slice()
                {
                    return match inner_raw.args.first() {
                        Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, true)),
                        None => BoundResult::Satisfied,
                    };
                }
                let inner =
                    self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, inner_raw);
                if inner.effective_outer_wrapper() == OuterWrapper::None && inner.is_slice() {
                    return match inner.args.first() {
                        Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, true)),
                        None => BoundResult::Satisfied,
                    };
                }
                if inner.effective_outer_wrapper() != OuterWrapper::None {
                    // `&mut (&mut I)` implements `Iterator` (hence `IntoIterator`) iff `&mut I: Iterator`;
                    // `&mut (&T)` / `&mut (*const T)` / `&mut (*mut T)` only via `Iterator` on inner.
                    return self.check_iterator_bound(
                        &inner,
                        assoc_bindings,
                        subst,
                        ctx,
                        depth + 1,
                    );
                }
                if inner.is_tuple()
                    || inner.is_fn_ptr()
                    || self
                        .resolve_builtin_primitive_in_scope(eff_crate, eff_mod, eff_inline, &inner)
                        .is_some()
                {
                    return BoundResult::Unsatisfied;
                }
                if !inner.is_global
                    && inner.path.len() == 1
                    && param_env.type_params.contains_key(&inner.path[0])
                {
                    return self.check_iterator_bound(
                        &inner,
                        assoc_bindings,
                        subst,
                        ctx,
                        depth + 1,
                    );
                }
                if let Some((adt_gid, expanded)) =
                    self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &inner)
                    && let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay)
                {
                    let cname = self.resolver.world().crate_name(adt_gid.crate_id);
                    let ahead = strip_raw_ident(&adt_info.name);
                    if matches!(cname, "core" | "alloc" | "std") {
                        // `&mut Range<Idx>` / `&mut RangeInclusive<Idx>` / `&mut RangeFrom<Idx>`
                        // implement `Iterator` (hence `IntoIterator`) with owned `Item = Idx` iff
                        // `Idx: Step` via `impl<I: Iterator + ?Sized> Iterator for &mut I`!
                        if matches!(ahead, "Range" | "RangeInclusive" | "RangeFrom") {
                            return match expanded.args.first() {
                                Some(idx_ty) => {
                                    let step_res = self.check_step_bound(
                                        idx_ty, eff_crate, eff_mod, eff_inline, param_env,
                                    );
                                    if step_res == BoundResult::Unsatisfied {
                                        return BoundResult::Unsatisfied;
                                    }
                                    if expected_item.is_some() {
                                        let item_res = check_item_eq(self, idx_ty);
                                        if item_res == BoundResult::Unsatisfied {
                                            return BoundResult::Unsatisfied;
                                        }
                                        if step_res == BoundResult::Satisfied {
                                            return item_res;
                                        }
                                        return BoundResult::Unknown;
                                    }
                                    step_res
                                }
                                None => BoundResult::Unknown,
                            };
                        }
                        if matches!(
                            ahead,
                            "Vec" | "VecDeque" | "LinkedList" | "Option" | "Result"
                        ) {
                            return match expanded.args.first() {
                                Some(elem) => check_item_eq(self, &wrap_ref_ty(elem, true)),
                                None => BoundResult::Satisfied,
                            };
                        }
                        if matches!(ahead, "HashMap" | "BTreeMap") {
                            if let (Some(k), Some(v)) =
                                (expanded.args.first(), expanded.args.get(1))
                            {
                                let pair = TypeExpr::tuple(vec![
                                    wrap_ref_ty(k, false),
                                    wrap_ref_ty(v, true),
                                ]);
                                return check_item_eq(self, &pair);
                            }
                            return BoundResult::Satisfied;
                        }
                        if matches!(
                            ahead,
                            "String"
                                | "Path"
                                | "PathBuf"
                                | "OsStr"
                                | "OsString"
                                | "CStr"
                                | "CString"
                                | "HashSet"
                                | "BTreeSet"
                                | "BinaryHeap"
                                | "RangeTo"
                                | "RangeToInclusive"
                                | "RangeFull"
                        ) {
                            return BoundResult::Unsatisfied;
                        }
                    }
                }
                // Sysroot iterators (`&mut slice::IterMut`, `&mut iter::Rev`, `&mut vec::IntoIter`)
                // and user iterators: `&mut I` satisfies `IntoIterator` via `impl<I: Iterator> Iterator for &mut I`.
                // Propagate `Unsatisfied` when `inner` is a sysroot type (whose `&mut Self` has no
                // non-Iterator `IntoIterator` impl outside the collections handled above).
                let is_sysroot_inner = self
                    .resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &inner)
                    .is_some_and(|(gid, _)| {
                        matches!(
                            self.resolver.world().crate_name(gid.crate_id),
                            "core" | "alloc" | "std"
                        )
                    });
                let iter_res =
                    self.check_iterator_bound(&inner, assoc_bindings, subst, ctx, depth + 1);
                if iter_res == BoundResult::Satisfied
                    || (iter_res == BoundResult::Unsatisfied && is_sysroot_inner)
                {
                    return iter_res;
                }
                return BoundResult::Unknown;
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_slice() {
            return if actual_ty.is_array {
                match actual_ty.args.first() {
                    Some(elem) => check_item_eq(self, elem),
                    None => BoundResult::Satisfied,
                }
            } else {
                BoundResult::Unsatisfied
            };
        }
        if actual_ty.is_tuple() || actual_ty.is_fn_ptr() {
            return BoundResult::Unsatisfied;
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                if let Some(bs) = param_env.bounds_by_param.get(h).cloned() {
                    for b in &bs {
                        if matches!(
                            self.resolve_std_special_trait_in_scope(
                                eff_crate,
                                eff_mod,
                                eff_inline,
                                &b.trait_path,
                                b.is_global,
                            ),
                            Some(StdSpecialTrait::IntoIterator | StdSpecialTrait::Iterator)
                        ) {
                            if let Some(ref exp_item) = expected_item
                                && let Some((_, bound_item)) =
                                    b.assoc_bindings.iter().find(|(k, _)| k == "Item")
                            {
                                return self.compare_scoped_types(bound_item, exp_item, cmp, 0);
                            }
                            return BoundResult::Satisfied;
                        }
                    }
                }
                return BoundResult::Unknown;
            }
            if h == "()" || h == "str" || primitive_world_ty(h).is_some() {
                return BoundResult::Unsatisfied;
            }
        }
        let actual_expanded =
            self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, actual_ty.clone());
        if actual_expanded.effective_outer_wrapper() != OuterWrapper::None {
            return self.check_into_iterator_bound(
                &actual_expanded,
                assoc_bindings,
                subst,
                ctx,
                depth + 1,
            );
        }
        if actual_expanded.is_slice() {
            return if actual_expanded.is_array {
                match actual_expanded.args.first() {
                    Some(elem) => check_item_eq(self, elem),
                    None => BoundResult::Satisfied,
                }
            } else {
                BoundResult::Unsatisfied
            };
        }
        if actual_expanded.is_tuple()
            || actual_expanded.is_fn_ptr()
            || self
                .resolve_builtin_primitive_in_scope(
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    &actual_expanded,
                )
                .is_some()
        {
            return BoundResult::Unsatisfied;
        }
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &actual_expanded)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            // `Range<Idx>`, `RangeInclusive<Idx>`, and `RangeFrom<Idx>` implement `Iterator`
            // (and therefore `IntoIterator`) ONLY when `Idx: core::iter::Step`!
            if matches!(adt_head.as_str(), "Range" | "RangeInclusive" | "RangeFrom") {
                return match expanded.args.first() {
                    Some(idx_ty) => {
                        let step_res = self
                            .check_step_bound(idx_ty, eff_crate, eff_mod, eff_inline, param_env);
                        if step_res == BoundResult::Unsatisfied {
                            return BoundResult::Unsatisfied;
                        }
                        if expected_item.is_some() {
                            let item_res = check_item_eq(self, idx_ty);
                            if item_res == BoundResult::Unsatisfied {
                                return BoundResult::Unsatisfied;
                            }
                            if step_res == BoundResult::Satisfied {
                                return item_res;
                            }
                            return BoundResult::Unknown;
                        }
                        step_res
                    }
                    None => BoundResult::Unknown,
                };
            }
            if matches!(
                adt_head.as_str(),
                "Vec"
                    | "VecDeque"
                    | "LinkedList"
                    | "BinaryHeap"
                    | "HashSet"
                    | "BTreeSet"
                    | "Option"
                    | "Result"
            ) {
                return match expanded.args.first() {
                    Some(elem) => check_item_eq(self, elem),
                    None => BoundResult::Satisfied,
                };
            }
            if matches!(adt_head.as_str(), "HashMap" | "BTreeMap") {
                if let (Some(k), Some(v)) = (expanded.args.first(), expanded.args.get(1)) {
                    let pair = TypeExpr::tuple(vec![k.clone(), v.clone()]);
                    return check_item_eq(self, &pair);
                }
                return BoundResult::Satisfied;
            }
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
                    | "RangeTo"
                    | "RangeToInclusive"
                    | "RangeFull"
                    | "AtomicBool"
                    | "AtomicUsize"
                    | "AtomicIsize"
            ) {
                return BoundResult::Unsatisfied;
            }
        }
        // Check explicit `impl IntoIterator` or blanket `impl Iterator` (covers custom user
        // iterators, user same-name `struct Range<T>`, and std iterator adapters).
        let match_ty = with_canonical_head(&expanded, &adt_head);
        let into_impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::IntoIterator,
            "IntoIterator",
            None,
        );
        if !into_impls.explicit_sigs.is_empty() {
            for (_, _, _, psig) in &into_impls.explicit_sigs {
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
                let mut isubst = FxHashMap::default();
                if unify_type_pattern(iself, &match_ty, &pset, &mut isubst) {
                    return BoundResult::Satisfied;
                }
            }
        }
        let iter_impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Iterator,
            "Iterator",
            None,
        );
        if !iter_impls.explicit_sigs.is_empty() {
            for (_, _, _, psig) in &iter_impls.explicit_sigs {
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
                let mut isubst = FxHashMap::default();
                if unify_type_pattern(iself, &match_ty, &pset, &mut isubst) {
                    return BoundResult::Satisfied;
                }
            }
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "IntoIterator")
            && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Iterator")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    /// Compare two scoped `TypeExpr`s by canonical primitive / wrapper / `GlobalDefId` identity,
    /// performing bounded alias expansion ONLY when primitives don't immediately match.
    /// Never falls back to last-segment string equality when both sides resolve to distinct defs.
    pub(super) fn compare_scoped_types(
        &mut self,
        a: &TypeExpr,
        b: &TypeExpr,
        cmp: ScopedTypeCmp<'_>,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        let BoundScope {
            crate_id: a_crate,
            mod_id: a_mod,
            inline: a_inline,
        } = cmp.a;
        let BoundScope {
            crate_id: b_crate,
            mod_id: b_mod,
            inline: b_inline,
        } = cmp.b;
        let param_env = cmp.param_env;
        if crate::tier2::helpers::contains_wildcard(a)
            || crate::tier2::helpers::contains_wildcard(b)
            || a.is_closure()
            || b.is_closure()
            || a.is_impl_trait
            || b.is_impl_trait
            || a.is_dyn_trait
            || b.is_dyn_trait
        {
            return BoundResult::Unknown;
        }
        if (!a.is_global
            && a.path.len() == 1
            && (a.path[0] == "_"
                || a.path[0] == "Self"
                || param_env.type_params.contains_key(&a.path[0])))
            || (!b.is_global
                && b.path.len() == 1
                && (b.path[0] == "_"
                    || b.path[0] == "Self"
                    || param_env.type_params.contains_key(&b.path[0])))
        {
            return BoundResult::Unknown;
        }
        // Fast path: scope-aware built-in primitive check (handles bare `u8`, `std::primitive::u8`,
        // `core::primitive::u8`, while honoring local `struct u8;` / `mod std;` shadowing).
        let prim_a0 = self.resolve_builtin_primitive_in_scope(a_crate, a_mod, a_inline, a);
        let prim_b0 = self.resolve_builtin_primitive_in_scope(b_crate, b_mod, b_inline, b);
        if let (Some(pa), Some(pb)) = (prim_a0, prim_b0) {
            return if pa == pb {
                BoundResult::Satisfied
            } else {
                BoundResult::Unsatisfied
            };
        }

        // Expand top-level type aliases in each side's own lexical scope only when needed.
        let a_exp = if a.effective_outer_wrapper() == OuterWrapper::None
            && !a.is_slice()
            && !a.is_tuple()
            && !a.is_fn_ptr()
            && prim_a0.is_none()
        {
            self.expand_type_alias_in_scope(a_crate, a_mod, a_inline, a.clone())
        } else {
            a.clone()
        };
        let b_exp = if b.effective_outer_wrapper() == OuterWrapper::None
            && !b.is_slice()
            && !b.is_tuple()
            && !b.is_fn_ptr()
            && prim_b0.is_none()
        {
            self.expand_type_alias_in_scope(b_crate, b_mod, b_inline, b.clone())
        } else {
            b.clone()
        };

        if crate::tier2::helpers::contains_wildcard(&a_exp)
            || crate::tier2::helpers::contains_wildcard(&b_exp)
            || (!a_exp.is_global
                && a_exp.path.len() == 1
                && (a_exp.path[0] == "Self" || param_env.type_params.contains_key(&a_exp.path[0])))
            || (!b_exp.is_global
                && b_exp.path.len() == 1
                && (b_exp.path[0] == "Self" || param_env.type_params.contains_key(&b_exp.path[0])))
        {
            return BoundResult::Unknown;
        }

        let wa = a_exp.effective_outer_wrapper();
        let wb = b_exp.effective_outer_wrapper();
        if wa != wb {
            return BoundResult::Unsatisfied;
        }
        if wa != OuterWrapper::None {
            let ua = a_exp.peel_one_wrapper();
            let ub = b_exp.peel_one_wrapper();
            return self.compare_scoped_types(&ua, &ub, cmp, depth + 1);
        }

        let prim_a = prim_a0
            .or_else(|| self.resolve_builtin_primitive_in_scope(a_crate, a_mod, a_inline, &a_exp));
        let prim_b = prim_b0
            .or_else(|| self.resolve_builtin_primitive_in_scope(b_crate, b_mod, b_inline, &b_exp));
        match (prim_a, prim_b) {
            (Some(pa), Some(pb)) => {
                return if pa == pb {
                    BoundResult::Satisfied
                } else {
                    BoundResult::Unsatisfied
                };
            }
            (Some(_), None) | (None, Some(_)) => return BoundResult::Unsatisfied,
            (None, None) => {}
        }

        if a_exp.is_slice() || b_exp.is_slice() {
            if a_exp.is_slice() != b_exp.is_slice() || a_exp.is_array != b_exp.is_array {
                return BoundResult::Unsatisfied;
            }
            if a_exp.is_array
                && let (Some(la), Some(lb)) = (a_exp.array_len, b_exp.array_len)
                && la != lb
            {
                return BoundResult::Unsatisfied;
            }
            let elem_res = match (a_exp.args.first(), b_exp.args.first()) {
                (Some(ea), Some(eb)) => self.compare_scoped_types(ea, eb, cmp, depth + 1),
                _ => BoundResult::Unknown,
            };
            if a_exp.is_array
                && elem_res == BoundResult::Satisfied
                && (a_exp.array_len.is_none() || b_exp.array_len.is_none())
            {
                return BoundResult::Unknown;
            }
            return elem_res;
        }

        if a_exp.is_tuple() || b_exp.is_tuple() {
            if a_exp.is_tuple() != b_exp.is_tuple() || a_exp.args.len() != b_exp.args.len() {
                return BoundResult::Unsatisfied;
            }
            let pairs: Vec<(&TypeExpr, &TypeExpr)> =
                a_exp.args.iter().zip(b_exp.args.iter()).collect();
            return self.check_all_bound_args(&pairs, |this, &(ea, eb)| {
                this.compare_scoped_types(ea, eb, cmp, depth + 1)
            });
        }

        if a_exp.is_fn_ptr() || b_exp.is_fn_ptr() {
            return if a_exp.is_fn_ptr() != b_exp.is_fn_ptr() {
                BoundResult::Unsatisfied
            } else {
                BoundResult::Unknown
            };
        }

        let Some((gid_a, norm_a)) = self.resolve_adt_for_bound(a_crate, a_mod, a_inline, &a_exp)
        else {
            return BoundResult::Unknown;
        };
        let Some((gid_b, norm_b)) = self.resolve_adt_for_bound(b_crate, b_mod, b_inline, &b_exp)
        else {
            return BoundResult::Unknown;
        };
        if gid_a != gid_b {
            return BoundResult::Unsatisfied;
        }
        if norm_a.args.is_empty() && norm_b.args.is_empty() {
            return BoundResult::Satisfied;
        }
        if norm_a.args.len() != norm_b.args.len() {
            return BoundResult::Unknown;
        }
        let pairs: Vec<(&TypeExpr, &TypeExpr)> =
            norm_a.args.iter().zip(norm_b.args.iter()).collect();
        self.check_all_bound_args(&pairs, |this, &(ea, eb)| {
            this.compare_scoped_types(ea, eb, cmp, depth + 1)
        })
    }

    /// Returns `true` when `ty` mentions or resolves to any non-sysroot (local/user) ADT, meaning
    /// Rust's orphan rules allow a downstream crate to implement a foreign trait like `AsRef<ty>`
    /// even for stdlib `Self` types such as `String` or `Vec<T>`.
    pub(super) fn type_may_involve_local_adt(
        &mut self,
        ty: &TypeExpr,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        depth: u8,
    ) -> bool {
        if depth > 4 {
            return true;
        }
        if self
            .resolve_builtin_primitive_in_scope(scope_crate, scope_mod, scope_inline, ty)
            .is_some()
        {
            return false;
        }
        if ty.effective_outer_wrapper() != OuterWrapper::None {
            let inner = crate::tier2::helpers::unref_ty(ty);
            return self.type_may_involve_local_adt(
                &inner,
                scope_crate,
                scope_mod,
                scope_inline,
                depth + 1,
            );
        }
        if ty.is_slice() || ty.is_tuple() {
            return ty.args.iter().any(|a| {
                self.type_may_involve_local_adt(a, scope_crate, scope_mod, scope_inline, depth + 1)
            });
        }
        let expanded =
            self.expand_type_alias_in_scope(scope_crate, scope_mod, scope_inline, ty.clone());
        if self
            .resolve_builtin_primitive_in_scope(scope_crate, scope_mod, scope_inline, &expanded)
            .is_some()
        {
            return false;
        }
        if expanded.effective_outer_wrapper() != OuterWrapper::None {
            let inner = crate::tier2::helpers::unref_ty(&expanded);
            return self.type_may_involve_local_adt(
                &inner,
                scope_crate,
                scope_mod,
                scope_inline,
                depth + 1,
            );
        }
        if expanded.is_slice() || expanded.is_tuple() {
            return expanded.args.iter().any(|a| {
                self.type_may_involve_local_adt(a, scope_crate, scope_mod, scope_inline, depth + 1)
            });
        }
        let Some((gid, exp)) =
            self.resolve_adt_for_bound(scope_crate, scope_mod, scope_inline, &expanded)
        else {
            return true;
        };
        let cname = self.resolver.world().crate_name(gid.crate_id);
        if !matches!(cname, "core" | "alloc" | "std") {
            return true;
        }
        exp.args.iter().any(|a| {
            self.type_may_involve_local_adt(a, scope_crate, scope_mod, scope_inline, depth + 1)
        })
    }

    pub(super) fn check_as_ref_bound(
        &mut self,
        actual_ty: &TypeExpr,
        bound_args: &[TypeExpr],
        subst: &FxHashMap<String, TypeExpr>,
        ctx: BoundCtx<'_>,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: impl_inline,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: eff_crate,
            mod_id: eff_mod,
            inline: eff_inline,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        match actual_ty.effective_outer_wrapper() {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => return BoundResult::Unsatisfied,
            OuterWrapper::SharedRef | OuterWrapper::MutableRef => {
                // `core::convert` blanket: `impl<T: ?Sized, U: ?Sized> AsRef<U> for &T / &mut T where T: AsRef<U>`.
                let inner = actual_ty.peel_one_wrapper();
                return self.check_as_ref_bound(&inner, bound_args, subst, ctx, depth + 1);
            }
            OuterWrapper::None => {}
        }
        if actual_ty.is_fn_ptr() {
            return BoundResult::Unsatisfied;
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" || param_env.type_params.contains_key(h) {
                return BoundResult::Unknown;
            }
        }

        // Resolve and classify the target type `U` in `AsRef<U>` BEFORE rejecting primitives or
        // tuples, because Rust's orphan rules allow `impl AsRef<LocalMark> for u8` and
        // `impl AsRef<LocalMark> for (u8, u8)`!
        let Some(raw_target) = bound_args.first() else {
            return BoundResult::Unknown;
        };
        let target_sub = raw_target.substitute_params(subst);
        if crate::tier2::helpers::contains_wildcard(&target_sub)
            || target_sub.is_closure()
            || target_sub.is_impl_trait
            || target_sub.is_dyn_trait
        {
            return BoundResult::Unknown;
        }
        if !target_sub.is_global
            && target_sub.path.len() == 1
            && (target_sub.path[0] == "Self"
                || param_env.type_params.contains_key(&target_sub.path[0]))
        {
            return BoundResult::Unknown;
        }
        let target_ty =
            self.expand_type_alias_in_scope(impl_crate, impl_mod, impl_inline, target_sub);

        enum AsRefTarget {
            Str,
            Slice(TypeExpr),
            Path,
            OsStr,
            CStr,
            SysAdt(GlobalDefId, TypeExpr),
            UserAdt(GlobalDefId, TypeExpr),
            Other,
        }
        let target_kind = if self.resolve_builtin_primitive_in_scope(
            impl_crate,
            impl_mod,
            impl_inline,
            &target_ty,
        ) == Some("str")
        {
            AsRefTarget::Str
        } else if target_ty.effective_outer_wrapper() == OuterWrapper::None
            && target_ty.is_slice()
            && !target_ty.is_array
            && let Some(elem) = target_ty.args.first()
        {
            AsRefTarget::Slice(elem.clone())
        } else if target_ty.effective_outer_wrapper() == OuterWrapper::None
            && let Some((tgid, texp)) =
                self.resolve_adt_for_bound(impl_crate, impl_mod, impl_inline, &target_ty)
            && let Some(tinfo) = self.resolver.def_info(tgid, self.overlay)
        {
            let tcname = self.resolver.world().crate_name(tgid.crate_id);
            let thead = strip_raw_ident(&tinfo.name);
            if matches!(tcname, "core" | "alloc" | "std") {
                match thead {
                    "Path" => AsRefTarget::Path,
                    "OsStr" => AsRefTarget::OsStr,
                    "CStr" => AsRefTarget::CStr,
                    _ => AsRefTarget::SysAdt(tgid, texp),
                }
            } else {
                AsRefTarget::UserAdt(tgid, texp)
            }
        } else {
            AsRefTarget::Other
        };

        // Determine if the target type `U` involves any non-sysroot local ADT (so orphan rules
        // allow local `impl AsRef<U> for StdType / Primitive / Tuple`).
        let target_has_local = match &target_kind {
            AsRefTarget::Str | AsRefTarget::Path | AsRefTarget::OsStr | AsRefTarget::CStr => false,
            AsRefTarget::UserAdt(..) | AsRefTarget::Other => true,
            AsRefTarget::Slice(te) => {
                self.type_may_involve_local_adt(te, impl_crate, impl_mod, impl_inline, 0)
            }
            AsRefTarget::SysAdt(_, texp) => texp
                .args
                .iter()
                .any(|a| self.type_may_involve_local_adt(a, impl_crate, impl_mod, impl_inline, 0)),
        };

        // Expand alias on `actual_ty` before primitive/tuple/slice/ADT dispatch.
        let actual_expanded =
            self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, actual_ty.clone());
        if actual_expanded.effective_outer_wrapper() != OuterWrapper::None {
            return self.check_as_ref_bound(&actual_expanded, bound_args, subst, ctx, depth + 1);
        }

        // Built-in `str` vs non-`str` primitives (`u8`, `()`, ...) and tuples (`(u8, u8)`).
        if let Some(prim) = self.resolve_builtin_primitive_in_scope(
            eff_crate,
            eff_mod,
            eff_inline,
            &actual_expanded,
        ) {
            if prim == "str" {
                return match target_kind {
                    AsRefTarget::Str | AsRefTarget::Path | AsRefTarget::OsStr => {
                        BoundResult::Satisfied
                    }
                    AsRefTarget::Slice(ref te) => {
                        let res = self.compare_scoped_types(
                            &TypeExpr::simple("u8"),
                            te,
                            ScopedTypeCmp::new(
                                BoundScope::new(eff_crate, eff_mod, eff_inline),
                                BoundScope::new(impl_crate, impl_mod, impl_inline),
                                param_env,
                            ),
                            0,
                        );
                        if res == BoundResult::Unsatisfied && target_has_local {
                            BoundResult::Unknown
                        } else {
                            res
                        }
                    }
                    AsRefTarget::CStr | AsRefTarget::SysAdt(..) if !target_has_local => {
                        BoundResult::Unsatisfied
                    }
                    _ => {
                        if target_has_local {
                            self.check_explicit_local_as_ref_for_non_adt(
                                "str",
                                &actual_expanded,
                                &target_ty,
                                ctx,
                            )
                        } else {
                            BoundResult::Unknown
                        }
                    }
                };
            }
            if !target_has_local {
                return BoundResult::Unsatisfied;
            }
            let head = if prim == "()" { "(tuple)" } else { prim };
            return self.check_explicit_local_as_ref_for_non_adt(
                head,
                &actual_expanded,
                &target_ty,
                ctx,
            );
        }

        if actual_expanded.is_tuple() {
            if !target_has_local {
                return BoundResult::Unsatisfied;
            }
            return self.check_explicit_local_as_ref_for_non_adt(
                "(tuple)",
                &actual_expanded,
                &target_ty,
                ctx,
            );
        }

        // Built-in slices `[E]` and arrays `[E; N]`.
        if actual_expanded.is_slice() {
            match target_kind {
                AsRefTarget::Slice(ref te) => {
                    if let Some(ae) = actual_expanded.args.first() {
                        let res = self.compare_scoped_types(
                            ae,
                            te,
                            ScopedTypeCmp::new(
                                BoundScope::new(eff_crate, eff_mod, eff_inline),
                                BoundScope::new(impl_crate, impl_mod, impl_inline),
                                param_env,
                            ),
                            0,
                        );
                        if res == BoundResult::Satisfied || !target_has_local {
                            return res;
                        }
                    } else {
                        return BoundResult::Unknown;
                    }
                }
                AsRefTarget::Str
                | AsRefTarget::Path
                | AsRefTarget::OsStr
                | AsRefTarget::CStr
                | AsRefTarget::SysAdt(..)
                    if !target_has_local =>
                {
                    return BoundResult::Unsatisfied;
                }
                _ => {}
            }
            if !target_has_local {
                return BoundResult::Unsatisfied;
            }
            return self.check_explicit_local_as_ref_for_non_adt(
                "[slice]",
                &actual_expanded,
                &target_ty,
                ctx,
            );
        }

        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &actual_expanded)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        let is_sysroot_self = matches!(cname, "core" | "alloc" | "std");
        if is_sysroot_self {
            match adt_head.as_str() {
                "String" => match target_kind {
                    AsRefTarget::Str | AsRefTarget::Path | AsRefTarget::OsStr => {
                        return BoundResult::Satisfied;
                    }
                    AsRefTarget::Slice(ref te) if !target_has_local => {
                        return self.compare_scoped_types(
                            &TypeExpr::simple("u8"),
                            te,
                            ScopedTypeCmp::new(
                                BoundScope::new(eff_crate, eff_mod, eff_inline),
                                BoundScope::new(impl_crate, impl_mod, impl_inline),
                                param_env,
                            ),
                            0,
                        );
                    }
                    AsRefTarget::CStr | AsRefTarget::SysAdt(..) if !target_has_local => {
                        return BoundResult::Unsatisfied;
                    }
                    // Target involves a local ADT (e.g. `impl AsRef<Marker> for String`): fall
                    // through to explicit impl lookup instead of returning a false `Unsatisfied`!
                    _ => {}
                },
                "Vec" => match target_kind {
                    AsRefTarget::Slice(ref te) => {
                        if let Some(ae) = expanded.args.first() {
                            let res = self.compare_scoped_types(
                                ae,
                                te,
                                ScopedTypeCmp::new(
                                    BoundScope::new(eff_crate, eff_mod, eff_inline),
                                    BoundScope::new(impl_crate, impl_mod, impl_inline),
                                    param_env,
                                ),
                                0,
                            );
                            if res == BoundResult::Satisfied || !target_has_local {
                                return res;
                            }
                        } else {
                            return BoundResult::Unknown;
                        }
                    }
                    AsRefTarget::SysAdt(tgid, ref texp) if tgid == adt_gid => {
                        if let (Some(ae), Some(te)) = (expanded.args.first(), texp.args.first()) {
                            let res = self.compare_scoped_types(
                                ae,
                                te,
                                ScopedTypeCmp::new(
                                    BoundScope::new(eff_crate, eff_mod, eff_inline),
                                    BoundScope::new(impl_crate, impl_mod, impl_inline),
                                    param_env,
                                ),
                                0,
                            );
                            if res == BoundResult::Satisfied || !target_has_local {
                                return res;
                            }
                        } else {
                            return BoundResult::Unknown;
                        }
                    }
                    AsRefTarget::Str
                    | AsRefTarget::Path
                    | AsRefTarget::OsStr
                    | AsRefTarget::CStr
                    | AsRefTarget::SysAdt(..)
                        if !target_has_local =>
                    {
                        return BoundResult::Unsatisfied;
                    }
                    _ => {}
                },
                "Path" | "PathBuf" | "OsStr" | "OsString" => match target_kind {
                    AsRefTarget::Path | AsRefTarget::OsStr => return BoundResult::Satisfied,
                    AsRefTarget::Str
                    | AsRefTarget::Slice(_)
                    | AsRefTarget::CStr
                    | AsRefTarget::SysAdt(..)
                        if !target_has_local =>
                    {
                        return BoundResult::Unsatisfied;
                    }
                    _ => {}
                },
                "CStr" | "CString" => match target_kind {
                    AsRefTarget::CStr => return BoundResult::Satisfied,
                    AsRefTarget::Str
                    | AsRefTarget::Slice(_)
                    | AsRefTarget::Path
                    | AsRefTarget::OsStr
                    | AsRefTarget::SysAdt(..)
                        if !target_has_local =>
                    {
                        return BoundResult::Unsatisfied;
                    }
                    _ => {}
                },
                "Box" | "Arc" | "Rc" | "Cow" => {
                    if let Some(inner) = expanded.args.first() {
                        // `Box<T>`/`Arc<T>`/`Rc<T>`/`Cow<B>` implement `AsRef<T>` directly (and
                        // `Cow<str>` also implements `AsRef<Path>`/`AsRef<OsStr>`).
                        if matches!(
                            (&target_kind, inner.head_name()),
                            (AsRefTarget::Str, Some("str"))
                                | (AsRefTarget::Path, Some("Path"))
                                | (AsRefTarget::OsStr, Some("OsStr"))
                                | (AsRefTarget::CStr, Some("CStr"))
                        ) {
                            return BoundResult::Satisfied;
                        }
                        if let AsRefTarget::Slice(ref te) = target_kind
                            && inner.is_slice()
                            && let Some(ae) = inner.args.first()
                        {
                            return self.compare_scoped_types(
                                ae,
                                te,
                                ScopedTypeCmp::new(
                                    BoundScope::new(eff_crate, eff_mod, eff_inline),
                                    BoundScope::new(impl_crate, impl_mod, impl_inline),
                                    param_env,
                                ),
                                0,
                            );
                        }
                        if adt_head == "Cow"
                            && inner.head_name() == Some("str")
                            && matches!(target_kind, AsRefTarget::Path | AsRefTarget::OsStr)
                        {
                            return BoundResult::Satisfied;
                        }
                        if !target_has_local {
                            return BoundResult::Unknown;
                        }
                    } else {
                        return BoundResult::Unknown;
                    }
                }
                "Option" | "Result" | "HashMap" | "HashSet" | "BTreeMap" | "BTreeSet"
                | "VecDeque" | "LinkedList" | "BinaryHeap" | "Duration" | "Instant"
                | "SystemTime" | "Range" | "RangeInclusive" | "RangeFrom" | "RangeTo"
                | "RangeToInclusive" | "RangeFull" | "File" | "Mutex" | "RwLock" | "Cell"
                | "RefCell"
                    if !target_has_local =>
                {
                    return BoundResult::Unsatisfied;
                }
                _ => {}
            }
        }

        // Check explicit `impl AsRef<U> for Adt` in overlay and shards!
        // Compute exact orphan-rule target crate when `U` is a non-generic concrete user ADT or
        // slice of one, avoiding unrelated crate shard faults (e.g. `serde`/`memchr`/`crossbeam-*`).
        let as_ref_target_crate = match &target_kind {
            AsRefTarget::UserAdt(tgid, texp) if texp.args.is_empty() => Some(tgid.crate_id),
            AsRefTarget::Slice(te) if te.args.is_empty() => self
                .resolve_adt_for_bound(impl_crate, impl_mod, impl_inline, te)
                .filter(|(_, texp)| texp.args.is_empty())
                .map(|(tgid, _)| tgid.crate_id),
            AsRefTarget::Str | AsRefTarget::Path | AsRefTarget::OsStr | AsRefTarget::CStr => {
                Some(adt_gid.crate_id)
            }
            _ => None,
        };
        let mut canon_expanded = expanded.clone();
        canon_expanded.path = vec![adt_head.clone()];
        canon_expanded.is_global = false;
        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::AsRef,
            "AsRef",
            Some((eff_crate, as_ref_target_crate, is_sysroot_self)),
        );
        if !impls.explicit_sigs.is_empty() {
            for (icid, imod, imp_inline, psig) in &impls.explicit_sigs {
                // For sysroot `Self` types (`String`, `Vec`, `PathBuf`, etc.), all stdlib impls
                // were already checked exhaustively above; only check non-sysroot (local/user)
                // orphan-rule-legal impls here!
                if is_sysroot_self
                    && matches!(
                        self.resolver.world().crate_name(*icid),
                        "core" | "alloc" | "std"
                    )
                {
                    continue;
                }
                if !self.resolver.world().crate_reaches(*icid, eff_crate) {
                    continue;
                }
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
                let mut isubst = FxHashMap::default();
                if !unify_type_pattern(iself, &canon_expanded, &pset, &mut isubst) {
                    continue;
                }
                let Some(impl_target_raw) = parsed.trait_ty.as_ref().and_then(|tt| tt.args.first())
                else {
                    return BoundResult::Unknown;
                };
                let impl_target_sub = impl_target_raw.substitute_params(&isubst);
                let impl_target =
                    self.expand_type_alias_in_scope(*icid, *imod, imp_inline, impl_target_sub);
                let matched = match &target_kind {
                    AsRefTarget::Str => {
                        !impl_target.is_global
                            && impl_target.path.len() == 1
                            && impl_target.path[0] == "str"
                    }
                    AsRefTarget::Slice(te) => {
                        impl_target.is_slice()
                            && !impl_target.is_array
                            && impl_target.args.first().is_some_and(|ae| {
                                self.compare_scoped_types(
                                    ae,
                                    te,
                                    ScopedTypeCmp::new(
                                        BoundScope::new(*icid, *imod, imp_inline),
                                        BoundScope::new(impl_crate, impl_mod, impl_inline),
                                        param_env,
                                    ),
                                    0,
                                ) == BoundResult::Satisfied
                            })
                    }
                    AsRefTarget::Path => self
                        .resolve_adt_for_bound(*icid, *imod, imp_inline, &impl_target)
                        .and_then(|(g, _)| self.resolver.def_info(g, self.overlay).map(|i| (g, i)))
                        .is_some_and(|(g, i)| {
                            matches!(self.resolver.world().crate_name(g.crate_id), "std")
                                && strip_raw_ident(&i.name) == "Path"
                        }),
                    AsRefTarget::OsStr => self
                        .resolve_adt_for_bound(*icid, *imod, imp_inline, &impl_target)
                        .and_then(|(g, _)| self.resolver.def_info(g, self.overlay).map(|i| (g, i)))
                        .is_some_and(|(g, i)| {
                            matches!(self.resolver.world().crate_name(g.crate_id), "std")
                                && strip_raw_ident(&i.name) == "OsStr"
                        }),
                    AsRefTarget::CStr => self
                        .resolve_adt_for_bound(*icid, *imod, imp_inline, &impl_target)
                        .and_then(|(g, _)| self.resolver.def_info(g, self.overlay).map(|i| (g, i)))
                        .is_some_and(|(g, i)| {
                            matches!(
                                self.resolver.world().crate_name(g.crate_id),
                                "core" | "alloc" | "std"
                            ) && strip_raw_ident(&i.name) == "CStr"
                        }),
                    AsRefTarget::SysAdt(tgid, texp) | AsRefTarget::UserAdt(tgid, texp) => self
                        .resolve_adt_for_bound(*icid, *imod, imp_inline, &impl_target)
                        .is_some_and(|(g, iexp)| {
                            g == *tgid
                                && (texp.args.is_empty()
                                    || iexp.args.is_empty()
                                    || (iexp.args.len() == texp.args.len()
                                        && iexp.args.iter().zip(texp.args.iter()).all(
                                            |(ia, ta)| {
                                                self.compare_scoped_types(
                                                    ia,
                                                    ta,
                                                    ScopedTypeCmp::new(
                                                        BoundScope::new(*icid, *imod, imp_inline),
                                                        BoundScope::new(
                                                            impl_crate,
                                                            impl_mod,
                                                            impl_inline,
                                                        ),
                                                        param_env,
                                                    ),
                                                    0,
                                                ) != BoundResult::Unsatisfied
                                            },
                                        )))
                        }),
                    AsRefTarget::Other => {
                        crate::tier2::helpers::type_exprs_compatible(&impl_target, &target_ty)
                    }
                };
                if matched {
                    return BoundResult::Satisfied;
                }
            }
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "AsRef")
        {
            return BoundResult::Unsatisfied;
        }
        // For sysroot `Self` (e.g. `String`, `Vec<a::X>`) with a local target `AsRef<Marker>` or
        // `AsRef<[b::X]>`: by Rust orphan rules any legal impl must live in the local target's
        // defining crate. If no matching impl was found and the local target ADT has no hidden
        // macros, prove `Unsatisfied` cleanly!
        if is_sysroot_self {
            let local_target_gid = match &target_kind {
                AsRefTarget::UserAdt(tgid, _) => Some(*tgid),
                AsRefTarget::Slice(te) => self
                    .resolve_adt_for_bound(impl_crate, impl_mod, impl_inline, te)
                    .map(|(g, _)| g)
                    .filter(|g| {
                        !matches!(
                            self.resolver.world().crate_name(g.crate_id),
                            "core" | "alloc" | "std"
                        )
                    }),
                _ => None,
            };
            if let Some(tgid) = local_target_gid
                && let Some(tinfo) = self.resolver.def_info(tgid, self.overlay)
                && matches!(tinfo.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                && self.is_local_adt_without_hidden_trait_impl(
                    tgid,
                    strip_raw_ident(&tinfo.name),
                    "AsRef",
                )
            {
                return BoundResult::Unsatisfied;
            }
        }
        BoundResult::Unknown
    }
}
