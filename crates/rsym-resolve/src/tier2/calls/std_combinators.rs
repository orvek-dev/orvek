//! Fast stdlib combinator method inference and Iterator / IntoIterator item resolution.

use super::*;

#[inline]
fn is_opt_res_combinator(method: &str) -> bool {
    matches!(
        method,
        "unwrap"
            | "expect"
            | "unwrap_or"
            | "unwrap_or_default"
            | "unwrap_unchecked"
            | "unwrap_or_else"
            | "map"
            | "map_ok"
            | "map_err"
            | "map_or"
            | "map_or_else"
            | "and_then"
            | "or"
            | "or_else"
            | "filter"
            | "as_ref"
            | "as_mut"
            | "as_deref"
            | "as_deref_mut"
            | "cloned"
            | "copied"
            | "inspect"
            | "inspect_err"
            | "is_some_and"
            | "is_none_or"
            | "is_ok_and"
            | "is_err_and"
            | "flatten"
            | "transpose"
            | "zip"
            | "take"
            | "replace"
            | "insert"
            | "get_or_insert"
            | "get_or_insert_with"
            | "get_or_insert_default"
            | "xor"
            | "ok"
            | "err"
            | "unwrap_err"
            | "expect_err"
            | "ok_or"
            | "ok_or_else"
            | "with"
            | "try_with"
    )
}

#[inline]
fn is_iter_combinator(method: &str) -> bool {
    matches!(
        method,
        "map"
            | "filter"
            | "filter_map"
            | "flat_map"
            | "find"
            | "find_map"
            | "try_find"
            | "position"
            | "rposition"
            | "next"
            | "next_back"
            | "nth"
            | "nth_back"
            | "last"
            | "min"
            | "max"
            | "min_by"
            | "max_by"
            | "min_by_key"
            | "max_by_key"
            | "for_each"
            | "try_for_each"
            | "inspect"
            | "any"
            | "all"
            | "fold"
            | "try_fold"
            | "reduce"
            | "scan"
            | "partition"
            | "enumerate"
            | "zip"
            | "chain"
            | "flatten"
            | "cloned"
            | "copied"
            | "take"
            | "take_while"
            | "skip"
            | "skip_while"
            | "map_while"
            | "rev"
            | "peekable"
            | "fuse"
            | "step_by"
            | "cycle"
            | "by_ref"
            | "count"
            | "size_hint"
            | "sum"
            | "product"
            | "collect"
    )
}

impl<'a, 'r> FnInferCtx<'a, 'r> {
    /// Check whether `ty` resolves to a canonical standard-library (or standard-compatible
    /// hash/collection) type rather than a shadowing user struct with the same name.
    pub(super) fn is_canonical_std_adt(&mut self, ty: &TypeExpr) -> bool {
        if ty.is_slice() || ty.head_name() == Some("str") {
            return true;
        }
        if ty.is_impl_trait && ty.head_name() == Some("Iterator") {
            return true;
        }
        if let Some((_, unwrapped)) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            ty,
        ) {
            return is_std_or_common_collection_crate(
                self.session.resolver.world().crate_name(unwrapped.crate_id),
            );
        }
        !self.session.has_sysroot_core
    }

    /// Fallback for derived / primitive associated functions and std trait UFCS callbacks
    /// (`Self::default()`, `Foo::default()`, `u8::from(x)`, `str::trim`, `ToOwned::to_owned`).
    pub(super) fn try_infer_builtin_assoc_call(
        &mut self,
        segs: &[&str],
        is_global: bool,
        turbo_args: &[TypeExpr],
        param_tys: &[TypeExpr],
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let method = *segs.last()?;
        let prefix = &segs[..segs.len() - 1];
        let owner = *prefix.last()?;

        // 1. Primitive & canonical std trait UFCS helpers (`str::trim`, `u8::from`, `ToOwned::to_owned`, ...)
        if (prefix.len() == 1 || matches!(prefix, ["core" | "std" | "alloc", ..]))
            && let Some(prim_ty) =
                infer_primitive_or_trait_assoc(owner, method, param_tys, expected)
        {
            return Some(prim_ty);
        }

        // 2. Derived `Self::default()` / `Type::default()` (where `#[derive(Default)]` emits no `DefKind::Fn`)
        if method == "default" && param_tys.is_empty() {
            if prefix == ["Self"] {
                return self.param_env.self_ty.clone();
            }
            if owner == "Default" {
                return expected
                    .filter(|e| !contains_wildcard(e) && e.head_name() != Some("_"))
                    .cloned();
            }
            let mut owner_ty =
                TypeExpr::from_path(prefix.iter().map(|s| (*s).to_owned()).collect(), is_global);
            if !turbo_args.is_empty() {
                owner_ty.args = turbo_args.to_vec();
            } else if let Some(exp) = expected
                && exp.head_name() == Some(owner)
                && !exp.args.is_empty()
            {
                owner_ty.args = exp.args.clone();
            }
            if self
                .session
                .resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &owner_ty,
                )
                .is_some()
            {
                return Some(owner_ty);
            }
        }

        // 3. `Self::from(x)` / `Type::from(x)` / `Cow::from(x)` when `From` impl wasn't found as an inherent `Fn`
        if method == "from" && param_tys.len() == 1 {
            if prefix == ["Self"] {
                return self.param_env.self_ty.clone();
            }
            if owner == "From" {
                return expected
                    .filter(|e| !contains_wildcard(e) && e.head_name() != Some("_"))
                    .cloned();
            }
            if owner == "Cow" {
                let a = unref_ty(&param_tys[0]);
                let borrowed = match a.head_name() {
                    Some("String" | "str") => TypeExpr::simple("str"),
                    Some("PathBuf" | "Path") => TypeExpr::simple("Path"),
                    Some("OsString" | "OsStr") => TypeExpr::simple("OsStr"),
                    Some("CString" | "CStr") => TypeExpr::simple("CStr"),
                    Some("Vec") if !a.args.is_empty() => TypeExpr::slice(a.args[0].clone(), false),
                    _ => a,
                };
                let mut cow = TypeExpr::simple("Cow");
                cow.args = vec![borrowed];
                return Some(cow);
            }
            let mut owner_ty =
                TypeExpr::from_path(prefix.iter().map(|s| (*s).to_owned()).collect(), is_global);
            if !turbo_args.is_empty() {
                owner_ty.args = turbo_args.to_vec();
            } else if let Some(exp) = expected
                && exp.head_name() == Some(owner)
                && !exp.args.is_empty()
            {
                owner_ty.args = exp.args.clone();
            }
            if self
                .session
                .resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &owner_ty,
                )
                .is_some()
            {
                return Some(owner_ty);
            }
        }

        None
    }

    /// Return `true` iff `(recv_ty, method)` is provably a canonical standard-library
    /// `Option`/`Result`/`impl Iterator`/`Vec`/`[T]` combinator whose return type is uniquely
    /// determined by `try_infer_std_combinator_method` (never hijacking user-defined types with
    /// stdlib names such as `struct Vec; impl Vec { fn into_iter(...) }` or `struct Result`).
    pub(super) fn can_fast_infer_std_combinator(
        &mut self,
        recv_ty: &TypeExpr,
        method: &str,
    ) -> bool {
        if is_opt_res_combinator(method) {
            let unref_owned = unref_ty(recv_ty);
            let peeled = unref_owned.peel_smart_ptr();
            if matches!(peeled.head_name(), Some("Option" | "Result")) && !peeled.args.is_empty() {
                return self.is_canonical_std_adt(peeled);
            }
        }
        if recv_ty.is_impl_trait
            && matches!(
                recv_ty.head_name(),
                Some("Iterator" | "DoubleEndedIterator" | "ExactSizeIterator" | "FusedIterator")
            )
            && is_iter_combinator(method)
        {
            return true;
        }
        if matches!(method, "iter" | "iter_mut" | "into_iter") {
            let unref_owned = unref_ty(recv_ty);
            let peeled = unref_owned.peel_smart_ptr();
            if peeled.is_slice() {
                return true;
            }
            if peeled.head_name() == Some("Vec") && !peeled.args.is_empty() {
                return self.is_canonical_std_adt(peeled);
            }
        }
        false
    }

    /// Infer iterator / `Option` / `Result` / `Cow` / `slice` / `str` / `Entry` combinators & closure param types!
    pub(in crate::tier2) fn try_infer_std_combinator_method(
        &mut self,
        recv_ty: &TypeExpr,
        method: &str,
        turbo_args: &[TypeExpr],
        arg_nodes: &[u32],
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        // O(1) early gate BEFORE cloning `recv_ty` or expanding type aliases: ~90% of method calls
        // are ordinary domain methods and can exit immediately with zero work!
        let is_opt_res_comb = is_opt_res_combinator(method);
        let is_iter_creator = matches!(method, "iter" | "iter_mut" | "into_iter");
        let is_iter_comb = is_iter_combinator(method);
        let is_std_container_method = matches!(
            method,
            "into_owned"
                | "to_mut"
                | "to_owned"
                | "get"
                | "get_mut"
                | "get_unchecked"
                | "get_unchecked_mut"
                | "first"
                | "first_mut"
                | "last_mut"
                | "join"
                | "concat"
                | "retain"
                | "retain_mut"
                | "sort_by"
                | "sort_unstable_by"
                | "sort_by_key"
                | "sort_unstable_by_key"
                | "dedup_by"
                | "dedup_by_key"
                | "binary_search_by"
                | "binary_search_by_key"
                | "windows"
                | "chunks"
                | "chunks_exact"
                | "rchunks"
                | "rchunks_exact"
                | "chunks_mut"
                | "chunks_exact_mut"
                | "rchunks_mut"
                | "rchunks_exact_mut"
                | "bytes"
                | "chars"
                | "char_indices"
                | "lines"
                | "split_whitespace"
                | "split_ascii_whitespace"
                | "split"
                | "rsplit"
                | "split_mut"
                | "rsplit_mut"
                | "split_inclusive"
                | "split_inclusive_mut"
                | "split_terminator"
                | "rsplit_terminator"
                | "splitn"
                | "rsplitn"
                | "matches"
                | "rmatches"
                | "match_indices"
                | "rmatch_indices"
                | "split_once"
                | "rsplit_once"
                | "trim_matches"
                | "trim_start_matches"
                | "trim_end_matches"
                | "rfind"
                | "or_insert"
                | "or_insert_with"
                | "or_insert_with_key"
                | "or_default"
                | "and_modify"
        );
        if !is_opt_res_comb && !is_iter_creator && !is_iter_comb && !is_std_container_method {
            return None;
        }

        let mut unref_owned = unref_ty(recv_ty);
        if is_opt_res_comb && !matches!(unref_owned.head_name(), Some("Option" | "Result")) {
            unref_owned = self.session.expand_type_alias_in_scope(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                unref_owned,
            );
        }

        // --- Cow<'a, B> methods MUST run BEFORE `peel_smart_ptr()` (which peels `Cow<B>` -> `B`!) ---
        if unref_owned.head_name() == Some("Cow")
            && !unref_owned.args.is_empty()
            && matches!(method, "into_owned" | "to_mut" | "as_ref")
            && arg_nodes.is_empty()
            && self.is_canonical_std_adt(&unref_owned)
        {
            let borrowed = &unref_owned.args[0];
            return match method {
                "into_owned" => {
                    Some(builtin_to_owned_type(borrowed).unwrap_or_else(|| borrowed.clone()))
                }
                "to_mut" => {
                    let mut owned =
                        builtin_to_owned_type(borrowed).unwrap_or_else(|| borrowed.clone());
                    owned.is_ref = true;
                    owned.is_mut_ref = true;
                    Some(owned)
                }
                "as_ref" => {
                    let mut b = borrowed.clone();
                    b.is_ref = true;
                    Some(b)
                }
                _ => None,
            };
        }

        let unref = unref_owned.peel_smart_ptr();
        let head = unref.head_name().unwrap_or("");

        // --- Option<T> & Result<T, E> combinators ---
        if head == "Option" && !unref.args.is_empty() && self.is_canonical_std_adt(unref) {
            let inner = unref.args[0].clone();
            match method {
                "unwrap" | "unwrap_or_default" | "unwrap_unchecked" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    return Some(inner);
                }
                "expect" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    return Some(inner);
                }
                "unwrap_or" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, Some(&inner));
                    }
                    return Some(inner);
                }
                "unwrap_or_else" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[], Some(&inner));
                    }
                    return Some(inner);
                }
                "map" => {
                    if let Some(&a) = arg_nodes.first() {
                        let out = self.infer_callable_arg_expr(a, &[inner], None);
                        let mut opt = TypeExpr::simple("Option");
                        opt.args = vec![out.unwrap_or_else(|| TypeExpr::simple("_"))];
                        return Some(opt);
                    }
                }
                "map_or" => {
                    let def_ty = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_expr(a, expected));
                    let out = arg_nodes.get(1).and_then(|&a| {
                        self.infer_callable_arg_expr(a, &[inner], def_ty.as_ref().or(expected))
                    });
                    let mut merged = out;
                    merge_branch_ty(&mut merged, def_ty);
                    return merged;
                }
                "map_or_else" => {
                    let def_ty = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_callable_arg_expr(a, &[], expected));
                    let out = arg_nodes.get(1).and_then(|&a| {
                        self.infer_callable_arg_expr(a, &[inner], def_ty.as_ref().or(expected))
                    });
                    let mut merged = out;
                    merge_branch_ty(&mut merged, def_ty);
                    return merged;
                }
                "and_then" => {
                    if let Some(&a) = arg_nodes.first() {
                        return self.infer_callable_arg_expr(a, &[inner], expected);
                    }
                }
                "or" | "xor" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_expr(a, Some(unref));
                    }
                    return Some(unref.clone());
                }
                "or_else" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[], Some(unref));
                    }
                    return Some(unref.clone());
                }
                "filter" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut ref_in = inner.clone();
                        ref_in.is_ref = true;
                        self.infer_callable_arg_expr(a, &[ref_in], None);
                        return Some(unref.clone());
                    }
                }
                "inspect" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut ref_in = inner.clone();
                        ref_in.is_ref = true;
                        self.infer_callable_arg_expr(a, &[ref_in], None);
                    }
                    return Some(unref.clone());
                }
                "is_some_and" | "is_none_or" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[inner], None);
                    }
                    return Some(TypeExpr::simple("bool"));
                }
                "as_ref" => {
                    let mut ri = inner;
                    ri.is_ref = true;
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ri];
                    return Some(opt);
                }
                "as_mut" => {
                    let mut ri = inner;
                    ri.is_ref = true;
                    ri.is_mut_ref = true;
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ri];
                    return Some(opt);
                }
                "as_deref" => {
                    let derefed = builtin_deref_step(&inner).unwrap_or(inner);
                    let mut ri = derefed;
                    ri.is_ref = true;
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ri];
                    return Some(opt);
                }
                "as_deref_mut" => {
                    let derefed = builtin_deref_step(&inner).unwrap_or(inner);
                    let mut ri = derefed;
                    ri.is_ref = true;
                    ri.is_mut_ref = true;
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ri];
                    return Some(opt);
                }
                "cloned" | "copied" => {
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![unref_ty(&inner)];
                    return Some(opt);
                }
                "flatten" => {
                    if inner.head_name() == Some("Option") {
                        return Some(inner);
                    }
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![TypeExpr::simple("_")];
                    return Some(opt);
                }
                "transpose" if inner.head_name() == Some("Result") && !inner.args.is_empty() => {
                    let ok_t = inner.args[0].clone();
                    let err_t = inner
                        .args
                        .get(1)
                        .cloned()
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ok_t];
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![opt, err_t];
                    return Some(res);
                }
                "zip" => {
                    let other_inner = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_expr(a, None))
                        .filter(|t| t.head_name() == Some("Option"))
                        .and_then(|t| t.args.into_iter().next())
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![TypeExpr::tuple(vec![inner, other_inner])];
                    return Some(opt);
                }
                "get_or_insert" | "insert" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_expr(a, Some(&inner));
                    }
                    let mut ri = inner;
                    ri.is_ref = true;
                    ri.is_mut_ref = true;
                    return Some(ri);
                }
                "get_or_insert_with" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[], Some(&inner));
                    }
                    let mut ri = inner;
                    ri.is_ref = true;
                    ri.is_mut_ref = true;
                    return Some(ri);
                }
                "get_or_insert_default" => {
                    let mut ri = inner;
                    ri.is_ref = true;
                    ri.is_mut_ref = true;
                    return Some(ri);
                }
                "take" => return Some(unref.clone()),
                "replace" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_expr(a, Some(&inner));
                    }
                    return Some(unref.clone());
                }
                "ok_or" | "ok_or_else" => {
                    let err_t = arg_nodes
                        .first()
                        .and_then(|&a| {
                            if method == "ok_or_else" {
                                self.infer_callable_arg_expr(a, &[], None)
                            } else {
                                self.infer_expr(a, None)
                            }
                        })
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![inner, err_t];
                    return Some(res);
                }
                _ => {}
            }
        }

        if head == "LocalKey" && !unref.args.is_empty() && matches!(method, "with" | "try_with") {
            let mut inner_ref = unref.args[0].clone();
            inner_ref.is_ref = true;
            inner_ref.is_mut_ref = false;
            if let Some(&a) = arg_nodes.first() {
                let out = self
                    .infer_callable_arg_expr(
                        a,
                        &[inner_ref],
                        if method == "with" { expected } else { None },
                    )
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if method == "try_with" {
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![
                        out,
                        TypeExpr::from_path(
                            vec![
                                "std".to_owned(),
                                "thread".to_owned(),
                                "AccessError".to_owned(),
                            ],
                            false,
                        ),
                    ];
                    return Some(res);
                }
                return Some(out);
            }
        }

        if head == "Poll" && !unref.args.is_empty() && self.is_canonical_std_adt(unref) {
            let inner = unref.args[0].clone();
            match method {
                "map" => {
                    if let Some(&a) = arg_nodes.first() {
                        let out = self.infer_callable_arg_expr(a, &[inner], None);
                        let mut p = TypeExpr::simple("Poll");
                        p.args = vec![out.unwrap_or_else(|| TypeExpr::simple("_"))];
                        return Some(p);
                    }
                }
                "map_ok" | "map_err" => {
                    let expanded = if inner.head_name() == Some("Result") {
                        inner
                    } else {
                        self.session.expand_type_alias_in_scope(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            inner,
                        )
                    };
                    if expanded.head_name() == Some("Result") && !expanded.args.is_empty() {
                        let ok_ty = expanded.args[0].clone();
                        let err_ty = expanded
                            .args
                            .get(1)
                            .cloned()
                            .unwrap_or_else(|| TypeExpr::simple("_"));
                        if let Some(&a) = arg_nodes.first() {
                            let res = if method == "map_ok" {
                                let out = self.infer_callable_arg_expr(a, &[ok_ty], None);
                                let mut r = TypeExpr::simple("Result");
                                r.args = vec![out.unwrap_or_else(|| TypeExpr::simple("_")), err_ty];
                                r
                            } else {
                                let out = self.infer_callable_arg_expr(a, &[err_ty], None);
                                let mut r = TypeExpr::simple("Result");
                                r.args = vec![ok_ty, out.unwrap_or_else(|| TypeExpr::simple("_"))];
                                r
                            };
                            let mut p = TypeExpr::simple("Poll");
                            p.args = vec![res];
                            return Some(p);
                        }
                    }
                }
                _ => {}
            }
        }

        if head == "Result" && !unref.args.is_empty() && self.is_canonical_std_adt(unref) {
            let ok_ty = unref.args[0].clone();
            let err_ty = unref
                .args
                .get(1)
                .cloned()
                .unwrap_or_else(|| TypeExpr::simple("_"));
            match method {
                "unwrap" | "expect" | "unwrap_or_default" | "unwrap_unchecked" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    return Some(ok_ty);
                }
                "unwrap_or" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, Some(&ok_ty));
                    }
                    return Some(ok_ty);
                }
                "unwrap_or_else" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[err_ty], Some(&ok_ty));
                    }
                    return Some(ok_ty);
                }
                "unwrap_err" | "expect_err" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    return Some(err_ty);
                }
                "ok" => {
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ok_ty];
                    return Some(opt);
                }
                "err" => {
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![err_ty];
                    return Some(opt);
                }
                "map" => {
                    if let Some(&a) = arg_nodes.first() {
                        let out = self.infer_callable_arg_expr(a, &[ok_ty], None);
                        let mut res = TypeExpr::simple("Result");
                        res.args = vec![out.unwrap_or_else(|| TypeExpr::simple("_")), err_ty];
                        return Some(res);
                    }
                }
                "map_err" => {
                    if let Some(&a) = arg_nodes.first() {
                        let out = self.infer_callable_arg_expr(a, &[err_ty], None);
                        let mut res = TypeExpr::simple("Result");
                        res.args = vec![ok_ty, out.unwrap_or_else(|| TypeExpr::simple("_"))];
                        return Some(res);
                    }
                }
                "map_or" => {
                    let def_ty = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_expr(a, expected));
                    let out = arg_nodes.get(1).and_then(|&a| {
                        self.infer_callable_arg_expr(a, &[ok_ty], def_ty.as_ref().or(expected))
                    });
                    let mut merged = out;
                    merge_branch_ty(&mut merged, def_ty);
                    return merged;
                }
                "map_or_else" => {
                    let def_ty = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_callable_arg_expr(a, &[err_ty], expected));
                    let out = arg_nodes.get(1).and_then(|&a| {
                        self.infer_callable_arg_expr(a, &[ok_ty], def_ty.as_ref().or(expected))
                    });
                    let mut merged = out;
                    merge_branch_ty(&mut merged, def_ty);
                    return merged;
                }
                "and_then" => {
                    if let Some(&a) = arg_nodes.first() {
                        return self.infer_callable_arg_expr(a, &[ok_ty], expected);
                    }
                }
                "or" => {
                    let alt_ty = arg_nodes
                        .first()
                        .and_then(|&a| self.infer_expr(a, expected));
                    let new_err = alt_ty
                        .filter(|t| t.head_name() == Some("Result"))
                        .and_then(|t| t.args.get(1).cloned())
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ok_ty, new_err];
                    return Some(res);
                }
                "or_else" => {
                    if let Some(&a) = arg_nodes.first() {
                        return self.infer_callable_arg_expr(a, &[err_ty], expected);
                    }
                }
                "is_ok_and" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[ok_ty], None);
                    }
                    return Some(TypeExpr::simple("bool"));
                }
                "is_err_and" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[err_ty], None);
                    }
                    return Some(TypeExpr::simple("bool"));
                }
                "inspect" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut ro = ok_ty;
                        ro.is_ref = true;
                        self.infer_callable_arg_expr(a, &[ro], None);
                    }
                    return Some(unref.clone());
                }
                "inspect_err" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = err_ty;
                        re.is_ref = true;
                        self.infer_callable_arg_expr(a, &[re], None);
                    }
                    return Some(unref.clone());
                }
                "as_ref" => {
                    let mut ro = ok_ty;
                    ro.is_ref = true;
                    let mut re = err_ty;
                    re.is_ref = true;
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ro, re];
                    return Some(res);
                }
                "as_mut" => {
                    let mut ro = ok_ty;
                    ro.is_ref = true;
                    ro.is_mut_ref = true;
                    let mut re = err_ty;
                    re.is_ref = true;
                    re.is_mut_ref = true;
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ro, re];
                    return Some(res);
                }
                "as_deref" => {
                    let mut ro = builtin_deref_step(&ok_ty).unwrap_or(ok_ty);
                    ro.is_ref = true;
                    let mut re = err_ty;
                    re.is_ref = true;
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ro, re];
                    return Some(res);
                }
                "as_deref_mut" => {
                    let mut ro = builtin_deref_step(&ok_ty).unwrap_or(ok_ty);
                    ro.is_ref = true;
                    ro.is_mut_ref = true;
                    let mut re = err_ty;
                    re.is_ref = true;
                    re.is_mut_ref = true;
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ro, re];
                    return Some(res);
                }
                "cloned" | "copied" => {
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![unref_ty(&ok_ty), err_ty];
                    return Some(res);
                }
                "flatten" if ok_ty.head_name() == Some("Result") => {
                    return Some(ok_ty);
                }
                "transpose" if ok_ty.head_name() == Some("Option") && !ok_ty.args.is_empty() => {
                    let inner = ok_ty.args[0].clone();
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![inner, err_ty];
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![res];
                    return Some(opt);
                }
                _ => {}
            }
        }

        // --- Built-in `ToOwned::to_owned` on `str`, `Path`, `OsStr`, `CStr`, `[T]` ---
        if method == "to_owned"
            && arg_nodes.is_empty()
            && let Some(owned) = builtin_to_owned_type(unref)
        {
            return Some(owned);
        }

        // --- Map `Entry<K, V>` methods (`or_insert`, `or_insert_with`, `or_default`, `and_modify`) ---
        if head == "Entry" && unref.args.len() >= 2 && self.is_canonical_std_adt(unref) {
            let k_ty = unref.args[0].clone();
            let v_ty = unref.args[1].clone();
            let mut mut_v = v_ty.clone();
            mut_v.is_ref = true;
            mut_v.is_mut_ref = true;
            match method {
                "or_insert" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_expr(a, Some(&v_ty));
                    }
                    return Some(mut_v);
                }
                "or_insert_with" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[], Some(&v_ty));
                    }
                    return Some(mut_v);
                }
                "or_insert_with_key" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut rk = k_ty;
                        rk.is_ref = true;
                        self.infer_callable_arg_expr(a, &[rk], Some(&v_ty));
                    }
                    return Some(mut_v);
                }
                "or_default" if arg_nodes.is_empty() => {
                    return Some(mut_v);
                }
                "and_modify" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[mut_v], None);
                    }
                    return Some(unref.clone());
                }
                _ => {}
            }
        }

        // --- Map `retain` ---
        if method == "retain"
            && matches!(head, "HashMap" | "BTreeMap" | "FxHashMap" | "IndexMap")
            && unref.args.len() >= 2
            && self.is_canonical_std_adt(unref)
        {
            if let Some(&a) = arg_nodes.first() {
                let mut rk = unref.args[0].clone();
                rk.is_ref = true;
                let mut mv = unref.args[1].clone();
                mv.is_ref = true;
                mv.is_mut_ref = true;
                self.infer_callable_arg_expr(a, &[rk, mv], None);
            }
            return Some(TypeExpr::simple("()"));
        }

        // --- `str` / `String` methods (slice indexing, iterators, split/match/trim predicates) ---
        if (head == "str" || (head == "String" && self.is_canonical_std_adt(unref)))
            && is_std_container_method
        {
            let ref_str = |is_mut: bool| {
                let mut s = TypeExpr::simple("str");
                s.is_ref = true;
                s.is_mut_ref = is_mut;
                s
            };
            match method {
                "get" | "get_mut" if arg_nodes.len() == 1 => {
                    self.infer_expr(arg_nodes[0], None);
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![ref_str(method == "get_mut")];
                    return Some(opt);
                }
                "get_unchecked" | "get_unchecked_mut" if arg_nodes.len() == 1 => {
                    self.infer_expr(arg_nodes[0], None);
                    return Some(ref_str(method == "get_unchecked_mut"));
                }
                "bytes" if arg_nodes.is_empty() => {
                    return Some(wrap_impl_iterator(TypeExpr::simple("u8")));
                }
                "chars" if arg_nodes.is_empty() => {
                    if !self.collect_inlays && self.session.has_sysroot_core {
                        return Some(TypeExpr::from_path(
                            vec!["core".to_owned(), "str".to_owned(), "Chars".to_owned()],
                            true,
                        ));
                    }
                    return Some(wrap_impl_iterator(TypeExpr::simple("char")));
                }
                "char_indices" if arg_nodes.is_empty() => {
                    if !self.collect_inlays && self.session.has_sysroot_core {
                        return Some(TypeExpr::from_path(
                            vec![
                                "core".to_owned(),
                                "str".to_owned(),
                                "CharIndices".to_owned(),
                            ],
                            true,
                        ));
                    }
                    return Some(wrap_impl_iterator(TypeExpr::tuple(vec![
                        TypeExpr::simple("usize"),
                        TypeExpr::simple("char"),
                    ])));
                }
                "lines" | "split_whitespace" | "split_ascii_whitespace" if arg_nodes.is_empty() => {
                    return Some(wrap_impl_iterator(ref_str(false)));
                }
                "split" | "rsplit" | "split_terminator" | "rsplit_terminator"
                | "split_inclusive" | "matches" | "rmatches" | "splitn" | "rsplitn" => {
                    for &a in arg_nodes {
                        if self.tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR {
                            self.infer_closure_expr(a, Some(&[TypeExpr::simple("char")]), None);
                        } else {
                            self.infer_expr(a, None);
                        }
                    }
                    return Some(wrap_impl_iterator(ref_str(false)));
                }
                "match_indices" | "rmatch_indices" => {
                    for &a in arg_nodes {
                        if self.tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR {
                            self.infer_closure_expr(a, Some(&[TypeExpr::simple("char")]), None);
                        } else {
                            self.infer_expr(a, None);
                        }
                    }
                    return Some(wrap_impl_iterator(TypeExpr::tuple(vec![
                        TypeExpr::simple("usize"),
                        ref_str(false),
                    ])));
                }
                "split_once" | "rsplit_once" => {
                    for &a in arg_nodes {
                        if self.tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR {
                            self.infer_closure_expr(a, Some(&[TypeExpr::simple("char")]), None);
                        } else {
                            self.infer_expr(a, None);
                        }
                    }
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![TypeExpr::tuple(vec![ref_str(false), ref_str(false)])];
                    return Some(opt);
                }
                "trim_matches" | "trim_start_matches" | "trim_end_matches" => {
                    for &a in arg_nodes {
                        if self.tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR {
                            self.infer_closure_expr(a, Some(&[TypeExpr::simple("char")]), None);
                        } else {
                            self.infer_expr(a, None);
                        }
                    }
                    return Some(ref_str(false));
                }
                "find" | "rfind" => {
                    for &a in arg_nodes {
                        if self.tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR {
                            self.infer_closure_expr(a, Some(&[TypeExpr::simple("char")]), None);
                        } else {
                            self.infer_expr(a, None);
                        }
                    }
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![TypeExpr::simple("usize")];
                    return Some(opt);
                }
                "retain" => {
                    if let Some(&a) = arg_nodes.first() {
                        self.infer_callable_arg_expr(a, &[TypeExpr::simple("char")], None);
                    }
                    return Some(TypeExpr::simple("()"));
                }
                _ => {}
            }
        }

        // --- Slice / array / `Vec` / `VecDeque` / `SmallVec` methods (eliminates `SliceIndex::Output`!) ---
        let slice_elem_opt: Option<TypeExpr> = if unref.is_slice()
            || (matches!(head, "Vec" | "VecDeque" | "SmallVec")
                && !unref.args.is_empty()
                && self.is_canonical_std_adt(unref))
        {
            unref.args.first().cloned()
        } else {
            None
        };
        if let Some(elem) = slice_elem_opt {
            match method {
                "get" | "get_mut" | "get_unchecked" | "get_unchecked_mut"
                    if arg_nodes.len() == 1 =>
                {
                    let idx_node = arg_nodes[0];
                    let idx_ty = self.infer_expr(idx_node, None);
                    let is_range = self.tree.nodes[idx_node as usize].kind
                        == SyntaxKind::RANGE_EXPR
                        || idx_ty
                            .as_ref()
                            .and_then(TypeExpr::head_name)
                            .is_some_and(|h| {
                                matches!(
                                    h,
                                    "Range"
                                        | "RangeFrom"
                                        | "RangeTo"
                                        | "RangeFull"
                                        | "RangeInclusive"
                                        | "RangeToInclusive"
                                )
                            });
                    let is_mut = method.ends_with("mut");
                    let out_ref = if is_range {
                        let mut s = TypeExpr::slice(elem, true);
                        s.is_mut_ref = is_mut;
                        s
                    } else {
                        let mut e = elem;
                        e.push_outer_wrapper(if is_mut {
                            crate::sig::OuterWrapper::MutableRef
                        } else {
                            crate::sig::OuterWrapper::SharedRef
                        });
                        e
                    };
                    return if method.starts_with("get_unchecked") {
                        Some(out_ref)
                    } else {
                        let mut opt = TypeExpr::simple("Option");
                        opt.args = vec![out_ref];
                        Some(opt)
                    };
                }
                "first" | "last" | "first_mut" | "last_mut" if arg_nodes.is_empty() => {
                    let mut e = elem;
                    e.push_outer_wrapper(if method.ends_with("mut") {
                        crate::sig::OuterWrapper::MutableRef
                    } else {
                        crate::sig::OuterWrapper::SharedRef
                    });
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![e];
                    return Some(opt);
                }
                "join" | "concat" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    let unref_e = unref_ty(&elem);
                    if matches!(unref_e.head_name(), Some("str" | "String"))
                        || (unref_e.head_name() == Some("Cow")
                            && unref_e.args.first().and_then(TypeExpr::head_name) == Some("str"))
                    {
                        return Some(TypeExpr::simple("String"));
                    }
                    if (unref_e.is_slice() || unref_e.head_name() == Some("Vec"))
                        && let Some(inner) = unref_e.args.first().cloned()
                    {
                        let mut v = TypeExpr::simple("Vec");
                        v.args = vec![inner];
                        return Some(v);
                    }
                }
                "retain" | "retain_mut" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = elem;
                        re.is_ref = true;
                        re.is_mut_ref = method == "retain_mut";
                        self.infer_callable_arg_expr(a, &[re], None);
                    }
                    return Some(TypeExpr::simple("()"));
                }
                "sort_by" | "sort_unstable_by" | "dedup_by" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = elem;
                        re.is_ref = true;
                        re.is_mut_ref = method == "dedup_by";
                        self.infer_callable_arg_expr(a, &[re.clone(), re], None);
                    }
                    return Some(TypeExpr::simple("()"));
                }
                "sort_by_key" | "sort_unstable_by_key" | "dedup_by_key" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = elem;
                        re.is_ref = true;
                        re.is_mut_ref = method == "dedup_by_key";
                        self.infer_callable_arg_expr(a, &[re], None);
                    }
                    return Some(TypeExpr::simple("()"));
                }
                "binary_search_by" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = elem;
                        re.is_ref = true;
                        self.infer_callable_arg_expr(a, &[re], None);
                    }
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![TypeExpr::simple("usize"), TypeExpr::simple("usize")];
                    return Some(res);
                }
                "binary_search_by_key" => {
                    if let Some(&a0) = arg_nodes.first() {
                        self.infer_expr(a0, None);
                    }
                    if let Some(&a1) = arg_nodes.get(1) {
                        let mut re = elem;
                        re.is_ref = true;
                        self.infer_callable_arg_expr(a1, &[re], None);
                    }
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![TypeExpr::simple("usize"), TypeExpr::simple("usize")];
                    return Some(res);
                }
                "windows" | "chunks" | "chunks_exact" | "rchunks" | "rchunks_exact" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    if !self.collect_inlays
                        && self.session.has_sysroot_core
                        && matches!(method, "chunks_exact" | "rchunks_exact")
                    {
                        let name = if method == "chunks_exact" {
                            "ChunksExact"
                        } else {
                            "RChunksExact"
                        };
                        let mut ct = TypeExpr::from_path(
                            vec!["core".to_owned(), "slice".to_owned(), name.to_owned()],
                            true,
                        );
                        ct.args = vec![elem];
                        return Some(ct);
                    }
                    return Some(wrap_impl_iterator(TypeExpr::slice(elem, true)));
                }
                "chunks_mut" | "chunks_exact_mut" | "rchunks_mut" | "rchunks_exact_mut" => {
                    for &a in arg_nodes {
                        self.infer_expr(a, None);
                    }
                    if !self.collect_inlays
                        && self.session.has_sysroot_core
                        && matches!(method, "chunks_exact_mut" | "rchunks_exact_mut")
                    {
                        let name = if method == "chunks_exact_mut" {
                            "ChunksExactMut"
                        } else {
                            "RChunksExactMut"
                        };
                        let mut ct = TypeExpr::from_path(
                            vec!["core".to_owned(), "slice".to_owned(), name.to_owned()],
                            true,
                        );
                        ct.args = vec![elem];
                        return Some(ct);
                    }
                    let mut s = TypeExpr::slice(elem, true);
                    s.is_mut_ref = true;
                    return Some(wrap_impl_iterator(s));
                }
                "split"
                | "rsplit"
                | "split_inclusive"
                | "split_mut"
                | "rsplit_mut"
                | "split_inclusive_mut" => {
                    if let Some(&a) = arg_nodes.first() {
                        let mut re = elem.clone();
                        re.is_ref = true;
                        self.infer_callable_arg_expr(a, &[re], None);
                    }
                    let mut s = TypeExpr::slice(elem, true);
                    s.is_mut_ref = method.ends_with("mut");
                    return Some(wrap_impl_iterator(s));
                }
                _ => {}
            }
        }

        // --- Collection -> Iterator creation: `.iter()`, `.iter_mut()`, `.into_iter()` ---
        match method {
            "iter" => {
                if let Some(item) = container_iter_item(unref, true, false) {
                    return Some(wrap_impl_iterator(item));
                }
            }
            "iter_mut" => {
                if let Some(item) = container_iter_item(unref, true, true) {
                    return Some(wrap_impl_iterator(item));
                }
            }
            "into_iter" => {
                if let Some(item) = self.resolve_into_iterator_item(recv_ty) {
                    return Some(wrap_impl_iterator(item));
                }
            }
            _ => {}
        }

        // --- Iterator combinators (only invoke solver when `method` is actually an iterator combinator!) ---
        if !is_iter_comb {
            return None;
        }
        let item_ty = self.resolve_iterator_item(unref)?;
        let expected_iter_item = unwrap_iter_item_expected(expected);
        let eff_expected = expected.filter(|e| !is_expected_sentinel(e));
        match method {
            "map" => {
                if let Some(&a) = arg_nodes.first() {
                    let out = self.infer_callable_arg_expr(a, &[item_ty], expected_iter_item);
                    let eff_out = match (out, expected_iter_item) {
                        (Some(t), Some(exp)) if contains_wildcard(&t) => {
                            let merged = crate::tier2::helpers::fill_wildcards(&t, exp);
                            if merged.head_name() == Some("_") {
                                exp.clone()
                            } else {
                                merged
                            }
                        }
                        (Some(t), _) if t.head_name() != Some("_") => t,
                        (_, Some(exp))
                            if !contains_wildcard(exp) && exp.head_name() != Some("_") =>
                        {
                            exp.clone()
                        }
                        _ => TypeExpr::simple("_"),
                    };
                    return Some(wrap_impl_iterator(eff_out));
                }
            }
            "filter" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ref_item = item_ty.clone();
                    ref_item.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ref_item], None);
                    return Some(wrap_impl_iterator(item_ty));
                }
            }
            "filter_map" => {
                if let Some(&a) = arg_nodes.first() {
                    let opt_exp = expected_iter_item.map(|it| {
                        let mut o = TypeExpr::simple("Option");
                        o.args = vec![it.clone()];
                        o
                    });
                    let out = self.infer_callable_arg_expr(a, &[item_ty], opt_exp.as_ref());
                    let peeled = out.as_ref().map(|t| t.peel_try().clone());
                    let mapped = match (peeled, expected_iter_item) {
                        (Some(t), Some(exp)) if contains_wildcard(&t) => {
                            let merged = crate::tier2::helpers::fill_wildcards(&t, exp);
                            if merged.head_name() == Some("_") {
                                exp.clone()
                            } else {
                                merged
                            }
                        }
                        (Some(t), _) if t.head_name() != Some("_") => t,
                        (_, Some(exp))
                            if !contains_wildcard(exp) && exp.head_name() != Some("_") =>
                        {
                            exp.clone()
                        }
                        _ => TypeExpr::simple("_"),
                    };
                    return Some(wrap_impl_iterator(mapped));
                }
            }
            "flat_map" => {
                if let Some(&a) = arg_nodes.first() {
                    let nested_exp = expected_iter_item.map(wrap_iter_item_expected);
                    let out = self.infer_callable_arg_expr(a, &[item_ty], nested_exp.as_ref());
                    let item = out
                        .as_ref()
                        .and_then(|t| self.resolve_into_iterator_item(t));
                    let flattened = match (item, expected_iter_item) {
                        (Some(t), Some(exp)) if contains_wildcard(&t) => {
                            let merged = crate::tier2::helpers::fill_wildcards(&t, exp);
                            if merged.head_name() == Some("_") {
                                exp.clone()
                            } else {
                                merged
                            }
                        }
                        (Some(t), _) if t.head_name() != Some("_") => t,
                        (_, Some(exp))
                            if !contains_wildcard(exp) && exp.head_name() != Some("_") =>
                        {
                            exp.clone()
                        }
                        _ => TypeExpr::simple("_"),
                    };
                    return Some(wrap_impl_iterator(flattened));
                }
            }
            "find" | "rfind" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ref_item = item_ty.clone();
                    ref_item.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ref_item], None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                return Some(opt);
            }
            "find_map" => {
                let mut out_opt = None;
                if let Some(&a) = arg_nodes.first() {
                    out_opt = self.infer_callable_arg_expr(a, &[item_ty], eff_expected);
                }
                if let Some(out) = out_opt {
                    return Some(out);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![TypeExpr::simple("_")];
                return Some(opt);
            }
            "try_find" => {
                let mut err_ty = TypeExpr::simple("_");
                if let Some(&a) = arg_nodes.first() {
                    let mut ref_item = item_ty.clone();
                    ref_item.is_ref = true;
                    if let Some(out) = self.infer_callable_arg_expr(a, &[ref_item], None)
                        && out.head_name() == Some("Result")
                        && let Some(e) = out.args.get(1)
                    {
                        err_ty = e.clone();
                    }
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                let mut res = TypeExpr::simple("Result");
                res.args = vec![opt, err_ty];
                return Some(res);
            }
            "position" | "rposition" => {
                if let Some(&a) = arg_nodes.first() {
                    self.infer_callable_arg_expr(a, &[item_ty], None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![TypeExpr::simple("usize")];
                return Some(opt);
            }
            "min_by" | "max_by" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ri = item_ty.clone();
                    ri.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ri.clone(), ri], None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                return Some(opt);
            }
            "min_by_key" | "max_by_key" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ri = item_ty.clone();
                    ri.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ri], None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                return Some(opt);
            }
            "reduce" => {
                if let Some(&a) = arg_nodes.first() {
                    self.infer_callable_arg_expr(a, &[item_ty.clone(), item_ty.clone()], None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                return Some(opt);
            }
            "scan" => {
                let mut state_ty = arg_nodes
                    .first()
                    .and_then(|&a| self.infer_expr(a, None))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                state_ty.is_ref = true;
                state_ty.is_mut_ref = true;
                let out = arg_nodes
                    .get(1)
                    .and_then(|&c| self.infer_callable_arg_expr(c, &[state_ty, item_ty], None));
                let mapped = out
                    .as_ref()
                    .map(|t| t.peel_try().clone())
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                return Some(wrap_impl_iterator(mapped));
            }
            "partition" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ri = item_ty.clone();
                    ri.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ri], None);
                }
                if let Some(exp) = eff_expected
                    && exp.is_tuple()
                    && exp.args.len() == 2
                {
                    let a = instantiate_collect_target(&exp.args[0], &item_ty);
                    let b = instantiate_collect_target(&exp.args[1], &item_ty);
                    return Some(TypeExpr::tuple(vec![a, b]));
                }
                let mut v = TypeExpr::simple("Vec");
                v.args = vec![item_ty];
                return Some(TypeExpr::tuple(vec![v.clone(), v]));
            }
            "map_while" => {
                if let Some(&a) = arg_nodes.first() {
                    let opt_exp = expected_iter_item.map(|it| {
                        let mut o = TypeExpr::simple("Option");
                        o.args = vec![it.clone()];
                        o
                    });
                    let out = self.infer_callable_arg_expr(a, &[item_ty], opt_exp.as_ref());
                    let peeled = out.as_ref().map(|t| t.peel_try().clone());
                    let mapped = match (peeled, expected_iter_item) {
                        (Some(t), Some(exp)) if contains_wildcard(&t) => {
                            let merged = crate::tier2::helpers::fill_wildcards(&t, exp);
                            if merged.head_name() == Some("_") {
                                exp.clone()
                            } else {
                                merged
                            }
                        }
                        (Some(t), _) if t.head_name() != Some("_") => t,
                        (_, Some(exp))
                            if !contains_wildcard(exp) && exp.head_name() != Some("_") =>
                        {
                            exp.clone()
                        }
                        _ => TypeExpr::simple("_"),
                    };
                    return Some(wrap_impl_iterator(mapped));
                }
            }
            "take_while" | "skip_while" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ref_item = item_ty.clone();
                    ref_item.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ref_item], None);
                }
                return Some(wrap_impl_iterator(item_ty));
            }
            "try_for_each" => {
                let mut out_opt = None;
                if let Some(&a) = arg_nodes.first() {
                    out_opt = self.infer_callable_arg_expr(a, &[item_ty], eff_expected);
                }
                return out_opt;
            }
            "try_fold" => {
                let init_ty = arg_nodes
                    .first()
                    .and_then(|&a| self.infer_expr(a, None))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if let Some(&c) = arg_nodes.get(1) {
                    return self.infer_callable_arg_expr(
                        c,
                        &[init_ty.clone(), item_ty],
                        eff_expected,
                    );
                }
                return None;
            }
            "chain" => {
                let other_item = arg_nodes
                    .first()
                    .and_then(|&a| self.infer_expr(a, None))
                    .and_then(|ot| self.resolve_into_iterator_item(&ot));
                let eff_item = if item_ty.head_name() == Some("_") {
                    other_item.unwrap_or(item_ty)
                } else {
                    item_ty
                };
                return Some(wrap_impl_iterator(eff_item));
            }
            "flatten" => {
                let flat = self
                    .resolve_into_iterator_item(&item_ty)
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                return Some(wrap_impl_iterator(flat));
            }
            "next" | "next_back" | "nth" | "nth_back" | "last" | "min" | "max" => {
                for &a in arg_nodes {
                    self.infer_expr(a, None);
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![item_ty];
                return Some(opt);
            }
            "for_each" => {
                if let Some(&a) = arg_nodes.first() {
                    self.infer_callable_arg_expr(a, &[item_ty], None);
                }
                return Some(TypeExpr::simple("()"));
            }
            "inspect" => {
                if let Some(&a) = arg_nodes.first() {
                    let mut ref_item = item_ty.clone();
                    ref_item.is_ref = true;
                    self.infer_callable_arg_expr(a, &[ref_item], None);
                }
                return Some(wrap_impl_iterator(item_ty));
            }
            "any" | "all" => {
                if let Some(&a) = arg_nodes.first() {
                    self.infer_callable_arg_expr(a, &[item_ty], None);
                }
                return Some(TypeExpr::simple("bool"));
            }
            "fold" => {
                let init_ty = arg_nodes
                    .first()
                    .and_then(|&a| self.infer_expr(a, eff_expected))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if let Some(&c) = arg_nodes.get(1) {
                    let out = self.infer_callable_arg_expr(
                        c,
                        &[init_ty.clone(), item_ty],
                        Some(&init_ty),
                    );
                    return out.or(Some(init_ty));
                }
                return Some(init_ty);
            }
            "enumerate" => {
                return Some(wrap_impl_iterator(TypeExpr::tuple(vec![
                    TypeExpr::simple("usize"),
                    item_ty,
                ])));
            }
            "zip" => {
                let other_item = arg_nodes
                    .first()
                    .and_then(|&a| self.infer_expr(a, None))
                    .and_then(|ot| self.resolve_into_iterator_item(&ot))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                return Some(wrap_impl_iterator(TypeExpr::tuple(vec![
                    item_ty, other_item,
                ])));
            }
            "cloned" | "copied" => {
                return Some(wrap_impl_iterator(unref_ty(&item_ty)));
            }
            "take" | "skip" | "rev" | "peekable" | "fuse" | "step_by" | "cycle" => {
                for &a in arg_nodes {
                    self.infer_expr(a, None);
                }
                // Preserve concrete adapter struct `Take<Recv>` (etc.) during inlay hints so
                // container generic args (`SomeIter<Take<Repeat<i32>>>`) retain exact types while
                // top-level inlay/chaining hints shorten to `impl Iterator<Item = ...>`.
                // Outside inlay hints (`rsym stats`, hover, go-to-def), return `impl Iterator<Item = ...>`
                // so downstream `.collect()` / `.next()` never require importing `core::iter::Skip`!
                if self.collect_inlays && !recv_ty.is_impl_trait && !recv_ty.is_dyn_trait {
                    let adapter_name = match method {
                        "take" => "Take",
                        "skip" => "Skip",
                        "rev" => "Rev",
                        "peekable" => "Peekable",
                        "fuse" => "Fuse",
                        "step_by" => "StepBy",
                        "cycle" => "Cycle",
                        _ => unreachable!(),
                    };
                    let mut ad = TypeExpr::simple(adapter_name);
                    ad.args = vec![unref_ty(recv_ty)];
                    return Some(ad);
                }
                if !self.collect_inlays && self.session.has_sysroot_core && method == "peekable" {
                    let mut pk = TypeExpr::from_path(
                        vec!["core".to_owned(), "iter".to_owned(), "Peekable".to_owned()],
                        true,
                    );
                    pk.args = vec![unref_ty(recv_ty)];
                    return Some(pk);
                }
                return Some(wrap_impl_iterator(item_ty));
            }
            "by_ref" => {
                if recv_ty.is_impl_trait {
                    return Some(wrap_impl_iterator(item_ty));
                }
                let mut mref = unref_ty(recv_ty);
                mref.is_ref = true;
                mref.is_mut_ref = true;
                return Some(mref);
            }
            "count" => {
                return Some(TypeExpr::simple("usize"));
            }
            "size_hint" => {
                let mut opt_usize = TypeExpr::simple("Option");
                opt_usize.args = vec![TypeExpr::simple("usize")];
                return Some(TypeExpr::tuple(vec![TypeExpr::simple("usize"), opt_usize]));
            }
            "sum" | "product" => {
                return Some(
                    turbo_args
                        .first()
                        .or(eff_expected)
                        .filter(|t| !contains_wildcard(t) && t.head_name() != Some("_"))
                        .cloned()
                        .unwrap_or_else(|| unref_ty(&item_ty)),
                );
            }
            "collect" => {
                let target = turbo_args.first().or(eff_expected)?;
                let exp_target = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    target.clone(),
                );
                let exp_item = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    item_ty,
                );
                return Some(instantiate_collect_target(&exp_target, &exp_item));
            }
            _ => {}
        }

        None
    }

    pub(in crate::tier2) fn resolve_iterator_item(&mut self, ty: &TypeExpr) -> Option<TypeExpr> {
        // Peel `&mut I` since `impl<I: Iterator + ?Sized> Iterator for &mut I`.
        if ty.is_mut_ref && !ty.is_raw_ptr {
            let inner = unref_ty(ty);
            if inner != *ty {
                return self.resolve_iterator_item(&inner);
            }
        }
        // 1. Direct `Iterator<Item = X>` / `impl Iterator<Item = X>`
        if let Some((_, item)) = ty.assoc_bindings.iter().find(|(k, _)| k == "Item") {
            return Some(item.clone());
        }
        // 1b. Well-known stdlib iterator adapters (`core`/`alloc`/`std`) as a fast path before
        //     invoking the trait solver. Guard against non-`core` types with colliding names
        //     (`pcre2::bytes::Matches`, `bytes::Bytes`, `std::io::Lines`, `bstr::Lines`) and
        //     custom crates whose real `impl Iterator` (e.g. `(&K, &V)` vs `&K`) must win first.
        let origin_cname: Option<&str> = {
            let world_ref = self.session.resolver.world();
            ty.origin
                .map(|(cid, _)| world_ref.crate_name(cid))
                .or_else(|| {
                    self.session
                        .resolve_type_cached(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            self.enclosing_item,
                            ty,
                        )
                        .map(|(_, utd)| world_ref.crate_name(utd.crate_id))
                })
        };
        let head = ty.head_name().unwrap_or("");
        let is_core_str_iter_name = matches!(
            head,
            "Bytes"
                | "Chars"
                | "CharIndices"
                | "Lines"
                | "SplitWhitespace"
                | "SplitAsciiWhitespace"
                | "SplitTerminator"
                | "RSplitTerminator"
                | "SplitInclusive"
                | "Matches"
                | "RMatches"
                | "MatchIndices"
                | "RMatchIndices"
        );
        let allow_fast_builtin_iter = match origin_cname {
            Some("core") => true,
            Some("alloc" | "std") => !is_core_str_iter_name,
            Some(_) => false,
            None => true,
        };
        if allow_fast_builtin_iter && let Some(item) = builtin_iter_adapter_item(ty) {
            return Some(item);
        }
        if let Some(head) = ty.head_name()
            && matches!(
                head,
                "Take"
                    | "Skip"
                    | "Rev"
                    | "Peekable"
                    | "Fuse"
                    | "Cycle"
                    | "StepBy"
                    | "Inspect"
                    | "Cloned"
                    | "Copied"
                    | "Enumerate"
            )
            && let Some(inner) = ty.args.first()
            && let Some(inner_item) = self.resolve_iterator_item(inner)
        {
            return Some(match head {
                "Cloned" | "Copied" => unref_ty(&inner_item),
                "Enumerate" => TypeExpr::tuple(vec![TypeExpr::simple("usize"), inner_item]),
                _ => inner_item,
            });
        }
        // 1c. Custom iterator adapter ADTs (`struct Custom<I: Iterator, ...>` with
        //     `impl<I, ...> Iterator for Custom<I, ...> { type Item = I::Item; }`):
        //     resolve via any `Iterator`-bounded generic parameter whose argument is an Iterator!
        if !ty.args.is_empty()
            && let Some(idx) = self.custom_iter_adapter_param_index(ty)
            && let Some(inner) = ty.args.get(idx)
            && let Some(inner_item) = self.resolve_iterator_item(inner)
        {
            return Some(inner_item);
        }
        // 2. Generic param `I: Iterator<Item = X>` in `ParamEnv`
        if ty.path.len() == 1
            && let Some(bounds) = self.param_env.bounds_by_param.get(&ty.path[0])
        {
            for b in bounds {
                if b.head_name() == Some("Iterator")
                    && let Some((_, item)) = b.assoc_bindings.iter().find(|(k, _)| k == "Item")
                {
                    return Some(item.clone());
                }
            }
        }
        // 3. Real `rustc_next_trait_solver` `<T as Iterator>::Item`!
        let mut heads = Vec::new();
        collect_type_heads(ty, &mut heads);
        let it_tid = self.session.get_or_create_lang_trait(
            self.crate_id,
            self.from_mod,
            "Iterator",
            Some("Item"),
        );
        self.session
            .ensure_impls_loaded(it_tid, "Iterator", &heads, 0);
        let wty = self.session.lower_type_expr(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            ty,
            &self.param_env.type_params,
        );
        let solved = self.session.normalize_assoc_ty(
            &self.param_env.world_clauses,
            &wty,
            it_tid,
            "Item",
            &[],
            &self.param_env.param_names,
        );
        if solved.is_some() {
            return solved;
        }
        // Fallback for third-party generic collection iterator adapters whose `impl Iterator`
        // is macro-generated (e.g. `indexmap::map::IntoValues<K, V>`), never hijacking 0-arg
        // `core::str` colliding names (`Bytes`, `Lines`, `Matches`, ...).
        if !allow_fast_builtin_iter && !is_core_str_iter_name && !ty.args.is_empty() {
            return builtin_iter_adapter_item(ty);
        }
        None
    }

    pub(in crate::tier2) fn resolve_into_iterator_item(
        &mut self,
        ty: &TypeExpr,
    ) -> Option<TypeExpr> {
        let unref_owned = unref_ty(ty);
        let unref = unref_owned.peel_smart_ptr();
        // 1. Direct `impl Iterator<Item = X>` / `dyn Iterator<Item = X>`
        if let Some((_, item)) = unref.assoc_bindings.iter().find(|(k, _)| k == "Item") {
            return Some(item.clone());
        }
        // 2. Built-in std/map containers & iterator adapters (`Vec<T>`, `&[T]`, `HashMap<K, V>`,
        //    `IndexMap<K, V>`, `IntoValues<K, V>`, `Option<T>`, `Range<T>`) before trait-solver work!
        if let Some(item) = container_iter_item(unref, ty.is_ref, ty.is_mut_ref) {
            return Some(item);
        }
        // 3. Already an `Iterator` (`for x in xs.iter().map(...)`)!
        if let Some(it) = self.resolve_iterator_item(unref) {
            return Some(it);
        }
        // 3. Generic param `C: IntoIterator<Item = X>` in `ParamEnv`
        if unref.path.len() == 1
            && let Some(bounds) = self.param_env.bounds_by_param.get(&unref.path[0])
        {
            for b in bounds {
                if matches!(b.head_name(), Some("IntoIterator" | "Iterator"))
                    && let Some((_, item)) = b.assoc_bindings.iter().find(|(k, _)| k == "Item")
                {
                    return Some(item.clone());
                }
            }
        }
        // 4. Real `rustc_next_trait_solver` `<T as IntoIterator>::Item`!
        let mut heads = Vec::new();
        collect_type_heads(unref, &mut heads);
        let into_tid = self.session.get_or_create_lang_trait(
            self.crate_id,
            self.from_mod,
            "IntoIterator",
            Some("Item"),
        );
        self.session
            .ensure_impls_loaded(into_tid, "IntoIterator", &heads, 0);
        let wty = self.session.lower_type_expr(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            ty,
            &self.param_env.type_params,
        );
        if let Some(norm) = self.session.normalize_assoc_ty(
            &self.param_env.world_clauses,
            &wty,
            into_tid,
            "Item",
            &[],
            &self.param_env.param_names,
        ) {
            return Some(norm);
        }
        // Also try unreffed `unref` in case impl is `impl IntoIterator for MyCollection`
        if ty.is_ref {
            let uwty = self.session.lower_type_expr(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                unref,
                &self.param_env.type_params,
            );
            return self.session.normalize_assoc_ty(
                &self.param_env.world_clauses,
                &uwty,
                into_tid,
                "Item",
                &[],
                &self.param_env.param_names,
            );
        }
        None
    }
}
