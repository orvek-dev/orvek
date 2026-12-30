//! Call expressions, closures (including `async ||`), method calls, std combinators,
//! and `Iterator`/`IntoIterator` item inference for `FnInferCtx`.

use rsym_parser::SyntaxKind;
use rsym_store::DefKind;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::sig::{
    ParsedFnSig, TypeExpr, parse_adt_generics_and_tuple_fields, parse_fn_sig, parse_full_impl,
    parse_type_alias_target, parse_type_expr, strip_raw_ident,
};
use crate::syntax_tree::Child;
use crate::types::{GlobalDefId, InlayHintInfo};

use super::helpers::{
    builtin_deref_step, builtin_iter_adapter_item, builtin_to_owned_type, collect_type_heads,
    container_iter_item, contains_wildcard, extract_future_output_binding,
    extract_tuple_fields_from_sig, instantiate_collect_target, unify_type_pattern, unref_ty,
    wrap_impl_future, wrap_impl_iterator,
};
use super::infer::{
    CLOSURE_PARAM_PLACEHOLDER_PREFIX, FnInferCtx, UNWRAP_EXPECTED_SENTINEL,
    VEC_MACRO_ELEM_PLACEHOLDER, expected_collect_item_type, extract_simple_local_name,
    is_expected_sentinel, merge_branch_ty, type_expr_mentions_param, unwrap_iter_item_expected,
    wrap_iter_item_expected, wrap_unwrap_expected,
};

mod assoc_and_helpers;
mod std_combinators;

use assoc_and_helpers::{
    builtin_from_str_err, extract_callee_lifetime_args, extract_qualified_turbofish_self_type,
    extract_raw_fn_ret_type, extract_shorthand_self_param_ty, infer_primitive_or_trait_assoc,
    scrub_sysroot_alloc_param, try_infer_atomic_method,
};

impl<'a, 'r> FnInferCtx<'a, 'r> {
    pub(super) fn infer_call_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let arg_list = self.tree.find_child(nid, SyntaxKind::ARG_LIST);
        let ret = self.infer_call_expr_inner(nid, arg_list, expected);
        // Preserve turbofish `dyn Trait + Auto` / `*const` / `*mut` container constructor
        // display syntax (`Vec::<Box<&(dyn Display + Sync)>>::new()` -> `multi_dyn_trait_bounds`)
        // regardless of which callee branch resolved the call.
        if (self.collect_inlays || self.cursor_tok_opt.is_some())
            && !self.expr_display_overrides.contains_key(&nid)
            && let Some(ref rty) = ret
            && let Some(rhead) = rty.head_name()
            && let Some(callee_node) = self.tree.first_non_attr_child(nid)
            && self.tree.nodes[callee_node as usize].kind == SyntaxKind::PATH_EXPR
        {
            let raw_callee = self.tree.node_text(self.src, callee_node).trim();
            if (raw_callee.contains("dyn ")
                || raw_callee.contains("*const")
                || raw_callee.contains("*mut"))
                && let Some(qual_raw) = extract_qualified_turbofish_self_type(raw_callee)
                && qual_raw.starts_with(rhead)
            {
                let has_sized = self.has_sized_trait_in_world();
                let fmt = super::helpers::format_raw_type_syntax_for_display(&qual_raw, has_sized);
                if !fmt.is_empty() {
                    self.expr_display_overrides.insert(nid, fmt);
                }
            }
        }
        // Cursor-only hover on `(` or `)` of a call argument list (`hover_call_parens`).
        if let (Some(al), Some(rty), Some((ctid, _))) = (arg_list, &ret, self.cursor_tok_opt) {
            let ctok = self.tree.tokens[ctid as usize];
            if matches!(ctok.kind, SyntaxKind::L_PAREN | SyntaxKind::R_PAREN) {
                let an = &self.tree.nodes[al as usize];
                if ctok.byte_start >= an.byte_start && ctok.byte_end <= an.byte_end {
                    self.tok_locals.insert(
                        ctid,
                        (
                            ")".to_owned(),
                            rty.clone(),
                            ctok.byte_start,
                            ctok.byte_end.saturating_sub(ctok.byte_start),
                        ),
                    );
                }
            }
        }
        ret
    }

    pub(super) fn infer_call_expr_inner(
        &mut self,
        nid: u32,
        arg_list: Option<u32>,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let callee_node = self.tree.first_non_attr_child(nid)?;
        let arg_nodes: Vec<u32> = arg_list
            .map(|al| self.tree.non_attr_child_nodes(al).collect())
            .unwrap_or_default();

        // Handle indirect calls through parenthesized or expression callees
        // (`(self.func)(arg)`, `(sort_key)(arg)`, closures, fn pointers, generic Fn* params)!
        if self.tree.nodes[callee_node as usize].kind != SyntaxKind::PATH_EXPR {
            let callee_ty = self.infer_expr(callee_node, None);
            let callable_spec: Option<(Vec<TypeExpr>, Option<TypeExpr>, bool)> =
                callee_ty.as_ref().and_then(|ct| {
                    let unref = unref_ty(ct);
                    if unref.is_callable_sig() || unref.is_closure() || unref.is_fn_ptr() {
                        return Some((
                            unref.args.clone(),
                            unref.callable_output().cloned(),
                            unref.is_async_closure(),
                        ));
                    }
                    if unref.path.len() == 1
                        && let Some(bounds) = self.param_env.bounds_by_param.get(&unref.path[0])
                        && let Some(b) = bounds.iter().find(|b| b.fn_inputs.is_some())
                    {
                        return Some((
                            b.fn_inputs.clone().unwrap_or_default(),
                            b.fn_output.clone(),
                            false,
                        ));
                    }
                    // Indirect call through `Box<dyn SubTrait>` / `dyn SubTrait` / `impl SubTrait`
                    // where `SubTrait` has a `Fn` / `FnMut` / `FnOnce(...) -> Ret` supertrait
                    // (e.g. `axum::boxed::LayerFn<E, E2>: FnOnce(Route<E>) -> Route<E2>`).
                    let peeled = unref.peel_smart_ptr();
                    if peeled.is_dyn_trait || peeled.is_impl_trait {
                        let (res_crate, res_mod, res_inline, res_enc): (
                            u16,
                            u32,
                            &[String],
                            Option<u32>,
                        ) = if let Some((oc, om)) = peeled.origin {
                            (oc, om, &[], None)
                        } else {
                            (
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                            )
                        };
                        if let Some((_, tgid)) = self
                            .session
                            .resolve_type_cached(res_crate, res_mod, res_inline, res_enc, peeled)
                            && let Some(tinfo) =
                                self.session.resolver.def_info(tgid, self.session.overlay)
                            && tinfo.kind == DefKind::Trait
                        {
                            let thdr = crate::sig::parse_trait_header(&tinfo.signature);
                            let mut subst = FxHashMap::default();
                            for (gp, arg) in
                                thdr.generics.type_params.iter().zip(peeled.args.iter())
                            {
                                subst.insert(gp.name.clone(), arg.clone());
                            }
                            if let Some(sb) =
                                thdr.super_bounds.iter().find(|b| b.fn_inputs.is_some())
                            {
                                let ins: Vec<TypeExpr> = sb
                                    .fn_inputs
                                    .as_deref()
                                    .unwrap_or(&[])
                                    .iter()
                                    .map(|p| p.substitute_params(&subst))
                                    .collect();
                                let out =
                                    sb.fn_output.as_ref().map(|r| r.substitute_params(&subst));
                                return Some((ins, out, false));
                            }
                        }
                    }
                    None
                });
            if let Some((param_tys, out_opt, is_async)) = callable_spec {
                for (i, &a) in arg_nodes.iter().enumerate() {
                    self.infer_expr(a, param_tys.get(i));
                }
                let out = out_opt.unwrap_or_else(|| TypeExpr::simple("()"));
                return Some(if is_async { wrap_impl_future(out) } else { out });
            }
            for &a in &arg_nodes {
                self.infer_expr(a, None);
            }
            return None;
        }

        // Check `Some(x)`, `Ok(x)`, `Err(x)`, `drop(x)` (including `Result::<T, E>::Ok(x)` /
        // `Option::<T>::Some(x)` qualified turbofish paths!) fast path!
        if self.tree.nodes[callee_node as usize].kind == SyntaxKind::PATH_EXPR {
            self.infer_const_arg_literals(callee_node);
            let raw_callee = self.tree.node_text(self.src, callee_node).trim();
            let eff_expected = expected.filter(|e| !is_expected_sentinel(e));
            if let Some(res_ty) =
                self.try_infer_qualified_result_option_ctor(raw_callee, &arg_nodes, eff_expected)
            {
                return Some(res_ty);
            }
            match raw_callee {
                "drop" | "core::mem::drop" | "std::mem::drop" if arg_nodes.len() == 1 => {
                    self.infer_expr(arg_nodes[0], None);
                    return Some(TypeExpr::simple("()"));
                }
                "Poll::Ready" | "std::task::Poll::Ready" | "core::task::Poll::Ready" | "Ready"
                    if arg_nodes.len() == 1 =>
                {
                    let expanded_exp = eff_expected.map(|e| {
                        if e.head_name() == Some("Poll") && !e.args.is_empty() {
                            e.clone()
                        } else {
                            self.session.expand_type_alias_in_scope(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                e.clone(),
                            )
                        }
                    });
                    let exp_inner = expanded_exp
                        .as_ref()
                        .filter(|e| e.head_name() == Some("Poll"))
                        .and_then(|e| e.args.first());
                    let inner = self.infer_single_arg_or_expected(&arg_nodes, exp_inner);
                    let mut p = TypeExpr::simple("Poll");
                    p.args = vec![inner];
                    return Some(p);
                }
                "Some" => {
                    let exp_inner = unwrap_iter_item_expected(expected).or_else(|| {
                        eff_expected
                            .filter(|e| e.head_name() == Some("Option"))
                            .and_then(|e| e.args.first())
                    });
                    let inner = self.infer_single_arg_or_expected(&arg_nodes, exp_inner);
                    if !contains_wildcard(&inner) {
                        let mut s = FxHashMap::default();
                        s.insert("T".to_owned(), inner.clone());
                        self.call_substs.insert(nid, s);
                    }
                    let mut opt = TypeExpr::simple("Option");
                    opt.args = vec![inner];
                    return Some(opt);
                }
                "Ok" => {
                    let expanded_exp = self.expand_expected_with_head(eff_expected, "Result", 2);
                    let exp_ok = expanded_exp
                        .as_ref()
                        .filter(|e| e.head_name() == Some("Result"))
                        .and_then(|e| e.args.first());
                    let inner = self.infer_single_arg_or_expected(&arg_nodes, exp_ok);
                    let err_ty = expanded_exp
                        .as_ref()
                        .filter(|e| e.head_name() == Some("Result"))
                        .and_then(|e| e.args.get(1))
                        .cloned()
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut s = FxHashMap::default();
                    if !contains_wildcard(&inner) {
                        s.insert("T".to_owned(), inner.clone());
                    }
                    if !contains_wildcard(&err_ty) {
                        s.insert("E".to_owned(), err_ty.clone());
                    }
                    if !s.is_empty() {
                        self.call_substs.insert(nid, s);
                    }
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![inner, err_ty];
                    return Some(res);
                }
                "Err" => {
                    let expanded_exp = self.expand_expected_with_head(eff_expected, "Result", 2);
                    let exp_err = expanded_exp
                        .as_ref()
                        .filter(|e| e.head_name() == Some("Result"))
                        .and_then(|e| e.args.get(1));
                    let inner = self.infer_single_arg_or_expected(&arg_nodes, exp_err);
                    let ok_ty = expanded_exp
                        .as_ref()
                        .filter(|e| e.head_name() == Some("Result"))
                        .and_then(|e| e.args.first())
                        .cloned()
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    let mut s = FxHashMap::default();
                    if !contains_wildcard(&ok_ty) {
                        s.insert("T".to_owned(), ok_ty.clone());
                    }
                    if !contains_wildcard(&inner) {
                        s.insert("E".to_owned(), inner.clone());
                    }
                    if !s.is_empty() {
                        self.call_substs.insert(nid, s);
                    }
                    let mut res = TypeExpr::simple("Result");
                    res.args = vec![ok_ty, inner];
                    return Some(res);
                }
                _ => {}
            }

            // Calling a local closure variable `f(x)`, local `fn`, or local tuple struct?
            if let Some(p) = self.tree.find_child(callee_node, SyntaxKind::PATH)
                && self.tree.find_child(p, SyntaxKind::PATH).is_none()
                && let Some(seg) = self.tree.find_child(p, SyntaxKind::PATH_SEGMENT)
                && let Some(tid) = self.tree.first_ident_tok(seg)
            {
                let name = self.tree.tok_text(self.src, tid).to_owned();
                if let Some(entry) = self.lookup_var(&name).cloned() {
                    self.tok_locals.insert(
                        tid,
                        (
                            name.clone(),
                            entry.ty.clone(),
                            entry.decl_start,
                            entry.decl_len,
                        ),
                    );
                    if self.collect_param_hints && !entry.closure_param_names.is_empty() {
                        let synth_params: Vec<(String, TypeExpr)> = entry
                            .closure_param_names
                            .iter()
                            .enumerate()
                            .map(|(i, pn)| {
                                (
                                    pn.clone(),
                                    entry
                                        .ty
                                        .args
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| TypeExpr::simple("_")),
                                )
                            })
                            .collect();
                        let synth_sig = ParsedFnSig {
                            params: synth_params,
                            ..ParsedFnSig::default()
                        };
                        self.emit_param_inlay_hints(
                            &synth_sig, &name, arg_list, &arg_nodes, false, None,
                        );
                    }
                    let bound_fn_inputs: Option<Vec<TypeExpr>> = if entry.ty.is_callable_sig() {
                        None
                    } else if entry.ty.path.len() == 1
                        && !entry.ty.is_global
                        && let Some(bounds) = self.param_env.bounds_by_param.get(&entry.ty.path[0])
                    {
                        bounds.iter().find_map(|b| b.fn_inputs.clone())
                    } else {
                        None
                    };
                    let expected_param_tys: Option<&[TypeExpr]> = if entry.ty.is_callable_sig() {
                        Some(entry.ty.args.as_slice())
                    } else {
                        bound_fn_inputs.as_deref()
                    };
                    for (ai, &a) in arg_nodes.iter().enumerate() {
                        let exp_a = expected_param_tys.and_then(|ps| ps.get(ai));
                        let aty = self.infer_expr(a, exp_a);
                        // Back-propagate concrete argument types into APIT (`impl Trait`) params
                        // of fn-item locals (`let f = bar::<3>; f(true);` -> `fn bar<3>(bool)`).
                        if let Some(aty) = aty
                            && let Some((decl_start, mut fitem)) =
                                self.local_fn_items.get(&name).cloned()
                            && fitem.apit_indices.contains(&ai)
                            && ai < fitem.param_tys.len()
                        {
                            fitem.param_tys[ai] = aty;
                            let new_disp = super::infer::format_fn_item_binding(&fitem);
                            self.decl_display_overrides.insert(decl_start, new_disp);
                            self.local_fn_items
                                .insert(name.clone(), (decl_start, fitem));
                        }
                    }
                    // If local has `Fn*`/`AsyncFn*`/`fn(...)` output in `assoc_bindings` or `ParamEnv`, extract return type!
                    if let Some(out) = entry.ty.callable_output() {
                        if entry.ty.is_async_closure() {
                            return Some(wrap_impl_future(out.clone()));
                        }
                        return Some(out.clone());
                    }
                    if entry.ty.is_async_closure() {
                        return Some(wrap_impl_future(TypeExpr::simple("()")));
                    }
                    if entry.ty.is_closure() || entry.ty.is_fn_ptr() {
                        return Some(TypeExpr::simple("()"));
                    }
                    if entry.ty.path.len() == 1
                        && let Some(bounds) = self.param_env.bounds_by_param.get(&entry.ty.path[0])
                        && let Some(out) = bounds.iter().find_map(|b| b.fn_output.clone())
                    {
                        return Some(out);
                    }
                    return None;
                }
                // Calling a function-local tuple struct constructor (`MissingFieldDeserializer(field, PhantomData)`)?
                if let Some(ladt) = self.lookup_local_adt(&name)
                    && !ladt.is_enum
                {
                    let param_set: FxHashSet<String> = ladt.type_params.iter().cloned().collect();
                    let mut subst = FxHashMap::default();
                    for (i, &anode) in arg_nodes.iter().enumerate() {
                        let exp = ladt
                            .tuple_fields
                            .get(i)
                            .map(|t| t.substitute_params(&subst));
                        if let Some(aty) = self.infer_expr(anode, exp.as_ref())
                            && let Some(fty) = ladt.tuple_fields.get(i)
                        {
                            unify_type_pattern(fty, &aty, &param_set, &mut subst);
                        }
                    }
                    let mut out = TypeExpr::simple(ladt.name);
                    out.args = ladt
                        .type_params
                        .iter()
                        .map(|tp| {
                            subst
                                .get(tp)
                                .cloned()
                                .unwrap_or_else(|| TypeExpr::simple(tp))
                        })
                        .collect();
                    return Some(out);
                }
                // Calling a nested local `fn helper(...)` defined inside the enclosing function?
                if let Some(fsig) = self.lookup_local_fn(&name) {
                    if self.collect_param_hints {
                        self.emit_param_inlay_hints(
                            &fsig, &name, arg_list, &arg_nodes, false, None,
                        );
                    }
                    let mut call_subst = FxHashMap::default();
                    if let Some(ref st) = self.param_env.self_ty {
                        call_subst.insert("Self".to_owned(), st.clone());
                    }
                    let raw_ret = self.infer_fn_call_return_with_subst(
                        &fsig,
                        &[],
                        &mut call_subst,
                        &[],
                        &arg_nodes,
                        expected,
                        None,
                    );
                    if !call_subst.is_empty() {
                        self.call_substs.insert(nid, call_subst);
                    }
                    return raw_ret;
                }
            }

            // Qualified UFCS path `<Type>::method(...)` (e.g. `<Generic<i32>>::new()`)!
            if let Some(qret) =
                self.try_infer_angle_qualified_call(raw_callee, arg_list, &arg_nodes, expected)
            {
                return Some(qret);
            }

            // Normal function / associated constructor / tuple struct call.
            let crate_ed = rsym_parser::Edition::from_number(
                self.session.resolver.crate_edition(self.crate_id),
            );
            let parsed_callee = crate::sig::parse_callee_path_with_edition(raw_callee, crate_ed);
            if let Some(crate::sig::ParsedCalleePath {
                segs: seg_owned,
                is_global,
                qual_type_args,
                fn_turbo_args: turbo_args,
            }) = parsed_callee
            {
                let segs: Vec<&str> = seg_owned.iter().map(String::as_str).collect();
                // Function-local inherent associated function (`MyActorHandle::new()`):
                if !is_global
                    && segs.len() == 2
                    && let Some(fsig) = self.lookup_local_impl_fn(segs[0], segs[1])
                {
                    let mut self_ty = TypeExpr::simple(segs[0]);
                    self_ty.args = qual_type_args.clone();
                    let mut call_subst = FxHashMap::default();
                    call_subst.insert("Self".to_owned(), self_ty);
                    return self.infer_fn_call_return_with_subst(
                        &fsig,
                        &[],
                        &mut call_subst,
                        &turbo_args,
                        &arg_nodes,
                        expected,
                        None,
                    );
                }
                // Function-local enum tuple-variant constructor (`Opt::Command1(c1)`):
                if !is_global
                    && segs.len() == 2
                    && let Some(ladt) = self.lookup_local_adt(segs[0])
                    && ladt.is_enum
                    && let Some((_, vfields, _)) =
                        ladt.variants.iter().find(|(vn, _, _)| vn == segs[1])
                {
                    let param_set: FxHashSet<String> = ladt.type_params.iter().cloned().collect();
                    let mut subst = FxHashMap::default();
                    for (i, &anode) in arg_nodes.iter().enumerate() {
                        let exp = vfields.get(i).map(|t| t.substitute_params(&subst));
                        if let Some(aty) = self.infer_expr(anode, exp.as_ref())
                            && let Some(fty) = vfields.get(i)
                        {
                            unify_type_pattern(fty, &aty, &param_set, &mut subst);
                        }
                    }
                    let mut out = TypeExpr::simple(ladt.name);
                    out.args = ladt
                        .type_params
                        .iter()
                        .map(|tp| {
                            subst
                                .get(tp)
                                .cloned()
                                .unwrap_or_else(|| TypeExpr::simple(tp))
                        })
                        .collect();
                    return Some(out);
                }
                let mut bound_trait_subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                let defs = if !is_global && segs.len() == 2 && self.param_env.is_type_param(segs[0])
                {
                    let mut gp_defs: Vec<GlobalDefId> = Vec::new();
                    if let Some(bounds) = self.param_env.bounds_by_param.get(segs[0]).cloned() {
                        for b in &bounds {
                            if b.trait_path.is_empty() {
                                continue;
                            }
                            let bsegs: Vec<&str> =
                                b.trait_path.iter().map(String::as_str).collect();
                            let tds = self.session.resolve_path_cached(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                &bsegs,
                                b.is_global,
                            );
                            for td in tds {
                                if self.session.resolver.def_kind(td, self.session.overlay)
                                    != Some(DefKind::Trait)
                                {
                                    continue;
                                }
                                for item_id in self.session.resolver.find_trait_assoc_item(
                                    td,
                                    segs[1],
                                    true,
                                    self.session.overlay,
                                ) {
                                    if self
                                        .session
                                        .resolver
                                        .def_kind(item_id, self.session.overlay)
                                        == Some(DefKind::Fn)
                                        && !gp_defs.contains(&item_id)
                                    {
                                        if !b.args.is_empty()
                                            && let Some(tinfo) = self
                                                .session
                                                .resolver
                                                .def_info(td, self.session.overlay)
                                        {
                                            let thdr =
                                                crate::sig::parse_trait_header(&tinfo.signature);
                                            for (tp, arg) in
                                                thdr.generics.type_params.iter().zip(b.args.iter())
                                            {
                                                bound_trait_subst
                                                    .entry(tp.name.clone())
                                                    .or_insert_with(|| arg.clone());
                                            }
                                        }
                                        gp_defs.push(item_id);
                                    }
                                }
                            }
                            if !gp_defs.is_empty() {
                                break;
                            }
                        }
                    }
                    gp_defs
                } else {
                    let cache_key = (segs.len() >= 2
                        && self.local_adts.iter().all(FxHashMap::is_empty))
                    .then(|| {
                        (
                            is_global,
                            segs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
                        )
                    });
                    if let Some(ref ck) = cache_key
                        && let Some(cached) = self.assoc_callee_cache.get(ck)
                    {
                        cached.clone()
                    } else {
                        let mut resolved = self.session.resolve_path_cached(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            self.enclosing_item,
                            &segs,
                            is_global,
                        );
                        // Cross-sysroot incoherent inherent associated fn lookup (e.g. Rust 1.100.1
                        // `core::io::Error` struct with `impl Error { pub fn new(...) }` in `alloc`
                        // and `pub fn last_os_error()` in `std`!)
                        if resolved.is_empty() && segs.len() >= 2 {
                            resolved = self.resolve_sysroot_incoherent_assoc_fn(&segs, is_global);
                        }
                        // Associated-type bound associated fn lookup (`S::Error::custom(...)`,
                        // `S::Error::error_message(...)`, `S::Error::error_io(...)`) and
                        // in-scope trait / `#[derive(Trait)]` (+ super-trait) associated fn lookup
                        // (`Opt::command()`, `Opt::try_parse_from(...)`, `Cli::try_parse()`,
                        // `OsString::from_vec(...)`, `OsStr::from_bytes(...)`, `File::from_raw_fd(...)`)!
                        if resolved.is_empty() && segs.len() >= 2 {
                            resolved = self.resolve_trait_or_derived_assoc_fn(&segs, is_global);
                        }
                        if let Some(ck) = cache_key {
                            self.assoc_callee_cache.insert(ck, resolved.clone());
                        }
                        resolved
                    }
                };
                let (qual_self_ty, callee_def_opt) =
                    self.build_qual_self_ty_and_callee(&segs, is_global, &qual_type_args, defs);

                if let Some(callee_def) = callee_def_opt
                    && let Some(info) = self
                        .session
                        .resolver
                        .def_info(callee_def, self.session.overlay)
                {
                    match info.kind {
                        DefKind::Struct => {
                            // Tuple struct constructor `Wrapper(val)`!
                            let (pg, tuple_fields) =
                                parse_adt_generics_and_tuple_fields(&info.signature);
                            let param_set: FxHashSet<String> =
                                pg.type_params.iter().map(|p| p.name.clone()).collect();
                            let mut subst = FxHashMap::default();
                            for (gp, ta) in pg.type_params.iter().zip(turbo_args.iter()) {
                                subst.insert(gp.name.clone(), ta.clone());
                            }
                            if let Some(exp) = eff_expected
                                && !pg.type_params.is_empty()
                                && exp.head_name() == Some(info.name.as_str())
                            {
                                for (gp, ea) in pg.type_params.iter().zip(exp.args.iter()) {
                                    if !contains_wildcard(ea) {
                                        subst.entry(gp.name.clone()).or_insert_with(|| ea.clone());
                                    }
                                }
                            }
                            for (i, &anode) in arg_nodes.iter().enumerate() {
                                let exp = tuple_fields.get(i).map(|t| t.substitute_params(&subst));
                                if let Some(aty) = self.infer_expr(anode, exp.as_ref())
                                    && let Some(fty) = tuple_fields.get(i)
                                {
                                    unify_type_pattern(fty, &aty, &param_set, &mut subst);
                                }
                            }
                            if !subst.is_empty() {
                                self.call_substs.insert(nid, subst.clone());
                            }
                            let mut out = TypeExpr::simple(info.name.clone());
                            out.args = pg
                                .type_params
                                .iter()
                                .map(|p| {
                                    subst
                                        .get(&p.name)
                                        .cloned()
                                        .unwrap_or_else(|| TypeExpr::simple(&p.name))
                                })
                                .collect();
                            // Preserve explicit lifetime argument on tuple-struct constructor
                            // calls (`S::<'static>(...)` -> `S<'static>`, `S::<'_>` / `S::<'a>` -> `S<'_>`).
                            if (self.collect_inlays || self.cursor_tok_opt.is_some())
                                && info.signature.contains("<'")
                                && let Some(lt_args) =
                                    extract_callee_lifetime_args(self.tree, self.src, callee_node)
                                && !lt_args.is_empty()
                            {
                                let lt_strs: Vec<&str> = lt_args
                                    .iter()
                                    .map(|lt| if lt == "'static" { "'static" } else { "'_" })
                                    .collect();
                                let mut all_args: Vec<String> =
                                    lt_strs.into_iter().map(str::to_owned).collect();
                                for a in &out.args {
                                    all_args.push(a.display_string());
                                }
                                self.expr_display_overrides
                                    .insert(nid, format!("{}<{}>", info.name, all_args.join(", ")));
                            }
                            return Some(out);
                        }
                        DefKind::Variant => {
                            let tuple_fields = extract_tuple_fields_from_sig(&info.signature);
                            let mut parent_name = String::new();
                            let mut param_names = Vec::new();
                            let mut param_set = FxHashSet::default();
                            if let Some(pid) = info.parent_def
                                && let Some(pinfo) =
                                    self.session.resolver.def_info(pid, self.session.overlay)
                            {
                                parent_name = pinfo.name;
                                let (pg, _) = parse_adt_generics_and_tuple_fields(&pinfo.signature);
                                for gp in pg.type_params {
                                    param_set.insert(gp.name.clone());
                                    param_names.push(gp.name);
                                }
                            }
                            let mut subst = FxHashMap::default();
                            if let Some(exp) = eff_expected
                                && !param_names.is_empty()
                            {
                                let expanded_exp = if exp.head_name() == Some(parent_name.as_str())
                                    && exp.args.len() >= param_names.len()
                                {
                                    exp.clone()
                                } else {
                                    self.session.expand_type_alias_in_scope(
                                        self.crate_id,
                                        self.from_mod,
                                        &self.inline_path,
                                        exp.clone(),
                                    )
                                };
                                if expanded_exp.head_name() == Some(parent_name.as_str()) {
                                    for (pn, ea) in param_names.iter().zip(expanded_exp.args.iter())
                                    {
                                        if !contains_wildcard(ea) {
                                            subst.insert(pn.clone(), ea.clone());
                                        }
                                    }
                                }
                            }
                            for (i, &anode) in arg_nodes.iter().enumerate() {
                                let exp = tuple_fields
                                    .get(i)
                                    .map(|t| t.substitute_params(&subst))
                                    .filter(|t| {
                                        !contains_wildcard(t)
                                            && !(t.path.len() == 1
                                                && !t.is_global
                                                && param_set.contains(&t.path[0]))
                                    });
                                if let Some(aty) = self.infer_expr(anode, exp.as_ref())
                                    && let Some(fty) = tuple_fields.get(i)
                                {
                                    unify_type_pattern(fty, &aty, &param_set, &mut subst);
                                }
                            }
                            if !subst.is_empty() {
                                self.call_substs.insert(nid, subst.clone());
                            }
                            if !parent_name.is_empty() {
                                let mut out = TypeExpr::simple(parent_name);
                                out.args = param_names
                                    .iter()
                                    .map(|p| {
                                        subst.get(p).cloned().unwrap_or_else(|| TypeExpr::simple(p))
                                    })
                                    .collect();
                                return Some(out);
                            }
                        }
                        DefKind::Fn => {
                            let mut init_subst = bound_trait_subst;
                            // If `fn` belongs to an `impl<T> Foo<T>`, include `impl` type params
                            // AND any `Fn*` bounds on those impl params (`impl<T, F: Fn() -> T> Pool<T, F>`)!
                            let mut extra_param_names = Vec::new();
                            let mut impl_fn_where_preds: Vec<crate::sig::ParsedWherePred> =
                                Vec::new();
                            let mut is_trait_ufcs_call = false;
                            if let Some(pid) = info.parent_def
                                && let Some(pinfo) =
                                    self.session.resolver.def_info(pid, self.session.overlay)
                            {
                                if pinfo.kind == DefKind::Impl {
                                    let fimpl = parse_full_impl(&pinfo.signature);
                                    for gp in &fimpl.generics.type_params {
                                        extra_param_names.push(gp.name.clone());
                                        if gp.bounds.iter().any(|b| b.fn_inputs.is_some()) {
                                            impl_fn_where_preds.push(crate::sig::ParsedWherePred {
                                                bounded_ty: TypeExpr::simple(gp.name.clone()),
                                                bounds: gp.bounds.clone(),
                                            });
                                        }
                                    }
                                    for wp in &fimpl.generics.where_preds {
                                        if wp.bounds.iter().any(|b| b.fn_inputs.is_some()) {
                                            impl_fn_where_preds.push(wp.clone());
                                        }
                                    }
                                    if let Some(ref st) = fimpl.self_ty {
                                        let mut stamped_st = st.clone();
                                        if callee_def.crate_id != self.crate_id
                                            || info.owner_mod != self.from_mod
                                        {
                                            let impl_owner = pinfo.owner_mod;
                                            let is_impl_tp = |name: &str| {
                                                extra_param_names.iter().any(|p| p == name)
                                            };
                                            stamped_st.stamp_origin_with(
                                                callee_def.crate_id,
                                                impl_owner,
                                                &is_impl_tp,
                                            );
                                        }
                                        init_subst.insert("Self".to_owned(), stamped_st.clone());
                                        // If called via a qualified type with explicit turbofish args
                                        // (`Vec::<u8>::new()`, `Arc::<[u8]>::new_uninit_slice()`,
                                        // `FxHashMap::<K, V>::default()`) or a qualified type alias
                                        // (`FxHashSet::default()`), expand aliases and pre-bind concrete
                                        // impl generic args while leaving unbound alias params free so
                                        // downstream `.insert(...)` refines them.
                                        if let Some(ref qst) = qual_self_ty {
                                            self.prebind_qual_self_ty_args(
                                                st,
                                                &stamped_st,
                                                qst,
                                                &extra_param_names,
                                                &mut init_subst,
                                            );
                                        }
                                    }
                                } else if pinfo.kind == DefKind::Trait {
                                    // UFCS trait call (`Default::default()`, `From::from(x)`, `Clone::clone(&x)`):
                                    // `qual_self_ty` is the TRAIT name, NOT `Self`! Let `Self` unify from args / `expected`.
                                    let is_trait_prefix =
                                        qual_self_ty.as_ref().and_then(TypeExpr::head_name)
                                            == Some(pinfo.name.as_str());
                                    if is_trait_prefix {
                                        is_trait_ufcs_call = true;
                                        extra_param_names.push("Self".to_owned());
                                    } else if let Some(qst) = qual_self_ty {
                                        init_subst.insert("Self".to_owned(), qst);
                                    }
                                } else if let Some(qst) = qual_self_ty {
                                    init_subst.insert("Self".to_owned(), qst);
                                }
                            } else if let Some(qst) = qual_self_ty {
                                init_subst.insert("Self".to_owned(), qst);
                            }
                            let filtered_sig = if info.signature.contains("cfg") {
                                let eval = |e: &str| {
                                    self.session
                                        .resolver
                                        .is_overlay_cfg_active(callee_def.crate_id, e)
                                };
                                crate::completion::filter_active_fn_sig_params(
                                    &info.signature,
                                    &eval,
                                )
                            } else {
                                None
                            };
                            let mut fsig =
                                parse_fn_sig(filtered_sig.as_deref().unwrap_or(&info.signature));
                            let callee_inline_mod: Vec<String> =
                                if crate::overlay::is_overlay_def(callee_def.local_def) {
                                    self.session
                                        .overlay
                                        .and_then(|ov| ov.get_def(callee_def))
                                        .map(|(_, od)| od.inline_mod_path.clone())
                                        .unwrap_or_default()
                                } else {
                                    Vec::new()
                                };
                            let eff_owner_mod = if !callee_inline_mod.is_empty() {
                                self.session
                                    .resolver
                                    .exact_shard_mod(
                                        callee_def.crate_id,
                                        info.owner_mod,
                                        &callee_inline_mod,
                                    )
                                    .unwrap_or(info.owner_mod)
                            } else {
                                info.owner_mod
                            };
                            if (callee_def.crate_id != self.crate_id
                                || eff_owner_mod != self.from_mod
                                || callee_inline_mod != self.inline_path)
                                && let Some(ref mut rty) = fsig.ret_ty
                            {
                                let is_tparam = |name: &str| {
                                    extra_param_names.iter().any(|p| p == name)
                                        || fsig
                                            .generics
                                            .type_params
                                            .iter()
                                            .any(|gp| gp.name == name)
                                };
                                // If callee lives in a dirty inline module (e.g. `pub mod api`)
                                // and its return type is an unqualified item declared in that
                                // inline module (e.g. `UnitOut`), qualify with `callee_inline_mod`
                                // so it resolves accurately from outer scopes even when brand-new.
                                if !callee_inline_mod.is_empty()
                                    && !rty.is_global
                                    && rty.path.len() == 1
                                    && !is_tparam(&rty.path[0])
                                    && let Some(ov) = self.session.overlay
                                    && let Some((of, _)) = ov.get_def(callee_def)
                                    && !of
                                        .find_item_in_mod(&callee_inline_mod, &rty.path[0])
                                        .is_empty()
                                {
                                    let mut qualified = callee_inline_mod.clone();
                                    qualified.extend(rty.path.iter().cloned());
                                    rty.path = qualified;
                                    rty.origin = Some((callee_def.crate_id, info.owner_mod));
                                } else {
                                    rty.stamp_origin_with(
                                        callee_def.crate_id,
                                        eff_owner_mod,
                                        &is_tparam,
                                    );
                                }
                            }
                            if self.collect_param_hints {
                                let fn_name = segs.last().copied().unwrap_or("");
                                self.emit_param_inlay_hints(
                                    &fsig,
                                    fn_name,
                                    arg_list,
                                    &arg_nodes,
                                    false,
                                    Some(callee_def),
                                );
                            }
                            if !impl_fn_where_preds.is_empty() {
                                fsig.generics.where_preds.extend(impl_fn_where_preds);
                            }
                            // When a method with shorthand `self` / `&self` / `&mut self` is
                            // called via UFCS (`Arc::clone(&x)`, `Pin::get_mut(self)`,
                            // `DirBuilderExt::mode(&mut b, m)`), `parse_fn_sig` skipped the
                            // shorthand receiver parameter. Prepend `("self", (&mut) Self)` so
                            // argument 0 unifies `Self` and all impl generic params!
                            if info.has_self_param
                                && !fsig.params.first().is_some_and(|(n, _)| n == "self")
                            {
                                let self_param_ty =
                                    extract_shorthand_self_param_ty(&info.signature);
                                fsig.params.insert(0, ("self".to_owned(), self_param_ty));
                            }
                            let self_ty_opt = init_subst.get("Self").cloned();
                            let trait_def_opt = info.parent_def.filter(|&pid| {
                                self.session
                                    .resolver
                                    .def_info(pid, self.session.overlay)
                                    .is_some_and(|pi| pi.kind == DefKind::Trait)
                            });
                            let mut call_subst = init_subst.clone();
                            let raw_ret = self.infer_fn_call_return_with_subst(
                                &fsig,
                                &extra_param_names,
                                &mut call_subst,
                                &turbo_args,
                                &arg_nodes,
                                expected,
                                Some((info.parent_def, trait_def_opt, self_ty_opt.as_ref())),
                            );
                            // Fill omitted trailing ADT generic defaults (e.g. `A: Allocator = Global`,
                            // `S = RandomState` on `HashMap<K, V, S, A>`, `HashSet<V, S, A>`, `Arc<T, A>`,
                            // `Vec<T, A>`) so constructors like `FxHashMap::default()` / `Arc::try_unwrap()`
                            // never leak unbound `A`!
                            let mut filled_defaults = false;
                            if let Some(pid) = info.parent_def
                                && let Some(pinfo) =
                                    self.session.resolver.def_info(pid, self.session.overlay)
                                && pinfo.kind == DefKind::Impl
                            {
                                let fimpl = parse_full_impl(&pinfo.signature);
                                if let Some(ref impl_st) = fimpl.self_ty
                                    && !impl_st.args.is_empty()
                                    && let Some((_, adt_gid)) = self.session.resolve_type_cached(
                                        pid.crate_id,
                                        pinfo.owner_mod,
                                        &[],
                                        None,
                                        impl_st,
                                    )
                                {
                                    self.session.intern_adt(adt_gid);
                                    if let Some(entry) =
                                        self.session.adt_defaults.get(&adt_gid).cloned()
                                    {
                                        for (arg_ty, def_opt) in
                                            impl_st.args.iter().zip(entry.defaults.iter())
                                        {
                                            if let Some(def_ty) = def_opt
                                                && arg_ty.path.len() == 1
                                                && !arg_ty.is_global
                                                && extra_param_names
                                                    .iter()
                                                    .any(|ep| ep == &arg_ty.path[0])
                                            {
                                                let already_concrete = call_subst
                                                    .get(&arg_ty.path[0])
                                                    .is_some_and(|v| {
                                                        !contains_wildcard(v)
                                                            && !(v.path.len() == 1
                                                                && !v.is_global
                                                                && v.path[0] == arg_ty.path[0])
                                                    });
                                                if !already_concrete {
                                                    let mut dt = def_ty.clone();
                                                    dt.origin =
                                                        Some((entry.crate_id, entry.owner_mod));
                                                    call_subst.insert(arg_ty.path[0].clone(), dt);
                                                    filled_defaults = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Also default any remaining unbound `A: Allocator` impl param on
                                // sysroot/hashbrown containers (`Vec<T, A>`, `HashMap<K, V, S, A>`,
                                // `Arc<T, A>`) to `Global` even if `#[unstable]` prevented ADT default extraction!
                                let impl_cname =
                                    self.session.resolver.world().crate_name(pid.crate_id);
                                if matches!(impl_cname, "core" | "alloc" | "std" | "hashbrown") {
                                    for gp in &fimpl.generics.type_params {
                                        let is_alloc_param =
                                            gp.bounds.iter().any(|b| {
                                                matches!(
                                                    b.head_name(),
                                                    Some("Allocator" | "AllocatorNightly")
                                                )
                                            }) || fimpl.generics.where_preds.iter().any(|wp| {
                                                wp.bounded_ty.path.len() == 1
                                                    && wp.bounded_ty.path[0] == gp.name
                                                    && wp.bounds.iter().any(|b| {
                                                        matches!(
                                                            b.head_name(),
                                                            Some("Allocator" | "AllocatorNightly")
                                                        )
                                                    })
                                            });
                                        if is_alloc_param {
                                            let already_concrete =
                                                call_subst.get(&gp.name).is_some_and(|v| {
                                                    !contains_wildcard(v)
                                                        && !(v.path.len() == 1
                                                            && !v.is_global
                                                            && v.path[0] == gp.name)
                                                });
                                            if !already_concrete {
                                                call_subst.insert(
                                                    gp.name.clone(),
                                                    TypeExpr::simple("Global"),
                                                );
                                                filled_defaults = true;
                                            }
                                        }
                                    }
                                }
                            }
                            let raw_ret = if filled_defaults {
                                raw_ret.map(|r| r.substitute_params(&call_subst))
                            } else {
                                raw_ret
                            };
                            // Also clean up any trailing unbound `A` allocator placeholder on
                            // sysroot/hashbrown container constructors (`Vec<T, A>` -> `Vec<T, Global>`,
                            // `Result<Vec<u8, A>, E>` -> `Result<Vec<u8, Global>, E>`), even when
                            // the enclosing caller fn happens to have an unrelated type param `A`
                            // (e.g. `serde`'s `fn visit_seq<A>(self, mut seq: A)`).
                            let raw_ret = raw_ret.map(|mut r| {
                                let cname = self
                                    .session
                                    .resolver
                                    .world()
                                    .crate_name(callee_def.crate_id);
                                let caller_passed_alloc_a = call_subst.get("A").is_some_and(|v| {
                                    v.path.len() == 1
                                        && !v.is_global
                                        && v.path[0] == "A"
                                        && self.param_env.is_type_param("A")
                                });
                                if matches!(cname, "core" | "alloc" | "std" | "hashbrown")
                                    && !caller_passed_alloc_a
                                {
                                    scrub_sysroot_alloc_param(&mut r);
                                }
                                r
                            });
                            if !call_subst.is_empty() {
                                self.call_substs.insert(nid, call_subst.clone());
                            }
                            let norm_ret = raw_ret.map(|r| {
                                // On a UFCS trait call (`Default::default()`, `From::from(x)`) without
                                // expected type, return a trackable placeholder so a subsequent tail
                                // expression / assignment refines `let y = Default::default(); y`!
                                if is_trait_ufcs_call
                                    && !call_subst.contains_key("Self")
                                    && r.head_name() == Some("Self")
                                {
                                    self.expr_unresolved_params.insert(
                                        nid,
                                        vec![super::infer::UNINIT_LOCAL_PLACEHOLDER.to_owned()],
                                    );
                                    return TypeExpr::simple(
                                        super::infer::UNINIT_LOCAL_PLACEHOLDER,
                                    );
                                }
                                let norm = self.normalize_assoc_projections_with_bounds(
                                    &r,
                                    info.parent_def,
                                    None,
                                    self_ty_opt.as_ref(),
                                    &call_subst,
                                    Some((&fsig.generics, callee_def.crate_id, info.owner_mod)),
                                    0,
                                );
                                if norm.path.len() == 1
                                    && !norm.is_global
                                    && self.param_env.type_params.contains_key(&norm.path[0])
                                {
                                    norm
                                } else {
                                    self.session.expand_type_alias_in_origin(
                                        callee_def.crate_id,
                                        info.owner_mod,
                                        &[],
                                        norm,
                                    )
                                }
                            });
                            // Preserve rich display syntax for RPIT/raw-ptr/multi-bound/HRTB return
                            // types (`fn foo5() -> &'static for<'a> dyn Fn(...)`,
                            // `fn foo7() -> *const (impl Fn(f64, f64) -> u32 + Sized)`),
                            // ONLY when collecting inlays or hovering (zero cost in `rsym stats`).
                            let mut norm_ret = norm_ret;
                            if (self.collect_inlays || self.cursor_tok_opt.is_some())
                                && let Some(raw_ret_str) = extract_raw_fn_ret_type(&info.signature)
                                && (raw_ret_str.contains("*const")
                                    || raw_ret_str.contains("*mut")
                                    || raw_ret_str.contains("impl ")
                                    || raw_ret_str.contains("dyn ")
                                    || raw_ret_str.contains("for<"))
                            {
                                let has_sized = self.has_sized_trait_in_world();
                                let fmt = super::helpers::format_raw_type_syntax_for_display(
                                    raw_ret_str,
                                    has_sized,
                                );
                                if !fmt.is_empty() {
                                    self.expr_display_overrides.insert(nid, fmt.clone());
                                    if norm_ret.is_none() {
                                        norm_ret = Some(TypeExpr::simple(fmt));
                                    }
                                }
                            }
                            if let Some(ref ret_ty) = norm_ret {
                                let mut unres: Vec<String> = Vec::new();
                                for p in extra_param_names
                                    .iter()
                                    .chain(fsig.generics.type_params.iter().map(|g| &g.name))
                                {
                                    if self.param_env.type_params.contains_key(p) {
                                        continue;
                                    }
                                    let bound_concrete = call_subst.get(p).is_some_and(|v| {
                                        !contains_wildcard(v)
                                            && !(v.path.len() == 1
                                                && !v.is_global
                                                && v.path[0] == *p)
                                    });
                                    if !bound_concrete
                                        && type_expr_mentions_param(ret_ty, p)
                                        && !unres.contains(p)
                                    {
                                        unres.push(p.clone());
                                    }
                                }
                                if !unres.is_empty() {
                                    self.expr_unresolved_params.insert(nid, unres);
                                }
                            }
                            return norm_ret;
                        }
                        _ => {}
                    }
                }

                // Fallback for derived/primitive associated constructors (`Self::default()`,
                // `Foo::default()`, `u8::from(x)`, `char::from(b)`, `str::trim(s)`, `Cow::from(x)`).
                if segs.len() >= 2 {
                    let arg_tys: Vec<Option<TypeExpr>> = arg_nodes
                        .iter()
                        .map(|&a| self.infer_expr(a, None))
                        .collect();
                    let concrete_args: Vec<TypeExpr> = arg_tys
                        .iter()
                        .map(|t| t.clone().unwrap_or_else(|| TypeExpr::simple("_")))
                        .collect();
                    let builtin_turbo = if !qual_type_args.is_empty() && turbo_args.is_empty() {
                        qual_type_args.as_slice()
                    } else {
                        turbo_args.as_slice()
                    };
                    if let Some(prim_ret) = self.try_infer_builtin_assoc_call(
                        &segs,
                        is_global,
                        builtin_turbo,
                        &concrete_args,
                        expected,
                    ) {
                        return Some(prim_ret);
                    }
                    self.infer_expr(callee_node, None);
                    return None;
                }
            }
        }

        // Fallback: still walk sub-expressions so nested calls/locals are inferred!
        self.infer_expr(callee_node, None);
        for &a in &arg_nodes {
            self.infer_expr(a, None);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn infer_fn_call_return_with_subst(
        &mut self,
        fsig: &ParsedFnSig,
        extra_params: &[String],
        subst: &mut FxHashMap<String, TypeExpr>,
        turbo_args: &[TypeExpr],
        arg_nodes: &[u32],
        expected: Option<&TypeExpr>,
        assoc_ctx: Option<(Option<GlobalDefId>, Option<GlobalDefId>, Option<&TypeExpr>)>,
    ) -> Option<TypeExpr> {
        let mut param_set: FxHashSet<String> = extra_params.iter().cloned().collect();
        for (i, gp) in fsig.generics.type_params.iter().enumerate() {
            param_set.insert(gp.name.clone());
            if let Some(ta) = turbo_args.get(i)
                && !contains_wildcard(ta)
            {
                subst.insert(gp.name.clone(), ta.clone());
            }
        }

        // Collect `Fn`/`FnMut`/`FnOnce` bounds per generic param so closure arguments get parameter types!
        let mut fn_bounds: FxHashMap<String, (Vec<TypeExpr>, Option<TypeExpr>)> =
            FxHashMap::default();
        for gp in &fsig.generics.type_params {
            for b in &gp.bounds {
                if let Some(ref ins) = b.fn_inputs {
                    fn_bounds.insert(gp.name.clone(), (ins.clone(), b.fn_output.clone()));
                }
            }
        }
        for wp in &fsig.generics.where_preds {
            if wp.bounded_ty.path.len() == 1 {
                for b in &wp.bounds {
                    if let Some(ref ins) = b.fn_inputs {
                        fn_bounds.insert(
                            wp.bounded_ty.path[0].clone(),
                            (ins.clone(), b.fn_output.clone()),
                        );
                    }
                }
            }
        }

        // Pre-bind generic params from `expected` return type so constructors like
        // `Box::new(move |x| ...)`, `RefCell::new(vec![])`, `Arc::new(HashMap::new())`,
        // `Mutex::new(vec![])` propagate concrete expected types down into their arguments!
        // Never bind a generic param to itself (`W -> W`) or overwrite explicit turbofish/impl substs.
        if let (Some(ret_pat), Some(exp)) = (
            fsig.ret_ty.as_ref(),
            expected.filter(|e| !is_expected_sentinel(e)),
        ) {
            let eff_ret_pat = if let Some(self_t) = subst.get("Self") {
                ret_pat.substitute_self(self_t)
            } else {
                ret_pat.clone()
            };
            let mut pre_subst = subst.clone();
            if unify_type_pattern(&eff_ret_pat, exp, &param_set, &mut pre_subst) {
                for (k, v) in pre_subst {
                    if !contains_wildcard(&v)
                        && !(v.path.len() == 1 && !v.is_global && param_set.contains(&v.path[0]))
                    {
                        subst.entry(k).or_insert(v);
                    }
                }
            }
        }

        // Infer each argument and unify against declared parameter types.
        // Track placeholder `vec![]` / `Vec::new()` argument nodes so trait-guided or
        // sibling-argument refinement also updates `self.expr_types[anode]`!
        let mut vec_placeholder_args: Vec<(u32, Option<String>, String)> = Vec::new();
        for (i, &anode) in arg_nodes.iter().enumerate() {
            let raw_pty_opt = fsig.params.get(i).map(|(_, t)| t);
            // Substitute `Self` into declared parameter types (e.g. `Arc::make_mut(this: &mut Self)`
            // where `Self = Arc<T>`) so unification matches `&mut Arc<...>` cleanly!
            let pty_owned: Option<TypeExpr> = raw_pty_opt.map(|pt| {
                if let Some(self_t) = subst.get("Self") {
                    pt.substitute_self(self_t)
                } else {
                    pt.clone()
                }
            });
            let pty_opt = pty_owned.as_ref();
            if self.tree.nodes[anode as usize].kind == SyntaxKind::CLOSURE_EXPR {
                // Propagate expected closure param types & return type from generic `Fn*` bounds
                // OR inline/substituted `impl Fn(...)` / `dyn FnMut(...)` / `fn(...)`, and
                // normalize associated-type projections like `&Self::Captures` or `Self::Item`!
                let (c_params, c_out_pat): (Option<Vec<TypeExpr>>, Option<TypeExpr>) = pty_opt
                    .and_then(|pt| {
                        if let Some(phead) = pt.head_name()
                            && let Some((ins, out)) = fn_bounds.get(phead)
                        {
                            let s_ins = ins
                                .iter()
                                .map(|t| {
                                    let sub = t.substitute_params(subst);
                                    if let Some((ip, td, st)) = assoc_ctx {
                                        self.normalize_assoc_projections(&sub, ip, td, st, subst, 0)
                                    } else {
                                        sub
                                    }
                                })
                                .collect();
                            return Some((Some(s_ins), out.clone()));
                        }
                        let spt = pt.substitute_params(subst);
                        if spt.is_callable_sig() {
                            let norm_args = if !spt.args.is_empty() {
                                Some(
                                    spt.args
                                        .iter()
                                        .map(|a| {
                                            if let Some((ip, td, st)) = assoc_ctx {
                                                self.normalize_assoc_projections(
                                                    a, ip, td, st, subst, 0,
                                                )
                                            } else {
                                                a.clone()
                                            }
                                        })
                                        .collect(),
                                )
                            } else {
                                None
                            };
                            return Some((norm_args, spt.callable_output().cloned()));
                        }
                        None
                    })
                    .unwrap_or((None, None));
                let c_exp_ret: Option<TypeExpr> = c_out_pat.as_ref().map(|out| {
                    let sub = out.substitute_params(subst);
                    let sub = if let Some((ip, td, st)) = assoc_ctx {
                        self.normalize_assoc_projections(&sub, ip, td, st, subst, 0)
                    } else {
                        sub
                    };
                    let body_has_nested_closure = self.tree.nodes[anode as usize..]
                        .iter()
                        .skip(1)
                        .take_while(|n| {
                            n.byte_start == u32::MAX
                                || n.byte_start < self.tree.nodes[anode as usize].byte_end
                        })
                        .any(|n| n.kind == SyntaxKind::CLOSURE_EXPR);
                    if body_has_nested_closure
                        && let Some((oc, om)) = sub.origin
                        && !matches!(sub.head_name(), Some("Result" | "Option" | "()" | "bool"))
                    {
                        self.session.expand_type_alias_in_origin(oc, om, &[], sub)
                    } else {
                        sub
                    }
                });
                let (is_async, params, c_ret) =
                    self.infer_closure_sig(anode, c_params.as_deref(), c_exp_ret.as_ref());
                let c_ty = if is_async {
                    TypeExpr::async_closure(params, c_ret.clone())
                } else {
                    TypeExpr::closure(params, c_ret.clone())
                };
                // Cursor-only hover on closure `|` token inside call args (`foo(|x: i32| x)` — `hover_closure`).
                if let Some((ctid, _)) = self.cursor_tok_opt {
                    let ctok = self.tree.tokens[ctid as usize];
                    let cn = &self.tree.nodes[anode as usize];
                    if matches!(ctok.kind, SyntaxKind::PIPE | SyntaxKind::PIPE2)
                        && ctok.byte_start >= cn.byte_start
                        && ctok.byte_end <= cn.byte_end
                    {
                        self.tok_locals.insert(
                            ctid,
                            (
                                "|".to_owned(),
                                c_ty.clone(),
                                ctok.byte_start,
                                ctok.byte_end.saturating_sub(ctok.byte_start),
                            ),
                        );
                    }
                }
                self.expr_types.insert(anode, c_ty.clone());
                if let Some(pt) = pty_opt {
                    unify_type_pattern(pt, &c_ty, &param_set, subst);
                }
                if let (Some(out_pat), Some(cret)) = (c_out_pat, c_ret) {
                    unify_type_pattern(&out_pat, &cret, &param_set, subst);
                }
            } else {
                let exp_arg = pty_opt.map(|pt| pt.substitute_params(subst));
                // Check whether this parameter expects a callable (`F: Fn*(...) -> R` or `impl Fn(...) -> R`),
                // so function-item arguments like `apply(stats, Mutex::new)` propagate generic return types!
                let expected_callable_spec: Option<(Vec<TypeExpr>, Option<TypeExpr>)> = pty_opt
                    .and_then(|pt| {
                        if let Some(phead) = pt.head_name()
                            && let Some((ins, out)) = fn_bounds.get(phead)
                        {
                            let s_ins = ins.iter().map(|t| t.substitute_params(subst)).collect();
                            return Some((s_ins, out.clone()));
                        }
                        if pt.is_callable_sig() {
                            let s_ins =
                                pt.args.iter().map(|t| t.substitute_params(subst)).collect();
                            return Some((s_ins, pt.callable_output().cloned()));
                        }
                        None
                    });
                if let Some((c_ins, c_out_pat)) = expected_callable_spec
                    && self.tree.nodes[anode as usize].kind == SyntaxKind::PATH_EXPR
                    && let Some(cret) = self.infer_callable_arg_expr(anode, &c_ins, None)
                {
                    if let Some(pt) = pty_opt {
                        let fn_ty = TypeExpr::fn_ptr(c_ins, Some(cret.clone()));
                        unify_type_pattern(pt, &fn_ty, &param_set, subst);
                    }
                    if let Some(out_pat) = c_out_pat {
                        unify_type_pattern(&out_pat, &cret, &param_set, subst);
                    }
                } else if let Some(aty) = self.infer_expr(anode, exp_arg.as_ref())
                    && let Some(pt) = pty_opt
                {
                    // Back-propagate concrete parameter type into an untyped closure parameter
                    // (`|z| foo(z)` where `foo(x: i32)`)!
                    if let Some(ph) = aty.head_name()
                        && ph.starts_with(CLOSURE_PARAM_PLACEHOLDER_PREFIX)
                        && let Some(ref ea) = exp_arg
                        && !contains_wildcard(ea)
                        && ea.head_name() != Some("_")
                        && !(ea.path.len() == 1 && !ea.is_global && param_set.contains(&ea.path[0]))
                        && let Some(vname) = extract_simple_local_name(self.tree, self.src, anode)
                    {
                        let mut bp = FxHashMap::default();
                        bp.insert(ph.to_owned(), ea.clone());
                        self.refine_local_var(&vname, &bp);
                    }
                    // Always unify `pt` against `aty` (including closure values passed to
                    // unconstrained generic params like `scan(..., closure, ...)` -> binds `B`!).
                    let unref_a = unref_ty(&aty);
                    if unref_a.head_name() == Some("Vec")
                        && let Some(ehead) = unref_a.args.first().and_then(TypeExpr::head_name)
                        && (ehead == VEC_MACRO_ELEM_PLACEHOLDER
                            || self
                                .expr_unresolved_params
                                .get(&anode)
                                .is_some_and(|u| u.iter().any(|p| p == ehead))
                            || extract_simple_local_name(self.tree, self.src, anode)
                                .and_then(|vn| {
                                    self.lookup_var(&vn)
                                        .map(|e| e.unresolved_params.iter().any(|p| p == ehead))
                                })
                                .unwrap_or(false))
                    {
                        let param_k = (pt.path.len() == 1
                            && !pt.is_global
                            && param_set.contains(&pt.path[0]))
                        .then(|| pt.path[0].clone());
                        vec_placeholder_args.push((anode, param_k, ehead.to_owned()));
                    }
                    unify_type_pattern(pt, &aty, &param_set, subst);
                    if aty.is_closure()
                        && let Some(cret) = aty.callable_output()
                    {
                        if let Some(phead) = pt.head_name()
                            && let Some((_, Some(out_pat))) = fn_bounds.get(phead)
                        {
                            unify_type_pattern(out_pat, cret, &param_set, subst);
                        } else if pt.is_callable_sig()
                            && let Some(out_pat) = pt.callable_output()
                        {
                            unify_type_pattern(out_pat, cret, &param_set, subst);
                        }
                    }
                }
            }
        }

        // Also unify return type against `expected` if any generic param is still unresolved!
        if let (Some(ret_pat), Some(exp)) = (
            fsig.ret_ty.as_ref(),
            expected.filter(|e| {
                e.head_name() == Some(UNWRAP_EXPECTED_SENTINEL) || !is_expected_sentinel(e)
            }),
        ) {
            let mut eff_ret_pat = if let Some(self_t) = subst.get("Self") {
                ret_pat.substitute_self(self_t)
            } else {
                ret_pat.clone()
            };
            // Support `__RsymUnwrapExpected<V>` propagated through `.unwrap()` / `.expect()` / `?`!
            let eff_exp = if exp.head_name() == Some(UNWRAP_EXPECTED_SENTINEL)
                && let Some(inner_exp) = exp.args.first()
            {
                if !matches!(eff_ret_pat.head_name(), Some("Result" | "Option"))
                    && !eff_ret_pat.path.is_empty()
                {
                    let expanded = if let Some((oc, om)) = eff_ret_pat.origin {
                        self.session
                            .expand_type_alias_in_origin(oc, om, &[], eff_ret_pat.clone())
                    } else {
                        self.session.expand_type_alias_in_scope(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            eff_ret_pat.clone(),
                        )
                    };
                    if matches!(expanded.head_name(), Some("Result" | "Option")) {
                        eff_ret_pat = expanded;
                    }
                }
                if eff_ret_pat.head_name() == Some("Result") {
                    let mut r = TypeExpr::simple("Result");
                    r.args = vec![inner_exp.clone(), TypeExpr::simple("_")];
                    r
                } else if eff_ret_pat.head_name() == Some("Option") {
                    let mut o = TypeExpr::simple("Option");
                    o.args = vec![inner_exp.clone()];
                    o
                } else {
                    inner_exp.clone()
                }
            } else if eff_ret_pat.head_name() != exp.head_name()
                && !exp.path.is_empty()
                && exp.head_name() != Some("_")
            {
                self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    exp.clone(),
                )
            } else {
                exp.clone()
            };
            let mut tmp_subst = subst.clone();
            if unify_type_pattern(&eff_ret_pat, &eff_exp, &param_set, &mut tmp_subst) {
                for (k, v) in tmp_subst {
                    if !contains_wildcard(&v)
                        && !is_expected_sentinel(&v)
                        && !(v.path.len() == 1 && !v.is_global && param_set.contains(&v.path[0]))
                    {
                        subst.entry(k).or_insert(v);
                    }
                }
            }
        }

        // Trait-guided refinement for empty `vec![]` (`Vec<__RsymVecElem>`) or `Vec::new()`
        // (`Vec<T>` with unresolved `T`) passed to a generic parameter with a trait bound
        // (e.g. `fn build<W: io::Write>(&self, wtr: W) -> JSON<W>`, `BufWriter::new(Vec::new())`):
        // when the world index has concrete `impl Trait for Vec<ConcreteElem>` (like `impl Write
        // for Vec<u8>`) agreeing on a single element type and no blanket `impl<T> Trait for Vec<T>`,
        // refine BOTH `subst[k]` AND `self.expr_types[anode]` to `Vec<u8>` immediately!
        let has_vec_placeholder = !vec_placeholder_args.is_empty()
            || subst
                .values()
                .any(|v| type_expr_mentions_param(v, VEC_MACRO_ELEM_PLACEHOLDER));
        if has_vec_placeholder {
            let mut refined_entries: Vec<(String, String, TypeExpr)> = Vec::new();
            let vec_fp = rsym_store::hash64_str("Vec");
            let world = self.session.resolver.world();
            for (k, v) in subst.iter() {
                let unref_v = unref_ty(v);
                if unref_v.head_name() != Some("Vec") {
                    continue;
                }
                let Some(elem_ph) = unref_v.args.first().and_then(TypeExpr::head_name) else {
                    continue;
                };
                let is_placeholder = elem_ph == VEC_MACRO_ELEM_PLACEHOLDER
                    || vec_placeholder_args
                        .iter()
                        .any(|(_, pk, ph)| pk.as_deref() == Some(k.as_str()) && ph == elem_ph);
                if !is_placeholder {
                    continue;
                }
                let parent_generics_opt: Option<crate::sig::ParsedGenerics> = assoc_ctx
                    .and_then(|(pdef, _, _)| pdef)
                    .and_then(|pid| self.session.resolver.def_info(pid, self.session.overlay))
                    .and_then(|pinfo| match pinfo.kind {
                        DefKind::Impl => {
                            Some(crate::sig::parse_full_impl(&pinfo.signature).generics)
                        }
                        DefKind::Trait => {
                            Some(crate::sig::parse_trait_header(&pinfo.signature).generics)
                        }
                        _ => None,
                    });
                let bounds_for_k: Vec<&str> = fsig
                    .generics
                    .type_params
                    .iter()
                    .filter(|gp| gp.name == *k)
                    .flat_map(|gp| gp.bounds.iter().filter_map(|b| b.head_name()))
                    .chain(
                        fsig.generics
                            .where_preds
                            .iter()
                            .filter(|wp| {
                                wp.bounded_ty.path.len() == 1 && wp.bounded_ty.path[0] == *k
                            })
                            .flat_map(|wp| wp.bounds.iter().filter_map(|b| b.head_name())),
                    )
                    .chain(
                        parent_generics_opt
                            .iter()
                            .flat_map(|pg| pg.type_params.iter())
                            .filter(|gp| gp.name == *k)
                            .flat_map(|gp| gp.bounds.iter().filter_map(|b| b.head_name())),
                    )
                    .chain(
                        parent_generics_opt
                            .iter()
                            .flat_map(|pg| pg.where_preds.iter())
                            .filter(|wp| {
                                wp.bounded_ty.path.len() == 1 && wp.bounded_ty.path[0] == *k
                            })
                            .flat_map(|wp| wp.bounds.iter().filter_map(|b| b.head_name())),
                    )
                    .collect();
                let mut found_elem: Option<TypeExpr> = None;
                let mut ambiguous = false;
                for bname in bounds_for_k {
                    if matches!(
                        bname,
                        "Sized"
                            | "Send"
                            | "Sync"
                            | "Unpin"
                            | "Clone"
                            | "Debug"
                            | "Default"
                            | "PartialEq"
                            | "Eq"
                            | "IntoIterator"
                    ) {
                        continue;
                    }
                    let tkey = rsym_store::hash64_str(bname);
                    let mut trait_elem: Option<TypeExpr> = None;
                    let mut trait_generic_or_ambig = false;
                    for gi in world.impls_for_trait(tkey) {
                        if gi.self_ty_fp != vec_fp {
                            continue;
                        }
                        let icid = gi.crate_idx();
                        if !world.is_cfg_active(icid, gi.cfg_id()) {
                            continue;
                        }
                        if icid != self.crate_id && !world.crate_reaches(icid, self.crate_id) {
                            continue;
                        }
                        let impl_gid = GlobalDefId {
                            crate_id: icid,
                            local_def: gi.local_def_id(),
                        };
                        let Some(info) = self
                            .session
                            .resolver
                            .def_info(impl_gid, self.session.overlay)
                        else {
                            continue;
                        };
                        let parsed = parse_full_impl(&info.signature);
                        let Some(st) = parsed.self_ty else {
                            continue;
                        };
                        let Some(elem) = st.args.first() else {
                            continue;
                        };
                        if elem.path.len() == 1
                            && !elem.is_global
                            && parsed
                                .generics
                                .type_params
                                .iter()
                                .any(|gp| gp.name == elem.path[0])
                        {
                            trait_generic_or_ambig = true;
                            break;
                        }
                        if contains_wildcard(elem) {
                            trait_generic_or_ambig = true;
                            break;
                        }
                        if let Some(ref prev) = trait_elem {
                            if prev != elem {
                                trait_generic_or_ambig = true;
                                break;
                            }
                        } else {
                            trait_elem = Some(elem.clone());
                        }
                    }
                    if !trait_generic_or_ambig && let Some(te) = trait_elem {
                        if let Some(ref prev) = found_elem {
                            if prev != &te {
                                ambiguous = true;
                                break;
                            }
                        } else {
                            found_elem = Some(te);
                        }
                    }
                }
                if !ambiguous && let Some(elem_ty) = found_elem {
                    let mut ph_map = FxHashMap::default();
                    ph_map.insert(elem_ph.to_owned(), elem_ty);
                    refined_entries.push((
                        k.clone(),
                        elem_ph.to_owned(),
                        v.substitute_params(&ph_map),
                    ));
                }
            }
            for (k, ph, nv) in refined_entries {
                for &(anode, ref pk, ref aph) in &vec_placeholder_args {
                    if pk.as_deref() == Some(k.as_str()) && aph == &ph {
                        let refined_arg = if let Some(prev) = self.expr_types.get(&anode) {
                            let mut ph_map = FxHashMap::default();
                            if let Some(elem) = unref_ty(&nv).args.first() {
                                ph_map.insert(ph.clone(), elem.clone());
                            }
                            prev.substitute_params(&ph_map)
                        } else {
                            nv.clone()
                        };
                        self.update_vec_arg_expr_type(anode, &ph, refined_arg);
                    }
                }
                subst.insert(k, nv);
            }
            // Also propagate any concrete parameter unification back into tracked `vec![]` /
            // `Vec::new()` argument nodes (e.g. `foo(vec![], x)` where `x` bound `T`).
            for (i, &anode) in arg_nodes.iter().enumerate() {
                let Some((_, _, ph)) = vec_placeholder_args.iter().find(|(n, _, _)| *n == anode)
                else {
                    continue;
                };
                let Some((_, raw_pt)) = fsig.params.get(i) else {
                    continue;
                };
                let sub_pt = if let Some(self_t) = subst.get("Self") {
                    raw_pt.substitute_self(self_t).substitute_params(subst)
                } else {
                    raw_pt.substitute_params(subst)
                };
                let unref_pt = unref_ty(&sub_pt);
                if unref_pt.head_name() == Some("Vec")
                    && let Some(elem) = unref_pt.args.first()
                    && !contains_wildcard(elem)
                    && elem.head_name() != Some(ph.as_str())
                    && elem.head_name() != Some(VEC_MACRO_ELEM_PLACEHOLDER)
                {
                    let mut ph_map = FxHashMap::default();
                    ph_map.insert(ph.clone(), elem.clone());
                    if let Some(prev) = self.expr_types.get(&anode).cloned() {
                        let refined = prev.substitute_params(&ph_map);
                        self.update_vec_arg_expr_type(anode, ph, refined);
                    }
                }
            }
        }

        // Capture-avoiding substitution: if an uninstantiated callee generic parameter `P`
        // shares the same identifier as an enclosing caller generic parameter in `self.param_env`
        // (e.g. `proto::Conn::<I, B, T>::new(io)` called inside `handshake<T, B>(io: T)`), bind
        // `P -> _` in a temporary map so the callee's uninferred `B`/`T` never capture the
        // caller's unrelated `B`/`T`!
        let mut eff_subst_owned: Option<FxHashMap<String, TypeExpr>> = None;
        for p in &param_set {
            if !subst.contains_key(p) && self.param_env.is_type_param(p) {
                eff_subst_owned
                    .get_or_insert_with(|| subst.clone())
                    .insert(p.clone(), TypeExpr::simple("_"));
            }
        }
        let apply_subst = eff_subst_owned.as_ref().unwrap_or(subst);

        // Substitute `Self` last if `Self` itself contains substituted params (e.g. `MyStruct<T>` -> `MyStruct<User>`).
        if let Some(self_t) = subst.get("Self").cloned() {
            let concrete_self = self_t.substitute_params(apply_subst);
            subst.insert("Self".to_owned(), concrete_self.clone());
            if let Some(ref mut es) = eff_subst_owned {
                es.insert("Self".to_owned(), concrete_self);
            }
        }
        let apply_subst = eff_subst_owned.as_ref().unwrap_or(subst);

        // Void `fn foo()` -> `()`, void `async fn yield_now()` -> `impl Future<Output = ()>`!
        let mut ret = match fsig.ret_ty.as_ref() {
            Some(rt) => rt.substitute_params(apply_subst),
            None => TypeExpr::simple("()"),
        };
        if let Some(self_t) = apply_subst.get("Self") {
            ret = ret.substitute_self(self_t);
        }
        if fsig.is_async {
            Some(wrap_impl_future(ret))
        } else {
            Some(ret)
        }
    }

    /// Instantiate a parsed function signature directly against already-inferred `param_tys`
    /// (used when a function item such as `Mutex::new`, `String::from`, or `parse_item` is passed
    /// as a higher-order callback argument to `Option::map`, `Iterator::map`, `Result::and_then`, etc.).
    pub(super) fn substitute_fn_sig_with_param_types(
        &self,
        fsig: &ParsedFnSig,
        extra_param_names: &[String],
        subst: &mut FxHashMap<String, TypeExpr>,
        turbo_args: &[TypeExpr],
        param_tys: &[TypeExpr],
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let mut param_set: FxHashSet<String> = FxHashSet::default();
        for n in extra_param_names {
            param_set.insert(n.clone());
        }
        for gp in &fsig.generics.type_params {
            param_set.insert(gp.name.clone());
        }
        for (gp, ta) in fsig.generics.type_params.iter().zip(turbo_args.iter()) {
            subst.insert(gp.name.clone(), ta.clone());
        }
        for (i, aty) in param_tys.iter().enumerate() {
            if let Some((_, pt)) = fsig.params.get(i) {
                unify_type_pattern(pt, aty, &param_set, subst);
            }
        }
        if let (Some(ret_pat), Some(exp)) = (fsig.ret_ty.as_ref(), expected) {
            let mut tmp_subst = subst.clone();
            if unify_type_pattern(ret_pat, exp, &param_set, &mut tmp_subst) {
                for (k, v) in tmp_subst {
                    if !contains_wildcard(&v) {
                        subst.entry(k).or_insert(v);
                    }
                }
            }
        }
        if let Some(self_t) = subst.get("Self").cloned() {
            let concrete_self = self_t.substitute_params(subst);
            subst.insert("Self".to_owned(), concrete_self);
        }
        let mut ret = match fsig.ret_ty.as_ref() {
            Some(rt) => rt.substitute_params(subst),
            None => TypeExpr::simple("()"),
        };
        if let Some(self_t) = subst.get("Self") {
            ret = ret.substitute_self(self_t);
        }
        if fsig.is_async {
            Some(wrap_impl_future(ret))
        } else {
            Some(ret)
        }
    }

    /// Infer the output type of a callable argument (`|x| ...`, `Mutex::new`, `Some`, `parse_fn`,
    /// or a local closure/fn-ptr variable) given concrete input argument types `param_tys`.
    pub(super) fn infer_callable_arg_expr(
        &mut self,
        arg_node: u32,
        param_tys: &[TypeExpr],
        expected_ret: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let kind = self.tree.nodes[arg_node as usize].kind;
        if kind == SyntaxKind::CLOSURE_EXPR {
            return self.infer_closure_expr(arg_node, Some(param_tys), expected_ret);
        }
        if kind != SyntaxKind::PATH_EXPR {
            let ty = self.infer_expr(arg_node, None)?;
            if ty.is_closure() || ty.is_callable_sig() {
                return ty.callable_output().cloned();
            }
            return Some(ty);
        }

        let raw_callee = self.tree.node_text(self.src, arg_node).trim();
        let ret = self.infer_callable_path_arg_inner(arg_node, raw_callee, param_tys, expected_ret);
        if let Some(ref r) = ret {
            self.expr_types.insert(
                arg_node,
                TypeExpr::fn_ptr(param_tys.to_vec(), Some(r.clone())),
            );
        }
        ret
    }

    pub(super) fn infer_callable_path_arg_inner(
        &mut self,
        arg_node: u32,
        raw_callee: &str,
        param_tys: &[TypeExpr],
        expected_ret: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        match raw_callee {
            "Some" => {
                let inner = param_tys
                    .first()
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![inner];
                return Some(opt);
            }
            "Ok" => {
                let ok_ty = param_tys
                    .first()
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let err_ty = expected_ret
                    .filter(|e| e.head_name() == Some("Result"))
                    .and_then(|e| e.args.get(1))
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut res = TypeExpr::simple("Result");
                res.args = vec![ok_ty, err_ty];
                return Some(res);
            }
            "Err" => {
                let ok_ty = expected_ret
                    .filter(|e| e.head_name() == Some("Result"))
                    .and_then(|e| e.args.first())
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let err_ty = param_tys
                    .first()
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut res = TypeExpr::simple("Result");
                res.args = vec![ok_ty, err_ty];
                return Some(res);
            }
            _ => {}
        }

        // Single-segment local closure/fn-ptr variable or nested local `fn`?
        if let Some(p) = self.tree.find_child(arg_node, SyntaxKind::PATH)
            && self.tree.find_child(p, SyntaxKind::PATH).is_none()
            && let Some(seg) = self.tree.find_child(p, SyntaxKind::PATH_SEGMENT)
            && let Some(tid) = self.tree.first_ident_tok(seg)
        {
            let name = self.tree.tok_text(self.src, tid).to_owned();
            if let Some(entry) = self.lookup_var(&name).cloned() {
                self.tok_locals.insert(
                    tid,
                    (name, entry.ty.clone(), entry.decl_start, entry.decl_len),
                );
                if let Some(out) = entry.ty.callable_output() {
                    return Some(if entry.ty.is_async_closure() {
                        wrap_impl_future(out.clone())
                    } else {
                        out.clone()
                    });
                }
                if entry.ty.path.len() == 1
                    && let Some(bounds) = self.param_env.bounds_by_param.get(&entry.ty.path[0])
                    && let Some(out) = bounds.iter().find_map(|b| b.fn_output.clone())
                {
                    return Some(out);
                }
                return None;
            }
            if let Some(fsig) = self.lookup_local_fn(&name) {
                let mut call_subst = FxHashMap::default();
                if let Some(ref st) = self.param_env.self_ty {
                    call_subst.insert("Self".to_owned(), st.clone());
                }
                return self.substitute_fn_sig_with_param_types(
                    &fsig,
                    &[],
                    &mut call_subst,
                    &[],
                    param_tys,
                    expected_ret,
                );
            }
        }

        // Associated function (`Mutex::new`, `String::from`), free function, or tuple constructor.
        let crate_ed =
            rsym_parser::Edition::from_number(self.session.resolver.crate_edition(self.crate_id));
        let crate::sig::ParsedCalleePath {
            segs: seg_owned,
            is_global,
            qual_type_args,
            fn_turbo_args: turbo_args,
        } = crate::sig::parse_callee_path_with_edition(raw_callee, crate_ed)?;
        let segs: Vec<&str> = seg_owned.iter().map(String::as_str).collect();
        let defs = self.session.resolve_path_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &segs,
            is_global,
        );
        let (qual_self_ty, callee_def_opt) =
            self.build_qual_self_ty_and_callee(&segs, is_global, &qual_type_args, defs);
        let Some(callee_def) = callee_def_opt else {
            if segs.len() >= 2 {
                return self.try_infer_builtin_assoc_call(
                    &segs,
                    is_global,
                    &turbo_args,
                    param_tys,
                    expected_ret,
                );
            }
            return None;
        };
        let info = self
            .session
            .resolver
            .def_info(callee_def, self.session.overlay)?;
        match info.kind {
            DefKind::Struct => {
                let (pg, tuple_fields) = parse_adt_generics_and_tuple_fields(&info.signature);
                let param_set: FxHashSet<String> =
                    pg.type_params.iter().map(|p| p.name.clone()).collect();
                let mut subst = FxHashMap::default();
                for (gp, ta) in pg.type_params.iter().zip(turbo_args.iter()) {
                    subst.insert(gp.name.clone(), ta.clone());
                }
                for (i, aty) in param_tys.iter().enumerate() {
                    if let Some(fty) = tuple_fields.get(i) {
                        unify_type_pattern(fty, aty, &param_set, &mut subst);
                    }
                }
                let mut out = TypeExpr::simple(info.name);
                out.args = pg
                    .type_params
                    .iter()
                    .map(|p| {
                        subst
                            .get(&p.name)
                            .cloned()
                            .unwrap_or_else(|| TypeExpr::simple(&p.name))
                    })
                    .collect();
                Some(out)
            }
            DefKind::Variant => {
                let tuple_fields = extract_tuple_fields_from_sig(&info.signature);
                let mut parent_name = String::new();
                let mut param_names = Vec::new();
                let mut param_set = FxHashSet::default();
                if let Some(pid) = info.parent_def
                    && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
                {
                    parent_name = pinfo.name;
                    let (pg, _) = parse_adt_generics_and_tuple_fields(&pinfo.signature);
                    for gp in pg.type_params {
                        param_set.insert(gp.name.clone());
                        param_names.push(gp.name);
                    }
                }
                let mut subst = FxHashMap::default();
                for (i, aty) in param_tys.iter().enumerate() {
                    if let Some(fty) = tuple_fields.get(i) {
                        unify_type_pattern(fty, aty, &param_set, &mut subst);
                    }
                }
                if parent_name.is_empty() {
                    return None;
                }
                let mut out = TypeExpr::simple(parent_name);
                out.args = param_names
                    .iter()
                    .map(|p| subst.get(p).cloned().unwrap_or_else(|| TypeExpr::simple(p)))
                    .collect();
                Some(out)
            }
            DefKind::Fn => {
                let mut init_subst = FxHashMap::default();
                let mut extra_param_names = Vec::new();
                let mut impl_parent: Option<GlobalDefId> = None;
                let mut impl_self_ty: Option<TypeExpr> = None;
                let mut parent_trait_gid: Option<GlobalDefId> = None;
                if let Some(pid) = info.parent_def
                    && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
                {
                    if pinfo.kind == DefKind::Impl {
                        impl_parent = Some(pid);
                        let fimpl = parse_full_impl(&pinfo.signature);
                        for gp in &fimpl.generics.type_params {
                            extra_param_names.push(gp.name.clone());
                        }
                        if let Some(ref st) = fimpl.self_ty {
                            impl_self_ty = Some(st.clone());
                            let mut stamped_st = st.clone();
                            if callee_def.crate_id != self.crate_id
                                || info.owner_mod != self.from_mod
                            {
                                let impl_owner = pinfo.owner_mod;
                                let is_impl_tp =
                                    |name: &str| extra_param_names.iter().any(|p| p == name);
                                stamped_st.stamp_origin_with(
                                    callee_def.crate_id,
                                    impl_owner,
                                    &is_impl_tp,
                                );
                            }
                            init_subst.insert("Self".to_owned(), stamped_st.clone());
                            if let Some(ref qst) = qual_self_ty {
                                self.prebind_qual_self_ty_args(
                                    st,
                                    &stamped_st,
                                    qst,
                                    &extra_param_names,
                                    &mut init_subst,
                                );
                            }
                        }
                    } else if pinfo.kind == DefKind::Trait {
                        parent_trait_gid = Some(pid);
                        if let Some(qst) = qual_self_ty
                            && qst.head_name().map(strip_raw_ident)
                                != Some(strip_raw_ident(&pinfo.name))
                        {
                            init_subst.insert("Self".to_owned(), qst);
                        }
                    }
                } else if let Some(qst) = qual_self_ty {
                    init_subst.insert("Self".to_owned(), qst);
                }
                let filtered_sig = if info.signature.contains("cfg") {
                    let eval = |e: &str| {
                        self.session
                            .resolver
                            .is_overlay_cfg_active(callee_def.crate_id, e)
                    };
                    crate::completion::filter_active_fn_sig_params(&info.signature, &eval)
                } else {
                    None
                };
                let mut fsig = parse_fn_sig(filtered_sig.as_deref().unwrap_or(&info.signature));
                if (callee_def.crate_id != self.crate_id || info.owner_mod != self.from_mod)
                    && let Some(ref mut rty) = fsig.ret_ty
                {
                    rty.stamp_origin_with(callee_def.crate_id, info.owner_mod, &|name| {
                        extra_param_names.iter().any(|p| p == name)
                            || fsig.generics.type_params.iter().any(|gp| gp.name == name)
                    });
                }
                // UFCS method passed as a callable (`.filter_map(Result::ok)`, `.map_while(Result::ok)`,
                // `.map(Option::as_deref)`, `.map(Clone::clone)`, `.map(ToOwned::to_owned)`, `.map(str::trim)`):
                // Shorthand `self`/`&self`/`&mut self` receivers are excluded from `fsig.params`, so
                // `param_tys[0]` binds `Self` and impl type parameters while `&param_tys[1..]` bind
                // explicit parameters. Explicit typed receivers (`self: Pin<&mut Self>`) are ALREADY
                // present at `fsig.params[0]`, so pass `param_tys` intact.
                let effective_param_tys: &[TypeExpr] = if info.has_self_param
                    && fsig.receiver_kind != crate::sig::ReceiverKind::Explicit
                    && !param_tys.is_empty()
                {
                    let self_arg = &param_tys[0];
                    let unref_self = unref_ty(self_arg);
                    if let Some(ref ist) = impl_self_ty {
                        let pset: FxHashSet<String> = extra_param_names.iter().cloned().collect();
                        let ist_unref = unref_ty(ist);
                        let mut matched_self = false;
                        if unify_type_pattern(&ist_unref, &unref_self, &pset, &mut init_subst) {
                            matched_self = true;
                        }
                        if !matched_self || pset.iter().any(|p| !init_subst.contains_key(p)) {
                            let ladder = self.session.deref_chain(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                &self.param_env,
                                self_arg,
                            );
                            for step in &ladder {
                                let su = unref_ty(step);
                                if unify_type_pattern(&ist_unref, &su, &pset, &mut init_subst) {
                                    matched_self = true;
                                    break;
                                }
                            }
                        }
                        if matched_self && !contains_wildcard(&unref_self) {
                            let subst_ist = ist.substitute_params(&init_subst);
                            if !contains_wildcard(&subst_ist) {
                                init_subst.insert("Self".to_owned(), subst_ist);
                            }
                        }
                    } else if parent_trait_gid.is_some() && !init_subst.contains_key("Self") {
                        let trait_self = match fsig.receiver_kind {
                            crate::sig::ReceiverKind::SharedRef
                            | crate::sig::ReceiverKind::MutRef
                                if self_arg.is_ref =>
                            {
                                self_arg.peel_one_wrapper()
                            }
                            crate::sig::ReceiverKind::Value => self_arg.clone(),
                            _ => unref_self,
                        };
                        init_subst.insert("Self".to_owned(), trait_self);
                    }
                    &param_tys[1..]
                } else {
                    if parent_trait_gid.is_some()
                        && !init_subst.contains_key("Self")
                        && let Some(exp) = expected_ret
                        && !contains_wildcard(exp)
                        && fsig.ret_ty.as_ref().and_then(TypeExpr::head_name) == Some("Self")
                    {
                        init_subst.insert("Self".to_owned(), exp.clone());
                    }
                    param_tys
                };
                let ret = self.substitute_fn_sig_with_param_types(
                    &fsig,
                    &extra_param_names,
                    &mut init_subst,
                    &turbo_args,
                    effective_param_tys,
                    expected_ret,
                )?;
                let self_for_norm = init_subst.get("Self").cloned();
                Some(self.normalize_assoc_projections(
                    &ret,
                    impl_parent,
                    parent_trait_gid,
                    self_for_norm.as_ref(),
                    &init_subst,
                    0,
                ))
            }
            _ => {
                if segs.len() >= 2 {
                    self.try_infer_builtin_assoc_call(
                        &segs,
                        is_global,
                        &turbo_args,
                        param_tys,
                        expected_ret,
                    )
                } else {
                    None
                }
            }
        }
    }

    pub(super) fn infer_closure_sig(
        &mut self,
        nid: u32,
        expected_params: Option<&[TypeExpr]>,
        expected_ret: Option<&TypeExpr>,
    ) -> (bool, Vec<TypeExpr>, Option<TypeExpr>) {
        let is_async = self.tree.nodes[nid as usize].children.iter().any(|c| {
            matches!(*c, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::ASYNC_KW)
        });
        self.push_scope();
        let mut param_tys: Vec<TypeExpr> = Vec::new();
        let mut placeholder_bindings: Vec<(usize, String, String)> = Vec::new();
        if let Some(pl) = self.tree.find_child(nid, SyntaxKind::PARAM_LIST) {
            let mut param_idx = 0usize;
            for param in self.tree.child_nodes(pl) {
                if self.tree.nodes[param as usize].kind != SyntaxKind::PARAM {
                    continue;
                }
                let mut pat_node = None;
                let mut ty_node = None;
                let mut seen_colon = false;
                for &ch in &self.tree.nodes[param as usize].children {
                    match ch {
                        Child::Tok(tid)
                            if self.tree.tokens[tid as usize].kind == SyntaxKind::COLON =>
                        {
                            seen_colon = true;
                        }
                        Child::Node(cid) => {
                            let ck = self.tree.nodes[cid as usize].kind;
                            if ck == SyntaxKind::ATTR {
                                continue;
                            }
                            if !seen_colon && pat_node.is_none() {
                                pat_node = Some(cid);
                            } else if seen_colon && ty_node.is_none() {
                                ty_node = Some(cid);
                            }
                        }
                        _ => {}
                    }
                }
                let explicit = ty_node
                    .and_then(|tn| parse_type_expr(self.tree.node_text(self.src, tn)))
                    .map(|t| {
                        if let Some(ref st) = self.param_env.self_ty {
                            t.substitute_self(st)
                        } else {
                            t
                        }
                    });
                let pty = explicit
                    .clone()
                    .or_else(|| expected_params.and_then(|eps| eps.get(param_idx).cloned()));
                if let Some(ref t) = pty {
                    param_tys.push(t.clone());
                    if let Some(pn) = pat_node {
                        self.bind_pattern(pn, t, explicit.is_none());
                    }
                } else {
                    let ph_name = format!("{CLOSURE_PARAM_PLACEHOLDER_PREFIX}{param_idx}");
                    if let Some(pn) = pat_node
                        && self.tree.nodes[pn as usize].kind == SyntaxKind::IDENT_PAT
                        && let Some(nnode) = self.tree.find_child(pn, SyntaxKind::NAME)
                        && let Some(tid) = self.tree.first_ident_tok(nnode)
                    {
                        let vname = self.tree.tok_text(self.src, tid).to_owned();
                        if !vname.is_empty() && vname != "_" {
                            self.bind_pattern_with_unresolved(
                                pn,
                                &TypeExpr::simple(&ph_name),
                                false,
                                std::slice::from_ref(&ph_name),
                                None,
                                false,
                            );
                            placeholder_bindings.push((param_idx, vname, ph_name));
                        }
                    }
                    param_tys.push(TypeExpr::simple("_"));
                }
                param_idx += 1;
            }
        }
        let explicit_ret = self
            .tree
            .find_child(nid, SyntaxKind::RET_TYPE)
            .and_then(|rn| {
                let txt = self.tree.node_text(self.src, rn).trim();
                parse_type_expr(txt.strip_prefix("->").unwrap_or(txt).trim())
            });
        let eff_expected_ret = explicit_ret.as_ref().or(expected_ret);
        let body = self.tree.child_nodes(nid).rev().find(|&c| {
            !matches!(
                self.tree.nodes[c as usize].kind,
                SyntaxKind::PARAM_LIST | SyntaxKind::RET_TYPE | SyntaxKind::ATTR
            )
        });
        let skip_closure_body = explicit_ret.as_ref().is_some_and(|r| !contains_wildcard(r))
            && placeholder_bindings.is_empty()
            && self.node_ends_before_active_range(nid)
            && !self.node_mentions_unresolved_local(nid, false);
        let prev_ret_slot = self.closure_return_ty.replace(None);
        let prev_fn_ret = std::mem::replace(&mut self.fn_expected_ret, eff_expected_ret.cloned());
        let prev_lb = self.loop_break_ty.take();
        let prev_le = self.loop_expected_ty.take();
        let body_ret = if skip_closure_body {
            None
        } else {
            body.and_then(|b| self.infer_expr(b, eff_expected_ret))
        };
        let captured_ret = std::mem::replace(&mut self.closure_return_ty, prev_ret_slot).flatten();
        self.fn_expected_ret = prev_fn_ret;
        self.loop_break_ty = prev_lb;
        self.loop_expected_ty = prev_le;
        // Read back any untyped closure parameter refined from its body usage (e.g. `|z| x + z` -> `i32`).
        let mut unrefined_phs: Vec<String> = Vec::new();
        for (pidx, vname, ph_name) in &placeholder_bindings {
            if let Some(entry) = self.scopes.last().and_then(|s| s.get(vname)) {
                let is_still_ph = entry.ty.head_name() == Some(ph_name.as_str());
                if !is_still_ph && !contains_wildcard(&entry.ty) {
                    if let Some(slot) = param_tys.get_mut(*pidx) {
                        *slot = entry.ty.clone();
                    }
                } else {
                    unrefined_phs.push(ph_name.clone());
                    // Strip unrefined internal placeholder from `tok_locals` / `decl_unresolved_params`
                    // so `rsym stats` & Hover never see `__RsymClosureParam0`!
                    let ds = entry.decl_start;
                    let dl = entry.decl_len;
                    self.tok_locals.retain(|_, (_, t, tds, tdl)| {
                        !(*tds == ds && *tdl == dl && t.head_name() == Some(ph_name.as_str()))
                    });
                }
            }
        }
        // Purge ANY leaked unrefined `__RsymClosureParam*` from `expr_types`, `method_hits`, and
        // `field_hits` inside this closure's byte span so `rsym stats` classifies untyped closure
        // params honestly as `closure_param_untyped` instead of `external_type_unresolved`!
        if !unrefined_phs.is_empty() {
            let cn = &self.tree.nodes[nid as usize];
            let (cstart, cend) = (cn.byte_start, cn.byte_end);
            let mentions_unrefined = |ty: &TypeExpr| -> bool {
                unrefined_phs
                    .iter()
                    .any(|ph| type_expr_mentions_param(ty, ph))
            };
            self.expr_types.retain(|&enid, ety| {
                let en = &self.tree.nodes[enid as usize];
                !(en.byte_start >= cstart && en.byte_end <= cend && mentions_unrefined(ety))
            });
            self.method_hits.retain(|&mstart, (rty, _, ret)| {
                !(mstart >= cstart
                    && mstart <= cend
                    && (mentions_unrefined(rty) || ret.as_ref().is_some_and(&mentions_unrefined)))
            });
            self.field_hits.retain(|&fstart, (rty, _, fty)| {
                !(fstart >= cstart
                    && fstart <= cend
                    && (mentions_unrefined(rty) || fty.as_ref().is_some_and(&mentions_unrefined)))
            });
            self.decl_unresolved_params.retain(|_, unres| {
                unres.retain(|u| !unrefined_phs.contains(u));
                !unres.is_empty()
            });
        }
        // Also strip any leaked `__RsymClosureParam*` from `inferred_ret`.
        let sanitize_ph = |opt: Option<TypeExpr>| -> Option<TypeExpr> {
            opt.map(|t| {
                if t.head_name()
                    .is_some_and(|h| h.starts_with(CLOSURE_PARAM_PLACEHOLDER_PREFIX))
                {
                    TypeExpr::simple("_")
                } else {
                    t
                }
            })
        };
        let body_ret = sanitize_ph(body_ret);
        let captured_ret = sanitize_ph(captured_ret);
        let inferred_ret = match (body_ret, captured_ret) {
            (Some(b), Some(c))
                if b.head_name() == Some("!")
                    || (b.head_name() == Some("()") && c.head_name() != Some("()")) =>
            {
                Some(c)
            }
            (Some(b), _) => Some(b),
            (None, c) => c,
        };
        let ret = match (explicit_ret, inferred_ret) {
            (Some(exp), Some(inf)) if contains_wildcard(&exp) => {
                Some(super::helpers::fill_wildcards(&exp, &inf))
            }
            (Some(exp), _) => Some(exp),
            (None, inf) => inf,
        };
        self.pop_scope();
        (is_async, param_tys, ret)
    }

    pub(super) fn infer_closure_expr(
        &mut self,
        nid: u32,
        expected_params: Option<&[TypeExpr]>,
        expected_ret: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let (is_async, params, ret) = self.infer_closure_sig(nid, expected_params, expected_ret);
        let c_ty = if is_async {
            TypeExpr::async_closure(params, ret.clone())
        } else {
            TypeExpr::closure(params, ret.clone())
        };
        self.expr_types.insert(nid, c_ty);
        ret
    }

    pub(super) fn infer_method_call_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let arg_list = self.tree.find_child(nid, SyntaxKind::ARG_LIST);
        let ret = self.infer_method_call_expr_inner(nid, arg_list, expected);
        // Cursor-only hover on `(` or `)` of method call arg list (`hover_call_parens`).
        if let (Some(al), Some(rty), Some((ctid, _))) = (arg_list, &ret, self.cursor_tok_opt) {
            let ctok = self.tree.tokens[ctid as usize];
            if matches!(ctok.kind, SyntaxKind::L_PAREN | SyntaxKind::R_PAREN) {
                let an = &self.tree.nodes[al as usize];
                if ctok.byte_start >= an.byte_start && ctok.byte_end <= an.byte_end {
                    self.tok_locals.insert(
                        ctid,
                        (
                            ")".to_owned(),
                            rty.clone(),
                            ctok.byte_start,
                            ctok.byte_end.saturating_sub(ctok.byte_start),
                        ),
                    );
                }
            }
        }
        ret
    }

    pub(super) fn infer_method_call_expr_inner(
        &mut self,
        nid: u32,
        arg_list: Option<u32>,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let recv_node = self.tree.first_non_attr_child(nid)?;
        let nr_preview = self.tree.find_child(nid, SyntaxKind::NAME_REF);
        let preview_method_name = nr_preview
            .and_then(|nr| self.tree.first_ident_tok(nr))
            .map(|t| self.tree.tok_text(self.src, t));
        let turbo_args: Vec<TypeExpr> = self
            .tree
            .find_child(nid, SyntaxKind::GENERIC_ARG_LIST)
            .and_then(|gal| {
                parse_type_expr(&format!("_dummy{}", self.tree.node_text(self.src, gal)))
            })
            .map(|t| t.args)
            .unwrap_or_default();

        // Propagate concrete `expected` backwards through `.unwrap()` / `.expect()` /
        // `.unwrap_or*()` / `.into()` AND iterator `.collect()` chains (`.map`, `.filter_map`,
        // `.flat_map`, pass-through adapters, `collect::<Vec<_>>()`, and `.collect()?`) so
        // closure returns & method choices infer cleanly!
        let recv_expected = if preview_method_name == Some("collect") {
            let direct_exp = expected.filter(|e| !is_expected_sentinel(e));
            let unwrap_inner = expected
                .filter(|e| e.head_name() == Some(UNWRAP_EXPECTED_SENTINEL))
                .and_then(|e| e.args.first());
            let collect_target: Option<TypeExpr> =
                match (turbo_args.first(), direct_exp, unwrap_inner) {
                    (Some(t), Some(e), _) if contains_wildcard(t) => {
                        Some(super::helpers::fill_wildcards(t, e))
                    }
                    (Some(t), None, Some(inner)) if contains_wildcard(t) => {
                        let mut filled = t.clone();
                        if matches!(filled.head_name(), Some("Result" | "Option"))
                            && let Some(first_arg) = filled.args.first_mut()
                            && contains_wildcard(first_arg)
                        {
                            *first_arg = super::helpers::fill_wildcards(first_arg, inner);
                        }
                        Some(filled)
                    }
                    (Some(t), _, _) => Some(t.clone()),
                    (None, Some(e), _) => Some(e.clone()),
                    (None, None, Some(inner)) => {
                        let is_opt = self
                            .fn_expected_ret
                            .as_ref()
                            .is_some_and(|r| r.head_name() == Some("Option"));
                        if is_opt {
                            let mut o = TypeExpr::simple("Option");
                            o.args = vec![inner.clone()];
                            Some(o)
                        } else {
                            let err_ty = self
                                .fn_expected_ret
                                .as_ref()
                                .filter(|r| r.head_name() == Some("Result"))
                                .and_then(|r| r.args.get(1).cloned())
                                .unwrap_or_else(|| TypeExpr::simple("_"));
                            let mut r = TypeExpr::simple("Result");
                            r.args = vec![inner.clone(), err_ty];
                            Some(r)
                        }
                    }
                    (None, None, None) => None,
                };
            collect_target.and_then(|t| {
                let expanded = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    t,
                );
                expected_collect_item_type(&expanded).map(|item| wrap_iter_item_expected(&item))
            })
        } else if let Some(exp_item) = unwrap_iter_item_expected(expected) {
            if matches!(
                preview_method_name,
                Some(
                    "filter"
                        | "inspect"
                        | "take"
                        | "skip"
                        | "rev"
                        | "peekable"
                        | "fuse"
                        | "step_by"
                        | "cycle"
                        | "take_while"
                        | "skip_while"
                        | "by_ref"
                        | "chain"
                )
            ) {
                Some(wrap_iter_item_expected(exp_item))
            } else if matches!(preview_method_name, Some("cloned" | "copied")) && !exp_item.is_ref {
                let mut r = exp_item.clone();
                r.is_ref = true;
                Some(wrap_iter_item_expected(&r))
            } else {
                None
            }
        } else if matches!(
            preview_method_name,
            Some(
                "unwrap"
                    | "expect"
                    | "unwrap_or"
                    | "unwrap_or_else"
                    | "unwrap_or_default"
                    | "unwrap_unchecked"
            )
        ) && let Some(exp) = expected
            && !contains_wildcard(exp)
            && exp.head_name() != Some("_")
            && !is_expected_sentinel(exp)
        {
            Some(wrap_unwrap_expected(exp))
        } else if matches!(preview_method_name, Some("ok" | "map_err"))
            && let Some(exp) = expected
            && exp.head_name() != Some("_")
            && unwrap_iter_item_expected(Some(exp)).is_none()
        {
            if exp.head_name() == Some(UNWRAP_EXPECTED_SENTINEL) {
                Some(exp.clone())
            } else if preview_method_name == Some("ok")
                && exp.head_name() == Some("Option")
                && let Some(inner) = exp.args.first()
                && !contains_wildcard(inner)
            {
                Some(wrap_unwrap_expected(inner))
            } else if preview_method_name == Some("map_err")
                && exp.head_name() == Some("Result")
                && let Some(inner) = exp.args.first()
                && !contains_wildcard(inner)
            {
                Some(wrap_unwrap_expected(inner))
            } else {
                None
            }
        } else if preview_method_name == Some("into")
            && let Some(exp) = expected
            && exp.head_name() != Some("_")
            && !is_expected_sentinel(exp)
        {
            if exp.head_name() == Some("Poll") {
                exp.args.first().cloned()
            } else if exp.head_name() == Some("Result")
                && let Some(ok_t) = exp.args.first()
                && !contains_wildcard(ok_t)
            {
                let mut r = TypeExpr::simple("Result");
                r.args = vec![ok_t.clone(), TypeExpr::simple("_")];
                Some(r)
            } else {
                None
            }
        } else {
            None
        };
        let recv_ty = self.infer_expr(recv_node, recv_expected.as_ref());
        if let Some(stop_dot) = self.stop_dot_byte
            && self.tree.nodes[nid as usize].children.iter().any(|ch| {
                matches!(*ch, Child::Tok(tid)
                    if self.tree.tokens[tid as usize].kind == SyntaxKind::DOT
                        && self.tree.tokens[tid as usize].byte_start == stop_dot)
            })
        {
            return None;
        }

        let nr = nr_preview?;
        let method_tok = self.tree.first_ident_tok(nr)?;
        let method_name = self.tree.tok_text(self.src, method_tok).to_owned();
        let method_start = self.tree.tokens[method_tok as usize].byte_start;
        let method_end = method_start.saturating_add(method_name.len() as u32);
        self.infer_const_arg_literals(nid);

        let arg_nodes: Vec<u32> = arg_list
            .map(|al| self.tree.non_attr_child_nodes(al).collect())
            .unwrap_or_default();

        let Some(rty) = recv_ty else {
            for &a in &arg_nodes {
                self.infer_expr(a, None);
            }
            // Speculative name-based fallback: explicit turbofish `.collect::<RetTy>()` with an
            // unresolved upstream receiver pins a display/ranking type for hover/inlays, but is
            // tagged `InferCertainty::Speculative` so strict paths (rename / exact refs) never
            // treat downstream calls on it as verified!
            if method_name == "collect"
                && let Some(ta) = turbo_args.first()
                && ta.head_name() != Some("_")
            {
                let expanded = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    ta.clone(),
                );
                self.uncertain_norm_offsets.insert(method_start);
                self.record_expr_certainty(
                    nid,
                    super::InferCertainty::Speculative,
                    super::InferOrigin::SpeculativeFallback,
                );
                return Some(expanded);
            }
            return None;
        };

        // Multi-line method chaining inlay hint (`list.iter()\n .map(...)` -> type at end of
        // receiver line with `paddingLeft = true`). Strictly bounded to already-inferred types!
        if self.collect_inlays {
            let recv_end = self.tree.nodes[recv_node as usize].byte_end;
            if recv_end != u32::MAX
                && recv_end < method_start
                && self
                    .src
                    .get(recv_end as usize..method_start as usize)
                    .is_some_and(|gap| gap.contains('\n'))
                && self
                    .active_range
                    .is_none_or(|(min_b, max_b)| recv_end >= min_b && recv_end <= max_b)
            {
                // Annotate chained calls/exprs, plus bare path receivers (`args\n .foo()\n .bar()`)
                // when they root a multi-step method chain (skipping single-step `x\n .foo()`).
                let rk = self.tree.nodes[recv_node as usize].kind;
                let is_chain_root_path = rk == SyntaxKind::PATH_EXPR && {
                    let mut p = self.tree.nodes[nid as usize].parent;
                    let mut chained = false;
                    for _ in 0..3 {
                        if p == u32::MAX {
                            break;
                        }
                        match self.tree.nodes[p as usize].kind {
                            SyntaxKind::METHOD_CALL_EXPR => {
                                chained = true;
                                break;
                            }
                            SyntaxKind::TRY_EXPR | SyntaxKind::AWAIT_EXPR => {
                                p = self.tree.nodes[p as usize].parent;
                            }
                            _ => break,
                        }
                    }
                    chained
                };
                if is_chain_root_path
                    || matches!(
                        rk,
                        SyntaxKind::METHOD_CALL_EXPR
                            | SyntaxKind::CALL_EXPR
                            | SyntaxKind::TRY_EXPR
                            | SyntaxKind::AWAIT_EXPR
                            | SyntaxKind::FIELD_EXPR
                            | SyntaxKind::INDEX_EXPR
                    )
                {
                    let disp = self.format_type_for_inlay_ctx(&rty, None, true);
                    if !disp.is_empty() && disp != "_" && disp != "()" {
                        let target_type_head = super::infer::inlay_type_path(&rty);
                        self.inlay_hints.push(InlayHintInfo {
                            byte_offset: recv_end,
                            label: disp,
                            kind: "type",
                            padding_left: true,
                            target_def: None,
                            target_type_head,
                            target_param: None,
                        });
                    }
                }
            }
        }

        // Check if the receiver is a local variable with unresolved generic placeholders
        // (e.g. `let mut disk_list = Vec::new(); disk_list.push(cfg);` or `tx.clone().send(v)`).
        let recv_local_name =
            extract_simple_local_name(self.tree, self.src, recv_node).or_else(|| {
                let rn = &self.tree.nodes[recv_node as usize];
                if rn.kind == SyntaxKind::METHOD_CALL_EXPR
                    && let Some(nr) = self.tree.find_child(recv_node, SyntaxKind::NAME_REF)
                    && self.tree.node_text(self.src, nr).trim() == "clone"
                    && let Some(inner_recv) = self.tree.first_non_attr_child(recv_node)
                {
                    extract_simple_local_name(self.tree, self.src, inner_recv)
                } else {
                    None
                }
            });
        let recv_local_unres: Option<(String, Vec<String>)> = recv_local_name.and_then(|vname| {
            self.lookup_var(&vname)
                .filter(|e| !e.unresolved_params.is_empty())
                .map(|e| (vname, e.unresolved_params.clone()))
        });
        let recv_expr_unres: Option<Vec<String>> = if recv_local_unres.is_none() {
            self.expr_unresolved_params.get(&recv_node).cloned()
        } else {
            None
        };
        let placeholders_slice: &[String] = recv_local_unres
            .as_ref()
            .map(|(_, u)| u.as_slice())
            .or(recv_expr_unres.as_deref())
            .unwrap_or(&[]);

        // Fast path: when the caller only needs the expression's return type (not a `MethodProbeHit`
        // for F12/Hover/Refs/Calls/param-hints at `method_start`), resolve verified stdlib
        // `Option`/`Result`/`Iterator`/`Vec` combinators directly without running `probe_method`!
        let need_probe_at_site = ((self.need_method_hits
            && self
                .target_method_name
                .is_none_or(|t| t == method_name.as_str()))
            || self.collect_param_hints)
            && self
                .active_range
                .is_none_or(|(min_b, max_b)| method_end >= min_b && method_start <= max_b);
        if !need_probe_at_site
            && placeholders_slice.is_empty()
            && self.can_fast_infer_std_combinator(&rty, &method_name)
            && let Some(chain_ret) = self.try_infer_std_combinator_method(
                &rty,
                &method_name,
                &turbo_args,
                &arg_nodes,
                expected,
            )
        {
            return Some(chain_ret);
        }

        // Run strict Rust Autoderef + Inherent vs Trait-in-Scope Method Probe (memoized per function,
        // preserving solver certainty so warm cache hits NEVER drop `InferCertainty::Uncertain`)!
        if self.is_canceled() || self.probe_budget_exhausted() {
            return None;
        }
        let recv_cert = self.expr_certainty_of(recv_node);
        let prev_probe_unc = self.session.had_uncertain_norm();
        self.session.set_uncertain_norm(false);
        self.method_probe_count += 1;
        let (mut probe_hit, probe_cert) = if !self.collect_inlays
            && method_name == "next"
            && let Some(hit) = self.try_resolve_vec_into_iter_next(recv_node, &rty)
        {
            (Some(hit), super::InferCertainty::Verified)
        } else if !placeholders_slice.is_empty() {
            let scope = super::ModScope {
                crate_id: self.crate_id,
                from_mod: self.from_mod,
                inline_path: &self.inline_path,
                enclosing_item: self.enclosing_item,
            };
            let hit = self.session.probe_method_with_placeholders(
                scope,
                &self.param_env,
                &rty,
                &method_name,
                self.in_scope_traits,
                placeholders_slice,
            );
            let pcert = if self.session.had_uncertain_norm() {
                super::InferCertainty::Uncertain
            } else {
                super::InferCertainty::Verified
            };
            (hit, pcert)
        } else {
            let probe_key = (rty.cache_key(), method_name.clone());
            if let Some(cached) = self.method_probe_cache.get(&probe_key) {
                (cached.hit.clone(), cached.certainty)
            } else {
                let scope = super::ModScope {
                    crate_id: self.crate_id,
                    from_mod: self.from_mod,
                    inline_path: &self.inline_path,
                    enclosing_item: self.enclosing_item,
                };
                let mut hit = self.session.probe_method(
                    scope,
                    &self.param_env,
                    &rty,
                    &method_name,
                    self.in_scope_traits,
                );
                let pcert = if self.session.had_uncertain_norm() {
                    super::InferCertainty::Uncertain
                } else {
                    super::InferCertainty::Verified
                };
                if let Some(ref mut h) = hit {
                    h.certainty = h.certainty.join(pcert);
                    if pcert == super::InferCertainty::Uncertain {
                        h.origin = super::InferOrigin::SolverNormalized;
                    }
                }
                self.method_probe_cache.insert(
                    probe_key,
                    super::infer::CachedMethodProbe {
                        hit: hit.clone(),
                        certainty: pcert,
                    },
                );
                (hit, pcert)
            }
        };
        let combined_cert = recv_cert.join(probe_cert);
        if let Some(ref mut h) = probe_hit {
            h.certainty = h.certainty.join(combined_cert);
        }
        if combined_cert != super::InferCertainty::Verified {
            self.uncertain_norm_offsets.insert(method_start);
            let origin = if combined_cert == super::InferCertainty::Speculative {
                super::InferOrigin::SpeculativeFallback
            } else {
                super::InferOrigin::SolverNormalized
            };
            self.record_expr_certainty(nid, combined_cert, origin);
        }
        self.session.set_uncertain_norm(prev_probe_unc);

        // Fallback for function-local ADTs: inherent `impl LocalType { fn ... }` methods AND
        // `#[derive(Trait)]` methods (e.g. `#[derive(Parser)] struct Opt` calling `opt.try_update_from(...)`).
        if probe_hit.is_none() {
            let unref_r = unref_ty(&rty);
            if !unref_r.is_global && unref_r.path.len() == 1 {
                if let Some(fsig) = self.lookup_local_impl_fn(&unref_r.path[0], &method_name) {
                    let mut call_subst = FxHashMap::default();
                    call_subst.insert("Self".to_owned(), unref_r.clone());
                    let ret = self.infer_fn_call_return_with_subst(
                        &fsig,
                        &[],
                        &mut call_subst,
                        &turbo_args,
                        &arg_nodes,
                        expected,
                        None,
                    );
                    self.method_hits
                        .insert(method_start, (rty, None, ret.clone()));
                    return ret;
                }
                if let Some(ladt) = self.lookup_local_adt(&unref_r.path[0])
                    && !ladt.derives.is_empty()
                {
                    probe_hit =
                        self.probe_local_adt_derived_method(&unref_r, &ladt.derives, &method_name);
                }
            }
        }

        // First-class Iterator / Option / Result / Slice / String / Cow / Entry combinators!
        // Never override ANY resolved non-sysroot/non-collection method (inherent OR trait method
        // such as `tokio_stream::StreamExt::map_while` / `futures::FutureExt::map` / `ServiceExt`).
        let probe_is_user_method = probe_hit.as_ref().is_some_and(|h| {
            !is_std_or_common_collection_crate(
                self.session
                    .resolver
                    .world()
                    .crate_name(h.method_def.crate_id),
            )
        });
        if !probe_is_user_method
            && let Some(chain_ret) = self.try_infer_std_combinator_method(
                &rty,
                &method_name,
                &turbo_args,
                &arg_nodes,
                expected,
            )
        {
            self.expr_certainty
                .entry(nid)
                .or_insert((combined_cert, super::InferOrigin::StdCombinator));
            self.method_hits
                .insert(method_start, (rty, probe_hit, Some(chain_ret.clone())));
            return Some(chain_ret);
        }

        // General method return type inference using resolved method's full signature + generics!
        let mut ret_ty = if let Some(ref mut hit) = probe_hit
            && let Some(minfo) = self
                .session
                .resolver
                .def_info(hit.method_def, self.session.overlay)
        {
            let filtered_sig = if minfo.signature.contains("cfg") {
                let eval = |e: &str| {
                    self.session
                        .resolver
                        .is_overlay_cfg_active(hit.method_def.crate_id, e)
                };
                crate::completion::filter_active_fn_sig_params(&minfo.signature, &eval)
            } else {
                None
            };
            let mut fsig = parse_fn_sig(filtered_sig.as_deref().unwrap_or(&minfo.signature));
            if self.collect_param_hints {
                self.emit_param_inlay_hints(
                    &fsig,
                    &method_name,
                    arg_list,
                    &arg_nodes,
                    true,
                    Some(hit.method_def),
                );
            }
            if hit.method_def.crate_id != self.crate_id || minfo.owner_mod != self.from_mod {
                let is_tparam = |name: &str| {
                    hit.subst.contains_key(name)
                        || fsig.generics.type_params.iter().any(|gp| gp.name == name)
                };
                if let Some(ref mut rty) = fsig.ret_ty {
                    rty.stamp_origin_with(hit.method_def.crate_id, minfo.owner_mod, &is_tparam);
                }
                let tparam_names: Vec<String> = fsig
                    .generics
                    .type_params
                    .iter()
                    .map(|gp| gp.name.clone())
                    .collect();
                let is_tparam2 = |name: &str| {
                    hit.subst.contains_key(name) || tparam_names.iter().any(|p| p == name)
                };
                for gp in &mut fsig.generics.type_params {
                    stamp_trait_bounds_fn_sigs(
                        &mut gp.bounds,
                        hit.method_def.crate_id,
                        minfo.owner_mod,
                        &is_tparam2,
                    );
                }
                for wp in &mut fsig.generics.where_preds {
                    stamp_trait_bounds_fn_sigs(
                        &mut wp.bounds,
                        hit.method_def.crate_id,
                        minfo.owner_mod,
                        &is_tparam2,
                    );
                }
            }
            let mut extra_params: Vec<String> = hit.subst.keys().cloned().collect();
            // Also include any unbound type parameters declared on the enclosing `trait`/`impl`
            // (e.g. `Item` in `trait SinkExt<Item>: Sink<Item> { fn send(&mut self, item: Item) }`)
            // so argument unification binds them instead of leaving raw `Item` in the return type!
            if let Some(pid) = minfo.parent_def
                && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
            {
                let parent_tps = match pinfo.kind {
                    DefKind::Impl => Some(
                        crate::sig::parse_full_impl(&pinfo.signature)
                            .generics
                            .type_params,
                    ),
                    DefKind::Trait => Some(
                        crate::sig::parse_trait_header(&pinfo.signature)
                            .generics
                            .type_params,
                    ),
                    _ => None,
                };
                if let Some(tps) = parent_tps {
                    for tp in tps {
                        if !extra_params.iter().any(|e| e == &tp.name) {
                            extra_params.push(tp.name);
                        }
                    }
                }
            }
            if let Some(tid) = hit.trait_def
                && Some(tid) != minfo.parent_def
                && let Some(tinfo) = self.session.resolver.def_info(tid, self.session.overlay)
                && tinfo.kind == DefKind::Trait
            {
                for tp in crate::sig::parse_trait_header(&tinfo.signature)
                    .generics
                    .type_params
                {
                    if !extra_params.iter().any(|e| e == &tp.name) {
                        extra_params.push(tp.name);
                    }
                }
            }
            let mut call_subst = hit.subst.clone();
            let mut impl_to_var: Vec<(String, String)> = Vec::new();
            if !placeholders_slice.is_empty() {
                for (ip, bt) in &hit.subst {
                    if ip == "Self" {
                        continue;
                    }
                    if bt.path.len() == 1
                        && !bt.is_global
                        && placeholders_slice.iter().any(|u| u == &bt.path[0])
                    {
                        impl_to_var.push((ip.clone(), bt.path[0].clone()));
                        call_subst.remove(ip);
                    }
                }
            }
            // Align turbofish args when the method declares leading const generic params
            // (`fn foo<'b, const Z: u32, U>(&self, v: U)` called as `.foo::<456, _>("")`)!
            let eff_turbo_args: Vec<TypeExpr>;
            let turbo_slice: &[TypeExpr] = {
                let const_params =
                    super::helpers::extract_const_generic_param_names(&minfo.signature);
                if !const_params.is_empty() && turbo_args.len() > fsig.generics.type_params.len() {
                    let drop_n = turbo_args.len() - fsig.generics.type_params.len();
                    eff_turbo_args = turbo_args[drop_n..].to_vec();
                    &eff_turbo_args
                } else {
                    &turbo_args
                }
            };
            let raw_ret = self.infer_fn_call_return_with_subst(
                &fsig,
                &extra_params,
                &mut call_subst,
                turbo_slice,
                &arg_nodes,
                expected,
                Some((minfo.parent_def, hit.trait_def, Some(&hit.receiver_step_ty))),
            );
            // Retain full call-site generic substitutions (`T => Point, U => u8`) on the probe hit
            // so Hover and `signatureHelp` both display concrete method type arguments!
            for (k, v) in &call_subst {
                if !contains_wildcard(v) {
                    hit.subst.insert(k.clone(), v.clone());
                }
            }
            // Local & chained-expression bidirectional generic back-propagation: if the call
            // arguments or `where E: Trait<Assoc = P>` bounds unified any placeholder param
            // (e.g. `Vec::push`, `HashMap::insert`, `sqlx::Query::execute` with
            // `E: Executor<Database = DB>`), refine both `call_subst`/`raw_ret` and any local var!
            let mut backprop: FxHashMap<String, TypeExpr> = FxHashMap::default();
            if !impl_to_var.is_empty() {
                for (ip, vp) in &impl_to_var {
                    if let Some(cty) = call_subst.get(ip)
                        && cty.head_name() != Some("_")
                        && !(cty.path.len() == 1
                            && !cty.is_global
                            && placeholders_slice.iter().any(|u| u == &cty.path[0]))
                    {
                        backprop.insert(vp.clone(), cty.clone());
                    }
                }
                for (ip, vp) in &impl_to_var {
                    if backprop.contains_key(vp) {
                        continue;
                    }
                    let all_bounds = fsig
                        .generics
                        .type_params
                        .iter()
                        .map(|gp| (gp.name.as_str(), gp.bounds.as_slice()))
                        .chain(fsig.generics.where_preds.iter().filter_map(|wp| {
                            (wp.bounded_ty.path.len() == 1)
                                .then_some((wp.bounded_ty.path[0].as_str(), wp.bounds.as_slice()))
                        }));
                    for (gp_name, bounds) in all_bounds {
                        let Some(arg_ty) = call_subst.get(gp_name).cloned() else {
                            continue;
                        };
                        for b in bounds {
                            let bhead = b.head_name().unwrap_or("");
                            if matches!(bhead, "Future" | "IntoFuture")
                                && b.assoc_bindings.iter().any(|(an, at)| {
                                    an == "Output"
                                        && at.path.len() == 1
                                        && !at.is_global
                                        && at.path[0] == *ip
                                })
                            {
                                let unref_a = unref_ty(&arg_ty);
                                let out_opt =
                                    super::helpers::extract_future_output_binding(&unref_a)
                                        .or_else(|| {
                                            let mut heads = Vec::new();
                                            collect_type_heads(&unref_a, &mut heads);
                                            let wty = self.session.lower_type_expr(
                                                self.crate_id,
                                                self.from_mod,
                                                &self.inline_path,
                                                self.enclosing_item,
                                                &unref_a,
                                                &self.param_env.type_params,
                                            );
                                            let tid = self.session.get_or_create_lang_trait(
                                                self.crate_id,
                                                self.from_mod,
                                                "Future",
                                                Some("Output"),
                                            );
                                            self.session
                                                .ensure_impls_loaded(tid, "Future", &heads, 0);
                                            self.session.normalize_assoc_ty(
                                                &self.param_env.world_clauses,
                                                &wty,
                                                tid,
                                                "Output",
                                                &[],
                                                &self.param_env.param_names,
                                            )
                                        });
                                if let Some(out) = out_opt
                                    && !contains_wildcard(&out)
                                    && out.head_name() != Some("_")
                                {
                                    backprop.insert(vp.clone(), out);
                                    break;
                                }
                            } else if matches!(bhead, "FnOnce" | "FnMut" | "Fn")
                                && b.fn_output.as_ref().is_some_and(|at| {
                                    at.path.len() == 1 && !at.is_global && at.path[0] == *ip
                                })
                                && let Some(out) = unref_ty(&arg_ty).callable_output().cloned()
                                && !contains_wildcard(&out)
                                && out.head_name() != Some("_")
                            {
                                backprop.insert(vp.clone(), out);
                                break;
                            } else if matches!(bhead, "IntoIterator" | "Iterator")
                                && b.assoc_bindings.iter().any(|(an, at)| {
                                    an == "Item"
                                        && at.path.len() == 1
                                        && !at.is_global
                                        && at.path[0] == *ip
                                })
                                && let Some(item_ty) = self.resolve_into_iterator_item(&arg_ty)
                                && !contains_wildcard(&item_ty)
                                && item_ty.head_name() != Some("_")
                            {
                                backprop.insert(vp.clone(), item_ty);
                                break;
                            } else if let Some((assoc_name, _)) =
                                b.assoc_bindings.iter().find(|(_, at)| {
                                    at.path.len() == 1 && !at.is_global && at.path[0] == *ip
                                })
                            {
                                let tid = self.session.resolve_trait_ty_id(
                                    hit.method_def.crate_id,
                                    minfo.owner_mod,
                                    &[],
                                    &b.trait_path,
                                    b.is_global,
                                    b.args.len(),
                                );
                                self.session.ensure_trait_assoc(tid, assoc_name);
                                let mut heads = Vec::new();
                                collect_type_heads(&arg_ty, &mut heads);
                                self.session.ensure_impls_loaded(tid, bhead, &heads, 0);
                                let try_norm = |this: &mut Self, cand_ty: &TypeExpr| {
                                    let wty = this.session.lower_type_expr(
                                        this.crate_id,
                                        this.from_mod,
                                        &this.inline_path,
                                        this.enclosing_item,
                                        cand_ty,
                                        &this.param_env.type_params,
                                    );
                                    this.session.normalize_assoc_ty(
                                        &this.param_env.world_clauses,
                                        &wty,
                                        tid,
                                        assoc_name,
                                        &[],
                                        &this.param_env.param_names,
                                    )
                                };
                                let out_opt = try_norm(self, &arg_ty).or_else(|| {
                                    arg_ty
                                        .is_ref
                                        .then(|| unref_ty(&arg_ty))
                                        .and_then(|u| try_norm(self, &u))
                                });
                                if let Some(out) = out_opt
                                    && !contains_wildcard(&out)
                                    && out.head_name() != Some("_")
                                {
                                    backprop.insert(vp.clone(), out);
                                    break;
                                }
                            }
                        }
                        if backprop.contains_key(vp) {
                            break;
                        }
                    }
                }
                for (ip, vp) in &impl_to_var {
                    if let Some(resolved_ty) = backprop.get(vp) {
                        call_subst.insert(ip.clone(), resolved_ty.clone());
                        hit.subst.insert(ip.clone(), resolved_ty.clone());
                    } else if !call_subst.contains_key(ip) {
                        call_subst.insert(ip.clone(), TypeExpr::simple(vp));
                    }
                }
            }
            if let Some((ref vname, ref unresolved)) = recv_local_unres {
                if backprop.is_empty()
                    && method_name == "extend"
                    && unresolved.len() == 1
                    && let Some(&a0) = arg_nodes.first()
                    && let Some(a0_ty) = self.expr_types.get(&a0).cloned()
                    && let Some(item_ty) = self.resolve_into_iterator_item(&a0_ty)
                {
                    backprop.insert(unresolved[0].clone(), item_ty);
                }
                if !backprop.is_empty() {
                    self.refine_local_var(vname, &backprop);
                }
            }
            raw_ret.map(|r| {
                let was_assoc_proj = r.path.len() == 2 && !r.is_global;
                let norm = self.normalize_assoc_projections_with_bounds(
                    &r,
                    minfo.parent_def,
                    hit.trait_def,
                    Some(&hit.receiver_step_ty),
                    &call_subst,
                    Some((&fsig.generics, hit.method_def.crate_id, minfo.owner_mod)),
                    0,
                );
                let norm = if !backprop.is_empty() {
                    norm.substitute_params(&call_subst)
                } else {
                    norm
                };
                // When an associated-type projection normalizes explicitly to `()` (e.g.
                // `fn f5<G: T<Assoc = ()>>(it: G) { let l = it.f(); }`), mark display override
                // `"()"` so inlay hints emit `: ()` without affecting normal unit calls!
                if was_assoc_proj && norm.display_string() == "()" {
                    self.expr_display_overrides.insert(nid, "()".to_owned());
                }
                if norm.path.len() == 1
                    && !norm.is_global
                    && self.param_env.type_params.contains_key(&norm.path[0])
                {
                    norm
                } else {
                    let mut expanded = self.session.expand_type_alias_in_origin(
                        hit.method_def.crate_id,
                        minfo.owner_mod,
                        &[],
                        norm,
                    );
                    let cname = self
                        .session
                        .resolver
                        .world()
                        .crate_name(hit.method_def.crate_id);
                    let caller_passed_alloc_a = call_subst.get("A").is_some_and(|v| {
                        v.path.len() == 1
                            && !v.is_global
                            && v.path[0] == "A"
                            && self.param_env.is_type_param("A")
                    });
                    if matches!(cname, "core" | "alloc" | "std" | "hashbrown")
                        && !caller_passed_alloc_a
                    {
                        scrub_sysroot_alloc_param(&mut expanded);
                    }
                    expanded
                }
            })
        } else {
            let arg_tys: Vec<TypeExpr> = arg_nodes
                .iter()
                .map(|&a| {
                    self.infer_expr(a, None)
                        .unwrap_or_else(|| TypeExpr::simple("_"))
                })
                .collect();
            // Cursor-only fallback for field-as-method-call (`S { f: 0 }.f();` ->
            // `hover::field_as_method_call_fallback`): if no method `f` exists and cursor sits on
            // `method_tok`, fall back to a field `f` on `rty`'s autoderef ladder!
            if let Some((ctid, _)) = self.cursor_tok_opt
                && ctid == method_tok
            {
                let ladder = self.session.deref_chain(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &self.param_env,
                    &rty,
                );
                for step in &ladder {
                    let unref = unref_ty(step);
                    if let Some((_, adt_def)) = self.session.resolve_type_cached(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &unref,
                    ) && let Some(field_def) = self
                        .session
                        .resolver
                        .resolve_field_with_overlay(adt_def, &method_name, self.session.overlay)
                        .into_iter()
                        .next()
                    {
                        probe_hit = Some(super::MethodProbeHit::with_certainty(
                            field_def,
                            None,
                            step.clone(),
                            FxHashMap::default(),
                            super::InferCertainty::Speculative,
                            super::InferOrigin::SpeculativeFallback,
                        ));
                        break;
                    }
                }
            }
            let unref_r = unref_ty(&rty);
            let recv_head = unref_r.head_name().unwrap_or("");
            let eff_expected = expected.filter(|e| !is_expected_sentinel(e));
            // Accurate return type for blanket `Clone::clone` / `ToOwned::to_owned` on `&T`,
            // plus macro-generated primitive inherent methods (`usize::saturating_add`, `div_ceil`,
            // `u64::wrapping_mul`, `str::as_bytes`, `bool::then`, ...) and `Atomic*` methods!
            if method_name == "clone" {
                let inner = unref_ty(&rty);
                if rty.effective_outer_wrapper() == crate::sig::OuterWrapper::SharedRef
                    && self.session.check_clone_bound(
                        &inner,
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        &self.param_env,
                        0,
                    ) == super::session::BoundResult::Unsatisfied
                {
                    Some(rty.clone())
                } else {
                    Some(inner)
                }
            } else if method_name == "to_owned"
                && rty.effective_outer_wrapper() == crate::sig::OuterWrapper::SharedRef
            {
                let inner = unref_ty(&rty);
                let h = inner.head_name().unwrap_or("");
                if !matches!(h, "str" | "Path" | "OsStr" | "CStr")
                    && !(inner.is_slice() && !inner.is_array)
                    && self.session.check_clone_bound(
                        &inner,
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        &self.param_env,
                        0,
                    ) == super::session::BoundResult::Unsatisfied
                {
                    Some(rty.clone())
                } else {
                    None
                }
            } else if let Some(prim_ret) = infer_primitive_or_trait_assoc(
                recv_head,
                &method_name,
                &arg_tys,
                turbo_args.first().or(eff_expected),
            ) {
                Some(prim_ret)
            } else {
                try_infer_atomic_method(recv_head, &method_name, &unref_r)
            }
        };

        // `.into()` / `.try_into()` / `.as_ref()` / `.as_mut()` / `.borrow()` / `.deref()`
        // on `impl Trait<Target>` or bounded generic params (`T: Into<Target>`, `T: AsRef<Target>`)
        // or concrete `expected` type when blanket impl left `T` unbound!
        let ret_is_unbound_single_param = ret_ty.as_ref().is_none_or(|rt| {
            rt.path.len() == 1
                && !rt.is_global
                && rt.args.is_empty()
                && !self.param_env.type_params.contains_key(&rt.path[0])
                && rt.path[0].len() == 1
                && rt.path[0].as_bytes()[0].is_ascii_uppercase()
        });
        if arg_nodes.is_empty() && ret_is_unbound_single_param {
            match method_name.as_str() {
                "into" => {
                    if let Some(target) = self.extract_receiver_trait_arg(&rty, "Into") {
                        ret_ty = Some(target);
                    } else if let Some(exp) = expected
                        && !contains_wildcard(exp)
                        && exp.head_name() != Some("_")
                    {
                        ret_ty = Some(exp.clone());
                    }
                }
                "as_ref" => {
                    if let Some(mut target) = self.extract_receiver_trait_arg(&rty, "AsRef") {
                        target.is_ref = true;
                        ret_ty = Some(target);
                    }
                }
                "as_mut" => {
                    if let Some(mut target) = self.extract_receiver_trait_arg(&rty, "AsMut") {
                        target.is_ref = true;
                        target.is_mut_ref = true;
                        ret_ty = Some(target);
                    }
                }
                "borrow" => {
                    if let Some(mut target) = self.extract_receiver_trait_arg(&rty, "Borrow") {
                        target.is_ref = true;
                        ret_ty = Some(target);
                    }
                }
                "try_into" => {
                    if let Some(exp) = expected
                        && exp.head_name() == Some("Result")
                        && !contains_wildcard(exp)
                    {
                        ret_ty = Some(exp.clone());
                    }
                }
                _ => {}
            }
        } else if method_name == "try_into"
            && arg_nodes.is_empty()
            && let Some(exp) = expected
            && exp.head_name() == Some("Result")
            && !contains_wildcard(exp)
            && ret_ty.as_ref().is_none_or(|rt| {
                rt.args.first().is_some_and(|a| {
                    a.path.len() == 1
                        && !a.is_global
                        && a.path[0].len() == 1
                        && a.path[0].as_bytes()[0].is_ascii_uppercase()
                        && !self.param_env.type_params.contains_key(&a.path[0])
                })
            })
        {
            ret_ty = Some(exp.clone());
        }

        // Instantiate wildcards in `.collect::<io::Result<Vec<_>>>()` / `.collect::<Vec<_>>()`
        // on third-party iterator traits (e.g. `rayon::iter::ParallelIterator::collect`,
        // `futures::StreamExt::collect`) using `<Self as Trait>::Item`!
        if method_name == "collect"
            && let Some(ref rt) = ret_ty
            && contains_wildcard(rt)
        {
            let mut item_opt = self.resolve_iterator_item(&rty);
            if item_opt.is_none()
                && let Some(ref hit) = probe_hit
                && let Some(tr_def) = hit.trait_def
            {
                let item_proj =
                    TypeExpr::from_path(vec!["Self".to_owned(), "Item".to_owned()], false);
                let norm = self.normalize_assoc_projections(
                    &item_proj,
                    self.session
                        .resolver
                        .def_info(hit.method_def, self.session.overlay)
                        .and_then(|i| i.parent_def),
                    Some(tr_def),
                    Some(&hit.receiver_step_ty),
                    &hit.subst,
                    0,
                );
                if !(norm.path.len() == 2 && norm.path[0] == "Self") && !contains_wildcard(&norm) {
                    item_opt = Some(norm);
                }
            }
            if let Some(raw_item) = item_opt {
                let exp_target = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    rt.clone(),
                );
                let exp_item = self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    raw_item,
                );
                let inst = instantiate_collect_target(&exp_target, &exp_item);
                if !contains_wildcard(&inst) || inst != *rt {
                    ret_ty = Some(inst);
                }
            }
        }

        if !placeholders_slice.is_empty()
            && let Some(ref rt) = ret_ty
        {
            let kept: Vec<String> = placeholders_slice
                .iter()
                .filter(|p| type_expr_mentions_param(rt, p))
                .cloned()
                .collect();
            if !kept.is_empty() {
                self.expr_unresolved_params.insert(nid, kept);
            }
        }

        self.method_hits
            .insert(method_start, (rty, probe_hit, ret_ty.clone()));
        ret_ty
    }

    /// Update a refined `vec![]` / `&mut vec![]` / `Vec::new()` / `&mut local_vec` argument node
    /// (plus its nested `MACRO_EXPR`/`MACRO_CALL` or local binding via `refine_local_var`).
    fn update_vec_arg_expr_type(&mut self, anode: u32, ph: &str, refined_arg: TypeExpr) {
        self.expr_types.insert(anode, refined_arg.clone());
        self.expr_unresolved_params.remove(&anode);
        let unref_ref = unref_ty(&refined_arg);
        if let Some(elem) = unref_ref.args.first()
            && !contains_wildcard(elem)
            && let Some(vname) = extract_simple_local_name(self.tree, self.src, anode)
        {
            let mut bp = FxHashMap::default();
            bp.insert(ph.to_owned(), elem.clone());
            self.refine_local_var(&vname, &bp);
        }
        let (cur_node, cur_ty) = if self.tree.nodes[anode as usize].kind == SyntaxKind::REF_EXPR
            && let Some(inner) = self.tree.child_nodes(anode).last()
        {
            self.expr_types.insert(inner, unref_ref.clone());
            self.expr_unresolved_params.remove(&inner);
            (inner, unref_ref)
        } else {
            (anode, refined_arg)
        };
        if self.tree.nodes[cur_node as usize].kind == SyntaxKind::MACRO_EXPR
            && let Some(mc) = self.tree.find_child(cur_node, SyntaxKind::MACRO_CALL)
        {
            self.expr_types.insert(mc, cur_ty);
            self.expr_unresolved_params.remove(&mc);
        }
    }

    /// Return the set of generic parameter names declared by a `DefKind::TypeAlias` for `qst`
    /// that were NOT concretely supplied in `qst.args` (e.g. `V` in `FxHashSet::default()` where
    /// `type FxHashSet<V> = HashSet<V, FxBuildHasher>`).
    fn collect_unbound_alias_param_names(&mut self, qst: &TypeExpr) -> FxHashSet<String> {
        let mut out = FxHashSet::default();
        if let Some((raw_def, _)) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            qst,
        ) && let Some(info) = self
            .session
            .resolver
            .def_info(raw_def, self.session.overlay)
            && info.kind == DefKind::TypeAlias
            && let Some((alias_params, _)) =
                crate::sig::parse_type_alias_params_and_target(&info.signature)
        {
            for (idx, gp) in alias_params.into_iter().enumerate() {
                let supplied_concrete = qst
                    .args
                    .get(idx)
                    .is_some_and(|a| !contains_wildcard(a) && a.head_name() != Some("_"));
                if !supplied_concrete {
                    out.insert(gp.name);
                }
            }
        }
        out
    }

    /// Extract the concrete type argument `Target` from `impl Trait<Target>` / `dyn Trait<Target>`
    /// or a generic type param `T: Trait<Target>` in `self.param_env`.
    pub(super) fn extract_receiver_trait_arg(
        &self,
        rty: &TypeExpr,
        trait_name: &str,
    ) -> Option<TypeExpr> {
        let unref = unref_ty(rty);
        if (unref.is_impl_trait || unref.is_dyn_trait)
            && unref.head_name() == Some(trait_name)
            && let Some(arg) = unref.args.first()
        {
            return Some(arg.clone());
        }
        if unref.path.len() == 1
            && !unref.is_global
            && let Some(bounds) = self.param_env.bounds_by_param.get(&unref.path[0])
        {
            for b in bounds {
                if b.head_name() == Some(trait_name)
                    && let Some(arg) = b.args.first()
                {
                    return Some(arg.clone());
                }
            }
        }
        None
    }

    /// Normalize associated-type / GAT projections such as `Self::Output<'a>`, `Option<Self::Item>`,
    /// or `T::Item` in a call's return type using:
    /// 1. Direct `DefKind::TypeAlias` lookup on the matched `DefKind::Impl` block (O(1), handles GATs),
    /// 2. Enclosing `ParamEnv` generic trait-bound associated type bindings (`T: Trait<Assoc = U>`),
    /// 3. Ephemeral `ra-ap-rustc_next_trait_solver` `<Self as Trait>::Assoc` normalization.
    pub(super) fn normalize_assoc_projections(
        &mut self,
        ty: &TypeExpr,
        impl_parent: Option<GlobalDefId>,
        trait_def: Option<GlobalDefId>,
        self_ty: Option<&TypeExpr>,
        subst: &FxHashMap<String, TypeExpr>,
        depth: u8,
    ) -> TypeExpr {
        self.normalize_assoc_projections_with_bounds(
            ty,
            impl_parent,
            trait_def,
            self_ty,
            subst,
            None,
            depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn normalize_assoc_projections_with_bounds(
        &mut self,
        ty: &TypeExpr,
        impl_parent: Option<GlobalDefId>,
        trait_def: Option<GlobalDefId>,
        self_ty: Option<&TypeExpr>,
        subst: &FxHashMap<String, TypeExpr>,
        callee_generics: Option<(&crate::sig::ParsedGenerics, u16, u32)>,
        depth: u8,
    ) -> TypeExpr {
        if depth >= 4 {
            return ty.clone();
        }
        let norm_args: Vec<TypeExpr> = ty
            .args
            .iter()
            .map(|a| {
                self.normalize_assoc_projections_with_bounds(
                    a,
                    impl_parent,
                    trait_def,
                    self_ty,
                    subst,
                    callee_generics,
                    depth + 1,
                )
            })
            .collect();
        let norm_assoc: Vec<(String, TypeExpr)> = ty
            .assoc_bindings
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    self.normalize_assoc_projections_with_bounds(
                        v,
                        impl_parent,
                        trait_def,
                        self_ty,
                        subst,
                        callee_generics,
                        depth + 1,
                    ),
                )
            })
            .collect();

        if ty.path.len() == 2 && !ty.is_global {
            let prefix = ty.path[0].as_str();
            let assoc = ty.path[1].as_str();

            if prefix == "Self" {
                // Path 0: Associated-type binding propagated from an associated-type trait bound
                // (`type SerializeStruct: SerializeStruct<Ok = Self::Ok, Error = Self::Error>`).
                if let Some(bound_assoc) = subst.get(&format!("__Assoc_{assoc}")) {
                    let mut out = bound_assoc.clone();
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                }
                // Path A: Direct `type Assoc<...> = RHS;` child inside the matched `impl` block.
                if let Some(pid) = impl_parent
                    && self
                        .session
                        .resolver
                        .def_info(pid, self.session.overlay)
                        .is_some_and(|i| i.kind == DefKind::Impl)
                {
                    let children = self
                        .session
                        .resolver
                        .def_children(pid, self.session.overlay);
                    for child in children {
                        if let Some(ci) =
                            self.session.resolver.def_info(child, self.session.overlay)
                            && ci.kind == DefKind::TypeAlias
                            && strip_raw_ident(&ci.name) == assoc
                            && let Some(rhs) = parse_type_alias_target(&ci.signature)
                        {
                            let mut assoc_subst = subst.clone();
                            if !norm_args.is_empty() {
                                let (pg, _) = parse_adt_generics_and_tuple_fields(&ci.signature);
                                for (gp, arg) in pg.type_params.iter().zip(norm_args.iter()) {
                                    assoc_subst.insert(gp.name.clone(), arg.clone());
                                }
                            }
                            let mut stamped_rhs = rhs;
                            if (child.crate_id, ci.owner_mod) != (self.crate_id, self.from_mod) {
                                stamped_rhs.stamp_origin_with(child.crate_id, ci.owner_mod, &|n| {
                                    n == "Self" || assoc_subst.contains_key(n)
                                });
                            }
                            let mut out = stamped_rhs.substitute_params(&assoc_subst);
                            if let Some(st) = self_ty {
                                out = out.substitute_self(st);
                            }
                            out.is_ref = ty.is_ref || out.is_ref;
                            out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                            return self.normalize_assoc_projections_with_bounds(
                                &out,
                                impl_parent,
                                trait_def,
                                self_ty,
                                subst,
                                callee_generics,
                                depth + 1,
                            );
                        }
                    }
                }

                // Path B0: Direct `assoc_bindings` on `self_ty` itself
                // (e.g. `impl Iterator<Item = i32>` or `dyn Trait<Assoc = T>`).
                if let Some(st) = self_ty {
                    let unref_st = unref_ty(st);
                    if let Some((_, rhs)) = unref_st.assoc_bindings.iter().find(|(k, _)| k == assoc)
                    {
                        let mut out = rhs.substitute_params(subst);
                        out.is_ref = ty.is_ref || out.is_ref;
                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                        return out;
                    }
                }

                // Path B: `ParamEnv` bound on `self_ty` (`T: Trait<Assoc = U>`).
                if let Some(st) = self_ty
                    && st.path.len() == 1
                    && let Some(bounds) = self.param_env.bounds_by_param.get(&st.path[0])
                    && let Some(rhs) = bounds.iter().find_map(|b| {
                        b.assoc_bindings
                            .iter()
                            .find(|(k, _)| k == assoc)
                            .map(|(_, v)| v.clone())
                    })
                {
                    let mut out = rhs.substitute_params(subst);
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                }

                // Path C: Ephemeral `ra-ap-rustc_next_trait_solver` `<Self as Trait>::Assoc` normalization
                // (covers trait default methods, blanket impls, AND extension supertraits such as
                // `StreamExt: Stream` -> `Self::Item` or `FutureExt: Future` -> `Self::Output`).
                if let (Some(tr_def), Some(st)) = (trait_def, self_ty) {
                    let owner_tr_def = self
                        .session
                        .collect_super_traits_bfs(&[tr_def], true, 16)
                        .into_iter()
                        .find(|&td| {
                            !self
                                .session
                                .resolver
                                .find_trait_assoc_item_by_kind(
                                    td,
                                    assoc,
                                    |k| k == DefKind::TypeAlias,
                                    self.session.overlay,
                                )
                                .is_empty()
                        })
                        .unwrap_or(tr_def);
                    if let Some(tr_info) = self
                        .session
                        .resolver
                        .def_info(owner_tr_def, self.session.overlay)
                    {
                        let tid = self.session.intern_trait(owner_tr_def);
                        if !self.session.world.trait_forbids_assoc_types(tid) {
                            self.session.ensure_trait_assoc(tid, assoc);
                            let mut heads = Vec::new();
                            collect_type_heads(st, &mut heads);
                            self.session
                                .ensure_impls_loaded(tid, &tr_info.name, &heads, 0);
                            let wty = self.session.lower_type_expr(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                st,
                                &self.param_env.type_params,
                            );
                            if let Some(mut out) = self.session.normalize_assoc_ty(
                                &self.param_env.world_clauses,
                                &wty,
                                tid,
                                assoc,
                                &[],
                                &self.param_env.param_names,
                            ) {
                                out.is_ref = ty.is_ref || out.is_ref;
                                out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                                return out;
                            }
                            // Fallback for `<Pin<&mut F> as Future>::Output` / `<&mut F as Future>::Output`:
                            // peel `Pin` + `&`/`&mut`/`Box` and check `ParamEnv` bounds or normalize `F::Output`.
                            if assoc == "Output"
                                && matches!(tr_info.name.as_str(), "Future" | "IntoFuture")
                            {
                                let unref_st = unref_ty(st);
                                let peeled_owned = if unref_st.head_name() == Some("Pin")
                                    && let Some(pin_arg) = unref_st.args.first()
                                {
                                    unref_ty(pin_arg).peel_smart_ptr().clone()
                                } else {
                                    unref_st.peel_smart_ptr().clone()
                                };
                                if peeled_owned != *st {
                                    let peeled_owned = self.session.expand_type_alias_in_scope(
                                        self.crate_id,
                                        self.from_mod,
                                        &self.inline_path,
                                        peeled_owned,
                                    );
                                    if let Some(mut out) =
                                        extract_future_output_binding(&peeled_owned)
                                    {
                                        out.is_ref = ty.is_ref || out.is_ref;
                                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                                        return out;
                                    }
                                    if peeled_owned.path.len() == 1
                                        && !peeled_owned.is_global
                                        && let Some(bounds) = self
                                            .param_env
                                            .bounds_by_param
                                            .get(&peeled_owned.path[0])
                                        && let Some(rhs) = bounds.iter().find_map(|b| {
                                            b.assoc_bindings
                                                .iter()
                                                .find(|(k, _)| k == "Output")
                                                .map(|(_, v)| v.clone())
                                        })
                                    {
                                        let mut out = rhs.substitute_params(subst);
                                        out.is_ref = ty.is_ref || out.is_ref;
                                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                                        return out;
                                    }
                                    let mut pheads = Vec::new();
                                    collect_type_heads(&peeled_owned, &mut pheads);
                                    self.session.ensure_impls_loaded(
                                        tid,
                                        &tr_info.name,
                                        &pheads,
                                        0,
                                    );
                                    let pwty = self.session.lower_type_expr(
                                        self.crate_id,
                                        self.from_mod,
                                        &self.inline_path,
                                        self.enclosing_item,
                                        &peeled_owned,
                                        &self.param_env.type_params,
                                    );
                                    if let Some(mut out) = self.session.normalize_assoc_ty(
                                        &self.param_env.world_clauses,
                                        &pwty,
                                        tid,
                                        assoc,
                                        &[],
                                        &self.param_env.param_names,
                                    ) {
                                        out.is_ref = ty.is_ref || out.is_ref;
                                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                                        return out;
                                    }
                                }
                            }
                        }
                    }
                }

                // Path D: If `self_ty` is a generic type param `S` (e.g. `S: serde::Serializer`
                // calling `s.serialize_struct(...) -> Result<Self::SerializeStruct, Self::Error>`),
                // rewrite `Self::Assoc` -> `S::Assoc` so downstream method probes on `state` look
                // up `S`'s bounds in `param_env` instead of missing `"Self"`!
                if let Some(st) = self_ty
                    && st.path.len() == 1
                    && !st.is_global
                    && st.path[0] != "Self"
                    && self.param_env.is_type_param(&st.path[0])
                {
                    let mut out = ty.clone();
                    out.path[0] = st.path[0].clone();
                    out.args = norm_args;
                    out.assoc_bindings = norm_assoc;
                    return out;
                }
            } else if let Some((eff_prefixes, bound_ty)) = subst
                .get(prefix)
                .map(|bt| (vec![prefix], bt.clone()))
                .or_else(|| {
                    // `TypeExpr::substitute_params` rewrites `L::Service` -> `ConcreteLayer::Service`
                    // when `L` maps to a 1-segment zero-arg concrete type (`ConcurrencyLimitLayer`).
                    // Recover all matching callee params deterministically so bound-based associated
                    // type normalization (`L: Layer<Mock<T, U>>` -> `ConcurrencyLimit<Mock<T, U>>`)
                    // works even if two callee params map to the same concrete type.
                    let mut matches: Vec<(&str, TypeExpr)> = subst
                        .iter()
                        .filter(|&(k, v)| {
                            k != "Self"
                                && v.path.len() == 1
                                && v.args.is_empty()
                                && !v.is_ref
                                && !v.is_raw_ptr
                                && !v.is_tuple()
                                && !v.is_slice()
                                && v.path[0] == prefix
                        })
                        .map(|(k, v)| (k.as_str(), v.clone()))
                        .collect();
                    if matches.is_empty() {
                        return None;
                    }
                    matches.sort_unstable_by(|a, b| a.0.cmp(b.0));
                    let bt = matches[0].1.clone();
                    let keys: Vec<&str> = matches.into_iter().map(|(k, _)| k).collect();
                    Some((keys, bt))
                })
            {
                // Callee generic parameter projection (e.g. `JoinHandle<F::Output>` in `tokio::spawn`,
                // `<B as ToOwned>::Owned`, `I::Item`, `F::Err` on `str::parse::<u32>`, `L::Service`).
                let unref = unref_ty(&bound_ty);
                let peeled = unref.peel_smart_ptr();
                if let Some((_, rhs)) = peeled.assoc_bindings.iter().find(|(k, _)| k == assoc) {
                    let mut out = rhs.clone();
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                }
                if assoc == "Output" {
                    if let Some(mut out) = extract_future_output_binding(peeled) {
                        out.is_ref = ty.is_ref || out.is_ref;
                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                        return out;
                    }
                    // Solve `<BoundTy as Future>::Output` / `<BoundTy as IntoFuture>::Output`!
                    let mut heads = Vec::new();
                    collect_type_heads(peeled, &mut heads);
                    let wty = self.session.lower_type_expr(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        peeled,
                        &self.param_env.type_params,
                    );
                    for tr in ["Future", "IntoFuture"] {
                        let tid = self.session.get_or_create_lang_trait(
                            self.crate_id,
                            self.from_mod,
                            tr,
                            Some("Output"),
                        );
                        self.session.ensure_impls_loaded(tid, tr, &heads, 0);
                        if let Some(mut out) = self.session.normalize_assoc_ty(
                            &self.param_env.world_clauses,
                            &wty,
                            tid,
                            "Output",
                            &[],
                            &self.param_env.param_names,
                        ) {
                            out.is_ref = ty.is_ref || out.is_ref;
                            out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                            return out;
                        }
                    }
                } else if assoc == "Item" {
                    if let Some(mut out) = self
                        .resolve_iterator_item(peeled)
                        .or_else(|| self.resolve_into_iterator_item(&bound_ty))
                    {
                        out.is_ref = ty.is_ref || out.is_ref;
                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                        return out;
                    }
                } else if assoc == "Owned" {
                    let mut out = builtin_to_owned_type(&unref).unwrap_or(unref);
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                } else if assoc == "Target" {
                    let deref_out = if bound_ty.is_ref {
                        Some(bound_ty.peel_one_wrapper())
                    } else {
                        builtin_deref_step(&unref).or_else(|| {
                            let mut heads = Vec::new();
                            collect_type_heads(&unref, &mut heads);
                            let wty = self.session.lower_type_expr(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                &unref,
                                &self.param_env.type_params,
                            );
                            let tid = self.session.get_or_create_lang_trait(
                                self.crate_id,
                                self.from_mod,
                                "Deref",
                                Some("Target"),
                            );
                            self.session.ensure_impls_loaded(tid, "Deref", &heads, 0);
                            self.session.normalize_assoc_ty(
                                &self.param_env.world_clauses,
                                &wty,
                                tid,
                                "Target",
                                &[],
                                &self.param_env.param_names,
                            )
                        })
                    };
                    if let Some(mut out) = deref_out {
                        out.is_ref = ty.is_ref || out.is_ref;
                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                        return out;
                    }
                } else if assoc == "Err"
                    && let Some(err_name) = builtin_from_str_err(peeled.head_name().unwrap_or(""))
                {
                    let mut out = TypeExpr::simple(err_name);
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                } else if peeled.path.len() == 1
                    && let Some(bounds) = self.param_env.bounds_by_param.get(&peeled.path[0])
                    && let Some(rhs) = bounds.iter().find_map(|b| {
                        b.assoc_bindings
                            .iter()
                            .find(|(k, _)| k == assoc)
                            .map(|(_, v)| v.clone())
                    })
                {
                    let mut out = rhs.substitute_params(subst);
                    out.is_ref = ty.is_ref || out.is_ref;
                    out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                    return out;
                }
                for eff_prefix in eff_prefixes {
                    if let Some(mut out) = self.normalize_param_assoc_via_bounds(
                        eff_prefix,
                        assoc,
                        &bound_ty,
                        peeled,
                        subst,
                        impl_parent,
                        callee_generics,
                    ) {
                        out.is_ref = ty.is_ref || out.is_ref;
                        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                        return out;
                    }
                }
            } else if let Some(bounds) = self.param_env.bounds_by_param.get(prefix)
                && let Some(rhs) = bounds.iter().find_map(|b| {
                    b.assoc_bindings
                        .iter()
                        .find(|(k, _)| k == assoc)
                        .map(|(_, v)| v.clone())
                })
            {
                let mut out = rhs.substitute_params(subst);
                out.is_ref = ty.is_ref || out.is_ref;
                out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
                return out;
            }
        }

        let mut out = ty.clone();
        out.args = norm_args;
        out.assoc_bindings = norm_assoc;
        out
    }

    fn expand_expected_with_head(
        &mut self,
        expected: Option<&TypeExpr>,
        head: &str,
        min_args: usize,
    ) -> Option<TypeExpr> {
        expected.map(|e| {
            if e.head_name() == Some(head) && e.args.len() >= min_args {
                e.clone()
            } else {
                self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    e.clone(),
                )
            }
        })
    }

    fn infer_single_arg_or_expected(
        &mut self,
        arg_nodes: &[u32],
        exp_inner: Option<&TypeExpr>,
    ) -> TypeExpr {
        arg_nodes
            .first()
            .and_then(|&a| self.infer_expr(a, exp_inner))
            .map(|t| {
                if contains_wildcard(&t)
                    && let Some(ei) = exp_inner
                    && !contains_wildcard(ei)
                {
                    super::helpers::fill_wildcards(&t, ei)
                } else {
                    t
                }
            })
            .or_else(|| exp_inner.filter(|t| !contains_wildcard(t)).cloned())
            .unwrap_or_else(|| TypeExpr::simple("_"))
    }

    fn build_qual_self_ty_and_callee(
        &self,
        segs: &[&str],
        is_global: bool,
        qual_type_args: &[TypeExpr],
        defs: Vec<GlobalDefId>,
    ) -> (Option<TypeExpr>, Option<GlobalDefId>) {
        let qual_self_ty = if segs.len() >= 2 {
            let prefix: Vec<String> = segs[..segs.len() - 1]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            if prefix.len() == 1 && prefix[0] == "Self" {
                self.param_env.self_ty.clone()
            } else {
                let mut q = TypeExpr::from_path(prefix, is_global);
                q.args = qual_type_args.to_vec();
                Some(q)
            }
        } else {
            self.param_env.self_ty.clone()
        };
        let callee_def_opt = defs
            .iter()
            .copied()
            .find(|&d| {
                matches!(
                    self.session.resolver.def_kind(d, self.session.overlay),
                    Some(DefKind::Fn | DefKind::Struct | DefKind::Variant)
                )
            })
            .or_else(|| defs.into_iter().next());
        (qual_self_ty, callee_def_opt)
    }

    fn prebind_qual_self_ty_args(
        &mut self,
        st: &TypeExpr,
        stamped_st: &TypeExpr,
        qst: &TypeExpr,
        extra_param_names: &[String],
        init_subst: &mut FxHashMap<String, TypeExpr>,
    ) {
        let expanded_qst = self.session.expand_type_alias_in_scope(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            qst.clone(),
        );
        if !expanded_qst.args.is_empty() && (expanded_qst != *qst || !qst.args.is_empty()) {
            let unbound_alias_params = self.collect_unbound_alias_param_names(qst);
            let pset: FxHashSet<String> = extra_param_names.iter().cloned().collect();
            let mut alias_subst = FxHashMap::default();
            if unify_type_pattern(st, &expanded_qst, &pset, &mut alias_subst) {
                for (k, v) in alias_subst {
                    let is_identity = v.path.len() == 1 && !v.is_global && v.path[0] == k;
                    let mentions_unbound = unbound_alias_params
                        .iter()
                        .any(|u| type_expr_mentions_param(&v, u));
                    if !is_identity && !mentions_unbound {
                        init_subst.insert(k, v);
                    }
                }
                init_subst.insert("Self".to_owned(), stamped_st.substitute_params(init_subst));
            }
        }
    }
}

#[inline]
pub(super) fn is_std_or_common_collection_crate(name: &str) -> bool {
    matches!(
        name,
        "core" | "alloc" | "std" | "hashbrown" | "rustc_hash" | "indexmap" | "smallvec"
    )
}

fn stamp_trait_bounds_fn_sigs<F: Fn(&str) -> bool>(
    bounds: &mut [crate::sig::ParsedTraitBound],
    crate_id: u16,
    owner_mod: u32,
    is_tparam: &F,
) {
    for b in bounds {
        if let Some(ref mut ins) = b.fn_inputs {
            for t in ins {
                t.stamp_origin_with(crate_id, owner_mod, is_tparam);
            }
        }
        if let Some(ref mut out) = b.fn_output {
            out.stamp_origin_with(crate_id, owner_mod, is_tparam);
        }
    }
}
