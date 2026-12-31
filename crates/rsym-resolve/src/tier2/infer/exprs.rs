//! Expression type inference (`infer_expr`, blocks, paths, await, indexing, fields, binops).

use super::*;

impl<'a, 'r> FnInferCtx<'a, 'r> {
    /// Bidirectional expression type inference (`infer_expr`).
    pub(in crate::tier2) fn infer_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        if self.should_stop_infer() {
            return None;
        }
        let prev_uncertain = self.session.had_uncertain_norm();
        self.session.set_uncertain_norm(false);
        let kind = self.tree.nodes[nid as usize].kind;
        let result = match kind {
            SyntaxKind::BLOCK_EXPR => {
                let bty = self.infer_block(nid, expected);
                // Propagate single tail expression's display override through `{ expr }` blocks
                // (e.g. `let _v = { Vec::<Box<&(dyn Display + Sync)>>::new() };`).
                if (self.collect_inlays || self.cursor_tok_opt.is_some())
                    && !self.expr_display_overrides.contains_key(&nid)
                {
                    let container = self
                        .tree
                        .find_child(nid, SyntaxKind::STMT_LIST)
                        .unwrap_or(nid);
                    if let Some(last) = self.tree.non_attr_child_nodes(container).next_back() {
                        let inner_tail =
                            if self.tree.nodes[last as usize].kind == SyntaxKind::EXPR_STMT {
                                self.tree.first_non_attr_child(last).unwrap_or(last)
                            } else {
                                last
                            };
                        if let Some(ov) = self.expr_display_overrides.get(&inner_tail).cloned() {
                            self.expr_display_overrides.insert(nid, ov);
                        }
                        if let Some(fi) = self.expr_fn_items.get(&inner_tail).cloned() {
                            self.expr_fn_items.insert(nid, fi);
                        }
                    }
                }
                bty
            }
            SyntaxKind::STMT_LIST => self.infer_stmt_list(nid, expected),
            SyntaxKind::EXPR_STMT => {
                let inner = self.tree.first_non_attr_child(nid)?;
                let t = self.infer_expr(inner, expected);
                if let Some(ov) = self.expr_display_overrides.get(&inner).cloned() {
                    self.expr_display_overrides.insert(nid, ov);
                }
                if let Some(fi) = self.expr_fn_items.get(&inner).cloned() {
                    self.expr_fn_items.insert(nid, fi);
                }
                t
            }
            SyntaxKind::MACRO_EXPR => {
                let inner = self.tree.first_non_attr_child(nid)?;
                self.infer_expr(inner, expected)
            }
            SyntaxKind::PAREN_EXPR => {
                let inner = self.tree.first_non_attr_child(nid)?;
                let t = self.infer_expr(inner, expected);
                if let Some(ov) = self.expr_display_overrides.get(&inner).cloned() {
                    self.expr_display_overrides.insert(nid, ov);
                }
                if let Some(fi) = self.expr_fn_items.get(&inner).cloned() {
                    self.expr_fn_items.insert(nid, fi);
                }
                t
            }
            SyntaxKind::LITERAL => Some(self.infer_literal(nid, expected)),
            SyntaxKind::PATH_EXPR => self.infer_path_expr(nid, expected),
            SyntaxKind::TUPLE_EXPR => {
                let exp_elems = expected.filter(|e| e.is_tuple()).map(|e| e.args.as_slice());
                let mut elems = Vec::new();
                for (i, c) in self.tree.non_attr_child_nodes(nid).enumerate() {
                    let et = self
                        .infer_expr(c, exp_elems.and_then(|s| s.get(i)))
                        .unwrap_or_else(|| TypeExpr::simple("_"));
                    elems.push(et);
                }
                Some(TypeExpr::tuple(elems))
            }
            SyntaxKind::ARRAY_EXPR => {
                let exp_elem = unwrap_iter_item_expected(expected).or_else(|| {
                    expected
                        .filter(|e| e.is_slice())
                        .and_then(|e| e.args.first())
                });
                let has_semi = self.tree.nodes[nid as usize].children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON)
                });
                let kids: Vec<u32> = self.tree.non_attr_child_nodes(nid).collect();
                let mut elem_ty = None;
                let mut array_len: Option<u64> = None;
                if has_semi {
                    if let Some(&val_n) = kids.first() {
                        elem_ty = self.infer_expr(val_n, exp_elem);
                    }
                    if let Some(&len_n) = kids.get(1) {
                        self.infer_expr(len_n, Some(&TypeExpr::simple("usize")));
                        let len_txt = self.tree.node_text(self.src, len_n).trim();
                        if let Some(v) = eval_simple_const_u64(len_txt) {
                            array_len = Some(v);
                        } else if is_simple_ident(len_txt) {
                            self.array_len_labels.insert(nid, len_txt.to_owned());
                        }
                    }
                } else {
                    for &c in &kids {
                        let t = self.infer_expr(c, exp_elem);
                        if elem_ty.is_none() {
                            elem_ty = t;
                        }
                    }
                    array_len = Some(kids.len() as u64);
                }
                elem_ty
                    .or_else(|| exp_elem.cloned())
                    .or_else(|| kids.is_empty().then(|| TypeExpr::simple("_")))
                    .map(|e| {
                        let mut arr = TypeExpr::array(e, false);
                        arr.array_len = array_len;
                        arr
                    })
            }
            SyntaxKind::RANGE_EXPR => {
                let mut lhs_node: Option<u32> = None;
                let mut rhs_node: Option<u32> = None;
                let mut seen_dots = false;
                let mut inclusive = false;
                for ch in self.tree.nodes[nid as usize].children.clone() {
                    match ch {
                        Child::Tok(tid) => match self.tree.tokens[tid as usize].kind {
                            SyntaxKind::DOT2 => seen_dots = true,
                            SyntaxKind::DOT2EQ => {
                                seen_dots = true;
                                inclusive = true;
                            }
                            _ => {}
                        },
                        Child::Node(c) => {
                            if self.tree.nodes[c as usize].kind == SyntaxKind::ATTR {
                                continue;
                            }
                            if !seen_dots {
                                lhs_node.get_or_insert(c);
                            } else {
                                rhs_node.get_or_insert(c);
                            }
                        }
                    }
                }
                let exp_elem = expected
                    .filter(|e| {
                        matches!(
                            e.head_name(),
                            Some(
                                "Range"
                                    | "RangeInclusive"
                                    | "RangeFrom"
                                    | "RangeTo"
                                    | "RangeToInclusive"
                            )
                        )
                    })
                    .and_then(|e| e.args.first());
                let lhs_ty = lhs_node.and_then(|n| self.infer_expr(n, exp_elem));
                let rhs_exp = lhs_ty.as_ref().or(exp_elem);
                let rhs_ty = rhs_node.and_then(|n| self.infer_expr(n, rhs_exp));
                let elem_ty = match (lhs_ty, rhs_ty) {
                    (Some(l), Some(r)) => {
                        // Prefer explicit typed endpoint over default unsuffixed `i32` / `_`.
                        if l.head_name() == Some("_")
                            || (l.head_name() == Some("i32")
                                && r.head_name().is_some_and(|h| h != "i32" && h != "_"))
                        {
                            Some(r)
                        } else {
                            Some(l)
                        }
                    }
                    (Some(l), None) => Some(l),
                    (None, Some(r)) => Some(r),
                    (None, None) => None,
                };
                let (name, with_arg) = match (lhs_node.is_some(), rhs_node.is_some(), inclusive) {
                    (true, true, false) => ("Range", true),
                    (true, true, true) => ("RangeInclusive", true),
                    (true, false, _) => ("RangeFrom", true),
                    (false, true, false) => ("RangeTo", true),
                    (false, true, true) => ("RangeToInclusive", true),
                    (false, false, _) => ("RangeFull", false),
                };
                let mut rty = TypeExpr::from_path(
                    vec!["core".to_owned(), "ops".to_owned(), name.to_owned()],
                    false,
                );
                if with_arg {
                    rty.args = vec![elem_ty.unwrap_or_else(|| TypeExpr::simple("_"))];
                }
                Some(rty)
            }
            SyntaxKind::REF_EXPR => {
                let inner_node = self.tree.first_non_attr_child(nid)?;
                let is_mut = self.tree.nodes[nid as usize].children.iter().any(|c| {
                    matches!(*c, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::MUT_KW)
                });
                let exp_inner = expected.map(unref_ty);
                let mut inner_ty = self.infer_expr(inner_node, exp_inner.as_ref())?;
                inner_ty.push_outer_wrapper(if is_mut {
                    crate::sig::OuterWrapper::MutableRef
                } else {
                    crate::sig::OuterWrapper::SharedRef
                });
                Some(inner_ty)
            }
            SyntaxKind::PREFIX_EXPR => {
                let inner_node = self.tree.first_non_attr_child(nid)?;
                let star_tok =
                    self.tree.nodes[nid as usize]
                        .children
                        .iter()
                        .find_map(|c| match *c {
                            Child::Tok(tid)
                                if self.tree.tokens[tid as usize].kind == SyntaxKind::STAR =>
                            {
                                Some(tid)
                            }
                            _ => None,
                        });
                let inner_exp = if star_tok.is_some()
                    && let Some(exp) = expected
                    && !contains_wildcard(exp)
                    && exp.head_name() != Some("_")
                    && !is_expected_sentinel(exp)
                {
                    let mut ref_exp = exp.clone();
                    ref_exp.is_ref = true;
                    Some(ref_exp)
                } else {
                    None
                };
                let inner_ty = self.infer_expr(inner_node, inner_exp.as_ref())?;
                if let Some(stid) = star_tok {
                    // Cursor-only hover on `*` deref operator for custom `Deref` ADTs (`hover_deref`).
                    // `Deref` is a lang-item operator and does NOT require `use core::ops::Deref;` in scope!
                    if let Some((ctid, _)) = self.cursor_tok_opt
                        && ctid == stid
                        && !inner_ty.is_ref
                        && !inner_ty.is_raw_ptr
                        && !inner_ty.is_slice()
                    {
                        let unref_in = unref_ty(&inner_ty);
                        let ty_def = self
                            .session
                            .resolve_type_cached(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                &unref_in,
                            )
                            .map(|(_, d)| d);
                        let ty_head = ty_def
                            .and_then(|d| {
                                self.session
                                    .resolver
                                    .def_info(d, self.session.overlay)
                                    .map(|i| i.name)
                            })
                            .unwrap_or_else(|| unref_in.head_name().unwrap_or("").to_owned());
                        let deref_def = self
                            .session
                            .find_matching_trait_impl_override(
                                self.crate_id,
                                self.from_mod,
                                &self.param_env,
                                "Deref",
                                None,
                                &unref_in,
                                &unref_in,
                                ty_def,
                                &ty_head,
                                "deref",
                            )
                            .map(|(gid, _)| gid);
                        if let Some(mdef) = deref_def
                            && let Some(minfo) =
                                self.session.resolver.def_info(mdef, self.session.overlay)
                        {
                            let stok = self.tree.tokens[stid as usize];
                            self.tok_locals.insert(
                                stid,
                                (
                                    "*".to_owned(),
                                    TypeExpr::simple(minfo.signature.trim().to_owned()),
                                    stok.byte_start,
                                    stok.byte_end.saturating_sub(stok.byte_start),
                                ),
                            );
                        }
                    }
                    let chain = self.session.deref_chain(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &self.param_env,
                        &inner_ty,
                    );
                    chain.get(1).cloned().or(Some(inner_ty))
                } else {
                    Some(inner_ty)
                }
            }
            SyntaxKind::TRY_EXPR => {
                let inner_node = self.tree.first_non_attr_child(nid)?;
                let wrapped_exp = expected
                    .filter(|e| {
                        !contains_wildcard(e)
                            && e.head_name() != Some("_")
                            && !is_expected_sentinel(e)
                    })
                    .map(wrap_unwrap_expected);
                let mut inner_ty = self.infer_expr(inner_node, wrapped_exp.as_ref())?;
                if !(matches!(
                    inner_ty.head_name(),
                    Some("Option" | "ControlFlow" | "Poll")
                ) || (inner_ty.head_name() == Some("Result") && inner_ty.args.len() >= 2))
                {
                    inner_ty = self.expand_type_alias_with_origin(inner_ty);
                }
                // `core::ops::ControlFlow<B, C>` tries into its Continue type `C` (`args[1]` or `()`),
                // and `Poll<Result<T, E>>?` produces `Poll<T>`.
                let out_ty = inner_ty.peel_try_output();
                if let Some(inner_unres) = self.expr_unresolved_params.get(&inner_node).cloned() {
                    let kept: Vec<String> = inner_unres
                        .into_iter()
                        .filter(|p| type_expr_mentions_param(&out_ty, p))
                        .collect();
                    if !kept.is_empty() {
                        self.expr_unresolved_params.insert(nid, kept);
                    }
                }
                Some(out_ty)
            }
            SyntaxKind::AWAIT_EXPR => self.infer_await_expr(nid),
            SyntaxKind::INDEX_EXPR => self.infer_index_expr(nid),
            SyntaxKind::FIELD_EXPR => self.infer_field_expr(nid),
            SyntaxKind::RECORD_EXPR => self.infer_record_expr(nid, expected),
            SyntaxKind::CALL_EXPR => self.infer_call_expr(nid, expected),
            SyntaxKind::METHOD_CALL_EXPR => self.infer_method_call_expr(nid, expected),
            SyntaxKind::CLOSURE_EXPR => {
                let (exp_params, exp_ret) = match expected {
                    Some(exp) if exp.is_callable_sig() => (
                        (!exp.args.is_empty()).then(|| exp.args.clone()),
                        exp.callable_output().cloned(),
                    ),
                    Some(exp) => (None, exp.callable_output().cloned()),
                    None => (None, None),
                };
                let (is_async, params, ret) =
                    self.infer_closure_sig(nid, exp_params.as_deref(), exp_ret.as_ref());
                let c_ty = if is_async {
                    TypeExpr::async_closure(params, ret)
                } else if self.closure_moves_non_copy_local(nid) {
                    make_impl_fn_once(params, ret)
                } else if self.closure_mutates_captured_local(nid) {
                    make_impl_fn_mut(params, ret)
                } else {
                    TypeExpr::closure(params, ret)
                };
                // Cursor-only hover on closure `|` token (`hover_closure`).
                if let Some((ctid, _)) = self.cursor_tok_opt {
                    let ctok = self.tree.tokens[ctid as usize];
                    let cn = &self.tree.nodes[nid as usize];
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
                Some(c_ty)
            }
            SyntaxKind::IF_EXPR => self.infer_if_expr(nid, expected),
            SyntaxKind::MATCH_EXPR => self.infer_match_expr(nid, expected),
            SyntaxKind::FOR_EXPR => {
                self.infer_for_expr(nid);
                Some(TypeExpr::simple("()"))
            }
            SyntaxKind::WHILE_EXPR => {
                let prev_lb = self.loop_break_ty.take();
                let prev_le = self.loop_expected_ty.take();
                self.push_scope();
                for c in self.tree.child_nodes(nid) {
                    self.infer_expr(c, None);
                }
                self.pop_scope();
                self.loop_break_ty = prev_lb;
                self.loop_expected_ty = prev_le;
                Some(TypeExpr::simple("()"))
            }
            SyntaxKind::LOOP_EXPR => {
                // Cursor-only hover on loop/block label `'label:` (`hover_label`).
                if let Some((ctid, _)) = self.cursor_tok_opt {
                    let ctok = self.tree.tokens[ctid as usize];
                    if ctok.kind == SyntaxKind::LIFETIME_IDENT
                        && let Some(lbl) = self.tree.find_child(nid, SyntaxKind::LABEL)
                    {
                        let ln = &self.tree.nodes[lbl as usize];
                        if ctok.byte_start >= ln.byte_start && ctok.byte_end <= ln.byte_end {
                            let lname = self.tree.tok_text(self.src, ctid).to_owned();
                            self.tok_locals.insert(
                                ctid,
                                (
                                    lname.clone(),
                                    TypeExpr::simple(lname),
                                    ctok.byte_start,
                                    ctok.byte_end.saturating_sub(ctok.byte_start),
                                ),
                            );
                        }
                    }
                }
                if self.node_ends_before_active_range(nid)
                    && !self.node_mentions_unresolved_local(nid, false)
                {
                    let loop_txt = self.tree.node_text(self.src, nid);
                    if (self.closure_return_ty.is_none() || !loop_txt.contains("return"))
                        && !loop_has_value_break(loop_txt)
                    {
                        return Some(TypeExpr::simple(if loop_txt.contains("break") {
                            "()"
                        } else {
                            "!"
                        }));
                    }
                }
                let prev_lb = self.loop_break_ty.replace(None);
                let prev_le = std::mem::replace(&mut self.loop_expected_ty, expected.cloned());
                for c in self.tree.child_nodes(nid) {
                    self.infer_expr(c, None);
                }
                let captured = std::mem::replace(&mut self.loop_break_ty, prev_lb).flatten();
                self.loop_expected_ty = prev_le;
                captured.or_else(|| Some(TypeExpr::simple("!")))
            }
            SyntaxKind::LET_EXPR => {
                self.infer_let_expr(nid);
                Some(TypeExpr::simple("bool"))
            }
            SyntaxKind::CAST_EXPR => {
                let mut kids = self.tree.non_attr_child_nodes(nid);
                let src_ty = kids.next().and_then(|e| self.infer_expr(e, None));
                kids.next().and_then(|tn| {
                    let raw = self.tree.node_text(self.src, tn).trim();
                    if (self.collect_inlays || self.cursor_tok_opt.is_some())
                        && !raw.contains('_')
                        && (raw.contains("extern ")
                            || raw.contains("*const")
                            || raw.contains("*mut"))
                    {
                        let has_sized = self.has_sized_trait_in_world();
                        let fmt = format_raw_type_syntax_for_display(raw, has_sized);
                        if !fmt.is_empty() {
                            self.expr_display_overrides.insert(nid, fmt);
                        }
                    }
                    let mut parsed = parse_type_expr(raw)?;
                    if parsed.head_name() == Some("_") {
                        let ptr_wrapper = if parsed.effective_outer_wrapper()
                            == crate::sig::OuterWrapper::MutablePtr
                        {
                            crate::sig::OuterWrapper::MutablePtr
                        } else {
                            crate::sig::OuterWrapper::ConstPtr
                        };
                        if let Some(exp) = expected
                            && !contains_wildcard(exp)
                            && !is_expected_sentinel(exp)
                        {
                            if parsed.is_raw_ptr {
                                let mut out = unref_ty(exp);
                                out.push_outer_wrapper(ptr_wrapper);
                                return Some(out);
                            }
                            return Some(exp.clone());
                        }
                        if parsed.is_raw_ptr
                            && let Some(ref st) = src_ty
                            && !contains_wildcard(st)
                        {
                            let mut out = unref_ty(st);
                            out.push_outer_wrapper(ptr_wrapper);
                            return Some(out);
                        }
                    }
                    if contains_wildcard(&parsed)
                        && let Some(exp) = expected
                        && !contains_wildcard(exp)
                        && !is_expected_sentinel(exp)
                    {
                        parsed = fill_wildcards(&parsed, exp);
                    }
                    Some(parsed)
                })
            }
            SyntaxKind::BIN_EXPR => self.infer_bin_expr(nid),
            SyntaxKind::RETURN_EXPR => {
                let mut val_ty = None;
                let ret_exp = self.fn_expected_ret.clone();
                for c in self.tree.child_nodes(nid) {
                    if let Some(t) = self.infer_expr(c, ret_exp.as_ref())
                        && val_ty.is_none()
                    {
                        val_ty = Some(t);
                    }
                }
                if let Some(slot) = self.closure_return_ty.as_mut() {
                    merge_branch_ty(slot, val_ty.or_else(|| Some(TypeExpr::simple("()"))));
                }
                Some(TypeExpr::simple("!"))
            }
            SyntaxKind::BREAK_EXPR => {
                let mut val_ty = None;
                let break_exp = self.loop_expected_ty.clone();
                for c in self.tree.child_nodes(nid) {
                    let ck = self.tree.nodes[c as usize].kind;
                    if ck == SyntaxKind::LIFETIME || ck == SyntaxKind::ATTR {
                        continue;
                    }
                    if let Some(t) = self.infer_expr(c, break_exp.as_ref())
                        && val_ty.is_none()
                    {
                        val_ty = Some(t);
                    }
                }
                if let Some(slot) = self.loop_break_ty.as_mut() {
                    merge_branch_ty(slot, val_ty.or_else(|| Some(TypeExpr::simple("()"))));
                }
                Some(TypeExpr::simple("!"))
            }
            SyntaxKind::CONTINUE_EXPR => Some(TypeExpr::simple("!")),
            SyntaxKind::LET_STMT => {
                self.infer_let_stmt(nid);
                None
            }
            SyntaxKind::TOKEN_TREE | SyntaxKind::MACRO_CALL => {
                // If cursor sits on an identifier inside a function-body macro invocation
                // (e.g. `assert_eq!(x, 1)` or `matches!(x, Some(_))`), capture the active lexical binding!
                if self.cursor_macro_local.is_none()
                    && let Some((ctid, coff)) = self.cursor_tok_opt
                {
                    let n = &self.tree.nodes[nid as usize];
                    if n.byte_start != u32::MAX && coff >= n.byte_start && coff <= n.byte_end {
                        let ctok = self.tree.tokens[ctid as usize];
                        if matches!(ctok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
                            let prev_disqualifies = ctid > 0
                                && matches!(
                                    self.tree.tokens[(ctid - 1) as usize].kind,
                                    SyntaxKind::DOT | SyntaxKind::COLON2 | SyntaxKind::COLON
                                );
                            if !prev_disqualifies {
                                let cname = self.tree.tok_text(self.src, ctid);
                                if let Some(entry) = self.lookup_var(cname) {
                                    self.cursor_macro_local = Some((
                                        cname.to_owned(),
                                        entry.ty.clone(),
                                        entry.decl_start,
                                        entry.decl_len,
                                    ));
                                }
                            }
                        } else if ctok.kind == SyntaxKind::STRING {
                            // Implicit format_args! capture (`format_args!("{aaaaa}")`,
                            // `format_args!(r"{aaaaa}")`, wrapper macros `foo!(r"{aaaaa}")`):
                            let tok_txt = self.tree.tok_text(self.src, ctid);
                            let rel = coff.saturating_sub(ctok.byte_start) as usize;
                            if let Some(ident) = extract_format_arg_ident_at(tok_txt, rel)
                                && let Some(entry) = self.lookup_var(ident)
                            {
                                self.cursor_macro_local = Some((
                                    ident.to_owned(),
                                    entry.ty.clone(),
                                    entry.decl_start,
                                    entry.decl_len,
                                ));
                            }
                        }
                    }
                }
                for c in self.tree.child_nodes(nid) {
                    self.infer_expr(c, None);
                }
                if kind == SyntaxKind::MACRO_CALL
                    && let Some(pnode) = self.tree.find_child(nid, SyntaxKind::PATH)
                {
                    let mname = self.tree.node_text(self.src, pnode).trim();
                    let short = mname.rsplit("::").next().unwrap_or(mname);
                    // Check if a same-file `macro_rules! <short>` shadows/defines this invocation
                    // (e.g. `hover_ranged_macro_call`, `const_generic_negative_literal_macro_expansion`)!
                    if let Some(expanded_ty) =
                        self.try_infer_same_file_macro_call(nid, short, expected, 0)
                    {
                        Some(expanded_ty)
                    } else {
                        match short {
                            "vec" => {
                                let inferred_elem = expected
                                    .and_then(|e| {
                                        let ue = unref_ty(e);
                                        if ue.head_name() == Some("Vec") || ue.is_slice() {
                                            ue.args.first().cloned()
                                        } else {
                                            None
                                        }
                                    })
                                    .filter(|t| !contains_wildcard(t))
                                    .or_else(|| self.infer_vec_macro_elem(nid));
                                let elem_ty = if let Some(et) = inferred_elem {
                                    et
                                } else {
                                    self.expr_unresolved_params
                                        .insert(nid, vec![VEC_MACRO_ELEM_PLACEHOLDER.to_owned()]);
                                    TypeExpr::simple(VEC_MACRO_ELEM_PLACEHOLDER)
                                };
                                let mut v = TypeExpr::simple("Vec");
                                v.args = vec![elem_ty];
                                Some(v)
                            }
                            "ready" => self.infer_ready_macro(nid),
                            "pin" | "pin_mut" => {
                                self.infer_or_apply_pin_macro(nid, short == "pin_mut")
                            }
                            "addr_of" => self.infer_addr_of_macro(nid, false),
                            "addr_of_mut" => self.infer_addr_of_macro(nid, true),
                            "tri" | "ok" => self.infer_try_unwrap_macro(nid, short, false),
                            "uninterruptibly" => self.infer_try_unwrap_macro(nid, short, true),
                            "assert_ready" | "assert_ready_ok" | "assert_ready_err"
                            | "assert_pending" | "assert_ok" | "assert_err" => {
                                self.infer_assert_poll_result_macro(nid, short)
                            }
                            "json" => self.infer_known_crate_macro_type("serde_json", "Value"),
                            "expect" | "expect_file" => {
                                self.infer_known_crate_macro_type("expect_test", "Expect")
                            }
                            "join" | "try_join" => self.infer_join_macro(nid, short == "try_join"),
                            "select" => self.infer_select_macro(nid, expected),
                            "trace_span" | "debug_span" | "info_span" | "warn_span"
                            | "error_span" | "span" => {
                                self.infer_known_crate_macro_type("tracing", "Span")
                            }
                            "arg" => self.infer_known_crate_macro_type("clap", "Arg"),
                            "value_parser" => {
                                self.infer_known_crate_macro_type("clap", "ValueParser")
                            }
                            "str" => self.infer_snapbox_str_macro(),
                            "assert_data_eq" => self.infer_snapbox_unit_macro(),
                            "quote" | "quote_spanned" => self.infer_quote_macro(),
                            "parse_macro_input" => self.infer_parse_macro_input(nid),
                            "write" | "writeln" => {
                                if let Some(exp) = expected
                                    && exp.head_name() == Some("Result")
                                    && !contains_wildcard(exp)
                                {
                                    Some(exp.clone())
                                } else {
                                    Some(self.infer_write_macro_result(nid))
                                }
                            }
                            "debug" | "trace" | "info" | "warn" | "error" => {
                                Some(TypeExpr::simple("()"))
                            }
                            "format" => Some(TypeExpr::simple("String")),
                            "format_args" => Some(TypeExpr::from_path(
                                vec!["core".to_owned(), "fmt".to_owned(), "Arguments".to_owned()],
                                false,
                            )),
                            "cfg" | "matches" => Some(TypeExpr::simple("bool")),
                            "stringify" | "concat" | "env" | "include_str" | "file"
                            | "module_path" => {
                                let mut s = TypeExpr::simple("str");
                                s.is_ref = true;
                                Some(s)
                            }
                            "option_env" => {
                                let mut s = TypeExpr::simple("str");
                                s.is_ref = true;
                                let mut o = TypeExpr::simple("Option");
                                o.args = vec![s];
                                Some(o)
                            }
                            "include_bytes" => Some(TypeExpr::slice(TypeExpr::simple("u8"), true)),
                            "line" | "column" => Some(TypeExpr::simple("u32")),
                            "println" | "eprintln" | "print" | "eprint" | "assert"
                            | "assert_eq" | "assert_ne" | "debug_assert" | "debug_assert_eq"
                            | "debug_assert_ne" => Some(TypeExpr::simple("()")),
                            "panic" | "todo" | "unimplemented" | "unreachable"
                            | "compile_error" => Some(TypeExpr::simple("!")),
                            "dbg" => self.infer_dbg_macro(nid),
                            _ => self.try_infer_same_crate_macro_call(nid, mname),
                        }
                    }
                } else {
                    None
                }
            }
            _ => {
                for c in self.tree.child_nodes(nid) {
                    self.infer_expr(c, None);
                }
                None
            }
        };

        let mut this_uncertain = self.session.had_uncertain_norm();
        let mut inherited_cert = if this_uncertain {
            crate::tier2::InferCertainty::Uncertain
        } else {
            crate::tier2::InferCertainty::Verified
        };
        if matches!(
            kind,
            SyntaxKind::PAREN_EXPR
                | SyntaxKind::REF_EXPR
                | SyntaxKind::PREFIX_EXPR
                | SyntaxKind::TRY_EXPR
                | SyntaxKind::AWAIT_EXPR
                | SyntaxKind::INDEX_EXPR
                | SyntaxKind::FIELD_EXPR
        ) && let Some(inner_child) = self.tree.first_non_attr_child(nid)
        {
            let ic = self.expr_certainty_of(inner_child);
            if ic != crate::tier2::InferCertainty::Verified {
                this_uncertain = true;
                inherited_cert = inherited_cert.join(ic);
            }
        }
        if this_uncertain {
            let origin = if inherited_cert == crate::tier2::InferCertainty::Speculative {
                crate::tier2::InferOrigin::SpeculativeFallback
            } else {
                crate::tier2::InferOrigin::SolverNormalized
            };
            self.record_expr_certainty(nid, inherited_cert, origin);
        }
        // Restore `prev_uncertain` without leaking this subexpression's uncertainty into
        // unrelated sibling statements or expressions.
        self.session.set_uncertain_norm(prev_uncertain);
        if let Some(ref t) = result {
            self.expr_types.insert(nid, t.clone());
        }
        result
    }

    pub(in crate::tier2) fn infer_block(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let is_async = self.tree.nodes[nid as usize].children.iter().any(|c| {
            matches!(*c, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::ASYNC_KW)
        });
        let inner_expected = if is_async {
            expected.and_then(extract_future_output_binding)
        } else {
            expected.cloned()
        };
        let prev_ret_slot = if is_async {
            self.closure_return_ty.replace(None)
        } else {
            None
        };
        let prev_fn_ret = if is_async {
            Some(std::mem::replace(
                &mut self.fn_expected_ret,
                inner_expected.clone(),
            ))
        } else {
            None
        };
        let mut last_ty = None;
        self.push_scope();
        for c in self.tree.child_nodes(nid) {
            let ck = self.tree.nodes[c as usize].kind;
            if ck == SyntaxKind::STMT_LIST {
                last_ty = self.infer_stmt_list(c, inner_expected.as_ref());
            } else if ck != SyntaxKind::ATTR && ck != SyntaxKind::LABEL {
                last_ty = self.infer_expr(c, inner_expected.as_ref());
            }
        }
        self.pop_scope();
        if is_async {
            let captured = std::mem::replace(&mut self.closure_return_ty, prev_ret_slot).flatten();
            if let Some(prev) = prev_fn_ret {
                self.fn_expected_ret = prev;
            }
            if let Some(c) = captured
                && last_ty.as_ref().is_none_or(|t| {
                    t.head_name() == Some("!")
                        || (t.head_name() == Some("()") && c.head_name() != Some("()"))
                })
            {
                last_ty = Some(c);
            }
        }
        let eff_ty = last_ty.unwrap_or_else(|| TypeExpr::simple("()"));
        if is_async {
            Some(wrap_impl_future(eff_ty))
        } else {
            Some(eff_ty)
        }
    }

    pub(in crate::tier2) fn infer_stmt_list(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let kids: Vec<u32> = self.tree.child_nodes(nid).collect();
        // Register nested `fn`, `struct`, and `enum` items declared in this block scope before
        // walking statements (Rust allows referencing local helper types/functions anywhere in the block!).
        for &c in &kids {
            match self.tree.nodes[c as usize].kind {
                SyntaxKind::FN => {
                    if let Some(name_node) = self.tree.find_child(c, SyntaxKind::NAME)
                        && let Some(tid) = self.tree.first_ident_tok(name_node)
                    {
                        let fname = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid));
                        if !fname.is_empty() {
                            let hdr = extract_fn_header_text(self.tree, self.src, c);
                            let fsig = parse_fn_sig(&hdr);
                            if let Some(top) = self.local_fns.last_mut() {
                                top.insert(fname.to_owned(), fsig);
                            }
                            self.seen_local_fns.insert(fname.to_owned());
                        }
                    }
                }
                SyntaxKind::STRUCT | SyntaxKind::ENUM => {
                    if let Some(info) = self.parse_local_adt(c)
                        && let Some(top) = self.local_adts.last_mut()
                    {
                        top.insert(info.name.clone(), info);
                    }
                }
                SyntaxKind::IMPL => {
                    self.register_local_impl_fns(c);
                }
                SyntaxKind::CONST | SyntaxKind::STATIC => {
                    self.register_local_const_or_static(c);
                }
                _ => {}
            }
        }
        let mut tail_ty = None;
        for (i, &c) in kids.iter().enumerate() {
            if self.is_canceled() || self.infer_steps > self.infer_step_budget {
                break;
            }
            self.session.set_uncertain_norm(false);
            if self.node_starts_after_active_range(c) {
                if self.unresolved_tracked_count == 0 || self.backprop_extra_budget == 0 {
                    break;
                }
                if !self.node_mentions_unresolved_local(c, true) {
                    continue;
                }
                self.backprop_extra_budget = self.backprop_extra_budget.saturating_sub(1);
            }
            let ck = self.tree.nodes[c as usize].kind;
            let is_last = i + 1 == kids.len();
            match ck {
                SyntaxKind::LET_STMT => self.infer_let_stmt(c),
                SyntaxKind::EXPR_STMT => {
                    let has_semi = self.tree.nodes[c as usize].children.iter().any(|ch| {
                        matches!(*ch, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON)
                    });
                    if (!is_last || has_semi)
                        && (self.closure_return_ty.is_none()
                            || !self.tree.node_text(self.src, c).contains("return"))
                        && self.node_ends_before_active_range(c)
                    {
                        if !self.node_mentions_unresolved_local(c, false) {
                            // Even when skipping evaluation of a preceding statement before
                            // `active_range`, preserve `!` (Never) when the block's final
                            // statement syntactically diverges (`{ return ...; }`, `{ panic!(...); }`)
                            // so `match`/`if` branch merging never treats a diverging arm as `()`!
                            if is_last && self.expr_stmt_syntactically_diverges(c) {
                                tail_ty = Some(TypeExpr::simple("!"));
                            }
                            continue;
                        }
                        self.backprop_extra_budget = self.backprop_extra_budget.saturating_sub(1);
                    }
                    let t = self.infer_expr(c, if is_last && !has_semi { expected } else { None });
                    if is_last
                        && (!has_semi || t.as_ref().is_some_and(|ty| ty.head_name() == Some("!")))
                    {
                        tail_ty = t;
                    }
                }
                SyntaxKind::FN => {
                    // When collecting viewport inlay hints, also walk nested `fn` bodies so
                    // locals inside inner helper functions receive type hints (`shorten_iterator_hints`).
                    if self.collect_inlays && self.node_overlaps_active_range(c) {
                        self.push_scope();
                        self.bind_fn_params(c);
                        self.walk_fn_body_in_current_scope(c);
                        self.pop_scope();
                    }
                }
                SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::IMPL | SyntaxKind::TRAIT => {}
                _ => {
                    if !is_last
                        && (self.closure_return_ty.is_none()
                            || !self.tree.node_text(self.src, c).contains("return"))
                        && self.node_ends_before_active_range(c)
                    {
                        if !self.node_mentions_unresolved_local(c, false) {
                            continue;
                        }
                        self.backprop_extra_budget = self.backprop_extra_budget.saturating_sub(1);
                    }
                    let t = self.infer_expr(c, if is_last { expected } else { None });
                    if is_last {
                        tail_ty = t;
                    }
                }
            }
        }
        tail_ty
    }

    pub(in crate::tier2) fn infer_let_stmt(&mut self, nid: u32) {
        // Respect active `#[cfg(...)]` attributes on `let` statements so `def`/`hover` agree
        // with `refs` (never letting an inactive `#[cfg(not(unix))] let x = ...;` shadow an
        // active `#[cfg(unix)] let x = ...;`), while still allowing inference when the cursor
        // itself sits inside that inactive statement.
        let n = &self.tree.nodes[nid as usize];
        let cursor_inside = self.active_range.is_some_and(|(lo, hi)| {
            n.byte_start != u32::MAX && lo == hi && lo >= n.byte_start && lo <= n.byte_end
        });
        if !cursor_inside {
            let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
            let resolver = self.session.resolver;
            let crate_id = self.crate_id;
            let eval_cfg = |expr: &str| -> bool {
                let trimmed = expr.trim();
                if trimmed.is_empty() {
                    return true;
                }
                if let Some(active) = resolver.eval_world_cfg(crate_id, trimmed) {
                    return active;
                }
                if let Some(shard) = resolver.cache().get_shard(crate_id) {
                    let view = shard.view();
                    let world = resolver.cache().world();
                    for cid in 1..view.cfgs().len() {
                        let cid16 = cid as u16;
                        let shard_expr = view.cfg_expr(cid16);
                        if shard_expr == trimmed
                            || rsym_cfg::cfg_strs_equivalent(shard_expr, trimmed)
                        {
                            return world.is_cfg_active(crate_id, cid16);
                        }
                    }
                }
                fallback_cfg.eval_str(trimmed)
            };
            let (cfgs, _) =
                crate::locals::extract_node_cfg_exprs(self.tree, self.src, nid, Some(&eval_cfg));
            if cfgs.iter().any(|expr| !eval_cfg(expr)) {
                return;
            }
        }

        let mut pat = None;
        let mut ann_ty = None;
        let mut rhs = None;
        let mut let_else = None;
        let mut seen_colon = false;
        let mut seen_eq = false;

        for &ch in &self.tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) => match self.tree.tokens[tid as usize].kind {
                    SyntaxKind::COLON if !seen_eq => seen_colon = true,
                    SyntaxKind::EQ => seen_eq = true,
                    _ => {}
                },
                Child::Node(cid) => {
                    let ck = self.tree.nodes[cid as usize].kind;
                    if ck == SyntaxKind::ATTR {
                        continue;
                    }
                    if ck == SyntaxKind::LET_ELSE {
                        let_else = Some(cid);
                    } else if !seen_eq {
                        if !seen_colon && pat.is_none() {
                            pat = Some(cid);
                        } else if seen_colon && ann_ty.is_none() {
                            ann_ty = Some(cid);
                        }
                    } else if rhs.is_none() {
                        rhs = Some(cid);
                    }
                }
            }
        }

        let explicit_ty = ann_ty
            .and_then(|tn| parse_type_expr(self.tree.node_text(self.src, tn)))
            .map(|t| {
                if let Some(ref st) = self.param_env.self_ty {
                    t.substitute_self(st)
                } else {
                    t
                }
            });
        let has_complete_annotation = explicit_ty.as_ref().is_some_and(|t| !contains_wildcard(t));

        // Walk RHS BEFORE binding LHS pattern so Rust shadowing (`let x = x.next()`) works!
        // Skip walking RHS when an explicit complete type annotation is present AND the entire
        // `let` statement ends strictly before `active_range`!
        let skip_rhs = has_complete_annotation && self.node_ends_before_active_range(nid);
        // If the cursor/viewport overlaps the LHS pattern (`let foo = |...| { ... }`), widen
        // `active_range` to cover the RHS so multi-line closures/blocks compute their full type!
        let saved_range = self.active_range;
        if !skip_rhs
            && let (Some((min_b, max_b)), Some(p), Some(r)) = (saved_range, pat, rhs)
            && self.node_overlaps_active_range(p)
        {
            let r_end = self.tree.nodes[r as usize].byte_end;
            if r_end > max_b {
                self.active_range = Some((min_b, r_end));
            }
        }
        let rhs_ty = if skip_rhs {
            None
        } else {
            rhs.and_then(|r| self.infer_expr(r, explicit_ty.as_ref()))
        };
        self.active_range = saved_range;
        if !skip_rhs
            && let Some(le) = let_else
            && !self.node_ends_before_active_range(le)
            && !self.node_starts_after_active_range(le)
        {
            self.infer_expr(le, None);
        }

        let final_ty = match (explicit_ty, rhs_ty) {
            (Some(et), Some(rt)) if contains_wildcard(&et) => fill_wildcards(&et, &rt),
            (Some(et), _) if !contains_wildcard(&et) => et,
            (_, Some(rt)) => rt,
            (Some(et), None) => et,
            (None, None) => {
                // Deferred initialization (`let closure; closure = || ...;`): bind a trackable
                // placeholder so a later assignment statement refines this local & its inlay hint!
                if rhs.is_none()
                    && let Some(p) = pat
                    && self.tree.nodes[p as usize].kind == SyntaxKind::IDENT_PAT
                {
                    let track_fwd = self.node_overlaps_active_range(nid);
                    self.bind_pattern_with_unresolved(
                        p,
                        &TypeExpr::simple(UNINIT_LOCAL_PLACEHOLDER),
                        true,
                        &[UNINIT_LOCAL_PLACEHOLDER.to_owned()],
                        None,
                        track_fwd,
                    );
                }
                return;
            }
        };

        // Cursor-only hover on `_` in type annotation (`let x: _ = 0;`, `let x: (_,) = (0,);`).
        if let Some(tn) = ann_ty
            && let Some((ctid, _)) = self.cursor_tok_opt
        {
            let ctok = self.tree.tokens[ctid as usize];
            let an = &self.tree.nodes[tn as usize];
            if ctok.kind == SyntaxKind::UNDERSCORE
                && ctok.byte_start >= an.byte_start
                && ctok.byte_end <= an.byte_end
            {
                self.record_infer_type_hover(tn, &final_ty, ctid);
            }
        }

        // Only emit inlay hints when the user didn't already write a type annotation.
        let emit_inlay = !has_complete_annotation && ann_ty.is_none();

        let rhs_init_nid = rhs.map(|r| {
            if self.tree.nodes[r as usize].kind == SyntaxKind::MACRO_EXPR
                && let Some(inner) = self.tree.first_non_attr_child(r)
            {
                inner
            } else {
                r
            }
        });
        let rhs_unresolved: Vec<String> = if has_complete_annotation {
            Vec::new()
        } else {
            rhs_init_nid
                .and_then(|r| self.expr_unresolved_params.get(&r).cloned())
                .or_else(|| rhs.and_then(|r| self.expr_unresolved_params.get(&r).cloned()))
                .unwrap_or_default()
        };

        if let Some(p) = pat {
            if !rhs_unresolved.is_empty() {
                // Link `let tx2 = tx.clone();` / `let tx = tx.clone();` to the original local's
                // `init_expr_nid` so refining `tx2` (e.g. `tx2.send(v)`) also refines the original
                // `tx` AND tuple-destructured siblings like `rx` simultaneously!
                let cloned_origin_init = rhs_init_nid.and_then(|rn| {
                    if self.tree.nodes[rn as usize].kind == SyntaxKind::METHOD_CALL_EXPR
                        && let Some(nr) = self.tree.find_child(rn, SyntaxKind::NAME_REF)
                        && self.tree.node_text(self.src, nr).trim() == "clone"
                        && let Some(inner_recv) = self.tree.first_non_attr_child(rn)
                        && let Some(vname) =
                            super::extract_simple_local_name(self.tree, self.src, inner_recv)
                    {
                        self.lookup_var(&vname).and_then(|e| e.init_expr_nid)
                    } else {
                        None
                    }
                });
                let eff_init_nid = cloned_origin_init.or(rhs_init_nid);
                let track_fwd = self.node_overlaps_active_range(nid);
                self.bind_pattern_with_unresolved(
                    p,
                    &final_ty,
                    emit_inlay,
                    &rhs_unresolved,
                    eff_init_nid,
                    track_fwd,
                );
                if cloned_origin_init.is_some()
                    && let Some(clone_nid) = rhs_init_nid
                    && self.tree.nodes[p as usize].kind == SyntaxKind::IDENT_PAT
                    && let Some(name_node) = self.tree.find_child(p, SyntaxKind::NAME)
                    && let Some(tid) = self.tree.first_ident_tok(name_node)
                {
                    let bname = self.tree.tok_text(self.src, tid);
                    if let Some(scope) = self.scopes.last_mut()
                        && let Some(entry) = scope.get_mut(bname)
                    {
                        entry.ref_expr_nids.push(clone_nid);
                    }
                }
            } else {
                self.bind_pattern_with_unresolved(
                    p,
                    &final_ty,
                    emit_inlay,
                    &[],
                    rhs_init_nid,
                    false,
                );
            }
            // Propagate solver uncertainty / speculative fallback from an unannotated RHS through
            // the bound local so subsequent `x.field` / `x.method()` uses know `x` is non-strict.
            if !has_complete_annotation
                && let Some(r_nid) = rhs
                && self.expr_certainty_of(r_nid) != crate::tier2::InferCertainty::Verified
                && self.tree.nodes[p as usize].kind == SyntaxKind::IDENT_PAT
                && let Some(name_node) = self.tree.find_child(p, SyntaxKind::NAME)
                && let Some(tid) = self.tree.first_ident_tok(name_node)
            {
                let vname = self.tree.tok_text(self.src, tid);
                let r_cert = self.expr_certainty_of(r_nid);
                if let Some(e) = self.lookup_var(vname) {
                    let ds = e.decl_start;
                    self.uncertain_local_decls.insert(ds);
                    self.local_decl_certainty
                        .entry(ds)
                        .and_modify(|c| *c = c.join(r_cert))
                        .or_insert(r_cert);
                }
            }
            // Capture closure parameter names for call-site parameter inlay hints (`let clo = |a, b| ...; clo(1, 2);`).
            if let Some(r_nid) = rhs
                && self.tree.nodes[r_nid as usize].kind == SyntaxKind::CLOSURE_EXPR
                && self.tree.nodes[p as usize].kind == SyntaxKind::IDENT_PAT
                && let Some(name_node) = self.tree.find_child(p, SyntaxKind::NAME)
                && let Some(tid) = self.tree.first_ident_tok(name_node)
            {
                let vname = self.tree.tok_text(self.src, tid).to_owned();
                let cparams = extract_closure_param_names(self.tree, self.src, r_nid);
                self.set_local_closure_param_names(&vname, cparams);
            }
        }
    }

    pub(in crate::tier2) fn infer_let_expr(&mut self, nid: u32) {
        let mut pat = None;
        let mut seen_eq = false;
        let mut rhs = None;
        for &ch in &self.tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                    seen_eq = true;
                }
                Child::Node(cid) => {
                    if !seen_eq && pat.is_none() {
                        pat = Some(cid);
                    } else if seen_eq && rhs.is_none() {
                        rhs = Some(cid);
                    }
                }
                _ => {}
            }
        }
        let rhs_ty = rhs.and_then(|r| self.infer_expr(r, None));
        if let Some(p) = pat {
            if let Some(rt) = rhs_ty {
                self.bind_pattern(p, &rt, true);
            } else {
                self.bind_pattern_without_scrutinee(p, true);
            }
        }
    }

    /// True iff an `EXPR_STMT` unconditionally diverges (`return ...;`, `break ...;`,
    /// `continue;`, or `panic!/todo!/unreachable!/unimplemented!(...);`).
    fn expr_stmt_syntactically_diverges(&self, stmt_nid: u32) -> bool {
        let Some(inner) = self.tree.first_non_attr_child(stmt_nid) else {
            return false;
        };
        match self.tree.nodes[inner as usize].kind {
            SyntaxKind::RETURN_EXPR | SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR => true,
            SyntaxKind::MACRO_EXPR | SyntaxKind::MACRO_CALL => {
                let mnode = if self.tree.nodes[inner as usize].kind == SyntaxKind::MACRO_EXPR {
                    self.tree.first_non_attr_child(inner).unwrap_or(inner)
                } else {
                    inner
                };
                self.tree
                    .find_child(mnode, SyntaxKind::PATH)
                    .map(|p| {
                        let txt = self.tree.node_text(self.src, p).trim();
                        txt.rsplit("::").next().unwrap_or(txt)
                    })
                    .is_some_and(|nm| {
                        matches!(nm, "panic" | "todo" | "unreachable" | "unimplemented")
                    })
            }
            _ => false,
        }
    }

    pub(in crate::tier2) fn infer_if_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        // Scope `if let` bindings strictly to the condition + THEN branch, popping BEFORE `else`!
        let mut before_else: Vec<u32> = Vec::new();
        let mut after_else: Vec<u32> = Vec::new();
        let mut seen_else = false;
        for &ch in &self.tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::ELSE_KW => {
                    seen_else = true;
                }
                Child::Node(cid) => {
                    if self.tree.nodes[cid as usize].kind == SyntaxKind::ATTR {
                        continue;
                    }
                    if seen_else {
                        after_else.push(cid);
                    } else {
                        before_else.push(cid);
                    }
                }
                _ => {}
            }
        }

        let value_unused_after = self
            .active_range
            .is_some_and(|(_, max_b)| self.tree.nodes[nid as usize].byte_end >= max_b);
        let before_overlaps = before_else
            .iter()
            .any(|&c| self.node_overlaps_active_range(c));

        let has_else = !after_else.is_empty();
        let mut branch_ty = None;
        if !value_unused_after || before_overlaps || self.node_mentions_unresolved_local(nid, false)
        {
            self.push_scope();
            let mut cond_done = false;
            for c in before_else {
                let ck = self.tree.nodes[c as usize].kind;
                if !cond_done && ck != SyntaxKind::BLOCK_EXPR {
                    self.infer_expr(c, None);
                    cond_done = true;
                } else {
                    let t = self.infer_expr(c, expected);
                    merge_branch_ty(&mut branch_ty, t);
                }
            }
            self.pop_scope();
        }

        for c in after_else {
            if !self.node_overlaps_active_range(c)
                && !self.node_mentions_unresolved_local(c, false)
                && (value_unused_after
                    || branch_ty.as_ref().is_some_and(|t| branch_type_rank(t) >= 2))
            {
                continue;
            }
            let t = self.infer_expr(c, expected);
            merge_branch_ty(&mut branch_ty, t);
        }
        if !has_else
            && branch_ty
                .as_ref()
                .is_none_or(|t| t.head_name() == Some("!"))
        {
            return Some(TypeExpr::simple("()"));
        }
        branch_ty
    }

    pub(in crate::tier2) fn infer_match_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let mut kids = self
            .tree
            .child_nodes(nid)
            .filter(|&c| self.tree.nodes[c as usize].kind != SyntaxKind::ATTR);
        let scrutinee = kids.next()?;
        let scrutinee_ty = self.infer_expr(scrutinee, None);
        let arm_list =
            kids.find(|&c| self.tree.nodes[c as usize].kind == SyntaxKind::MATCH_ARM_LIST)?;
        let value_unused_after = self
            .active_range
            .is_some_and(|(_, max_b)| self.tree.nodes[nid as usize].byte_end >= max_b);
        let mut arm_ty = None;
        for arm in self.tree.child_nodes(arm_list) {
            if self.tree.nodes[arm as usize].kind != SyntaxKind::MATCH_ARM {
                continue;
            }
            if !self.node_overlaps_active_range(arm)
                && !self.node_mentions_unresolved_local(arm, false)
                && (value_unused_after || arm_ty.as_ref().is_some_and(|t| branch_type_rank(t) >= 2))
            {
                continue;
            }
            self.push_scope();
            let mut akids = self
                .tree
                .child_nodes(arm)
                .filter(|&c| self.tree.nodes[c as usize].kind != SyntaxKind::ATTR);
            if let Some(pat) = akids.next() {
                if let Some(ref sty) = scrutinee_ty {
                    self.bind_pattern(pat, sty, true);
                } else {
                    self.bind_pattern_without_scrutinee(pat, true);
                }
            }
            for rest in akids {
                let rk = self.tree.nodes[rest as usize].kind;
                if rk == SyntaxKind::MATCH_GUARD {
                    for g in self.tree.child_nodes(rest) {
                        self.infer_expr(g, None);
                    }
                } else {
                    let t = self.infer_expr(rest, expected);
                    merge_branch_ty(&mut arm_ty, t);
                }
            }
            self.pop_scope();
        }
        arm_ty
    }

    pub(in crate::tier2) fn infer_for_expr(&mut self, nid: u32) {
        let mut kids: Vec<u32> = self
            .tree
            .child_nodes(nid)
            .filter(|&c| {
                !matches!(
                    self.tree.nodes[c as usize].kind,
                    SyntaxKind::ATTR | SyntaxKind::LABEL
                )
            })
            .collect();
        let body = kids.pop();
        let pat = kids.first().copied();
        let iter_expr = kids.get(1).copied();

        let iter_ty = iter_expr.and_then(|ie| self.infer_expr(ie, None));
        let elem_ty = iter_ty.and_then(|it| self.resolve_into_iterator_item(&it));

        let prev_lb = self.loop_break_ty.take();
        let prev_le = self.loop_expected_ty.take();
        self.push_scope();
        if let (Some(p), Some(et)) = (pat, elem_ty) {
            self.bind_pattern(p, &et, true);
        }
        if let Some(b) = body {
            self.infer_expr(b, None);
        }
        self.pop_scope();
        self.loop_break_ty = prev_lb;
        self.loop_expected_ty = prev_le;
    }

    /// Lightweight zero-reparse element type inference for `vec![elem, ...]` and `dbg!(expr)`.
    pub(super) fn infer_vec_macro_elem(&mut self, macro_nid: u32) -> Option<TypeExpr> {
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = raw
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .or_else(|| raw.strip_prefix('(').and_then(|s| s.strip_suffix(')')))
            .or_else(|| raw.strip_prefix('{').and_then(|s| s.strip_suffix('}')))?
            .trim();
        if inner.is_empty() {
            return None;
        }
        let first = extract_first_macro_item(inner)?;
        self.infer_macro_snippet_type(first)
    }

    pub(super) fn infer_macro_snippet_type(&mut self, snippet: &str) -> Option<TypeExpr> {
        let s = snippet.trim();
        if s.is_empty() {
            return None;
        }
        if s == "()" {
            return Some(TypeExpr::simple("()"));
        }
        if let Some(inner_tup) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
            && inner_tup.contains(',')
        {
            let mut elems = Vec::new();
            let mut ok = true;
            let mut depth = 0i32;
            let mut start = 0usize;
            for (idx, b) in inner_tup.bytes().enumerate() {
                match b {
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' | b'}' => depth = (depth - 1).max(0),
                    b',' if depth == 0 => {
                        let part = inner_tup[start..idx].trim();
                        if !part.is_empty() {
                            if let Some(et) = self.infer_macro_snippet_type(part) {
                                elems.push(et);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        start = idx + 1;
                    }
                    _ => {}
                }
            }
            if ok {
                let tail = inner_tup[start..].trim();
                if !tail.is_empty() {
                    if let Some(et) = self.infer_macro_snippet_type(tail) {
                        elems.push(et);
                    } else {
                        ok = false;
                    }
                }
            }
            if ok && !elems.is_empty() {
                return Some(TypeExpr::tuple(elems));
            }
        }
        if let Some(rest) = s.strip_prefix("&mut ") {
            let mut inner = self.infer_macro_snippet_type(rest)?;
            inner.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
            return Some(inner);
        }
        if let Some(rest) = s.strip_prefix('&') {
            let mut inner = self.infer_macro_snippet_type(rest)?;
            inner.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
            return Some(inner);
        }
        if let Some(lit) = infer_literal_str(s) {
            return Some(lit);
        }
        if s.starts_with("format!") {
            return Some(TypeExpr::simple("String"));
        }
        if s.starts_with("String::from(")
            || s.ends_with(".to_string()")
            || s.ends_with(".to_owned()")
                && (s.starts_with('"') || s.starts_with("r\"") || s.starts_with("r#"))
        {
            return Some(TypeExpr::simple("String"));
        }
        if s.starts_with("PathBuf::from(") {
            return Some(TypeExpr::simple("PathBuf"));
        }
        if s.starts_with("OsString::from(") {
            return Some(TypeExpr::simple("OsString"));
        }
        if let Some(inner) = s.strip_prefix("Some(").and_then(|r| r.strip_suffix(')')) {
            let it = self.infer_macro_snippet_type(inner)?;
            let mut opt = TypeExpr::simple("Option");
            opt.args = vec![it];
            return Some(opt);
        }
        // Simple local variable identifier?
        if is_simple_ident(s)
            && let Some(entry) = self.lookup_var(s)
        {
            return Some(entry.ty.clone());
        }
        // Struct literal `Foo { ... }`?
        if let Some(brace) = s.find('{')
            && s.ends_with('}')
        {
            let head_str = s[..brace].trim();
            if let Some(pt) = parse_type_expr(head_str)
                && let Some((_, def_id)) = self.session.resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &pt,
                )
                && let Some(info) = self.session.resolver.def_info(def_id, self.session.overlay)
            {
                if info.kind == DefKind::Struct {
                    return Some(pt);
                }
                if info.kind == DefKind::Variant
                    && let Some(pid) = info.parent_def
                    && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
                {
                    return Some(TypeExpr::simple(pinfo.name));
                }
            }
        }
        // Constructor call `Foo::new(...)` or `Enum::Variant(...)` or `TupleStruct(...)`?
        if let Some(lparen) = s.find('(')
            && s.ends_with(')')
        {
            let callee = s[..lparen].trim();
            if let Some(pt) = parse_type_expr(callee) {
                let segs: Vec<&str> = pt.path.iter().map(String::as_str).collect();
                let defs = self.session.resolve_path_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &segs,
                    pt.is_global,
                );
                let first_def = defs
                    .iter()
                    .copied()
                    .find(|&d| {
                        matches!(
                            self.session.resolver.def_kind(d, self.session.overlay),
                            Some(DefKind::Fn | DefKind::Struct | DefKind::Variant)
                        )
                    })
                    .or_else(|| defs.into_iter().next());
                if let Some(d) = first_def
                    && let Some(info) = self.session.resolver.def_info(d, self.session.overlay)
                {
                    match info.kind {
                        DefKind::Struct => return Some(TypeExpr::simple(info.name)),
                        DefKind::Variant => {
                            if let Some(pid) = info.parent_def
                                && let Some(pinfo) =
                                    self.session.resolver.def_info(pid, self.session.overlay)
                            {
                                return Some(TypeExpr::simple(pinfo.name));
                            }
                        }
                        DefKind::Fn => {
                            let fsig = parse_fn_sig(&info.signature);
                            if let Some(mut rty) = fsig.ret_ty {
                                if segs.len() >= 2 {
                                    let owner = TypeExpr::from_path(
                                        pt.path[..pt.path.len() - 1].to_vec(),
                                        pt.is_global,
                                    );
                                    rty = rty.substitute_self(&owner);
                                }
                                if !contains_wildcard(&rty)
                                    && rty.head_name() != Some("Self")
                                    && fsig.generics.type_params.is_empty()
                                {
                                    return Some(rty);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        // Path resolving to const / static / unit enum variant (`MyEnum::A`, `MAX_LEN`)
        if let Some(pt) = parse_type_expr(s)
            && !pt.path.is_empty()
            && pt.path.iter().all(|seg| is_simple_ident(seg))
        {
            if pt.path.len() == 2
                && !pt.is_global
                && let Some(cty) = primitive_assoc_const_type(&pt.path[0], &pt.path[1])
            {
                return Some(cty);
            }
            let defs = self.session.resolve_type_all_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                &pt,
            );
            if let Some(d) = defs.into_iter().find(|&d| {
                matches!(
                    self.session.resolver.def_kind(d, self.session.overlay),
                    Some(DefKind::Const | DefKind::Static | DefKind::Variant)
                )
            }) && let Some(info) = self.session.resolver.def_info(d, self.session.overlay)
            {
                match info.kind {
                    DefKind::Const | DefKind::Static => {
                        let mut ty = parse_field_type(&info.signature)?;
                        if d.crate_id != self.crate_id || info.owner_mod != self.from_mod {
                            ty.stamp_origin_with(d.crate_id, info.owner_mod, &|_| false);
                        }
                        return Some(ty);
                    }
                    DefKind::Variant => {
                        if let Some(pid) = info.parent_def
                            && let Some(pinfo) =
                                self.session.resolver.def_info(pid, self.session.overlay)
                        {
                            let mut ty = TypeExpr::simple(pinfo.name);
                            if pid.crate_id != self.crate_id || pinfo.owner_mod != self.from_mod {
                                ty.origin = Some((pid.crate_id, pinfo.owner_mod));
                            }
                            return Some(ty);
                        }
                    }
                    _ => {}
                }
            }
        }
        None
    }

    pub(in crate::tier2) fn infer_literal(
        &self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> TypeExpr {
        let txt = self.tree.node_text(self.src, nid).trim();
        if txt == "true" || txt == "false" {
            return TypeExpr::simple("bool");
        }
        if txt.starts_with("b'") {
            return TypeExpr::simple("u8");
        }
        if txt.starts_with('\'') {
            return TypeExpr::simple("char");
        }
        if txt.starts_with("b\"") || txt.starts_with("br\"") || txt.starts_with("br#") {
            return TypeExpr::slice(TypeExpr::simple("u8"), true);
        }
        if txt.starts_with('"') || txt.starts_with("r\"") || txt.starts_with("r#") {
            let mut s = TypeExpr::simple("str");
            s.is_ref = true;
            return s;
        }
        if let Some(suf) = crate::std_tables::parse_numeric_literal_suffix(txt) {
            return TypeExpr::simple(suf);
        }
        let is_hex_bin_oct = txt.starts_with("0x")
            || txt.starts_with("0X")
            || txt.starts_with("0b")
            || txt.starts_with("0B")
            || txt.starts_with("0o")
            || txt.starts_with("0O");
        if txt.contains('.') || (!is_hex_bin_oct && (txt.contains('e') || txt.contains('E'))) {
            if let Some(exp) = expected
                && !exp.is_ref
                && !exp.is_raw_ptr
                && exp
                    .head_name()
                    .is_some_and(crate::std_tables::is_float_prim_ext)
            {
                return exp.clone();
            }
            return TypeExpr::simple("f64");
        }
        if let Some(exp) = expected
            && !exp.is_ref
            && !exp.is_raw_ptr
            && exp.head_name().is_some_and(crate::std_tables::is_int_prim)
        {
            return exp.clone();
        }
        TypeExpr::simple("i32")
    }

    pub(in crate::tier2) fn infer_path_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let path_node = self.tree.find_child(nid, SyntaxKind::PATH)?;
        // Single-segment relative path? Check local variables FIRST!
        if self.tree.find_child(path_node, SyntaxKind::PATH).is_none()
            && let Some(seg) = self.tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)
            && let Some(tid) = self.tree.first_ident_tok(seg)
        {
            let name = self.tree.tok_text(self.src, tid).to_owned();
            if let Some(entry) = self.lookup_var(&name).cloned() {
                if !entry.unresolved_params.is_empty()
                    && let Some(exp) = expected
                {
                    let param_set: FxHashSet<String> =
                        entry.unresolved_params.iter().cloned().collect();
                    let mut backprop = FxHashMap::default();
                    let unref_e = unref_ty(&entry.ty);
                    let unref_exp = unref_ty(exp);
                    let mut matched =
                        unify_type_pattern(&unref_e, &unref_exp, &param_set, &mut backprop);
                    if !matched || backprop.is_empty() {
                        // Retry after expanding type aliases (e.g. `FxHashMap<String, TypeExpr>` ->
                        // `HashMap<String, TypeExpr, FxBuildHasher>`) so `FxHashMap::default()`
                        // back-propagates cleanly through `&mut FxHashMap<K, V>` call arguments!
                        let exp_expanded = self.session.expand_type_alias_in_scope(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            unref_exp.clone(),
                        );
                        let e_expanded = self.session.expand_type_alias_in_scope(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            unref_e.clone(),
                        );
                        if exp_expanded != unref_exp || e_expanded != unref_e {
                            backprop.clear();
                            matched = unify_type_pattern(
                                &e_expanded,
                                &exp_expanded,
                                &param_set,
                                &mut backprop,
                            );
                        }
                    }
                    if matched && !backprop.is_empty() {
                        self.refine_local_var(&name, &backprop);
                    }
                }
                let final_ty = self
                    .lookup_var(&name)
                    .map(|e| e.ty.clone())
                    .unwrap_or(entry.ty);
                // Record this `PATH_EXPR` node id on the local while it still has unresolved
                // generic placeholders so a subsequent `.push(...)`/`.insert(...)` updates this
                // expression's recorded type in `expr_types` AND unblocks dependent parents!
                let mut reg_keys: Vec<String> = Vec::new();
                for scope in self.scopes.iter_mut().rev() {
                    if let Some(e) = scope.get_mut(&name) {
                        if !e.unresolved_params.is_empty() {
                            if e.ref_expr_nids.len() < 32 {
                                e.ref_expr_nids.push(nid);
                            }
                            let prefix = e.init_expr_nid.unwrap_or(e.decl_start);
                            for up in &e.unresolved_params {
                                reg_keys.push(format!("{prefix}:{up}"));
                            }
                        }
                        break;
                    }
                }
                if !reg_keys.is_empty() {
                    let parent = self.tree.nodes[nid as usize].parent;
                    let dep_nid = if parent != u32::MAX
                        && (parent as usize) < self.tree.nodes.len()
                        && matches!(
                            self.tree.nodes[parent as usize].kind,
                            SyntaxKind::METHOD_CALL_EXPR
                                | SyntaxKind::FIELD_EXPR
                                | SyntaxKind::TRY_EXPR
                                | SyntaxKind::AWAIT_EXPR
                                | SyntaxKind::INDEX_EXPR
                        ) {
                        parent
                    } else {
                        nid
                    };
                    for rk in &reg_keys {
                        self.register_placeholder_dependent(rk, dep_nid);
                    }
                }
                if let Some(&dc) = self.local_decl_certainty.get(&entry.decl_start) {
                    let origin = if dc == crate::tier2::InferCertainty::Speculative {
                        crate::tier2::InferOrigin::SpeculativeFallback
                    } else {
                        crate::tier2::InferOrigin::SolverNormalized
                    };
                    self.record_expr_certainty(nid, dc, origin);
                } else if self.uncertain_local_decls.contains(&entry.decl_start) {
                    self.record_expr_certainty(
                        nid,
                        crate::tier2::InferCertainty::Uncertain,
                        crate::tier2::InferOrigin::SolverNormalized,
                    );
                }
                self.tok_locals.insert(
                    tid,
                    (name, final_ty.clone(), entry.decl_start, entry.decl_len),
                );
                if let Some(ov) = self.decl_display_overrides.get(&entry.decl_start).cloned() {
                    self.expr_display_overrides.insert(nid, ov);
                }
                return Some(final_ty);
            }
            if name == "None" {
                if let Some(exp) = expected
                    && exp.head_name() == Some("Option")
                {
                    return Some(exp.clone());
                }
                self.expr_unresolved_params
                    .insert(nid, vec![NONE_ELEM_PLACEHOLDER.to_owned()]);
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![TypeExpr::simple(NONE_ELEM_PLACEHOLDER)];
                return Some(opt);
            }
            if let Some(fsig) = self.lookup_local_fn(&name) {
                let params: Vec<TypeExpr> = fsig.params.into_iter().map(|(_, t)| t).collect();
                let ret = fsig.ret_ty.map(|r| {
                    if fsig.is_async {
                        wrap_impl_future(r)
                    } else {
                        r
                    }
                });
                return Some(TypeExpr::fn_ptr(params, ret));
            }
        }
        let path_txt = self.tree.node_text(self.src, path_node);
        // Type any literal sub-expressions inside const-generic arguments (`ArrayVisitor::<[T; 0]>`, `Const::<1>`).
        self.infer_const_arg_literals(path_node);
        // Handle turbofish-qualified associated method values (`HashMap::<_, u64>::ne`) BEFORE
        // `parse_type_expr` (which stops after `::<_, u64>` and drops trailing `::ne`)!
        if (self.collect_inlays || self.cursor_tok_opt.is_some())
            && let Some(qual_path) = self.tree.find_child(path_node, SyntaxKind::PATH)
            && let Some(tail_seg) = self.tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)
            && let Some(mtid) = self.tree.first_ident_tok(tail_seg)
        {
            let qtxt = self.tree.node_text(self.src, qual_path).trim();
            if qtxt.contains("::<") {
                let mname = self.tree.tok_text(self.src, mtid);
                if let Some(owner_ty) = parse_type_expr(qtxt)
                    && let Some(fn_ty) =
                        self.try_infer_qualified_method_value(nid, &owner_ty, mname)
                {
                    return Some(fn_ty);
                }
            }
        }
        let mut parsed = parse_type_expr(path_txt)?;
        // Preserve const-generic literal arguments (`Const::<1>`, `Const::<-1>`, `Const::<true>`, `Const::<'🦀'>`)
        // from the AST `GENERIC_ARG_LIST` when `parse_type_expr` omitted non-type `CONST_ARG`s!
        let ast_const_args = self.extract_path_const_or_type_args(path_node);
        if !ast_const_args.is_empty() && parsed.args.len() < ast_const_args.len() {
            parsed.args = ast_const_args;
        }
        // Check function-local unit/tuple struct or enum variant definitions first!
        if !parsed.is_global {
            if parsed.path.len() == 1
                && let Some(ladt) = self.lookup_local_adt(&parsed.path[0])
            {
                let mut out = TypeExpr::simple(ladt.name.clone());
                out.args = parsed.args.clone();
                if ladt.is_tuple_struct {
                    let mut subst = FxHashMap::default();
                    for (gp, arg) in ladt.type_params.iter().zip(parsed.args.iter()) {
                        subst.insert(gp.clone(), arg.clone());
                    }
                    let field_strs: Vec<String> = ladt
                        .tuple_fields
                        .iter()
                        .map(|ft| ft.substitute_params(&subst).display_string())
                        .collect();
                    let gargs: Vec<String> = parsed
                        .args
                        .iter()
                        .map(format_type_replacing_wildcards)
                        .collect();
                    let gpart = if gargs.is_empty() {
                        String::new()
                    } else {
                        format!("<{}>", gargs.join(", "))
                    };
                    let ret_str = format!("{}{gpart}", ladt.name);
                    self.expr_display_overrides.insert(
                        nid,
                        format!(
                            "fn {}{gpart}({}) -> {ret_str}",
                            ladt.name,
                            field_strs.join(", ")
                        ),
                    );
                }
                return Some(out);
            }
            if parsed.path.len() == 2
                && let Some(ladt) = self.lookup_local_adt(&parsed.path[0])
                && ladt.is_enum
                && ladt.variants.iter().any(|(vn, _, _)| vn == &parsed.path[1])
            {
                return Some(TypeExpr::simple(ladt.name));
            }
            if parsed.path.len() == 1
                && let Some(fsig) = self.lookup_local_fn(&parsed.path[0])
            {
                let mut subst = FxHashMap::default();
                for (gp, arg) in fsig.generics.type_params.iter().zip(parsed.args.iter()) {
                    if !contains_wildcard(arg) {
                        subst.insert(gp.name.clone(), arg.clone());
                    }
                }
                let params: Vec<TypeExpr> = fsig
                    .params
                    .iter()
                    .map(|(_, t)| t.substitute_params(&subst))
                    .collect();
                let ret = match fsig.ret_ty {
                    Some(r) => {
                        let out = r.substitute_params(&subst);
                        Some(if fsig.is_async {
                            wrap_impl_future(out)
                        } else {
                            out
                        })
                    }
                    None if fsig.is_async => Some(wrap_impl_future(TypeExpr::simple("()"))),
                    None => None,
                };
                return Some(TypeExpr::fn_ptr(params, ret));
            }
        }
        let defs = self.session.resolve_type_all_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &parsed,
        );
        let first_opt = defs
            .iter()
            .copied()
            .find(|&d| {
                matches!(
                    self.session.resolver.def_kind(d, self.session.overlay),
                    Some(
                        DefKind::Const
                            | DefKind::Static
                            | DefKind::Variant
                            | DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::Fn
                    )
                )
            })
            .or_else(|| defs.into_iter().next());
        let Some(first) = first_opt else {
            // Qualified trait default method value (`HashMap::<_, u64>::ne` -> `PartialEq::ne`):
            // when `Type::<Args>::method` fails direct path lookup, probe `method` on `Type<Args>`!
            if parsed.path.len() >= 2 {
                let mname = parsed.path.last().unwrap().as_str();
                let mut owner_ty = TypeExpr::from_path(
                    parsed.path[..parsed.path.len() - 1].to_vec(),
                    parsed.is_global,
                );
                // Extract turbofish args from the qualifier segment (e.g. `HashMap::<_, u64>::ne`).
                if let Some(qual_path) = self.tree.find_child(path_node, SyntaxKind::PATH) {
                    let qtxt = self.tree.node_text(self.src, qual_path);
                    if let Some(qparsed) = parse_type_expr(qtxt)
                        && !qparsed.args.is_empty()
                    {
                        owner_ty.args = qparsed.args;
                    }
                }
                if let Some(fn_ty) = self.try_infer_qualified_method_value(nid, &owner_ty, mname) {
                    return Some(fn_ty);
                }
            }
            if parsed.path.len() == 2
                && !parsed.is_global
                && let Some(cty) = primitive_assoc_const_type(&parsed.path[0], &parsed.path[1])
            {
                return Some(cty);
            }
            // Same-file or parent-module `thread_local! { static NAME: Ty = ... }` /
            // `tokio_thread_local! { static NAME: Ty = ... }` -> `std::thread::LocalKey<Ty>`!
            if parsed.path.len() == 1
                && !parsed.is_global
                && let Some(tl_ty) = self
                    .find_same_file_thread_local_type(&parsed.path[0])
                    .or_else(|| {
                        self.session.resolve_parent_module_thread_local(
                            self.crate_id,
                            self.from_mod,
                            &parsed.path[0],
                        )
                    })
            {
                return Some(tl_ty);
            }
            return None;
        };
        let info = self
            .session
            .resolver
            .def_info(first, self.session.overlay)?;
        match info.kind {
            DefKind::Const | DefKind::Static => {
                let mut ty = parse_field_type(&info.signature)?;
                if first.crate_id != self.crate_id || info.owner_mod != self.from_mod {
                    ty.stamp_origin_with(first.crate_id, info.owner_mod, &|name| name == "Self");
                }
                // Substitute `Self` on associated constants (`Point::ORIGIN: Self` -> `Point`).
                if ty.display_string().contains("Self") {
                    let owner_ty = if parsed.path.len() >= 2 {
                        let mut q = TypeExpr::from_path(
                            parsed.path[..parsed.path.len() - 1].to_vec(),
                            parsed.is_global,
                        );
                        q.args = parsed.args;
                        Some(q)
                    } else if let Some(parent) = info.parent_def
                        && let Some(pinfo) =
                            self.session.resolver.def_info(parent, self.session.overlay)
                        && pinfo.kind == DefKind::Impl
                    {
                        let hdr = crate::sig::parse_impl_header(&pinfo.signature);
                        parse_type_expr(&hdr.self_type_display)
                    } else {
                        None
                    };
                    if let Some(self_ty) = owner_ty {
                        let mut map = FxHashMap::default();
                        map.insert("Self".to_owned(), self_ty);
                        ty = ty.substitute_params(&map);
                    }
                }
                Some(ty)
            }
            DefKind::Struct | DefKind::Enum | DefKind::Union => {
                if (self.collect_inlays || self.cursor_tok_opt.is_some())
                    && info.kind == DefKind::Struct
                    && info.signature.contains('(')
                {
                    let (pg, tuple_fields) = parse_adt_generics_and_tuple_fields(&info.signature);
                    let mut subst = FxHashMap::default();
                    for (i, gp) in pg.type_params.iter().enumerate() {
                        if let Some(arg) = parsed.args.get(i) {
                            subst.insert(gp.name.clone(), arg.clone());
                        } else if let Some(ref def) = gp.default {
                            subst.insert(gp.name.clone(), def.substitute_params(&subst));
                        }
                    }
                    let field_strs: Vec<String> = tuple_fields
                        .iter()
                        .map(|ft| format_type_replacing_wildcards(&ft.substitute_params(&subst)))
                        .collect();
                    let gargs: Vec<String> = parsed
                        .args
                        .iter()
                        .map(format_type_replacing_wildcards)
                        .collect();
                    let gpart = if gargs.is_empty() {
                        String::new()
                    } else {
                        format!("<{}>", gargs.join(", "))
                    };
                    let ret_str = format!("{}{gpart}", info.name);
                    self.expr_display_overrides.insert(
                        nid,
                        format!(
                            "fn {}{gpart}({}) -> {ret_str}",
                            info.name,
                            field_strs.join(", ")
                        ),
                    );
                }
                if let Some(exp) = expected
                    && exp.head_name() == Some(info.name.as_str())
                {
                    return Some(exp.clone());
                }
                Some(parsed)
            }
            DefKind::Variant => {
                if let Some(parent) = info.parent_def
                    && let Some(pinfo) =
                        self.session.resolver.def_info(parent, self.session.overlay)
                {
                    if let Some(exp) = expected
                        && exp.head_name() == Some(pinfo.name.as_str())
                    {
                        return Some(exp.clone());
                    }
                    return Some(TypeExpr::simple(pinfo.name));
                }
                None
            }
            DefKind::Fn => {
                let fsig = parse_fn_sig(&info.signature);
                let mut subst = FxHashMap::default();
                let mut qual_self_disp: Option<String> = None;
                if parsed.path.len() >= 2 {
                    let mut owner = TypeExpr::from_path(
                        parsed.path[..parsed.path.len() - 1].to_vec(),
                        parsed.is_global,
                    );
                    if let Some(qual_path) = self.tree.find_child(path_node, SyntaxKind::PATH) {
                        let qtxt = self.tree.node_text(self.src, qual_path);
                        if let Some(qparsed) = parse_type_expr(qtxt)
                            && !qparsed.args.is_empty()
                        {
                            owner.args = qparsed.args;
                        }
                    }
                    qual_self_disp = Some(format_type_replacing_wildcards(&owner));
                    subst.insert("Self".to_owned(), owner);
                } else if let Some(ref st) = self.param_env.self_ty {
                    subst.insert("Self".to_owned(), st.clone());
                }
                for (gp, arg) in fsig.generics.type_params.iter().zip(parsed.args.iter()) {
                    if !contains_wildcard(arg) {
                        subst.insert(gp.name.clone(), arg.clone());
                    }
                }
                let mut params: Vec<TypeExpr> = Vec::new();
                let mut apit_indices: Vec<usize> = Vec::new();
                for (idx, (_, t)) in fsig.params.iter().enumerate() {
                    let inst = t.substitute_params(&subst);
                    if inst.is_impl_trait {
                        apit_indices.push(idx);
                    }
                    params.push(inst);
                }
                let ret = match fsig.ret_ty {
                    Some(r) => {
                        let mut out = r.substitute_params(&subst);
                        if let Some(st) = subst.get("Self") {
                            out = out.substitute_self(st);
                        }
                        Some(if fsig.is_async {
                            wrap_impl_future(out)
                        } else {
                            out
                        })
                    }
                    None if fsig.is_async => Some(wrap_impl_future(TypeExpr::simple("()"))),
                    None => None,
                };
                if self.collect_inlays || self.cursor_tok_opt.is_some() {
                    let mut gargs: Vec<String> = Vec::new();
                    if let Some(qs) = qual_self_disp {
                        gargs.push(qs);
                    }
                    for a in &parsed.args {
                        gargs.push(format_type_replacing_wildcards(a));
                    }
                    let binding = FnItemBinding {
                        fn_name: info.name.clone(),
                        generic_args: gargs,
                        param_tys: params.clone(),
                        apit_indices,
                        ret_ty: ret.clone(),
                    };
                    self.expr_display_overrides
                        .insert(nid, format_fn_item_binding(&binding));
                    if !binding.apit_indices.is_empty() {
                        self.expr_fn_items.insert(nid, binding);
                    }
                }
                Some(TypeExpr::fn_ptr(params, ret))
            }
            _ => None,
        }
    }

    /// Expand a type alias using its stamped definition `origin` when present (e.g. `io::Result<T>`
    /// returned from a foreign crate/module where `Result` is a 1-arg alias for `Result<T, io::Error>`),
    /// falling back to the current function's module scope.
    pub(in crate::tier2) fn expand_type_alias_with_origin(&mut self, ty: TypeExpr) -> TypeExpr {
        if let Some((oc, om)) = ty.origin {
            let expanded = self
                .session
                .expand_type_alias_in_origin(oc, om, &[], ty.clone());
            if expanded != ty {
                return expanded;
            }
        }
        self.session
            .expand_type_alias_in_scope(self.crate_id, self.from_mod, &self.inline_path, ty)
    }

    pub(in crate::tier2) fn infer_await_expr(&mut self, nid: u32) -> Option<TypeExpr> {
        let base_node = self.tree.first_non_attr_child(nid)?;
        let base_ty = self.infer_expr(base_node, None)?;
        let unref = unref_ty(&base_ty);
        // 1. Direct `Future<Output = T>` / `impl Future<Output = T>` / `Pin<Box<dyn Future<Output = T>>>`
        let peeled = unref.peel_smart_ptr();
        if let Some(out) = extract_future_output_binding(peeled) {
            return Some(self.expand_type_alias_with_origin(out));
        }
        // 1b. `core::future::PollFn<F>` (`poll_fn(|cx| ...).await`): `F`'s return type is `Poll<T>`!
        if peeled.head_name() == Some("PollFn")
            && let Some(f_arg) = peeled.args.first()
            && let Some(ret) = f_arg.callable_output()
        {
            let out = if ret.head_name() == Some("Poll") && !ret.args.is_empty() {
                ret.args[0].clone()
            } else {
                ret.clone()
            };
            return Some(self.expand_type_alias_with_origin(out));
        }
        // 2. Generic param `F: Future<Output = T>` or `F: IntoFuture<Output = T>` in `ParamEnv`
        if peeled.path.len() == 1
            && let Some(bounds) = self.param_env.bounds_by_param.get(&peeled.path[0])
        {
            for b in bounds {
                if matches!(b.head_name(), Some("Future" | "IntoFuture"))
                    && let Some((_, out)) = b.assoc_bindings.iter().find(|(k, _)| k == "Output")
                {
                    return Some(self.expand_type_alias_with_origin(out.clone()));
                }
            }
        }
        // 2b. Associated future on a bounded generic param (`A::Future` where `A: ToSocketAddrs`
        //     and `trait ToSocketAddrs { type Future: Future<Output = io::Result<Self::Iter>>; }`).
        if peeled.path.len() == 2
            && !peeled.is_global
            && let Some(bounds) = self.param_env.bounds_by_param.get(&peeled.path[0]).cloned()
        {
            let assoc_name = peeled.path[1].as_str();
            let param_ty = TypeExpr::simple(peeled.path[0].clone());
            for b in &bounds {
                let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                let tdefs = self.session.resolve_path_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &segs,
                    b.is_global,
                );
                for td in tdefs {
                    for assoc_gid in self.session.resolver.find_trait_assoc_item_by_kind(
                        td,
                        assoc_name,
                        |k| k == DefKind::TypeAlias,
                        self.session.overlay,
                    ) {
                        if let Some(ainfo) = self
                            .session
                            .resolver
                            .def_info(assoc_gid, self.session.overlay)
                        {
                            for ab in crate::sig::parse_assoc_type_bounds(&ainfo.signature) {
                                if matches!(ab.head_name(), Some("Future" | "IntoFuture"))
                                    && let Some((_, out)) =
                                        ab.assoc_bindings.iter().find(|(k, _)| k == "Output")
                                {
                                    let mut inst = out.substitute_self(&param_ty);
                                    if (assoc_gid.crate_id, ainfo.owner_mod)
                                        != (self.crate_id, self.from_mod)
                                    {
                                        inst.stamp_origin_with(
                                            assoc_gid.crate_id,
                                            ainfo.owner_mod,
                                            &|n| n == "Self" || self.param_env.is_type_param(n),
                                        );
                                    }
                                    return Some(self.expand_type_alias_with_origin(inst));
                                }
                            }
                        }
                    }
                }
            }
        }
        // 3. Real `rustc_next_trait_solver` `<T as Future>::Output` FIRST (avoids blanket
        //    `impl<F: Future> IntoFuture for F { type Output = F::Output; }` returning unnormalized
        //    `Output`!), then `<T as IntoFuture>::Output` for custom `IntoFuture` builders!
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
        for trait_name in ["Future", "IntoFuture"] {
            let tid = self.session.get_or_create_lang_trait(
                self.crate_id,
                self.from_mod,
                trait_name,
                Some("Output"),
            );
            self.session.ensure_impls_loaded(tid, trait_name, &heads, 0);
            if let Some(norm) = self.session.normalize_assoc_ty(
                &self.param_env.world_clauses,
                &wty,
                tid,
                "Output",
                &[],
                &self.param_env.param_names,
            ) {
                // Reject unnormalized self-projection `Output` (e.g. from blanket `IntoFuture`).
                if norm.head_name() == Some("Output") && norm.args.is_empty() {
                    continue;
                }
                return Some(self.expand_type_alias_with_origin(norm));
            }
        }
        // 4. Unique concrete `impl Future` / `impl IntoFuture` fallback when `normalize_assoc_ty`
        //    failed solely because the impl's `where` clause contains HRTBs (`for<'a> Service<...>`)
        //    or unbound helper generic params (e.g. `impl<M, S> IntoFuture for Serve<M, S> { type Output = io::Result<()>; }`).
        if let Some((_, adt_def)) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            peeled,
        ) && let Some(head) = peeled.head_name()
        {
            let head_fp = rsym_store::hash64_str(head);
            let world = self.session.resolver.world();
            for trait_name in ["Future", "IntoFuture"] {
                let mut candidate_out: Option<TypeExpr> = None;
                let mut ambiguous = false;
                for &rec in world.impls_for_trait(rsym_store::hash64_str(trait_name)) {
                    if rec.self_ty_fp != head_fp {
                        continue;
                    }
                    let impl_crate = rec.crate_idx();
                    if !world.is_cfg_active(impl_crate, rec.cfg_id()) {
                        continue;
                    }
                    let impl_local = rec.local_def_id();
                    let impl_gid = GlobalDefId {
                        crate_id: impl_crate,
                        local_def: impl_local,
                    };
                    let Some(impl_info) = self
                        .session
                        .resolver
                        .def_info(impl_gid, self.session.overlay)
                    else {
                        continue;
                    };
                    let parsed = crate::sig::parse_full_impl(&impl_info.signature);
                    let Some(ref impl_self_ty) = parsed.self_ty else {
                        continue;
                    };
                    let impl_mod = self
                        .session
                        .resolver
                        .cache()
                        .get_shard(impl_crate)
                        .map(|sh| {
                            crate::resolver::Resolver::def_owner_mod_fast(&sh.view(), impl_local)
                        })
                        .unwrap_or(crate::module_tree::MOD_ROOT);
                    let Some((_, impl_adt)) = self.session.resolve_type_cached(
                        impl_crate,
                        impl_mod,
                        &[],
                        None,
                        impl_self_ty,
                    ) else {
                        continue;
                    };
                    if impl_adt != adt_def {
                        continue;
                    }
                    // Locate `type Output = ...;` inside this concrete impl.
                    let mut raw_out: Option<TypeExpr> = None;
                    for child in self
                        .session
                        .resolver
                        .direct_children_fast(impl_gid, self.session.overlay)
                    {
                        if let Some(ci) =
                            self.session.resolver.def_info(child, self.session.overlay)
                            && ci.kind == DefKind::TypeAlias
                            && ci.name == "Output"
                        {
                            raw_out = crate::sig::parse_type_alias_target(&ci.signature);
                            break;
                        }
                    }
                    let Some(out_ty) = raw_out else {
                        continue;
                    };
                    let impl_params: FxHashSet<String> = parsed
                        .generics
                        .type_params
                        .iter()
                        .map(|p| p.name.clone())
                        .collect();
                    let impl_param_map: FxHashMap<String, u32> = parsed
                        .generics
                        .type_params
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (p.name.clone(), i as u32))
                        .collect();
                    let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                    if !unify_type_pattern(impl_self_ty, peeled, &impl_params, &mut subst) {
                        continue;
                    }
                    let mut sub_out = out_ty.substitute_params(&subst);
                    // Reject if any impl generic param remains unbound in `Output` or if `Output`
                    // contains an unnormalized projection (`F::Output` / `Self` anywhere inside).
                    if sub_out.head_name().is_some_and(|h| matches!(h, "_" | "!"))
                        || crate::tier2::helpers::type_mentions_param(&sub_out, &impl_param_map)
                        || (sub_out.head_name() == Some("Output") && sub_out.args.is_empty())
                        || type_mentions_self(&sub_out)
                    {
                        continue;
                    }
                    // Stamp/expand type aliases relative to the impl's own module scope so
                    // `io::Result<()>` resolves cleanly at the call site!
                    sub_out =
                        self.session
                            .expand_type_alias_in_scope(impl_crate, impl_mod, &[], sub_out);
                    if let Some(ref prev) = candidate_out {
                        if *prev != sub_out {
                            ambiguous = true;
                            break;
                        }
                    } else {
                        candidate_out = Some(sub_out);
                    }
                }
                if !ambiguous && let Some(out) = candidate_out {
                    return Some(out);
                }
            }
        }
        None
    }

    pub(in crate::tier2) fn infer_index_expr(&mut self, nid: u32) -> Option<TypeExpr> {
        let mut kids = self.tree.non_attr_child_nodes(nid);
        let base_node = kids.next()?;
        let idx_node = kids.next();
        let base_ty = self.infer_expr(base_node, None);
        // Always infer `idx_node` even if `base_ty` is unknown (so literals like `obj["key"]` are typed!).
        let idx_ty = idx_node.and_then(|i| self.infer_expr(i, None));
        let base_ty = base_ty?;
        let is_range_index = idx_node
            .is_some_and(|i| self.tree.nodes[i as usize].kind == SyntaxKind::RANGE_EXPR)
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
        let is_custom_idx = !is_range_index
            && idx_ty.as_ref().is_some_and(|it| {
                !matches!(
                    unref_ty(it).head_name().unwrap_or(""),
                    "" | "_"
                        | "usize"
                        | "isize"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "u128"
                        | "i8"
                        | "i16"
                        | "i32"
                        | "i64"
                        | "i128"
                )
            });
        // Walk the full autoderef ladder (handles custom `Deref<Target = Vec<T>>` / `Deref<Target = [T]>`
        // wrappers such as `globset::Tokens` in `self.tokens[start + 2..].iter()`!).
        let ladder = self.session.deref_chain(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &self.param_env,
            &base_ty,
        );
        let mut fallback_slice_elem: Option<TypeExpr> = None;
        for step in &ladder {
            let unref = unref_ty(step);
            if unref.is_slice() {
                if is_range_index {
                    return Some(TypeExpr::slice(
                        unref
                            .args
                            .first()
                            .cloned()
                            .unwrap_or_else(|| TypeExpr::simple("_")),
                        false,
                    ));
                }
                if !is_custom_idx {
                    return unref.args.first().cloned();
                }
                if fallback_slice_elem.is_none() {
                    fallback_slice_elem = unref.args.first().cloned();
                }
                continue;
            }
            match unref.head_name().unwrap_or("") {
                "Vec" | "VecDeque" | "SmallVec" => {
                    if is_range_index {
                        return unref
                            .args
                            .first()
                            .cloned()
                            .map(|e| TypeExpr::slice(e, false));
                    }
                    if !is_custom_idx {
                        return unref.args.first().cloned();
                    }
                    if fallback_slice_elem.is_none() {
                        fallback_slice_elem = unref.args.first().cloned();
                    }
                }
                "HashMap" | "BTreeMap" | "FxHashMap" | "IndexMap" => {
                    return unref.args.get(1).cloned();
                }
                "String" | "str" => return Some(TypeExpr::simple("str")),
                "Value" => {
                    // Canonical `serde_json::Value` (`impl<I: serde_json::value::Index> Index<I> for Value { type Output = Value; }`)
                    if let Some((_, adt)) = self.session.resolve_type_cached(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &unref,
                    ) && self.session.resolver.world().crate_name(adt.crate_id) == "serde_json"
                    {
                        return Some(unref);
                    }
                }
                _ => {}
            }
        }
        // Custom `impl Index<I> for T { type Output = O; }` via `rustc_next_trait_solver`
        // (checks both the original receiver and any autoderef target such as `[u8]` for `Vec<u8>`!).
        let idx_tid = self.session.get_or_create_lang_trait(
            self.crate_id,
            self.from_mod,
            "Index",
            Some("Output"),
        );
        let idx_warg = idx_ty
            .as_ref()
            .map(|it| {
                WorldArg::Ty(self.session.lower_type_expr(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    it,
                    &self.param_env.type_params,
                ))
            })
            .unwrap_or(WorldArg::Ty(WorldTy::Uint(UintTy::Usize)));
        for step in &ladder {
            let unref_owned = unref_ty(step);
            let unref = unref_owned.peel_smart_ptr();
            let mut heads = Vec::new();
            collect_type_heads(unref, &mut heads);
            self.session
                .ensure_impls_loaded(idx_tid, "Index", &heads, 0);
            let wty = self.session.lower_type_expr(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                unref,
                &self.param_env.type_params,
            );
            if let Some(out) = self.session.normalize_assoc_ty(
                &self.param_env.world_clauses,
                &wty,
                idx_tid,
                "Output",
                std::slice::from_ref(&idx_warg),
                &self.param_env.param_names,
            ) {
                return Some(out);
            }
        }
        fallback_slice_elem
    }

    pub(in crate::tier2) fn infer_field_expr(&mut self, nid: u32) -> Option<TypeExpr> {
        let base_node = self.tree.first_non_attr_child(nid)?;
        let base_ty = self.infer_expr(base_node, None)?;
        if let Some(stop_dot) = self.stop_dot_byte
            && self.tree.nodes[nid as usize].children.iter().any(|ch| {
                matches!(*ch, Child::Tok(tid)
                    if self.tree.tokens[tid as usize].kind == SyntaxKind::DOT
                        && self.tree.tokens[tid as usize].byte_start == stop_dot)
            })
        {
            return None;
        }
        let nr = self.tree.find_child(nid, SyntaxKind::NAME_REF)?;
        let field_tok = self.tree.first_ident_tok(nr)?;
        let field_name = self.tree.tok_text(self.src, field_tok).to_owned();
        let field_start = self.tree.tokens[field_tok as usize].byte_start;
        if self.probe_budget_exhausted() {
            return None;
        }
        if self.uncertain_expr_nodes.contains(&base_node) {
            self.uncertain_norm_offsets.insert(field_start);
        }
        self.field_probe_count += 1;

        // Multi-line field access chaining inlay hint (`a\n .b\n .c\n .0;` -> `B`, `C` at end of
        // `.b` and `.c` lines — matches `struct_access_chaining_hints` & `disabled_location_links`).
        if self.collect_inlays {
            let base_end = self.tree.nodes[base_node as usize].byte_end;
            let bk = self.tree.nodes[base_node as usize].kind;
            if base_end != u32::MAX
                && base_end < field_start
                && self
                    .src
                    .get(base_end as usize..field_start as usize)
                    .is_some_and(|gap| gap.contains('\n'))
                && self
                    .active_range
                    .is_none_or(|(min_b, max_b)| base_end >= min_b && base_end <= max_b)
                && matches!(
                    bk,
                    SyntaxKind::FIELD_EXPR
                        | SyntaxKind::METHOD_CALL_EXPR
                        | SyntaxKind::CALL_EXPR
                        | SyntaxKind::TRY_EXPR
                        | SyntaxKind::AWAIT_EXPR
                        | SyntaxKind::INDEX_EXPR
                )
            {
                let disp = format_type_for_inlay(&base_ty, None);
                if !disp.is_empty() && disp != "_" && disp != "()" {
                    let target_type_head = inlay_type_path(&base_ty);
                    self.inlay_hints.push(InlayHintInfo {
                        byte_offset: base_end,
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

        // Walk autoderef ladder (handles `&T`, `Box<T>`, AND custom `impl Deref` chains!).
        let prev_deref_unc = self.session.had_uncertain_norm();
        self.session.set_uncertain_norm(false);
        let ladder = self.session.deref_chain(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &self.param_env,
            &base_ty,
        );
        let deref_uncertain = self.session.had_uncertain_norm();
        if deref_uncertain {
            self.uncertain_norm_offsets.insert(field_start);
        }
        self.session.set_uncertain_norm(prev_deref_unc);

        // Tuple index `.0`, `.1`, ... (also expanding tuple type aliases like `type Pair = (A, B)`).
        if let Ok(idx) = field_name.parse::<usize>() {
            let mut private_fallback: Option<(GlobalDefId, TypeExpr)> = None;
            for step in &ladder {
                let mut unref = unref_ty(step);
                if !unref.is_tuple() && !unref.path.is_empty() {
                    let expanded = self.expand_type_alias_with_origin(unref.clone());
                    if expanded.is_tuple() {
                        unref = expanded;
                    }
                }
                if unref.is_tuple()
                    && let Some(et) = unref.args.get(idx)
                {
                    self.field_hits
                        .insert(field_start, (base_ty, None, Some(et.clone())));
                    self.tuple_field_hits
                        .insert(field_start, (None, idx, true, et.clone()));
                    return Some(et.clone());
                }
                // Check function-local tuple structs (`struct MissingFieldDeserializer<E>(&'static str, PhantomData<E>)`).
                if !unref.is_global
                    && unref.path.len() == 1
                    && let Some(ladt) = self.lookup_local_adt(&unref.path[0])
                    && let Some(fty) = ladt.tuple_fields.get(idx)
                {
                    let mut subst = FxHashMap::default();
                    for (gp, arg) in ladt.type_params.iter().zip(unref.args.iter()) {
                        subst.insert(gp.clone(), arg.clone());
                    }
                    let concrete = fty.substitute_params(&subst);
                    self.field_hits
                        .insert(field_start, (base_ty, None, Some(concrete.clone())));
                    self.tuple_field_hits
                        .insert(field_start, (None, idx, true, concrete.clone()));
                    return Some(concrete);
                }
                if let Some((raw_def, adt_def)) = self.session.resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &unref,
                ) && let Some(info) = self
                    .session
                    .resolver
                    .def_info(adt_def, self.session.overlay)
                {
                    let eff_unref = if raw_def != adt_def {
                        self.session
                            .expand_type_alias_for_step(raw_def, unref.clone())
                            .1
                    } else {
                        unref.clone()
                    };
                    let (pg, tuple_fields) = parse_adt_generics_and_tuple_fields(&info.signature);
                    if let Some(fty) = tuple_fields.get(idx) {
                        let vis_details =
                            crate::sig::parse_adt_tuple_field_vis_details(&info.signature);
                        let (fvis, ref pub_in) = vis_details
                            .get(idx)
                            .cloned()
                            .unwrap_or((rsym_store::Visibility::Private, None));
                        let is_pub = fvis == rsym_store::Visibility::Pub;
                        let is_accessible = self.session.resolver.item_visible_from(
                            self.crate_id,
                            self.from_mod,
                            &self.inline_path,
                            adt_def.crate_id,
                            info.owner_mod,
                            &[],
                            fvis,
                            pub_in.as_ref().map(|(s, g)| (s.as_slice(), *g)),
                            None,
                            self.session.overlay,
                        );
                        let mut subst = FxHashMap::default();
                        for (gp, arg) in pg.type_params.iter().zip(eff_unref.args.iter()) {
                            subst.insert(gp.name.clone(), arg.clone());
                        }
                        let mut stamped_fty = fty.clone();
                        if (adt_def.crate_id, info.owner_mod) != (self.crate_id, self.from_mod) {
                            stamped_fty.stamp_origin_with(adt_def.crate_id, info.owner_mod, &|n| {
                                subst.contains_key(n)
                            });
                        }
                        let concrete = stamped_fty.substitute_params(&subst);
                        // Skip inaccessible tuple fields (e.g. `lock_api::RwLockReadGuard`'s
                        // private `.0` or cross-module private tuple field) so autoderef continues!
                        if !is_accessible {
                            if private_fallback.is_none() {
                                private_fallback = Some((adt_def, concrete));
                            }
                            continue;
                        }
                        self.field_hits
                            .insert(field_start, (base_ty, None, Some(concrete.clone())));
                        self.tuple_field_hits
                            .insert(field_start, (Some(adt_def), idx, is_pub, concrete.clone()));
                        return Some(concrete);
                    }
                }
            }
            if let Some((adt_def, concrete)) = private_fallback {
                self.field_hits
                    .insert(field_start, (base_ty, None, Some(concrete.clone())));
                self.tuple_field_hits
                    .insert(field_start, (Some(adt_def), idx, false, concrete.clone()));
                return Some(concrete);
            }
            return None;
        }

        // Named field on struct/union along the autoderef ladder!
        let mut private_named_fallback: Option<(GlobalDefId, Option<TypeExpr>)> = None;
        let mut saw_resolved_adt = false;
        for step in &ladder {
            let unref = unref_ty(step);
            // Check function-local structs (`struct LookForDecimalPoint { has_decimal_point: bool }`)!
            if !unref.is_global
                && unref.path.len() == 1
                && let Some(ladt) = self.lookup_local_adt(&unref.path[0])
                && let Some((_, fty)) = ladt.named_fields.iter().find(|(fnm, _)| fnm == &field_name)
            {
                let mut subst = FxHashMap::default();
                for (gp, arg) in ladt.type_params.iter().zip(unref.args.iter()) {
                    subst.insert(gp.clone(), arg.clone());
                }
                let concrete = fty.substitute_params(&subst);
                self.field_hits
                    .insert(field_start, (base_ty, None, Some(concrete.clone())));
                return Some(concrete);
            }
            let Some((raw_def, adt_def)) = self.session.resolve_type_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                &unref,
            ) else {
                continue;
            };
            saw_resolved_adt = true;
            if let Some(field_def) = self
                .session
                .resolver
                .resolve_field_with_overlay(adt_def, &field_name, self.session.overlay)
                .into_iter()
                .next()
            {
                let eff_unref = if raw_def != adt_def {
                    self.session
                        .expand_type_alias_for_step(raw_def, unref.clone())
                        .1
                } else {
                    unref.clone()
                };
                let subst = self.build_adt_generic_subst(&eff_unref);
                let fi_opt = self
                    .session
                    .resolver
                    .def_info(field_def, self.session.overlay);
                let is_inaccessible = fi_opt.as_ref().is_some_and(|fi| {
                    let target_inline: &[String] =
                        if crate::overlay::is_overlay_def(adt_def.local_def) {
                            self.session
                                .overlay
                                .and_then(|ov| ov.get_def(adt_def))
                                .map(|(_, d)| d.inline_mod_path.as_slice())
                                .unwrap_or(&[])
                        } else {
                            &[]
                        };
                    !self.session.resolver.item_visible_from(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        adt_def.crate_id,
                        fi.owner_mod,
                        target_inline,
                        fi.vis,
                        None,
                        (fi.vis == rsym_store::Visibility::PubIn).then_some(fi.signature.as_str()),
                        self.session.overlay,
                    )
                });
                let fty = fi_opt.and_then(|fi| {
                    let mut parsed_fty = parse_field_type(&fi.signature)?;
                    if (field_def.crate_id, fi.owner_mod) != (self.crate_id, self.from_mod) {
                        parsed_fty.stamp_origin_with(field_def.crate_id, fi.owner_mod, &|n| {
                            subst.contains_key(n)
                        });
                    }
                    Some(parsed_fty.substitute_params(&subst))
                });
                if is_inaccessible {
                    if private_named_fallback.is_none() {
                        private_named_fallback = Some((field_def, fty));
                    }
                    continue;
                }
                self.field_hits
                    .insert(field_start, (base_ty, Some(field_def), fty.clone()));
                return fty;
            }
        }
        if let Some((field_def, fty)) = private_named_fallback {
            self.field_hits
                .insert(field_start, (base_ty, Some(field_def), fty.clone()));
            return fty;
        }

        // Cursor-only fallback for method access written without parens (`S.foo;` ->
        // `hover::method_call_without_parens`): ONLY when `base_ty` actually resolved to a real
        // indexed ADT and confirmed no field `field_name` exists (so unresolved/local structs with
        // a same-named getter method like `self.cx` inside `fn cx(&self)` never hijack Go-to-Def!).
        if saw_resolved_adt
            && let Some((ctid, _)) = self.cursor_tok_opt
            && ctid == field_tok
        {
            let scope = crate::tier2::ModScope {
                crate_id: self.crate_id,
                from_mod: self.from_mod,
                inline_path: &self.inline_path,
                enclosing_item: self.enclosing_item,
            };
            if let Some(hit) = self.session.probe_method(
                scope,
                &self.param_env,
                &base_ty,
                &field_name,
                self.in_scope_traits,
            ) {
                self.field_hits.insert(
                    field_start,
                    (base_ty, Some(hit.method_def), Some(TypeExpr::simple("()"))),
                );
                return None;
            }
        }

        self.field_hits.insert(field_start, (base_ty, None, None));
        None
    }

    pub(in crate::tier2) fn infer_record_expr(
        &mut self,
        nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let path_node = self.tree.find_child(nid, SyntaxKind::PATH)?;
        let mut struct_ty = parse_type_expr(self.tree.node_text(self.src, path_node))?;
        if struct_ty.path.len() == 1
            && struct_ty.path[0] == "Self"
            && let Some(ref st) = self.param_env.self_ty
        {
            struct_ty = st.clone();
        }
        // Check function-local struct/enum definitions first (`fn main() { struct InnerStruct {} }`
        // AND 2-segment local enum struct variants `CallsOutcome::In { report, .. }`)!
        let (local_adt, local_variant_name): (Option<LocalAdtInfo>, Option<String>) =
            if !struct_ty.is_global && struct_ty.path.len() == 1 {
                (self.lookup_local_adt(&struct_ty.path[0]), None)
            } else if !struct_ty.is_global && struct_ty.path.len() == 2 {
                if let Some(ladt) = self.lookup_local_adt(&struct_ty.path[0])
                    && ladt.is_enum
                    && ladt
                        .variants
                        .iter()
                        .any(|(vn, _, _)| vn == &struct_ty.path[1])
                {
                    let vname = struct_ty.path[1].clone();
                    let mut enum_ty = TypeExpr::simple(ladt.name.clone());
                    enum_ty.args = struct_ty.args.clone();
                    struct_ty = enum_ty;
                    (Some(ladt), Some(vname))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
        let adt_def = if local_adt.is_some() {
            None
        } else {
            self.session
                .resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    &struct_ty,
                )
                .map(|(_, unwrapped)| unwrapped)
        };

        let mut param_names: Vec<String> = Vec::new();
        let mut param_defaults: Vec<Option<TypeExpr>> = Vec::new();
        let mut param_set: FxHashSet<String> = FxHashSet::default();
        let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();

        if let Some(ref ladt) = local_adt {
            for (i, pname) in ladt.type_params.iter().enumerate() {
                param_names.push(pname.clone());
                param_defaults.push(None);
                param_set.insert(pname.clone());
                if let Some(arg) = struct_ty.args.get(i)
                    && !contains_wildcard(arg)
                {
                    subst.insert(pname.clone(), arg.clone());
                } else if let Some(exp) = expected
                    && exp.head_name() == Some(ladt.name.as_str())
                    && let Some(arg) = exp.args.get(i)
                    && !contains_wildcard(arg)
                {
                    subst.insert(pname.clone(), arg.clone());
                }
            }
        } else if let Some(ad) = adt_def
            && let Some(info) = self.session.resolver.def_info(ad, self.session.overlay)
        {
            // For struct enum variants (`MyEnum::StructVar { x: 1 }`), the record expression's
            // result type and generics belong to the parent `Enum`, while fields live on `ad`!
            let type_info = if info.kind == DefKind::Variant
                && let Some(pid) = info.parent_def
                && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
            {
                let mut enum_ty = TypeExpr::simple(pinfo.name.clone());
                enum_ty.args = struct_ty.args.clone();
                struct_ty = enum_ty;
                pinfo
            } else {
                info
            };
            let (pg, _) = parse_adt_generics_and_tuple_fields(&type_info.signature);
            for (i, gp) in pg.type_params.iter().enumerate() {
                param_names.push(gp.name.clone());
                param_defaults.push(gp.default.clone());
                param_set.insert(gp.name.clone());
                if let Some(arg) = struct_ty.args.get(i)
                    && !contains_wildcard(arg)
                {
                    subst.insert(gp.name.clone(), arg.clone());
                } else if let Some(exp) = expected
                    && exp.head_name() == Some(type_info.name.as_str())
                    && let Some(arg) = exp.args.get(i)
                    && !contains_wildcard(arg)
                {
                    subst.insert(gp.name.clone(), arg.clone());
                }
            }
        }

        let skip_field_init_walk = self.node_ends_before_active_range(nid)
            && param_names.len() == subst.len()
            && !self.node_mentions_unresolved_local(nid, false)
            && {
                let needs_cf = self.closure_return_ty.is_some() || self.loop_break_ty.is_some();
                if needs_cf {
                    let rec_txt = self.tree.node_text(self.src, nid);
                    (self.closure_return_ty.is_none() || !rec_txt.contains("return"))
                        && (self.loop_break_ty.is_none() || !rec_txt.contains("break"))
                } else {
                    true
                }
            };
        if !skip_field_init_walk
            && let Some(fl) = self
                .tree
                .find_child(nid, SyntaxKind::RECORD_EXPR_FIELD_LIST)
        {
            for f in self.tree.child_nodes(fl) {
                let fk = self.tree.nodes[f as usize].kind;
                if fk != SyntaxKind::RECORD_EXPR_FIELD {
                    // Functional record update (`Foo { a: 1, ..Default::default() }`):
                    // walk base expression with `struct_ty` as expected type!
                    if fk != SyntaxKind::ATTR {
                        let mut exp_base = struct_ty.clone();
                        if !param_names.is_empty() {
                            exp_base.args = param_names
                                .iter()
                                .map(|p| {
                                    subst
                                        .get(p)
                                        .cloned()
                                        .unwrap_or_else(|| TypeExpr::simple("_"))
                                })
                                .collect();
                        }
                        if let Some(base_ty) = self.infer_expr(f, Some(&exp_base))
                            && !param_names.is_empty()
                        {
                            let base_unref = unref_ty(&base_ty);
                            for (p, arg) in param_names.iter().zip(base_unref.args.iter()) {
                                if !contains_wildcard(arg) {
                                    subst.entry(p.clone()).or_insert_with(|| arg.clone());
                                }
                            }
                        }
                    }
                    continue;
                }
                let name_ref = self.tree.find_child(f, SyntaxKind::NAME_REF);
                let int_field_tok = name_ref.and_then(|nr| {
                    self.tree.nodes[nr as usize]
                        .children
                        .iter()
                        .find_map(|ch| match *ch {
                            Child::Tok(t)
                                if self.tree.tokens[t as usize].kind == SyntaxKind::INT_NUMBER =>
                            {
                                Some(t)
                            }
                            _ => None,
                        })
                });
                if let (Some(ad), Some(ntid)) = (adt_def, int_field_tok)
                    && let Ok(fidx) = self.tree.tok_text(self.src, ntid).parse::<usize>()
                    && let Some(info) = self.session.resolver.def_info(ad, self.session.overlay)
                {
                    let (_, tfields) = parse_adt_generics_and_tuple_fields(&info.signature);
                    if let Some(fty) = tfields.get(fidx) {
                        let inst = fty.substitute_params(&subst);
                        let is_pub = tuple_field_is_pub_in_sig(&info.signature, fidx);
                        let tok_start = self.tree.tokens[ntid as usize].byte_start;
                        self.tuple_field_hits
                            .insert(tok_start, (Some(ad), fidx, is_pub, inst));
                    }
                }
                let fname = name_ref
                    .and_then(|nr| self.tree.first_ident_tok(nr))
                    .map(|t| self.tree.tok_text(self.src, t).to_owned());
                let val_expr = self.tree.child_nodes(f).find(|&c| {
                    !matches!(
                        self.tree.nodes[c as usize].kind,
                        SyntaxKind::NAME_REF | SyntaxKind::ATTR
                    )
                });
                let Some(ve) = val_expr else {
                    continue;
                };
                let effective_fname = fname.or_else(|| {
                    // Shorthand `Foo { x }`
                    self.tree
                        .first_ident_tok(ve)
                        .map(|t| self.tree.tok_text(self.src, t).to_owned())
                });
                let declared_fty = if let Some(ref ladt) = local_adt {
                    effective_fname.as_deref().and_then(|fnm| {
                        if let Some(ref vname) = local_variant_name {
                            ladt.variants
                                .iter()
                                .find(|(vn, _, _)| vn == vname)
                                .and_then(|(_, _, nfields)| {
                                    nfields
                                        .iter()
                                        .find(|(n, _)| n == fnm)
                                        .map(|(_, t)| t.clone())
                                })
                        } else {
                            ladt.named_fields
                                .iter()
                                .find(|(n, _)| n == fnm)
                                .map(|(_, t)| t.clone())
                        }
                    })
                } else {
                    adt_def
                        .zip(effective_fname.as_deref())
                        .and_then(|(ad, fnm)| {
                            self.resolve_field_type_on_def(ad, fnm, &FxHashMap::default())
                        })
                };
                let exp_fty = declared_fty.as_ref().map(|t| t.substitute_params(&subst));
                let val_ty = self.infer_expr(ve, exp_fty.as_ref());
                if let (Some(df), Some(vt)) = (declared_fty, val_ty) {
                    unify_type_pattern(&df, &vt, &param_set, &mut subst);
                }
            }
        }

        if !param_names.is_empty() {
            let mut full_args: Vec<TypeExpr> = param_names
                .iter()
                .map(|p| subst.get(p).cloned().unwrap_or_else(|| TypeExpr::simple(p)))
                .collect();
            // Trim trailing generic arguments matching their declared defaults (e.g.
            // `struct Test<K, T = u8>` with `Test<i32, u8>` -> `Test<i32>`)!
            while let Some(last_arg) = full_args.last() {
                let idx = full_args.len() - 1;
                let matches_default = param_defaults
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|def| {
                        let inst_def = def.substitute_params(&subst);
                        inst_def == *last_arg
                    });
                if matches_default {
                    full_args.pop();
                } else {
                    break;
                }
            }
            struct_ty.args = full_args;
        }
        Some(struct_ty)
    }

    pub(in crate::tier2) fn infer_bin_expr(&mut self, nid: u32) -> Option<TypeExpr> {
        let mut kids = self.tree.non_attr_child_nodes(nid);
        let lhs = kids.next();
        let rhs = kids.next();
        let lty = lhs.and_then(|l| self.infer_expr(l, None));
        let rty = rhs.and_then(|r| self.infer_expr(r, lty.as_ref()));
        // Bidirectional refinement for untyped closure params / unresolved locals in binary ops
        // (e.g. `let x = 2; let y = |z| x + z;` refines `z` from `x: i32` -> `impl Fn(i32) -> i32`,
        // and `z + x` or `a == b` refines whichever side is an unresolved closure param!).
        if let (Some(l_node), Some(r_node), Some(lt), Some(rt)) = (lhs, rhs, &lty, &rty) {
            let l_is_cparam = lt
                .head_name()
                .is_some_and(|h| h.starts_with(CLOSURE_PARAM_PLACEHOLDER_PREFIX));
            let r_is_cparam = rt
                .head_name()
                .is_some_and(|h| h.starts_with(CLOSURE_PARAM_PLACEHOLDER_PREFIX));
            if r_is_cparam
                && !l_is_cparam
                && !contains_wildcard(lt)
                && let Some(rname) = extract_simple_local_name(self.tree, self.src, r_node)
                && let Some(rph) = rt.head_name()
            {
                let mut bp = FxHashMap::default();
                bp.insert(rph.to_owned(), lt.clone());
                self.refine_local_var(&rname, &bp);
            } else if l_is_cparam
                && !r_is_cparam
                && !contains_wildcard(rt)
                && let Some(lname) = extract_simple_local_name(self.tree, self.src, l_node)
                && let Some(lph) = lt.head_name()
            {
                let mut bp = FxHashMap::default();
                bp.insert(lph.to_owned(), rt.clone());
                self.refine_local_var(&lname, &bp);
            }
        }
        for &ch in &self.tree.nodes[nid as usize].children {
            if let Child::Tok(tid) = ch {
                let k = self.tree.tokens[tid as usize].kind;
                if k == SyntaxKind::EQ
                    && let (Some(l_node), Some(rt)) = (lhs, &rty)
                {
                    // Cursor-only hover on `_` in destructuring assignment (`_ = 0;`, `(_,) = (0,);`).
                    if let Some((ctid, _)) = self.cursor_tok_opt
                        && self.tree.tokens[ctid as usize].kind == SyntaxKind::UNDERSCORE
                    {
                        self.record_underscore_expr_hover(l_node, rt, ctid);
                    }
                    if let Some(vname) = extract_simple_local_name(self.tree, self.src, l_node)
                        && let Some(entry) = self.lookup_var(&vname).cloned()
                        && !entry.unresolved_params.is_empty()
                    {
                        let param_set: FxHashSet<String> =
                            entry.unresolved_params.iter().cloned().collect();
                        let mut backprop = FxHashMap::default();
                        if entry.ty.head_name() == Some(UNINIT_LOCAL_PLACEHOLDER) {
                            let refined = if rt.is_closure()
                                && self.rhs_closure_self_references(rhs, &vname)
                            {
                                make_impl_fn_once(rt.args.clone(), rt.callable_output().cloned())
                            } else {
                                rt.clone()
                            };
                            backprop.insert(UNINIT_LOCAL_PLACEHOLDER.to_owned(), refined);
                        } else {
                            let unref_e = unref_ty(&entry.ty);
                            let unref_r = unref_ty(rt);
                            unify_type_pattern(&unref_e, &unref_r, &param_set, &mut backprop);
                        }
                        if !backprop.is_empty() {
                            self.refine_local_var(&vname, &backprop);
                        }
                    }
                    return Some(TypeExpr::simple("()"));
                }
                if matches!(
                    k,
                    SyntaxKind::EQ2
                        | SyntaxKind::NEQ
                        | SyntaxKind::L_ANGLE
                        | SyntaxKind::R_ANGLE
                        | SyntaxKind::LTEQ
                        | SyntaxKind::GTEQ
                        | SyntaxKind::AMP2
                        | SyntaxKind::PIPE2
                ) {
                    return Some(TypeExpr::simple("bool"));
                }
                if matches!(k, SyntaxKind::DOT2 | SyntaxKind::DOT2EQ) {
                    let mut rng = TypeExpr::simple("Range");
                    rng.args = vec![lty.or(rty).unwrap_or_else(|| TypeExpr::simple("usize"))];
                    return Some(rng);
                }
                if k == SyntaxKind::MINUS
                    && lty.as_ref().and_then(TypeExpr::head_name) == Some("Instant")
                    && rty.as_ref().and_then(TypeExpr::head_name) == Some("Instant")
                {
                    return Some(TypeExpr::simple("Duration"));
                }
            }
        }
        // Prefer whichever operand is concrete (not an unresolved closure-param placeholder).
        match (lty, rty) {
            (Some(l), Some(r)) => {
                if l.head_name()
                    .is_some_and(|h| h.starts_with(CLOSURE_PARAM_PLACEHOLDER_PREFIX))
                {
                    Some(r)
                } else {
                    Some(l)
                }
            }
            (Some(l), None) => Some(l),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        }
    }

    /// Restore omitted trailing ADT default generic arguments (e.g. `Test<i32>` -> `Test<i32, u8>`)
    /// for `experimental/hoverRange` (`hover_default_generic_types` subcheck 2).
    pub(crate) fn restore_adt_default_generic_args(&mut self, ty: &mut TypeExpr) {
        if ty.is_tuple() || ty.is_slice() || ty.is_closure() || ty.is_fn_ptr() || ty.path.is_empty()
        {
            return;
        }
        let unref = unref_ty(ty);
        let Some((_, adt_def)) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &unref,
        ) else {
            return;
        };
        let Some(info) = self
            .session
            .resolver
            .def_info(adt_def, self.session.overlay)
        else {
            return;
        };
        if !matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
            return;
        }
        // Only restore defaults on workspace/non-sysroot ADTs (avoid expanding `Vec<T>` -> `Vec<T, Global>`!).
        if matches!(
            self.session.resolver.world().crate_name(adt_def.crate_id),
            "core" | "alloc" | "std"
        ) {
            return;
        }
        let (pg, _) = parse_adt_generics_and_tuple_fields(&info.signature);
        if pg.type_params.len() <= ty.args.len() {
            return;
        }
        let mut subst = FxHashMap::default();
        for (gp, arg) in pg.type_params.iter().zip(ty.args.iter()) {
            subst.insert(gp.name.clone(), arg.clone());
        }
        for gp in pg.type_params.iter().skip(ty.args.len()) {
            if let Some(ref def) = gp.default {
                ty.args.push(def.substitute_params(&subst));
            } else {
                break;
            }
        }
    }

    pub(super) fn infer_pattern_literals(&mut self, pat_node: u32) {
        for c in self.tree.child_nodes(pat_node) {
            match self.tree.nodes[c as usize].kind {
                SyntaxKind::LITERAL => {
                    let lt = self.infer_literal(c, None);
                    self.expr_types.insert(c, lt);
                }
                _ => self.infer_pattern_literals(c),
            }
        }
    }

    pub(in crate::tier2) fn infer_const_arg_literals(&mut self, node: u32) {
        for c in self.tree.child_nodes(node) {
            match self.tree.nodes[c as usize].kind {
                SyntaxKind::LITERAL => {
                    let lt = self.infer_literal(c, None);
                    self.expr_types.insert(c, lt);
                }
                SyntaxKind::CONST_ARG
                | SyntaxKind::GENERIC_ARG_LIST
                | SyntaxKind::ARRAY_TYPE
                | SyntaxKind::PATH_SEGMENT
                | SyntaxKind::PATH
                | SyntaxKind::TYPE_ARG
                | SyntaxKind::PREFIX_EXPR => {
                    self.infer_const_arg_literals(c);
                }
                _ => {}
            }
        }
    }

    pub(super) fn extract_path_const_or_type_args(&self, path_node: u32) -> Vec<TypeExpr> {
        let mut out = Vec::new();
        let Some(seg) = self.tree.find_child(path_node, SyntaxKind::PATH_SEGMENT) else {
            return out;
        };
        let Some(gal) = self.tree.find_child(seg, SyntaxKind::GENERIC_ARG_LIST) else {
            return out;
        };
        for c in self.tree.child_nodes(gal) {
            match self.tree.nodes[c as usize].kind {
                SyntaxKind::TYPE_ARG => {
                    if let Some(t) = parse_type_expr(self.tree.node_text(self.src, c)) {
                        out.push(t);
                    }
                }
                SyntaxKind::CONST_ARG => {
                    let txt = self.tree.node_text(self.src, c).trim();
                    let inner = txt
                        .strip_prefix('{')
                        .and_then(|s| s.strip_suffix('}'))
                        .map(str::trim)
                        .unwrap_or(txt);
                    if !inner.is_empty() {
                        out.push(TypeExpr::simple(inner));
                    }
                }
                _ => {}
            }
        }
        out
    }
}

fn type_mentions_self(ty: &TypeExpr) -> bool {
    if ty.path.first().is_some_and(|s| s == "Self") {
        return true;
    }
    ty.args.iter().any(type_mentions_self)
        || ty.assoc_bindings.iter().any(|(_, t)| type_mentions_self(t))
}

/// Returns `true` iff `loop_txt` contains a `break <expr>` (optionally labeled `break 'lbl <expr>`)
/// that produces a non-unit loop value. Bare `break;`, `break,`, `break }`, `break 'lbl;` return `false`.
fn loop_has_value_break(loop_txt: &str) -> bool {
    let bytes = loop_txt.as_bytes();
    let mut pos = 0usize;
    while pos + 5 <= bytes.len() {
        let Some(rel) = loop_txt[pos..].find("break") else {
            break;
        };
        let bstart = pos + rel;
        let bend = bstart + 5;
        pos = bend;
        let prev_ok = bstart == 0
            || !(bytes[bstart - 1].is_ascii_alphanumeric()
                || bytes[bstart - 1] == b'_'
                || bytes[bstart - 1] >= 0x80);
        let next_ok = bend == bytes.len()
            || !(bytes[bend].is_ascii_alphanumeric() || bytes[bend] == b'_' || bytes[bend] >= 0x80);
        if !prev_ok || !next_ok {
            continue;
        }
        let mut cur = bend;
        while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
            cur += 1;
        }
        // Skip optional `'label` (`break 'outer;`).
        if bytes.get(cur) == Some(&b'\'') {
            cur += 1;
            while cur < bytes.len() && (bytes[cur].is_ascii_alphanumeric() || bytes[cur] == b'_') {
                cur += 1;
            }
            while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
                cur += 1;
            }
        }
        if !matches!(
            bytes.get(cur),
            None | Some(b';') | Some(b',') | Some(b'}') | Some(b')')
        ) {
            return true;
        }
    }
    false
}
