//! Function-local ADT parsing, expression macro expansion, and formatting/type helpers.

use super::*;

impl<'a, 'r> FnInferCtx<'a, 'r> {
    pub(in crate::tier2) fn parse_local_adt(&self, item_nid: u32) -> Option<LocalAdtInfo> {
        let kind = self.tree.nodes[item_nid as usize].kind;
        let name_node = self.tree.find_child(item_nid, SyntaxKind::NAME)?;
        let tid = self.tree.first_ident_tok(name_node)?;
        let name = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, tid)).to_owned();
        if name.is_empty() {
            return None;
        }
        let item_txt = self.tree.node_text(self.src, item_nid);
        let (pg, tuple_fields) = parse_adt_generics_and_tuple_fields(item_txt);
        let type_params: Vec<String> = pg.type_params.into_iter().map(|p| p.name).collect();
        let mut named_fields = Vec::new();
        if let Some(rfl) = self
            .tree
            .find_child(item_nid, SyntaxKind::RECORD_FIELD_LIST)
        {
            for rf in self.tree.child_nodes(rfl) {
                if self.tree.nodes[rf as usize].kind != SyntaxKind::RECORD_FIELD {
                    continue;
                }
                if let Some(fn_node) = self.tree.find_child(rf, SyntaxKind::NAME)
                    && let Some(ftid) = self.tree.first_ident_tok(fn_node)
                    && let Some(fty) = parse_field_type(self.tree.node_text(self.src, rf))
                {
                    let fnm = crate::sig::strip_raw_ident(self.tree.tok_text(self.src, ftid));
                    if !fnm.is_empty() {
                        named_fields.push((fnm.to_owned(), fty));
                    }
                }
            }
        }
        let mut variants = Vec::new();
        if kind == SyntaxKind::ENUM
            && let Some(vl) = self.tree.find_child(item_nid, SyntaxKind::VARIANT_LIST)
        {
            for v in self.tree.child_nodes(vl) {
                if self.tree.nodes[v as usize].kind != SyntaxKind::VARIANT {
                    continue;
                }
                if let Some(vn_node) = self.tree.find_child(v, SyntaxKind::NAME)
                    && let Some(vtid) = self.tree.first_ident_tok(vn_node)
                {
                    let vname =
                        crate::sig::strip_raw_ident(self.tree.tok_text(self.src, vtid)).to_owned();
                    let vtxt = self.tree.node_text(self.src, v);
                    let vtup = extract_tuple_fields_from_sig(vtxt);
                    let mut vnamed = Vec::new();
                    if let Some(vrfl) = self.tree.find_child(v, SyntaxKind::RECORD_FIELD_LIST) {
                        for rf in self.tree.child_nodes(vrfl) {
                            if self.tree.nodes[rf as usize].kind == SyntaxKind::RECORD_FIELD
                                && let Some(fn_node) = self.tree.find_child(rf, SyntaxKind::NAME)
                                && let Some(ftid) = self.tree.first_ident_tok(fn_node)
                                && let Some(fty) =
                                    parse_field_type(self.tree.node_text(self.src, rf))
                            {
                                let fnm =
                                    crate::sig::strip_raw_ident(self.tree.tok_text(self.src, ftid));
                                vnamed.push((fnm.to_owned(), fty));
                            }
                        }
                    }
                    variants.push((vname, vtup, vnamed));
                }
            }
        }
        let mut derives = Vec::new();
        for c in self.tree.child_nodes(item_nid) {
            if self.tree.nodes[c as usize].kind == SyntaxKind::ATTR {
                let atxt = self.tree.node_text(self.src, c);
                extract_derive_trait_names_from_attr(atxt, &mut derives);
            }
        }
        Some(LocalAdtInfo {
            name,
            is_enum: kind == SyntaxKind::ENUM,
            is_tuple_struct: kind == SyntaxKind::STRUCT
                && self
                    .tree
                    .find_child(item_nid, SyntaxKind::TUPLE_FIELD_LIST)
                    .is_some(),
            type_params,
            tuple_fields,
            named_fields,
            variants,
            derives,
        })
    }

    pub(super) fn closure_moves_non_copy_local(&mut self, closure_nid: u32) -> bool {
        let Some(body) = self.tree.child_nodes(closure_nid).rev().find(|&c| {
            !matches!(
                self.tree.nodes[c as usize].kind,
                SyntaxKind::PARAM_LIST | SyntaxKind::RET_TYPE | SyntaxKind::ATTR
            )
        }) else {
            return false;
        };
        // Direct by-value return `|| non_copy_var` OR block statement moving a non-Copy local/field
        // (`|| { x.f1; ... }` where `x.f1` is a bare field/path expression statement without `&`)!
        let check_expr_moves_non_copy = |this: &mut Self, expr_nid: u32| -> bool {
            let ek = this.tree.nodes[expr_nid as usize].kind;
            let ty_opt = match ek {
                SyntaxKind::PATH_EXPR => {
                    let name = this.tree.node_text(this.src, expr_nid).trim();
                    this.lookup_var(name).map(|e| e.ty.clone())
                }
                SyntaxKind::FIELD_EXPR => this.expr_types.get(&expr_nid).cloned().or_else(|| {
                    // Fallback when the field's own ADT wasn't indexed (e.g. missing `;` on a
                    // sibling tuple struct): check the base local's type (`x.f1` -> `x: X`)!
                    let mut base = expr_nid;
                    while this.tree.nodes[base as usize].kind == SyntaxKind::FIELD_EXPR {
                        base = this.tree.first_non_attr_child(base)?;
                    }
                    extract_simple_local_name(this.tree, this.src, base)
                        .and_then(|n| this.lookup_var(&n).map(|e| e.ty.clone()))
                }),
                _ => None,
            };
            let Some(ty) = ty_opt else {
                return false;
            };
            if ty.is_ref {
                return false;
            }
            let head = ty.head_name().unwrap_or("");
            if matches!(
                head,
                "" | "_"
                    | "()"
                    | "!"
                    | "bool"
                    | "char"
                    | "i8"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "i128"
                    | "isize"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "u128"
                    | "usize"
                    | "f32"
                    | "f64"
            ) {
                return false;
            }
            if this
                .session
                .resolve_type_cached(
                    this.crate_id,
                    this.from_mod,
                    &this.inline_path,
                    this.enclosing_item,
                    &ty,
                )
                .is_none()
            {
                return false;
            }
            let copy_tid =
                this.session
                    .get_or_create_lang_trait(this.crate_id, this.from_mod, "Copy", None);
            let mut heads = Vec::new();
            collect_type_heads(&ty, &mut heads);
            this.session
                .ensure_impls_loaded(copy_tid, "Copy", &heads, 0);
            let wty = this.session.lower_type_expr(
                this.crate_id,
                this.from_mod,
                &this.inline_path,
                this.enclosing_item,
                &ty,
                &this.param_env.type_params,
            );
            !this
                .session
                .prove_trait_goal(&this.param_env.world_clauses, &wty, copy_tid, &[])
        };
        if self.tree.nodes[body as usize].kind == SyntaxKind::PATH_EXPR {
            return check_expr_moves_non_copy(self, body);
        }
        if self.tree.nodes[body as usize].kind == SyntaxKind::BLOCK_EXPR
            && let Some(sl) = self.tree.find_child(body, SyntaxKind::STMT_LIST)
        {
            for st in self.tree.child_nodes(sl) {
                if self.tree.nodes[st as usize].kind == SyntaxKind::EXPR_STMT
                    && let Some(inner) = self.tree.first_non_attr_child(st)
                    && matches!(
                        self.tree.nodes[inner as usize].kind,
                        SyntaxKind::PATH_EXPR | SyntaxKind::FIELD_EXPR
                    )
                    && check_expr_moves_non_copy(self, inner)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Detect `FnMut` closures that assign to (`x = ...`) or mutably borrow (`&mut x`) a captured
    /// outer local variable (`hover_closure` subcheck 4).
    pub(super) fn closure_mutates_captured_local(&self, closure_nid: u32) -> bool {
        let cn = &self.tree.nodes[closure_nid as usize];
        if cn.byte_start == u32::MAX {
            return false;
        }
        for (idx, n) in self.tree.nodes.iter().enumerate() {
            if n.byte_start == u32::MAX || n.byte_start < cn.byte_start || n.byte_end > cn.byte_end
            {
                continue;
            }
            if n.kind == SyntaxKind::BIN_EXPR
                && n.children.iter().any(|ch| {
                    matches!(
                        *ch,
                        Child::Tok(tid)
                            if matches!(
                                self.tree.tokens[tid as usize].kind,
                                SyntaxKind::EQ
                                    | SyntaxKind::PLUSEQ
                                    | SyntaxKind::MINUSEQ
                                    | SyntaxKind::STAREQ
                                    | SyntaxKind::SLASHEQ
                                    | SyntaxKind::PERCENTEQ
                                    | SyntaxKind::AMPEQ
                                    | SyntaxKind::PIPEEQ
                                    | SyntaxKind::CARETEQ
                            )
                    )
                })
                && let Some(lhs) = self.tree.first_non_attr_child(idx as u32)
                && let Some(vname) = extract_simple_local_name(self.tree, self.src, lhs)
                && let Some(entry) = self.lookup_var(&vname)
                && entry.decl_start < cn.byte_start
            {
                return true;
            }
            if n.kind == SyntaxKind::REF_EXPR
                && n.children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::MUT_KW)
                })
                && let Some(inner) = self.tree.first_non_attr_child(idx as u32)
                && let Some(vname) = extract_simple_local_name(self.tree, self.src, inner)
                && let Some(entry) = self.lookup_var(&vname)
                && entry.decl_start < cn.byte_start
            {
                return true;
            }
        }
        false
    }

    pub(super) fn rhs_closure_self_references(&self, rhs: Option<u32>, var_name: &str) -> bool {
        let Some(r) = rhs else {
            return false;
        };
        let txt = self.tree.node_text(self.src, r);
        if txt.contains(&format!("{var_name}(")) {
            return true;
        }
        // Mutual recursion between uninitialized/FnOnce closure locals (`closure1 = || { closure2(); };
        // closure2 = || { closure1(); };` — `closure_dependency_cycle_no_panic`)!
        for scope in self.scopes.iter().rev() {
            for (k, v) in scope {
                let is_uninit_or_fnonce = v.ty.head_name() == Some(UNINIT_LOCAL_PLACEHOLDER)
                    || (v.ty.is_impl_trait && v.ty.head_name() == Some("FnOnce"));
                if is_uninit_or_fnonce && txt.contains(&format!("{k}(")) {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn record_infer_type_hover(&mut self, ty_node: u32, ty: &TypeExpr, ctid: u32) {
        let k = self.tree.nodes[ty_node as usize].kind;
        let ctok = self.tree.tokens[ctid as usize];
        if k == SyntaxKind::INFER_TYPE {
            let n = &self.tree.nodes[ty_node as usize];
            if ctok.byte_start >= n.byte_start && ctok.byte_end <= n.byte_end {
                self.tok_locals.insert(
                    ctid,
                    (
                        "_".to_owned(),
                        ty.clone(),
                        ctok.byte_start,
                        ctok.byte_end.saturating_sub(ctok.byte_start),
                    ),
                );
            }
            return;
        }
        if k == SyntaxKind::TUPLE_TYPE && ty.is_tuple() {
            for (i, c) in self.tree.non_attr_child_nodes(ty_node).enumerate() {
                if let Some(et) = ty.args.get(i) {
                    self.record_infer_type_hover(c, et, ctid);
                }
            }
            return;
        }
        for c in self.tree.non_attr_child_nodes(ty_node) {
            let cn = &self.tree.nodes[c as usize];
            if ctok.byte_start >= cn.byte_start && ctok.byte_end <= cn.byte_end {
                self.record_infer_type_hover(c, ty, ctid);
            }
        }
    }

    pub(super) fn record_underscore_expr_hover(
        &mut self,
        expr_node: u32,
        ty: &TypeExpr,
        ctid: u32,
    ) {
        let k = self.tree.nodes[expr_node as usize].kind;
        let ctok = self.tree.tokens[ctid as usize];
        if k == SyntaxKind::UNDERSCORE_EXPR {
            let n = &self.tree.nodes[expr_node as usize];
            if ctok.byte_start >= n.byte_start && ctok.byte_end <= n.byte_end {
                self.tok_locals.insert(
                    ctid,
                    (
                        "_".to_owned(),
                        ty.clone(),
                        ctok.byte_start,
                        ctok.byte_end.saturating_sub(ctok.byte_start),
                    ),
                );
            }
            return;
        }
        if k == SyntaxKind::TUPLE_EXPR && ty.is_tuple() {
            for (i, c) in self.tree.non_attr_child_nodes(expr_node).enumerate() {
                if let Some(et) = ty.args.get(i) {
                    self.record_underscore_expr_hover(c, et, ctid);
                }
            }
        }
    }

    /// Lightweight, depth-bounded same-file `macro_rules!` single-expr expander (`($x:expr) => { body }`)
    /// so local macros shadowing `vec!` (`hover_ranged_macro_call`) or producing const-generic calls
    /// (`const_generic_negative_literal_macro_expansion`) expand honestly without external deps!
    pub(super) fn try_infer_same_file_macro_call(
        &mut self,
        nid: u32,
        short: &str,
        expected: Option<&TypeExpr>,
        depth: u8,
    ) -> Option<TypeExpr> {
        if depth >= 4 || !self.src.contains("macro_rules!") {
            return None;
        }
        let needle = format!("macro_rules! {short}");
        if !self.src.contains(&needle) {
            return None;
        }
        let tt = self.tree.find_child(nid, SyntaxKind::TOKEN_TREE)?;
        let raw_args = self.tree.node_text(self.src, tt).trim();
        let arg_inner = strip_macro_delims(raw_args)?.trim();
        let expanded = expand_same_file_expr_macro(self.src, short, arg_inner, depth)?;
        let trimmed = expanded.trim();
        // Fast path: expanded into another same-file `foo!(arg)`!
        if let Some(bang) = trimmed.find('!') {
            let callee = trimmed[..bang].trim();
            let rest = trimmed[bang + 1..].trim();
            if is_simple_ident(callee)
                && let Some(inner_arg) = strip_macro_delims(rest)
                && let Some(rec) =
                    expand_same_file_expr_macro(self.src, callee, inner_arg.trim(), depth + 1)
            {
                return self.infer_expanded_expr_snippet(&rec, expected);
            }
        }
        self.infer_expanded_expr_snippet(trimmed, expected)
    }

    pub(super) fn infer_expanded_expr_snippet(
        &mut self,
        expr_src: &str,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let s = expr_src.trim();
        if s.is_empty() {
            return None;
        }
        // Check `Foo::<-1>::new(42)` style const-generic associated constructor call!
        if let Some(lparen) = s.find('(')
            && s.ends_with(')')
        {
            let callee = s[..lparen].trim();
            if callee.contains("::<")
                && let Some(last_col) = callee.rfind("::")
            {
                let owner_str = &callee[..last_col];
                let method = &callee[last_col + 2..];
                if let Some(mut owner_ty) = parse_type_expr(owner_str) {
                    if let Some(lt) = owner_str.find("::<")
                        && let Some(gt) = owner_str.rfind('>')
                        && gt > lt + 3
                    {
                        let inner_args: Vec<TypeExpr> = owner_str[lt + 3..gt]
                            .split(',')
                            .map(|a| TypeExpr::simple(a.trim()))
                            .filter(|a| !a.path[0].is_empty())
                            .collect();
                        if !inner_args.is_empty() && owner_ty.args.len() < inner_args.len() {
                            owner_ty.args = inner_args;
                        }
                    }
                    let segs: Vec<&str> = owner_ty
                        .path
                        .iter()
                        .map(String::as_str)
                        .chain(std::iter::once(method))
                        .collect();
                    let defs = self.session.resolve_path_cached(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &segs,
                        owner_ty.is_global,
                    );
                    if let Some(d) = defs.into_iter().next()
                        && let Some(info) = self.session.resolver.def_info(d, self.session.overlay)
                        && info.kind == DefKind::Fn
                    {
                        let fsig = parse_fn_sig(&info.signature);
                        if let Some(rty) = fsig.ret_ty {
                            return Some(rty.substitute_self(&owner_ty));
                        }
                    }
                }
            }
        }
        // Unit struct / local / literal / constructor fallback via `infer_macro_snippet_type`.
        if let Some(ty) = self.infer_macro_snippet_type(s) {
            return Some(ty);
        }
        // Direct unit struct path (e.g. `Struct`)!
        if let Some(pt) = parse_type_expr(s)
            && !pt.path.is_empty()
            && pt.path.iter().all(|seg| is_simple_ident(seg))
            && let Some((_, adt)) = self.session.resolve_type_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                &pt,
            )
            && matches!(
                self.session.resolver.def_kind(adt, self.session.overlay),
                Some(DefKind::Struct | DefKind::Enum | DefKind::Union)
            )
        {
            if let Some(exp) = expected
                && exp.head_name() == pt.head_name()
            {
                return Some(exp.clone());
            }
            return Some(pt);
        }
        None
    }

    /// Parse `wrapped` (`fn __m() { ... }` / `async fn __s() { ... }`) into a tiny ephemeral
    /// `SyntaxTree`, evaluate its body sharing the active lexical scopes/locals/local ADTs,
    /// and return its inferred type. Centralizes ephemeral macro-body inference in one non-inlined
    /// helper to avoid duplicating `FnInferCtx` setup across macro handlers.
    #[inline(never)]
    pub(super) fn infer_ephemeral_fn_expr(
        &mut self,
        wrapped: &str,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        self.infer_ephemeral_fn_expr_at(wrapped, expected, None)
    }

    /// Variant of [`Self::infer_ephemeral_fn_expr`] that also maps resolved `method_hits`,
    /// `field_hits`, `tuple_field_hits`, and `uncertain_norm_offsets` back to real source byte
    /// offsets when `map_span = Some((src_inner_start, wrapped_prefix_len))` and `self.need_method_hits`.
    #[inline(never)]
    pub(super) fn infer_ephemeral_fn_expr_at(
        &mut self,
        wrapped: &str,
        expected: Option<&TypeExpr>,
        map_span: Option<(u32, u32)>,
    ) -> Option<TypeExpr> {
        let sub_tree = SyntaxTree::build_for_range(wrapped, 0, wrapped.len() as u32, 1);
        let fn_n = sub_tree
            .nodes
            .iter()
            .enumerate()
            .find(|(_, n)| n.kind == SyntaxKind::FN)
            .map(|(i, _)| i as u32)?;
        let body = sub_tree.find_child(fn_n, SyntaxKind::BLOCK_EXPR)?;
        let collect_hits = map_span.is_some()
            && self.need_method_hits
            && self.ephemeral_macro_depth == 0
            && !self.probe_budget_exhausted();
        let mut sub_ctx = FnInferCtx::new(
            &sub_tree,
            self.session,
            crate::tier2::Tier2Scope {
                crate_id: self.crate_id,
                from_mod: self.from_mod,
                inline_path: &self.inline_path,
                enclosing_item: self.enclosing_item,
                src: wrapped,
            },
            self.param_env.clone(),
            self.in_scope_traits,
            FnInferOpts {
                collect_inlays: false,
                active_range: None,
                cursor_tok_opt: None,
            },
        );
        sub_ctx.scopes = self.scopes.clone();
        // Strip outer-tree AST node IDs (`ref_expr_nids`, `init_expr_nid`, `inlay_hint_idx`) so
        // refinements inside the ephemeral sub-tree never index `sub_tree.nodes` with outer IDs.
        for scope in &mut sub_ctx.scopes {
            for entry in scope.values_mut() {
                entry.ref_expr_nids.clear();
                entry.init_expr_nid = None;
                entry.inlay_hint_idx = None;
            }
        }
        sub_ctx.local_fns = self.local_fns.clone();
        sub_ctx.local_adts = self.local_adts.clone();
        sub_ctx.need_method_hits = collect_hits;
        sub_ctx.target_method_name = self.target_method_name;
        sub_ctx.ephemeral_macro_depth = self.ephemeral_macro_depth.saturating_add(1);
        let out = sub_ctx.infer_expr(body, expected);
        if collect_hits && let Some((src_base, prefix_len)) = map_span {
            let remap = |off: u32| -> Option<u32> {
                off.checked_sub(prefix_len)
                    .and_then(|rel| src_base.checked_add(rel))
            };
            for (k, v) in sub_ctx.method_hits {
                if let Some(real_off) = remap(k) {
                    self.method_hits.entry(real_off).or_insert(v);
                }
            }
            for (k, v) in sub_ctx.field_hits {
                if let Some(real_off) = remap(k) {
                    self.field_hits.entry(real_off).or_insert(v);
                }
            }
            for (k, v) in sub_ctx.tuple_field_hits {
                if let Some(real_off) = remap(k) {
                    self.tuple_field_hits.entry(real_off).or_insert(v);
                }
            }
            for k in sub_ctx.uncertain_norm_offsets {
                if let Some(real_off) = remap(k) {
                    self.uncertain_norm_offsets.insert(real_off);
                }
            }
            self.method_probe_count = self
                .method_probe_count
                .saturating_add(sub_ctx.method_probe_count);
            self.field_probe_count = self
                .field_probe_count
                .saturating_add(sub_ctx.field_probe_count);
        }
        out
    }

    /// Compute the exact source byte offset of `sub` inside `self.src` (zero-copy pointer diff).
    #[inline]
    fn src_offset_of_slice(&self, sub: &str) -> Option<u32> {
        let base = self.src.as_ptr() as usize;
        let ptr = sub.as_ptr() as usize;
        if ptr >= base && ptr.saturating_add(sub.len()) <= base.saturating_add(self.src.len()) {
            u32::try_from(ptr - base).ok()
        } else {
            None
        }
    }

    /// Stdlib `core::task::ready!(expr)`: evaluate inner expression (`Poll<T>`) and peel `Poll<T>` -> `T`!
    pub(super) fn infer_ready_macro(&mut self, macro_nid: u32) -> Option<TypeExpr> {
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        if inner.is_empty() {
            return None;
        }
        const PREFIX: &str = "fn __r() { ";
        let wrapped = format!("{PREFIX}{inner} }}");
        let map_span = self
            .src_offset_of_slice(inner)
            .map(|off| (off, PREFIX.len() as u32));
        let inner_ty = self.infer_ephemeral_fn_expr_at(&wrapped, None, map_span)?;
        let unref = unref_ty(&inner_ty);
        if unref.head_name() == Some("Poll") && !unref.args.is_empty() {
            Some(unref.args[0].clone())
        } else {
            Some(inner_ty.peel_try().clone())
        }
    }

    /// Stdlib / Tokio `pin!(ident)` (`let mut ident = Pin::new_unchecked(&mut ident);`):
    /// rebind `ident: F` in current scope to `Pin<&mut F>`!
    /// Handle both statement-form `tokio::pin!(x)` / `pin_mut!(x)` (rebinds `x` in place to
    /// `Pin<&mut T>` and returns `()`) and expression-form `core::pin::pin!(expr)` (evaluates
    /// `expr: T` and returns `Pin<&mut T>` without shadowing).
    pub(super) fn infer_or_apply_pin_macro(
        &mut self,
        macro_nid: u32,
        is_pin_mut: bool,
    ) -> Option<TypeExpr> {
        let Some(tt) = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE) else {
            return Some(TypeExpr::simple("()"));
        };
        let raw = self.tree.node_text(self.src, tt).trim();
        let Some(inner) = strip_macro_delims(raw) else {
            return Some(TypeExpr::simple("()"));
        };
        let inner_t = inner.trim();
        let parent_nid = self.tree.nodes[macro_nid as usize].parent;
        let container_nid = if parent_nid != u32::MAX
            && self.tree.nodes[parent_nid as usize].kind == SyntaxKind::MACRO_EXPR
        {
            self.tree.nodes[parent_nid as usize].parent
        } else {
            parent_nid
        };
        let in_stmt_pos = container_nid != u32::MAX
            && matches!(
                self.tree.nodes[container_nid as usize].kind,
                SyntaxKind::EXPR_STMT | SyntaxKind::STMT_LIST
            );
        if !is_pin_mut
            && !in_stmt_pos
            && !inner_t.is_empty()
            && inner_t.len() <= 2048
            && !inner_t.contains(';')
            && let Some(mut val_ty) = self.infer_macro_snippet_type(inner_t).or_else(|| {
                self.infer_ephemeral_fn_expr(&format!("fn __p() {{ {inner_t} }}"), None)
            })
        {
            val_ty.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
            let mut pin_ty = TypeExpr::simple("Pin");
            pin_ty.args = vec![val_ty];
            return Some(pin_ty);
        }
        self.apply_pin_macro(macro_nid);
        Some(TypeExpr::simple("()"))
    }

    pub(super) fn infer_dbg_macro(&mut self, macro_nid: u32) -> Option<TypeExpr> {
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let inner = strip_macro_delims(self.tree.node_text(self.src, tt).trim())?.trim();
        if inner.is_empty() {
            return Some(TypeExpr::simple("()"));
        }
        if inner.len() > 1024 {
            return None;
        }
        let clean = inner.trim_end_matches(',').trim();
        const PREFIX: &str = "fn __d() { (";
        let wrapped = format!("{PREFIX}{clean}) }}");
        let map_span = self
            .src_offset_of_slice(clean)
            .map(|off| (off, PREFIX.len() as u32));
        self.infer_ephemeral_fn_expr_at(&wrapped, None, map_span)
    }

    pub(super) fn apply_pin_macro(&mut self, macro_nid: u32) {
        let Some(tt) = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE) else {
            return;
        };
        let raw = self.tree.node_text(self.src, tt).trim();
        let Some(inner) = strip_macro_delims(raw) else {
            return;
        };
        const PREFIX: &str = "fn __p() { ";
        for part in inner.split(';') {
            let p = part.trim().trim_end_matches(',');
            if p.is_empty() {
                continue;
            }
            if let Some((lhs, rhs)) = p.split_once('=') {
                // Support both `tokio::pin!(fut = expr)` and `tokio::pin! { let [mut] fut = expr; }`.
                let mut name = lhs.trim();
                if let Some(rest) = name.strip_prefix("let")
                    && rest.starts_with(char::is_whitespace)
                {
                    name = rest.trim_start();
                }
                if let Some(rest) = name.strip_prefix("mut")
                    && rest.starts_with(char::is_whitespace)
                {
                    name = rest.trim_start();
                }
                let rhs_s = rhs.trim();
                if is_simple_ident(name)
                    && let Some(mut val_ty) = self.infer_macro_snippet_type(rhs_s).or_else(|| {
                        let wrapped = format!("{PREFIX}{rhs_s} }}");
                        let map_span = self
                            .src_offset_of_slice(rhs_s)
                            .map(|off| (off, PREFIX.len() as u32));
                        self.infer_ephemeral_fn_expr_at(&wrapped, None, map_span)
                    })
                {
                    val_ty.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                    let mut pin_ty = TypeExpr::simple("Pin");
                    pin_ty.args = vec![val_ty];
                    self.bind_var(name, pin_ty, None);
                }
            } else if is_simple_ident(p)
                && let Some(existing) = self.lookup_var(p).cloned()
            {
                let mut inner_ty = existing.ty;
                inner_ty.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                let mut pin_ty = TypeExpr::simple("Pin");
                pin_ty.args = vec![inner_ty];
                self.bind_var(p, pin_ty, None);
            }
        }
    }

    /// Stdlib `write!(dst, ...)` / `writeln!(dst, ...)`: returns `core::fmt::Result` (`Result<(), fmt::Error>`)
    /// for `String`/`fmt::Formatter` destinations and `io::Result<()>` (`Result<(), io::Error>`) otherwise.
    pub(super) fn infer_write_macro_result(&self, macro_nid: u32) -> TypeExpr {
        let is_fmt = self
            .tree
            .find_child(macro_nid, SyntaxKind::TOKEN_TREE)
            .and_then(|tt| strip_macro_delims(self.tree.node_text(self.src, tt).trim()))
            .and_then(extract_first_macro_item)
            .map(|dst| {
                let d = dst
                    .trim()
                    .trim_start_matches("&mut ")
                    .trim_start_matches('&')
                    .trim();
                if is_simple_ident(d)
                    && let Some(entry) = self.lookup_var(d)
                {
                    let u = unref_ty(&entry.ty);
                    return matches!(u.head_name().unwrap_or(""), "String" | "Formatter");
                }
                false
            })
            .unwrap_or(false);
        let err_ty = if is_fmt {
            TypeExpr::from_path(
                vec!["core".to_owned(), "fmt".to_owned(), "Error".to_owned()],
                false,
            )
        } else {
            TypeExpr::from_path(
                vec!["std".to_owned(), "io".to_owned(), "Error".to_owned()],
                false,
            )
        };
        let mut res = TypeExpr::simple("Result");
        res.args = vec![TypeExpr::simple("()"), err_ty];
        res
    }

    /// Infer the type of the single inner expression of a macro invocation `m!(expr)` using an
    /// ephemeral sub-tree sharing the active lexical scope (used by `ptr::addr_of!`, `tri!`,
    /// `ok!`, `uninterruptibly!`, `assert_ready*!`).
    pub(super) fn infer_macro_inner_expr(&mut self, macro_nid: u32) -> Option<TypeExpr> {
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        if inner.is_empty() || inner.len() > 512 {
            return None;
        }
        const PREFIX: &str = "fn __m() { ";
        let wrapped = format!("{PREFIX}{inner} }}");
        let map_span = self
            .src_offset_of_slice(inner)
            .map(|off| (off, PREFIX.len() as u32));
        self.infer_ephemeral_fn_expr_at(&wrapped, None, map_span)
    }

    /// Canonical `core::ptr::addr_of!(place)` -> `*const T` / `addr_of_mut!(place)` -> `*mut T`.
    pub(super) fn infer_addr_of_macro(
        &mut self,
        macro_nid: u32,
        mutable: bool,
    ) -> Option<TypeExpr> {
        let mut inner = self.infer_macro_inner_expr(macro_nid)?;
        inner.push_outer_wrapper(if mutable {
            crate::sig::OuterWrapper::MutablePtr
        } else {
            crate::sig::OuterWrapper::ConstPtr
        });
        Some(inner)
    }

    /// Infer `tokio::join!(f1, f2, ...)` -> `(O1, O2, ...)` and
    /// `tokio::try_join!(f1, f2, ...)` -> `Result<(T1, T2, ...), E>` by parsing each
    /// comma-separated future argument in an ephemeral sub-tree and extracting `Future::Output`.
    pub(super) fn infer_join_macro(&mut self, macro_nid: u32, is_try: bool) -> Option<TypeExpr> {
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        if inner.is_empty() || inner.len() > 2048 {
            return None;
        }
        // Strip optional `biased;` directive at the start of `tokio::join!(biased; f1, f2)`.
        let body = inner
            .strip_prefix("biased")
            .and_then(|rest| rest.trim_start().strip_prefix(';'))
            .unwrap_or(inner)
            .trim();
        // Split top-level comma-separated future expressions.
        let mut args: Vec<&str> = Vec::new();
        let mut start = 0usize;
        let mut depth = 0i32;
        let bytes = body.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b'"' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            i += 2;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            break;
                        }
                        i += 1;
                    }
                }
                b',' if depth == 0 => {
                    let piece = body[start..i].trim();
                    if !piece.is_empty() {
                        args.push(piece);
                    }
                    start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
        let tail = body[start..].trim();
        if !tail.is_empty() {
            args.push(tail);
        }
        if args.is_empty() || args.len() > 16 {
            return None;
        }

        let mut outputs: Vec<TypeExpr> = Vec::with_capacity(args.len());
        let mut any_resolved = false;
        for arg_expr in args {
            let wrapped = format!("fn __j() {{ {arg_expr} }}");
            let out_opt = self
                .infer_ephemeral_fn_expr(&wrapped, None)
                .and_then(|fut_ty| {
                    let unref = unref_ty(&fut_ty);
                    let peeled = if unref.head_name() == Some("Pin")
                        && let Some(pa) = unref.args.first()
                    {
                        unref_ty(pa).peel_smart_ptr().clone()
                    } else {
                        unref.peel_smart_ptr().clone()
                    };
                    if let Some(o) = crate::tier2::helpers::extract_future_output_binding(&peeled) {
                        return Some(o);
                    }
                    let mut heads = Vec::new();
                    collect_type_heads(&peeled, &mut heads);
                    let wty = self.session.lower_type_expr(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &peeled,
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
                        if let Some(o) = self.session.normalize_assoc_ty(
                            &self.param_env.world_clauses,
                            &wty,
                            tid,
                            "Output",
                            &[],
                            &self.param_env.param_names,
                        ) {
                            return Some(o);
                        }
                    }
                    None
                });
            if let Some(o) = out_opt {
                any_resolved = true;
                outputs.push(o);
            } else {
                outputs.push(TypeExpr::simple("_"));
            }
        }
        if !any_resolved {
            return None;
        }
        if !is_try {
            return Some(TypeExpr::tuple(outputs));
        }
        let mut ok_tys: Vec<TypeExpr> = Vec::with_capacity(outputs.len());
        let mut err_ty: Option<TypeExpr> = None;
        for out in outputs {
            let expanded = if out.head_name() == Some("Result") && out.args.len() >= 2 {
                out
            } else {
                self.session.expand_type_alias_in_scope(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    out,
                )
            };
            if expanded.head_name() == Some("Result") {
                ok_tys.push(
                    expanded
                        .args
                        .first()
                        .cloned()
                        .unwrap_or_else(|| TypeExpr::simple("_")),
                );
                if err_ty.is_none()
                    && let Some(e) = expanded.args.get(1)
                    && !contains_wildcard(e)
                {
                    err_ty = Some(e.clone());
                }
            } else {
                ok_tys.push(TypeExpr::simple("_"));
            }
        }
        let mut res = TypeExpr::simple("Result");
        res.args = vec![
            TypeExpr::tuple(ok_tys),
            err_ty.unwrap_or_else(|| TypeExpr::simple("_")),
        ];
        Some(res)
    }

    /// Infer `tokio::select! { pat = fut => handler, ... }` / `futures::select!` by splitting
    /// top-level `=>` arms and evaluating the first non-diverging arm handler (binding `pat`
    /// from `(fut).await` in an ephemeral `async fn` sub-tree).
    pub(super) fn infer_select_macro(
        &mut self,
        macro_nid: u32,
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        // Statement-position `tokio::select! { ... };` (whose return value is discarded) always
        // has unit type `()` unless diverging — fast-return without spinning up ephemeral
        // sub-trees so large async files never allocate transient parser/scope memory!
        let parent_nid = self.tree.nodes[macro_nid as usize].parent;
        if parent_nid != u32::MAX
            && self.tree.nodes[parent_nid as usize].kind == SyntaxKind::MACRO_EXPR
        {
            let gp = self.tree.nodes[parent_nid as usize].parent;
            if gp != u32::MAX
                && self.tree.nodes[gp as usize].kind == SyntaxKind::EXPR_STMT
                && self.cursor_tok_opt.is_none()
            {
                return Some(TypeExpr::simple("()"));
            }
        }
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        if inner.is_empty() || inner.len() > 8192 {
            return None;
        }
        let body = inner
            .strip_prefix("biased")
            .and_then(|r| r.trim_start().strip_prefix(';'))
            .unwrap_or(inner)
            .trim();
        let bytes = body.as_bytes();
        let n = bytes.len();
        let mut arms: Vec<(&str, &str)> = Vec::new();
        let mut i = 0usize;
        while i < n && arms.len() < 8 {
            // Skip whitespace, comments, and stray commas between arms.
            loop {
                while i < n && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                    i += 1;
                }
                if let Some(next) = crate::text_scan::skip_rust_comment(bytes, i) {
                    i = next;
                    continue;
                }
                break;
            }
            if i >= n {
                break;
            }
            // Scan arm header up to top-level `=>`.
            let hdr_start = i;
            let mut depth = 0i32;
            let mut arrow_pos = None;
            while i < n {
                if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(bytes, i)
                {
                    i = next;
                    continue;
                }
                match bytes[i] {
                    b'(' | b'[' | b'{' => {
                        depth += 1;
                        i += 1;
                    }
                    b')' | b']' | b'}' => {
                        depth -= 1;
                        i += 1;
                    }
                    b'=' if depth == 0 && i + 1 < n && bytes[i + 1] == b'>' => {
                        arrow_pos = Some(i);
                        i += 2;
                        break;
                    }
                    _ => i += 1,
                }
            }
            let Some(ap) = arrow_pos else { break };
            let header = body[hdr_start..ap].trim();
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= n {
                break;
            }
            let h_start = i;
            if bytes[i] == b'{' {
                // Block handler ends at matching `}` (comma after block is optional).
                let mut bdepth = 0i32;
                while i < n {
                    match bytes[i] {
                        b'/' if i + 1 < n && bytes[i + 1] == b'/' => {
                            while i < n && bytes[i] != b'\n' {
                                i += 1;
                            }
                        }
                        b'"' => {
                            i += 1;
                            while i < n {
                                if bytes[i] == b'\\' {
                                    i += 2;
                                    continue;
                                }
                                if bytes[i] == b'"' {
                                    i += 1;
                                    break;
                                }
                                i += 1;
                            }
                        }
                        b'{' => {
                            bdepth += 1;
                            i += 1;
                        }
                        b'}' => {
                            bdepth -= 1;
                            i += 1;
                            if bdepth == 0 {
                                break;
                            }
                        }
                        _ => i += 1,
                    }
                }
                arms.push((header, body[h_start..i].trim()));
            } else {
                // Expression handler ends at top-level `,` or end of body.
                let mut edepth = 0i32;
                while i < n {
                    match bytes[i] {
                        b'/' if i + 1 < n && bytes[i + 1] == b'/' => {
                            while i < n && bytes[i] != b'\n' {
                                i += 1;
                            }
                        }
                        b'"' => {
                            i += 1;
                            while i < n {
                                if bytes[i] == b'\\' {
                                    i += 2;
                                    continue;
                                }
                                if bytes[i] == b'"' {
                                    i += 1;
                                    break;
                                }
                                i += 1;
                            }
                        }
                        b'(' | b'[' | b'{' => {
                            edepth += 1;
                            i += 1;
                        }
                        b')' | b']' | b'}' => {
                            edepth -= 1;
                            i += 1;
                        }
                        b',' if edepth == 0 => break,
                        _ => i += 1,
                    }
                }
                arms.push((header, body[h_start..i].trim()));
            }
        }
        if arms.is_empty() {
            return None;
        }
        let mut saw_never = false;
        let mut fallback: Option<TypeExpr> = None;
        for (header, handler) in arms {
            if handler.is_empty() {
                continue;
            }
            // Extract optional `pat = fut_expr` (before top-level `, if guard`).
            let binding = if header != "else" && header != "complete" {
                let hb = header.as_bytes();
                let mut d = 0i32;
                let mut eq_pos = None;
                let mut k = 0usize;
                while k < hb.len() {
                    match hb[k] {
                        b'(' | b'[' | b'{' => d += 1,
                        b')' | b']' | b'}' => d -= 1,
                        b'=' if d == 0
                            && hb.get(k + 1) != Some(&b'=')
                            && hb.get(k + 1) != Some(&b'>')
                            && (k == 0 || !matches!(hb[k - 1], b'!' | b'<' | b'>' | b'=')) =>
                        {
                            eq_pos = Some(k);
                            break;
                        }
                        _ => {}
                    }
                    k += 1;
                }
                eq_pos.map(|ep| {
                    let pat = header[..ep].trim();
                    let rhs_raw = header[ep + 1..].trim();
                    // Strip trailing top-level `, if <guard>`.
                    let rb = rhs_raw.as_bytes();
                    let mut rd = 0i32;
                    let mut fut_end = rb.len();
                    for idx in 0..rb.len() {
                        match rb[idx] {
                            b'(' | b'[' | b'{' => rd += 1,
                            b')' | b']' | b'}' => rd -= 1,
                            b',' if rd == 0
                                && rhs_raw[idx + 1..].trim_start().starts_with("if") =>
                            {
                                fut_end = idx;
                                break;
                            }
                            _ => {}
                        }
                    }
                    (pat, rhs_raw[..fut_end].trim())
                })
            } else {
                None
            };
            let wrapped = if let Some((pat, fut)) = binding
                && !pat.is_empty()
                && !fut.is_empty()
            {
                format!("async fn __s() {{ let {pat} = ({fut}).await; {handler} }}")
            } else {
                format!("fn __s() {{ {handler} }}")
            };
            let arm_ty = self.infer_ephemeral_fn_expr(&wrapped, expected);
            if let Some(ty) = arm_ty {
                if ty.head_name() == Some("!") {
                    saw_never = true;
                    continue;
                }
                if !contains_wildcard(&ty) {
                    return Some(ty);
                }
                if fallback.is_none() {
                    fallback = Some(ty);
                }
            }
        }
        fallback.or_else(|| saw_never.then(|| TypeExpr::simple("!")))
    }

    /// Workspace-defined single-expression `macro_rules!` unwrap/passthrough macros (`tri!(expr)`
    /// in `serde`, `ok!(expr)` in `clap_builder`, `uninterruptibly!(expr)` in `tokio`), strictly
    /// gated on verifying the macro actually resolves in this crate!
    pub(super) fn infer_try_unwrap_macro(
        &mut self,
        macro_nid: u32,
        short: &str,
        passthrough: bool,
    ) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_macro_in_crate = world
            .lookup_exact_symbol(short)
            .into_iter()
            .any(|(cid, _, k)| {
                matches!(k, DefKind::MacroRules | DefKind::MacroDef)
                    && (cid == self.crate_id || world.crate_reaches(cid, self.crate_id))
            });
        if !has_macro_in_crate {
            return None;
        }
        let mut inner_ty = self.infer_macro_inner_expr(macro_nid)?;
        if passthrough {
            return Some(inner_ty);
        }
        if !matches!(inner_ty.head_name(), Some("Result" | "Option" | "Poll")) {
            inner_ty = self.session.expand_type_alias_in_scope(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                inner_ty,
            );
        }
        Some(inner_ty.peel_try().clone())
    }

    /// `tokio_test` / `tokio` test assertion macros (`assert_ready!`, `assert_ready_ok!`,
    /// `assert_ready_err!`, `assert_pending!`, `assert_ok!`, `assert_err!`), strictly gated on
    /// `tokio`/`tokio_test` being reachable or defined in this crate!
    pub(super) fn infer_assert_poll_result_macro(
        &mut self,
        macro_nid: u32,
        short: &str,
    ) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_macro = world
            .lookup_exact_symbol(short)
            .into_iter()
            .any(|(cid, _, k)| {
                matches!(k, DefKind::MacroRules | DefKind::MacroDef)
                    && (cid == self.crate_id
                        || world.crate_reaches(cid, self.crate_id)
                        || world
                            .crates()
                            .get(cid as usize)
                            .is_some_and(|c| c.is_workspace != 0))
            });
        if !has_macro {
            return None;
        }
        if short == "assert_pending" {
            let _ = self.infer_macro_inner_expr(macro_nid);
            return Some(TypeExpr::simple("()"));
        }
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        let first = extract_first_macro_item(inner)?;
        const PREFIX: &str = "fn __m() { ";
        let wrapped = format!("{PREFIX}{first} }}");
        let map_span = self
            .src_offset_of_slice(first)
            .map(|off| (off, PREFIX.len() as u32));
        let mut ty = self.infer_ephemeral_fn_expr_at(&wrapped, None, map_span)?;
        let peel_poll = |t: TypeExpr| -> TypeExpr {
            let u = unref_ty(&t);
            if u.head_name() == Some("Poll") && !u.args.is_empty() {
                u.args[0].clone()
            } else {
                t
            }
        };
        let expand_res = |this: &mut Self, t: TypeExpr| -> TypeExpr {
            if t.head_name() == Some("Option")
                || (t.head_name() == Some("Result") && t.args.len() >= 2)
            {
                t
            } else {
                this.expand_type_alias_with_origin(t)
            }
        };
        match short {
            "assert_ready" => Some(peel_poll(ty)),
            "assert_ready_ok" => {
                ty = expand_res(self, peel_poll(ty));
                Some(ty.peel_try().clone())
            }
            "assert_ready_err" => {
                ty = expand_res(self, peel_poll(ty));
                let u = unref_ty(&ty);
                if u.head_name() == Some("Result") && u.args.len() >= 2 {
                    Some(u.args[1].clone())
                } else {
                    None
                }
            }
            "assert_ok" => {
                ty = expand_res(self, ty);
                Some(ty.peel_try().clone())
            }
            "assert_err" => {
                ty = expand_res(self, ty);
                let u = unref_ty(&ty);
                if u.head_name() == Some("Result") && u.args.len() >= 2 {
                    Some(u.args[1].clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Known ecosystem constructor macros (`serde_json::json!`, `clap::arg!`, `clap::value_parser!`),
    /// strictly gated on verifying the owning crate's type actually exists and is reachable in this world!
    pub(super) fn infer_known_crate_macro_type(
        &mut self,
        owner_crate_prefix: &str,
        ret_type_name: &str,
    ) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let mut fallback_def: Option<GlobalDefId> = None;
        let mut exact_def: Option<GlobalDefId> = None;
        for (cid, ldef, k) in world.lookup_exact_symbol(ret_type_name) {
            if !matches!(k, DefKind::Struct | DefKind::Enum) {
                continue;
            }
            if cid != self.crate_id && !world.crate_reaches(cid, self.crate_id) {
                continue;
            }
            let cname = world.crate_name(cid);
            if cname == owner_crate_prefix {
                exact_def = Some(GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                });
                break;
            }
            if fallback_def.is_none() && cname.starts_with(&format!("{owner_crate_prefix}_")) {
                fallback_def = Some(GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                });
            }
        }
        let target_def = exact_def.or(fallback_def)?;
        let info = self
            .session
            .resolver
            .def_info(target_def, self.session.overlay)?;
        let (oc, om) = self.session.resolver.origin_scope_for_def(
            target_def,
            info.owner_mod,
            self.session.overlay,
        );
        let mut ty = TypeExpr::simple(ret_type_name);
        ty.origin = Some((oc, om));
        Some(ty)
    }

    /// `snapbox::str![[...]]` snapshot-testing macro (used extensively in `clap` tests),
    /// gated on `snapbox` being reachable in this crate OR explicitly referenced in the test file!
    pub(super) fn infer_snapbox_str_macro(&mut self) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_snapbox = (0..world.crates().len()).any(|ci| {
            let c = ci as u16;
            world.crate_name(c) == "snapbox"
                && (c == self.crate_id || world.crate_reaches(c, self.crate_id))
        }) || self.src.contains("snapbox");
        if !has_snapbox {
            return None;
        }
        self.infer_known_crate_macro_type("snapbox", "Inline")
            .or_else(|| {
                let mut s = TypeExpr::simple("str");
                s.is_ref = true;
                Some(s)
            })
    }

    pub(super) fn infer_snapbox_unit_macro(&mut self) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_snapbox = (0..world.crates().len()).any(|ci| {
            let c = ci as u16;
            world.crate_name(c) == "snapbox"
                && (c == self.crate_id || world.crate_reaches(c, self.crate_id))
        }) || self.src.contains("snapbox");
        has_snapbox.then(|| TypeExpr::simple("()"))
    }

    /// `quote::quote!` / `quote::quote_spanned!` -> `proc_macro2::TokenStream`, strictly gated
    /// on `quote` / `proc_macro2` being reachable in this crate's dependency graph!
    pub(super) fn infer_quote_macro(&mut self) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_quote = (0..world.crates().len()).any(|ci| {
            let c = ci as u16;
            world.crate_name(c) == "quote"
                && (c == self.crate_id || world.crate_reaches(c, self.crate_id))
        });
        if !has_quote {
            return None;
        }
        self.infer_known_crate_macro_type("proc_macro2", "TokenStream")
    }

    /// `syn::parse_macro_input!(input as Ty)` -> `Ty`, strictly gated on `syn` being reachable!
    pub(super) fn infer_parse_macro_input(&mut self, macro_nid: u32) -> Option<TypeExpr> {
        let world = self.session.resolver.world();
        let has_syn = (0..world.crates().len()).any(|ci| {
            let c = ci as u16;
            world.crate_name(c) == "syn"
                && (c == self.crate_id || world.crate_reaches(c, self.crate_id))
        });
        if !has_syn {
            return None;
        }
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw = self.tree.node_text(self.src, tt).trim();
        let inner = strip_macro_delims(raw)?.trim();
        if let Some((_, rhs)) = inner.split_once(" as ") {
            let ty_txt = rhs.split_whitespace().next()?.trim();
            return parse_type_expr(ty_txt);
        }
        None
    }

    /// General workspace `macro_rules!` expression inference: checks fast return-shape heuristics
    /// first (`T!` -> `SyntaxKind`, `assert_eq_printed!` -> `()`), then falls back to bounded
    /// `rsym_mbe` expansion + ephemeral body inference (handling multi-arm recursive expression
    /// macros like `tower_test::assert_request_eq!` cleanly).
    pub(super) fn try_infer_same_crate_macro_call(
        &mut self,
        macro_nid: u32,
        mname: &str,
    ) -> Option<TypeExpr> {
        let segs: Vec<&str> = mname.split("::").filter(|s| !s.is_empty()).collect();
        if segs.is_empty() {
            return None;
        }
        let is_global = mname.starts_with("::");
        let defs = self.session.resolve_path_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &segs,
            is_global,
        );
        let macro_gid = defs
            .iter()
            .copied()
            .find(|&d| {
                d.crate_id == self.crate_id
                    && matches!(
                        self.session.resolver.def_kind(d, self.session.overlay),
                        Some(DefKind::MacroRules)
                    )
            })
            .or_else(|| {
                defs.into_iter().find(|&d| {
                    matches!(
                        self.session.resolver.def_kind(d, self.session.overlay),
                        Some(DefKind::MacroRules)
                    )
                })
            })?;
        if macro_gid.crate_id == self.crate_id
            && let Some(shape) = self.session.same_crate_macro_shape(macro_gid)
        {
            return Some(match shape {
                crate::tier2::session::SameCrateMacroShape::FixedType(ty) => ty,
                crate::tier2::session::SameCrateMacroShape::Unit => TypeExpr::simple("()"),
            });
        }
        if self.ephemeral_macro_depth >= 2 {
            return None;
        }
        let tt = self.tree.find_child(macro_nid, SyntaxKind::TOKEN_TREE)?;
        let raw_args = self.tree.node_text(self.src, tt).trim();
        if raw_args.is_empty() || raw_args.len() > 2048 {
            return None;
        }
        let mdef = self
            .session
            .macro_rules_def(macro_gid, macro_gid.crate_id == self.crate_id)?;
        let mut expanded = mdef.expand_str(raw_args)?;
        // Follow up to 3 direct self-recursive macro rules (e.g. 2-arg arm delegating to 3-arg arm).
        for _ in 0..3 {
            let trimmed = expanded.trim();
            let mut next_args: Option<&str> = None;
            if let Some(after) = trimmed.strip_prefix(&mdef.name)
                && let Some(rest) = after.trim_start().strip_prefix('!')
            {
                next_args = Some(rest.trim());
            } else if let Some(idx) = trimmed.find(&format!("::{}!", mdef.name)) {
                let prefix = &trimmed[..idx];
                if !prefix.contains(|c: char| c.is_whitespace() || matches!(c, '{' | '(' | ';')) {
                    next_args = Some(trimmed[idx + 2 + mdef.name.len() + 1..].trim());
                }
            }
            let Some(args) = next_args else {
                break;
            };
            let Some(next_exp) = mdef.expand_str(args) else {
                break;
            };
            expanded = next_exp;
        }
        let exp_trimmed = expanded.trim();
        if exp_trimmed.is_empty() || exp_trimmed.len() > 8192 {
            return None;
        }
        let wrapped = if exp_trimmed.contains(".await") {
            format!("async fn __m() {{ {exp_trimmed} }}")
        } else {
            format!("fn __m() {{ {exp_trimmed} }}")
        };
        self.infer_ephemeral_fn_expr(&wrapped, None)
    }

    /// Look up `static NAME: TY = ...` / `static NAME: TY;` inside same-file `thread_local!`,
    /// `tokio_thread_local!`, or `task_local!` blocks and synthesize `std::thread::LocalKey<TY>`
    /// or `tokio::task::LocalKey<TY>`.
    pub(super) fn find_same_file_thread_local_type(&self, name: &str) -> Option<TypeExpr> {
        if !name.bytes().next().is_some_and(|b| b.is_ascii_uppercase()) {
            return None;
        }
        let has_tl = self.src.contains("thread_local!");
        let has_task = self.src.contains("task_local!");
        if !has_tl && !has_task {
            return None;
        }
        let needle = format!("static {name}:");
        let pos = self.src.find(&needle)?;
        let before = &self.src[..pos];
        let after = &self.src[pos + needle.len()..];
        let eq_pos = after.find('=');
        let semi_pos = after.find(';');
        let is_task_local = match (eq_pos, semi_pos) {
            (Some(eq), Some(semi)) => semi < eq && has_task,
            (None, Some(_)) => has_task,
            _ => false,
        };
        let end_idx = if is_task_local {
            semi_pos?
        } else {
            let _ = before;
            eq_pos?
        };
        let ty_str = after[..end_idx].trim();
        let inner = parse_type_expr(ty_str)?;
        let mut lk = if is_task_local {
            TypeExpr::from_path(
                vec!["tokio".to_owned(), "task".to_owned(), "LocalKey".to_owned()],
                false,
            )
        } else {
            TypeExpr::from_path(
                vec!["std".to_owned(), "thread".to_owned(), "LocalKey".to_owned()],
                false,
            )
        };
        lk.args = vec![inner];
        Some(lk)
    }
}

pub(super) fn tuple_field_is_pub_in_sig(sig: &str, fidx: usize) -> bool {
    let Some(open_p) = sig.find('(') else {
        return false;
    };
    let Some(close_p) = sig.rfind(')') else {
        return false;
    };
    if close_p <= open_p {
        return false;
    }
    let inner = &sig[open_p + 1..close_p];
    inner
        .split(',')
        .nth(fidx)
        .is_some_and(|part| part.trim_start().starts_with("pub"))
}

pub(in crate::tier2) const CLOSURE_PARAM_PLACEHOLDER_PREFIX: &str = "__RsymClosureParam";

pub(super) fn make_impl_fn_mut(params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> TypeExpr {
    let out = ret.unwrap_or_else(|| TypeExpr::simple("()"));
    TypeExpr {
        path: vec!["FnMut".to_owned()],
        is_global: false,
        args: params,
        is_ref: false,
        is_mut_ref: false,
        is_raw_ptr: false,
        outer_wrapper: crate::sig::OuterWrapper::None,
        wrapper_layers: 0,
        ref_depth: 0,
        is_array: false,
        array_len: None,
        is_impl_trait: true,
        is_dyn_trait: false,
        assoc_bindings: vec![("Output".to_owned(), out)],
        origin: None,
    }
}

pub(in crate::tier2) fn wrap_unwrap_expected(inner: &TypeExpr) -> TypeExpr {
    let mut w = TypeExpr::simple(UNWRAP_EXPECTED_SENTINEL);
    w.args = vec![inner.clone()];
    w
}

#[inline]
pub(in crate::tier2) fn is_expected_sentinel(ty: &TypeExpr) -> bool {
    matches!(
        ty.head_name(),
        Some(UNWRAP_EXPECTED_SENTINEL | ITER_ITEM_EXPECTED_SENTINEL)
    )
}

pub(in crate::tier2) fn wrap_iter_item_expected(item: &TypeExpr) -> TypeExpr {
    let mut w = TypeExpr::simple(ITER_ITEM_EXPECTED_SENTINEL);
    w.args = vec![item.clone()];
    w
}

#[inline]
pub(in crate::tier2) fn unwrap_iter_item_expected(
    expected: Option<&TypeExpr>,
) -> Option<&TypeExpr> {
    let exp = expected?;
    (exp.head_name() == Some(ITER_ITEM_EXPECTED_SENTINEL))
        .then(|| exp.args.first())
        .flatten()
}

/// Derive the expected iterator `Item` type from a known `.collect()` target collection type
/// (e.g. `Vec<String>` -> `String`, `Result<Vec<T>, E>` -> `Result<T, E>`, `Option<Vec<T>>` ->
/// `Option<T>`, `HashMap<K, V>` -> `(K, V)`). Returns `None` when multiple valid item types
/// exist (e.g. `String`, which can be collected from `char`, `&str`, or `String`) or when the
/// item type is still a wildcard `_`.
pub(in crate::tier2) fn expected_collect_item_type(target: &TypeExpr) -> Option<TypeExpr> {
    if target.is_tuple() && target.args.len() == 2 {
        let a = expected_collect_item_type(&target.args[0])?;
        let b = expected_collect_item_type(&target.args[1])?;
        return Some(TypeExpr::tuple(vec![a, b]));
    }
    let head = target.head_name()?;
    match head {
        "Vec" | "HashSet" | "BTreeSet" | "FxHashSet" | "VecDeque" | "LinkedList" | "BinaryHeap"
        | "IndexSet" => {
            let elem = target.args.first()?;
            (elem.head_name() != Some("_")).then(|| elem.clone())
        }
        "Box" | "Arc" | "Rc" | "Cow" => {
            let inner = target.args.first()?;
            if inner.is_slice()
                && let Some(elem) = inner.args.first()
                && elem.head_name() != Some("_")
            {
                return Some(elem.clone());
            }
            None
        }
        "HashMap" | "BTreeMap" | "FxHashMap" | "IndexMap" => {
            let k = target.args.first()?;
            let v = target.args.get(1)?;
            if k.head_name() == Some("_") && v.head_name() == Some("_") {
                return None;
            }
            Some(TypeExpr::tuple(vec![k.clone(), v.clone()]))
        }
        "Result" => {
            let ok_target = target.args.first()?;
            let inner_item = expected_collect_item_type(ok_target)?;
            let err_ty = target
                .args
                .get(1)
                .cloned()
                .unwrap_or_else(|| TypeExpr::simple("_"));
            let mut r = TypeExpr::simple("Result");
            r.args = vec![inner_item, err_ty];
            Some(r)
        }
        "Option" => {
            let some_target = target.args.first()?;
            let inner_item = expected_collect_item_type(some_target)?;
            let mut o = TypeExpr::simple("Option");
            o.args = vec![inner_item];
            Some(o)
        }
        _ => None,
    }
}

pub(super) fn make_impl_fn_once(params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> TypeExpr {
    let out = ret.unwrap_or_else(|| TypeExpr::simple("()"));
    TypeExpr {
        path: vec!["FnOnce".to_owned()],
        is_global: false,
        args: params,
        is_ref: false,
        is_mut_ref: false,
        is_raw_ptr: false,
        outer_wrapper: crate::sig::OuterWrapper::None,
        wrapper_layers: 0,
        ref_depth: 0,
        is_array: false,
        array_len: None,
        is_impl_trait: true,
        is_dyn_trait: false,
        assoc_bindings: vec![("Output".to_owned(), out)],
        origin: None,
    }
}

pub(in crate::tier2) fn format_wrapper_prefix(ty: &TypeExpr) -> String {
    let mut prefix = String::new();
    let mut bits = ty.effective_wrapper_layers();
    if bits != 0 {
        while bits != 0 {
            match crate::sig::OuterWrapper::from_bits(bits) {
                crate::sig::OuterWrapper::SharedRef => prefix.push('&'),
                crate::sig::OuterWrapper::MutableRef => prefix.push_str("&mut "),
                crate::sig::OuterWrapper::ConstPtr => prefix.push_str("*const "),
                crate::sig::OuterWrapper::MutablePtr => prefix.push_str("*mut "),
                crate::sig::OuterWrapper::None => {}
            }
            bits >>= 3;
        }
    } else if ty.is_raw_ptr {
        if ty.is_mut_ref {
            prefix.push_str("*mut ");
        } else {
            prefix.push_str("*const ");
        }
    } else if ty.is_ref {
        let depth = ty.ref_depth.max(1) as usize;
        if ty.is_mut_ref {
            for _ in 1..depth {
                prefix.push('&');
            }
            prefix.push_str("&mut ");
        } else {
            for _ in 0..depth {
                prefix.push('&');
            }
        }
    }
    prefix
}

pub(in crate::tier2) fn format_type_with_wrappers(ty: &TypeExpr) -> String {
    let base_prefix = format_wrapper_prefix(ty);
    if base_prefix.is_empty()
        || (base_prefix == "&" && !ty.is_raw_ptr && ty.ref_depth <= 1)
        || (base_prefix == "&mut " && !ty.is_raw_ptr && ty.ref_depth <= 1)
    {
        if !ty.is_closure()
            && !ty.is_fn_ptr()
            && !ty.is_tuple()
            && !ty.is_slice()
            && !ty.args.is_empty()
        {
            let head = ty.head_name().unwrap_or("");
            let args: Vec<String> = ty.args.iter().map(format_type_with_wrappers).collect();
            let kw = if ty.is_impl_trait {
                "impl "
            } else if ty.is_dyn_trait {
                "dyn "
            } else {
                ""
            };
            return format!("{base_prefix}{kw}{head}<{}>", args.join(", "));
        }
        return ty.display_string();
    }
    let inner = unref_ty(ty);
    format!("{base_prefix}{}", format_type_with_wrappers(&inner))
}

pub(in crate::tier2) fn format_type_replacing_wildcards(ty: &TypeExpr) -> String {
    if ty.head_name() == Some("_") && !ty.is_tuple() && !ty.is_slice() {
        return format!("{}{{unknown}}", format_wrapper_prefix(ty));
    }
    if !ty.is_closure()
        && !ty.is_fn_ptr()
        && !ty.is_tuple()
        && !ty.is_slice()
        && !ty.args.is_empty()
    {
        let prefix = format_wrapper_prefix(ty);
        let head = ty.head_name().unwrap_or("");
        let args: Vec<String> = ty
            .args
            .iter()
            .map(format_type_replacing_wildcards)
            .collect();
        return format!("{prefix}{head}<{}>", args.join(", "));
    }
    format_type_with_wrappers(ty)
}

pub(in crate::tier2) fn format_fn_item_binding(b: &FnItemBinding) -> String {
    let gpart = if b.generic_args.is_empty() {
        String::new()
    } else {
        format!("<{}>", b.generic_args.join(", "))
    };
    let pstrs: Vec<String> = b
        .param_tys
        .iter()
        .map(format_type_replacing_wildcards)
        .collect();
    let ret = b
        .ret_ty
        .as_ref()
        .map(format_type_replacing_wildcards)
        .filter(|s| !s.is_empty() && s != "()");
    match ret {
        Some(r) => format!("fn {}{gpart}({}) -> {r}", b.fn_name, pstrs.join(", ")),
        None => format!("fn {}{gpart}({})", b.fn_name, pstrs.join(", ")),
    }
}

/// Extract an implicit format-argument capture identifier (`{aaaaa}` or `{aaaaa:?}`) at byte
/// offset `rel` inside a string or raw-string literal token (`format_args!("{aaaaa}")`).
pub(super) fn extract_format_arg_ident_at(tok: &str, rel: usize) -> Option<&str> {
    let bytes = tok.as_bytes();
    if rel > bytes.len() {
        return None;
    }
    // Scan left from `rel` to find enclosing `{` (stop on `}` or `"`).
    let mut open = None;
    let mut i = rel.min(bytes.len());
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b'{' => {
                // Skip escaped `{{` (even number of consecutive `{` right before).
                let mut count = 1usize;
                let mut k = i;
                while k > 0 && bytes[k - 1] == b'{' {
                    count += 1;
                    k -= 1;
                }
                if count % 2 == 1 {
                    open = Some(i);
                }
                break;
            }
            b'}' | b'"' => break,
            _ => {}
        }
    }
    let brace_pos = open?;
    let id_start = brace_pos + 1;
    if id_start >= bytes.len() {
        return None;
    }
    let first = bytes[id_start];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut id_end = id_start + 1;
    while id_end < bytes.len() && (bytes[id_end].is_ascii_alphanumeric() || bytes[id_end] == b'_') {
        id_end += 1;
    }
    // Must be followed by `}` or `:` (format spec).
    if !matches!(bytes.get(id_end), Some(b'}' | b':')) {
        return None;
    }
    // Cursor may sit anywhere in `[id_start, id_end]` (inclusive on both boundaries).
    if rel >= id_start && rel <= id_end {
        tok.get(id_start..id_end)
    } else {
        None
    }
}

pub(super) fn format_type_for_inlay(ty: &TypeExpr, sym_array_len: Option<&str>) -> String {
    if ty.is_array && ty.is_slice() {
        let mut prefix = String::new();
        if ty.is_ref {
            prefix.push('&');
            if ty.is_mut_ref {
                prefix.push_str("mut ");
            }
        }
        let inner = ty
            .args
            .first()
            .map(|a| format_type_for_inlay(a, None))
            .unwrap_or_else(|| "_".to_owned());
        if let Some(n) = ty.array_len {
            return format!("{prefix}[{inner}; {n}]");
        }
        if let Some(lbl) = sym_array_len {
            return format!("{prefix}[{inner}; {lbl}]");
        }
    }
    ty.display_string()
}

pub(super) fn extract_closure_param_names(
    tree: &SyntaxTree,
    src: &str,
    closure_nid: u32,
) -> Vec<String> {
    let mut names = Vec::new();
    let Some(pl) = tree.find_child(closure_nid, SyntaxKind::PARAM_LIST) else {
        return names;
    };
    for p in tree.child_nodes(pl) {
        if tree.nodes[p as usize].kind != SyntaxKind::PARAM {
            continue;
        }
        let pname = tree
            .child_nodes(p)
            .find(|&c| tree.nodes[c as usize].kind == SyntaxKind::IDENT_PAT)
            .and_then(|ip| tree.find_child(ip, SyntaxKind::NAME))
            .and_then(|n| tree.first_ident_tok(n))
            .map(|tid| tree.tok_text(src, tid).to_owned())
            .unwrap_or_default();
        names.push(pname);
    }
    names
}

pub(super) fn strip_macro_delims(raw: &str) -> Option<&str> {
    raw.strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| raw.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
        .or_else(|| raw.strip_prefix('{').and_then(|s| s.strip_suffix('}')))
}

pub(super) fn expand_same_file_expr_macro(
    src: &str,
    macro_name: &str,
    arg_inner: &str,
    depth: u8,
) -> Option<String> {
    if depth >= 4 {
        return None;
    }
    let needle = format!("macro_rules! {macro_name}");
    let pos = src.find(&needle)?;
    let after = &src[pos + needle.len()..];
    let brace = after.find('{')?;
    let bytes = after.as_bytes();
    let mut d = 0i32;
    let mut end_idx = None;
    for (i, &b) in bytes.iter().enumerate().skip(brace) {
        match b {
            b'{' => d += 1,
            b'}' => {
                d -= 1;
                if d == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let body = after[brace + 1..end_idx?].trim();
    // Parse single-arg rule `($var:expr) => { template }`
    let arrow = body.find("=>")?;
    let pat = strip_macro_delims(body[..arrow].trim())?.trim();
    let var = pat.strip_prefix('$')?.split(':').next()?.trim();
    if !is_simple_ident(var) {
        return None;
    }
    let rhs_after = body[arrow + 2..].trim();
    let rhs_open = rhs_after.as_bytes().first().copied()?;
    let rhs_close = match rhs_open {
        b'{' => b'}',
        b'(' => b')',
        b'[' => b']',
        _ => return None,
    };
    let mut rd = 0i32;
    let mut rhs_end = None;
    for (i, &b) in rhs_after.as_bytes().iter().enumerate() {
        if b == rhs_open {
            rd += 1;
        } else if b == rhs_close {
            rd -= 1;
            if rd == 0 {
                rhs_end = Some(i);
                break;
            }
        }
    }
    let tmpl = rhs_after[1..rhs_end?].trim();
    Some(tmpl.replace(&format!("${var}"), arg_inner))
}

pub(super) fn eval_simple_const_u64(s: &str) -> Option<u64> {
    pub(super) fn parse_expr(bytes: &[u8], pos: &mut usize) -> Option<u64> {
        let mut lhs = parse_term(bytes, pos)?;
        loop {
            skip_ws(bytes, pos);
            match bytes.get(*pos).copied() {
                Some(b'+') => {
                    *pos += 1;
                    lhs = lhs.checked_add(parse_term(bytes, pos)?)?;
                }
                Some(b'-') => {
                    *pos += 1;
                    lhs = lhs.checked_sub(parse_term(bytes, pos)?)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }
    pub(super) fn parse_term(bytes: &[u8], pos: &mut usize) -> Option<u64> {
        let mut lhs = parse_atom(bytes, pos)?;
        loop {
            skip_ws(bytes, pos);
            match bytes.get(*pos).copied() {
                Some(b'*') => {
                    *pos += 1;
                    lhs = lhs.checked_mul(parse_atom(bytes, pos)?)?;
                }
                Some(b'/') => {
                    *pos += 1;
                    let rhs = parse_atom(bytes, pos)?;
                    lhs = lhs.checked_div(rhs)?;
                }
                Some(b'%') => {
                    *pos += 1;
                    let rhs = parse_atom(bytes, pos)?;
                    lhs = lhs.checked_rem(rhs)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }
    pub(super) fn parse_atom(bytes: &[u8], pos: &mut usize) -> Option<u64> {
        skip_ws(bytes, pos);
        if bytes.get(*pos) == Some(&b'(') {
            *pos += 1;
            let v = parse_expr(bytes, pos)?;
            skip_ws(bytes, pos);
            if bytes.get(*pos) != Some(&b')') {
                return None;
            }
            *pos += 1;
            return Some(v);
        }
        let start = *pos;
        while *pos < bytes.len() && (bytes[*pos].is_ascii_alphanumeric() || bytes[*pos] == b'_') {
            *pos += 1;
        }
        let tok = std::str::from_utf8(&bytes[start..*pos]).ok()?;
        let clean = tok
            .trim_end_matches("usize")
            .trim_end_matches("u64")
            .trim_end_matches("u32")
            .trim_end_matches("u16")
            .trim_end_matches("u8")
            .trim_end_matches("i32")
            .replace('_', "");
        if let Some(hex) = clean
            .strip_prefix("0x")
            .or_else(|| clean.strip_prefix("0X"))
        {
            u64::from_str_radix(hex, 16).ok()
        } else {
            clean.parse::<u64>().ok()
        }
    }
    pub(super) fn skip_ws(bytes: &[u8], pos: &mut usize) {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    }
    let bytes = s.as_bytes();
    let mut pos = 0;
    let v = parse_expr(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    (pos == bytes.len()).then_some(v)
}

pub(in crate::tier2) fn branch_type_rank(ty: &TypeExpr) -> u8 {
    match ty.head_name() {
        Some("!" | "_") => 0,
        Some(VEC_MACRO_ELEM_PLACEHOLDER | UNINIT_LOCAL_PLACEHOLDER | NONE_ELEM_PLACEHOLDER) => 1,
        Some("Option" | "Result") if ty.args.is_empty() => 1,
        _ if contains_wildcard(ty)
            || type_expr_mentions_param(ty, VEC_MACRO_ELEM_PLACEHOLDER)
            || type_expr_mentions_param(ty, UNINIT_LOCAL_PLACEHOLDER)
            || type_expr_mentions_param(ty, NONE_ELEM_PLACEHOLDER)
            || has_bare_uninstantiated_placeholder(ty) =>
        {
            1
        }
        _ => 2,
    }
}

/// True iff `ty` contains an obviously uninstantiated stdlib/container generic parameter
/// (`Option` / `Result` with empty args, or `Vec<T>` / `HashMap<K, V>` with 1-char generic
/// placeholder args like `T`/`K`/`V`/`E` inside a tuple or container).
pub(super) fn has_bare_uninstantiated_placeholder(ty: &TypeExpr) -> bool {
    if matches!(ty.head_name(), Some("Option" | "Result")) && ty.args.is_empty() {
        return true;
    }
    if matches!(
        ty.head_name(),
        Some(
            "Vec"
                | "VecDeque"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
                | "FxHashMap"
                | "FxHashSet"
                | "IndexMap"
                | "IndexSet"
                | "Option"
                | "Result"
        )
    ) && ty.args.iter().any(|a| {
        a.path.len() == 1
            && !a.is_global
            && a.args.is_empty()
            && matches!(a.path[0].as_str(), "T" | "K" | "V" | "E" | "S")
    }) {
        return true;
    }
    ty.args.iter().any(has_bare_uninstantiated_placeholder)
}

pub(in crate::tier2) fn merge_branch_ty(cur: &mut Option<TypeExpr>, cand: Option<TypeExpr>) {
    let Some(c) = cand else {
        return;
    };
    let Some(existing) = cur.as_mut() else {
        *cur = Some(c);
        return;
    };
    let cur_rank = branch_type_rank(existing);
    let cand_rank = branch_type_rank(&c);
    if cand_rank > cur_rank {
        *existing = c;
    } else if cur_rank == 1 && cand_rank == 1 && existing.head_name() == c.head_name() {
        if existing.args.is_empty() && !c.args.is_empty() {
            *existing = c;
        } else if existing.args.len() == c.args.len() && !existing.args.is_empty() {
            for (ea, ca) in existing.args.iter_mut().zip(c.args.iter()) {
                let mut slot = Some(ea.clone());
                merge_branch_ty(&mut slot, Some(ca.clone()));
                if let Some(merged) = slot {
                    *ea = merged;
                }
            }
        } else if contains_wildcard(existing) {
            *existing = fill_wildcards(existing, &c);
        }
    }
}

pub(super) fn extract_derive_trait_names_from_attr(atxt: &str, out: &mut Vec<String>) {
    let t = atxt.trim();
    let Some(inner) = t.strip_prefix("#[").and_then(|s| s.strip_suffix(']')) else {
        return;
    };
    let inner = inner.trim();
    // Handle `derive(...)` and `cfg_attr(..., derive(...))`.
    let mut search = inner;
    while let Some(pos) = search.find("derive(") {
        let rest = &search[pos + "derive(".len()..];
        let Some(end) = rest.find(')') else {
            break;
        };
        for part in rest[..end].split(',') {
            let name = part.trim().rsplit("::").next().unwrap_or("").trim();
            if !name.is_empty() && !out.iter().any(|x| x == name) {
                out.push(name.to_owned());
            }
        }
        search = &rest[end + 1..];
    }
}

pub(super) fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn extract_first_macro_item(inner: &str) -> Option<&str> {
    let bytes = inner.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    let mut in_str = false;
    let mut in_char = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'\'' => {
                // Distinguish char literal `'a'` / `'\n'` from lifetime `'a`
                if bytes.get(i + 2) == Some(&b'\'')
                    || (bytes.get(i + 1) == Some(&b'\\') && bytes.get(i + 3) == Some(&b'\''))
                {
                    in_char = true;
                }
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = (depth - 1).max(0),
            b',' | b';' if depth == 0 => {
                let part = inner[..i].trim();
                return (!part.is_empty()).then_some(part);
            }
            _ => {}
        }
        i += 1;
    }
    let part = inner.trim();
    (!part.is_empty()).then_some(part)
}

pub(super) fn infer_literal_str(txt: &str) -> Option<TypeExpr> {
    if txt == "true" || txt == "false" {
        return Some(TypeExpr::simple("bool"));
    }
    if txt.starts_with('\'') && txt.ends_with('\'') && txt.len() >= 3 {
        return Some(TypeExpr::simple("char"));
    }
    if txt.starts_with("b\"") || txt.starts_with("br\"") || txt.starts_with("br#") {
        return Some(TypeExpr::slice(TypeExpr::simple("u8"), true));
    }
    if txt.starts_with('"') || txt.starts_with("r\"") || txt.starts_with("r#") {
        let mut s = TypeExpr::simple("str");
        s.is_ref = true;
        return Some(s);
    }
    crate::std_tables::infer_numeric_literal_type(txt).map(TypeExpr::simple)
}

pub(super) fn primitive_assoc_const_type(prim: &str, assoc: &str) -> Option<TypeExpr> {
    if crate::std_tables::is_int_prim(prim) {
        return match assoc {
            "MIN" | "MAX" => Some(TypeExpr::simple(prim)),
            "BITS" => Some(TypeExpr::simple("u32")),
            _ => None,
        };
    }
    match prim {
        "f32" | "f64" => match assoc {
            "MIN" | "MAX" | "MIN_POSITIVE" | "EPSILON" | "INFINITY" | "NEG_INFINITY" | "NAN" => {
                Some(TypeExpr::simple(prim))
            }
            "RADIX" | "MANTISSA_DIGITS" | "DIGITS" => Some(TypeExpr::simple("u32")),
            "MIN_EXP" | "MAX_EXP" | "MIN_10_EXP" | "MAX_10_EXP" => Some(TypeExpr::simple("i32")),
            _ => None,
        },
        "char" => match assoc {
            "MAX" | "REPLACEMENT_CHARACTER" => Some(TypeExpr::simple("char")),
            "UNICODE_VERSION" => Some(TypeExpr::tuple(vec![
                TypeExpr::simple("u8"),
                TypeExpr::simple("u8"),
                TypeExpr::simple("u8"),
            ])),
            _ => None,
        },
        _ => None,
    }
}

pub(in crate::tier2) fn type_expr_mentions_param(ty: &TypeExpr, name: &str) -> bool {
    if !ty.path.is_empty() && !ty.is_global && ty.path[0] == name {
        return true;
    }
    ty.args.iter().any(|a| type_expr_mentions_param(a, name))
        || ty
            .assoc_bindings
            .iter()
            .any(|(_, v)| type_expr_mentions_param(v, name))
}

/// Extract a simple local variable identifier from `x`, `(x)`, `&x`, `&mut x`.
pub(in crate::tier2) fn extract_simple_local_name(
    tree: &SyntaxTree,
    src: &str,
    mut nid: u32,
) -> Option<String> {
    for _ in 0..4 {
        match tree.nodes[nid as usize].kind {
            SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR => {
                nid = tree.first_non_attr_child(nid)?;
            }
            SyntaxKind::PATH_EXPR => {
                let path_node = tree.find_child(nid, SyntaxKind::PATH)?;
                if tree.find_child(path_node, SyntaxKind::PATH).is_some() {
                    return None;
                }
                let seg = tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)?;
                let tid = tree.first_ident_tok(seg)?;
                return Some(tree.tok_text(src, tid).to_owned());
            }
            _ => return None,
        }
    }
    None
}

/// Extract a lightweight non-primitive type path (`"Point"`, `"std::vec::IntoIter"`) for lazy
/// `inlayHint/resolve` lookup without triggering ANY symbol or shard resolution during viewport
/// `textDocument/inlayHint`.
pub(in crate::tier2) fn inlay_type_path(ty: &TypeExpr) -> Option<String> {
    if ty.is_closure() || ty.is_fn_ptr() || ty.is_tuple() || ty.is_slice() || ty.path.is_empty() {
        return None;
    }
    let head = ty.head_name()?;
    if head.is_empty() || head == "_" || crate::std_tables::is_stable_prim(head) {
        return None;
    }
    if ty.is_global {
        Some(format!("::{}", ty.path.join("::")))
    } else {
        Some(ty.path.join("::"))
    }
}

pub(super) fn scrub_unrefined_none_placeholder(ty: &mut TypeExpr) {
    if ty.head_name() == Some("Option")
        && ty.args.len() == 1
        && ty.args[0].head_name() == Some(NONE_ELEM_PLACEHOLDER)
    {
        // Keep `Option<_>` honest (`PartiallyUnknown`) instead of stripping args to bare `Option`!
        ty.args[0] = TypeExpr::simple("_");
        return;
    }
    for a in &mut ty.args {
        scrub_unrefined_none_placeholder(a);
    }
    for (_, v) in &mut ty.assoc_bindings {
        scrub_unrefined_none_placeholder(v);
    }
}

pub(super) fn substitute_self_assoc_in_ty(
    ty: &TypeExpr,
    assoc_map: &FxHashMap<String, TypeExpr>,
    depth: u8,
) -> TypeExpr {
    if depth >= 4 {
        return ty.clone();
    }
    if !ty.is_global
        && ty.path.len() == 2
        && ty.path[0] == "Self"
        && let Some(rhs) = assoc_map.get(&ty.path[1])
    {
        let mut out = rhs.clone();
        out.is_ref = ty.is_ref || out.is_ref;
        out.is_mut_ref = ty.is_mut_ref || out.is_mut_ref;
        return substitute_self_assoc_in_ty(&out, assoc_map, depth + 1);
    }
    let mut out = ty.clone();
    out.args = ty
        .args
        .iter()
        .map(|a| substitute_self_assoc_in_ty(a, assoc_map, depth + 1))
        .collect();
    out.assoc_bindings = ty
        .assoc_bindings
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                substitute_self_assoc_in_ty(v, assoc_map, depth + 1),
            )
        })
        .collect();
    out
}
