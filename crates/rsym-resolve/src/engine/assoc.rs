//! Block-local/lexical item, generic-parameter, primitive, `#[derive(...)]`, and `const`-expr
//! associated-item, field, and method resolution.

use super::*;

impl NavEngine {
    /// Resolve a nested item inside a block-local `mod m { struct S; }` referenced via
    /// `use m::S;` inside a function body (`use_inside_body`).
    pub(super) fn resolve_nested_local_mod_item(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        resolved_path: &Path,
        mut cur_mod_nid: u32,
        rel_path: &[String],
    ) -> Option<ResolvedDef> {
        for (idx, seg) in rel_path.iter().enumerate() {
            let target = crate::sig::strip_raw_ident(seg);
            let item_list = tree
                .find_child(cur_mod_nid, SyntaxKind::ITEM_LIST)
                .unwrap_or(cur_mod_nid);
            let mut found = None;
            for ch in tree.child_nodes(item_list) {
                let ck = tree.nodes[ch as usize].kind;
                if matches!(
                    ck,
                    SyntaxKind::STRUCT
                        | SyntaxKind::ENUM
                        | SyntaxKind::UNION
                        | SyntaxKind::TRAIT
                        | SyntaxKind::TYPE_ALIAS
                        | SyntaxKind::MODULE
                        | SyntaxKind::FN
                        | SyntaxKind::CONST
                        | SyntaxKind::STATIC
                ) && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                    && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == target
                {
                    found = Some((ch, ck));
                    break;
                }
            }
            let (nid, ck) = found?;
            if idx + 1 == rel_path.len() {
                if ck == SyntaxKind::FN {
                    let nn = tree.find_child(nid, SyntaxKind::NAME)?;
                    let tid = tree.first_ident_tok(nn)?;
                    let tok = tree.tokens[tid as usize];
                    return Some(self.format_span_def(
                        crate_id,
                        resolved_path,
                        src,
                        tok.byte_start,
                        tok.byte_end,
                        target.to_owned(),
                        "fn",
                    ));
                }
                return self.format_local_item_def(tree, crate_id, src, resolved_path, nid, ck);
            }
            if ck != SyntaxKind::MODULE {
                return None;
            }
            cur_mod_nid = nid;
        }
        None
    }

    /// Resolve a method call on a block-local `struct` whose `impl` block is also declared
    /// inside an enclosing `BLOCK_EXPR` (`method_call_inside_block`).
    pub(super) fn resolve_block_local_method_call(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        method_name: &str,
        loc_cache: &mut EphemeralLineCache,
        inherent_only: bool,
    ) -> Option<ResolvedDef> {
        let SourcePosCtx {
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            overlay,
        } = pos;
        let tok_id = tree.find_token_at(byte_offset)?;
        let mcall = tree
            .ancestors(tree.tokens[tok_id as usize].parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::METHOD_CALL_EXPR)?;
        let recv_nid = tree
            .child_nodes(mcall)
            .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::NAME_REF)?;
        // Determine local struct name of receiver (direct `Stwuct.a()`, `let s = Stwuct; s.a()`,
        // `let s: Opt = ...; s.a()`, or `let mut opt = Opt::try_parse_from(...).unwrap(); opt.a()`).
        let extract_init_head = |init_nid: u32| -> Option<String> {
            let mut cur = init_nid;
            for _ in 0..8 {
                let ck = tree.nodes[cur as usize].kind;
                match ck {
                    SyntaxKind::PATH_EXPR | SyntaxKind::RECORD_EXPR => {
                        if let Some(p) = tree.find_child(cur, SyntaxKind::PATH) {
                            let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
                            if !is_g && !segs.is_empty() {
                                return Some(segs[0].clone());
                            }
                        }
                        return None;
                    }
                    SyntaxKind::CALL_EXPR
                    | SyntaxKind::METHOD_CALL_EXPR
                    | SyntaxKind::TRY_EXPR
                    | SyntaxKind::PAREN_EXPR
                    | SyntaxKind::REF_EXPR => {
                        cur = tree.first_non_attr_child(cur)?;
                    }
                    _ => return None,
                }
            }
            None
        };
        let mut recv_ty_name: Option<String> = None;
        let mut self_impl_nid: Option<u32> = None;
        if tree.nodes[recv_nid as usize].kind == SyntaxKind::PATH_EXPR
            && tree.node_text(src, recv_nid).trim() == "self"
        {
            for anc in tree.ancestors(mcall) {
                if tree.nodes[anc as usize].kind == SyntaxKind::IMPL {
                    self_impl_nid = Some(anc);
                    let impl_txt = tree.node_text(src, anc);
                    let hdr_txt = impl_txt.split('{').next().unwrap_or("");
                    let hdr = parse_impl_header(hdr_txt);
                    if !hdr.self_type_head.is_empty() {
                        recv_ty_name = Some(hdr.self_type_head);
                    }
                    break;
                }
            }
        } else if tree.nodes[recv_nid as usize].kind == SyntaxKind::PATH_EXPR {
            let rstart = tree.nodes[recv_nid as usize].byte_start;
            if let Some(local) = crate::locals::resolve_local_in_tree(tree, src, rstart) {
                if let Some(dtok) = tree.find_token_at(local.decl_start) {
                    for anc in tree.ancestors(tree.tokens[dtok as usize].parent) {
                        if tree.nodes[anc as usize].kind == SyntaxKind::LET_STMT {
                            let mut seen_colon = false;
                            let mut seen_eq = false;
                            for &ch in &tree.nodes[anc as usize].children {
                                match ch {
                                    Child::Tok(t)
                                        if tree.tokens[t as usize].kind == SyntaxKind::COLON =>
                                    {
                                        seen_colon = true;
                                    }
                                    Child::Tok(t)
                                        if tree.tokens[t as usize].kind == SyntaxKind::EQ =>
                                    {
                                        seen_eq = true;
                                    }
                                    Child::Node(cid) if seen_colon && !seen_eq => {
                                        if let Some(p) = tree.find_child(cid, SyntaxKind::PATH) {
                                            let (segs, is_g) =
                                                crate::cursor::extract_path_segments(tree, src, p);
                                            if !is_g && segs.len() == 1 {
                                                recv_ty_name = segs.into_iter().next();
                                            }
                                        }
                                    }
                                    Child::Node(cid) if seen_eq => {
                                        if recv_ty_name.is_none() {
                                            recv_ty_name = extract_init_head(cid);
                                        }
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                            break;
                        }
                    }
                }
            } else if let Some(p) = tree.find_child(recv_nid, SyntaxKind::PATH) {
                let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
                if !is_g && segs.len() == 1 {
                    recv_ty_name = segs.into_iter().next();
                }
            }
        } else {
            recv_ty_name = extract_init_head(recv_nid);
        }
        let ty_name = recv_ty_name?;
        let LexicalTypeBinding::LocalItem {
            block_nid,
            item_nid,
            ..
        } = self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, &ty_name)?
        else {
            return None;
        };
        // If receiver is `self`, require the enclosing `impl` block to live lexically inside
        // `block_nid` so an outer module-level `impl Foo { fn test(&self) { struct Foo; self.m() } }`
        // never gets hijacked by a shadowing inner block-local `struct Foo`.
        if let Some(imp_nid) = self_impl_nid
            && !tree.ancestors(imp_nid).contains(&block_nid)
        {
            return None;
        }
        let target = crate::sig::strip_raw_ident(method_name);
        let stmt_list = tree
            .find_child(block_nid, SyntaxKind::STMT_LIST)
            .unwrap_or(block_nid);
        for ch in tree.child_nodes(stmt_list) {
            if tree.nodes[ch as usize].kind != SyntaxKind::IMPL {
                continue;
            }
            let impl_txt = tree.node_text(src, ch);
            let hdr_txt = impl_txt.split('{').next().unwrap_or("");
            let hdr = parse_impl_header(hdr_txt);
            if hdr.self_type_head != ty_name || (inherent_only && hdr.trait_path.is_some()) {
                continue;
            }
            let Some(ail) = tree.find_child(ch, SyntaxKind::ASSOC_ITEM_LIST) else {
                continue;
            };
            for item in tree.child_nodes(ail) {
                if tree.nodes[item as usize].kind == SyntaxKind::FN
                    && let Some(nn) = tree.find_child(item, SyntaxKind::NAME)
                    && let Some(ntid) = tree.first_ident_tok(nn)
                    && crate::sig::strip_raw_ident(tree.tok_text(src, ntid)) == target
                {
                    let ntok = tree.tokens[ntid as usize];
                    return Some(self.format_span_def(
                        crate_id,
                        resolved_path,
                        src,
                        ntok.byte_start,
                        ntok.byte_end,
                        target.to_owned(),
                        "fn",
                    ));
                }
            }
        }
        if inherent_only {
            return None;
        }
        // Check `#[derive(...)]` traits on the block-local struct/enum (`#[derive(Parser)] struct Opt`).
        if let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let derived = self.resolve_local_item_derived_assoc_defs(
                NavCursor {
                    tree,
                    src,
                    byte_offset,
                },
                NavScopeCtx {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item,
                    overlay,
                },
                item_nid,
                target,
                loc_cache,
            );
            if derived.len() == 1 {
                return derived.into_iter().next();
            }
        }
        None
    }

    /// Resolve a field inside a block-local `struct`, `union`, or `enum` struct variant
    /// declaration (e.g. `Opt { arg: 42 }` or `BraceOwner::IfBranch { root_if }` in a fn).
    pub(super) fn resolve_local_record_field_def(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        item_nid: u32,
        kind: SyntaxKind,
        field_name: &str,
    ) -> Option<ResolvedDef> {
        let SourcePosCtx {
            crate_id,
            resolved_path,
            src,
            ..
        } = pos;
        if !matches!(
            kind,
            SyntaxKind::STRUCT | SyntaxKind::UNION | SyntaxKind::VARIANT
        ) {
            return None;
        }
        let target = crate::sig::strip_raw_ident(field_name);
        let field_list = tree.find_child(item_nid, SyntaxKind::RECORD_FIELD_LIST)?;
        for ch in tree.child_nodes(field_list) {
            if tree.nodes[ch as usize].kind != SyntaxKind::RECORD_FIELD {
                continue;
            }
            let Some(nn) = tree.find_child(ch, SyntaxKind::NAME) else {
                continue;
            };
            let Some(tid) = tree.first_ident_tok(nn) else {
                continue;
            };
            if crate::sig::strip_raw_ident(tree.tok_text(src, tid)) != target {
                continue;
            }
            let tok = tree.tokens[tid as usize];
            let sig = clean_sig_attrs(tree.node_text(src, ch).trim());
            return Some(self.format_local_span_def(
                crate_id,
                resolved_path,
                src,
                tok.byte_start,
                tok.byte_end.saturating_sub(tok.byte_start),
                u32::MAX - 2,
                target.to_owned(),
                "field",
                sig,
                "local".to_owned(),
            ));
        }
        None
    }

    /// Resolve a record literal/pattern field on a block-local `struct`/`union` (`Opt { arg }`)
    /// or block-local `enum` struct variant (`LocalEnum::Var { field }`).
    pub(super) fn resolve_local_record_path_field_def(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        struct_path: &[String],
        field_name: &str,
    ) -> Option<ResolvedDef> {
        match struct_path {
            [head] => {
                let LexicalTypeBinding::LocalItem { item_nid, kind, .. } = self
                    .lookup_lexical_type_binding(
                        tree,
                        pos.crate_id,
                        pos.src,
                        pos.byte_offset,
                        head,
                    )?
                else {
                    return None;
                };
                self.resolve_local_record_field_def(tree, pos, item_nid, kind, field_name)
            }
            [enum_head, variant_name] => {
                let LexicalTypeBinding::LocalItem {
                    item_nid,
                    kind: SyntaxKind::ENUM,
                    ..
                } = self.lookup_lexical_type_binding(
                    tree,
                    pos.crate_id,
                    pos.src,
                    pos.byte_offset,
                    enum_head,
                )?
                else {
                    return None;
                };
                let want_var = crate::sig::strip_raw_ident(variant_name);
                let vlist = tree.find_child(item_nid, SyntaxKind::VARIANT_LIST)?;
                let var_nid = tree.child_nodes(vlist).find(|&vn| {
                    tree.nodes[vn as usize].kind == SyntaxKind::VARIANT
                        && tree
                            .find_child(vn, SyntaxKind::NAME)
                            .and_then(|nn| tree.first_ident_tok(nn))
                            .is_some_and(|tid| {
                                crate::sig::strip_raw_ident(tree.tok_text(pos.src, tid)) == want_var
                            })
                })?;
                self.resolve_local_record_field_def(
                    tree,
                    pos,
                    var_nid,
                    SyntaxKind::VARIANT,
                    field_name,
                )
            }
            _ => None,
        }
    }

    /// Resolve a field access (`o.name`) when the receiver is provably typed as a block-local
    /// `struct`/`union` (via `let o = Opt { ... }`, `Opt { ... }.name`, or explicit type
    /// annotation `let o: Opt = ...` / `fn f(o: &Opt)`).
    pub(super) fn resolve_local_field_access_def(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        resolved_path: &Path,
        field_name: &str,
    ) -> Option<ResolvedDef> {
        let tok_id = tree.find_token_at(byte_offset)?;
        let field_expr = tree
            .ancestors(tree.tokens[tok_id as usize].parent)
            .into_iter()
            .find(|&n| tree.nodes[n as usize].kind == SyntaxKind::FIELD_EXPR)?;
        // First non-NAME_REF child node of FIELD_EXPR is the receiver expression.
        let recv_nid = tree
            .child_nodes(field_expr)
            .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::NAME_REF)?;

        let extract_single_type_name = |ty_nid: u32| -> Option<String> {
            let mut cur = ty_nid;
            loop {
                match tree.nodes[cur as usize].kind {
                    SyntaxKind::REF_TYPE | SyntaxKind::PTR_TYPE | SyntaxKind::PAREN_TYPE => {
                        cur = tree.child_nodes(cur).next()?;
                    }
                    SyntaxKind::PATH_TYPE => {
                        let path = tree.find_child(cur, SyntaxKind::PATH)?;
                        let (segs, is_global) =
                            crate::cursor::extract_path_segments(tree, src, path);
                        if !is_global && segs.len() == 1 {
                            return Some(segs.into_iter().next().unwrap());
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
        };

        let extract_record_expr_name = |expr_nid: u32| -> Option<String> {
            let mut cur = expr_nid;
            loop {
                match tree.nodes[cur as usize].kind {
                    SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR => {
                        cur = tree.child_nodes(cur).next()?;
                    }
                    SyntaxKind::RECORD_EXPR => {
                        let path = tree.find_child(cur, SyntaxKind::PATH)?;
                        let (segs, is_global) =
                            crate::cursor::extract_path_segments(tree, src, path);
                        if !is_global && segs.len() == 1 {
                            return Some(segs.into_iter().next().unwrap());
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
        };

        let type_name = match tree.nodes[recv_nid as usize].kind {
            SyntaxKind::RECORD_EXPR | SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR => {
                extract_record_expr_name(recv_nid)?
            }
            SyntaxKind::PATH_EXPR => {
                let recv_start = tree.nodes[recv_nid as usize].byte_start;
                if tree.node_text(src, recv_nid).trim() == "self" {
                    // Inside a block-local `impl ... for LocalStruct { fn f(&self) { self.field } }`.
                    let mut found_self = None;
                    let mut cur = tree.nodes[field_expr as usize].parent;
                    while cur != u32::MAX {
                        let k = tree.nodes[cur as usize].kind;
                        if k == SyntaxKind::IMPL {
                            let imp_txt = tree.node_text(src, cur);
                            let hdr =
                                parse_impl_header(imp_txt.split('{').next().unwrap_or(imp_txt));
                            if !hdr.self_type_head.is_empty() {
                                found_self = Some(hdr.self_type_head);
                            }
                            break;
                        }
                        if k == SyntaxKind::MODULE {
                            break;
                        }
                        cur = tree.nodes[cur as usize].parent;
                    }
                    found_self?
                } else {
                    let local = crate::locals::resolve_local_in_tree(tree, src, recv_start)?;
                    let decl_tok = tree.find_token_at(local.decl_start)?;
                    let mut found = None;
                    for anc in tree.ancestors(tree.tokens[decl_tok as usize].parent) {
                        match tree.nodes[anc as usize].kind {
                            SyntaxKind::LET_STMT => {
                                for ch in tree.child_nodes(anc) {
                                    let k = tree.nodes[ch as usize].kind;
                                    if matches!(
                                        k,
                                        SyntaxKind::PATH_TYPE
                                            | SyntaxKind::REF_TYPE
                                            | SyntaxKind::PTR_TYPE
                                            | SyntaxKind::PAREN_TYPE
                                    ) && let Some(tn) = extract_single_type_name(ch)
                                    {
                                        found = Some(tn);
                                        break;
                                    }
                                    if let Some(tn) = extract_record_expr_name(ch) {
                                        found = Some(tn);
                                        break;
                                    }
                                }
                                break;
                            }
                            SyntaxKind::PARAM => {
                                for ch in tree.child_nodes(anc) {
                                    if let Some(tn) = extract_single_type_name(ch) {
                                        found = Some(tn);
                                        break;
                                    }
                                }
                                break;
                            }
                            SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR => break,
                            _ => {}
                        }
                    }
                    found?
                }
            }
            _ => return None,
        };

        let LexicalTypeBinding::LocalItem { item_nid, kind, .. } =
            self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, &type_name)?
        else {
            return None;
        };
        self.resolve_local_record_field_def(
            tree,
            SourcePosCtx {
                crate_id,
                file_id: 0,
                resolved_path,
                src,
                byte_offset,
                overlay: None,
            },
            item_nid,
            kind,
            field_name,
        )
    }

    /// Resolve a block-local `const` or `static` item declared in an enclosing `BLOCK_EXPR`.
    pub(crate) fn lookup_lexical_value_item(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        name: &str,
    ) -> Option<(u32, SyntaxKind)> {
        let target = crate::sig::strip_raw_ident(name);
        if target.is_empty() || matches!(target, "self" | "super" | "crate" | "Self") {
            return None;
        }
        let tok_id = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        })?;
        for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::MODULE {
                break;
            }
            if k == SyntaxKind::BLOCK_EXPR {
                let stmt_list = tree.find_child(anc, SyntaxKind::STMT_LIST).unwrap_or(anc);
                for ch in tree.child_nodes(stmt_list) {
                    let ck = tree.nodes[ch as usize].kind;
                    if matches!(ck, SyntaxKind::CONST | SyntaxKind::STATIC) {
                        if !self.is_syntax_item_cfg_active(crate_id, tree.node_text(src, ch)) {
                            continue;
                        }
                        if let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                            && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == target
                        {
                            return Some((ch, ck));
                        }
                    }
                }
            }
        }
        None
    }

    /// Resolve the innermost lexical type-namespace binding for `name` at `byte_offset`
    /// (enclosing block-local items/uses and E0401-visible generic parameters, innermost first).
    pub(crate) fn lookup_lexical_type_binding(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        name: &str,
    ) -> Option<LexicalTypeBinding> {
        let target = crate::sig::strip_raw_ident(name);
        if target.is_empty() || matches!(target, "self" | "super" | "crate" | "Self") {
            return None;
        }
        let tok_id = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        })?;
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let mut prev_generic_owner: Option<u32> = None;
        let mut generics_blocked = false;

        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::MODULE {
                break;
            }
            if k == SyntaxKind::BLOCK_EXPR {
                let stmt_list = tree.find_child(anc, SyntaxKind::STMT_LIST).unwrap_or(anc);
                // Check block-local items first, then active block-local explicit `use`.
                let mut local_use_hit: Option<crate::module_tree::ParsedImport> = None;
                for ch in tree.child_nodes(stmt_list) {
                    let ck = tree.nodes[ch as usize].kind;
                    match ck {
                        SyntaxKind::STRUCT
                        | SyntaxKind::ENUM
                        | SyntaxKind::UNION
                        | SyntaxKind::TRAIT
                        | SyntaxKind::TYPE_ALIAS
                        | SyntaxKind::MODULE => {
                            if !self.is_syntax_item_cfg_active(crate_id, tree.node_text(src, ch)) {
                                continue;
                            }
                            if let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                                && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == target
                            {
                                return Some(LexicalTypeBinding::LocalItem {
                                    block_nid: anc,
                                    item_nid: ch,
                                    kind: ck,
                                });
                            }
                        }
                        SyntaxKind::USE if local_use_hit.is_none() => {
                            let use_txt = tree.node_text(src, ch);
                            if !self.is_syntax_item_cfg_active(crate_id, use_txt) {
                                continue;
                            }
                            for imp in crate::overlay::parse_use_statement_text(use_txt, false) {
                                if !imp.is_glob
                                    && !imp.is_extern_crate
                                    && imp.alias != "_"
                                    && !imp.path.is_empty()
                                    && imp.local_name() == Some(target)
                                {
                                    local_use_hit = Some(imp);
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(imp) = local_use_hit {
                    return Some(LexicalTypeBinding::LocalUse(imp));
                }
            }
            if !generics_blocked
                && matches!(
                    k,
                    SyntaxKind::FN
                        | SyntaxKind::IMPL
                        | SyntaxKind::STRUCT
                        | SyntaxKind::ENUM
                        | SyntaxKind::UNION
                        | SyntaxKind::TRAIT
                        | SyntaxKind::TYPE_ALIAS
                )
            {
                if let Some(prev) = prev_generic_owner {
                    let prev_parent = tree.nodes[prev as usize].parent;
                    let inherits = matches!(k, SyntaxKind::IMPL | SyntaxKind::TRAIT)
                        && prev_parent != u32::MAX
                        && tree.nodes[prev_parent as usize].kind == SyntaxKind::ASSOC_ITEM_LIST
                        && tree.nodes[prev_parent as usize].parent == anc;
                    if !inherits {
                        generics_blocked = true;
                        continue;
                    }
                }
                if let Some(pk) = Self::item_generic_param_kind(tree, src, anc, target) {
                    return Some(if pk == SyntaxKind::CONST_PARAM {
                        LexicalTypeBinding::GenericConstParam
                    } else {
                        LexicalTypeBinding::GenericTypeParam
                    });
                }
                prev_generic_owner = Some(anc);
            }
        }
        None
    }

    /// Follow a bounded chain of block-local `type Alias = Target;` aliases within `tree` so
    /// use-site aliases and `impl Alias { ... }` resolve to the same underlying local item identity.
    #[cold]
    #[inline(never)]
    fn unwrap_local_type_alias_binding(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        mut block_nid: u32,
        mut item_nid: u32,
        mut kind: SyntaxKind,
    ) -> (u32, u32, SyntaxKind) {
        let mut visited: [u32; 4] = [u32::MAX; 4];
        for slot_idx in 0..visited.len() {
            if kind != SyntaxKind::TYPE_ALIAS {
                break;
            }
            visited[slot_idx] = item_nid;
            let txt = tree.node_text(src, item_nid);
            let Some((_, rhs_raw)) = txt.split_once('=') else {
                break;
            };
            let rhs = rhs_raw.trim().trim_end_matches(';').trim();
            // Only follow simple unqualified local type heads (`Foo` or `Foo<...>`).
            let head = rhs.split('<').next().unwrap_or(rhs).trim();
            if head.is_empty()
                || head.contains("::")
                || head
                    .bytes()
                    .any(|b| b.is_ascii_whitespace() || matches!(b, b'(' | b'[' | b'&' | b'*'))
            {
                break;
            }
            let probe_off = tree.nodes[item_nid as usize].byte_start;
            let Some(LexicalTypeBinding::LocalItem {
                block_nid: next_block,
                item_nid: next_item,
                kind: next_kind,
            }) = self.lookup_lexical_type_binding(tree, crate_id, src, probe_off, head)
            else {
                break;
            };
            if visited.contains(&next_item) {
                break;
            }
            block_nid = next_block;
            item_nid = next_item;
            kind = next_kind;
        }
        (block_nid, item_nid, kind)
    }

    /// Collect all `ASSOC_ITEM_LIST` node IDs belonging to a block-local type or trait
    /// (`decl_block_nid`, `item_nid`, `item_kind`).
    ///
    /// Matches each candidate inherent `impl` by resolving its `Self` type in the `impl`'s own
    /// lexical scope and requiring the exact same underlying local item identity (`target_item`),
    /// preventing nested shadowed types from mixing in outer `impl` blocks while preserving
    /// multiple inherent `impl` blocks and local type aliases for the same type.
    #[cold]
    #[inline(never)]
    pub(crate) fn collect_local_item_assoc_lists(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        decl_block_nid: u32,
        item_nid: u32,
        item_kind: SyntaxKind,
    ) -> Vec<u32> {
        let (target_block, target_item, target_kind) = self.unwrap_local_type_alias_binding(
            tree,
            crate_id,
            src,
            decl_block_nid,
            item_nid,
            item_kind,
        );
        let mut assoc_lists: Vec<u32> = Vec::new();
        if target_kind == SyntaxKind::TRAIT {
            if let Some(ail) = tree.find_child(target_item, SyntaxKind::ASSOC_ITEM_LIST) {
                assoc_lists.push(ail);
            }
            return assoc_lists;
        }
        if !matches!(
            target_kind,
            SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION | SyntaxKind::TYPE_ALIAS
        ) {
            return assoc_lists;
        }
        if target_block == u32::MAX || (target_block as usize) >= tree.nodes.len() {
            return assoc_lists;
        }

        // Only `impl`s within `target_block` (and its nested non-module blocks) can ever see
        // `target_item`; an `impl` in any ancestor block strictly outside `target_block` is out
        // of scope for `target_item` and must never be collected.
        let mut stack: Vec<u32> = vec![target_block];
        while let Some(nid) = stack.pop() {
            if (nid as usize) >= tree.nodes.len() {
                continue;
            }
            let k = tree.nodes[nid as usize].kind;
            if k == SyntaxKind::MODULE && nid != target_block {
                continue;
            }
            if k == SyntaxKind::IMPL {
                let imp_txt = tree.node_text(src, nid);
                if self.is_syntax_item_cfg_active(crate_id, imp_txt)
                    && let Some(ail) = tree.find_child(nid, SyntaxKind::ASSOC_ITEM_LIST)
                {
                    let hdr_start = tree.nodes[nid as usize].byte_start as usize;
                    let hdr_end = tree.nodes[ail as usize].byte_start as usize;
                    if hdr_start < hdr_end && hdr_end <= src.len() {
                        let hdr = parse_impl_header(&src[hdr_start..hdr_end]);
                        if hdr.trait_head.is_none() && hdr.self_type_path.len() == 1 {
                            let probe_off = tree.nodes[nid as usize].byte_start;
                            if let Some(LexicalTypeBinding::LocalItem {
                                block_nid: self_block,
                                item_nid: self_item,
                                kind: self_kind,
                            }) = self.lookup_lexical_type_binding(
                                tree,
                                crate_id,
                                src,
                                probe_off,
                                &hdr.self_type_path[0],
                            ) {
                                let (_, resolved_self_item, _) = self
                                    .unwrap_local_type_alias_binding(
                                        tree, crate_id, src, self_block, self_item, self_kind,
                                    );
                                if resolved_self_item == target_item {
                                    assoc_lists.push(ail);
                                }
                            }
                        }
                    }
                }
            }
            for ch in tree.child_nodes(nid) {
                stack.push(ch);
            }
        }
        rsym_store::sort_unstable_by_cmp(&mut assoc_lists, |&a, &b| {
            tree.nodes[a as usize]
                .byte_start
                .cmp(&tree.nodes[b as usize].byte_start)
        });
        assoc_lists
    }

    /// Resolve an associated item (`const`/`fn`/`type`) on a function/block-local type or trait
    /// declaration directly from the spliced `SyntaxTree` (zero shard/overlay footprint).
    #[cold]
    #[inline(never)]
    pub(super) fn resolve_local_item_assoc_defs(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        decl_block_nid: u32,
        item_nid: u32,
        item_kind: SyntaxKind,
        assoc_name: &str,
    ) -> Vec<ResolvedDef> {
        let SourcePosCtx {
            crate_id,
            resolved_path,
            src,
            byte_offset,
            ..
        } = pos;
        let clean_assoc = crate::sig::strip_raw_ident(assoc_name);
        let ns = Self::cursor_assoc_namespace(tree, byte_offset);
        let kind_matches_ns = |ck: SyntaxKind| -> bool {
            match ns {
                AssocNamespace::Type => ck == SyntaxKind::TYPE_ALIAS,
                AssocNamespace::ConstOnly => ck == SyntaxKind::CONST,
                AssocNamespace::ValueCall => matches!(ck, SyntaxKind::FN | SyntaxKind::CONST),
                AssocNamespace::Value => matches!(ck, SyntaxKind::CONST | SyntaxKind::FN),
                AssocNamespace::Any => {
                    matches!(
                        ck,
                        SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::TYPE_ALIAS
                    )
                }
            }
        };

        let assoc_lists = self.collect_local_item_assoc_lists(
            tree,
            crate_id,
            src,
            decl_block_nid,
            item_nid,
            item_kind,
        );

        if assoc_lists.is_empty() {
            return Vec::new();
        }
        let line_idx = LineIndex::new(src);
        let file_str = resolved_path.to_string_lossy().into_owned();
        let crate_name = self.world.crate_name(crate_id).to_owned();
        let mut out: Vec<ResolvedDef> = Vec::new();
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        for ail in assoc_lists {
            for member in tree.child_nodes(ail) {
                let mk = tree.nodes[member as usize].kind;
                if !kind_matches_ns(mk) {
                    continue;
                }
                let mtxt = tree.node_text(src, member);
                if !self.is_syntax_item_cfg_active(crate_id, mtxt) {
                    continue;
                }
                let Some(nn) = tree.find_child(member, SyntaxKind::NAME) else {
                    continue;
                };
                let Some(tid) = tree.first_ident_tok(nn) else {
                    continue;
                };
                if crate::sig::strip_raw_ident(tree.tok_text(src, tid)) != clean_assoc {
                    continue;
                }
                let name_start = tree.tokens[tid as usize].byte_start;
                let name_end = tree.tokens[tid as usize].byte_end;
                if !seen.insert(name_start) {
                    continue;
                }
                let (line, col) = line_idx.line_col(name_start);
                let (end_line, end_col) = line_idx.line_col(name_end);
                let kind_str = match mk {
                    SyntaxKind::FN => "fn",
                    SyntaxKind::CONST => "const",
                    SyntaxKind::TYPE_ALIAS => "type",
                    _ => continue,
                };
                let sig = mtxt
                    .split('{')
                    .next()
                    .unwrap_or(mtxt)
                    .trim()
                    .trim_end_matches(';')
                    .to_owned();
                out.push(ResolvedDef {
                    crate_name: crate_name.clone(),
                    crate_id,
                    local_def: u32::MAX,
                    name: clean_assoc.to_owned(),
                    kind: kind_str.to_owned(),
                    visibility: String::new(),
                    signature: sig,
                    module_path: crate_name.clone(),
                    location: Location {
                        file: file_str.clone(),
                        line,
                        col,
                        end_line,
                        end_col,
                        byte_start: name_start,
                        byte_len: name_end.saturating_sub(name_start),
                    },
                });
            }
        }
        out
    }

    fn cursor_assoc_namespace(tree: &SyntaxTree, byte_offset: u32) -> AssocNamespace {
        let Some(tok_id) = tree.find_token_at(byte_offset) else {
            return AssocNamespace::Any;
        };
        let mut cur = tree.tokens[tok_id as usize].parent;
        let mut outer_path = None;
        while cur != u32::MAX && (cur as usize) < tree.nodes.len() {
            if tree.nodes[cur as usize].kind == SyntaxKind::PATH {
                outer_path = Some(cur);
            } else if outer_path.is_some() {
                break;
            }
            cur = tree.nodes[cur as usize].parent;
        }
        let Some(path_nid) = outer_path else {
            return AssocNamespace::Any;
        };
        let parent = tree.nodes[path_nid as usize].parent;
        if parent == u32::MAX || (parent as usize) >= tree.nodes.len() {
            return AssocNamespace::Any;
        }
        match tree.nodes[parent as usize].kind {
            SyntaxKind::PATH_TYPE => AssocNamespace::Type,
            SyntaxKind::PATH_PAT => AssocNamespace::ConstOnly,
            SyntaxKind::PATH_EXPR => {
                let gp = tree.nodes[parent as usize].parent;
                if gp != u32::MAX
                    && (gp as usize) < tree.nodes.len()
                    && tree.nodes[gp as usize].kind == SyntaxKind::CALL_EXPR
                    && tree.child_nodes(gp).next() == Some(parent)
                {
                    AssocNamespace::ValueCall
                } else {
                    AssocNamespace::Value
                }
            }
            _ => AssocNamespace::Any,
        }
    }

    fn extract_item_generics(tree: &SyntaxTree, src: &str, item_nid: u32) -> ParsedGenerics {
        let node = &tree.nodes[item_nid as usize];
        let start = node.byte_start;
        if start == u32::MAX {
            return ParsedGenerics::default();
        }
        let slice_to = |end: u32| -> &str {
            if start >= end {
                ""
            } else {
                &src[(start as usize).min(src.len())..(end as usize).min(src.len())]
            }
        };
        match node.kind {
            SyntaxKind::FN => {
                let end = tree
                    .find_child(item_nid, SyntaxKind::BLOCK_EXPR)
                    .map(|b| tree.nodes[b as usize].byte_start)
                    .unwrap_or(node.byte_end);
                parse_fn_sig(slice_to(end)).generics
            }
            SyntaxKind::IMPL => {
                let end = tree
                    .find_child(item_nid, SyntaxKind::ASSOC_ITEM_LIST)
                    .map(|b| tree.nodes[b as usize].byte_start)
                    .unwrap_or(node.byte_end);
                parse_full_impl(slice_to(end)).generics
            }
            SyntaxKind::TRAIT => {
                let end = tree
                    .find_child(item_nid, SyntaxKind::ASSOC_ITEM_LIST)
                    .map(|b| tree.nodes[b as usize].byte_start)
                    .unwrap_or(node.byte_end);
                parse_trait_header(slice_to(end)).generics
            }
            SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION => {
                let end = tree
                    .find_child(item_nid, SyntaxKind::RECORD_FIELD_LIST)
                    .or_else(|| tree.find_child(item_nid, SyntaxKind::VARIANT_LIST))
                    .map(|b| tree.nodes[b as usize].byte_start)
                    .unwrap_or(node.byte_end);
                parse_adt_generics_and_tuple_fields(slice_to(end)).0
            }
            SyntaxKind::TYPE_ALIAS => parse_type_alias_generics(slice_to(node.byte_end)),
            _ => ParsedGenerics::default(),
        }
    }

    fn item_generic_param_kind(
        tree: &SyntaxTree,
        src: &str,
        item_nid: u32,
        param_name: &str,
    ) -> Option<SyntaxKind> {
        let gpl = tree.find_child(item_nid, SyntaxKind::GENERIC_PARAM_LIST)?;
        for child in tree.child_nodes(gpl) {
            let ck = tree.nodes[child as usize].kind;
            if !matches!(ck, SyntaxKind::TYPE_PARAM | SyntaxKind::CONST_PARAM) {
                continue;
            }
            if let Some(name_node) = tree.find_child(child, SyntaxKind::NAME)
                && let Some(tid) = tree.first_ident_tok(name_node)
                && tree.tok_text(src, tid) == param_name
            {
                return Some(ck);
            }
        }
        None
    }

    /// Resolve all trait bounds (inline + `where`) on generic type parameter `param_name` at
    /// `byte_offset` (E0401-compliant enclosing chain). Returns `None` if `param_name` is not an
    /// in-scope generic parameter, `Some(vec![])` if it is a const param or has no resolved trait
    /// bounds, or `Some(trait_defs)` otherwise. Shared by Go-to-Def, Hover, and `::` Completion.
    pub(crate) fn resolve_generic_param_bound_traits(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
        param_name: &str,
    ) -> Option<Vec<GlobalDefId>> {
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        let tok_id = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        })?;
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);

        // Build E0401-compliant chain of enclosing generic-owner items (innermost first).
        let mut chain: Vec<u32> = Vec::new();
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if !matches!(
                k,
                SyntaxKind::FN
                    | SyntaxKind::IMPL
                    | SyntaxKind::STRUCT
                    | SyntaxKind::ENUM
                    | SyntaxKind::UNION
                    | SyntaxKind::TRAIT
                    | SyntaxKind::TYPE_ALIAS
            ) {
                continue;
            }
            if let Some(&prev) = chain.last() {
                let prev_parent = tree.nodes[prev as usize].parent;
                let inherits = matches!(k, SyntaxKind::IMPL | SyntaxKind::TRAIT)
                    && prev_parent != u32::MAX
                    && tree.nodes[prev_parent as usize].kind == SyntaxKind::ASSOC_ITEM_LIST
                    && tree.nodes[prev_parent as usize].parent == anc;
                if !inherits {
                    break;
                }
            }
            chain.push(anc);
        }

        // Locate the innermost declaring item for `param_name` (inner declaration shadows outer).
        let mut decl_idx: Option<usize> = None;
        for (i, &item_nid) in chain.iter().enumerate() {
            if let Some(kind) = Self::item_generic_param_kind(tree, src, item_nid, param_name) {
                if kind == SyntaxKind::CONST_PARAM {
                    return Some(Vec::new());
                }
                decl_idx = Some(i);
                break;
            }
        }
        let decl_idx = decl_idx?;

        // Collect all inline and `where` bounds for `param_name` across `chain[0..=decl_idx]`.
        let mut bounds: Vec<ParsedTraitBound> = Vec::new();
        for &item_nid in &chain[..=decl_idx] {
            let generics = Self::extract_item_generics(tree, src, item_nid);
            for tp in generics.type_params {
                if tp.name == param_name {
                    bounds.extend(tp.bounds);
                }
            }
            for wp in generics.where_preds {
                if !wp.bounded_ty.is_global
                    && !wp.bounded_ty.is_ref
                    && !wp.bounded_ty.is_mut_ref
                    && wp.bounded_ty.path.len() == 1
                    && wp.bounded_ty.path[0] == param_name
                {
                    bounds.extend(wp.bounds);
                }
            }
        }
        if bounds.is_empty() {
            return Some(Vec::new());
        }

        let fn_uses = self.collect_active_fn_local_uses(tree, crate_id, src, byte_offset);
        let mut trait_defs: Vec<GlobalDefId> = Vec::new();
        for b in &bounds {
            if b.trait_path.is_empty() {
                continue;
            }
            let bsegs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
            let mut resolved = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                &bsegs,
                b.is_global,
                0,
                overlay,
            );
            if resolved.is_empty() && !b.is_global {
                for imp in &fn_uses {
                    if imp.local_name() == Some(bsegs[0]) {
                        let mut full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        full.extend_from_slice(&bsegs[1..]);
                        for d in self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &full,
                            imp.is_global,
                            0,
                            overlay,
                        ) {
                            if !resolved.contains(&d) {
                                resolved.push(d);
                            }
                        }
                    }
                }
            }
            for gid in resolved {
                if self.resolver.def_kind(gid, overlay) == Some(DefKind::Trait)
                    && !trait_defs.contains(&gid)
                {
                    trait_defs.push(gid);
                }
            }
        }
        Some(trait_defs)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn resolve_generic_param_assoc_path(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
        segs: &[&str],
    ) -> Option<Vec<GlobalDefId>> {
        let overlay = scope.overlay;
        if segs.len() < 2 {
            return None;
        }
        let param_name = segs[0];
        let assoc_name = segs[1];
        let trait_defs =
            self.resolve_generic_param_bound_traits(tree, scope, src, byte_offset, param_name)?;
        if trait_defs.is_empty() {
            return Some(Vec::new());
        }

        // 3-segment associated type projection (`S::Error::error_io`):
        // resolve `S::Error` (`type Error: SinkError;`) -> extract its trait bounds (`SinkError`)
        // -> resolve `SinkError::error_io`!
        if segs.len() == 3 {
            let third = segs[2];
            let mut assoc_tys: Vec<GlobalDefId> = Vec::new();
            for &td in &trait_defs {
                for h in self.resolver.find_trait_assoc_item_by_kind(
                    td,
                    assoc_name,
                    |k| k == DefKind::TypeAlias,
                    overlay,
                ) {
                    if !assoc_tys.contains(&h) {
                        assoc_tys.push(h);
                    }
                }
            }
            let mut bound_traits: Vec<GlobalDefId> = Vec::new();
            for at in assoc_tys {
                let Some(ainfo) = self.resolver.def_info(at, overlay) else {
                    continue;
                };
                // Parse `type Error: BoundA + path::BoundB` from `ainfo.signature`.
                for sb in crate::sig::parse_assoc_type_bounds(&ainfo.signature) {
                    if sb.trait_path.is_empty()
                        || (sb.trait_path.len() == 1 && sb.trait_path[0] == "Sized")
                    {
                        continue;
                    }
                    let bsegs: Vec<&str> = sb.trait_path.iter().map(String::as_str).collect();
                    for d in self.resolver.resolve_path_with_overlay(
                        at.crate_id,
                        ainfo.owner_mod,
                        &[],
                        None,
                        &bsegs,
                        sb.is_global,
                        0,
                        overlay,
                    ) {
                        if self.resolver.def_kind(d, overlay) == Some(DefKind::Trait)
                            && !bound_traits.contains(&d)
                        {
                            bound_traits.push(d);
                        }
                    }
                }
            }
            if bound_traits.is_empty() {
                return Some(Vec::new());
            }
            let ns = Self::cursor_assoc_namespace(tree, byte_offset);
            let mut hits = Vec::new();
            let filter: fn(DefKind) -> bool = match ns {
                AssocNamespace::Type => |k| k == DefKind::TypeAlias,
                AssocNamespace::ConstOnly => |k| k == DefKind::Const,
                AssocNamespace::Value | AssocNamespace::ValueCall => {
                    |k| matches!(k, DefKind::Fn | DefKind::Const)
                }
                AssocNamespace::Any => {
                    |k| matches!(k, DefKind::Fn | DefKind::Const | DefKind::TypeAlias)
                }
            };
            for &bt in &bound_traits {
                for h in self
                    .resolver
                    .find_trait_assoc_item_by_kind(bt, third, filter, overlay)
                {
                    if !hits.contains(&h) {
                        hits.push(h);
                    }
                }
            }
            return Some(hits);
        }

        let ns = Self::cursor_assoc_namespace(tree, byte_offset);
        let lookup_with = |filter: fn(DefKind) -> bool| -> Vec<GlobalDefId> {
            let mut hits = Vec::new();
            for &td in &trait_defs {
                for h in self
                    .resolver
                    .find_trait_assoc_item_by_kind(td, assoc_name, filter, overlay)
                {
                    if !hits.contains(&h) {
                        hits.push(h);
                    }
                }
            }
            hits
        };
        let hits = match ns {
            AssocNamespace::Type => lookup_with(|k| k == DefKind::TypeAlias),
            AssocNamespace::ConstOnly => lookup_with(|k| k == DefKind::Const),
            AssocNamespace::ValueCall => {
                let fns = lookup_with(|k| k == DefKind::Fn);
                if !fns.is_empty() {
                    fns
                } else {
                    lookup_with(|k| k == DefKind::Const)
                }
            }
            AssocNamespace::Value => lookup_with(|k| matches!(k, DefKind::Const | DefKind::Fn)),
            AssocNamespace::Any => {
                lookup_with(|k| matches!(k, DefKind::Fn | DefKind::Const | DefKind::TypeAlias))
            }
        };
        Some(hits)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn resolve_primitive_assoc_path(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
        segs: &[&str],
        is_global: bool,
    ) -> Vec<GlobalDefId> {
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            overlay,
            ..
        } = scope;
        if segs.len() < 2 {
            return Vec::new();
        }
        if !is_global
            && matches!(
                self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, segs[0]),
                Some(
                    LexicalTypeBinding::LocalItem { .. }
                        | LexicalTypeBinding::GenericTypeParam
                        | LexicalTypeBinding::GenericConstParam
                )
            )
        {
            return Vec::new();
        }
        let ty_segs = &segs[..segs.len() - 1];
        let assoc_name = segs[segs.len() - 1];
        let fn_uses = self.collect_active_fn_local_uses(tree, crate_id, src, byte_offset);
        let prim_name = if ty_segs == ["()"] && !is_global {
            "()"
        } else if ty_segs == ["[slice]"] && !is_global {
            "[slice]"
        } else {
            let Some(p) = self.resolver.resolve_primitive_path(
                crate_id,
                from_mod,
                inline_path,
                ty_segs,
                is_global,
                &fn_uses,
                overlay,
            ) else {
                return Vec::new();
            };
            p
        };
        // Detect `<&str>::item` / `<&[u8]>::item` reference-anchored UFCS so `&str` trait impls
        // (such as `impl Deserialize for &'de str`) match ONLY on explicit `<&T>` anchors!
        let anchor_is_ref = tree.find_token_at(byte_offset).is_some_and(|tid| {
            tree.ancestors(tree.tokens[tid as usize].parent)
                .iter()
                .any(|&a| {
                    tree.nodes[a as usize].kind == SyntaxKind::PATH
                        && tree
                            .find_child(a, SyntaxKind::PATH)
                            .and_then(|qp| tree.find_child(qp, SyntaxKind::PATH_SEGMENT))
                            .and_then(|ps| tree.find_child(ps, SyntaxKind::TYPE_ANCHOR))
                            .is_some_and(|anc| tree.find_child(anc, SyntaxKind::REF_TYPE).is_some())
                })
        });
        let ns = Self::cursor_assoc_namespace(tree, byte_offset);
        let inherent = match ns {
            AssocNamespace::Type => {
                self.resolver
                    .resolve_primitive_assoc_item(prim_name, assoc_name, |k| {
                        k == DefKind::TypeAlias
                    })
            }
            AssocNamespace::ConstOnly => {
                self.resolver
                    .resolve_primitive_assoc_item(prim_name, assoc_name, |k| k == DefKind::Const)
            }
            AssocNamespace::ValueCall => {
                let fns = self
                    .resolver
                    .resolve_primitive_assoc_item(prim_name, assoc_name, |k| k == DefKind::Fn);
                if !fns.is_empty() {
                    fns
                } else {
                    self.resolver
                        .resolve_primitive_assoc_item(prim_name, assoc_name, |k| {
                            k == DefKind::Const
                        })
                }
            }
            AssocNamespace::Value => {
                self.resolver
                    .resolve_primitive_assoc_item(prim_name, assoc_name, |k| {
                        matches!(k, DefKind::Const | DefKind::Fn)
                    })
            }
            AssocNamespace::Any => {
                self.resolver
                    .resolve_primitive_assoc_item(prim_name, assoc_name, |k| {
                        matches!(k, DefKind::Fn | DefKind::Const | DefKind::TypeAlias)
                    })
            }
        };
        if !inherent.is_empty() {
            return inherent;
        }
        // Fallback: reachable non-sysroot & in-scope/prelude sysroot trait impls on this
        // primitive/unit/slice type (`impl Trait<i32> for usize`, `impl From<u8> for char`,
        // `impl Deserialize for &'de str` under `<&str>::deserialize`, `impl T for () {}`),
        // disambiguated by the first call argument's type.
        let sys_ids = self.resolver.sysroot_crate_ids();
        let from_edition = self.resolver.crate_edition(crate_id);
        let traits_in_scope =
            self.resolver
                .collect_in_scope_names(crate_id, from_mod, inline_path, overlay);
        let assoc_sym_crates: FxHashSet<u16> = self
            .world
            .lookup_exact_symbol(crate::sig::strip_raw_ident(assoc_name))
            .into_iter()
            .map(|(cid, _, _)| cid)
            .collect();
        let mut candidates: Vec<(GlobalDefId, String)> = Vec::new();
        let mut default_trait_candidates: Vec<(GlobalDefId, String)> = Vec::new();
        let mut inspect_impl = |impl_gid: GlobalDefId, hdr: &crate::sig::ParsedImplHeader| {
            let self_is_ref = hdr.self_type_display.trim_start().starts_with('&');
            if self_is_ref != anchor_is_ref {
                return;
            }
            if sys_ids.contains(&Some(impl_gid.crate_id)) {
                let in_scope_sys = hdr.trait_head.as_deref().is_some_and(|th| {
                    crate::sig::is_prelude_trait_for_edition(th, from_edition)
                        || traits_in_scope.contains(th)
                });
                if !in_scope_sys {
                    return;
                }
                if !assoc_sym_crates.contains(&impl_gid.crate_id) && overlay.is_none() {
                    return;
                }
            }
            let direct = self
                .resolver
                .find_direct_child_by_name(impl_gid, assoc_name, false, overlay);
            if !direct.is_empty() {
                for ch in direct {
                    if let Some(ci) = self.resolver.def_info(ch, overlay)
                        && !candidates.iter().any(|(g, _)| *g == ch)
                    {
                        candidates.push((ch, ci.signature));
                    }
                }
            } else if let Some(ref tpath) = hdr.trait_path
                && !tpath.is_empty()
                && let Some(imp_info) = self.resolver.def_info(impl_gid, overlay)
            {
                let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                let tdefs = self.resolver.resolve_path_with_overlay(
                    impl_gid.crate_id,
                    imp_info.owner_mod,
                    &[],
                    None,
                    &tsegs,
                    hdr.trait_is_global,
                    0,
                    overlay,
                );
                for tgid in tdefs {
                    if self.resolver.def_kind(tgid, overlay) != Some(DefKind::Trait) {
                        continue;
                    }
                    for ch in self
                        .resolver
                        .find_trait_assoc_item(tgid, assoc_name, false, overlay)
                    {
                        if let Some(ci) = self.resolver.def_info(ch, overlay)
                            && !default_trait_candidates.iter().any(|(g, _)| *g == ch)
                        {
                            default_trait_candidates.push((ch, ci.signature));
                        }
                    }
                }
            }
        };
        if prim_name == "()" {
            if let Some(shard) = self.cache.get_shard(crate_id) {
                let view = shard.view();
                for (idx, d) in view.defs().iter().enumerate() {
                    if unpack_kind(d.kind_flags) != DefKind::Impl {
                        continue;
                    }
                    let (cfg_id, sig) = view.def_sig(d);
                    if !self.world.is_cfg_active(crate_id, cfg_id) {
                        continue;
                    }
                    let hdr = parse_impl_header(sig);
                    let raw_self = hdr.self_type_display.trim();
                    let stripped = raw_self
                        .strip_prefix('<')
                        .and_then(|s| s.strip_suffix('>'))
                        .map(str::trim)
                        .unwrap_or(raw_self);
                    if stripped == "()" || sig.contains("for <()>") || sig.contains("for ()") {
                        inspect_impl(
                            GlobalDefId {
                                crate_id,
                                local_def: idx as u32,
                            },
                            &hdr,
                        );
                    }
                }
            }
        } else {
            self.for_each_reachable_impl(crate_id, prim_name, true, None, |impl_gid, _, hdr| {
                inspect_impl(impl_gid, &hdr);
            });
        }
        if candidates.is_empty() {
            candidates = default_trait_candidates;
        }
        // Universal blanket prelude traits on primitives (`usize::try_from`, `u64::from`,
        // `bool::default`, `u8::clone`, `usize::cmp`, etc.) whose concrete impls live inside
        // macro-generated stdlib impl blocks or blanket impls in `core`.
        if candidates.is_empty()
            && let Some(tr_name) = match crate::sig::strip_raw_ident(assoc_name) {
                "from" => Some("From"),
                "into" => Some("Into"),
                "try_from" => Some("TryFrom"),
                "try_into" => Some("TryInto"),
                "default" if !matches!(prim_name, "str" | "!" | "[slice]") => Some("Default"),
                "clone" if !matches!(prim_name, "str" | "[slice]") => Some("Clone"),
                "eq" | "ne" => Some("PartialEq"),
                "partial_cmp" => Some("PartialOrd"),
                "cmp" | "min" | "max" | "clamp"
                    if !matches!(prim_name, "f16" | "f32" | "f64" | "f128") =>
                {
                    Some("Ord")
                }
                _ => None,
            }
            && (crate::sig::is_prelude_trait_for_edition(tr_name, from_edition)
                || traits_in_scope.contains(tr_name))
        {
            let tdefs = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                inline_path,
                None,
                &[tr_name],
                false,
                0,
                overlay,
            );
            for tgid in tdefs {
                if !sys_ids.contains(&Some(tgid.crate_id))
                    || self.resolver.def_kind(tgid, overlay) != Some(DefKind::Trait)
                {
                    continue;
                }
                for ch in self
                    .resolver
                    .find_trait_assoc_item(tgid, assoc_name, false, overlay)
                {
                    if let Some(ci) = self.resolver.def_info(ch, overlay)
                        && !candidates.iter().any(|(g, _)| *g == ch)
                    {
                        candidates.push((ch, ci.signature));
                    }
                }
            }
        }
        if candidates.len() <= 1 {
            return candidates.into_iter().map(|(g, _)| g).collect();
        }
        // Multiple trait impls on `prim_name`: inspect first call argument type at `byte_offset`.
        if let Some(arg0_ty) = self.infer_first_call_arg_head_at(
            tree,
            NavScopeCtx {
                crate_id,
                from_mod,
                inline_path,
                enclosing_item: None,
                overlay,
            },
            src,
            byte_offset,
        ) {
            let matched: Vec<GlobalDefId> = candidates
                .iter()
                .filter_map(|(gid, sig)| {
                    let parsed = parse_fn_sig(sig);
                    let p0 = parsed.params.first()?;
                    (p0.1.head_name() == Some(arg0_ty.as_str())).then_some(*gid)
                })
                .collect();
            if !matched.is_empty() {
                return matched;
            }
        }
        candidates.into_iter().map(|(g, _)| g).collect()
    }

    #[cold]
    #[inline(never)]
    pub(super) fn resolve_primitive_macro_assoc_defs(
        &self,
        cursor: NavCursor<'_>,
        scope: NavScopeCtx<'_>,
        segs: &[&str],
        is_global: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<ResolvedDef> {
        let NavCursor {
            tree,
            src,
            byte_offset,
        } = cursor;
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            overlay,
            ..
        } = scope;
        if segs.len() < 2 {
            return Vec::new();
        }
        if !is_global
            && matches!(
                self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, segs[0]),
                Some(
                    LexicalTypeBinding::LocalItem { .. }
                        | LexicalTypeBinding::GenericTypeParam
                        | LexicalTypeBinding::GenericConstParam
                )
            )
        {
            return Vec::new();
        }
        let ty_segs = &segs[..segs.len() - 1];
        let clean_item = crate::sig::strip_raw_ident(segs[segs.len() - 1]);
        let fn_uses = self.collect_active_fn_local_uses(tree, crate_id, src, byte_offset);
        let prim_name = if ty_segs == ["()"] && !is_global {
            "()"
        } else if ty_segs == ["[slice]"] && !is_global {
            "[slice]"
        } else {
            let Some(p) = self.resolver.resolve_primitive_path(
                crate_id,
                from_mod,
                inline_path,
                ty_segs,
                is_global,
                &fn_uses,
                overlay,
            ) else {
                return Vec::new();
            };
            p
        };

        let ns = Self::cursor_assoc_namespace(tree, byte_offset);
        let sys_ids = self.resolver.sysroot_crate_ids();
        let impl_recs = self.world.impls_for_self_ty(hash64_str(prim_name));
        if impl_recs.is_empty() {
            return Vec::new();
        }

        let mut out: Vec<ResolvedDef> = Vec::new();
        let mut seen_locs: FxHashSet<(String, u32)> = FxHashSet::default();

        for rec in &impl_recs {
            if rec.trait_key != 0 {
                continue;
            }
            let impl_crate = rec.crate_idx();
            if !sys_ids.contains(&Some(impl_crate))
                || !self.world.is_cfg_active(impl_crate, rec.cfg_id())
            {
                continue;
            }
            let Some(shard) = self.cache.get_shard(impl_crate) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let impl_def_idx = rec.local_def_id();
            let Some(impl_def) = defs.get(impl_def_idx as usize) else {
                continue;
            };
            if unpack_kind(impl_def.kind_flags) != DefKind::Impl {
                continue;
            }
            let (_, impl_sig) = view.def_sig(impl_def);
            let hdr = parse_impl_header(impl_sig);
            if hdr.self_type_head != prim_name
                || hdr.self_type_path.len() != 1
                || hdr.self_type_path[0] != prim_name
            {
                continue;
            }
            let impl_file = view.file_path(impl_def.file_id).to_owned();
            let impl_start = impl_def.span_start as usize;
            let impl_end = impl_start.saturating_add(impl_def.span_len as usize);
            let Some((impl_src_arc, _)) = loc_cache.get_or_load(&impl_file) else {
                continue;
            };
            let impl_src = Arc::clone(impl_src_arc);
            if impl_start >= impl_end || impl_end > impl_src.len() {
                continue;
            }

            // Scan top-level macro invocations (`mac_name! { ... }`) directly inside `impl <prim>`.
            let block = &impl_src[impl_start..impl_end];
            let lexed = LexedStr::new(Edition::Edition2024, block);
            let mut non_trivia: Vec<(SyntaxKind, usize, usize)> = Vec::new();
            for ti in 0..lexed.len() {
                let k = lexed.kind(ti);
                if k.is_trivia() {
                    continue;
                }
                let r = lexed.text_range(ti);
                non_trivia.push((k, r.start, r.end));
            }
            let mut brace_depth: i32 = 0;
            let mut macro_calls: Vec<(String, u32, u32)> = Vec::new();
            let mut idx = 0usize;
            while idx < non_trivia.len() {
                let (k, s, e) = non_trivia[idx];
                match k {
                    SyntaxKind::L_CURLY => brace_depth += 1,
                    SyntaxKind::R_CURLY => brace_depth = (brace_depth - 1).max(0),
                    SyntaxKind::IDENT
                        if brace_depth == 1
                            && idx + 2 < non_trivia.len()
                            && non_trivia[idx + 1].0 == SyntaxKind::BANG
                            && matches!(
                                non_trivia[idx + 2].0,
                                SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK
                            ) =>
                    {
                        let mac_name = crate::sig::strip_raw_ident(&block[s..e]).to_owned();
                        let call_abs = (impl_start + s) as u32;
                        let call_len = (e - s) as u32;
                        macro_calls.push((mac_name, call_abs, call_len));
                    }
                    _ => {}
                }
                idx += 1;
            }

            let crate_name = self.world.crate_name(impl_crate).to_owned();
            for (mac_name, call_abs, call_len) in macro_calls {
                let mut matched_in_macro = false;
                for (mcid, mdef_id, mkind) in self.world.lookup_exact_symbol(&mac_name) {
                    if mcid != impl_crate || mkind != DefKind::MacroRules {
                        continue;
                    }
                    let Some(mdef) = defs.get(mdef_id as usize) else {
                        continue;
                    };
                    let mfile = view.file_path(mdef.file_id).to_owned();
                    let mstart = mdef.span_start as usize;
                    let mend = mstart.saturating_add(mdef.span_len as usize);
                    let Some((msrc_arc, _)) = loc_cache.get_or_load(&mfile) else {
                        continue;
                    };
                    let msrc = Arc::clone(msrc_arc);
                    if mstart >= mend || mend > msrc.len() {
                        continue;
                    }
                    let mslice = &msrc[mstart..mend];
                    if let Some((kind_str, rel_start, rel_len)) =
                        find_item_decl_in_macro_template(mslice, clean_item, ns)
                    {
                        matched_in_macro = true;
                        let def_abs = (mstart + rel_start) as u32;
                        if seen_locs.insert((mfile.clone(), def_abs)) {
                            let loc = loc_cache.format_location(&mfile, def_abs, rel_len as u32);
                            out.push(ResolvedDef {
                                crate_name: crate_name.clone(),
                                crate_id: impl_crate,
                                local_def: mdef_id,
                                name: clean_item.to_owned(),
                                kind: kind_str.to_owned(),
                                visibility: "pub".to_owned(),
                                signature: format!("{kind_str} {clean_item}"),
                                module_path: prim_name.to_owned(),
                                location: loc,
                            });
                        }
                    }
                }
                if matched_in_macro && seen_locs.insert((impl_file.clone(), call_abs)) {
                    let loc = loc_cache.format_location(&impl_file, call_abs, call_len);
                    out.push(ResolvedDef {
                        crate_name: crate_name.clone(),
                        crate_id: impl_crate,
                        local_def: impl_def_idx,
                        name: clean_item.to_owned(),
                        kind: "const".to_owned(),
                        visibility: "pub".to_owned(),
                        signature: format!("{prim_name}::{clean_item}"),
                        module_path: prim_name.to_owned(),
                        location: loc,
                    });
                }
            }
        }
        out
    }

    /// Resolve an associated item (`assoc_name`) from `derives` on a type in scope, returning
    /// deduplicated `(derive_trait_name, member_gid)` pairs.
    pub(super) fn resolve_derived_trait_assoc_gids(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
        derives: &[(String, u32, u32)],
        assoc_name: &str,
    ) -> Vec<(String, GlobalDefId)> {
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        if derives.is_empty() {
            return Vec::new();
        }
        let fn_uses = self.collect_active_fn_local_uses(tree, crate_id, src, byte_offset);
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        for (dname, _, _) in derives {
            let mut tr_defs: Vec<GlobalDefId> = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                &[dname.as_str()],
                false,
                0,
                overlay,
            );
            if tr_defs.is_empty() {
                for imp in &fn_uses {
                    if imp.local_name() == Some(dname.as_str()) {
                        let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        tr_defs.extend(self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &segs,
                            imp.is_global,
                            0,
                            overlay,
                        ));
                    }
                }
            }
            for td in tr_defs {
                if self.resolver.def_kind(td, overlay) != Some(DefKind::Trait) {
                    continue;
                }
                for hit in self.resolver.find_trait_assoc_item_by_kind(
                    td,
                    assoc_name,
                    |k| matches!(k, DefKind::Fn | DefKind::Const | DefKind::TypeAlias),
                    overlay,
                ) {
                    if seen.insert(hit) {
                        out.push((dname.clone(), hit));
                    }
                }
            }
        }
        out
    }

    /// Resolve an ADT path prefix + associated member (`Type::assoc`) against `#[derive(...)]`
    /// traits on the ADT definition.
    pub(super) fn resolve_adt_derived_assoc_gids(
        &self,
        cursor: NavCursor<'_>,
        scope: NavScopeCtx<'_>,
        segments: &[String],
        is_global: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<(ResolvedDef, Vec<(String, GlobalDefId)>)> {
        let NavCursor {
            tree,
            src,
            byte_offset,
        } = cursor;
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        if segments.len() < 2 {
            return None;
        }
        let ty_segs: Vec<&str> = segments[..segments.len() - 1]
            .iter()
            .map(String::as_str)
            .collect();
        let method_name = segments.last()?.as_str();
        let adt_gid = self
            .resolver
            .resolve_path_with_overlay(
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                &ty_segs,
                is_global,
                0,
                overlay,
            )
            .into_iter()
            .find(|&g| {
                self.resolver
                    .def_kind(g, overlay)
                    .is_some_and(|k| matches!(k, DefKind::Struct | DefKind::Enum | DefKind::Union))
            })?;
        let adt_def = self.format_resolved_def(adt_gid, overlay, loc_cache)?;
        let (adt_src_arc, _) = loc_cache.get_or_load(&adt_def.location.file)?;
        let adt_src = Arc::clone(adt_src_arc);
        let derives = extract_derived_traits_for_span(
            &adt_src,
            adt_def.location.byte_start,
            adt_def.location.byte_len,
        );
        let hits = self.resolve_derived_trait_assoc_gids(
            tree,
            scope,
            src,
            byte_offset,
            &derives,
            method_name,
        );
        Some((adt_def, hits))
    }

    /// Resolve associated fns / methods provided by `#[derive(...)]` traits on a block-local
    /// struct or enum (e.g. `#[derive(Parser)] struct Opt; Opt::try_parse_from(...)`).
    pub(super) fn resolve_local_item_derived_assoc_defs(
        &self,
        cursor: NavCursor<'_>,
        scope: NavScopeCtx<'_>,
        item_nid: u32,
        assoc_name: &str,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<ResolvedDef> {
        let NavCursor {
            tree,
            src,
            byte_offset,
        } = cursor;
        let nd = &tree.nodes[item_nid as usize];
        let derives = extract_derived_traits_for_span(
            src,
            nd.byte_start,
            nd.byte_end.saturating_sub(nd.byte_start),
        );
        self.resolve_derived_trait_assoc_gids(tree, scope, src, byte_offset, &derives, assoc_name)
            .into_iter()
            .filter_map(|(_, hit)| self.format_resolved_def_for_goto(hit, scope.overlay, loc_cache))
            .collect()
    }

    /// Resolve a method call outside `FN` bodies (`const PARAM_FIRST: TokenSet = PATTERN_FIRST.union(...)`,
    /// `struct S { field: () = Foo.bar() }`) by resolving the receiver's nominal type and looking up
    /// inherent / trait methods on that type!
    pub(super) fn resolve_const_expr_method_call(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
        method_name: &str,
    ) -> Option<GlobalDefId> {
        let tid = tree.find_token_at(byte_offset)?;
        let mcall = tree
            .ancestors(tree.tokens[tid as usize].parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::METHOD_CALL_EXPR)?;
        let recv_nid = tree.first_non_attr_child(mcall)?;
        let recv_ty_def = self.resolve_const_receiver_type_def(tree, scope, src, recv_nid, 0)?;
        let recv_info = self.resolver.def_info(recv_ty_def, scope.overlay)?;
        let recv_head = crate::sig::strip_raw_ident(&recv_info.name);
        let mut hits: Vec<GlobalDefId> = Vec::new();
        self.for_each_reachable_impl(
            scope.crate_id,
            recv_head,
            false,
            Some(recv_ty_def.crate_id),
            |impl_gid, _, _| {
                for ch in self.resolver.find_direct_child_by_name(
                    impl_gid,
                    method_name,
                    true,
                    scope.overlay,
                ) {
                    if !hits.contains(&ch) {
                        hits.push(ch);
                    }
                }
            },
        );
        (hits.len() == 1).then(|| hits[0])
    }

    fn resolve_const_receiver_type_def(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        expr_nid: u32,
        depth: u8,
    ) -> Option<GlobalDefId> {
        let NavScopeCtx {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        if depth > 4 {
            return None;
        }
        let kind = tree.nodes[expr_nid as usize].kind;
        match kind {
            SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR => {
                let inner = tree.first_non_attr_child(expr_nid)?;
                self.resolve_const_receiver_type_def(tree, scope, src, inner, depth + 1)
            }
            SyntaxKind::PATH_EXPR | SyntaxKind::RECORD_EXPR => {
                let p = tree.find_child(expr_nid, SyntaxKind::PATH)?;
                let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
                let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
                for gid in self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &srefs,
                    is_g,
                    0,
                    overlay,
                ) {
                    let concrete = self
                        .resolver
                        .unwrap_type_alias_with_overlay(gid, 0, overlay);
                    if let Some(di) = self.resolver.def_info(concrete, overlay) {
                        if matches!(di.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                            return Some(concrete);
                        }
                        if matches!(di.kind, DefKind::Const | DefKind::Static)
                            && let Some((_, ty_str)) = di.signature.split_once(':')
                        {
                            let clean_ty = ty_str.split('=').next().unwrap_or(ty_str).trim();
                            if let Some(texpr) = crate::sig::parse_type_expr(clean_ty)
                                && let Some(td) = self
                                    .resolver
                                    .resolve_type_expr_with_overlay(
                                        concrete.crate_id,
                                        di.owner_mod,
                                        &[],
                                        None,
                                        texpr.peel_smart_ptr(),
                                        0,
                                        overlay,
                                    )
                                    .into_iter()
                                    .next()
                            {
                                return Some(
                                    self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay),
                                );
                            }
                        }
                    }
                }
                None
            }
            SyntaxKind::CALL_EXPR => {
                let callee = tree.first_non_attr_child(expr_nid)?;
                let p = tree.find_child(callee, SyntaxKind::PATH)?;
                let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
                let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
                let hits = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &srefs,
                    is_g,
                    0,
                    overlay,
                );
                let gid = hits.into_iter().next()?;
                let di = self.resolver.def_info(gid, overlay)?;
                if matches!(di.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                    return Some(gid);
                }
                if di.kind == DefKind::Fn
                    && let Some(ret) = parse_fn_sig(&di.signature).ret_ty
                {
                    let ret_peeled = ret.peel_smart_ptr();
                    if ret_peeled.head_name() == Some("Self") && segs.len() >= 2 {
                        let ty_segs = &srefs[..srefs.len() - 1];
                        return self
                            .resolver
                            .resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                ty_segs,
                                is_g,
                                0,
                                overlay,
                            )
                            .into_iter()
                            .next()
                            .map(|d| self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay));
                    }
                    return self
                        .resolver
                        .resolve_type_expr_with_overlay(
                            gid.crate_id,
                            di.owner_mod,
                            &[],
                            None,
                            ret_peeled,
                            0,
                            overlay,
                        )
                        .into_iter()
                        .next()
                        .map(|d| self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay));
                }
                None
            }
            SyntaxKind::METHOD_CALL_EXPR => {
                // Handle chained const method calls `A.union(B).union(C)`: assume same type when
                // method returns `Self` or resolve method's return type.
                let inner_recv = tree.first_non_attr_child(expr_nid)?;
                self.resolve_const_receiver_type_def(tree, scope, src, inner_recv, depth + 1)
            }
            _ => None,
        }
    }

    /// Resolve `#[derive(Trait)]` associated fns for module-level ADTs (`Opt::try_parse_from`).
    pub(super) fn resolve_adt_derived_assoc_defs(
        &self,
        cursor: NavCursor<'_>,
        scope: NavScopeCtx<'_>,
        segments: &[String],
        is_global: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<ResolvedDef> {
        let Some((_, hits)) =
            self.resolve_adt_derived_assoc_gids(cursor, scope, segments, is_global, loc_cache)
        else {
            return Vec::new();
        };
        hits.into_iter()
            .filter_map(|(_, m_gid)| {
                self.format_resolved_def_for_goto(m_gid, scope.overlay, loc_cache)
            })
            .collect()
    }
}

pub(super) type DeriveCache = FxHashMap<(String, u32, u32), Vec<(String, u32, u32)>>;

pub(super) fn resolve_derived_trait_name(
    loc_cache: &mut EphemeralLineCache,
    derive_cache: &mut DeriveCache,
    file_path: &str,
    span_start: u32,
    span_len: u32,
    trait_key: u64,
) -> Option<(String, Option<(u32, u32)>)> {
    if trait_key == 0 {
        return None;
    }
    let cache_key = (file_path.to_owned(), span_start, span_len);
    let traits = derive_cache.entry(cache_key).or_insert_with(|| {
        let Some((src, _)) = loc_cache.get_or_load(file_path) else {
            return Vec::new();
        };
        extract_derived_traits_for_span(src, span_start, span_len)
    });
    for (tr, bs, be) in traits.iter() {
        if hash64_str(tr) == trait_key {
            return Some((tr.clone(), Some((*bs, *be))));
        }
        // L1 cold-start extra trait: `#[derive(Error)]` also synthesizes `Display`.
        if tr == "Error" && hash64_str("Display") == trait_key {
            return Some(("Display".to_owned(), Some((*bs, *be))));
        }
    }
    known_derive_trait_by_hash(trait_key).map(|s| (s.to_owned(), None))
}

pub(super) fn extract_derived_traits_for_span(
    src: &str,
    span_start: u32,
    span_len: u32,
) -> Vec<(String, u32, u32)> {
    let mut out = Vec::new();
    let start = floor_char_boundary(src, span_start as usize);

    // 1. Collect contiguous outer attributes `#[...]` immediately preceding `span_start`
    //    (ignoring interleaved doc comments & regular comments), bounded to a 4 KiB lookback
    //    window so large files never re-lex from byte 0 on every miss!
    if start > 0 {
        let win_lo = floor_char_boundary(src, start.saturating_sub(4096));
        let prefix_win = &src[win_lo..start];
        let toks = if prefix_win.contains("derive") {
            collect_non_trivia_tokens(prefix_win, win_lo as u32)
        } else {
            Vec::new()
        };
        let mut i = toks.len();
        while i > 0 {
            if toks[i - 1].0 != SyntaxKind::R_BRACK {
                break;
            }
            let close_brack = i - 1;
            let mut depth = 0u32;
            let mut open_brack = None;
            let mut j = close_brack;
            loop {
                match toks[j].0 {
                    SyntaxKind::R_BRACK => depth += 1,
                    SyntaxKind::L_BRACK => {
                        depth -= 1;
                        if depth == 0 {
                            open_brack = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
                if j == 0 {
                    break;
                }
                j -= 1;
            }
            let Some(ob) = open_brack else {
                break;
            };
            // Must be outer `#[...]` (preceded directly by `#`, NOT `#!`).
            if ob == 0 || toks[ob - 1].0 != SyntaxKind::POUND {
                break;
            }
            extract_derives_from_attr_slice(&toks[ob + 1..close_brack], &mut out);
            i = ob - 1;
        }
    }

    // 2. For macro-expanded items (`bitflags! { #[derive(...)] pub struct ... }` or
    //    `cfg_rt! { #[derive(...)] pub struct ... }`), `span_start..span_end` covers the macro
    //    invocation itself so `#[derive(...)]` lives inside the span rather than before it.
    let end = floor_char_boundary(src, span_start.saturating_add(span_len) as usize);
    if out.is_empty() && start < end && src[start..end].contains("derive") {
        let toks = collect_non_trivia_tokens(&src[start..end], start as u32);
        let mut i = 0usize;
        while i + 2 < toks.len() {
            if toks[i].0 == SyntaxKind::POUND && toks[i + 1].0 == SyntaxKind::L_BRACK {
                let mut depth = 1u32;
                let mut j = i + 2;
                while j < toks.len() && depth > 0 {
                    match toks[j].0 {
                        SyntaxKind::L_BRACK => depth += 1,
                        SyntaxKind::R_BRACK => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                    j += 1;
                }
                if depth == 0 && j < toks.len() {
                    extract_derives_from_attr_slice(&toks[i + 2..j], &mut out);
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    out
}

fn extract_derives_from_attr_slice(
    toks: &[(SyntaxKind, String, u32, u32)],
    out: &mut Vec<(String, u32, u32)>,
) {
    let mut p = 0usize;
    if p + 1 < toks.len() && toks[p].0 == SyntaxKind::COLON && toks[p + 1].0 == SyntaxKind::COLON {
        p += 2;
    }
    if p >= toks.len() || toks[p].0 != SyntaxKind::IDENT {
        return;
    }
    let mut last_seg = toks[p].1.as_str();
    p += 1;
    while p + 2 < toks.len()
        && toks[p].0 == SyntaxKind::COLON
        && toks[p + 1].0 == SyntaxKind::COLON
        && toks[p + 2].0 == SyntaxKind::IDENT
    {
        last_seg = toks[p + 2].1.as_str();
        p += 3;
    }
    if p >= toks.len() || toks[p].0 != SyntaxKind::L_PAREN {
        return;
    }
    let Some(close_p) = find_matching_rparen(toks, p) else {
        return;
    };
    let inner = &toks[p + 1..close_p];
    if last_seg == "derive" {
        let mut cur_last: Option<(&str, u32, u32)> = None;
        let mut depth = 0u32;
        for (k, text, bs, be) in inner {
            match k {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => depth = depth.saturating_sub(1),
                SyntaxKind::IDENT if depth == 0 => cur_last = Some((text.as_str(), *bs, *be)),
                SyntaxKind::COMMA if depth == 0 => {
                    if let Some((tr, s, e)) = cur_last.take()
                        && !out.iter().any(|(existing, _, _)| existing == tr)
                    {
                        out.push((tr.to_owned(), s, e));
                    }
                }
                _ => {}
            }
        }
        if let Some((tr, s, e)) = cur_last
            && !out.iter().any(|(existing, _, _)| existing == tr)
        {
            out.push((tr.to_owned(), s, e));
        }
    } else if last_seg == "cfg_attr" {
        let mut depth = 0u32;
        let mut first_comma = None;
        for (idx, (k, _, _, _)) in inner.iter().enumerate() {
            match k {
                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => depth += 1,
                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                    depth = depth.saturating_sub(1);
                }
                SyntaxKind::COMMA if depth == 0 => {
                    first_comma = Some(idx);
                    break;
                }
                _ => {}
            }
        }
        let Some(fc) = first_comma else {
            return;
        };
        let mut seg_start = fc + 1;
        let mut nested = 0u32;
        for idx in (fc + 1)..=inner.len() {
            let is_sep = idx == inner.len() || (nested == 0 && inner[idx].0 == SyntaxKind::COMMA);
            if is_sep {
                if seg_start < idx {
                    extract_derives_from_attr_slice(&inner[seg_start..idx], out);
                }
                seg_start = idx + 1;
            } else {
                match inner[idx].0 {
                    SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => nested += 1,
                    SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                        nested = nested.saturating_sub(1);
                    }
                    _ => {}
                }
            }
        }
    }
}

fn known_derive_trait_by_hash(trait_key: u64) -> Option<&'static str> {
    const KNOWN_DERIVES: &[&str] = &[
        "Clone",
        "Copy",
        "Debug",
        "Default",
        "PartialEq",
        "Eq",
        "PartialOrd",
        "Ord",
        "Hash",
        "Serialize",
        "Deserialize",
        "Error",
        "Display",
        "Parser",
        "Subcommand",
        "Args",
        "ValueEnum",
        "Pod",
        "Zeroable",
        "Arbitrary",
        "From",
        "Into",
        "TryFrom",
        "TryInto",
        "AsRef",
        "Deref",
        "DerefMut",
    ];
    KNOWN_DERIVES
        .iter()
        .copied()
        .find(|&name| hash64_str(name) == trait_key)
}
