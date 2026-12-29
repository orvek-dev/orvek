//! Generic argument slots, expected-type inference, and match scrutinee variants.

use super::ident::IdentCompleteReq;
use super::*;

impl NavEngine {
    /// Classify the active positional slot inside a generic argument list `<...>` so completion
    /// accurately separates associated types, type parameters, const generics, and lifetimes.
    pub(super) fn classify_generic_arg_slot(
        &self,
        req: &IdentCompleteReq<'_>,
        tree: &crate::syntax_tree::SyntaxTree,
    ) -> GenericArgSlot {
        use rsym_parser::SyntaxKind;

        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            overlay,
            ..
        } = *req;
        let bytes = src.as_bytes();
        let cur = (prefix_start as usize).min(bytes.len());
        // Walk backward to find the innermost unclosed `<` opening a generic argument list.
        let mut angle_d = 0i32;
        let mut paren_d = 0i32;
        let mut brack_d = 0i32;
        let mut open_lt: Option<usize> = None;
        let mut i = cur;
        while i > 0 {
            i -= 1;
            match bytes[i] {
                b';' | b'{' | b'}' => break,
                b')' => paren_d += 1,
                b'(' => {
                    if paren_d == 0 {
                        break;
                    }
                    paren_d -= 1;
                }
                b']' => brack_d += 1,
                b'[' => {
                    if brack_d == 0 {
                        break;
                    }
                    brack_d -= 1;
                }
                b'>' if paren_d == 0 && brack_d == 0 => {
                    // Ignore `->` and `=>` arrows!
                    if i > 0 && matches!(bytes[i - 1], b'-' | b'=') {
                        continue;
                    }
                    angle_d += 1;
                }
                b'<' if paren_d == 0 && brack_d == 0 => {
                    if angle_d == 0 {
                        open_lt = Some(i);
                        break;
                    }
                    angle_d -= 1;
                }
                _ => {}
            }
        }
        let Some(lt_pos) = open_lt else {
            return GenericArgSlot::TypeOnly;
        };

        // Extract path/ident immediately before `<` (skipping optional `::` turbofish).
        let mut p = lt_pos;
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
            p -= 2;
            while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                p -= 1;
            }
        }
        let target_end = p;
        let target_start = walk_back_rust_ident(src, target_end);
        if target_start == target_end {
            return GenericArgSlot::TypeOnly;
        }
        let target_name = strip_raw_ident(&src[target_start..target_end]);
        // Also capture preceding segment for `Enum::Variant::<...>` fallback.
        let prev_seg: Option<&str> = {
            let mut q = target_start;
            while q > 0 && bytes[q - 1].is_ascii_whitespace() {
                q -= 1;
            }
            if q >= 2 && bytes[q - 1] == b':' && bytes[q - 2] == b':' {
                let pe = q - 2;
                let ps = walk_back_rust_ident(src, pe);
                (ps < pe).then(|| strip_raw_ident(&src[ps..pe]))
            } else {
                None
            }
        };

        // Inspect slice between `<` and `cur` for top-level `,` and `=`.
        let inside = &src[lt_pos + 1..cur];
        let mut last_comma_rel = 0usize;
        let mut top_commas = 0usize;
        let mut n_lt_args = 0usize;
        let mut ad = 0i32;
        let mut pd = 0i32;
        let mut bd = 0i32;
        let ib = inside.as_bytes();
        for idx in 0..ib.len() {
            match ib[idx] {
                b'(' => pd += 1,
                b')' => pd = (pd - 1).max(0),
                b'[' => bd += 1,
                b']' => bd = (bd - 1).max(0),
                b'<' if pd == 0 && bd == 0 => ad += 1,
                b'>' if pd == 0 && bd == 0 => {
                    if idx == 0 || !matches!(ib[idx - 1], b'-' | b'=') {
                        ad = (ad - 1).max(0);
                    }
                }
                b',' if ad == 0 && pd == 0 && bd == 0 => {
                    if inside[last_comma_rel..idx].trim_start().starts_with('\'') {
                        n_lt_args += 1;
                    }
                    top_commas += 1;
                    last_comma_rel = idx + 1;
                }
                _ => {}
            }
        }
        let cur_arg_slice = inside[last_comma_rel..].trim_start();

        // Helper to locate a target item's signature, kind, and trait associated items (including supertraits).
        let find_target = |name: &str| -> Option<(DefKind, String, Vec<String>, Vec<String>)> {
            // 1. Scan current `SyntaxTree` first (covers same-file trait aliases, assoc types,
            //    methods in `impl`, and unsaved edits!).
            for (nid, node) in tree.nodes.iter().enumerate() {
                let dk_opt = match node.kind {
                    SyntaxKind::TRAIT => Some(DefKind::Trait),
                    SyntaxKind::STRUCT => Some(DefKind::Struct),
                    SyntaxKind::ENUM => Some(DefKind::Enum),
                    SyntaxKind::UNION => Some(DefKind::Union),
                    SyntaxKind::TYPE_ALIAS => Some(DefKind::TypeAlias),
                    SyntaxKind::FN => Some(DefKind::Fn),
                    _ => None,
                };
                let Some(dk) = dk_opt else {
                    continue;
                };
                if let Some(nn) = tree.find_child(nid as u32, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                    && strip_raw_ident(tree.tok_text(src, tid)) == name
                {
                    let ntxt = tree.node_text(src, nid as u32);
                    let hdr = ntxt.split('{').next().unwrap_or(ntxt).trim().to_owned();
                    let mut assoc_tys = Vec::new();
                    let mut assoc_consts = Vec::new();
                    if dk == DefKind::Trait {
                        if let Some(ail) = tree.find_child(nid as u32, SyntaxKind::ASSOC_ITEM_LIST)
                        {
                            for ch in tree.child_nodes(ail) {
                                let ck = tree.nodes[ch as usize].kind;
                                if let Some(cnn) = tree.find_child(ch, SyntaxKind::NAME)
                                    && let Some(ctid) = tree.first_ident_tok(cnn)
                                {
                                    let cname = strip_raw_ident(tree.tok_text(src, ctid));
                                    if ck == SyntaxKind::TYPE_ALIAS && !cname.is_empty() {
                                        assoc_tys.push(cname.to_owned());
                                    } else if ck == SyntaxKind::CONST && !cname.is_empty() {
                                        assoc_consts.push(cname.to_owned());
                                    }
                                }
                            }
                        }
                        // Also pull supertrait associated types (`trait Trait2: Trait1`).
                        if let Some(tbl) = tree.find_child(nid as u32, SyntaxKind::TYPE_BOUND_LIST)
                        {
                            for part in tree.node_text(src, tbl).split('+') {
                                let sname = part.trim().split('<').next().unwrap_or("").trim();
                                if sname.is_empty() || sname.starts_with('\'') {
                                    continue;
                                }
                                for sgid in self.resolver.resolve_path_with_overlay(
                                    crate_id,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &[sname],
                                    false,
                                    0,
                                    overlay,
                                ) {
                                    for ch in self.resolver.direct_children_fast(sgid, overlay) {
                                        if let Some(ci) = self.resolver.def_info(ch, overlay)
                                            && ci.kind == DefKind::TypeAlias
                                            && !ci.name.is_empty()
                                            && !assoc_tys.contains(&ci.name)
                                        {
                                            assoc_tys.push(ci.name);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return Some((dk, hdr, assoc_tys, assoc_consts));
                }
            }
            // 2. Fallback to resolver for imported/external items.
            for gid in self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                &[name],
                false,
                0,
                overlay,
            ) {
                if let Some(di) = self.resolver.def_info(gid, overlay) {
                    let mut assoc_tys = Vec::new();
                    let mut assoc_consts = Vec::new();
                    if di.kind == DefKind::Trait {
                        for ch in self.resolver.direct_children_fast(gid, overlay) {
                            if let Some(ci) = self.resolver.def_info(ch, overlay) {
                                if ci.kind == DefKind::TypeAlias && !ci.name.is_empty() {
                                    assoc_tys.push(ci.name);
                                } else if ci.kind == DefKind::Const && !ci.name.is_empty() {
                                    assoc_consts.push(ci.name);
                                }
                            }
                        }
                    }
                    return Some((di.kind, di.signature, assoc_tys, assoc_consts));
                }
            }
            None
        };

        let target_info = find_target(target_name).or_else(|| prev_seg.and_then(find_target));
        let Some((dk, hdr, assoc_tys, assoc_consts)) = target_info else {
            return GenericArgSlot::TypeOnly;
        };

        // Case 1: Associated binding RHS (`MyTrait<Item1 = $0>`, `MyTrait<C = $0>`).
        if let Some((lhs_raw, _)) = cur_arg_slice.split_once('=') {
            let lhs_name = strip_raw_ident(lhs_raw.split('<').next().unwrap_or(lhs_raw).trim());
            if assoc_consts.iter().any(|c| c == lhs_name) {
                return GenericArgSlot::ConstOnly;
            }
            return GenericArgSlot::TypeOnly;
        }

        // Case 2: Positional generic argument (`arg_idx = top_commas`).
        let (n_lt, non_lt) = parse_generic_params_from_header(&hdr);
        if n_lt > 0 && n_lt_args > 0 && n_lt_args < n_lt {
            // Collect enclosing lifetimes (`'a`) from enclosing `FN`/`IMPL`/`STRUCT`/`ENUM`/`TRAIT`.
            let mut lts = Vec::new();
            if let Some(tid) = tree.find_token_at(prefix_start).or_else(|| {
                tree.tokens
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, t)| t.byte_end <= prefix_start)
                    .map(|(idx, _)| idx as u32)
            }) {
                for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
                    if let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST) {
                        for gp in tree.child_nodes(gpl) {
                            if tree.nodes[gp as usize].kind == SyntaxKind::LIFETIME_PARAM {
                                let lt_txt = tree
                                    .node_text(src, gp)
                                    .split(':')
                                    .next()
                                    .unwrap_or("")
                                    .trim();
                                if lt_txt.starts_with('\'') && !lts.iter().any(|x| x == lt_txt) {
                                    lts.push(lt_txt.to_owned());
                                }
                            }
                        }
                    }
                }
            }
            return GenericArgSlot::LifetimeOnly(lts);
        }

        let non_lt_idx = top_commas.saturating_sub(n_lt_args);
        if non_lt_idx < non_lt.len() {
            let (is_const, has_default) = non_lt[non_lt_idx];
            if is_const {
                GenericArgSlot::ConstOnly
            } else if dk == DefKind::Trait && has_default && !assoc_tys.is_empty() {
                GenericArgSlot::TypeOrAssocType(assoc_tys)
            } else {
                GenericArgSlot::TypeOnly
            }
        } else if dk == DefKind::Trait && !assoc_tys.is_empty() {
            GenericArgSlot::AssocTypeOnly(assoc_tys)
        } else {
            GenericArgSlot::TypeOnly
        }
    }

    /// Infer an expected concrete type at a type annotation / return type / closure param slot
    /// (`const FOO: $0 = Foo(2);`, `let foo: $0 = a::x();`, `fn f2(x: u64) -> $0 { x + 5 }`,
    /// `fn f2(x: $0) { f1(x); }`, `f1(|x: $0)`, `f1(|x| -> $0 { x + 5 })`, `fn x() u$0 {&2u32}`).
    pub(super) fn infer_expected_type_at_type_pos(
        &self,
        req: &IdentCompleteReq<'_>,
        tree: &crate::syntax_tree::SyntaxTree,
        is_missing_ret_arrow: bool,
    ) -> Option<String> {
        use rsym_parser::SyntaxKind;

        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            byte_offset,
            overlay,
            ..
        } = *req;
        let infer_expr_str = |raw_expr: &str,
                              locals: &FxHashMap<String, String>|
         -> Option<String> {
            fn inner_infer(
                eng: &NavEngine,
                req: &IdentCompleteReq<'_>,
                raw: &str,
                locals: &FxHashMap<String, String>,
                depth: u8,
            ) -> Option<String> {
                if depth > 4 {
                    return None;
                }
                let e = raw.trim().trim_end_matches(';').trim();
                if e.is_empty() {
                    return None;
                }
                if e == "()" {
                    return Some("()".to_owned());
                }
                if let Some(rest) = e.strip_prefix("&mut ") {
                    let sub = inner_infer(eng, req, rest, locals, depth + 1)?;
                    return Some(format!("&mut {sub}"));
                }
                if let Some(rest) = e.strip_prefix('&') {
                    let sub = inner_infer(eng, req, rest, locals, depth + 1)?;
                    return Some(format!("&{sub}"));
                }
                if e == "true" || e == "false" {
                    return Some("bool".to_owned());
                }
                if e.starts_with('"') && e.ends_with('"') {
                    return Some("&str".to_owned());
                }
                if let Some(ty) = crate::std_tables::infer_numeric_literal_type(e) {
                    return Some(ty.to_owned());
                }
                if let Some(ty) = locals.get(e) {
                    return Some(ty.clone());
                }
                // Cast expression `expr as Ty` (e.g. `0xff as f32` -> `f32`).
                if let Some((_, cast_rhs)) = e.rsplit_once(" as ") {
                    let rhs_clean = cast_rhs.trim();
                    if !rhs_clean.is_empty()
                        && !rhs_clean.contains(' ')
                        && crate::sig::parse_type_expr(rhs_clean).is_some()
                    {
                        return Some(rhs_clean.to_owned());
                    }
                }
                // Simple binary expression `x + 5` / `1 + 0xff32` -> type of LHS operand!
                for op in [" + ", " - ", " * ", " / ", " % ", " & ", " | ", " ^ "] {
                    if let Some((lhs, _)) = e.split_once(op)
                        && let Some(lty) = inner_infer(eng, req, lhs, locals, depth + 1)
                    {
                        return Some(lty);
                    }
                }
                // Call or tuple-struct constructor `Foo(2)` / `a::x()`.
                if let Some(lp) = e.find('(')
                    && e.ends_with(')')
                {
                    let callee = e[..lp].trim();
                    let args_str = &e[lp + 1..e.len() - 1];
                    let is_g = callee.starts_with("::");
                    let (segs, _) = split_rust_path_refs(callee);
                    if segs.is_empty() {
                        return None;
                    }
                    let mod_prefix = if segs.len() >= 2 {
                        format!("{}::", segs[..segs.len() - 1].join("::"))
                    } else {
                        String::new()
                    };
                    for gid in eng.resolver.resolve_path_with_overlay(
                        req.crate_id,
                        req.from_mod,
                        req.inline_path,
                        req.enclosing_item,
                        &segs,
                        is_g,
                        0,
                        req.overlay,
                    ) {
                        let Some(di) = eng.resolver.def_info(gid, req.overlay) else {
                            continue;
                        };
                        if di.kind == DefKind::Fn {
                            let (_, ret_opt) = parse_fn_sig_params_and_ret(&di.signature);
                            let ret = ret_opt?;
                            if !mod_prefix.is_empty() {
                                // Collect names defined in the callee's owning module so `Foo<Foo<i32>>`
                                // becomes `a::Foo<a::Foo<i32>>` when `Foo` is not in current scope!
                                let mut mod_names: FxHashSet<String> = FxHashSet::default();
                                if is_overlay_def(gid.local_def)
                                    && let Some(ov) = req.overlay
                                    && let Some((of, od)) = ov.get_def(gid)
                                {
                                    for d in &of.defs {
                                        if d.inline_mod_path == od.inline_mod_path
                                            && matches!(
                                                d.kind,
                                                DefKind::Struct
                                                    | DefKind::Enum
                                                    | DefKind::Union
                                                    | DefKind::TypeAlias
                                            )
                                        {
                                            mod_names.insert(strip_raw_ident(&d.name).to_owned());
                                        }
                                    }
                                } else if let Some(sh) = eng.cache.get_shard(gid.crate_id)
                                    && let Some(mt) = eng.resolver.get_mod_tree(gid.crate_id)
                                {
                                    let owner_m =
                                        Resolver::def_owner_mod_fast(&sh.view(), gid.local_def);
                                    for (mname, _) in mt.mod_items_iter(owner_m) {
                                        mod_names.insert(mname.to_owned());
                                    }
                                }
                                return Some(qualify_type_str_for_mod(
                                    &ret,
                                    &mod_prefix,
                                    &mod_names,
                                ));
                            }
                            return Some(ret);
                        } else if di.kind == DefKind::Struct {
                            let sname = strip_raw_ident(&di.name);
                            let args = split_top_level_commas(args_str);
                            if sig_has_generics(&di.signature) && !args.is_empty() {
                                let mut arg_tys = Vec::new();
                                for a in &args {
                                    if let Some(at) = inner_infer(eng, req, a, locals, depth + 1) {
                                        arg_tys.push(at);
                                    }
                                }
                                if !arg_tys.is_empty() {
                                    return Some(format!(
                                        "{mod_prefix}{sname}<{}>",
                                        arg_tys.join(", ")
                                    ));
                                }
                            }
                            return Some(format!("{mod_prefix}{sname}"));
                        }
                    }
                }
                None
            }
            inner_infer(self, req, raw_expr, locals, 0)
        };

        let anchor_tok = tree.find_token_at(prefix_start).or_else(|| {
            tree.tokens
                .iter()
                .enumerate()
                .rev()
                .find(|(_, t)| t.byte_end <= prefix_start)
                .map(|(i, _)| i as u32)
        })?;
        let ancs = tree.ancestors(tree.tokens[anchor_tok as usize].parent);

        // 1. `const FOO: $0 = expr;`, `static FOO: $0 = expr;`, `let foo: $0 = expr;`.
        for &anc in &ancs {
            let k = tree.nodes[anc as usize].kind;
            if matches!(
                k,
                SyntaxKind::CONST | SyntaxKind::STATIC | SyntaxKind::LET_STMT
            ) {
                let txt = tree.node_text(src, anc);
                if let Some((_, rhs)) = txt.split_once('=') {
                    let locals = FxHashMap::default();
                    return infer_expr_str(rhs, &locals);
                }
                return None;
            }
            if matches!(k, SyntaxKind::CLOSURE_EXPR | SyntaxKind::FN) {
                break;
            }
        }

        // 2. Closure parameter (`f1(|x: $0)`) or closure return type (`f1(|x| -> $0 { ... })`).
        if let Some(&clos_anc) = ancs
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CLOSURE_EXPR)
        {
            let is_clos_ret = ancs
                .iter()
                .take_while(|&&a| a != clos_anc)
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::RET_TYPE);
            let param_idx = if !is_clos_ret {
                tree.find_child(clos_anc, SyntaxKind::PARAM_LIST)
                    .map(|pl| {
                        tree.child_nodes(pl)
                            .filter(|&c| {
                                tree.nodes[c as usize].kind == SyntaxKind::PARAM
                                    && tree.nodes[c as usize].byte_end <= prefix_start
                            })
                            .count()
                    })
                    .unwrap_or(0)
            } else {
                0
            };
            if let Some(&call_anc) = ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)
            {
                let call_txt = tree.node_text(src, call_anc);
                if let Some(lp) = call_txt.find('(') {
                    let callee = call_txt[..lp].trim();
                    let arg_idx = tree
                        .find_child(call_anc, SyntaxKind::ARG_LIST)
                        .map(|al| {
                            let al_s = tree.nodes[al as usize].byte_start as usize;
                            let clos_s = tree.nodes[clos_anc as usize].byte_start as usize;
                            src.get(al_s..clos_s.min(src.len()))
                                .map(|s| s.matches(',').count())
                                .unwrap_or(0)
                        })
                        .unwrap_or(0);
                    let (segs, _) = split_rust_path_refs(callee);
                    for gid in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &segs,
                        callee.starts_with("::"),
                        0,
                        overlay,
                    ) {
                        if let Some(di) = self.resolver.def_info(gid, overlay)
                            && di.kind == DefKind::Fn
                        {
                            let (ptys, _) = parse_fn_sig_params_and_ret(&di.signature);
                            if let Some(fn_pty) = ptys.get(arg_idx) {
                                let (clos_ptys, clos_ret) = parse_fn_sig_params_and_ret(fn_pty);
                                if is_clos_ret {
                                    return clos_ret;
                                } else {
                                    return clos_ptys.get(param_idx).cloned();
                                }
                            }
                        }
                    }
                }
            }
            return None;
        }

        // 2b. Unclosed closure parameter inside call (`f1(|x: $0)` where missing closing `|`
        //     prevented `CLOSURE_EXPR` parsing).
        if let Some(&call_anc) = ancs
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)
        {
            let call_s = tree.nodes[call_anc as usize].byte_start as usize;
            let pre_in_call = src
                .get(call_s..(prefix_start as usize).min(src.len()))
                .unwrap_or("");
            if let Some(lp) = pre_in_call.find('(')
                && let Some(bar) = pre_in_call[lp + 1..].rfind('|')
                && pre_in_call[lp + 1 + bar + 1..].trim_end().ends_with(':')
            {
                let callee = pre_in_call[..lp].trim();
                let before_bar = &pre_in_call[lp + 1..lp + 1 + bar];
                let arg_idx = before_bar.matches(',').count();
                let after_bar = &pre_in_call[lp + 1 + bar + 1..];
                let param_idx = after_bar.matches(',').count();
                let (segs, _) = split_rust_path_refs(callee);
                for gid in self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &segs,
                    callee.starts_with("::"),
                    0,
                    overlay,
                ) {
                    if let Some(di) = self.resolver.def_info(gid, overlay)
                        && di.kind == DefKind::Fn
                    {
                        let (ptys, _) = parse_fn_sig_params_and_ret(&di.signature);
                        if let Some(fn_pty) = ptys.get(arg_idx) {
                            let (clos_ptys, _) = parse_fn_sig_params_and_ret(fn_pty);
                            if let Some(ty) = clos_ptys.get(param_idx) {
                                return Some(ty.clone());
                            }
                        }
                    }
                }
            }
        }

        // 3. Function param (`fn f2(x: $0) { f1(x); }`) or function return type
        //    (`fn f2(x: u64) -> $0 { x + 5 }`, `fn foo() -> B$0 { struct Bar; }`, `fn x() u$0 {&2u32}`).
        if let Some(&fn_anc) = ancs
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        {
            let before_cur_s = src[..(prefix_start as usize).min(src.len())].trim_end();
            let in_param_list = ancs.iter().take_while(|&&a| a != fn_anc).any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::PARAM | SyntaxKind::PARAM_LIST
                )
            });
            let param_name_opt: Option<String> = ancs
                .iter()
                .take_while(|&&a| a != fn_anc)
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PARAM)
                .map(|&param_node| {
                    tree.node_text(src, param_node)
                        .split(':')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .trim_start_matches("mut ")
                        .trim()
                        .to_owned()
                })
                .or_else(|| {
                    if in_param_list && before_cur_s.ends_with(':') {
                        let pre_c = before_cur_s.trim_end_matches(':').trim_end();
                        let s = walk_back_rust_ident(pre_c, pre_c.len());
                        (s < pre_c.len()).then(|| pre_c[s..].to_owned())
                    } else {
                        None
                    }
                });
            if let Some(pname) = param_name_opt {
                if !pname.is_empty()
                    && let Some(blk) = tree.find_child(fn_anc, SyntaxKind::BLOCK_EXPR)
                {
                    let btxt = tree.node_text(src, blk);
                    // Scan simple calls `callee(args...)` in the function body for `pname`.
                    let mut search_from = 0usize;
                    while let Some(rel_lp) = btxt[search_from..].find('(') {
                        let lp = search_from + rel_lp;
                        search_from = lp + 1;
                        let callee_s = walk_back_rust_ident(btxt, lp);
                        if callee_s == lp {
                            continue;
                        }
                        let callee = strip_raw_ident(&btxt[callee_s..lp]);
                        if matches!(callee, "if" | "while" | "match" | "for" | "return") {
                            continue;
                        }
                        if let Some(rel_rp) = btxt[lp + 1..].find(')') {
                            let args = split_top_level_commas(&btxt[lp + 1..lp + 1 + rel_rp]);
                            if let Some(aidx) = args.iter().position(|a| a.trim() == pname) {
                                for gid in self.resolver.resolve_path_with_overlay(
                                    crate_id,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &[callee],
                                    false,
                                    0,
                                    overlay,
                                ) {
                                    if let Some(di) = self.resolver.def_info(gid, overlay)
                                        && di.kind == DefKind::Fn
                                    {
                                        let (ptys, _) = parse_fn_sig_params_and_ret(&di.signature);
                                        if let Some(ty) = ptys.get(aidx) {
                                            return Some(ty.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                return None;
            }

            // Function return type ONLY when cursor is actually in `RET_TYPE` or missing-`->` slot
            // (NEVER leak `()` into `GENERIC_ARG_LIST` or `PARAM_LIST`!).
            let in_generic_arg = ancs
                .iter()
                .take_while(|&&a| a != fn_anc)
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::GENERIC_ARG_LIST);
            let in_ret_type = !in_generic_arg
                && !in_param_list
                && (is_missing_ret_arrow
                    || ancs
                        .iter()
                        .take_while(|&&a| a != fn_anc)
                        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::RET_TYPE)
                    || before_cur_s.ends_with("->"));
            if !in_ret_type {
                return None;
            }

            // Function return type: inspect `FN`'s `BLOCK_EXPR` (or `{...}` right after cursor!).
            let mut locals: FxHashMap<String, String> = FxHashMap::default();
            if let Some(pl) = tree.find_child(fn_anc, SyntaxKind::PARAM_LIST) {
                for ch in tree.child_nodes(pl) {
                    if tree.nodes[ch as usize].kind == SyntaxKind::PARAM {
                        let pt = tree.node_text(src, ch);
                        if let Some((pn, pty)) = pt.split_once(':') {
                            let pnc = pn.trim().trim_start_matches("mut ").trim();
                            if !pnc.is_empty() && !pty.trim().is_empty() {
                                locals.insert(pnc.to_owned(), pty.trim().to_owned());
                            }
                        }
                    }
                }
            }
            if let Some(blk) = tree.find_child(fn_anc, SyntaxKind::BLOCK_EXPR) {
                let tail_opt = tree.find_child(blk, SyntaxKind::STMT_LIST).and_then(|sl| {
                    let mut last_expr = None;
                    for ch in tree.child_nodes(sl) {
                        let ck = tree.nodes[ch as usize].kind;
                        if matches!(
                            ck,
                            SyntaxKind::STRUCT
                                | SyntaxKind::ENUM
                                | SyntaxKind::UNION
                                | SyntaxKind::FN
                                | SyntaxKind::TRAIT
                                | SyntaxKind::IMPL
                                | SyntaxKind::TYPE_ALIAS
                                | SyntaxKind::CONST
                                | SyntaxKind::STATIC
                                | SyntaxKind::USE
                                | SyntaxKind::MODULE
                                | SyntaxKind::LET_STMT
                        ) {
                            continue;
                        }
                        if ck == SyntaxKind::EXPR_STMT {
                            let stxt = tree.node_text(src, ch).trim();
                            if stxt.ends_with(';') {
                                last_expr = None;
                            } else {
                                last_expr = Some(stxt);
                            }
                        } else {
                            last_expr = Some(tree.node_text(src, ch).trim());
                        }
                    }
                    last_expr
                });
                return match tail_opt {
                    Some(tail) if !tail.is_empty() => infer_expr_str(tail, &locals),
                    _ => Some("()".to_owned()),
                };
            }
            // Fallback for `fn x() u$0 {&2u32}` where missing `->` prevented `BLOCK_EXPR` attachment to `FN`.
            let after_cur = src[(byte_offset as usize).min(src.len())..].trim_start();
            if let Some(rest) = after_cur.strip_prefix('{')
                && let Some(rb) = rest.find('}')
            {
                let inner = rest[..rb].trim();
                if !inner.is_empty() && !inner.contains(';') {
                    return infer_expr_str(inner, &locals);
                }
            }
        }
        None
    }

    /// Emit qualified `Enum::Variant` pattern completions inside `match scrutinee { $0 }`
    /// (supporting `match (Enum::A) { $0 }`, `match x { $0 }` through `type Alias = Enum`,
    /// `m!(match E::X { a$0 })`, and skipping qualified forms when `use Enum::*;` is active).
    pub(super) fn emit_match_scrutinee_enum_variants(
        &self,
        req: &IdentCompleteReq<'_>,
        tree: &crate::syntax_tree::SyntaxTree,
        anchor_ancs: &[u32],
        seen_names: &mut FxHashSet<String>,
        items: &mut Vec<CompletionCandidate>,
    ) {
        use rsym_parser::SyntaxKind;

        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            overlay,
            ..
        } = *req;

        // 1. Extract scrutinee text from enclosing `MATCH_EXPR` or macro `TOKEN_TREE` `match <scrut> {`.
        let scrut_text: Option<String> = if let Some(&m_anc) = anchor_ancs
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::MATCH_EXPR)
        {
            let mtxt = tree.node_text(src, m_anc);
            mtxt.strip_prefix("match")
                .and_then(|r| r.split('{').next())
                .map(|s| s.trim().to_owned())
        } else {
            let pre = &src[..(prefix_start as usize).min(src.len())];
            pre.rfind('{').and_then(|lb| {
                let before_lb = pre[..lb].trim_end();
                let seg = before_lb
                    .rsplit(['(', '[', ';', '{'])
                    .next()
                    .unwrap_or(before_lb)
                    .trim();
                seg.strip_prefix("match ")
                    .or_else(|| seg.strip_prefix("match("))
                    .map(|s| s.trim().to_owned())
            })
        };
        let Some(scrut_raw) = scrut_text else {
            return;
        };
        let mut s = scrut_raw.trim();
        while s.starts_with('(') && s.ends_with(')') && s.len() >= 2 {
            s = s[1..s.len() - 1].trim();
        }
        s = s
            .trim_start_matches('&')
            .trim()
            .trim_start_matches("mut ")
            .trim();
        if s.is_empty() {
            return;
        }

        // 2. Resolve the scrutinee to an `Enum` definition (via `Enum::Variant` path or local/param type annotation).
        let enum_path: Option<String> = if let Some((ep, _)) = s.rsplit_once("::") {
            Some(ep.trim().to_owned())
        } else {
            // Look up local / parameter declaration `<name>: <Type>` in enclosing `FN`.
            anchor_ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
                .and_then(|&fn_anc| {
                    if let Some(pl) = tree.find_child(fn_anc, SyntaxKind::PARAM_LIST) {
                        for ch in tree.child_nodes(pl) {
                            if tree.nodes[ch as usize].kind == SyntaxKind::PARAM {
                                let pt = tree.node_text(src, ch);
                                if let Some((pn, pty)) = pt.split_once(':') {
                                    let pnc = pn.trim().trim_start_matches("mut ").trim();
                                    if pnc == s {
                                        return Some(
                                            pty.trim()
                                                .trim_start_matches('&')
                                                .trim()
                                                .trim_start_matches("mut ")
                                                .split('<')
                                                .next()
                                                .unwrap_or("")
                                                .trim()
                                                .to_owned(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    None
                })
        };
        let Some(epath) = enum_path else {
            return;
        };
        if epath.is_empty() {
            return;
        }
        let is_g = epath.starts_with("::");
        let segs: Vec<&str> = epath
            .trim_start_matches("::")
            .split("::")
            .map(strip_raw_ident)
            .filter(|x| !x.is_empty())
            .collect();
        if segs.is_empty() {
            return;
        }

        for gid in self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            is_g,
            0,
            overlay,
        ) {
            let ug = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            let Some(einfo) = self.resolver.def_info(ug, overlay) else {
                continue;
            };
            if einfo.kind != DefKind::Enum {
                continue;
            }
            let ename = strip_raw_ident(&einfo.name);
            // Skip qualified `Enum::Variant` if `use Enum::*;` already brought variants into scope.
            let glob_pattern = format!("use {ename}::*;");
            let fn_has_glob = anchor_ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
                .is_some_and(|&f| tree.node_text(src, f).contains(&glob_pattern));
            if fn_has_glob || src[..(prefix_start as usize).min(src.len())].contains(&glob_pattern)
            {
                return;
            }
            for vgid in self.resolver.direct_children_fast(ug, overlay) {
                if let Some(vi) = self.resolver.def_info(vgid, overlay)
                    && vi.kind == DefKind::Variant
                    && !vi.name.is_empty()
                {
                    let vclean = strip_raw_ident(&vi.name);
                    let lbl = format!("{ename}::{vclean}");
                    if seen_names.insert(lbl.clone()) {
                        items.push(make_candidate(lbl, "variant", None, None, 0, Some(vgid)));
                    }
                }
            }
            break;
        }
    }
}
