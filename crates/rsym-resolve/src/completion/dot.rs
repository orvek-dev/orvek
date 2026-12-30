//! Dot-member fallback completion and sysroot primitive/atomic tables.

use super::*;

/// Emit macro-generated primitive integer inherent methods (Rust 1.100+ `core` generates `impl u32`
/// via `uint_impl!`/`int_impl!` macros). Guarded strictly on external sysroot presence.
pub(super) fn emit_prim_int_dot_methods(
    prefix: &str,
    allow_snippet: bool,
    sort_tier: u8,
    seen: &mut FxHashSet<String>,
    out: &mut Vec<CompletionCandidate>,
) {
    let groups: &[(&[&str], &str, &str)] = &[
        (
            &[
                "saturating_add",
                "saturating_sub",
                "saturating_mul",
                "wrapping_add",
                "wrapping_sub",
                "wrapping_mul",
                "div_ceil",
                "rem_euclid",
                "div_euclid",
                "midpoint",
            ],
            "fn(self, rhs: Self) -> Self",
            "(${1:rhs})$0",
        ),
        (
            &[
                "checked_add",
                "checked_sub",
                "checked_mul",
                "checked_div",
                "checked_rem",
            ],
            "fn(self, rhs: Self) -> Option<Self>",
            "(${1:rhs})$0",
        ),
        (
            &["overflowing_add", "overflowing_sub", "overflowing_mul"],
            "fn(self, rhs: Self) -> (Self, bool)",
            "(${1:rhs})$0",
        ),
        (
            &["abs_diff"],
            "fn(self, other: Self) -> Self",
            "(${1:other})$0",
        ),
        (
            &["is_multiple_of"],
            "fn(self, rhs: Self) -> bool",
            "(${1:rhs})$0",
        ),
        (
            &[
                "abs",
                "unsigned_abs",
                "to_le",
                "to_be",
                "next_power_of_two",
                "swap_bytes",
                "reverse_bits",
            ],
            "fn(self) -> Self",
            "()$0",
        ),
        (
            &["to_le_bytes", "to_be_bytes", "to_ne_bytes"],
            "fn(self) -> [u8; N]",
            "()$0",
        ),
        (
            &[
                "leading_zeros",
                "trailing_zeros",
                "count_ones",
                "count_zeros",
                "ilog2",
                "ilog10",
            ],
            "fn(self) -> u32",
            "()$0",
        ),
        (&["is_power_of_two"], "fn(self) -> bool", "()$0"),
        (&["pow"], "fn(self, exp: u32) -> Self", "(${1:exp})$0"),
        (
            &["rotate_left", "rotate_right"],
            "fn(self, n: u32) -> Self",
            "(${1:n})$0",
        ),
    ];
    for &(names, det, tail) in groups {
        for &name in names {
            if prefix_matches(name, prefix) && seen.insert(name.to_owned()) {
                out.push(make_candidate(
                    name.to_owned(),
                    "method",
                    Some(det.to_owned()),
                    allow_snippet.then(|| format!("{name}{tail}")),
                    sort_tier,
                    None,
                ));
            }
        }
    }
}

/// Emit macro-generated inherent methods on `core::sync::atomic::Atomic{Bool,U*,I*}`.
pub(super) fn emit_atomic_dot_methods_for_head(
    head: &str,
    prefix: &str,
    allow_snippet: bool,
    sort_tier: u8,
    seen: &mut FxHashSet<String>,
    out: &mut Vec<CompletionCandidate>,
) {
    let is_bool = match head {
        "AtomicBool" => true,
        "AtomicU8" | "AtomicU16" | "AtomicU32" | "AtomicU64" | "AtomicUsize" | "AtomicI8"
        | "AtomicI16" | "AtomicI32" | "AtomicI64" | "AtomicIsize" => false,
        _ => return,
    };
    let t = if is_bool { "bool" } else { "Self" };
    let val_ops: &[&str] = if is_bool {
        &["swap", "fetch_and", "fetch_nand", "fetch_or", "fetch_xor"]
    } else {
        &[
            "swap",
            "fetch_add",
            "fetch_sub",
            "fetch_and",
            "fetch_or",
            "fetch_xor",
            "fetch_max",
            "fetch_min",
        ]
    };
    let mut push = |name: &str, det: String, tail: &str| {
        if prefix_matches(name, prefix) && seen.insert(name.to_owned()) {
            out.push(make_candidate(
                name.to_owned(),
                "method",
                Some(det),
                allow_snippet.then(|| format!("{name}{tail}")),
                sort_tier,
                None,
            ));
        }
    };
    push(
        "load",
        format!("fn(&self, order: Ordering) -> {t}"),
        "(${1:order})$0",
    );
    push(
        "store",
        format!("fn(&self, val: {t}, order: Ordering)"),
        "(${1:val}, ${2:order})$0",
    );
    for &op in val_ops {
        push(
            op,
            format!("fn(&self, val: {t}, order: Ordering) -> {t}"),
            "(${1:val}, ${2:order})$0",
        );
    }
    for op in ["compare_exchange", "compare_exchange_weak"] {
        push(
            op,
            format!(
                "fn(&self, current: {t}, new: {t}, success: Ordering, failure: Ordering) -> Result<{t}, {t}>"
            ),
            "(${1:current}, ${2:new}, ${3:success}, ${4:failure})$0",
        );
    }
    push(
        "fetch_update",
        format!("fn(&self, set_order: Ordering, fetch_order: Ordering, f: F) -> Result<{t}, {t}>"),
        "(${1:set_order}, ${2:fetch_order}, ${3:f})$0",
    );
    push("into_inner", format!("fn(self) -> {t}"), "()$0");
    push("get_mut", format!("fn(&mut self) -> &mut {t}"), "()$0");
}

impl NavEngine {
    /// Lightweight semantic fallback dot-member completion when `tier2` returns empty:
    /// - `const`/`static` receivers (`TAB.len()`, `IGNORE_MESSAGES.store(...)`, `A { f: 1 }.$0`)
    /// - `self.<idx>.` tuple-struct field accesses (`self.0.blah()`, `self.0.wrapping_mul(...)`)
    /// - function-local structs (`struct FindTyParams { ... } let visitor = FindTyParams { ... }; visitor.|`)
    /// - `if let Enum::Variant(binding) = ...` tuple-variant destructuring (`arguments.colon2_token`)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_complete_const_static_dot_fallback(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        dot_byte: u32,
        prefix: &str,
        allow_snippet: bool,
        tree: &crate::syntax_tree::SyntaxTree,
        overlay: Option<&DirtyOverlay>,
        res: &mut CompletionResult,
    ) {
        use rsym_parser::SyntaxKind;

        let tok_id = match tree
            .find_token_at(dot_byte)
            .or_else(|| dot_byte.checked_sub(1).and_then(|o| tree.find_token_at(o)))
            .or_else(|| {
                tree.tokens
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, t)| t.byte_end <= dot_byte)
                    .map(|(i, _)| i as u32)
            }) {
            Some(t) => t,
            None => return,
        };
        let ancs = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let in_fn = ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN);
        let in_const_or_static = ancs.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::CONST | SyntaxKind::STATIC
            )
        });
        if !in_fn && !in_const_or_static {
            return;
        }

        // Inspect receiver text immediately before `dot_byte`.
        let bytes = src.as_bytes();
        let mut end = (dot_byte as usize).min(bytes.len());
        while end > 0 && bytes[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        if end == 0 {
            return;
        }
        let mut recv_ty_paths: Vec<(Vec<String>, bool)> = Vec::new();
        let mut recv_ty_origin: Option<(u16, u32)> = None;
        let mut recv_prim: Option<&'static str> = None;
        let mut recv_is_slice = false;
        let mut recv_is_unit = false;
        let mut seen: FxHashSet<String> = FxHashSet::default();

        let classify_prim = crate::std_tables::canonical_stable_prim;
        let parse_ty_to_paths_or_prim =
            |ty_raw: &str,
             recv_prim: &mut Option<&'static str>,
             recv_is_slice: &mut bool,
             recv_ty_paths: &mut Vec<(Vec<String>, bool)>| {
                let stripped = strip_type_ref_and_lifetimes(ty_raw);
                if stripped.starts_with('[') && stripped.ends_with(']') {
                    *recv_is_slice = true;
                    return;
                }
                let head = extract_type_head_from_text(stripped);
                if let Some(p) = classify_prim(head) {
                    *recv_prim = Some(p);
                } else {
                    for pair in extract_type_and_deref_paths(stripped) {
                        if let Some(p) = pair.0.last().and_then(|s| classify_prim(s.as_str())) {
                            *recv_prim = Some(p);
                        } else if !recv_ty_paths.contains(&pair) {
                            recv_ty_paths.push(pair);
                        }
                    }
                }
            };

        // Helper: find a struct definition node by name in `tree` (enclosing fn or file).
        let find_local_struct_node = |sname: &str| -> Option<u32> {
            tree.nodes.iter().enumerate().find_map(|(nid, node)| {
                (node.kind == SyntaxKind::STRUCT
                    && tree
                        .find_child(nid as u32, SyntaxKind::NAME)
                        .and_then(|nn| tree.first_ident_tok(nn))
                        .is_some_and(|tid| strip_raw_ident(tree.tok_text(src, tid)) == sname))
                .then_some(nid as u32)
            })
        };
        let find_local_struct_tuple_field = |sname: &str, fidx: usize| -> Option<String> {
            let tfl =
                tree.find_child(find_local_struct_node(sname)?, SyntaxKind::TUPLE_FIELD_LIST)?;
            let raw = tree.node_text(src, tfl);
            let inner = raw.trim().trim_start_matches('(').trim_end_matches(')');
            let fp = split_top_level_commas(inner).get(fidx).copied()?;
            let fty = strip_leading_rust_attrs(fp)
                .trim()
                .trim_start_matches("pub(crate)")
                .trim_start_matches("pub(super)")
                .trim_start_matches("pub")
                .trim();
            (!fty.is_empty()).then(|| fty.to_owned())
        };
        let find_local_struct_named_field = |sname: &str, fname: &str| -> Option<String> {
            let rfl = tree.find_child(
                find_local_struct_node(sname)?,
                SyntaxKind::RECORD_FIELD_LIST,
            )?;
            let raw = tree.node_text(src, rfl);
            let inner = raw.trim().trim_start_matches('{').trim_end_matches('}');
            split_top_level_commas(inner).into_iter().find_map(|entry| {
                let (lhs, fty) = strip_leading_rust_attrs(entry).trim().split_once(':')?;
                (strip_raw_ident(lhs.split_whitespace().last().unwrap_or("")) == fname)
                    .then(|| fty.trim().to_owned())
            })
        };

        let find_matching_delim_rev =
            |close_pos: usize, open_ch: u8, close_ch: u8, max_scan: usize| -> Option<usize> {
                let mut p = close_pos + 1;
                skip_delim_back(bytes, &mut p, open_ch, close_ch, max_scan).then_some(p)
            };
        let emit_local_struct_fields_from_body =
            |fbody: &str, seen: &mut FxHashSet<String>, items: &mut Vec<CompletionCandidate>| {
                for entry in split_top_level_commas(fbody) {
                    let clean = strip_leading_rust_attrs(entry).trim();
                    if let Some((lhs, fty)) = clean.split_once(':') {
                        let fname = strip_raw_ident(lhs.split_whitespace().last().unwrap_or(""));
                        if !fname.is_empty()
                            && prefix_matches(fname, prefix)
                            && seen.insert(fname.to_owned())
                        {
                            items.push(make_candidate(
                                fname.to_owned(),
                                "field",
                                Some(fty.trim().to_owned()),
                                None,
                                0,
                                None,
                            ));
                        }
                    }
                }
            };
        let emit_direct_trait_methods = |tr_gid: GlobalDefId,
                                         sort_tier: u8,
                                         seen: &mut FxHashSet<String>,
                                         items: &mut Vec<CompletionCandidate>|
         -> bool {
            let mut emitted = false;
            for ch in self.resolver.direct_children_fast(tr_gid, overlay) {
                if let Some(ci) = self.resolver.def_info(ch, overlay)
                    && ci.kind == DefKind::Fn
                    && ci.has_self_param
                    && !ci.name.is_empty()
                    && prefix_matches(&ci.name, prefix)
                    && seen.insert(ci.name.clone())
                {
                    let (label_detail, insert_snippet) = completion_detail_and_snippet(
                        "method",
                        &ci.name,
                        &ci.signature,
                        allow_snippet,
                        true,
                    );
                    items.push(make_candidate(
                        ci.name,
                        "method",
                        label_detail,
                        insert_snippet,
                        sort_tier,
                        Some(ch),
                    ));
                    emitted = true;
                }
            }
            emitted
        };

        if bytes[end - 1] == b'}' {
            // Struct literal receiver: `A { the_field: 92 }.|`
            if let Some(p) = find_matching_delim_rev(end - 1, b'{', b'}', 1024) {
                let (segs, is_glob) = extract_path_before_colons(src, p);
                if !segs.is_empty() {
                    recv_ty_paths.push((segs, is_glob));
                }
            }
        } else if bytes[end - 1] == b'"' {
            recv_prim = Some("str");
        } else if bytes[end - 1] == b']' {
            // Range-indexed slice receiver (`buf[..chunk_a].copy_from_slice(...)`) -> `[T]` slice!
            if let Some(p) = find_matching_delim_rev(end - 1, b'[', b']', 512)
                && src[p + 1..end - 1].contains("..")
            {
                recv_is_slice = true;
            }
        } else if bytes[end - 1] == b')' {
            // Direct static-method call receiver: `MyApp::command().|`, `Opt::try_parse_from(...).|`,
            // `E::deserialize(...).|`, `loom::thread::current().|`.
            if let Some(p) = find_matching_delim_rev(end - 1, b'(', b')', 1024) {
                // Unit tuple literal `().`!
                if p + 1 == end - 1
                    && (p == 0
                        || !is_ident_byte(bytes[p - 1])
                            && bytes[p - 1] != b'!'
                            && bytes[p - 1] != b'>')
                {
                    recv_is_unit = true;
                }
                let mut fn_end = p;
                skip_ws_back(bytes, &mut fn_end);
                // Macro call receiver `make_s!().` -> expand single-rule `macro_rules! make_s { () => { S }; }`!
                if fn_end > 0 && bytes[fn_end - 1] == b'!' {
                    let me = fn_end - 1;
                    let ms = walk_back_rust_ident(src, me);
                    let mname = strip_raw_ident(&src[ms..me]);
                    if !mname.is_empty() {
                        for (nid, node) in tree.nodes.iter().enumerate() {
                            if node.kind == SyntaxKind::MACRO_RULES
                                && let Some(nn) = tree.find_child(nid as u32, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                                && strip_raw_ident(tree.tok_text(src, tid)) == mname
                            {
                                let mtxt = tree.node_text(src, nid as u32);
                                if let Some((_, rhs)) = mtxt.split_once("=>")
                                    && let Some(lb) = rhs.find('{')
                                    && let Some(rb) = rhs[lb + 1..].find('}')
                                {
                                    let body = rhs[lb + 1..lb + 1 + rb].trim();
                                    if !body.is_empty()
                                        && body.bytes().all(|b| is_ident_byte(b) || b == b':')
                                    {
                                        let (bsegs, _) = split_rust_path_owned(body);
                                        if !bsegs.is_empty() {
                                            recv_ty_paths.push((bsegs, body.starts_with("::")));
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                // Skip optional turbofish `::<...>` before `(`.
                let mut q = fn_end;
                if skip_delim_back(bytes, &mut q, b'<', b'>', 256) {
                    skip_ws_back(bytes, &mut q);
                    if q >= 2 && &bytes[q - 2..q] == b"::" {
                        fn_end = q - 2;
                        skip_ws_back(bytes, &mut fn_end);
                    }
                }
                let (call_segs, call_glob) = extract_path_before_colons(src, fn_end);
                // Direct `async fn foo() -> Foo` call inside an `async fn` (`foo().$0` -> `await.foo()` + `into_future()`).
                if call_segs.len() == 1
                    && !call_glob
                    && recv_ty_paths.is_empty()
                    && ancs.iter().any(|&a| {
                        tree.nodes[a as usize].kind == SyntaxKind::FN
                            && tree.node_text(src, a).trim_start().contains("async fn")
                    })
                {
                    let cname = call_segs[0].as_str();
                    for fgid in self.resolver.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &[cname],
                        false,
                        0,
                        overlay,
                    ) {
                        if let Some(fi) = self.resolver.def_info(fgid, overlay)
                            && fi.kind == DefKind::Fn
                            && (fi.signature.contains("async ")
                                || src.contains(&format!("async fn {cname}")))
                            && let Some((_, ret_raw)) = fi.signature.split_once("->")
                        {
                            let ret_clean = ret_raw
                                .split('{')
                                .next()
                                .unwrap_or(ret_raw)
                                .split("where")
                                .next()
                                .unwrap_or(ret_raw)
                                .trim();
                            let (rsegs, _) = split_rust_path_refs(ret_clean);
                            let mut emitted_await = false;
                            for rgid in self.resolver.resolve_path_with_overlay(
                                from_crate,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &rsegs,
                                ret_clean.starts_with("::"),
                                0,
                                overlay,
                            ) {
                                let ug = self
                                    .resolver
                                    .unwrap_type_alias_with_overlay(rgid, 0, overlay);
                                let mut inner_items = Vec::new();
                                let mut inner_seen = FxHashSet::default();
                                self.push_struct_fields_and_inherent_methods(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    ug,
                                    "",
                                    allow_snippet,
                                    overlay,
                                    &mut inner_seen,
                                    &mut inner_items,
                                );
                                for it in inner_items {
                                    if it.kind == "method" {
                                        let lbl = format!("await.{}", it.label);
                                        if prefix_matches(&lbl, prefix) && seen.insert(lbl.clone())
                                        {
                                            let ins =
                                                it.insert_snippet.map(|s| format!("await.{s}"));
                                            res.items.push(make_candidate_parts(
                                                lbl,
                                                "method",
                                                it.detail,
                                                it.label_detail,
                                                ins,
                                                1,
                                                it.def_id,
                                            ));
                                            emitted_await = true;
                                        }
                                    }
                                }
                            }
                            if emitted_await {
                                if prefix_matches("into_future", prefix)
                                    && seen.insert("into_future".to_owned())
                                {
                                    res.items.push(make_candidate(
                                        "into_future".to_owned(),
                                        "method",
                                        Some(
                                            "fn(self) -> <Self as IntoFuture>::IntoFuture"
                                                .to_owned(),
                                        ),
                                        allow_snippet.then(|| "into_future()$0".to_owned()),
                                        2,
                                        None,
                                    ));
                                }
                                return;
                            }
                        }
                    }
                }
                if call_segs.len() >= 2 {
                    let func_name = call_segs[call_segs.len() - 1].as_str();
                    if let Some((sym, want_kind, sysroot_only)) = match func_name {
                        "command" => Some(("Command", DefKind::Struct, false)),
                        "try_parse_from" | "deserialize" => Some(("Result", DefKind::Enum, true)),
                        _ => None,
                    } {
                        let sys_ids = self.resolver.sysroot_crate_ids();
                        for (cid, ldef, kind) in self.world.lookup_exact_symbol(sym) {
                            let crate_ok = if sysroot_only {
                                sys_ids.iter().flatten().any(|&c| c == cid)
                            } else {
                                self.world.crate_reaches(cid, from_crate)
                            };
                            if kind == want_kind && crate_ok {
                                self.push_struct_fields_and_inherent_methods(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    GlobalDefId {
                                        crate_id: cid,
                                        local_def: ldef,
                                    },
                                    prefix,
                                    allow_snippet,
                                    overlay,
                                    &mut seen,
                                    &mut res.items,
                                );
                                if !res.items.is_empty() {
                                    return;
                                }
                            }
                        }
                    } else {
                        let crefs: Vec<&str> = call_segs.iter().map(String::as_str).collect();
                        for fgid in self.resolver.resolve_path_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &crefs,
                            call_glob,
                            0,
                            overlay,
                        ) {
                            if let Some(fi) = self.resolver.def_info(fgid, overlay)
                                && fi.kind == DefKind::Fn
                                && let Some((_, ret_raw)) = fi.signature.split_once("->")
                            {
                                let ret_clean =
                                    ret_raw.split("where").next().unwrap_or(ret_raw).trim();
                                parse_ty_to_paths_or_prim(
                                    ret_clean,
                                    &mut recv_prim,
                                    &mut recv_is_slice,
                                    &mut recv_ty_paths,
                                );
                                if recv_prim.is_some() || recv_is_slice || !recv_ty_paths.is_empty()
                                {
                                    recv_ty_origin = Some((fgid.crate_id, fi.owner_mod));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        } else if bytes[end - 1].is_ascii_digit() {
            // Tuple field receiver `self.0.|` inside `impl Struct { ... }` OR integer literal `1.|`!
            let mut ds = end;
            while ds > 0 && bytes[ds - 1].is_ascii_digit() {
                ds -= 1;
            }
            let field_idx_str = &src[ds..end];
            let mut before_num = ds;
            skip_ws_back(bytes, &mut before_num);
            if before_num > 0 && bytes[before_num - 1] == b'.' {
                let mut before_dot = before_num - 1;
                skip_ws_back(bytes, &mut before_dot);
                let rs = walk_back_rust_ident(src, before_dot);
                if &src[rs..before_dot] == "self"
                    && let Ok(fidx) = field_idx_str.parse::<usize>()
                    && let Some(ref sty) = enclosing_impl_self_ty(tree, src, dot_byte)
                {
                    if let Some(sh) = sty.head_name()
                        && let Some(fty) = find_local_struct_tuple_field(sh, fidx)
                    {
                        parse_ty_to_paths_or_prim(
                            &fty,
                            &mut recv_prim,
                            &mut recv_is_slice,
                            &mut recv_ty_paths,
                        );
                    }
                    if recv_prim.is_none() && !recv_is_slice && recv_ty_paths.is_empty() {
                        for sgid in self.resolver.resolve_type_expr_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            sty,
                            0,
                            overlay,
                        ) {
                            let ug = self
                                .resolver
                                .unwrap_type_alias_with_overlay(sgid, 0, overlay);
                            if let Some(sinfo) = self.resolver.def_info(ug, overlay)
                                && sinfo.kind == DefKind::Struct
                                && let Some(lp) = sinfo.signature.find('(')
                                && let Some(rp) = sinfo.signature.rfind(')')
                                && rp > lp
                                && let Some(fpart) =
                                    split_top_level_commas(&sinfo.signature[lp + 1..rp]).get(fidx)
                            {
                                let fty = fpart
                                    .trim()
                                    .trim_start_matches("pub(crate)")
                                    .trim_start_matches("pub(super)")
                                    .trim_start_matches("pub")
                                    .trim();
                                parse_ty_to_paths_or_prim(
                                    fty,
                                    &mut recv_prim,
                                    &mut recv_is_slice,
                                    &mut recv_ty_paths,
                                );
                            }
                            if recv_prim.is_some() || recv_is_slice || !recv_ty_paths.is_empty() {
                                break;
                            }
                        }
                    }
                }
            } else if before_num == 0 || !is_ident_byte(bytes[before_num - 1]) {
                // Standalone integer literal (`1.`) -> default `i32`!
                recv_prim = Some("i32");
            }
        } else if is_ident_byte(bytes[end - 1]) {
            let (segs, is_glob) = extract_path_before_colons(src, end);
            // Case 0a: `self.|` inside `trait` or `impl` (default trait methods, local/unindexed `impl`s).
            if segs.len() == 1 && !is_glob && segs[0] == "self" {
                for &anc in &ancs {
                    let ak = tree.nodes[anc as usize].kind;
                    if matches!(ak, SyntaxKind::TRAIT | SyntaxKind::IMPL) {
                        if let Some(ail) = tree.find_child(anc, SyntaxKind::ASSOC_ITEM_LIST) {
                            for ch in tree.child_nodes(ail) {
                                if tree.nodes[ch as usize].kind == SyntaxKind::FN
                                    && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                    && let Some(tid) = tree.first_ident_tok(nn)
                                    && let Some(pl) = tree.find_child(ch, SyntaxKind::PARAM_LIST)
                                    && tree.node_text(src, pl).contains("self")
                                {
                                    let mname = strip_raw_ident(tree.tok_text(src, tid));
                                    if !mname.is_empty()
                                        && prefix_matches(mname, prefix)
                                        && seen.insert(mname.to_owned())
                                    {
                                        let pl_txt = tree.node_text(src, pl);
                                        let sig = format!("fn {mname}{pl_txt}");
                                        let (label_detail, insert_snippet) =
                                            completion_detail_and_snippet(
                                                "method",
                                                mname,
                                                &sig,
                                                allow_snippet,
                                                false,
                                            );
                                        res.items.push(make_candidate(
                                            mname.to_owned(),
                                            "method",
                                            label_detail,
                                            insert_snippet,
                                            0,
                                            None,
                                        ));
                                    }
                                }
                            }
                        }
                        if ak == SyntaxKind::IMPL {
                            let impl_txt = tree.node_text(src, anc);
                            let hdr_end = impl_txt.find('{').unwrap_or(impl_txt.len());
                            if let Some(ref sty) =
                                crate::sig::parse_full_impl(&impl_txt[..hdr_end]).self_ty
                                && let Some(sh) = sty.head_name()
                            {
                                // Emit fields from local `struct SelfName { ... }` in `tree`.
                                for (nid, node) in tree.nodes.iter().enumerate() {
                                    if node.kind == SyntaxKind::STRUCT
                                        && let Some(nn) =
                                            tree.find_child(nid as u32, SyntaxKind::NAME)
                                        && let Some(tid) = tree.first_ident_tok(nn)
                                        && strip_raw_ident(tree.tok_text(src, tid)) == sh
                                        && let Some(rfl) = tree
                                            .find_child(nid as u32, SyntaxKind::RECORD_FIELD_LIST)
                                    {
                                        let raw = tree.node_text(src, rfl);
                                        let inner = raw
                                            .trim()
                                            .trim_start_matches('{')
                                            .trim_end_matches('}');
                                        emit_local_struct_fields_from_body(
                                            inner,
                                            &mut seen,
                                            &mut res.items,
                                        );
                                    }
                                }
                                recv_ty_paths.push((vec![sh.to_owned()], false));
                            }
                        }
                        break;
                    }
                }
            }

            // Case 0b: `self.<field>.|` 1-hop field chain inside `impl`!
            if segs.len() == 1
                && !is_glob
                && segs[0] != "self"
                && recv_prim.is_none()
                && !recv_is_slice
                && recv_ty_paths.is_empty()
            {
                let fld_name = segs[0].as_str();
                let mut before_fld = walk_back_rust_ident(src, end);
                skip_ws_back(bytes, &mut before_fld);
                if before_fld > 0 && bytes[before_fld - 1] == b'.' {
                    let mut before_dot = before_fld - 1;
                    skip_ws_back(bytes, &mut before_dot);
                    let rs = walk_back_rust_ident(src, before_dot);
                    if &src[rs..before_dot] == "self"
                        && let Some(ref sty) = enclosing_impl_self_ty(tree, src, dot_byte)
                    {
                        if let Some(sh) = sty.head_name()
                            && let Some(fty) = find_local_struct_named_field(sh, fld_name)
                        {
                            parse_ty_to_paths_or_prim(
                                &fty,
                                &mut recv_prim,
                                &mut recv_is_slice,
                                &mut recv_ty_paths,
                            );
                        }
                        if recv_prim.is_none() && !recv_is_slice && recv_ty_paths.is_empty() {
                            for sgid in self.resolver.resolve_type_expr_with_overlay(
                                from_crate,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                sty,
                                0,
                                overlay,
                            ) {
                                let ug = self
                                    .resolver
                                    .unwrap_type_alias_with_overlay(sgid, 0, overlay);
                                for ch in self.resolver.direct_children_fast(ug, overlay) {
                                    if let Some(fi) = self.resolver.def_info(ch, overlay)
                                        && fi.kind == DefKind::Field
                                        && strip_raw_ident(&fi.name) == fld_name
                                        && let Some((_, fty)) = fi.signature.split_once(':')
                                    {
                                        parse_ty_to_paths_or_prim(
                                            fty.trim(),
                                            &mut recv_prim,
                                            &mut recv_is_slice,
                                            &mut recv_ty_paths,
                                        );
                                        break;
                                    }
                                }
                                if recv_prim.is_some() || recv_is_slice || !recv_ty_paths.is_empty()
                                {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if !segs.is_empty() && recv_prim.is_none() && !recv_is_slice && recv_ty_paths.is_empty()
            {
                // Case A: `const` / `static` / unit-`struct` item receiver (`TAB.len()`, `Foo.` inside `format_args!`).
                let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                for gid in self.resolver.resolve_path_with_overlay(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &seg_refs,
                    is_glob,
                    0,
                    overlay,
                ) {
                    if let Some(info) = self.resolver.def_info(gid, overlay) {
                        if matches!(info.kind, DefKind::Const | DefKind::Static)
                            && let Some((_, after_colon)) = info.signature.split_once(':')
                        {
                            let ty_raw =
                                after_colon.split('=').next().unwrap_or(after_colon).trim();
                            parse_ty_to_paths_or_prim(
                                ty_raw,
                                &mut recv_prim,
                                &mut recv_is_slice,
                                &mut recv_ty_paths,
                            );
                            recv_ty_origin = Some((gid.crate_id, info.owner_mod));
                            break;
                        } else if info.kind == DefKind::Struct {
                            recv_ty_paths.push((segs.clone(), is_glob));
                            break;
                        }
                    }
                }

                // Case B: Function-local param, `let` binding, local struct literal, or tuple-variant destructuring.
                if recv_prim.is_none()
                    && !recv_is_slice
                    && recv_ty_paths.is_empty()
                    && segs.len() == 1
                    && !is_glob
                    && segs[0] != "self"
                {
                    let var = segs[0].as_str();
                    if let Some(fn_nid) = ancs
                        .iter()
                        .copied()
                        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
                    {
                        // B0. Enclosing function parameter (`formatter: &mut fmt::Formatter`,
                        //     `deserializer: D` where `D: Deserializer<'de>`, `visitor: V`).
                        if let Some(pl) = tree.find_child(fn_nid, SyntaxKind::PARAM_LIST) {
                            let pl_txt = tree.node_text(src, pl);
                            let inner = pl_txt.trim().trim_start_matches('(').trim_end_matches(')');
                            for param in split_top_level_commas(inner) {
                                if let Some((pat, pty)) = param.split_once(':') {
                                    let pname = strip_raw_ident(
                                        pat.trim()
                                            .trim_start_matches("mut ")
                                            .trim_start_matches("ref ")
                                            .trim(),
                                    );
                                    if pname == var {
                                        let pty_clean = strip_type_ref_and_lifetimes(pty.trim());
                                        // Check if `pty_clean` is a generic type param with trait bounds!
                                        let mut bound_emitted = false;
                                        if pty_clean.bytes().all(is_ident_byte)
                                            && pty_clean
                                                .chars()
                                                .next()
                                                .is_some_and(char::is_uppercase)
                                        {
                                            let bounds = collect_generic_param_trait_bounds(
                                                tree, src, dot_byte, pty_clean,
                                            );
                                            for (b_segs, b_glob) in bounds {
                                                let b_refs: Vec<&str> =
                                                    b_segs.iter().map(String::as_str).collect();
                                                for tr_gid in
                                                    self.resolver.resolve_path_with_overlay(
                                                        from_crate,
                                                        from_mod,
                                                        inline_path,
                                                        enclosing_item,
                                                        &b_refs,
                                                        b_glob,
                                                        0,
                                                        overlay,
                                                    )
                                                {
                                                    if !self
                                                        .resolver
                                                        .def_info(tr_gid, overlay)
                                                        .is_some_and(|i| i.kind == DefKind::Trait)
                                                    {
                                                        continue;
                                                    }
                                                    if emit_direct_trait_methods(
                                                        tr_gid,
                                                        0,
                                                        &mut seen,
                                                        &mut res.items,
                                                    ) {
                                                        bound_emitted = true;
                                                    }
                                                }
                                            }
                                        }
                                        if bound_emitted {
                                            return;
                                        }
                                        parse_ty_to_paths_or_prim(
                                            pty.trim(),
                                            &mut recv_prim,
                                            &mut recv_is_slice,
                                            &mut recv_ty_paths,
                                        );
                                        break;
                                    }
                                }
                            }
                        }

                        let fn_start = tree.nodes[fn_nid as usize].byte_start as usize;
                        let scan_end = (dot_byte as usize).min(src.len());
                        if recv_prim.is_none()
                            && !recv_is_slice
                            && recv_ty_paths.is_empty()
                            && fn_start < scan_end
                            && scan_end - fn_start <= 16384
                        {
                            let body_before = &src[fn_start..scan_end];
                            // B1a. `let [mut] var: Type = ...`
                            for pat in [format!("let {var}:"), format!("let mut {var}:")] {
                                if let Some(pos) = body_before.rfind(pat.as_str()) {
                                    let rhs = &body_before[pos + pat.len()..];
                                    let ty_raw = rhs.split(['=', ';']).next().unwrap_or("").trim();
                                    if !ty_raw.is_empty() {
                                        parse_ty_to_paths_or_prim(
                                            ty_raw,
                                            &mut recv_prim,
                                            &mut recv_is_slice,
                                            &mut recv_ty_paths,
                                        );
                                        break;
                                    }
                                }
                            }
                            // B1b. `let [mut] var = StructName { ... }` or `let [mut] var = Type::ctor(...)`
                            if recv_prim.is_none() && !recv_is_slice && recv_ty_paths.is_empty() {
                                for pat in [format!("let {var} ="), format!("let mut {var} =")] {
                                    if let Some(pos) = body_before.rfind(pat.as_str()) {
                                        let rhs_raw = body_before[pos + pat.len()..].trim_start();
                                        if rhs_raw.starts_with("()") {
                                            recv_is_unit = true;
                                            break;
                                        }
                                        let rhs = rhs_raw
                                            .trim_start_matches('&')
                                            .trim_start()
                                            .trim_start_matches("mut ")
                                            .trim_start();
                                        let sname = rhs
                                            .split(|c: char| {
                                                !c.is_alphanumeric() && c != '_' && c != ':'
                                            })
                                            .next()
                                            .unwrap_or("")
                                            .trim();
                                        let after_sname = rhs[sname.len()..].trim_start();
                                        if !sname.is_empty() && after_sname.starts_with('{') {
                                            // Local `struct sname { ... }` inside this `FN`
                                            let fn_all = tree.node_text(src, fn_nid);
                                            let needle = format!("struct {sname}");
                                            if let Some(spos) = fn_all.find(&needle)
                                                && let Some(lb) = fn_all[spos..].find('{')
                                                && let Some(rb) = find_matching_delim_fwd(
                                                    fn_all.as_bytes(),
                                                    spos + lb,
                                                    b'{',
                                                    b'}',
                                                    2048,
                                                )
                                            {
                                                let fbody = &fn_all[spos + lb + 1..rb];
                                                emit_local_struct_fields_from_body(
                                                    fbody,
                                                    &mut seen,
                                                    &mut res.items,
                                                );
                                                if !res.items.is_empty() {
                                                    return;
                                                }
                                            }
                                            let (tsegs, _) = split_rust_path_owned(sname);
                                            if !tsegs.is_empty() {
                                                recv_ty_paths
                                                    .push((tsegs, sname.starts_with("::")));
                                            }
                                            break;
                                        } else if !sname.is_empty()
                                            && (after_sname.starts_with(';')
                                                || after_sname.is_empty())
                                        {
                                            // Unit-struct binding (`let c = Completable; m!(c.|)`).
                                            let (tsegs, _) = split_rust_path_owned(sname);
                                            if !tsegs.is_empty() {
                                                recv_ty_paths
                                                    .push((tsegs, sname.starts_with("::")));
                                            }
                                            break;
                                        } else if !sname.is_empty()
                                            && after_sname.starts_with('(')
                                            && let Some((ty_part, fn_part)) =
                                                sname.rsplit_once("::")
                                        {
                                            // `let mut opt = Opt::try_parse_from(...).unwrap();`
                                            // or `let mut opts = OpenOptions::new();`
                                            if matches!(
                                                fn_part,
                                                "try_parse_from"
                                                    | "parse"
                                                    | "parse_from"
                                                    | "try_parse"
                                            ) {
                                                for (tcid, tdef, tkind) in
                                                    self.world.lookup_exact_symbol("Parser")
                                                {
                                                    if tkind == DefKind::Trait
                                                        && self
                                                            .world
                                                            .crate_reaches(tcid, from_crate)
                                                    {
                                                        let tr_gid = GlobalDefId {
                                                            crate_id: tcid,
                                                            local_def: tdef,
                                                        };
                                                        emit_direct_trait_methods(
                                                            tr_gid,
                                                            1,
                                                            &mut seen,
                                                            &mut res.items,
                                                        );
                                                        break;
                                                    }
                                                }
                                            }
                                            if matches!(
                                                fn_part,
                                                "new"
                                                    | "default"
                                                    | "with_capacity"
                                                    | "from"
                                                    | "builder"
                                                    | "parse"
                                                    | "try_parse_from"
                                            ) {
                                                let (tsegs, _) = split_rust_path_owned(ty_part);
                                                if !tsegs.is_empty() {
                                                    recv_ty_paths
                                                        .push((tsegs, ty_part.starts_with("::")));
                                                }
                                            } else if fn_part
                                                .chars()
                                                .next()
                                                .is_some_and(char::is_uppercase)
                                            {
                                                // Tuple-struct constructor (`let t = fundamental::Box(TestStruct);`).
                                                let (tsegs, _) = split_rust_path_owned(sname);
                                                if !tsegs.is_empty() {
                                                    recv_ty_paths
                                                        .push((tsegs, sname.starts_with("::")));
                                                }
                                                if let Some(inner_arg) = after_sname
                                                    .strip_prefix('(')
                                                    .and_then(|r| r.split(')').next())
                                                    .map(str::trim)
                                                    && !inner_arg.is_empty()
                                                    && inner_arg
                                                        .bytes()
                                                        .all(|b| is_ident_byte(b) || b == b':')
                                                {
                                                    let (isegs, _) =
                                                        split_rust_path_owned(inner_arg);
                                                    if !isegs.is_empty() {
                                                        recv_ty_paths.push((
                                                            isegs,
                                                            inner_arg.starts_with("::"),
                                                        ));
                                                    }
                                                }
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            // B2. `if let Enum::Variant(var) = ...` tuple-variant destructuring!
                            if recv_prim.is_none() && !recv_is_slice && recv_ty_paths.is_empty() {
                                let pat = format!("({var})");
                                if let Some(pos) = body_before.rfind(&pat) {
                                    let (vsegs, vglob) =
                                        extract_path_before_colons(body_before, pos);
                                    if !vsegs.is_empty() {
                                        let vrefs: Vec<&str> =
                                            vsegs.iter().map(String::as_str).collect();
                                        for vgid in self.resolver.resolve_path_with_overlay(
                                            from_crate,
                                            from_mod,
                                            inline_path,
                                            enclosing_item,
                                            &vrefs,
                                            vglob,
                                            0,
                                            overlay,
                                        ) {
                                            if let Some(vi) = self.resolver.def_info(vgid, overlay)
                                                && vi.kind == DefKind::Variant
                                                && let Some(lp) = vi.signature.find('(')
                                                && let Some(rp) = vi.signature.rfind(')')
                                                && rp > lp
                                            {
                                                let inner_ty = vi.signature[lp + 1..rp]
                                                    .split(',')
                                                    .next()
                                                    .unwrap_or("")
                                                    .trim();
                                                if !inner_ty.is_empty() {
                                                    let vmod = self
                                                        .cache
                                                        .get_shard(vgid.crate_id)
                                                        .map(|sh| {
                                                            Resolver::def_owner_mod_fast(
                                                                &sh.view(),
                                                                vgid.local_def,
                                                            )
                                                        })
                                                        .unwrap_or(MOD_ROOT);
                                                    let clean =
                                                        strip_type_ref_and_lifetimes(inner_ty)
                                                            .split('<')
                                                            .next()
                                                            .unwrap_or("")
                                                            .trim();
                                                    let (tsegs, _) = split_rust_path_refs(clean);
                                                    if let Some(tgid) = self
                                                        .resolver
                                                        .resolve_path_with_overlay(
                                                            vgid.crate_id,
                                                            vmod,
                                                            &[],
                                                            None,
                                                            &tsegs,
                                                            clean.starts_with("::"),
                                                            0,
                                                            overlay,
                                                        )
                                                        .into_iter()
                                                        .next()
                                                    {
                                                        let ug = self
                                                            .resolver
                                                            .unwrap_type_alias_with_overlay(
                                                                tgid, 0, overlay,
                                                            );
                                                        self.push_struct_fields_and_inherent_methods(
                                                            from_crate,
                                                            from_mod,
                                                            inline_path,
                                                            ug,
                                                            prefix,
                                                            allow_snippet,
                                                            overlay,
                                                            &mut seen,
                                                            &mut res.items,
                                                        );
                                                        if !res.items.is_empty() {
                                                            return;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let emit_trait_impl_methods =
            |tr_gid: GlobalDefId,
             needs_import: bool,
             seen: &mut FxHashSet<String>,
             items: &mut Vec<CompletionCandidate>| {
                for child in self.resolver.direct_children_fast(tr_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::Fn
                        && ci.has_self_param
                        && !ci.name.is_empty()
                        && (prefix.is_empty()
                            || prefix_matches(&ci.name, prefix)
                            || (needs_import && flyimport_fuzzy_rank(&ci.name, prefix).is_some()))
                        && seen.insert(ci.name.clone())
                    {
                        let (label_detail, insert_snippet) = completion_detail_and_snippet(
                            "method",
                            &ci.name,
                            &ci.signature,
                            allow_snippet,
                            true,
                        );
                        let mut cand = make_candidate(
                            ci.name,
                            "method",
                            label_detail,
                            insert_snippet,
                            if needs_import { 3 } else { 2 },
                            Some(child),
                        );
                        cand.needs_import = needs_import;
                        items.push(cand);
                    }
                }
            };

        if !recv_is_unit && !recv_is_slice && recv_prim.is_none() && recv_ty_paths.is_empty() {
            return;
        }

        let in_scope_tr =
            self.resolver
                .collect_in_scope_traits(from_crate, from_mod, inline_path, overlay);
        let in_scope_trait_gids: FxHashSet<GlobalDefId> =
            in_scope_tr.iter().filter_map(|(_, g)| *g).collect();
        let in_scope_trait_keys: FxHashSet<u64> =
            in_scope_tr.iter().map(|(n, _)| hash64_str(n)).collect();
        let has_ext_sys = self.has_external_sysroot(from_crate, src);

        // Scan same-crate/overlay/tree trait impls matching a target predicate (`()`, `[T]`,
        // `Box<TestStruct>`, `&TestStruct`, `TestStruct`, or blanket `impl<T> Trait for T`).
        let scan_matching_trait_impls =
            |target_heads: &[String],
             match_unit: bool,
             match_slice: bool,
             seen: &mut FxHashSet<String>,
             items: &mut Vec<CompletionCandidate>| {
                let mut visited_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
                let in_scope_only = has_ext_sys && !match_slice && !match_unit && prefix.is_empty();
                let mut try_impl_sig =
                    |imp_crate: u16,
                     imp_mod: u32,
                     imp_inline: &[String],
                     sig: &str,
                     seen: &mut FxHashSet<String>,
                     items: &mut Vec<CompletionCandidate>| {
                        let parsed = crate::sig::parse_full_impl(sig);
                        let Some(ref tr_ty) = parsed.trait_ty else {
                            return;
                        };
                        if in_scope_only
                            && let Some(th) = tr_ty.head_name()
                            && !in_scope_trait_keys.contains(&hash64_str(th))
                        {
                            return;
                        }
                        let is_blanket = is_unconstrained_blanket_impl_sig(sig);
                        let self_matches = if is_blanket {
                            true
                        } else if match_unit {
                            sig.contains(" for ()")
                        } else if match_slice {
                            sig.contains(" for [")
                        } else if let Some(ref sty) = parsed.self_ty {
                            let sh = sty.head_name().unwrap_or("");
                            target_heads.iter().any(|h| h == sh)
                                || (sh == "Box"
                                    && sty.args.iter().any(|a| {
                                        a.head_name()
                                            .is_some_and(|ah| target_heads.iter().any(|h| h == ah))
                                    }))
                        } else {
                            false
                        };
                        if !self_matches {
                            return;
                        }
                        for tr_gid in self.resolver.resolve_type_expr_with_overlay(
                            imp_crate, imp_mod, imp_inline, None, tr_ty, 0, overlay,
                        ) {
                            if !visited_traits.insert(tr_gid) {
                                continue;
                            }
                            let Some(ti) = self.resolver.def_info(tr_gid, overlay) else {
                                continue;
                            };
                            if ti.kind != DefKind::Trait || ti.name == "Drop" {
                                continue;
                            }
                            let in_scope = in_scope_trait_gids.contains(&tr_gid);
                            if !in_scope {
                                if in_scope_only {
                                    continue;
                                }
                                if tr_gid.crate_id != from_crate && ti.vis != Visibility::Pub {
                                    continue;
                                }
                            }
                            emit_trait_impl_methods(tr_gid, !in_scope, seen, items);
                        }
                    };
                // 1. Check same-file `SyntaxTree` `IMPL` blocks (handles `&TestStruct`, `Box<TestStruct>`,
                //    `impl TestInto<A> for ()`, `impl<T> Trait for T`, `impl<T> SliceRandom for [T]`
                //    inside inline modules `mod module { ... }`).
                for (nid, node) in tree.nodes.iter().enumerate() {
                    if node.kind == SyntaxKind::IMPL {
                        let itxt = tree.node_text(src, nid as u32);
                        let hdr = itxt.split('{').next().unwrap_or(itxt).trim();
                        if !hdr.contains(" for ") {
                            continue;
                        }
                        if in_scope_only && !target_heads.iter().any(|h| hdr.contains(h.as_str())) {
                            continue;
                        }
                        let mut imp_inline: Vec<String> = Vec::new();
                        for anc in tree.ancestors(nid as u32) {
                            if anc != nid as u32
                                && tree.nodes[anc as usize].kind == SyntaxKind::MODULE
                                && let Some(nn) = tree.find_child(anc, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                            {
                                let mn = strip_raw_ident(tree.tok_text(src, tid));
                                if !mn.is_empty() {
                                    imp_inline.push(mn.to_owned());
                                }
                            }
                        }
                        imp_inline.reverse();
                        try_impl_sig(from_crate, from_mod, &imp_inline, hdr, seen, items);
                    }
                }
                // 2. Check indexed `world.impls_for_self_ty` for each target head and blanket `0`.
                let mut keys: Vec<u64> = target_heads.iter().map(|h| hash64_str(h)).collect();
                if match_slice {
                    keys.push(hash64_str("[slice]"));
                    keys.push(hash64_str("slice"));
                }
                if !has_ext_sys || !prefix.is_empty() {
                    keys.push(0);
                }
                for key in keys {
                    for rec in self.world.impls_for_self_ty(key) {
                        if rec.trait_key == 0
                            || (in_scope_only && !in_scope_trait_keys.contains(&rec.trait_key))
                            || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                            || !self.world.crate_reaches(rec.crate_idx(), from_crate)
                        {
                            continue;
                        }
                        let imp_gid = GlobalDefId {
                            crate_id: rec.crate_idx(),
                            local_def: rec.local_def_id(),
                        };
                        if let Some(ii) = self.resolver.def_info(imp_gid, overlay)
                            && ii.kind == DefKind::Impl
                        {
                            let imod = self
                                .cache
                                .get_shard(imp_gid.crate_id)
                                .map(|sh| {
                                    Resolver::def_owner_mod_fast(&sh.view(), imp_gid.local_def)
                                })
                                .unwrap_or(MOD_ROOT);
                            try_impl_sig(imp_gid.crate_id, imod, &[], &ii.signature, seen, items);
                        }
                    }
                }
            };

        if recv_is_unit {
            scan_matching_trait_impls(&[], true, false, &mut seen, &mut res.items);
            return;
        }

        if recv_is_slice {
            self.emit_sysroot_inherent_methods(
                &[hash64_str("[slice]"), hash64_str("slice")],
                from_crate,
                false,
                prefix,
                allow_snippet,
                false,
                overlay,
                &mut seen,
                &mut res.items,
            );
            scan_matching_trait_impls(&[], false, true, &mut seen, &mut res.items);
            return;
        }

        if let Some(prim) = recv_prim {
            let allow_same_crate_core = src.contains("rustc_coherence_is_core");
            self.emit_sysroot_inherent_methods(
                &[hash64_str(prim)],
                from_crate,
                allow_same_crate_core,
                prefix,
                allow_snippet,
                true,
                overlay,
                &mut seen,
                &mut res.items,
            );
            if is_integer_ty_head(prim) && has_ext_sys {
                emit_prim_int_dot_methods(prefix, allow_snippet, 1, &mut seen, &mut res.items);
            }
            if res.items.is_empty() && !prefix.is_empty() {
                scan_matching_trait_impls(
                    &[prim.to_owned()],
                    false,
                    false,
                    &mut seen,
                    &mut res.items,
                );
            }
            return;
        }

        let mut resolved_heads: Vec<String> = Vec::new();
        let mut deref_to_slice = false;
        let check_local_deref =
            !has_ext_sys || !prefix.is_empty() || src.contains("Receiver") || src.contains("Deref");
        for (segs, is_glob) in recv_ty_paths {
            // Macro-generated `core::sync::atomic::Atomic*` types (`static PM_TMP_SEQ: AtomicU64`,
            // `static IGNORE_MESSAGES: AtomicBool`, `Arc<AtomicBool>`) may not exist as parsed
            // structs in `.ridx` when generated by `atomic_int!` in `core/src/sync/atomic.rs`.
            if has_ext_sys && let Some(last) = segs.last().map(String::as_str) {
                emit_atomic_dot_methods_for_head(
                    last,
                    prefix,
                    allow_snippet,
                    0,
                    &mut seen,
                    &mut res.items,
                );
            }
            let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
            // When the receiver's type came from a cross-module `const`/`static`/`fn` signature,
            // resolve in that defining module FIRST so a same-named local type in the caller's
            // module cannot shadow it; fall back to the caller's scope if needed (e.g. inline mods).
            let mut resolved_gids = if let Some((oc, om)) = recv_ty_origin
                && (oc != from_crate || om != from_mod)
            {
                self.resolver.resolve_path_with_overlay(
                    oc,
                    om,
                    &[],
                    None,
                    &seg_refs,
                    is_glob,
                    0,
                    overlay,
                )
            } else {
                Vec::new()
            };
            if resolved_gids.is_empty() {
                resolved_gids = self.resolver.resolve_path_with_overlay(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &seg_refs,
                    is_glob,
                    0,
                    overlay,
                );
            }
            for gid in resolved_gids {
                let target_gid = self
                    .resolver
                    .unwrap_type_alias_with_overlay(gid, 0, overlay);
                if let Some(ti) = self.resolver.def_info(target_gid, overlay) {
                    if ti.kind == DefKind::Trait {
                        emit_trait_impl_methods(target_gid, false, &mut seen, &mut res.items);
                    } else {
                        let thead = strip_raw_ident(&ti.name).to_owned();
                        if !thead.is_empty() && !resolved_heads.contains(&thead) {
                            resolved_heads.push(thead.clone());
                        }
                        self.push_struct_fields_and_inherent_methods(
                            from_crate,
                            from_mod,
                            inline_path,
                            target_gid,
                            prefix,
                            allow_snippet,
                            overlay,
                            &mut seen,
                            &mut res.items,
                        );
                        // Follow `impl Receiver for Bar { type Target = Foo; }` and
                        // `impl Deref for SliceDeref { type Target = [()]; }` in same file!
                        if check_local_deref {
                            for (nid, node) in tree.nodes.iter().enumerate() {
                                if node.kind == SyntaxKind::IMPL {
                                    let itxt = tree.node_text(src, nid as u32);
                                    let hdr = itxt.split('{').next().unwrap_or(itxt);
                                    let parsed = crate::sig::parse_full_impl(hdr);
                                    let is_recv_or_deref = parsed
                                        .trait_ty
                                        .as_ref()
                                        .and_then(|t| t.head_name())
                                        .is_some_and(|tn| matches!(tn, "Receiver" | "Deref"));
                                    if is_recv_or_deref
                                        && parsed.self_ty.as_ref().and_then(|s| s.head_name())
                                            == Some(thead.as_str())
                                        && let Some(ail) =
                                            tree.find_child(nid as u32, SyntaxKind::ASSOC_ITEM_LIST)
                                    {
                                        for ch in tree.child_nodes(ail) {
                                            if tree.nodes[ch as usize].kind
                                                == SyntaxKind::TYPE_ALIAS
                                            {
                                                let atxt = tree.node_text(src, ch);
                                                if let Some((lhs, rhs)) = atxt.split_once('=')
                                                    && lhs.contains("Target")
                                                {
                                                    let tclean =
                                                        rhs.trim().trim_end_matches(';').trim();
                                                    if tclean.starts_with('[') {
                                                        deref_to_slice = true;
                                                    } else if !tclean.is_empty() {
                                                        let (tsegs, _) =
                                                            split_rust_path_refs(tclean);
                                                        for dgid in
                                                            self.resolver.resolve_path_with_overlay(
                                                                from_crate,
                                                                from_mod,
                                                                inline_path,
                                                                enclosing_item,
                                                                &tsegs,
                                                                tclean.starts_with("::"),
                                                                0,
                                                                overlay,
                                                            )
                                                        {
                                                            let dug = self
                                                                .resolver
                                                                .unwrap_type_alias_with_overlay(
                                                                    dgid, 0, overlay,
                                                                );
                                                            self.push_struct_fields_and_inherent_methods(
                                                            from_crate,
                                                            from_mod,
                                                            inline_path,
                                                            dug,
                                                            prefix,
                                                            allow_snippet,
                                                            overlay,
                                                            &mut seen,
                                                            &mut res.items,
                                                        );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if deref_to_slice || !resolved_heads.is_empty() {
            scan_matching_trait_impls(
                &resolved_heads,
                false,
                deref_to_slice,
                &mut seen,
                &mut res.items,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_struct_fields_and_inherent_methods(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        target_gid: GlobalDefId,
        prefix: &str,
        allow_snippet: bool,
        overlay: Option<&DirtyOverlay>,
        seen: &mut FxHashSet<String>,
        out: &mut Vec<CompletionCandidate>,
    ) {
        let Some(tinfo) = self.resolver.def_info(target_gid, overlay) else {
            return;
        };
        if !matches!(tinfo.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
            return;
        }
        let target_mod = if is_overlay_def(target_gid.local_def) {
            overlay
                .and_then(|ov| ov.get_def(target_gid))
                .map(|(of, _)| of.owning_mod)
                .unwrap_or(MOD_ROOT)
        } else {
            self.cache
                .get_shard(target_gid.crate_id)
                .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), target_gid.local_def))
                .unwrap_or(MOD_ROOT)
        };
        let target_inline: Vec<String> = if is_overlay_def(target_gid.local_def) {
            overlay
                .and_then(|ov| ov.get_def(target_gid))
                .map(|(_, od)| od.inline_mod_path.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        for child in self.resolver.direct_children_fast(target_gid, overlay) {
            if let Some(fi) = self.resolver.def_info(child, overlay)
                && fi.kind == DefKind::Field
                && self.resolver.item_visible_from(
                    from_crate,
                    from_mod,
                    inline_path,
                    target_gid.crate_id,
                    target_mod,
                    &target_inline,
                    fi.vis,
                    None,
                    (fi.vis == Visibility::PubIn).then_some(fi.signature.as_str()),
                    overlay,
                )
                && !fi.name.is_empty()
                && prefix_matches(&fi.name, prefix)
                && seen.insert(fi.name.clone())
            {
                let (label_detail, _) =
                    completion_detail_and_snippet("field", &fi.name, &fi.signature, false, false);
                out.push(make_candidate(
                    fi.name,
                    "field",
                    label_detail,
                    None,
                    0,
                    Some(child),
                ));
            }
        }
        let head = strip_raw_ident(&tinfo.name);
        if !head.is_empty() {
            // Macro-generated `core::sync::atomic::Atomic*` inherent methods (`store`, `load`,
            // `fetch_add`, `compare_exchange`, etc.) when genuine external sysroot is loaded.
            if self.has_external_sysroot(from_crate, "")
                && self
                    .resolver
                    .sysroot_crate_ids()
                    .iter()
                    .flatten()
                    .any(|&c| c == target_gid.crate_id)
            {
                emit_atomic_dot_methods_for_head(head, prefix, allow_snippet, 0, seen, out);
            }
            for rec in self.world.impls_for_self_ty(hash64_str(head)) {
                if rec.trait_key != 0
                    || rec.crate_idx() != target_gid.crate_id
                    || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                {
                    continue;
                }
                let impl_gid = GlobalDefId {
                    crate_id: rec.crate_idx(),
                    local_def: rec.local_def_id(),
                };
                // Never bypass `tier2`'s trait solver on conditionally-bounded inherent impls
                // (e.g. `impl<T: Copy>`, `impl<T: Send>`, `impl<T: IntoIterator>`).
                if let Some(iinfo) = self.resolver.def_info(impl_gid, overlay) {
                    let parsed = crate::sig::parse_full_impl(&iinfo.signature);
                    let has_non_trivial_bounds =
                        !parsed.generics.where_preds.is_empty()
                            || parsed.generics.type_params.iter().any(|tp| {
                                tp.bounds.iter().any(|b| b.head_name() != Some("?Sized"))
                            });
                    if has_non_trivial_bounds {
                        continue;
                    }
                }
                let impl_mod = self
                    .cache
                    .get_shard(impl_gid.crate_id)
                    .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), impl_gid.local_def))
                    .unwrap_or(MOD_ROOT);
                for child in self.resolver.direct_children_fast(impl_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::Fn
                        && ci.has_self_param
                        && self.resolver.item_visible_from(
                            from_crate,
                            from_mod,
                            inline_path,
                            impl_gid.crate_id,
                            impl_mod,
                            &[],
                            ci.vis,
                            None,
                            (ci.vis == Visibility::PubIn).then_some(ci.signature.as_str()),
                            overlay,
                        )
                        && prefix_matches(&ci.name, prefix)
                        && seen.insert(ci.name.clone())
                    {
                        let (label_detail, insert_snippet) = completion_detail_and_snippet(
                            "method",
                            &ci.name,
                            &ci.signature,
                            allow_snippet,
                            true,
                        );
                        out.push(make_candidate(
                            ci.name,
                            "method",
                            label_detail,
                            insert_snippet,
                            0,
                            Some(child),
                        ));
                    }
                }
            }
        }
    }

    /// O(1) FST lookup of a sysroot trait (e.g. `Into`, `TryInto`, `ToString`, `ToOwned`)
    /// without constructing any `CrateModTree` (zero latency overhead!).
    pub(super) fn lookup_sysroot_trait_fst(
        &self,
        sys_ids: &[Option<u16>; 3],
        name: &str,
    ) -> Option<GlobalDefId> {
        for (cid, ldef, kind) in self.world.lookup_exact_symbol(name) {
            if kind == DefKind::Trait && sys_ids.iter().flatten().any(|&c| c == cid) {
                return Some(GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                });
            }
        }
        None
    }

    /// O(1) FST lookup of a sysroot trait scoped to a specific sysroot crate (`"std"` vs `"core"`)
    /// so `std::io::Write` / `std::io::Read` never collide with `core::fmt::Write`.
    pub(super) fn lookup_sysroot_trait_in_crate(
        &self,
        sys_ids: &[Option<u16>; 3],
        crate_name: &str,
        name: &str,
    ) -> Option<GlobalDefId> {
        for (cid, ldef, kind) in self.world.lookup_exact_symbol(name) {
            if kind == DefKind::Trait
                && sys_ids.iter().flatten().any(|&c| c == cid)
                && self.world.crate_name(cid) == crate_name
            {
                return Some(GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                });
            }
        }
        None
    }

    /// Emit inherent `pub fn` methods from sysroot impls matching any self-type hash in `fps`
    /// (shared across `[slice]`, `str`, and primitive receivers in `dot.rs` and `rank.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sysroot_inherent_methods(
        &self,
        fps: &[u64],
        from_crate: u16,
        allow_same_crate_core: bool,
        prefix: &str,
        allow_snippet: bool,
        strip_self: bool,
        overlay: Option<&DirtyOverlay>,
        seen: &mut FxHashSet<String>,
        out: &mut Vec<CompletionCandidate>,
    ) {
        let sys_ids = self.resolver.sysroot_crate_ids();
        for &fp in fps {
            for rec in self.world.impls_for_self_ty(fp) {
                if rec.trait_key != 0
                    || (!sys_ids.iter().flatten().any(|&c| c == rec.crate_idx())
                        && !(allow_same_crate_core && rec.crate_idx() == from_crate))
                    || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                {
                    continue;
                }
                let impl_gid = GlobalDefId {
                    crate_id: rec.crate_idx(),
                    local_def: rec.local_def_id(),
                };
                for child in self.resolver.direct_children_fast(impl_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::Fn
                        && ci.has_self_param
                        && (ci.vis == Visibility::Pub
                            || (allow_same_crate_core && rec.crate_idx() == from_crate))
                        && prefix_matches(&ci.name, prefix)
                        && seen.insert(ci.name.clone())
                    {
                        let (label_detail, insert_snippet) = completion_detail_and_snippet(
                            "method",
                            &ci.name,
                            &ci.signature,
                            allow_snippet,
                            strip_self,
                        );
                        out.push(make_candidate(
                            ci.name,
                            "method",
                            label_detail,
                            insert_snippet,
                            0,
                            Some(child),
                        ));
                    }
                }
            }
        }
    }
}

/// Emit method candidates from a static `(name, detail, snippet)` table with prefix + dedup.
pub(super) fn emit_static_dot_methods(
    table: &[(&str, &str, &str)],
    prefix: &str,
    allow_snippet: bool,
    sort_tier: u8,
    seen: &mut FxHashSet<String>,
    out: &mut Vec<CompletionCandidate>,
) {
    for &(name, det, snip) in table {
        if prefix_matches(name, prefix) && seen.insert(name.to_owned()) {
            out.push(make_candidate(
                name.to_owned(),
                "method",
                Some(det.to_owned()),
                allow_snippet.then(|| snip.to_owned()),
                sort_tier,
                None,
            ));
        }
    }
}
