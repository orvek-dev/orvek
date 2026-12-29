//! Qualified/derived/incoherent associated call resolution, param inlay hints, and helpers.

use super::*;

impl<'a, 'r> FnInferCtx<'a, 'r> {
    /// Emit optional call-site parameter-name inlay hints (`boot_addr:`) inside the same
    /// ephemeral `FnInferCtx` pass (zero extra parsing or Tier 2 session!).
    pub(in crate::tier2) fn emit_param_inlay_hints(
        &mut self,
        fsig: &ParsedFnSig,
        fn_name: &str,
        arg_list: Option<u32>,
        arg_nodes: &[u32],
        is_method_call: bool,
        callee_def: Option<GlobalDefId>,
    ) {
        if !self.collect_param_hints || arg_nodes.is_empty() {
            return;
        }
        let has_explicit_self_param = fsig.params.first().is_some_and(|(n, _)| n == "self");
        // For UFCS calls (`Foo::bar(&foo, 1)`), synthesize leading `"self"` when `parse_fn_sig`
        // omitted `&self` / `self: Self` while `arg_nodes` includes the receiver!
        let owned_params: Vec<(String, TypeExpr)>;
        let params: &[(String, TypeExpr)] = if is_method_call && has_explicit_self_param {
            &fsig.params[1..]
        } else if !is_method_call
            && !has_explicit_self_param
            && callee_def
                .and_then(|d| self.session.resolver.def_info(d, self.session.overlay))
                .is_some_and(|i| i.has_self_param)
        {
            let mut v = Vec::with_capacity(fsig.params.len() + 1);
            v.push(("self".to_owned(), TypeExpr::simple("Self")));
            v.extend(fsig.params.iter().cloned());
            owned_params = v;
            &owned_params
        } else {
            &fsig.params
        };
        if params.is_empty() {
            return;
        }

        // Map each argument node to its true parameter slot index by counting commas inside
        // `ARG_LIST` (including commas nested inside `ERROR` nodes from empty args like `test(, 2,)`
        // or `test(, , 3)` — `param_name_hints_show_after_empty_arg`)!
        let indexed_args: Vec<(usize, u32)> = if let Some(al) = arg_list {
            fn count_error_commas(tree: &crate::syntax_tree::SyntaxTree, nid: u32) -> usize {
                let mut c = 0;
                for &ch in &tree.nodes[nid as usize].children {
                    match ch {
                        Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::COMMA => {
                            c += 1;
                        }
                        Child::Node(cid) => c += count_error_commas(tree, cid),
                        _ => {}
                    }
                }
                c
            }
            let mut out = Vec::with_capacity(arg_nodes.len());
            let mut slot = 0usize;
            for &ch in &self.tree.nodes[al as usize].children {
                match ch {
                    Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::COMMA => {
                        slot += 1;
                    }
                    Child::Node(cid) => {
                        let ck = self.tree.nodes[cid as usize].kind;
                        if ck == SyntaxKind::ATTR {
                            continue;
                        }
                        if ck == SyntaxKind::ERROR {
                            slot += count_error_commas(self.tree, cid);
                            continue;
                        }
                        out.push((slot, cid));
                    }
                    _ => {}
                }
            }
            out
        } else {
            arg_nodes.iter().copied().enumerate().collect()
        };

        // Detect destructured non-ident parameter patterns (`fn f((a, b): (u32, u32))`) from the
        // callee's raw signature so we skip parameter hints for pattern params (`parameter_hint_heuristics`)!
        let non_ident_slots: Vec<bool> = callee_def
            .and_then(|d| self.session.resolver.def_info(d, self.session.overlay))
            .map(|info| extract_non_ident_param_slots(&info.signature, is_method_call))
            .unwrap_or_default();

        let is_unary_call = params.len() == 1;
        let clean_fn_name = fn_name.trim_start_matches("r#").trim_matches('_');

        for (slot, anode) in indexed_args {
            if non_ident_slots.get(slot).copied().unwrap_or(false) {
                continue;
            }
            let Some((pname, pty)) = params.get(slot) else {
                continue;
            };
            // Skip unnamed / destructured / wildcard params (`_`, `(a, b)`).
            let raw_no_kw = pname.trim_start_matches("r#");
            let clean = raw_no_kw.trim_matches('_');
            if pname.is_empty()
                || pname == "_"
                || clean.is_empty()
                || !clean
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                continue;
            }
            if is_method_call && pname == "self" {
                continue;
            }
            let arg_start = self.tree.nodes[anode as usize].byte_start;
            if arg_start == u32::MAX || !self.node_overlaps_active_range(anode) {
                continue;
            }
            let arg_text = self.tree.node_text(self.src, anode);
            if should_hide_param_hint(arg_text, clean, clean_fn_name, is_unary_call, pty) {
                continue;
            }
            let label_name = pname.trim_start_matches("r#");
            self.inlay_hints.push(InlayHintInfo {
                byte_offset: arg_start,
                label: format!("{label_name}:"),
                kind: "parameter",
                padding_left: false,
                target_def: callee_def,
                target_type_head: None,
                target_param: Some(label_name.to_owned()),
            });
        }
    }

    /// Parse `Result::<T, E>::Ok(v)` / `Result::<T, E>::Err(e)` / `Option::<T>::Some(v)` calls
    /// where turbofish args sit on the parent enum segment!
    pub(super) fn try_infer_qualified_result_option_ctor(
        &mut self,
        raw_callee: &str,
        arg_nodes: &[u32],
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let last_sep = raw_callee.rfind("::")?;
        let variant = raw_callee[last_sep + 2..].trim();
        if !matches!(variant, "Ok" | "Err" | "Some") {
            return None;
        }
        let owner_raw = raw_callee[..last_sep].trim();
        let owner_ty = parse_type_expr(owner_raw)?;
        let owner_head = owner_ty.head_name()?;
        match (owner_head, variant) {
            ("Result", "Ok") => {
                let ok_exp = owner_ty
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .or_else(|| {
                        expected
                            .filter(|e| e.head_name() == Some("Result"))
                            .and_then(|e| e.args.first())
                    });
                let ok_ty = owner_ty
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .or_else(|| arg_nodes.first().and_then(|&a| self.infer_expr(a, ok_exp)))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if owner_ty.args.first().is_some_and(|a| !contains_wildcard(a))
                    && let Some(&a0) = arg_nodes.first()
                {
                    self.infer_expr(a0, Some(&ok_ty));
                }
                let err_ty = owner_ty
                    .args
                    .get(1)
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .or_else(|| {
                        expected
                            .filter(|e| e.head_name() == Some("Result"))
                            .and_then(|e| e.args.get(1))
                            .cloned()
                    })
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut res = TypeExpr::simple("Result");
                res.args = vec![ok_ty, err_ty];
                Some(res)
            }
            ("Result", "Err") => {
                let err_exp = owner_ty
                    .args
                    .get(1)
                    .filter(|a| !contains_wildcard(a))
                    .or_else(|| {
                        expected
                            .filter(|e| e.head_name() == Some("Result"))
                            .and_then(|e| e.args.get(1))
                    });
                let err_ty = owner_ty
                    .args
                    .get(1)
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .or_else(|| arg_nodes.first().and_then(|&a| self.infer_expr(a, err_exp)))
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if owner_ty.args.get(1).is_some_and(|a| !contains_wildcard(a))
                    && let Some(&a0) = arg_nodes.first()
                {
                    self.infer_expr(a0, Some(&err_ty));
                }
                let ok_ty = owner_ty
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .or_else(|| {
                        expected
                            .filter(|e| e.head_name() == Some("Result"))
                            .and_then(|e| e.args.first())
                            .cloned()
                    })
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut res = TypeExpr::simple("Result");
                res.args = vec![ok_ty, err_ty];
                Some(res)
            }
            ("Option", "Some") => {
                let some_exp = owner_ty
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .or_else(|| {
                        expected
                            .filter(|e| e.head_name() == Some("Option"))
                            .and_then(|e| e.args.first())
                    });
                let inner = owner_ty
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .or_else(|| {
                        arg_nodes
                            .first()
                            .and_then(|&a| self.infer_expr(a, some_exp))
                    })
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                if owner_ty.args.first().is_some_and(|a| !contains_wildcard(a))
                    && let Some(&a0) = arg_nodes.first()
                {
                    self.infer_expr(a0, Some(&inner));
                }
                let mut opt = TypeExpr::simple("Option");
                opt.args = vec![inner];
                Some(opt)
            }
            _ => None,
        }
    }

    /// Resolve `<Type>::method(...)` and `<Type as Trait>::method(...)` angle-bracket UFCS calls
    /// (e.g. `<Generic<i32>>::new()` in `shows_constructor_type_hints_when_enabled`)!
    pub(super) fn try_infer_angle_qualified_call(
        &mut self,
        raw_callee: &str,
        arg_list: Option<u32>,
        arg_nodes: &[u32],
        expected: Option<&TypeExpr>,
    ) -> Option<TypeExpr> {
        let rest = raw_callee.strip_prefix('<')?;
        let mut depth = 1i32;
        let mut close_idx = None;
        for (i, b) in rest.bytes().enumerate() {
            match b {
                b'<' => depth += 1,
                b'>' => {
                    depth -= 1;
                    if depth == 0 {
                        close_idx = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let close = close_idx?;
        let inside = rest[..close].trim();
        let after = rest[close + 1..].trim().strip_prefix("::")?;
        let (method_part, method_turbo): (&str, Vec<TypeExpr>) =
            if let Some((mp, turbo_rest)) = after.split_once("::<") {
                let args = parse_type_expr(&format!("_dummy::<{turbo_rest}"))
                    .map(|t| t.args)
                    .unwrap_or_default();
                (mp.trim(), args)
            } else {
                (after.trim(), Vec::new())
            };
        if method_part.is_empty() {
            return None;
        }
        let (self_str, trait_str_opt) = match inside.split_once(" as ") {
            Some((s, t)) => (s.trim(), Some(t.trim())),
            None => (inside, None),
        };
        let self_ty = parse_type_expr(self_str)?;
        let trait_ty_opt = trait_str_opt.and_then(parse_type_expr);
        let segs_storage: Vec<String> = if let Some(ref tty) = trait_ty_opt {
            let mut v = tty.path.clone();
            v.push(method_part.to_owned());
            v
        } else {
            let mut v = self_ty.path.clone();
            v.push(method_part.to_owned());
            v
        };
        let segs: Vec<&str> = segs_storage.iter().map(String::as_str).collect();
        let mut defs = self.session.resolve_path_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &segs,
            false,
        );
        if defs.is_empty() && trait_str_opt.is_none() {
            defs = self.resolve_trait_or_derived_assoc_fn(&segs, false);
        }
        // Support `<[T]>::to_vec(&slice)`, `<str>::len(s)`, `<u32>::from_str_radix(...)` via
        // general method probing when `self_ty` is a slice/primitive type!
        let mut probed_hit_subst: Option<FxHashMap<String, TypeExpr>> = None;
        let mut probed_trait_def: Option<GlobalDefId> = None;
        let callee_def = if let Some(d) = defs
            .into_iter()
            .find(|&d| self.session.resolver.def_kind(d, self.session.overlay) == Some(DefKind::Fn))
        {
            d
        } else if trait_str_opt.is_none() {
            let scope = super::super::ModScope {
                crate_id: self.crate_id,
                from_mod: self.from_mod,
                inline_path: &self.inline_path,
                enclosing_item: self.enclosing_item,
            };
            let hit = self.session.probe_method(
                scope,
                &self.param_env,
                &self_ty,
                method_part,
                self.in_scope_traits,
            )?;
            probed_trait_def = hit.trait_def;
            probed_hit_subst = Some(hit.subst);
            hit.method_def
        } else {
            return None;
        };
        let info = self
            .session
            .resolver
            .def_info(callee_def, self.session.overlay)?;
        let mut fsig = parse_fn_sig(&info.signature);
        if let Some(ref mut rty) = fsig.ret_ty {
            let mut tp_names: Vec<String> = fsig
                .generics
                .type_params
                .iter()
                .map(|gp| gp.name.clone())
                .collect();
            if let Some(pid) = info.parent_def
                && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
            {
                if pinfo.kind == DefKind::Impl {
                    let fimpl = parse_full_impl(&pinfo.signature);
                    tp_names.extend(fimpl.generics.type_params.into_iter().map(|p| p.name));
                } else if pinfo.kind == DefKind::Trait {
                    let thdr = crate::sig::parse_trait_header(&pinfo.signature);
                    tp_names.extend(thdr.generics.type_params.into_iter().map(|p| p.name));
                }
            }
            rty.stamp_origin_with(callee_def.crate_id, info.owner_mod, &|n| {
                tp_names.iter().any(|p| p == n)
            });
        }
        if self.collect_param_hints {
            self.emit_param_inlay_hints(
                &fsig,
                method_part,
                arg_list,
                arg_nodes,
                false,
                Some(callee_def),
            );
        }
        let mut subst = probed_hit_subst.unwrap_or_default();
        subst.insert("Self".to_owned(), self_ty.clone());
        let mut extra_params: Vec<String> = subst.keys().cloned().collect();
        let mut trait_def = probed_trait_def;
        if let Some(pid) = info.parent_def
            && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
        {
            if pinfo.kind == DefKind::Impl {
                let fimpl = parse_full_impl(&pinfo.signature);
                let pset: FxHashSet<String> = fimpl
                    .generics
                    .type_params
                    .iter()
                    .map(|p| p.name.clone())
                    .collect();
                for gp in &fimpl.generics.type_params {
                    if !extra_params.iter().any(|p| p == &gp.name) {
                        extra_params.push(gp.name.clone());
                    }
                }
                if let Some(ref impl_self) = fimpl.self_ty {
                    unify_type_pattern(impl_self, &self_ty, &pset, &mut subst);
                }
            } else if pinfo.kind == DefKind::Trait {
                trait_def = Some(pid);
                if let Some(ref tty) = trait_ty_opt {
                    let thdr = crate::sig::parse_trait_header(&pinfo.signature);
                    for (gp, arg) in thdr.generics.type_params.iter().zip(tty.args.iter()) {
                        if !extra_params.iter().any(|p| p == &gp.name) {
                            extra_params.push(gp.name.clone());
                        }
                        subst.entry(gp.name.clone()).or_insert_with(|| arg.clone());
                    }
                }
            }
        }
        let raw_ret = self.infer_fn_call_return_with_subst(
            &fsig,
            &extra_params,
            &mut subst,
            &method_turbo,
            arg_nodes,
            expected,
            Some((info.parent_def, trait_def, Some(&self_ty))),
        )?;
        let norm = self.normalize_assoc_projections_with_bounds(
            &raw_ret,
            info.parent_def,
            trait_def,
            Some(&self_ty),
            &subst,
            Some((&fsig.generics, callee_def.crate_id, info.owner_mod)),
            0,
        );
        if norm.path.len() == 1
            && !norm.is_global
            && self.param_env.type_params.contains_key(&norm.path[0])
        {
            Some(norm)
        } else {
            Some(self.session.expand_type_alias_in_origin(
                callee_def.crate_id,
                info.owner_mod,
                &[],
                norm,
            ))
        }
    }

    /// Resolve trait-provided or `#[derive(Trait)]`-provided associated functions when inherent
    /// lookup on `Type::method(...)` / `S::Error::custom(...)` returned empty:
    /// 1. Associated-type bound calls `S::Assoc::method(...)` (e.g. `S::Error::custom`,
    ///    `S::Error::error_message`, `S::Error::error_io`),
    /// 2. `#[derive(Trait)]` + transitive super-traits on the target ADT (e.g. `Opt::command()`,
    ///    `Opt::try_parse_from(...)`, `Cli::try_parse()`, `Args::parse()`, `Self::default()`),
    /// 3. In-scope trait associated functions (`OsString::from_vec`, `OsStr::from_bytes`,
    ///    `Vec::from_os_str_lossy`, `File::from_raw_fd`).
    pub(super) fn resolve_trait_or_derived_assoc_fn(
        &mut self,
        segs: &[&str],
        is_global: bool,
    ) -> Vec<GlobalDefId> {
        let mut out = Vec::new();
        if segs.len() < 2 {
            return out;
        }
        let method_name = *segs.last().unwrap();

        // 1. `Param::Assoc::method(...)` (e.g. `S::Error::custom`, `S::Error::error_io`)
        if !is_global && segs.len() == 3 && self.param_env.is_type_param(segs[0]) {
            let assoc_name = segs[1];
            if let Some(bounds) = self.param_env.bounds_by_param.get(segs[0]).cloned() {
                for b in &bounds {
                    let bsegs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                    let tds = self.session.resolve_path_cached(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        &bsegs,
                        b.is_global,
                    );
                    for td in tds {
                        for aid in self.session.resolver.find_trait_assoc_item_by_kind(
                            td,
                            assoc_name,
                            |k| k == DefKind::TypeAlias,
                            self.session.overlay,
                        ) {
                            if let Some(ainfo) =
                                self.session.resolver.def_info(aid, self.session.overlay)
                            {
                                for sb in crate::sig::parse_assoc_type_bounds(&ainfo.signature) {
                                    let sb_segs: Vec<&str> =
                                        sb.trait_path.iter().map(String::as_str).collect();
                                    let btdefs = self.session.resolve_path_cached(
                                        aid.crate_id,
                                        ainfo.owner_mod,
                                        &[],
                                        None,
                                        &sb_segs,
                                        sb.is_global,
                                    );
                                    for btd in btdefs {
                                        for fdef in self.session.resolver.find_trait_assoc_item(
                                            btd,
                                            method_name,
                                            true,
                                            self.session.overlay,
                                        ) {
                                            if self
                                                .session
                                                .resolver
                                                .def_kind(fdef, self.session.overlay)
                                                == Some(DefKind::Fn)
                                                && !out.contains(&fdef)
                                            {
                                                out.push(fdef);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !out.is_empty() {
                return out;
            }
        }

        // Fast O(1) FST gate: skip if `method_name` doesn't exist as a `DefKind::Fn` in `world`
        // (unless overlay is active).
        if self.session.overlay.is_none()
            && !self
                .session
                .resolver
                .world()
                .lookup_exact_symbol(method_name)
                .iter()
                .any(|&(_, _, k)| k == DefKind::Fn)
        {
            return out;
        }

        // Resolve owner type `segs[..len - 1]` to a real indexed ADT (or `Self`).
        let owner_ty = if !is_global && segs.len() == 2 && segs[0] == "Self" {
            let Some(st) = self.param_env.self_ty.clone() else {
                return out;
            };
            st
        } else {
            TypeExpr::from_path(
                segs[..segs.len() - 1]
                    .iter()
                    .map(|s| (*s).to_owned())
                    .collect(),
                is_global,
            )
        };
        // Gather visibly in-scope traits (including function-local `use` traits + enclosing impl trait).
        let base_traits = self.in_scope_traits.get_or_insert_with(|| {
            self.session.resolver.collect_in_scope_traits(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.session.overlay,
            )
        });
        let mut candidate_traits: Vec<(String, GlobalDefId)> = Vec::new();
        for (tn, tgid_opt) in base_traits.iter() {
            if let Some(tgid) = *tgid_opt {
                candidate_traits.push((tn.clone(), tgid));
            }
        }
        for (tn, tgid_opt) in self.session.resolve_pending_fn_local_traits(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
        ) {
            if let Some(tgid) = tgid_opt
                && !candidate_traits.iter().any(|(_, g)| *g == tgid)
            {
                candidate_traits.push((tn, tgid));
            }
        }
        if let Some((ref enc_n, Some(enc_g))) = self.param_env.enclosing_impl_trait
            && !candidate_traits.iter().any(|(_, g)| *g == enc_g)
        {
            candidate_traits.push((enc_n.clone(), enc_g));
        }

        // 2a. Function-local ADTs with `#[derive(Trait)]` (e.g. `#[derive(Parser)] struct Opt`
        // declared inside a `#[test] fn`, calling `Opt::command()`, `Opt::try_parse_from(...)`).
        if !owner_ty.is_global
            && owner_ty.path.len() == 1
            && let Some(ladt) = self.lookup_local_adt(&owner_ty.path[0])
            && !ladt.derives.is_empty()
        {
            let mut visited_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
            let mut queue: std::collections::VecDeque<GlobalDefId> =
                std::collections::VecDeque::new();
            for dname in &ladt.derives {
                let mut matched = false;
                for (tname, tgid) in &candidate_traits {
                    if tname == dname && visited_traits.insert(*tgid) {
                        queue.push_back(*tgid);
                        matched = true;
                    }
                }
                if !matched {
                    let world_ref = self.session.resolver.world();
                    for (cid, ldef, kind) in world_ref.lookup_exact_symbol(dname) {
                        if kind == DefKind::Trait
                            && (cid == self.crate_id || world_ref.crate_reaches(cid, self.crate_id))
                        {
                            let gid = GlobalDefId {
                                crate_id: cid,
                                local_def: ldef,
                            };
                            if visited_traits.insert(gid) {
                                queue.push_back(gid);
                            }
                        }
                    }
                }
            }
            while let Some(td) = queue.pop_front() {
                for fdef in self.session.resolver.find_trait_assoc_item(
                    td,
                    method_name,
                    true,
                    self.session.overlay,
                ) {
                    if self.session.resolver.def_kind(fdef, self.session.overlay)
                        == Some(DefKind::Fn)
                        && !out.contains(&fdef)
                    {
                        out.push(fdef);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
                if visited_traits.len() < 16 {
                    for sup in self.session.super_traits_cached(td) {
                        if visited_traits.insert(sup) {
                            queue.push_back(sup);
                        }
                    }
                }
            }
        }

        let adt_def_opt = self
            .session
            .resolve_type_cached(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.enclosing_item,
                &owner_ty,
            )
            .map(|(_, unwrapped)| unwrapped);
        let owner_head = owner_ty.head_name().unwrap_or("");
        let is_builtin_non_adt = adt_def_opt.is_none()
            && (crate::sig::is_primitive_type(owner_head)
                || matches!(owner_head, "slice" | "[slice]" | "(tuple)" | "fn" | "!"));
        if adt_def_opt.is_none() && !is_builtin_non_adt {
            return out;
        }
        let adt_head = if let Some(adt_def) = adt_def_opt {
            self.session
                .resolver
                .def_info(adt_def, self.session.overlay)
                .map(|i| i.name)
                .unwrap_or_else(|| owner_head.to_owned())
        } else {
            owner_head.to_owned()
        };

        // 2b. Check `#[derive(Trait)]` records on `adt_def` AND their transitive super-traits!
        let mut derived_fps: Vec<u64> = Vec::new();
        if let Some(adt_def) = adt_def_opt
            && !adt_head.is_empty()
        {
            let world_ref = self.session.resolver.world();
            for rec in world_ref.impls_for_self_ty(rsym_store::hash64_str(&adt_head)) {
                if rec.crate_idx() == adt_def.crate_id
                    && rec.local_def_id() == adt_def.local_def
                    && rec.trait_key != 0
                    && !derived_fps.contains(&rec.trait_key)
                {
                    derived_fps.push(rec.trait_key);
                }
            }
        }
        if !derived_fps.is_empty() {
            let mut visited_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
            let mut queue: std::collections::VecDeque<GlobalDefId> =
                std::collections::VecDeque::new();
            for (tname, tgid) in &candidate_traits {
                if derived_fps.contains(&rsym_store::hash64_str(tname))
                    && visited_traits.insert(*tgid)
                {
                    queue.push_back(*tgid);
                }
            }
            // Also check derive-trait names directly reachable in `world` for traits derived
            // without an explicit `use` (e.g. `#[derive(clap::Parser)]` or `#[derive(Default)]`).
            if queue.is_empty() {
                for &known_derive in &["Parser", "Subcommand", "Args", "ValueEnum", "Default"] {
                    if derived_fps.contains(&rsym_store::hash64_str(known_derive)) {
                        let world_ref = self.session.resolver.world();
                        for (cid, ldef, kind) in world_ref.lookup_exact_symbol(known_derive) {
                            if kind == DefKind::Trait
                                && (cid == self.crate_id
                                    || world_ref.crate_reaches(cid, self.crate_id))
                            {
                                let gid = GlobalDefId {
                                    crate_id: cid,
                                    local_def: ldef,
                                };
                                if visited_traits.insert(gid) {
                                    queue.push_back(gid);
                                }
                            }
                        }
                    }
                }
            }
            while let Some(td) = queue.pop_front() {
                for fdef in self.session.resolver.find_trait_assoc_item(
                    td,
                    method_name,
                    true,
                    self.session.overlay,
                ) {
                    if self.session.resolver.def_kind(fdef, self.session.overlay)
                        == Some(DefKind::Fn)
                        && !out.contains(&fdef)
                    {
                        out.push(fdef);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
                if visited_traits.len() < 16 {
                    for sup in self.session.super_traits_cached(td) {
                        if visited_traits.insert(sup) {
                            queue.push_back(sup);
                        }
                    }
                }
            }
        }

        // 3. In-scope trait associated functions (`OsString::from_vec`, `OsStr::from_bytes`,
        //    `Vec::from_os_str_lossy`, `File::from_raw_fd`) where `adt_def` implements the trait!
        let fn_crates: FxHashSet<u16> = self
            .session
            .resolver
            .world()
            .lookup_exact_symbol(method_name)
            .into_iter()
            .filter_map(|(cid, _, k)| (k == DefKind::Fn).then_some(cid))
            .collect();
        for (tname, tgid) in candidate_traits {
            if self.session.overlay.is_none() && !fn_crates.contains(&tgid.crate_id) {
                continue;
            }
            let assoc_fn = self
                .session
                .resolver
                .find_trait_assoc_item(tgid, method_name, true, self.session.overlay)
                .into_iter()
                .find(|&d| {
                    self.session
                        .resolver
                        .def_info(d, self.session.overlay)
                        .is_some_and(|i| i.kind == DefKind::Fn && !i.has_self_param)
                });
            let Some(fdef) = assoc_fn else {
                continue;
            };
            let trait_fp = rsym_store::hash64_str(&tname);
            let head_fps = crate::tier2::helpers::self_ty_fps_for_head(&adt_head);
            let has_impl = self
                .session
                .resolver
                .world()
                .impls_for_trait(trait_fp)
                .iter()
                .any(|rec| {
                    rec.self_ty_fp == 0 || head_fps.iter().flatten().any(|&fp| fp == rec.self_ty_fp)
                })
                || self.session.overlay.is_some_and(|ov| {
                    ov.all_files().any(|of| {
                        of.impls.iter().any(|imp| {
                            !imp.is_inherent
                                && imp.trait_head.as_deref() == Some(tname.as_str())
                                && (imp.self_type_head.is_empty()
                                    || imp.self_type_head == adt_head
                                    || (adt_head == "slice" && imp.self_type_head == "[slice]"))
                        })
                    })
                });
            if has_impl {
                out.push(fdef);
                return out;
            }
        }
        out
    }

    /// Resolve cross-sysroot incoherent inherent associated functions (`#[rustc_allow_incoherent_impl]`),
    /// such as Rust 1.100.1 `core::io::Error` struct with `impl Error { pub fn new(...) }` in `alloc`
    /// and `pub fn last_os_error()` in `std`!
    pub(super) fn resolve_sysroot_incoherent_assoc_fn(
        &mut self,
        segs: &[&str],
        is_global: bool,
    ) -> Vec<GlobalDefId> {
        let Some(&fn_name) = segs.last() else {
            return Vec::new();
        };
        let prefix = &segs[..segs.len() - 1];
        let owner_ty =
            TypeExpr::from_path(prefix.iter().map(|s| (*s).to_owned()).collect(), is_global);
        let Some((_, adt_def)) = self.session.resolve_type_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &owner_ty,
        ) else {
            return Vec::new();
        };
        let world = self.session.resolver.world();
        if !matches!(world.crate_name(adt_def.crate_id), "core" | "alloc" | "std") {
            return Vec::new();
        }
        let Some(adt_info) = self
            .session
            .resolver
            .def_info(adt_def, self.session.overlay)
        else {
            return Vec::new();
        };
        let ty_head = strip_raw_ident(&adt_info.name);
        if ty_head.is_empty() {
            return Vec::new();
        }
        let clean_fn = strip_raw_ident(fn_name);
        let mut hits = Vec::new();
        for (cid, ldef, kind) in world.lookup_exact_symbol(clean_fn) {
            if kind != DefKind::Fn || !matches!(world.crate_name(cid), "core" | "alloc" | "std") {
                continue;
            }
            let Some(shard) = self.session.resolver.cache().get_shard(cid) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let Some(cdef) = defs.get(ldef as usize) else {
                continue;
            };
            if cdef.parent_def == u32::MAX
                || (cdef.kind_flags & rsym_store::DEF_FLAG_TRAIT_IMPL_ITEM) != 0
            {
                continue;
            }
            let Some(pdef) = defs.get(cdef.parent_def as usize) else {
                continue;
            };
            if rsym_store::unpack_kind(pdef.kind_flags) != DefKind::Impl {
                continue;
            }
            let (pcfg, psig) = view.def_sig(pdef);
            if !psig.contains(ty_head) || !world.is_cfg_active(cid, pcfg) {
                continue;
            }
            let hdr = crate::sig::parse_impl_header(psig);
            if hdr.trait_head.is_none() && hdr.self_type_head == ty_head {
                let (ccfg, _) = view.def_sig(cdef);
                if world.is_cfg_active(cid, ccfg) {
                    hits.push(GlobalDefId {
                        crate_id: cid,
                        local_def: ldef,
                    });
                }
            }
        }
        hits
    }

    /// O(1) fast-path for `vec.into_iter().next()`: jumps directly to
    /// `alloc::vec::into_iter::IntoIter::next` without loading all `Iterator` impls across
    /// workspace/external crates (preserves zero-regression `inlayHint` latency & memory!).
    pub(super) fn try_resolve_vec_into_iter_next(
        &mut self,
        recv_node: u32,
        rty: &TypeExpr,
    ) -> Option<crate::tier2::MethodProbeHit> {
        // Only apply when `into_iter()` yielded the std `impl Iterator` placeholder (NEVER hijack
        // a concrete user return type such as `Cursor` from a local `struct Vec; impl Vec { fn into_iter }`)!
        if !rty.is_impl_trait {
            return None;
        }
        if self.tree.nodes[recv_node as usize].kind != SyntaxKind::METHOD_CALL_EXPR {
            return None;
        }
        let inner_nr = self.tree.find_child(recv_node, SyntaxKind::NAME_REF)?;
        let inner_tok = self.tree.first_ident_tok(inner_nr)?;
        if self.tree.tok_text(self.src, inner_tok) != "into_iter" {
            return None;
        }
        let vec_node = self.tree.first_non_attr_child(recv_node)?;
        let vec_ty = self.expr_types.get(&vec_node)?.clone();
        if vec_ty.is_ref || vec_ty.head_name() != Some("Vec") {
            return None;
        }
        // Prove `vec_ty` actually resolves to `alloc`/`std` `Vec` (NEVER a local/shadowing `struct Vec;`)!
        let vec_defs = self.session.resolve_type_all_cached(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
            self.enclosing_item,
            &vec_ty,
        );
        let world = self.session.resolver.world();
        if vec_defs.is_empty()
            || !vec_defs
                .iter()
                .all(|d| matches!(world.crate_name(d.crate_id), "alloc" | "std"))
        {
            return None;
        }
        let alloc_cid = self
            .session
            .resolver
            .sysroot_crate_ids()
            .into_iter()
            .flatten()
            .find(|&cid| world.crate_name(cid) == "alloc")?;
        let shard = self.session.resolver.cache().get_shard(alloc_cid)?;
        let view = shard.view();
        let defs = view.defs();
        for (cid, ldef, kind) in world.lookup_exact_symbol("next") {
            if cid != alloc_cid || kind != DefKind::Fn {
                continue;
            }
            let Some(def) = defs.get(ldef as usize) else {
                continue;
            };
            let fp = view.file_path(def.file_id);
            if def.parent_def == u32::MAX
                || (!fp.ends_with("vec/into_iter.rs") && !fp.ends_with("vec\\into_iter.rs"))
            {
                continue;
            }
            let Some(pdef) = defs.get(def.parent_def as usize) else {
                continue;
            };
            if rsym_store::unpack_kind(pdef.kind_flags) == DefKind::Impl {
                let (_, psig) = view.def_sig(pdef);
                let hdr = crate::sig::parse_impl_header(psig);
                if hdr.trait_head.as_deref() == Some("Iterator") && hdr.self_type_head == "IntoIter"
                {
                    let mut subst = FxHashMap::default();
                    if let Some(item) = rty
                        .assoc_bindings
                        .iter()
                        .find(|(k, _)| k == "Item")
                        .map(|(_, v)| v.clone())
                        .or_else(|| vec_ty.args.first().cloned())
                    {
                        subst.insert("T".to_owned(), item.clone());
                        subst.insert("Item".to_owned(), item);
                    }
                    return Some(crate::tier2::MethodProbeHit {
                        method_def: GlobalDefId {
                            crate_id: cid,
                            local_def: ldef,
                        },
                        trait_def: None,
                        receiver_step_ty: rty.clone(),
                        subst,
                        ambiguous_defs: Vec::new(),
                    });
                }
            }
        }
        None
    }

    /// Resolve a `#[derive(Trait)]` method (with `self` receiver) on a function-local ADT
    /// (e.g. `#[derive(Parser)] struct Opt` calling `opt.try_update_from(...)` or `opt.clone()`).
    pub(super) fn probe_local_adt_derived_method(
        &mut self,
        rty: &TypeExpr,
        derives: &[String],
        method_name: &str,
    ) -> Option<crate::tier2::MethodProbeHit> {
        if self.session.overlay.is_none()
            && !self
                .session
                .resolver
                .world()
                .lookup_exact_symbol(method_name)
                .iter()
                .any(|&(_, _, k)| k == DefKind::Fn)
        {
            return None;
        }
        let base_traits = self.in_scope_traits.get_or_insert_with(|| {
            self.session.resolver.collect_in_scope_traits(
                self.crate_id,
                self.from_mod,
                &self.inline_path,
                self.session.overlay,
            )
        });
        let mut candidate_traits: Vec<(String, GlobalDefId)> = Vec::new();
        for (tn, tgid_opt) in base_traits.iter() {
            if let Some(tgid) = *tgid_opt {
                candidate_traits.push((tn.clone(), tgid));
            }
        }
        for (tn, tgid_opt) in self.session.resolve_pending_fn_local_traits(
            self.crate_id,
            self.from_mod,
            &self.inline_path,
        ) {
            if let Some(tgid) = tgid_opt
                && !candidate_traits.iter().any(|(_, g)| *g == tgid)
            {
                candidate_traits.push((tn, tgid));
            }
        }
        let mut visited: FxHashSet<GlobalDefId> = FxHashSet::default();
        let mut queue: std::collections::VecDeque<GlobalDefId> = std::collections::VecDeque::new();
        for dname in derives {
            let mut matched = false;
            for (tname, tgid) in &candidate_traits {
                if tname == dname && visited.insert(*tgid) {
                    queue.push_back(*tgid);
                    matched = true;
                }
            }
            if !matched {
                let world_ref = self.session.resolver.world();
                for (cid, ldef, kind) in world_ref.lookup_exact_symbol(dname) {
                    if kind == DefKind::Trait
                        && (cid == self.crate_id || world_ref.crate_reaches(cid, self.crate_id))
                    {
                        let gid = GlobalDefId {
                            crate_id: cid,
                            local_def: ldef,
                        };
                        if visited.insert(gid) {
                            queue.push_back(gid);
                        }
                    }
                }
            }
        }
        while let Some(td) = queue.pop_front() {
            for fdef in self.session.resolver.find_trait_assoc_item(
                td,
                method_name,
                true,
                self.session.overlay,
            ) {
                if self
                    .session
                    .resolver
                    .def_info(fdef, self.session.overlay)
                    .is_some_and(|i| i.kind == DefKind::Fn && i.has_self_param)
                {
                    let mut subst = FxHashMap::default();
                    subst.insert("Self".to_owned(), rty.clone());
                    return Some(crate::tier2::MethodProbeHit {
                        method_def: fdef,
                        trait_def: Some(td),
                        receiver_step_ty: rty.clone(),
                        subst,
                        ambiguous_defs: Vec::new(),
                    });
                }
            }
            if visited.len() < 16 {
                for sup in self.session.super_traits_cached(td) {
                    if visited.insert(sup) {
                        queue.push_back(sup);
                    }
                }
            }
        }
        None
    }
}

/// Extract the receiver parameter type (`Self`, `&Self`, `&mut Self`) for a shorthand `self`
/// method signature when called via UFCS (`Arc::clone(&x)`, `Pin::get_mut(self)`).
pub(super) fn extract_shorthand_self_param_ty(sig: &str) -> TypeExpr {
    let mut ty = TypeExpr::simple("Self");
    if let Some(fn_pos) = sig.find("fn ")
        && let Some(lp) = sig[fn_pos..].find('(')
    {
        let after = &sig[fn_pos + lp + 1..];
        let first = after.split([',', ')']).next().unwrap_or("").trim();
        if first.starts_with('&') {
            ty.is_ref = true;
            if first.contains("mut ") {
                ty.is_mut_ref = true;
            }
        }
    }
    ty
}

/// Recursively replace unbound trailing `A` allocator placeholders on sysroot/hashbrown
/// containers (`Vec<T, A>`, `Result<Vec<u8, A>, E>`, `Option<Arc<T, A>>`) with `Global`.
pub(super) fn scrub_sysroot_alloc_param(ty: &mut TypeExpr) {
    if matches!(
        ty.head_name(),
        Some(
            "Vec"
                | "VecDeque"
                | "Box"
                | "Arc"
                | "Rc"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
        )
    ) && let Some(last_arg) = ty.args.last_mut()
        && last_arg.path.len() == 1
        && !last_arg.is_global
        && last_arg.path[0] == "A"
    {
        *last_arg = TypeExpr::simple("Global");
    }
    for arg in &mut ty.args {
        scrub_sysroot_alloc_param(arg);
    }
    for (_, val) in &mut ty.assoc_bindings {
        scrub_sysroot_alloc_param(val);
    }
}

pub(super) fn builtin_from_str_err(ty_name: &str) -> Option<&'static str> {
    if crate::std_tables::is_int_prim(ty_name) {
        return Some("ParseIntError");
    }
    if crate::std_tables::is_float_prim(ty_name) {
        return Some("ParseFloatError");
    }
    match ty_name {
        "bool" => Some("ParseBoolError"),
        "char" => Some("ParseCharError"),
        "String" | "PathBuf" | "OsString" => Some("Infallible"),
        _ => None,
    }
}

pub(super) fn infer_primitive_or_trait_assoc(
    owner: &str,
    method: &str,
    param_tys: &[TypeExpr],
    expected: Option<&TypeExpr>,
) -> Option<TypeExpr> {
    let ref_str = || {
        let mut s = TypeExpr::simple("str");
        s.is_ref = true;
        s
    };
    match owner {
        "str" => match method {
            "trim" | "trim_start" | "trim_end" | "trim_left" | "trim_right" | "trim_matches"
            | "trim_start_matches" | "trim_end_matches" | "as_str" => Some(ref_str()),
            "strip_prefix" | "strip_suffix" => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![ref_str()];
                Some(o)
            }
            "split_once" | "rsplit_once" => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![TypeExpr::tuple(vec![ref_str(), ref_str()])];
                Some(o)
            }
            "to_owned" | "to_string" | "to_lowercase" | "to_uppercase" | "to_ascii_lowercase"
            | "to_ascii_uppercase" | "replace" | "replacen" | "repeat" => {
                Some(TypeExpr::simple("String"))
            }
            "as_bytes" => Some(TypeExpr::slice(TypeExpr::simple("u8"), true)),
            "len" => Some(TypeExpr::simple("usize")),
            "find" | "rfind" => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![TypeExpr::simple("usize")];
                Some(o)
            }
            "is_empty"
            | "is_ascii"
            | "starts_with"
            | "ends_with"
            | "contains"
            | "eq_ignore_ascii_case"
            | "is_char_boundary" => Some(TypeExpr::simple("bool")),
            "chars" => Some(wrap_impl_iterator(TypeExpr::simple("char"))),
            "bytes" => Some(wrap_impl_iterator(TypeExpr::simple("u8"))),
            "lines"
            | "split_whitespace"
            | "split_ascii_whitespace"
            | "split"
            | "rsplit"
            | "split_terminator"
            | "rsplit_terminator"
            | "split_inclusive"
            | "splitn"
            | "rsplitn"
            | "matches"
            | "rmatches" => Some(wrap_impl_iterator(ref_str())),
            "parse" => {
                let target = expected
                    .filter(|e| !contains_wildcard(e) && e.head_name() != Some("_"))
                    .cloned();
                let ok_ty = match target {
                    Some(ref e) if e.head_name() == Some("Result") && !e.args.is_empty() => {
                        e.args[0].clone()
                    }
                    Some(e) => e,
                    None => return None,
                };
                let err_ty = ok_ty
                    .head_name()
                    .and_then(builtin_from_str_err)
                    .map(TypeExpr::simple)
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut r = TypeExpr::simple("Result");
                r.args = vec![ok_ty, err_ty];
                Some(r)
            }
            _ => None,
        },
        "char" => match method {
            "from" | "to_ascii_lowercase" | "to_ascii_uppercase" => Some(TypeExpr::simple("char")),
            "from_u32" | "from_digit" => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![TypeExpr::simple("char")];
                Some(o)
            }
            "to_digit" => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![TypeExpr::simple("u32")];
                Some(o)
            }
            "encode_utf8" => Some(ref_str()),
            "to_string" => Some(TypeExpr::simple("String")),
            "len_utf8" | "len_utf16" => Some(TypeExpr::simple("usize")),
            m if m.starts_with("is_") => Some(TypeExpr::simple("bool")),
            _ => None,
        },
        "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64" | "u128"
        | "usize" => match method {
            "from" | "from_le_bytes" | "from_be_bytes" | "from_ne_bytes" | "from_le"
            | "from_be" | "to_le" | "to_be" | "abs" | "min" | "max" | "clamp" | "swap_bytes"
            | "reverse_bits" | "next_power_of_two" | "rotate_left" | "rotate_right" | "pow"
            | "div_euclid" | "rem_euclid" | "div_ceil" | "div_floor" | "next_multiple_of"
            | "midpoint" | "isqrt" | "to_ascii_lowercase" | "to_ascii_uppercase" => {
                Some(TypeExpr::simple(owner))
            }
            "abs_diff" | "unsigned_abs" => Some(TypeExpr::simple(match owner {
                "i8" => "u8",
                "i16" => "u16",
                "i32" => "u32",
                "i64" => "u64",
                "i128" => "u128",
                "isize" => "usize",
                _ => owner,
            })),
            "cast_signed" => Some(TypeExpr::simple(match owner {
                "u8" => "i8",
                "u16" => "i16",
                "u32" => "i32",
                "u64" => "i64",
                "u128" => "i128",
                "usize" => "isize",
                _ => owner,
            })),
            "cast_unsigned" => Some(TypeExpr::simple(match owner {
                "i8" => "u8",
                "i16" => "u16",
                "i32" => "u32",
                "i64" => "u64",
                "i128" => "u128",
                "isize" => "usize",
                _ => owner,
            })),
            "to_le_bytes" | "to_be_bytes" | "to_ne_bytes" => {
                let mut arr = TypeExpr::array(TypeExpr::simple("u8"), false);
                arr.array_len = match owner {
                    "i8" | "u8" => Some(1),
                    "i16" | "u16" => Some(2),
                    "i32" | "u32" => Some(4),
                    "i64" | "u64" => Some(8),
                    "i128" | "u128" => Some(16),
                    _ => None,
                };
                Some(arr)
            }
            "to_string" => Some(TypeExpr::simple("String")),
            "from_str_radix" => {
                let mut r = TypeExpr::simple("Result");
                r.args = vec![TypeExpr::simple(owner), TypeExpr::simple("ParseIntError")];
                Some(r)
            }
            "try_from" => {
                let mut r = TypeExpr::simple("Result");
                r.args = vec![TypeExpr::simple(owner), TypeExpr::simple("TryFromIntError")];
                Some(r)
            }
            "count_ones" | "count_zeros" | "leading_zeros" | "trailing_zeros" | "leading_ones"
            | "trailing_ones" | "ilog2" | "ilog10" | "ilog" => Some(TypeExpr::simple("u32")),
            m if m.starts_with("saturating_")
                || m.starts_with("wrapping_")
                || m.starts_with("strict_")
                || m.starts_with("unchecked_") =>
            {
                Some(TypeExpr::simple(owner))
            }
            m if m.starts_with("checked_") => {
                let mut o = TypeExpr::simple("Option");
                o.args = vec![TypeExpr::simple(owner)];
                Some(o)
            }
            m if m.starts_with("overflowing_")
                || m.starts_with("carrying_")
                || m.starts_with("borrowing_") =>
            {
                Some(TypeExpr::tuple(vec![
                    TypeExpr::simple(owner),
                    TypeExpr::simple("bool"),
                ]))
            }
            m if m.starts_with("is_") => Some(TypeExpr::simple("bool")),
            "eq_ignore_ascii_case" => Some(TypeExpr::simple("bool")),
            _ => None,
        },
        "f32" | "f64" => match method {
            "from" | "from_bits" | "from_le_bytes" | "from_be_bytes" | "from_ne_bytes" | "abs"
            | "floor" | "ceil" | "round" | "trunc" | "fract" | "sqrt" | "min" | "max" | "clamp"
            | "powf" | "powi" | "sin" | "cos" | "tan" | "exp" | "ln" | "log2" | "log10"
            | "copysign" | "mul_add" | "recip" | "signum" | "midpoint" => {
                Some(TypeExpr::simple(owner))
            }
            "to_bits" => Some(TypeExpr::simple(if owner == "f32" { "u32" } else { "u64" })),
            "to_string" => Some(TypeExpr::simple("String")),
            m if m.starts_with("is_") => Some(TypeExpr::simple("bool")),
            _ => None,
        },
        "bool" => match method {
            "then_some" => {
                let inner = param_tys
                    .get(1)
                    .or_else(|| param_tys.first())
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut o = TypeExpr::simple("Option");
                o.args = vec![inner];
                Some(o)
            }
            "then" => {
                let inner = param_tys
                    .first()
                    .and_then(TypeExpr::callable_output)
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let mut o = TypeExpr::simple("Option");
                o.args = vec![inner];
                Some(o)
            }
            _ => None,
        },
        "AtomicUsize" | "AtomicIsize" | "AtomicBool" | "AtomicU8" | "AtomicI8" | "AtomicU16"
        | "AtomicI16" | "AtomicU32" | "AtomicI32" | "AtomicU64" | "AtomicI64" | "AtomicPtr"
            if method == "new" =>
        {
            Some(TypeExpr::simple(owner))
        }
        "ToOwned" if method == "to_owned" => param_tys
            .first()
            .map(|a| builtin_to_owned_type(a).unwrap_or_else(|| unref_ty(a))),
        "ToString" if method == "to_string" => Some(TypeExpr::simple("String")),
        "Clone" if method == "clone" => param_tys.first().map(unref_ty),
        "Deref" if method == "deref" => param_tys.first().and_then(|a| {
            let mut d = builtin_deref_step(&unref_ty(a))?;
            d.is_ref = true;
            Some(d)
        }),
        "Into" if method == "into" => expected
            .filter(|e| !contains_wildcard(e) && e.head_name() != Some("_"))
            .cloned(),
        _ => None,
    }
}

/// Canonical `core::sync::atomic::Atomic*` inherent methods when `atomic_int_ptr_sized!`
/// macro impls are absent from the sysroot shard (`AtomicUsize`, `AtomicIsize`, `AtomicBool`, ...).
pub(super) fn try_infer_atomic_method(
    owner: &str,
    method: &str,
    recv_ty: &TypeExpr,
) -> Option<TypeExpr> {
    let elem = match owner {
        "AtomicUsize" => TypeExpr::simple("usize"),
        "AtomicIsize" => TypeExpr::simple("isize"),
        "AtomicBool" => TypeExpr::simple("bool"),
        "AtomicU8" => TypeExpr::simple("u8"),
        "AtomicI8" => TypeExpr::simple("i8"),
        "AtomicU16" => TypeExpr::simple("u16"),
        "AtomicI16" => TypeExpr::simple("i16"),
        "AtomicU32" => TypeExpr::simple("u32"),
        "AtomicI32" => TypeExpr::simple("i32"),
        "AtomicU64" => TypeExpr::simple("u64"),
        "AtomicI64" => TypeExpr::simple("i64"),
        "AtomicPtr" => {
            let mut inner = recv_ty
                .args
                .first()
                .cloned()
                .unwrap_or_else(|| TypeExpr::simple("_"));
            inner.push_outer_wrapper(crate::sig::OuterWrapper::MutablePtr);
            inner
        }
        _ => return None,
    };
    match method {
        "load" | "swap" | "into_inner" | "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_nand"
        | "fetch_or" | "fetch_xor" | "fetch_max" | "fetch_min" | "fetch_not" => Some(elem),
        "store" => Some(TypeExpr::simple("()")),
        "get_mut" => {
            let mut r = elem;
            r.is_ref = true;
            r.is_mut_ref = true;
            Some(r)
        }
        "as_ptr" => {
            let mut p = elem;
            p.push_outer_wrapper(crate::sig::OuterWrapper::MutablePtr);
            Some(p)
        }
        "compare_exchange" | "compare_exchange_weak" | "fetch_update" => {
            let mut res = TypeExpr::simple("Result");
            res.args = vec![elem.clone(), elem];
            Some(res)
        }
        _ => None,
    }
}

/// Rust-analyzer compatible parameter-name inlay hint suppression heuristics:
/// skip noisy hints when the argument expression or single-parameter callee name already
/// communicates the parameter name (`foo(foo)`, `strip_suffix(suffix)`, `foo(bar.clone())`,
/// `foo(PARAM)`, `foo(param_end)`, `baz(a.d.e)`, `enum_fn(CompletionKind::Keyword)`).
pub(super) fn should_hide_param_hint(
    arg_text: &str,
    clean_param: &str,
    clean_fn_name: &str,
    is_unary_call: bool,
    param_ty: &TypeExpr,
) -> bool {
    let param_lower = clean_param.to_ascii_lowercase();

    // 1. Unary call heuristics (NEVER hide when there are multiple params!).
    if is_unary_call {
        // Common unary callback/fixture parameter names (`ra_fixture*`, `map(f)`, `filter(predicate)`).
        if param_lower.starts_with("ra_fixture")
            || (clean_fn_name == "map" && param_lower == "f")
            || (clean_fn_name == "filter" && param_lower == "predicate")
        {
            return true;
        }
        // Parameter name equals function name or is an `_`-delimited suffix of function name
        // (`foo(foo)`, `param_with_underscore(with_underscore)`, `strip_suffix(suffix)`,
        // while keeping `stripsuffix(suffix)` visible!).
        let fn_lower = clean_fn_name.to_ascii_lowercase();
        if !fn_lower.is_empty()
            && (fn_lower == param_lower || fn_lower.ends_with(&format!("_{param_lower}")))
        {
            return true;
        }
    }

    // 2. Peel reference / deref / cast / trivial adapter wrappers on the argument expression!
    let mut s = arg_text.trim();
    // Unary `!` (`!PARAM`) intentionally breaks self-evidence (`foo(!PARAM)` -> hint `param`).
    if s.starts_with('!') {
        return false;
    }
    loop {
        if let Some(rest) = s.strip_prefix("&mut ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix('&') {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix('*') {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("mut ") {
            s = rest.trim_start();
        } else {
            break;
        }
    }
    // Strip trailing ` as ...` cast (`param as _`).
    if let Some((lhs, _)) = s.split_once(" as ") {
        s = lhs.trim();
    }
    // Look through `.clone()`, `.as_ref()`, `.as_mut()`, `.deref()`, `.to_owned()`, `.to_string()`, `.into()`!
    loop {
        let mut stripped = false;
        for suf in [
            ".clone()",
            ".as_ref()",
            ".as_mut()",
            ".deref()",
            ".deref_mut()",
            ".to_owned()",
            ".to_string()",
            ".into()",
        ] {
            if let Some(rest) = s.strip_suffix(suf) {
                s = rest.trim_end();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    // Strip trailing empty macro parens (`param!()` -> `param`).
    if let Some(rest) = s
        .strip_suffix("!()")
        .or_else(|| s.strip_suffix("![]"))
        .or_else(|| s.strip_suffix("!{}"))
    {
        s = rest.trim_end();
    }

    // 3. Field chain `a.d.e` matches underscore-separated param `a_d_e` (exact segment match!).
    if s.contains('.')
        && !s.contains('(')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        let dotted = s.replace('.', "_").to_ascii_lowercase();
        if dotted == param_lower {
            return true;
        }
    }

    // 4. Enum variant (`CompletionKind::Keyword`) OR struct literal (`FileId {}`) matching
    // parameter's snake_case name (`completion_kind`, `file_id`)!
    if let Some((enum_path, _variant)) = s.rsplit_once("::") {
        let enum_head = enum_path.rsplit("::").next().unwrap_or(enum_path).trim();
        let enum_snake = camel_to_snake(enum_head);
        if !enum_snake.is_empty() && enum_snake == param_lower {
            return true;
        }
        if let Some(pty_head) = param_ty.head_name()
            && pty_head == enum_head
            && camel_to_snake(pty_head) == param_lower
        {
            return true;
        }
    }
    if let Some(brace) = s.find('{')
        && s.ends_with('}')
    {
        let struct_path = s[..brace].trim();
        let struct_head = struct_path
            .rsplit("::")
            .next()
            .unwrap_or(struct_path)
            .trim();
        let struct_snake = camel_to_snake(struct_head);
        if !struct_snake.is_empty() && struct_snake == param_lower {
            return true;
        }
    }

    // 5. Simple identifier / field tail / path tail word-boundary comparison (case-insensitive):
    // matches `param`, `PARAM`, `param_end`, `start_param`, `self.id`, `r#loop`, `loop_level`
    // while NOT matching `param2` or `param_eter2` or literals `0xa_b`!
    let tail = s
        .rsplit(['.', ':'])
        .next()
        .unwrap_or(s)
        .trim_start_matches("r#")
        .trim_matches('_');
    if tail.is_empty()
        || tail.as_bytes()[0].is_ascii_digit()
        || !tail.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return false;
    }
    let tail_lower = tail.to_ascii_lowercase();
    tail_lower == param_lower
        || tail_lower.starts_with(&format!("{param_lower}_"))
        || tail_lower.ends_with(&format!("_{param_lower}"))
}

pub(super) fn camel_to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, ch) in s.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// Inspect a function's raw signature text and return a per-parameter boolean marking
/// destructured non-identifier parameter patterns (e.g. `fn f((a, b): (u32, u32))`,
/// `fn g(Foo { x }: Foo)`) that must NOT emit parameter-name inlay hints.
pub(super) fn extract_non_ident_param_slots(sig: &str, is_method_call: bool) -> Vec<bool> {
    let Some(fn_pos) = sig.find("fn ") else {
        return Vec::new();
    };
    let rest = &sig[fn_pos + 3..];
    let Some(open_p) = rest.find('(') else {
        return Vec::new();
    };
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    let mut close_p = None;
    for (i, &b) in bytes.iter().enumerate().skip(open_p) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    close_p = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end_p) = close_p else {
        return Vec::new();
    };
    let inner = &rest[open_p + 1..end_p];
    let mut slots = Vec::new();
    let mut start = 0usize;
    let mut pd = 0i32;
    let mut bd = 0i32;
    let mut cd = 0i32;
    let mut ad = 0i32;
    let mut parts: Vec<&str> = Vec::new();
    for (i, &b) in inner.as_bytes().iter().enumerate() {
        match b {
            b'(' => pd += 1,
            b')' => pd -= 1,
            b'[' => bd += 1,
            b']' => bd -= 1,
            b'{' => cd += 1,
            b'}' => cd -= 1,
            b'<' => ad += 1,
            b'>' => ad = (ad - 1).max(0),
            b',' if pd == 0 && bd == 0 && cd == 0 && ad == 0 => {
                parts.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < inner.len() {
        let tail = inner[start..].trim();
        if !tail.is_empty() {
            parts.push(tail);
        }
    }
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        // Skip shorthand `&self` / `&mut self` / `self` on method calls (matches `params` slice).
        let is_self =
            idx == 0 && !part.contains(':') && (part.ends_with("self") && !part.ends_with("Self"));
        if is_self {
            if !is_method_call {
                slots.push(false);
            }
            continue;
        }
        if is_method_call
            && idx == 0
            && part
                .split(':')
                .next()
                .is_some_and(|p| p.trim().ends_with("self"))
        {
            continue;
        }
        let pat = part.split(':').next().unwrap_or("").trim();
        let is_non_ident = pat.contains(['(', '[', '{', ',', '@']) || pat.contains("::");
        slots.push(is_non_ident);
    }
    slots
}

/// Extract explicit lifetime arguments (`'static`, `'_`, `'a`) from a callee `PATH_EXPR`'s
/// `GENERIC_ARG_LIST` (e.g. `S::<'static>(...)` -> `["'static"]`).
pub(super) fn extract_callee_lifetime_args(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    callee_node: u32,
) -> Option<Vec<String>> {
    let path_node = tree.find_child(callee_node, SyntaxKind::PATH)?;
    let seg = tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)?;
    let gal = tree.find_child(seg, SyntaxKind::GENERIC_ARG_LIST)?;
    let mut out = Vec::new();
    for c in tree.child_nodes(gal) {
        if tree.nodes[c as usize].kind == SyntaxKind::LIFETIME_ARG {
            let txt = tree.node_text(src, c).trim();
            if txt.starts_with('\'') {
                out.push(txt.to_owned());
            }
        }
    }
    Some(out)
}

/// Extract the raw return type slice after top-level `->` from a function signature string
/// (stopping before `where` or `{`).
pub(super) fn extract_raw_fn_ret_type(sig: &str) -> Option<&str> {
    let bytes = sig.as_bytes();
    let mut paren = 0i32;
    let mut angle = 0i32;
    let mut seen_params = false;
    let mut arrow_end = None;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                if angle == 0 {
                    seen_params = true;
                }
                paren += 1;
            }
            b')' => paren = (paren - 1).max(0),
            b'<' if paren == 0 => angle += 1,
            b'>' if paren == 0 => angle = (angle - 1).max(0),
            b'-' if seen_params && paren == 0 && angle == 0 && bytes.get(i + 1) == Some(&b'>') => {
                arrow_end = Some(i + 2);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let rest = sig[arrow_end?..].trim();
    // Stop before top-level `where` or `{` or `;`.
    let rbytes = rest.as_bytes();
    let mut r_paren = 0i32;
    let mut r_angle = 0i32;
    let mut end = rest.len();
    let mut j = 0usize;
    while j < rbytes.len() {
        match rbytes[j] {
            b'-' if rbytes.get(j + 1) == Some(&b'>') => {
                j += 2;
                continue;
            }
            b'(' => r_paren += 1,
            b')' => r_paren = (r_paren - 1).max(0),
            b'<' => r_angle += 1,
            b'>' => r_angle = (r_angle - 1).max(0),
            b'{' | b';' if r_paren == 0 && r_angle == 0 => {
                end = j;
                break;
            }
            b'w' if r_paren == 0
                && r_angle == 0
                && rest[j..].starts_with("where")
                && (j == 0 || !rbytes[j - 1].is_ascii_alphanumeric())
                && rbytes
                    .get(j + 5)
                    .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_') =>
            {
                end = j;
                break;
            }
            _ => {}
        }
        j += 1;
    }
    let trimmed = rest[..end].trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Extract the qualified container type before the final `::method` in a turbofish constructor
/// call (`Vec::<Box<&(dyn Display + Sync)>>::new` -> `"Vec<Box<&(dyn Display + Sync)>>"`).
pub(super) fn extract_qualified_turbofish_self_type(raw_callee: &str) -> Option<String> {
    let bytes = raw_callee.as_bytes();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut last_sep = None;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b':' if angle == 0 && paren == 0 && bytes[i + 1] == b':' => {
                // Skip `::<` turbofish separator; only record `::ident` separator.
                if bytes.get(i + 2) != Some(&b'<') {
                    last_sep = Some(i);
                }
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    let sep = last_sep?;
    let prefix = raw_callee[..sep].trim();
    if prefix.is_empty() {
        return None;
    }
    Some(prefix.replace("::<", "<"))
}

impl<'a, 'r> FnInferCtx<'a, 'r> {
    /// General associated-type normalization for any callee/impl/ADT generic parameter projection
    /// `P::Assoc` (e.g. `I::IntoIter` on `tokio_stream::iter`, `T::Future` on `Spawn::call`,
    /// `I::GenericArgs` on `TyKind::Adt`, `B::Data` / `B::Error` on `http_body::Body`, `F::Output`)
    /// using the declaring item's trait bounds, `rustc_next_trait_solver`, and a direct matching
    /// impl fallback that preserves exact `(crate_id, owner_mod)` origin on every normalized type.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn normalize_param_assoc_via_bounds(
        &mut self,
        prefix: &str,
        assoc: &str,
        bound_ty: &TypeExpr,
        peeled: &TypeExpr,
        subst: &FxHashMap<String, TypeExpr>,
        impl_parent: Option<GlobalDefId>,
        callee_generics: Option<(&crate::sig::ParsedGenerics, u16, u32)>,
    ) -> Option<TypeExpr> {
        let mut cand_bounds: Vec<(crate::sig::ParsedTraitBound, u16, u32, Vec<String>)> =
            Vec::new();

        let push_generics_bounds =
            |pg: &crate::sig::ParsedGenerics,
             sc: u16,
             sm: u32,
             out: &mut Vec<(crate::sig::ParsedTraitBound, u16, u32, Vec<String>)>| {
                for gp in &pg.type_params {
                    if gp.name == prefix {
                        for b in &gp.bounds {
                            if !b.trait_path.is_empty() {
                                out.push((b.clone(), sc, sm, Vec::new()));
                            }
                        }
                    }
                }
                for wp in &pg.where_preds {
                    if !wp.bounded_ty.is_global
                        && wp.bounded_ty.path.len() == 1
                        && wp.bounded_ty.path[0] == prefix
                        && wp.bounded_ty.effective_outer_wrapper() == crate::sig::OuterWrapper::None
                    {
                        for b in &wp.bounds {
                            if !b.trait_path.is_empty() {
                                out.push((b.clone(), sc, sm, Vec::new()));
                            }
                        }
                    }
                }
            };

        if let Some((pg, sc, sm)) = callee_generics {
            push_generics_bounds(pg, sc, sm, &mut cand_bounds);
        }
        if let Some(pid) = impl_parent
            && let Some(pinfo) = self.session.resolver.def_info(pid, self.session.overlay)
        {
            match pinfo.kind {
                DefKind::Impl => {
                    let fimpl = parse_full_impl(&pinfo.signature);
                    push_generics_bounds(
                        &fimpl.generics,
                        pid.crate_id,
                        pinfo.owner_mod,
                        &mut cand_bounds,
                    );
                }
                DefKind::Trait => {
                    let thdr = crate::sig::parse_trait_header(&pinfo.signature);
                    push_generics_bounds(
                        &thdr.generics,
                        pid.crate_id,
                        pinfo.owner_mod,
                        &mut cand_bounds,
                    );
                }
                DefKind::Struct | DefKind::Enum | DefKind::Union => {
                    let (pg, _) = parse_adt_generics_and_tuple_fields(&pinfo.signature);
                    push_generics_bounds(&pg, pid.crate_id, pinfo.owner_mod, &mut cand_bounds);
                }
                _ => {}
            }
        }
        if let Some(pbs) = self.param_env.bounds_by_param.get(prefix) {
            for b in pbs {
                if !b.trait_path.is_empty() {
                    cand_bounds.push((
                        b.clone(),
                        self.crate_id,
                        self.from_mod,
                        self.inline_path.clone(),
                    ));
                }
            }
        }
        if cand_bounds.is_empty() {
            return None;
        }

        let mut tried_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
        for (b, sc, sm, ipath) in cand_bounds {
            // Direct associated-type equality in the bound itself (`T: Trait<Assoc = Concrete>`).
            if let Some((_, rhs)) = b.assoc_bindings.iter().find(|(k, _)| k == assoc) {
                let mut stamped = rhs.clone();
                if (sc, sm) != (self.crate_id, self.from_mod) {
                    stamped.stamp_origin_with(sc, sm, &|n| subst.contains_key(n));
                }
                return Some(stamped.substitute_params(subst));
            }
            let bsegs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
            let tr_hits =
                self.session
                    .resolve_path_cached(sc, sm, &ipath, None, &bsegs, b.is_global);
            let Some(tr_gid) = tr_hits.into_iter().find(|&g| {
                self.session.resolver.def_kind(g, self.session.overlay) == Some(DefKind::Trait)
            }) else {
                continue;
            };
            // Walk `tr_gid` and its supertraits to locate the exact trait declaring `type <assoc>`.
            let mut owner_tr_opt: Option<GlobalDefId> = None;
            let mut vis: FxHashSet<GlobalDefId> = FxHashSet::default();
            let mut q: std::collections::VecDeque<GlobalDefId> = std::collections::VecDeque::new();
            vis.insert(tr_gid);
            q.push_back(tr_gid);
            while let Some(cur) = q.pop_front() {
                let has_assoc = self
                    .session
                    .resolver
                    .direct_children_fast(cur, self.session.overlay)
                    .into_iter()
                    .any(|ch| {
                        self.session
                            .resolver
                            .def_info(ch, self.session.overlay)
                            .is_some_and(|ci| {
                                ci.kind == DefKind::TypeAlias && strip_raw_ident(&ci.name) == assoc
                            })
                    });
                if has_assoc {
                    owner_tr_opt = Some(cur);
                    break;
                }
                for sup in self.session.super_traits_cached(cur) {
                    if vis.len() < 12 && vis.insert(sup) {
                        q.push_back(sup);
                    }
                }
            }
            let Some(owner_tr_gid) = owner_tr_opt else {
                continue;
            };
            if !tried_traits.insert(owner_tr_gid) {
                continue;
            }
            let Some(owner_info) = self
                .session
                .resolver
                .def_info(owner_tr_gid, self.session.overlay)
            else {
                continue;
            };
            let owner_tr_name = strip_raw_ident(&owner_info.name).to_owned();
            if owner_tr_name.is_empty() {
                continue;
            }

            // Substitute trait generic args (e.g. `Service<Request>` with `Request = &str`).
            let subst_trait_args: Vec<TypeExpr> = b
                .args
                .iter()
                .map(|a| {
                    let mut sa = a.clone();
                    if (sc, sm) != (self.crate_id, self.from_mod) {
                        sa.stamp_origin_with(sc, sm, &|n| subst.contains_key(n));
                    }
                    sa.substitute_params(subst)
                })
                .collect();

            // 1. Primary path: `ra-ap-rustc_next_trait_solver` `<BoundTy as OwnerTrait<Args>>::Assoc`.
            //    Try `bound_ty` first (preserves `&Vec<T>: IntoIterator`), then `peeled` if distinct.
            let tid = self.session.intern_trait(owner_tr_gid);
            if !self.session.world.trait_forbids_assoc_types(tid) {
                self.session.ensure_trait_assoc(tid, assoc);
                let extra_wargs: Vec<rsym_ty::world::WorldArg> = if owner_tr_gid == tr_gid {
                    subst_trait_args
                        .iter()
                        .map(|a| {
                            rsym_ty::world::WorldArg::Ty(self.session.lower_type_expr(
                                self.crate_id,
                                self.from_mod,
                                &self.inline_path,
                                self.enclosing_item,
                                a,
                                &self.param_env.type_params,
                            ))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let candidates: [&TypeExpr; 2] = [bound_ty, peeled];
                for (ci, cand_ty) in candidates.iter().enumerate() {
                    if ci == 1 && *cand_ty == bound_ty {
                        continue;
                    }
                    let mut heads = Vec::new();
                    collect_type_heads(cand_ty, &mut heads);
                    if heads.is_empty() {
                        continue;
                    }
                    self.session
                        .ensure_impls_loaded(tid, &owner_tr_name, &heads, 0);
                    let wty = self.session.lower_type_expr(
                        self.crate_id,
                        self.from_mod,
                        &self.inline_path,
                        self.enclosing_item,
                        cand_ty,
                        &self.param_env.type_params,
                    );
                    if let Some(out) = self.session.normalize_assoc_ty(
                        &self.param_env.world_clauses,
                        &wty,
                        tid,
                        assoc,
                        &extra_wargs,
                        &self.param_env.param_names,
                    ) {
                        return Some(out);
                    }
                }
            }

            // 2. Sound direct-impl fallback (handles concrete types carrying unresolved local
            //    placeholder params such as `Mock<T, U>` in `let (mut svc, _) = mock::spawn();`
            //    where `T`/`U` lower to `WorldTy::Error` in the solver): if a unique reachable
            //    `impl OwnerTrait for BoundHead` defines `type <assoc> = RHS`, unify & stamp origin!
            let Some(head) = peeled.head_name() else {
                continue;
            };
            if head.is_empty() || head == "_" || head == "(tuple)" {
                continue;
            }
            let bound_adt_gid = self
                .session
                .resolve_type_cached(
                    self.crate_id,
                    self.from_mod,
                    &self.inline_path,
                    self.enclosing_item,
                    peeled,
                )
                .map(|(_, u)| u);
            let tr_key = rsym_store::hash64_str(&owner_tr_name);
            let mut matched_impls: Vec<(GlobalDefId, String, u32)> = Vec::new();
            if let Some(ov) = self.session.overlay {
                for of in ov.all_files() {
                    if !self.session.is_overlay_file_active(of) {
                        continue;
                    }
                    for imp in &of.impls {
                        if !imp.is_inherent
                            && imp.self_type_head == head
                            && imp.trait_head.as_deref() == Some(owner_tr_name.as_str())
                            && self.session.resolver.is_overlay_impl_cfg_active(of, imp)
                        {
                            matched_impls.push((
                                of.global_def_id(imp.overlay_def_idx),
                                imp.signature.clone(),
                                of.owning_mod,
                            ));
                        }
                    }
                }
            }
            let world_ref = self.session.resolver.world();
            for fp in crate::tier2::helpers::self_ty_fps_for_head(head)
                .into_iter()
                .flatten()
            {
                for rec in world_ref.impls_for_self_ty(fp) {
                    if rec.trait_key != tr_key
                        || !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                        || !world_ref.crate_reaches(rec.crate_idx(), self.crate_id)
                    {
                        continue;
                    }
                    let icid = rec.crate_idx();
                    let ldef = rec.local_def_id();
                    let Some(sh) = self.session.resolver.cache().get_shard(icid) else {
                        continue;
                    };
                    let view = sh.view();
                    let Some(idef) = view.defs().get(ldef as usize) else {
                        continue;
                    };
                    let (_, isig) = view.def_sig(idef);
                    let imod = crate::resolver::Resolver::def_owner_mod_fast(&view, ldef);
                    matched_impls.push((
                        GlobalDefId {
                            crate_id: icid,
                            local_def: ldef,
                        },
                        isig.to_owned(),
                        imod,
                    ));
                }
            }
            let mut resolved_rhs: Option<TypeExpr> = None;
            let mut ambig = false;
            for (igid, isig, imod) in matched_impls {
                let hdr = crate::sig::parse_impl_header(&isig);
                if hdr.is_negative {
                    continue;
                }
                if let Some(ref tp) = hdr.trait_path {
                    let tsegs: Vec<&str> = tp.iter().map(String::as_str).collect();
                    let rt = self.session.resolve_path_cached(
                        igid.crate_id,
                        imod,
                        &[],
                        None,
                        &tsegs,
                        hdr.trait_is_global,
                    );
                    if !rt.is_empty() && !rt.contains(&owner_tr_gid) {
                        continue;
                    }
                }
                if let Some(badt) = bound_adt_gid
                    && !hdr.self_type_path.is_empty()
                {
                    let ssegs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                    let rs = self.session.resolve_path_cached(
                        igid.crate_id,
                        imod,
                        &[],
                        None,
                        &ssegs,
                        hdr.self_type_is_global,
                    );
                    if !rs.is_empty()
                        && !rs
                            .iter()
                            .any(|&d| d == badt || self.session.unwrap_type_alias_cached(d) == badt)
                    {
                        continue;
                    }
                }
                let mut assoc_child_rhs: Option<(GlobalDefId, u32, TypeExpr)> = None;
                for ch in self
                    .session
                    .resolver
                    .direct_children_fast(igid, self.session.overlay)
                {
                    if let Some(ci) = self.session.resolver.def_info(ch, self.session.overlay)
                        && ci.kind == DefKind::TypeAlias
                        && strip_raw_ident(&ci.name) == assoc
                        && let Some(rhs) = parse_type_alias_target(&ci.signature)
                    {
                        assoc_child_rhs = Some((ch, ci.owner_mod, rhs));
                        break;
                    }
                }
                let Some((ch_gid, ch_mod, mut rhs)) = assoc_child_rhs else {
                    continue;
                };
                let fimpl = parse_full_impl(&isig);
                let iparams: FxHashSet<String> = fimpl
                    .generics
                    .type_params
                    .iter()
                    .map(|gp| gp.name.clone())
                    .collect();
                let mut isubst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                if let Some(ref iself) = fimpl.self_ty {
                    unify_type_pattern(iself, peeled, &iparams, &mut isubst);
                }
                if owner_tr_gid == tr_gid
                    && let Some(ref itrait) = fimpl.trait_ty
                {
                    for (pat_a, act_a) in itrait.args.iter().zip(subst_trait_args.iter()) {
                        unify_type_pattern(pat_a, act_a, &iparams, &mut isubst);
                    }
                }
                if (ch_gid.crate_id, ch_mod) != (self.crate_id, self.from_mod) {
                    rhs.stamp_origin_with(ch_gid.crate_id, ch_mod, &|n| {
                        n == "Self" || iparams.contains(n)
                    });
                }
                let mut out = rhs.substitute_params(&isubst);
                out = out.substitute_self(peeled);
                if resolved_rhs.is_some() {
                    ambig = true;
                    break;
                }
                resolved_rhs = Some(out);
            }
            if !ambig && let Some(out) = resolved_rhs {
                return Some(out);
            }
        }
        None
    }
}
