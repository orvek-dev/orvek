//! Signature Help (`textDocument/signatureHelp`) for function/method/closure/indirect calls,
//! tuple-struct patterns, struct records, generic argument lists, and tuples.

use super::*;

#[derive(Clone, Copy)]
struct GenericArgsHelp {
    owner_ident_byte: u32,
    is_method_call: bool,
    active_comma_idx: u32,
    typed_has_lifetime: bool,
    in_type_bound: bool,
}

impl NavEngine {
    /// Resolve call-site signature help at `byte_offset`, returning `None` when not inside a
    /// call argument list or when the callee cannot be semantically verified (never FST guesses).
    pub fn signature_help_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<SignatureHelpInfo>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.signature_help_with_overlay_cache(
            file,
            byte_offset,
            src_override,
            overlay,
            &mut loc_cache,
        )
    }

    pub fn signature_help_with_overlay_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<SignatureHelpInfo>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                self.signature_help_in_source_inner(
                    SourcePosCtx {
                        crate_id,
                        file_id,
                        resolved_path,
                        src,
                        byte_offset,
                        overlay: eff_overlay,
                    },
                    loc_cache,
                    0,
                )
            },
        )
    }

    fn signature_help_in_source_inner(
        &self,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
        macro_unwrap_depth: u8,
    ) -> io::Result<Option<SignatureHelpInfo>> {
        let SourcePosCtx {
            crate_id,
            file_id,
            src,
            byte_offset,
            overlay,
            ..
        } = pos;
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            overlay,
        );
        let ast = NavAstCtx {
            tree: &tree,
            crate_id,
            file_id,
            src,
            overlay,
        };
        let result = self.signature_help_in_tree(ast, byte_offset, loc_cache)?;
        if result.is_some() {
            return Ok(result);
        }
        if macro_unwrap_depth < 3
            && let Some(unwrapped) = Self::try_unwrap_macro_source_at(&tree, src, byte_offset)
        {
            return self.signature_help_in_source_inner(
                pos.with_src(&unwrapped),
                loc_cache,
                macro_unwrap_depth + 1,
            );
        }
        Ok(None)
    }

    fn signature_help_in_tree(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<SignatureHelpInfo>> {
        let Some(ctx) = find_innermost_sig_help_ctx(ast.tree, ast.src, byte_offset) else {
            return Ok(None);
        };
        match ctx {
            SigHelpCtx::TupleStructPat {
                pat_nid,
                active_parameter,
                ..
            } => Ok(self.signature_help_for_tuple_struct_pat(
                ast,
                pat_nid,
                active_parameter,
                loc_cache,
            )),
            SigHelpCtx::RecordFields {
                record_nid,
                field_list_nid,
                ..
            } => Ok(self.signature_help_for_record(
                ast,
                byte_offset,
                record_nid,
                field_list_nid,
                loc_cache,
            )),
            SigHelpCtx::GenericArgs {
                owner_ident_byte,
                is_method_call,
                active_comma_idx,
                typed_has_lifetime,
                in_type_bound,
                ..
            } => Ok(self.signature_help_for_generics(
                ast,
                GenericArgsHelp {
                    owner_ident_byte,
                    is_method_call,
                    active_comma_idx,
                    typed_has_lifetime,
                    in_type_bound,
                },
                loc_cache,
            )),
            SigHelpCtx::TupleExprOrPat {
                tuple_nid,
                is_pat,
                active_parameter,
                ..
            } => Ok(self.signature_help_for_tuple(
                ast.tree,
                ast.src,
                byte_offset,
                tuple_nid,
                is_pat,
                active_parameter,
            )),
            SigHelpCtx::CallArgList {
                call_nid,
                is_method_call,
                active_parameter,
                ..
            } => self.signature_help_for_call(
                ast,
                call_nid,
                is_method_call,
                active_parameter,
                loc_cache,
            ),
        }
    }

    fn signature_help_for_call(
        &self,
        ast: NavAstCtx<'_>,
        call_nid: u32,
        is_method_call: bool,
        active_parameter: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<SignatureHelpInfo>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let (target_id, call_trait_def, call_subst): (
            GlobalDefId,
            Option<GlobalDefId>,
            FxHashMap<String, TypeExpr>,
        ) = if is_method_call {
            let Some(name_ref) = tree.find_child(call_nid, SyntaxKind::NAME_REF) else {
                return Ok(None);
            };
            let Some(method_tok) = tree.first_ident_tok(name_ref) else {
                return Ok(None);
            };
            let method_tok_start = tree.tokens[method_tok as usize].byte_start;
            let Some(t2) = self.analyze_fn_at_cursor(
                tree,
                crate_id,
                file_id,
                src,
                method_tok_start,
                method_tok_start,
                overlay,
            ) else {
                return Ok(None);
            };
            // Zero-lie policy: ONLY accept verified Tier 2 method probe hits (never FST guesses!).
            match t2.method_calls.get(&method_tok_start) {
                Some((_, Some(hit))) => (hit.method_def, hit.trait_def, hit.subst.clone()),
                _ => return Ok(None),
            }
        } else {
            // Regular `CALL_EXPR`: first child node is the callee expression (typically `PATH_EXPR`
            // or a parenthesized inline closure `(|a: i32| ...)(1)` or call returning `impl Fn(...)`).
            let Some(callee_nid) = tree.child_nodes(call_nid).next() else {
                return Ok(None);
            };
            // Inline closure call `(|a: Point| a.y)(v)`?
            let mut inner_callee = callee_nid;
            while tree.nodes[inner_callee as usize].kind == SyntaxKind::PAREN_EXPR {
                let Some(next) = tree.child_nodes(inner_callee).next() else {
                    break;
                };
                inner_callee = next;
            }
            if tree.nodes[inner_callee as usize].kind == SyntaxKind::CLOSURE_EXPR {
                let c_off = tree.nodes[inner_callee as usize].byte_start;
                let t2_opt =
                    self.analyze_fn_at_cursor(tree, crate_id, file_id, src, c_off, c_off, overlay);
                let c_ty = t2_opt.as_ref().and_then(|t2| t2.cursor_expr_ty.as_ref());
                return Ok(self.build_closure_signature_help_rich(
                    ast,
                    inner_callee,
                    c_ty,
                    active_parameter,
                ));
            }

            // Chained call expression returning `impl Fn(...) -> ...` (e.g. `take(2)(|)`).
            if matches!(
                tree.nodes[inner_callee as usize].kind,
                SyntaxKind::CALL_EXPR | SyntaxKind::METHOD_CALL_EXPR
            ) {
                if let Some(sh) =
                    self.signature_help_for_indirect_call(ast, inner_callee, active_parameter)
                {
                    return Ok(Some(sh));
                }
                return Ok(None);
            }

            let Some(callee_tok) = find_callee_path_ident_tok(tree, callee_nid) else {
                return Ok(None);
            };
            let callee_tok_start = tree.tokens[callee_tok as usize].byte_start;

            // Local closure / fn-pointer / generic `F: FnOnce(...)` / fn-def ref (`let bar = &&foo; bar()`).
            let mut resolved_fn_ref_tok: Option<u32> = None;
            if let Some(local) = resolve_local_in_tree(tree, src, callee_tok_start) {
                let t2_opt = self.analyze_fn_at_cursor(
                    tree,
                    crate_id,
                    file_id,
                    src,
                    callee_tok_start,
                    callee_tok_start,
                    overlay,
                );
                let local_ty = t2_opt
                    .as_ref()
                    .and_then(|t2| t2.cursor_local.as_ref().map(|(_, ty, _, _)| ty));
                if let Some(closure_nid) = find_local_closure_init(tree, local.decl_start) {
                    return Ok(self.build_closure_signature_help_rich(
                        ast,
                        closure_nid,
                        local_ty,
                        active_parameter,
                    ));
                }
                // `let bar = &&&&&foo; bar()` -> unwrap `&` refs back to `foo`'s fn def!
                if let Some(ref_callee_tok) = find_local_fn_ref_init(tree, local.decl_start) {
                    resolved_fn_ref_tok = Some(tree.tokens[ref_callee_tok as usize].byte_start);
                } else {
                    // Generic param with `FnOnce`/`FnMut`/`Fn` bound (`fn f<F: FnOnce(u8, u16) -> i32>(f: F)`).
                    if let Some(sh) = build_generic_fn_bound_signature_help(
                        tree,
                        src,
                        local.decl_start,
                        active_parameter,
                    ) {
                        return Ok(Some(sh));
                    }
                    if let Some(ty) = local_ty
                        && (ty.is_callable_sig() || ty.is_fn_ptr() || ty.is_closure())
                    {
                        return Ok(build_callable_type_signature_help(ty, active_parameter));
                    }
                    return Ok(None);
                }
            }

            // Nested `fn foo(...)` declared inside the enclosing function body!
            if resolved_fn_ref_tok.is_none()
                && let crate::refs::NestedFnLookup::Unique(nested) =
                    crate::refs::lookup_nested_fn_at_cursor(
                        tree,
                        src,
                        callee_tok_start,
                        crate_id,
                        self.world.crate_name(crate_id),
                        Path::new(""),
                    )
                && let Some(sh) = build_nested_fn_signature_help(
                    tree,
                    src,
                    nested.location.byte_start,
                    active_parameter,
                )
            {
                return Ok(Some(sh));
            }

            let eff_callee_off = resolved_fn_ref_tok.unwrap_or(callee_tok_start);
            let analysis = analyze_cursor_in_tree(tree, src, eff_callee_off);

            // Check block-local trait/impl associated fn (`fn f() { trait A { fn foo(&self, other: Self); } A::foo(...); }`).
            if let Some(CursorTarget::Path {
                ref segments,
                is_global: false,
            }) = analysis.target
                && segments.len() == 2
                && let Some(LexicalTypeBinding::LocalItem { item_nid, kind, .. }) = self
                    .lookup_lexical_type_binding(tree, crate_id, src, eff_callee_off, &segments[0])
                && let Some(sh) = build_local_trait_fn_signature_help(
                    tree,
                    src,
                    item_nid,
                    kind,
                    &segments[1],
                    active_parameter,
                )
            {
                return Ok(Some(sh));
            }

            let resolution = self.resolve_cursor_target_with_confidence(
                tree,
                crate_id,
                file_id,
                src,
                eff_callee_off,
                &analysis,
                overlay,
                None,
            );
            let gid = match resolution.confidence {
                ResolutionConfidence::Fallback => return Ok(None),
                ResolutionConfidence::Exact | ResolutionConfidence::Inferred => {
                    let Some(gid) = resolution.defs.into_iter().next() else {
                        return Ok(None);
                    };
                    gid
                }
                ResolutionConfidence::Ambiguous => {
                    let callables: Vec<GlobalDefId> = resolution
                        .defs
                        .into_iter()
                        .filter(|&gid| {
                            self.resolver.def_info(gid, overlay).is_some_and(|i| {
                                matches!(i.kind, DefKind::Fn | DefKind::Struct | DefKind::Variant)
                            })
                        })
                        .collect();
                    if callables.len() == 1 {
                        callables[0]
                    } else {
                        return Ok(None);
                    }
                }
            };
            // Only invoke ephemeral Tier 2 on generic/variant/struct calls so plain non-generic
            // free function calls pay zero inference overhead!
            let maybe_generic = self.resolver.def_info(gid, overlay).is_some_and(|i| {
                i.signature.contains('<')
                    || matches!(i.kind, DefKind::Variant | DefKind::Struct)
                    || i.parent_def.is_some()
            });
            let subst = if maybe_generic
                && let Some(t2) = self.analyze_fn_at_cursor(
                    tree,
                    crate_id,
                    file_id,
                    src,
                    eff_callee_off,
                    eff_callee_off,
                    overlay,
                ) {
                t2.call_substs.get(&call_nid).cloned().unwrap_or_default()
            } else {
                FxHashMap::default()
            };
            (gid, None, subst)
        };

        let Some(def) = self.format_resolved_def(target_id, overlay, loc_cache) else {
            return Ok(None);
        };
        let is_fn = def.kind == "fn";
        if !is_fn && def.kind != "struct" && def.kind != "variant" {
            return Ok(None);
        }

        // Unit/record struct implementing `core::ops::Fn` / `FnMut` / `FnOnce` (`S(1, |)`).
        if def.kind == "struct"
            && !def.signature.contains('(')
            && let Some(sh) = self.signature_help_for_fn_trait_impl(
                crate_id,
                &def.name,
                active_parameter,
                overlay,
            )
        {
            return Ok(Some(sh));
        }

        let mut label = if !def.signature.is_empty() {
            let eff_sig = if is_fn {
                let eval = |e: &str| self.resolver.is_overlay_cfg_active(target_id.crate_id, e);
                crate::completion::filter_active_fn_sig_params(&def.signature, &eval)
            } else {
                None
            };
            let raw_sig = eff_sig.as_deref().unwrap_or(&def.signature);
            let mut eff_subst = call_subst.clone();
            // Do not instantiate type parameters that appear inside `impl Trait<U>` APIT params
            // (matches rust-analyzer `signature_help::impl_trait`: `fn foo<U>(x: Wrap<impl Trait<U>>)`).
            if is_fn && raw_sig.contains("impl ") && !eff_subst.is_empty() {
                eff_subst.retain(|k, _| !param_appears_in_impl_trait(raw_sig, k));
            }
            // Project unresolved `Self::Assoc` types in trait method signatures to
            // `<SelfTy as DefiningTrait>::Assoc` (e.g. `<impl WriteHandler<()> as Actor>::Context`).
            if is_fn
                && raw_sig.contains("Self::")
                && let Some(self_ty) = eff_subst.get("Self").cloned()
                && let Some(owner_trait) = call_trait_def.or_else(|| {
                    self.resolver
                        .def_info(target_id, overlay)
                        .and_then(|di| di.parent_def)
                        .filter(|&pg| {
                            self.resolver
                                .def_info(pg, overlay)
                                .is_some_and(|pi| pi.kind == DefKind::Trait)
                        })
                })
            {
                let mut rest = raw_sig;
                while let Some(pos) = rest.find("Self::") {
                    let after = &rest[pos + 6..];
                    let end = after
                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .unwrap_or(after.len());
                    let assoc = &after[..end];
                    if !assoc.is_empty() {
                        let key = format!("Self::{assoc}");
                        if !eff_subst.contains_key(&key)
                            && let Some(assoc_gid) = self
                                .resolver
                                .find_trait_assoc_item(owner_trait, assoc, false, overlay)
                                .into_iter()
                                .find(|&d| {
                                    self.resolver
                                        .def_info(d, overlay)
                                        .is_some_and(|i| i.kind == DefKind::TypeAlias)
                                })
                            && let Some(def_trait_gid) = self
                                .resolver
                                .def_info(assoc_gid, overlay)
                                .and_then(|i| i.parent_def)
                            && let Some(tinfo) = self.resolver.def_info(def_trait_gid, overlay)
                        {
                            let proj = format!(
                                "<{} as {}>::{assoc}",
                                self_ty.display_string(),
                                tinfo.name
                            );
                            eff_subst.insert(key, TypeExpr::simple(proj));
                        }
                    }
                    rest = &after[end..];
                }
            }
            // For uninferred tuple structs (`struct S<T>(T); S()`) and tuple variants
            // (`enum Option<T> { Some(T) } Option::Some()`), render uninstantiated ADT type
            // parameters as `{unknown}` (matches rust-analyzer).
            if !is_fn {
                let adt_sig = if def.kind == "variant" {
                    self.resolver
                        .def_info(target_id, overlay)
                        .and_then(|di| di.parent_def)
                        .and_then(|pg| self.resolver.def_info(pg, overlay))
                        .map(|pi| pi.signature)
                } else {
                    Some(raw_sig.to_owned())
                };
                if let Some(asig) = adt_sig {
                    let (gens, _) = parse_adt_generics_and_tuple_fields(&asig);
                    for tp in gens.type_params {
                        eff_subst
                            .entry(tp.name)
                            .or_insert_with(|| TypeExpr::simple("{unknown}"));
                    }
                }
            }
            let inlined = if is_fn {
                inline_where_bounds_into_generics(raw_sig)
            } else {
                raw_sig.to_owned()
            };
            let inst = instantiate_signature_label(&inlined, is_fn, &eff_subst);
            strip_where_clause_from_sig(&inst)
        } else if is_fn {
            format!("fn {}()", def.name)
        } else {
            return Ok(None);
        };

        // For enum tuple variants (`Option::Some(|)`), prefix with parent enum name (`enum Option<T>::Some(...)`).
        if def.kind == "variant"
            && let Some(di) = self.resolver.def_info(target_id, overlay)
            && let Some(parent_gid) = di.parent_def
            && let Some(pinfo) = self.resolver.def_info(parent_gid, overlay)
            && pinfo.kind == DefKind::Enum
        {
            let enum_hdr = pinfo
                .signature
                .split(['{', ';'])
                .next()
                .unwrap_or(&pinfo.name)
                .trim();
            let enum_hdr = strip_vis_prefix(enum_hdr);
            let enum_hdr = strip_where_clause_from_sig(enum_hdr);
            if !label.contains("::") {
                label = format!("{enum_hdr}::{label}");
            }
        }

        // For UFCS associated method calls (`S::foo(|)`, `Trait::foo(|)`), expand `&self`/`&mut self`/`self`
        // to explicit `self: &S` / `self: &mut S` / `self: S` so the receiver param is highlighted clearly!
        if is_fn && !is_method_call {
            let self_ty = self
                .resolver
                .def_info(target_id, overlay)
                .and_then(|di| di.parent_def)
                .and_then(|pg| self.resolver.def_info(pg, overlay))
                .map(|pi| match pi.kind {
                    DefKind::Impl => {
                        let hdr = parse_impl_header(&pi.signature);
                        if !hdr.self_type_head.is_empty() {
                            hdr.self_type_head
                        } else {
                            "Self".to_owned()
                        }
                    }
                    _ => "Self".to_owned(),
                })
                .unwrap_or_else(|| "Self".to_owned());
            label = rewrite_ufcs_self_param(&label, &self_ty);
        }

        let raw_params = extract_sig_param_spans(&label, is_fn, is_method_call);
        if !is_fn && raw_params.is_empty() {
            // Non-tuple struct/variant has no call signature.
            return Ok(None);
        }
        let parameters = sig_param_infos_from_spans(raw_params);

        let doc = self.read_def_doc(target_id, overlay, &def.location.file);
        Ok(Some(SignatureHelpInfo {
            label,
            doc,
            parameters,
            active_parameter,
        }))
    }

    fn signature_help_for_indirect_call(
        &self,
        ast: NavAstCtx<'_>,
        inner_call_nid: u32,
        active_parameter: u32,
    ) -> Option<SignatureHelpInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let probe_off = if tree.nodes[inner_call_nid as usize].kind == SyntaxKind::METHOD_CALL_EXPR
            && let Some(nr) = tree.find_child(inner_call_nid, SyntaxKind::NAME_REF)
            && let Some(mtok) = tree.first_ident_tok(nr)
        {
            tree.tokens[mtok as usize].byte_start
        } else if let Some(first_ch) = tree.child_nodes(inner_call_nid).next()
            && let Some(ctok) = find_callee_path_ident_tok(tree, first_ch)
        {
            tree.tokens[ctok as usize].byte_start
        } else {
            tree.nodes[inner_call_nid as usize].byte_start
        };
        let t2 =
            self.analyze_fn_at_cursor(tree, crate_id, file_id, src, probe_off, probe_off, overlay);
        if let Some(ref t2) = t2
            && let Some(ty) = t2
                .cursor_method_ret_ty
                .as_ref()
                .or(t2.cursor_expr_ty.as_ref())
            && (ty.is_callable_sig() || ty.is_fn_ptr() || ty.is_closure())
        {
            return build_callable_type_signature_help(ty, active_parameter);
        }
        // Fallback: inspect inner callee's `-> impl Fn(...) -> Ret` signature + call_substs.
        let analysis = analyze_cursor_in_tree(tree, src, probe_off);
        let res = self.resolve_cursor_target_with_confidence(
            tree,
            crate_id,
            file_id,
            src,
            probe_off,
            &analysis,
            overlay,
            t2.as_ref(),
        );
        if res.confidence == ResolutionConfidence::Fallback {
            return None;
        }
        let gid = res.defs.into_iter().next()?;
        let info = self.resolver.def_info(gid, overlay)?;
        let subst = t2
            .as_ref()
            .and_then(|t| t.call_substs.get(&inner_call_nid))
            .cloned()
            .unwrap_or_default();
        let inst = instantiate_signature_label(&info.signature, true, &subst);
        let sig_no_where = strip_where_clause_from_sig(&inst);
        let ret_part = split_fn_ret_type(&sig_no_where)?.trim();
        if let Some(idx) = ret_part
            .find("FnOnce(")
            .or_else(|| ret_part.find("FnMut("))
            .or_else(|| ret_part.find("Fn("))
        {
            let fn_tail = ret_part[idx..].trim();
            return Some(build_sig_help_no_doc(
                format!("impl {fn_tail}"),
                false,
                active_parameter,
            ));
        }
        None
    }

    fn signature_help_for_fn_trait_impl(
        &self,
        crate_id: u16,
        self_head: &str,
        active_parameter: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<SignatureHelpInfo> {
        let mut best_trait: Option<&str> = None;
        let mut distinct_args: Vec<String> = Vec::new();
        let mut output_str: Option<String> = None;
        self.for_each_reachable_impl(crate_id, self_head, true, None, |impl_gid, isig, hdr| {
            let tr = match hdr.trait_head.as_deref() {
                Some("Fn") => "Fn",
                Some("FnMut") => "FnMut",
                Some("FnOnce") => "FnOnce",
                _ => return,
            };
            // Prefer `Fn` > `FnMut` > `FnOnce` for the display trait name.
            let rank = |t: &str| match t {
                "Fn" => 3,
                "FnMut" => 2,
                _ => 1,
            };
            if best_trait.is_none_or(|cur| rank(tr) > rank(cur)) {
                best_trait = Some(tr);
            }
            if let Some(tp_open) = isig.find("<(")
                && let Some(tp_close) = find_matching_delim(isig, tp_open + 1, b'(', b')')
            {
                let a = isig[tp_open + 2..tp_close].trim().to_owned();
                if !distinct_args.contains(&a) {
                    distinct_args.push(a);
                }
            }
            if output_str.is_none() {
                for child in self.resolver.def_children(impl_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::TypeAlias
                        && crate::sig::strip_raw_ident(&ci.name) == "Output"
                        && let Some((_, rhs)) = ci.signature.split_once('=')
                    {
                        let r = rhs.trim().trim_end_matches(';').trim();
                        if !r.is_empty() && r != "()" {
                            output_str = Some(r.to_owned());
                        }
                    }
                }
            }
        });
        // Multiple distinct `Fn*` arg-tuple impls for the same type are ambiguous (`call_info_for_fn_impl`).
        if distinct_args.len() != 1 {
            return None;
        }
        let tr = best_trait?;
        let args = distinct_args.into_iter().next()?;
        let method = match tr {
            "Fn" => "call",
            "FnMut" => "call_mut",
            _ => "call_once",
        };
        let label = match output_str {
            Some(o) => format!("<{self_head} as {tr}>::{method}({args}) -> {o}"),
            None => format!("<{self_head} as {tr}>::{method}({args})"),
        };
        Some(build_sig_help_no_doc(label, false, active_parameter))
    }

    fn signature_help_for_tuple_struct_pat(
        &self,
        ast: NavAstCtx<'_>,
        pat_nid: u32,
        active_parameter: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<SignatureHelpInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let path_nid = tree.find_child(pat_nid, SyntaxKind::PATH)?;
        let (segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
        let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
        let (from_mod, inline_path, enclosing_item) = self.scope_context_at(
            crate_id,
            file_id,
            tree.nodes[pat_nid as usize].byte_start,
            overlay,
        )?;
        let defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &srefs,
            is_global,
            0,
            overlay,
        );
        let gid = defs.into_iter().find(|&g| {
            self.resolver
                .def_kind(g, overlay)
                .is_some_and(|k| matches!(k, DefKind::Struct | DefKind::Variant))
        })?;
        let def = self.format_resolved_def(gid, overlay, loc_cache)?;
        let open_p = def.signature.find('(')?;
        let close_p = find_matching_delim(&def.signature, open_p, b'(', b')')?;
        let raw_inner = def.signature[open_p + 1..close_p].trim();
        let fields = split_top_level_csv(raw_inner);
        if fields.is_empty() {
            return None;
        }
        let clean_fields: Vec<String> = fields
            .into_iter()
            .map(|f| strip_vis_prefix(f.trim()).to_owned())
            .collect();
        let head = if def.kind == "variant" {
            if let Some(di) = self.resolver.def_info(gid, overlay)
                && let Some(pg) = di.parent_def
                && let Some(pi) = self.resolver.def_info(pg, overlay)
            {
                format!("enum {}::{}", pi.name, def.name)
            } else {
                def.name.clone()
            }
        } else {
            format!("struct {}", def.name)
        };
        let label = format!("{head} ({})", clean_fields.join(", "));
        let params_raw = extract_sig_param_spans(&label, false, false);
        let n_fields = params_raw.len() as u32;
        // `active_parameter` encodes `u32::MAX - commas_after` when `..` (`REST_PAT`) precedes cursor!
        let eff_active = if active_parameter >= (u32::MAX / 2) {
            let commas_after = u32::MAX - active_parameter;
            n_fields.saturating_sub(1).saturating_sub(commas_after)
        } else {
            active_parameter
        };
        let parameters = sig_param_infos_from_spans(params_raw);
        let doc = self.read_def_doc(gid, overlay, &def.location.file);
        Some(SignatureHelpInfo {
            label,
            doc,
            parameters,
            active_parameter: eff_active,
        })
    }

    fn signature_help_for_record(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        record_nid: u32,
        field_list_nid: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<SignatureHelpInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let path_nid = tree.find_child(record_nid, SyntaxKind::PATH)?;
        let (segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
        let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
        let (from_mod, inline_path, enclosing_item) = self.scope_context_at(
            crate_id,
            file_id,
            tree.nodes[record_nid as usize].byte_start,
            overlay,
        )?;
        let defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &srefs,
            is_global,
            0,
            overlay,
        );
        let gid = defs.into_iter().find(|&g| {
            self.resolver
                .def_kind(g, overlay)
                .is_some_and(|k| matches!(k, DefKind::Struct | DefKind::Union | DefKind::Variant))
        })?;
        let def = self.format_resolved_def(gid, overlay, loc_cache)?;
        let mut all_fields: Vec<(String, String)> = Vec::new();
        for ch in self.resolver.def_children(gid, overlay) {
            if let Some(ci) = self.resolver.def_info(ch, overlay)
                && ci.kind == DefKind::Field
            {
                let fname = crate::sig::strip_raw_ident(&ci.name).to_owned();
                let fty = ci
                    .signature
                    .split_once(':')
                    .map(|(_, rhs)| rhs.trim().trim_end_matches(',').trim().to_owned())
                    .unwrap_or_else(|| "_".to_owned());
                all_fields.push((fname, fty));
            }
        }
        // Tuple variant / tuple struct written in braced record syntax (`Opt::Some { 0: 0 }`)!
        if all_fields.is_empty()
            && let Some(open_p) = def.signature.find('(')
            && let Some(close_p) = find_matching_delim(&def.signature, open_p, b'(', b')')
        {
            for (idx, raw_ty) in split_top_level_csv(&def.signature[open_p + 1..close_p])
                .into_iter()
                .enumerate()
            {
                all_fields.push((idx.to_string(), strip_vis_prefix(raw_ty.trim()).to_owned()));
            }
        }
        if all_fields.is_empty() {
            return None;
        }

        // Collect already-specified field names in the literal/pattern to order specified fields first
        // and determine which field is active at `byte_offset`.
        let mut mentioned: Vec<String> = Vec::new();
        let mut cursor_field_name: Option<String> = None;
        for ch in tree.child_nodes(field_list_nid) {
            let ck = tree.nodes[ch as usize].kind;
            if !matches!(
                ck,
                SyntaxKind::RECORD_EXPR_FIELD | SyntaxKind::RECORD_PAT_FIELD
            ) {
                continue;
            }
            let cnd = &tree.nodes[ch as usize];
            let fname_opt = tree
                .find_child(ch, SyntaxKind::NAME_REF)
                .and_then(|nr| tree.first_ident_tok(nr).or_else(|| tree.first_token_in(nr)))
                .or_else(|| {
                    tree.find_child(ch, SyntaxKind::NAME)
                        .and_then(|nn| tree.first_ident_tok(nn))
                })
                .or_else(|| {
                    tree.find_child(ch, SyntaxKind::PATH_EXPR)
                        .and_then(|pe| tree.first_ident_tok(pe))
                })
                .or_else(|| {
                    tree.find_child(ch, SyntaxKind::IDENT_PAT)
                        .and_then(|ip| tree.first_ident_tok(ip))
                })
                .map(|t| crate::sig::strip_raw_ident(tree.tok_text(src, t)).to_owned());
            if let Some(fnm) = fname_opt {
                if byte_offset >= cnd.byte_start && byte_offset <= cnd.byte_end {
                    cursor_field_name = Some(fnm.clone());
                }
                if !mentioned.contains(&fnm) {
                    mentioned.push(fnm);
                }
            }
        }

        // Order existing mentioned fields first (matching RA), then remaining unmentioned fields.
        let mut ordered: Vec<(String, String)> = Vec::with_capacity(all_fields.len());
        let mut mentioned_valid_count = 0usize;
        for m in &mentioned {
            if let Some(pair) = all_fields.iter().find(|(n, _)| n == m) {
                ordered.push(pair.clone());
                mentioned_valid_count += 1;
            }
        }
        for pair in &all_fields {
            if !ordered.iter().any(|(n, _)| n == &pair.0) {
                ordered.push(pair.clone());
            }
        }

        let active_parameter = if let Some(ref cfn) = cursor_field_name {
            ordered
                .iter()
                .position(|(n, _)| n == cfn)
                .map_or(ordered.len() as u32, |i| i as u32)
        } else {
            // Cursor is in an empty slot (e.g. after `u: 0,\n        |`) -> first unmentioned field!
            mentioned_valid_count as u32
        };

        let head = if def.kind == "variant" {
            if let Some(di) = self.resolver.def_info(gid, overlay)
                && let Some(pg) = di.parent_def
                && let Some(pi) = self.resolver.def_info(pg, overlay)
            {
                format!("enum {}::{}", pi.name, def.name)
            } else {
                def.name.clone()
            }
        } else {
            format!("{} {}", def.kind, def.name)
        };
        let mut label = format!("{head} {{ ");
        let mut parameters = Vec::with_capacity(ordered.len());
        for (i, (fnm, fty)) in ordered.iter().enumerate() {
            if i > 0 {
                label.push_str(", ");
            }
            let bs = label.len() as u32;
            let ptxt = format!("{fnm}: {fty}");
            label.push_str(&ptxt);
            let be = label.len() as u32;
            parameters.push(SignatureParamInfo {
                label: ptxt,
                byte_start: bs,
                byte_end: be,
            });
        }
        label.push_str(" }");
        let doc = self.read_def_doc(gid, overlay, &def.location.file);
        Some(SignatureHelpInfo {
            label,
            doc,
            parameters,
            active_parameter,
        })
    }

    fn signature_help_for_generics(
        &self,
        ast: NavAstCtx<'_>,
        args: GenericArgsHelp,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<SignatureHelpInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let GenericArgsHelp {
            owner_ident_byte,
            is_method_call,
            active_comma_idx,
            typed_has_lifetime,
            in_type_bound,
        } = args;
        let target_id = if is_method_call {
            let t2 = self.analyze_fn_at_cursor(
                tree,
                crate_id,
                file_id,
                src,
                owner_ident_byte,
                owner_ident_byte,
                overlay,
            )?;
            match t2.method_calls.get(&owner_ident_byte) {
                Some((_, Some(hit))) => hit.method_def,
                _ => return None,
            }
        } else {
            let analysis = analyze_cursor_in_tree(tree, src, owner_ident_byte);
            let res = self.resolve_cursor_target_with_confidence(
                tree,
                crate_id,
                file_id,
                src,
                owner_ident_byte,
                &analysis,
                overlay,
                None,
            );
            if res.confidence == ResolutionConfidence::Fallback || res.defs.is_empty() {
                return None;
            }
            // Prefer generic-bearing type/trait/fn/variant definitions.
            res.defs
                .iter()
                .copied()
                .find(|&g| {
                    self.resolver.def_kind(g, overlay).is_some_and(|k| {
                        matches!(
                            k,
                            DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::Trait
                                | DefKind::TypeAlias
                                | DefKind::Fn
                                | DefKind::Variant
                        )
                    })
                })
                .unwrap_or(res.defs[0])
        };

        // Enum variant turbofish (`None::<|>`) uses the parent enum's generics (preserving variant doc!).
        let doc_target = target_id;
        let generic_owner = if self.resolver.def_kind(target_id, overlay) == Some(DefKind::Variant)
        {
            self.resolver
                .def_info(target_id, overlay)
                .and_then(|di| di.parent_def)
                .unwrap_or(target_id)
        } else {
            target_id
        };

        let def = self.format_resolved_def(generic_owner, overlay, loc_cache)?;
        let kind_kw = match def.kind.as_str() {
            "struct" => "struct",
            "enum" => "enum",
            "union" => "union",
            "trait" => "trait",
            "type" => "type",
            "fn" => "fn",
            _ => return None,
        };

        // Extract declared generic parameters `<...>` from `def.signature`.
        let mut params_list: Vec<String> = Vec::new();
        let sig_before_where = strip_where_clause_from_sig(&def.signature);
        if let Some(open_a) = find_item_generic_angle(&sig_before_where, kind_kw)
            && let Some(close_a) = find_matching_delim(&sig_before_where, open_a, b'<', b'>')
        {
            for raw in split_top_level_csv(&sig_before_where[open_a + 1..close_a]) {
                let t = raw.trim();
                if !t.is_empty() {
                    params_list.push(t.to_owned());
                }
            }
        }

        // For traits inside type bounds (`impl Trait<`, `dyn Trait<`, `T: Trait<`), append
        // associated types from the trait and its supertraits as `Assoc = …`.
        if def.kind == "trait" && in_type_bound {
            let mut assoc_names: Vec<String> = Vec::new();
            let mut collect_assocs = |tr_gid: GlobalDefId| {
                for child in self.resolver.def_children(tr_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::TypeAlias
                    {
                        let nm = crate::sig::strip_raw_ident(&ci.name).to_owned();
                        if !nm.is_empty() && !assoc_names.contains(&nm) {
                            assoc_names.push(nm);
                        }
                    }
                }
            };
            collect_assocs(generic_owner);
            for sup in self.resolver.trait_super_traits(generic_owner, overlay) {
                collect_assocs(sup);
            }
            for nm in assoc_names {
                params_list.push(format!("{nm} = \u{2026}"));
            }
        }

        if params_list.is_empty() {
            return None;
        }

        // Skip leading lifetime parameters when the user has not written any lifetime argument.
        let leading_lifetimes = params_list
            .iter()
            .take_while(|p| p.starts_with('\''))
            .count() as u32;
        let active_parameter = if !typed_has_lifetime && leading_lifetimes > 0 {
            active_comma_idx.saturating_add(leading_lifetimes)
        } else {
            active_comma_idx
        };

        let mut label = format!("{kind_kw} {}<", def.name);
        let mut parameters = Vec::with_capacity(params_list.len());
        for (i, p) in params_list.iter().enumerate() {
            if i > 0 {
                label.push_str(", ");
            }
            let bs = label.len() as u32;
            label.push_str(p);
            let be = label.len() as u32;
            parameters.push(SignatureParamInfo {
                label: p.clone(),
                byte_start: bs,
                byte_end: be,
            });
        }
        label.push('>');

        let doc_def = self.format_resolved_def(doc_target, overlay, loc_cache);
        let doc = doc_def
            .as_ref()
            .and_then(|d| self.read_def_doc(doc_target, overlay, &d.location.file));
        Some(SignatureHelpInfo {
            label,
            doc,
            parameters,
            active_parameter,
        })
    }

    fn signature_help_for_tuple(
        &self,
        tree: &SyntaxTree,
        src: &str,
        byte_offset: u32,
        tuple_nid: u32,
        is_pat: bool,
        active_parameter: u32,
    ) -> Option<SignatureHelpInfo> {
        let nd = &tree.nodes[tuple_nid as usize];
        let mut lparen: Option<u32> = None;
        let mut rparen: Option<u32> = None;
        let mut comma_starts: Vec<u32> = Vec::new();
        for &ch in &nd.children {
            if let Child::Tok(tid) = ch {
                let tok = tree.tokens[tid as usize];
                match tok.kind {
                    SyntaxKind::L_PAREN if lparen.is_none() => lparen = Some(tok.byte_end),
                    SyntaxKind::R_PAREN => rparen = Some(tok.byte_start),
                    SyntaxKind::COMMA => comma_starts.push(tok.byte_start),
                    _ => {}
                }
            }
        }
        let lp = lparen?;
        let rp = rparen.unwrap_or(nd.byte_end);
        let mut slot_bounds: Vec<(u32, u32)> = Vec::new();
        let mut cur_s = lp;
        for cs in &comma_starts {
            slot_bounds.push((cur_s, *cs));
            cur_s = cs + 1;
        }
        if cur_s <= rp {
            let tail = src.get(cur_s as usize..rp as usize).unwrap_or("").trim();
            if !tail.is_empty() || comma_starts.is_empty() {
                slot_bounds.push((cur_s, rp));
            }
        }
        if slot_bounds.is_empty() {
            return None;
        }

        // Look for expected tuple type from an enclosing `LET_STMT` (`let _: (&str, u32, u32) = ...`
        // or `let (0, 1, 3): (i32, i32, i32);` or `let (0, 1, 3) = (1, 2, 3);`).
        let mut expected_tys: Vec<String> = Vec::new();
        for anc in tree.ancestors(nd.parent) {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::LET_STMT {
                if let Some(tt) = tree.find_child(anc, SyntaxKind::TUPLE_TYPE) {
                    let ttxt = tree.node_text(src, tt).trim();
                    if let Some(inner) = ttxt.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
                        expected_tys = split_top_level_csv(inner)
                            .into_iter()
                            .map(|s| s.trim().to_owned())
                            .collect();
                    }
                } else if is_pat && let Some(te) = tree.find_child(anc, SyntaxKind::TUPLE_EXPR) {
                    let etxt = tree.node_text(src, te).trim();
                    if let Some(inner) = etxt.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
                        expected_tys = split_top_level_csv(inner)
                            .into_iter()
                            .map(|s| infer_simple_literal_ty(s.trim()).to_owned())
                            .collect();
                    }
                }
                break;
            }
            if matches!(ak, SyntaxKind::FN | SyntaxKind::BLOCK_EXPR) {
                break;
            }
        }

        // Detect `..` (`REST_PAT`) slot inside `TUPLE_PAT`.
        let rest_slot = if is_pat {
            slot_bounds.iter().enumerate().find_map(|(idx, &(ss, se))| {
                let raw = src.get(ss as usize..se as usize).unwrap_or("").trim();
                (raw == "..").then_some((idx, se))
            })
        } else {
            None
        };

        let mut elem_tys: Vec<String> = Vec::new();
        let eff_active = if let Some((rest_idx, rest_end)) = rest_slot {
            // When `..` is present in a tuple pattern:
            // - If expected tuple type has more elements, display the full expected tuple (`test_tuple_pat_expected*`).
            // - Otherwise omit the `..` placeholder itself (`test_tuple_pat_free`).
            if !expected_tys.is_empty() && expected_tys.len() >= slot_bounds.len().saturating_sub(1)
            {
                elem_tys = expected_tys;
            } else {
                for (i, &(ss, se)) in slot_bounds.iter().enumerate() {
                    if i == rest_idx {
                        continue;
                    }
                    let raw = src.get(ss as usize..se as usize).unwrap_or("").trim();
                    let ty = if let Some(exp) = expected_tys.get(i)
                        && !exp.is_empty()
                        && exp != "_"
                    {
                        exp.clone()
                    } else {
                        infer_simple_literal_ty(raw).to_owned()
                    };
                    elem_tys.push(ty);
                }
            }
            let comma_after_rest = comma_starts
                .iter()
                .any(|&cs| cs >= rest_end && cs < byte_offset);
            if comma_after_rest {
                let commas_after =
                    comma_starts.iter().filter(|&&cs| cs >= byte_offset).count() as u32;
                (elem_tys.len() as u32)
                    .saturating_sub(1)
                    .saturating_sub(commas_after)
            } else {
                active_parameter.min((elem_tys.len() as u32).saturating_sub(1))
            }
        } else {
            for (i, &(ss, se)) in slot_bounds.iter().enumerate() {
                let raw = src.get(ss as usize..se as usize).unwrap_or("").trim();
                let ty = if let Some(exp) = expected_tys.get(i)
                    && !exp.is_empty()
                    && exp != "_"
                {
                    exp.clone()
                } else {
                    infer_simple_literal_ty(raw).to_owned()
                };
                elem_tys.push(ty);
            }
            active_parameter
        };
        if elem_tys.is_empty() {
            return None;
        }

        let mut label = String::from("(");
        let mut parameters = Vec::with_capacity(elem_tys.len());
        for (i, ty) in elem_tys.iter().enumerate() {
            if i > 0 {
                label.push_str(", ");
            }
            let bs = label.len() as u32;
            label.push_str(ty);
            let be = label.len() as u32;
            parameters.push(SignatureParamInfo {
                label: ty.clone(),
                byte_start: bs,
                byte_end: be,
            });
        }
        label.push(')');
        Some(SignatureHelpInfo {
            label,
            doc: None,
            parameters,
            active_parameter: eff_active,
        })
    }

    /// Rich closure signature help: infers untyped closure params from call sites inside the
    /// closure body (`(|s| foo(s))()`) and distinguishes `FnOnce` / `FnMut` / `Fn` by captures!
    fn build_closure_signature_help_rich(
        &self,
        ast: NavAstCtx<'_>,
        closure_nid: u32,
        inferred_ty: Option<&TypeExpr>,
        active_parameter: u32,
    ) -> Option<SignatureHelpInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let mut sh =
            build_closure_signature_help(tree, src, closure_nid, inferred_ty, active_parameter)?;
        let c_start = tree.nodes[closure_nid as usize].byte_start;
        let c_end = tree.nodes[closure_nid as usize].byte_end;
        let scope_ctx = self.scope_context_at(crate_id, file_id, c_start, overlay);

        // 1. Infer any `_` closure parameter types by checking direct calls inside the closure body
        //    passing that parameter as arg `k` (`(|s| foo(s))()` -> `s: S`)!
        if sh.label.contains(": _")
            && let Some((mod_id, inline_path, enclosing_impl)) = scope_ctx
        {
            let mut param_names: Vec<String> = Vec::new();
            if let Some(pl) = tree.find_child(closure_nid, SyntaxKind::PARAM_LIST) {
                for p in tree.child_nodes(pl) {
                    if tree.nodes[p as usize].kind == SyntaxKind::PARAM
                        && let Some(pat) = tree.first_non_attr_child(p)
                    {
                        param_names.push(tree.node_text(src, pat).trim().to_owned());
                    }
                }
            }
            for pname in &param_names {
                let needle = format!("{pname}: _");
                if !sh.label.contains(&needle) {
                    continue;
                }
                // Scan `CALL_EXPR` nodes inside `[c_start, c_end)`.
                for (nid, nd) in tree.nodes.iter().enumerate() {
                    if nd.kind != SyntaxKind::CALL_EXPR
                        || nd.byte_start < c_start
                        || nd.byte_end > c_end
                    {
                        continue;
                    }
                    let Some(callee) = tree.first_non_attr_child(nid as u32) else {
                        continue;
                    };
                    let Some(al) = tree.find_child(nid as u32, SyntaxKind::ARG_LIST) else {
                        continue;
                    };
                    let mut arg_idx = None;
                    for (ai, arg) in tree
                        .child_nodes(al)
                        .filter(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR)
                        .enumerate()
                    {
                        if tree.node_text(src, arg).trim() == pname {
                            arg_idx = Some(ai);
                            break;
                        }
                    }
                    let Some(ai) = arg_idx else {
                        continue;
                    };
                    if let Some(p) = tree.find_child(callee, SyntaxKind::PATH) {
                        let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
                        let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
                        if let Some(gid) = self
                            .resolver
                            .resolve_path_with_overlay(
                                crate_id,
                                mod_id,
                                &inline_path,
                                enclosing_impl,
                                &srefs,
                                is_g,
                                0,
                                overlay,
                            )
                            .into_iter()
                            .next()
                            && let Some(di) = self.resolver.def_info(gid, overlay)
                            && let Some(param) = parse_fn_sig(&di.signature).params.get(ai)
                        {
                            let ty_disp = param.1.display_string();
                            if !ty_disp.is_empty() && ty_disp != "_" {
                                sh.label =
                                    sh.label
                                        .replacen(&needle, &format!("{pname}: {ty_disp}"), 1);
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 2. Distinguish `impl FnOnce` vs `impl FnMut` vs `impl Fn` from captured outer locals!
        if sh.label.starts_with("impl Fn(") {
            let mut has_mut_capture = false;
            let mut has_move_capture = false;
            for (ti, tok) in tree.tokens.iter().enumerate() {
                if tok.kind != SyntaxKind::IDENT || tok.byte_start < c_start || tok.byte_end > c_end
                {
                    continue;
                }
                if let Some(loc) = resolve_local_in_tree(tree, src, tok.byte_start)
                    && loc.decl_start < c_start
                {
                    // Check if assigned (`x = ...`, `x += ...`) or `&mut x`!
                    let next_k = ((ti + 1)..tree.tokens.len())
                        .find(|&k| !tree.tokens[k].kind.is_trivia())
                        .map(|k| tree.tokens[k].kind);
                    let prev_k = (0..ti)
                        .rev()
                        .find(|&k| !tree.tokens[k].kind.is_trivia())
                        .map(|k| tree.tokens[k].kind);
                    if matches!(
                        next_k,
                        Some(
                            SyntaxKind::EQ
                                | SyntaxKind::PLUSEQ
                                | SyntaxKind::MINUSEQ
                                | SyntaxKind::STAREQ
                                | SyntaxKind::SLASHEQ
                        )
                    ) || prev_k == Some(SyntaxKind::MUT_KW)
                    {
                        has_mut_capture = true;
                    } else if prev_k != Some(SyntaxKind::AMP) {
                        // Value use of captured outer local (e.g. `{ _move }`): check if non-Copy.
                        let ancs = tree.ancestors(tok.parent);
                        let in_field_or_method = ancs.iter().any(|&a| {
                            matches!(
                                tree.nodes[a as usize].kind,
                                SyntaxKind::FIELD_EXPR | SyntaxKind::METHOD_CALL_EXPR
                            )
                        });
                        if !in_field_or_method {
                            has_move_capture = true;
                        }
                    }
                }
            }
            if has_move_capture {
                sh.label = sh.label.replacen("impl Fn(", "impl FnOnce(", 1);
            } else if has_mut_capture {
                sh.label = sh.label.replacen("impl Fn(", "impl FnMut(", 1);
            }
        }

        sh.parameters = sig_param_infos(&sh.label, false, false);
        Some(sh)
    }
}

fn sig_param_infos_from_spans(spans: Vec<(String, u32, u32)>) -> Vec<SignatureParamInfo> {
    spans
        .into_iter()
        .map(|(label, byte_start, byte_end)| SignatureParamInfo {
            label,
            byte_start,
            byte_end,
        })
        .collect()
}

fn sig_param_infos(label: &str, skip_self: bool, is_generics: bool) -> Vec<SignatureParamInfo> {
    sig_param_infos_from_spans(extract_sig_param_spans(label, skip_self, is_generics))
}

fn build_sig_help_no_doc(
    label: String,
    skip_self: bool,
    active_parameter: u32,
) -> SignatureHelpInfo {
    let parameters = sig_param_infos(&label, skip_self, false);
    SignatureHelpInfo {
        label,
        doc: None,
        parameters,
        active_parameter,
    }
}

/// True if type parameter `param` appears inside an `impl Trait<...>` APIT parameter in `sig`.
fn param_appears_in_impl_trait(sig: &str, param: &str) -> bool {
    let mut rest = sig;
    while let Some(pos) = rest.find("impl ") {
        let after = &rest[pos + 5..];
        // Scan to the end of the `impl ...` type (top-level `,` or `)` or `->`).
        let mut depth = 0i32;
        let mut end = after.len();
        for (i, b) in after.bytes().enumerate() {
            match b {
                b'<' | b'(' | b'[' => depth += 1,
                b'>' | b')' | b']' => {
                    if depth == 0 {
                        end = i;
                        break;
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => {
                    end = i;
                    break;
                }
                _ => {}
            }
        }
        let seg = &after[..end];
        if seg
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|tok| tok == param)
        {
            return true;
        }
        rest = &after[end..];
    }
    false
}

/// Inline simple single-param `where F: Bound` predicates into the `<F, T>` generic parameter list
/// (`pub async fn conn_mut<F, T>(...) where F: FnOnce() -> T` -> `pub async fn conn_mut<F: FnOnce() -> T, T>(...)`).
fn inline_where_bounds_into_generics(sig: &str) -> String {
    let Some(wpos) = sig.find(" where ") else {
        return sig.to_owned();
    };
    let head = &sig[..wpos];
    let where_part = sig[wpos + " where ".len()..].trim().trim_end_matches(';');
    let Some(open_a) = head.find('<') else {
        return sig.to_owned();
    };
    let Some(close_a) = find_matching_delim(head, open_a, b'<', b'>') else {
        return sig.to_owned();
    };
    // Parse `Param: Bound` entries from `where_part`.
    let mut bounds_map: Vec<(String, String)> = Vec::new();
    for pred in split_top_level_csv(where_part) {
        let p = pred.trim();
        if let Some((lhs, rhs)) = p.split_once(':') {
            let pname = lhs.trim();
            let bound = rhs.trim();
            if !pname.is_empty()
                && !bound.is_empty()
                && pname.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                bounds_map.push((pname.to_owned(), bound.to_owned()));
            }
        }
    }
    if bounds_map.is_empty() {
        return sig.to_owned();
    }
    let gen_inner = &head[open_a + 1..close_a];
    let mut new_params: Vec<String> = Vec::new();
    for gp in split_top_level_csv(gen_inner) {
        let g = gp.trim();
        if let Some((_, bound)) = bounds_map.iter().find(|(k, _)| k == g) {
            new_params.push(format!("{g}: {bound}"));
        } else {
            new_params.push(g.to_owned());
        }
    }
    format!(
        "{}<{}>{}",
        &head[..open_a],
        new_params.join(", "),
        &head[close_a + 1..]
    )
}

enum SigHelpCtx {
    CallArgList {
        call_nid: u32,
        is_method_call: bool,
        active_parameter: u32,
        open_byte: u32,
    },
    TupleStructPat {
        pat_nid: u32,
        active_parameter: u32,
        open_byte: u32,
    },
    RecordFields {
        record_nid: u32,
        field_list_nid: u32,
        open_byte: u32,
    },
    GenericArgs {
        owner_ident_byte: u32,
        is_method_call: bool,
        active_comma_idx: u32,
        typed_has_lifetime: bool,
        in_type_bound: bool,
        open_byte: u32,
    },
    TupleExprOrPat {
        tuple_nid: u32,
        is_pat: bool,
        active_parameter: u32,
        open_byte: u32,
    },
}

impl SigHelpCtx {
    fn open_byte(&self) -> u32 {
        match *self {
            Self::CallArgList { open_byte, .. }
            | Self::TupleStructPat { open_byte, .. }
            | Self::RecordFields { open_byte, .. }
            | Self::GenericArgs { open_byte, .. }
            | Self::TupleExprOrPat { open_byte, .. } => open_byte,
        }
    }
}

/// Find the tightest active signature-help delimiter enclosing `byte_offset` (among call args,
/// tuple struct patterns, record literals/patterns, generic arg lists, and tuple exprs/pats).
fn find_innermost_sig_help_ctx(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<SigHelpCtx> {
    let mut best: Option<SigHelpCtx> = None;
    let mut consider = |cand: SigHelpCtx| {
        if best
            .as_ref()
            .is_none_or(|b| cand.open_byte() > b.open_byte())
        {
            best = Some(cand);
        }
    };

    // Helper: ensure no nested `{ ... }` block / `match` arm list / closure sits strictly
    // inside `container_nid` and encloses `byte_offset` (prevents showing outer call sig help
    // while typing inside a multiline `match { ... }` argument without ever blocking unclosed
    // calls like `fn main() { foo(\n}`!).
    let blocked_by_nested_body = |container_nid: u32| -> bool {
        let cnd = &tree.nodes[container_nid as usize];
        let Some(tid) = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        }) else {
            return false;
        };
        for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
            if anc == container_nid {
                return false;
            }
            let ak = tree.nodes[anc as usize].kind;
            if matches!(
                ak,
                SyntaxKind::BLOCK_EXPR | SyntaxKind::MATCH_ARM_LIST | SyntaxKind::CLOSURE_EXPR
            ) {
                let and = &tree.nodes[anc as usize];
                if and.byte_start >= cnd.byte_start
                    && and.byte_end <= cnd.byte_end
                    && byte_offset > and.byte_start
                    && byte_offset < and.byte_end
                {
                    return true;
                }
            }
        }
        false
    };

    for (nid_usize, node) in tree.nodes.iter().enumerate() {
        let nid = nid_usize as u32;
        match node.kind {
            SyntaxKind::ARG_LIST => {
                let parent = node.parent;
                if parent == u32::MAX {
                    continue;
                }
                let pkind = tree.nodes[parent as usize].kind;
                if !matches!(pkind, SyntaxKind::CALL_EXPR | SyntaxKind::METHOD_CALL_EXPR) {
                    continue;
                }
                let mut lparen_end: Option<u32> = None;
                let mut rparen_start: Option<u32> = None;
                let mut commas_before = 0u32;
                for &ch in &node.children {
                    if let Child::Tok(tid) = ch {
                        let tok = tree.tokens[tid as usize];
                        match tok.kind {
                            SyntaxKind::L_PAREN if lparen_end.is_none() => {
                                lparen_end = Some(tok.byte_end);
                            }
                            SyntaxKind::R_PAREN => rparen_start = Some(tok.byte_start),
                            SyntaxKind::COMMA if tok.byte_end <= byte_offset => {
                                commas_before = commas_before.saturating_add(1);
                            }
                            _ => {}
                        }
                    }
                }
                let Some(lp_end) = lparen_end else {
                    continue;
                };
                if byte_offset < lp_end {
                    continue;
                }
                if let Some(rp_start) = rparen_start {
                    if byte_offset > rp_start {
                        continue;
                    }
                } else {
                    let tail_start = (node.byte_end as usize).min(src.len());
                    let tail_end = (byte_offset as usize).min(src.len()).max(tail_start);
                    let gap = &src[tail_start..tail_end];
                    if gap.contains(';') || gap.contains('}') {
                        continue;
                    }
                }
                if blocked_by_nested_body(nid) {
                    continue;
                }
                consider(SigHelpCtx::CallArgList {
                    call_nid: parent,
                    is_method_call: pkind == SyntaxKind::METHOD_CALL_EXPR,
                    active_parameter: commas_before,
                    open_byte: lp_end,
                });
            }
            SyntaxKind::TUPLE_STRUCT_PAT => {
                let mut lparen_end: Option<u32> = None;
                let mut rparen_start: Option<u32> = None;
                let mut commas_before = 0u32;
                let mut commas_after = 0u32;
                let mut rest_end: Option<u32> = None;
                let mut comma_after_rest_before_cursor = false;
                for &ch in &node.children {
                    match ch {
                        Child::Tok(tid) => {
                            let tok = tree.tokens[tid as usize];
                            match tok.kind {
                                SyntaxKind::L_PAREN if lparen_end.is_none() => {
                                    lparen_end = Some(tok.byte_end);
                                }
                                SyntaxKind::R_PAREN => rparen_start = Some(tok.byte_start),
                                SyntaxKind::COMMA => {
                                    if tok.byte_end <= byte_offset {
                                        commas_before = commas_before.saturating_add(1);
                                        if rest_end.is_some_and(|re| tok.byte_start >= re) {
                                            comma_after_rest_before_cursor = true;
                                        }
                                    } else {
                                        commas_after = commas_after.saturating_add(1);
                                    }
                                }
                                SyntaxKind::DOT2 if tok.byte_end <= byte_offset => {
                                    rest_end = Some(tok.byte_end);
                                }
                                _ => {}
                            }
                        }
                        Child::Node(cid) => {
                            if tree.nodes[cid as usize].kind == SyntaxKind::REST_PAT
                                && tree.nodes[cid as usize].byte_end <= byte_offset
                            {
                                rest_end = Some(tree.nodes[cid as usize].byte_end);
                            }
                        }
                    }
                }
                let Some(lp_end) = lparen_end else {
                    continue;
                };
                if byte_offset < lp_end {
                    continue;
                }
                if let Some(rp_start) = rparen_start
                    && byte_offset > rp_start
                {
                    continue;
                }
                let active_parameter = if comma_after_rest_before_cursor {
                    u32::MAX - commas_after
                } else {
                    commas_before
                };
                consider(SigHelpCtx::TupleStructPat {
                    pat_nid: nid,
                    active_parameter,
                    open_byte: lp_end,
                });
            }
            SyntaxKind::RECORD_EXPR_FIELD_LIST | SyntaxKind::RECORD_PAT_FIELD_LIST => {
                let parent = node.parent;
                if parent == u32::MAX {
                    continue;
                }
                let pkind = tree.nodes[parent as usize].kind;
                if !matches!(pkind, SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_PAT) {
                    continue;
                }
                let mut lcurly_end: Option<u32> = None;
                let mut rcurly_start: Option<u32> = None;
                for &ch in &node.children {
                    if let Child::Tok(tid) = ch {
                        let tok = tree.tokens[tid as usize];
                        match tok.kind {
                            SyntaxKind::L_CURLY if lcurly_end.is_none() => {
                                lcurly_end = Some(tok.byte_end);
                            }
                            SyntaxKind::R_CURLY => rcurly_start = Some(tok.byte_start),
                            _ => {}
                        }
                    }
                }
                let Some(lc_end) = lcurly_end else {
                    continue;
                };
                if byte_offset < lc_end {
                    continue;
                }
                if let Some(rc_start) = rcurly_start
                    && byte_offset > rc_start
                {
                    continue;
                }
                if blocked_by_nested_body(nid) {
                    continue;
                }
                consider(SigHelpCtx::RecordFields {
                    record_nid: parent,
                    field_list_nid: nid,
                    open_byte: lc_end,
                });
            }
            SyntaxKind::TUPLE_EXPR | SyntaxKind::TUPLE_PAT => {
                let mut lparen_end: Option<u32> = None;
                let mut rparen_start: Option<u32> = None;
                let mut total_commas = 0u32;
                let mut commas_before = 0u32;
                for &ch in &node.children {
                    if let Child::Tok(tid) = ch {
                        let tok = tree.tokens[tid as usize];
                        match tok.kind {
                            SyntaxKind::L_PAREN if lparen_end.is_none() => {
                                lparen_end = Some(tok.byte_end);
                            }
                            SyntaxKind::R_PAREN => rparen_start = Some(tok.byte_start),
                            SyntaxKind::COMMA => {
                                total_commas = total_commas.saturating_add(1);
                                if tok.byte_end <= byte_offset {
                                    commas_before = commas_before.saturating_add(1);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if total_commas == 0 {
                    continue;
                }
                let Some(lp_end) = lparen_end else {
                    continue;
                };
                if byte_offset < lp_end {
                    continue;
                }
                if let Some(rp_start) = rparen_start
                    && byte_offset > rp_start
                {
                    continue;
                }
                if blocked_by_nested_body(nid) {
                    continue;
                }
                consider(SigHelpCtx::TupleExprOrPat {
                    tuple_nid: nid,
                    is_pat: node.kind == SyntaxKind::TUPLE_PAT,
                    active_parameter: commas_before,
                    open_byte: lp_end,
                });
            }
            SyntaxKind::GENERIC_ARG_LIST => {
                let mut langle_end: Option<u32> = None;
                let mut rangle_start: Option<u32> = None;
                let mut commas_before = 0u32;
                let mut has_lt = false;
                for &ch in &node.children {
                    match ch {
                        Child::Tok(tid) => {
                            let tok = tree.tokens[tid as usize];
                            match tok.kind {
                                SyntaxKind::L_ANGLE if langle_end.is_none() => {
                                    langle_end = Some(tok.byte_end);
                                }
                                SyntaxKind::R_ANGLE => rangle_start = Some(tok.byte_start),
                                SyntaxKind::COMMA if tok.byte_end <= byte_offset => {
                                    commas_before = commas_before.saturating_add(1);
                                }
                                SyntaxKind::LIFETIME_IDENT if tok.byte_start < byte_offset => {
                                    has_lt = true;
                                }
                                _ => {}
                            }
                        }
                        Child::Node(cid) => {
                            if tree.nodes[cid as usize].kind == SyntaxKind::LIFETIME_ARG
                                && tree.nodes[cid as usize].byte_start < byte_offset
                            {
                                has_lt = true;
                            }
                        }
                    }
                }
                let Some(la_end) = langle_end else {
                    continue;
                };
                if byte_offset < la_end {
                    continue;
                }
                if let Some(ra_start) = rangle_start
                    && byte_offset > ra_start
                {
                    continue;
                }
                if let Some((owner_byte, is_method, in_bound)) =
                    generic_arg_list_owner(tree, src, nid, la_end - 1)
                {
                    consider(SigHelpCtx::GenericArgs {
                        owner_ident_byte: owner_byte,
                        is_method_call: is_method,
                        active_comma_idx: commas_before,
                        typed_has_lifetime: has_lt,
                        in_type_bound: in_bound,
                        open_byte: la_end,
                    });
                }
            }
            _ => {}
        }
    }

    // Also detect unclosed generic `<` when the user is actively typing (`let s: Option<|`,
    // `None::<|`, `S::<u8>::f::<(), |`, `S.f::<|`, `fn f() -> impl Trait<(), |`, `impl Tr<|`).
    if let Some(unclosed_gen) = find_unclosed_generic_ctx(tree, src, byte_offset) {
        consider(unclosed_gen);
    }

    best
}

fn generic_arg_list_owner(
    tree: &SyntaxTree,
    src: &str,
    gal_nid: u32,
    langle_start: u32,
) -> Option<(u32, bool, bool)> {
    let parent = tree.nodes[gal_nid as usize].parent;
    if parent == u32::MAX {
        return None;
    }
    let pk = tree.nodes[parent as usize].kind;
    let is_method = pk == SyntaxKind::METHOD_CALL_EXPR;
    let owner_tok = if is_method {
        tree.find_child(parent, SyntaxKind::NAME_REF)
            .and_then(|nr| tree.first_ident_tok(nr))?
    } else {
        tree.find_child(parent, SyntaxKind::NAME_REF)
            .and_then(|nr| tree.first_ident_tok(nr))?
    };
    let owner_byte = tree.tokens[owner_tok as usize].byte_start;
    let in_bound = is_generic_in_type_bound(tree, src, gal_nid, langle_start);
    Some((owner_byte, is_method, in_bound))
}

fn is_generic_in_type_bound(
    tree: &SyntaxTree,
    src: &str,
    start_nid: u32,
    langle_start: u32,
) -> bool {
    for anc in tree.ancestors(start_nid) {
        match tree.nodes[anc as usize].kind {
            SyntaxKind::IMPL_TRAIT_TYPE
            | SyntaxKind::DYN_TRAIT_TYPE
            | SyntaxKind::TYPE_BOUND
            | SyntaxKind::TYPE_BOUND_LIST => return true,
            SyntaxKind::IMPL => return false,
            _ => {}
        }
    }
    // Textual fallback for incomplete `fn f() -> impl Trait<` where parser recovery didn't close `IMPL_TRAIT_TYPE`.
    let line_start = src[..langle_start as usize]
        .rfind('\n')
        .map_or(0, |p| p + 1);
    let prefix = src[line_start..langle_start as usize].trim_start();
    if prefix.starts_with("impl ") || prefix.starts_with("impl<") {
        return false;
    }
    prefix.contains("impl ") || prefix.contains("dyn ")
}

fn find_unclosed_generic_ctx(tree: &SyntaxTree, src: &str, byte_offset: u32) -> Option<SigHelpCtx> {
    let end = (byte_offset as usize).min(src.len());
    let start = end.saturating_sub(512);
    let start = src.ceil_char_boundary(start);
    let slice = &src[start..end];
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, start + r.start, start + r.end));
    }
    let mut angle_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut commas = 0u32;
    let mut has_lt = false;
    let mut found_idx: Option<usize> = None;

    for idx in (0..toks.len()).rev() {
        let (k, _, _) = toks[idx];
        match k {
            SyntaxKind::R_ANGLE => angle_d += 1,
            SyntaxKind::L_ANGLE => {
                if angle_d == 0 && paren_d == 0 && brack_d == 0 {
                    found_idx = Some(idx);
                    break;
                }
                angle_d = (angle_d - 1).max(0);
            }
            SyntaxKind::R_PAREN => paren_d += 1,
            SyntaxKind::L_PAREN => {
                if paren_d == 0 {
                    break;
                }
                paren_d -= 1;
            }
            SyntaxKind::R_BRACK => brack_d += 1,
            SyntaxKind::L_BRACK => {
                if brack_d == 0 {
                    break;
                }
                brack_d -= 1;
            }
            SyntaxKind::SEMICOLON | SyntaxKind::L_CURLY | SyntaxKind::R_CURLY
                if paren_d == 0 && brack_d == 0 =>
            {
                break;
            }
            SyntaxKind::COMMA if angle_d == 0 && paren_d == 0 && brack_d == 0 => {
                commas = commas.saturating_add(1);
            }
            SyntaxKind::LIFETIME_IDENT if angle_d == 0 && paren_d == 0 && brack_d == 0 => {
                has_lt = true;
            }
            _ => {}
        }
    }

    let la_idx = found_idx?;
    let (_, la_s, la_e) = toks[la_idx];
    if la_idx == 0 {
        return None;
    }
    // Require `<` to be preceded by `::` (turbofish) OR immediately by an `IDENT` (no space, e.g. `Option<`).
    let mut owner_idx = la_idx - 1;
    let mut saw_turbofish = false;
    if toks[owner_idx].0 == SyntaxKind::COLON2 {
        saw_turbofish = true;
        if owner_idx == 0 {
            return None;
        }
        owner_idx -= 1;
    } else if toks[owner_idx].0 == SyntaxKind::COLON
        && owner_idx > 0
        && toks[owner_idx - 1].0 == SyntaxKind::COLON
    {
        saw_turbofish = true;
        if owner_idx < 2 {
            return None;
        }
        owner_idx -= 2;
    }
    let (ok, os, oe) = toks[owner_idx];
    if !crate::syntax_tree::is_ident_like(ok) {
        return None;
    }
    if !saw_turbofish && oe != la_s {
        return None;
    }
    // Check if `owner_idx` is preceded by `.` (`S.f::<`) -> method call!
    let is_method = owner_idx > 0 && toks[owner_idx - 1].0 == SyntaxKind::DOT;
    let owner_byte = os as u32;
    let in_bound = tree.find_token_at(owner_byte).map_or_else(
        || {
            let ls = src[..la_s].rfind('\n').map_or(0, |p| p + 1);
            let pfx = src[ls..la_s].trim_start();
            !pfx.starts_with("impl ") && (pfx.contains("impl ") || pfx.contains("dyn "))
        },
        |t| is_generic_in_type_bound(tree, src, tree.tokens[t as usize].parent, la_s as u32),
    );
    Some(SigHelpCtx::GenericArgs {
        owner_ident_byte: owner_byte,
        is_method_call: is_method,
        active_comma_idx: commas,
        typed_has_lifetime: has_lt,
        in_type_bound: in_bound,
        open_byte: la_e as u32,
    })
}

fn find_local_fn_ref_init(tree: &SyntaxTree, decl_start: u32) -> Option<u32> {
    let tid = tree.find_token_at(decl_start)?;
    let let_nid = tree
        .ancestors(tree.tokens[tid as usize].parent)
        .into_iter()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::LET_STMT)?;
    let mut seen_eq = false;
    for &ch in &tree.nodes[let_nid as usize].children {
        match ch {
            Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::EQ => seen_eq = true,
            Child::Node(cid) if seen_eq => {
                let mut cur = cid;
                let mut saw_ref = false;
                loop {
                    match tree.nodes[cur as usize].kind {
                        SyntaxKind::REF_EXPR => {
                            saw_ref = true;
                            cur = tree.child_nodes(cur).next()?;
                        }
                        SyntaxKind::PAREN_EXPR => {
                            cur = tree.child_nodes(cur).next()?;
                        }
                        SyntaxKind::PATH_EXPR if saw_ref => {
                            return find_callee_path_ident_tok(tree, cur);
                        }
                        _ => return None,
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn build_generic_fn_bound_signature_help(
    tree: &SyntaxTree,
    src: &str,
    decl_start: u32,
    active_parameter: u32,
) -> Option<SignatureHelpInfo> {
    let tid = tree.find_token_at(decl_start)?;
    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
    let param_nid = ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::PARAM)?;
    let fn_nid = ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;
    // Check inline `GENERIC_PARAM_LIST` (`F: FnOnce(u8, u16) -> i32`), `WHERE_CLAUSE`,
    // and direct `impl Fn/FnMut/FnOnce(...)` / `dyn Fn/FnMut/FnOnce(...)` parameter types.
    let extract_fn_bound = |bounds_txt: &str| -> Option<String> {
        for kw in ["FnOnce(", "FnMut(", "Fn("] {
            if let Some(pos) = bounds_txt.find(kw) {
                let tail = &bounds_txt[pos..];
                let paren_open = tail.find('(')?;
                let paren_close = find_matching_delim(tail, paren_open, b'(', b')')?;
                let after = tail[paren_close + 1..].trim_start();
                let mut end_idx = paren_close + 1;
                if let Some(rest_arrow) = after.strip_prefix("->") {
                    // Take return type up to top-level `+`, `,`, `{`, `;`, or `>`.
                    let mut depth = 0i32;
                    let mut r_end = rest_arrow.len();
                    for (idx, b) in rest_arrow.bytes().enumerate() {
                        match b {
                            b'(' | b'<' | b'[' => depth += 1,
                            b')' | b'>' | b']' => {
                                if depth == 0 {
                                    r_end = idx;
                                    break;
                                }
                                depth -= 1;
                            }
                            b'+' | b',' | b'{' | b';' if depth == 0 => {
                                r_end = idx;
                                break;
                            }
                            _ => {}
                        }
                    }
                    let ret = rest_arrow[..r_end].trim();
                    let head = &tail[..end_idx];
                    return Some(if ret.is_empty() || ret == "()" {
                        format!("impl {head}")
                    } else {
                        format!("impl {head} -> {ret}")
                    });
                }
                end_idx = end_idx.min(tail.len());
                return Some(format!("impl {}", &tail[..end_idx]));
            }
        }
        None
    };

    // Direct `impl FnMut(&str, &mut String)` / `&mut dyn Fn(...)` parameter type.
    if let Some(direct_ty) = tree.child_nodes(param_nid).find(|&c| {
        matches!(
            tree.nodes[c as usize].kind,
            SyntaxKind::IMPL_TRAIT_TYPE | SyntaxKind::DYN_TRAIT_TYPE | SyntaxKind::REF_TYPE
        )
    }) && let Some(label) = extract_fn_bound(tree.node_text(src, direct_ty))
    {
        return Some(build_sig_help_no_doc(label, false, active_parameter));
    }

    let param_ty = tree
        .child_nodes(param_nid)
        .find(|&c| tree.nodes[c as usize].kind == SyntaxKind::PATH_TYPE)?;
    let gp_name = tree.node_text(src, param_ty).trim();
    if gp_name.is_empty() || gp_name.contains("::") {
        return None;
    }

    let mut bound_label = None;
    if let Some(gpl) = tree.find_child(fn_nid, SyntaxKind::GENERIC_PARAM_LIST) {
        for gp in tree.child_nodes(gpl) {
            if tree.nodes[gp as usize].kind == SyntaxKind::TYPE_PARAM
                && let Some(nn) = tree.find_child(gp, SyntaxKind::NAME)
                && tree.node_text(src, nn).trim() == gp_name
                && let Some(tbl) = tree.find_child(gp, SyntaxKind::TYPE_BOUND_LIST)
            {
                bound_label = extract_fn_bound(tree.node_text(src, tbl));
                if bound_label.is_some() {
                    break;
                }
            }
        }
    }
    if bound_label.is_none()
        && let Some(wc) = tree.find_child(fn_nid, SyntaxKind::WHERE_CLAUSE)
    {
        for wp in tree.child_nodes(wc) {
            if tree.nodes[wp as usize].kind == SyntaxKind::WHERE_PRED
                && let Some(pt) = tree.find_child(wp, SyntaxKind::PATH_TYPE)
                && tree.node_text(src, pt).trim() == gp_name
                && let Some(tbl) = tree.find_child(wp, SyntaxKind::TYPE_BOUND_LIST)
            {
                bound_label = extract_fn_bound(tree.node_text(src, tbl));
                if bound_label.is_some() {
                    break;
                }
            }
        }
    }

    Some(build_sig_help_no_doc(bound_label?, false, active_parameter))
}

fn build_nested_fn_signature_help(
    tree: &SyntaxTree,
    src: &str,
    decl_start: u32,
    active_parameter: u32,
) -> Option<SignatureHelpInfo> {
    let tid = tree.find_token_at(decl_start)?;
    let fn_nid = tree
        .ancestors(tree.tokens[tid as usize].parent)
        .into_iter()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;
    let raw = tree
        .node_text(src, fn_nid)
        .split(['{', ';'])
        .next()
        .unwrap_or("")
        .trim();
    let clean = strip_where_clause_from_sig(&clean_sig_attrs(raw));
    if clean.is_empty() {
        return None;
    }
    Some(build_sig_help_no_doc(clean, false, active_parameter))
}

fn build_local_trait_fn_signature_help(
    tree: &SyntaxTree,
    src: &str,
    item_nid: u32,
    kind: SyntaxKind,
    fn_name: &str,
    active_parameter: u32,
) -> Option<SignatureHelpInfo> {
    if kind != SyntaxKind::TRAIT {
        return None;
    }
    let ail = tree.find_child(item_nid, SyntaxKind::ASSOC_ITEM_LIST)?;
    let target = crate::sig::strip_raw_ident(fn_name);
    for ch in tree.child_nodes(ail) {
        if tree.nodes[ch as usize].kind == SyntaxKind::FN
            && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
            && let Some(tid) = tree.first_ident_tok(nn)
            && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == target
        {
            let raw = tree
                .node_text(src, ch)
                .split(['{', ';'])
                .next()
                .unwrap_or("")
                .trim();
            let clean = strip_where_clause_from_sig(&clean_sig_attrs(raw));
            let label = rewrite_ufcs_self_param(&clean, "Self");
            return Some(build_sig_help_no_doc(label, true, active_parameter));
        }
    }
    None
}

fn strip_where_clause_from_sig(sig: &str) -> String {
    let bytes = sig.as_bytes();
    let mut paren = 0i32;
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'w' if paren == 0
                && angle == 0
                && brack == 0
                && sig[i..].starts_with("where")
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
                && bytes.get(i + 5).is_none_or(|&b| b.is_ascii_whitespace()) =>
            {
                return sig[..i].trim_end().to_owned();
            }
            _ => {}
        }
        i += 1;
    }
    sig.trim().to_owned()
}

fn rewrite_ufcs_self_param(label: &str, self_ty: &str) -> String {
    let Some(open_p) = label.find('(') else {
        return label.to_owned();
    };
    let Some(close_p) = find_matching_delim(label, open_p, b'(', b')') else {
        return label.to_owned();
    };
    let inner = &label[open_p + 1..close_p];
    let parts = split_top_level_csv(inner);
    let Some(first) = parts.first() else {
        return label.to_owned();
    };
    let f = first.trim();
    let replacement = if f == "&self" {
        format!("self: &{self_ty}")
    } else if f == "&mut self" {
        format!("self: &mut {self_ty}")
    } else if f == "self" || f == "mut self" {
        format!("self: {self_ty}")
    } else {
        return label.to_owned();
    };
    let mut new_parts = vec![replacement];
    for p in parts.into_iter().skip(1) {
        new_parts.push(p.trim().to_owned());
    }
    format!(
        "{}({}){}",
        &label[..open_p],
        new_parts.join(", "),
        &label[close_p + 1..]
    )
}

fn split_fn_ret_type(sig: &str) -> Option<&str> {
    let open_p = sig.find('(')?;
    let close_p = find_matching_delim(sig, open_p, b'(', b')')?;
    let rest = sig[close_p + 1..].trim_start();
    rest.strip_prefix("->")
}

fn find_item_generic_angle(sig: &str, kind_kw: &str) -> Option<usize> {
    let kw_pos = sig.find(kind_kw)?;
    let after_kw = kw_pos + kind_kw.len();
    let bytes = sig.as_bytes();
    let mut i = after_kw;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => return Some(i),
            b'(' | b'{' | b';' | b'=' | b':' => return None,
            _ => i += 1,
        }
    }
    None
}

fn infer_simple_literal_ty(raw: &str) -> &'static str {
    let t = raw.trim();
    if t.is_empty() || t == "_" {
        return "{unknown}";
    }
    if t == "true" || t == "false" {
        return "bool";
    }
    if t.starts_with('"') || t.starts_with("r\"") || t.starts_with("r#") {
        return "&str";
    }
    if t.starts_with('\'') {
        return "char";
    }
    if t.starts_with("b'") {
        return "u8";
    }
    if let Some(ty) = crate::std_tables::infer_numeric_literal_type(t) {
        return ty;
    }
    "{unknown}"
}

/// Locate the final identifier token of a `CALL_EXPR`'s callee `PATH_EXPR` (e.g. `with_params`
/// in `DiskConfig::with_params(...)` or `with_capacity` in `Vec::<u8>::with_capacity(...)`).
fn find_callee_path_ident_tok(tree: &SyntaxTree, mut callee_nid: u32) -> Option<u32> {
    while tree.nodes[callee_nid as usize].kind == SyntaxKind::PAREN_EXPR {
        callee_nid = tree.child_nodes(callee_nid).next()?;
    }
    if tree.nodes[callee_nid as usize].kind != SyntaxKind::PATH_EXPR {
        return None;
    }
    let path_nid = tree.find_child(callee_nid, SyntaxKind::PATH)?;
    let seg_nid = tree.find_child(path_nid, SyntaxKind::PATH_SEGMENT)?;
    let name_ref = tree.find_child(seg_nid, SyntaxKind::NAME_REF)?;
    tree.first_ident_tok(name_ref)
}

/// Locate the `CLOSURE_EXPR` initializer bound by a `let` statement declaring the local at
/// `decl_start` (unwrapping enclosing parentheses).
fn find_local_closure_init(tree: &SyntaxTree, decl_start: u32) -> Option<u32> {
    let tid = tree.find_token_at(decl_start)?;
    let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);
    let let_nid = ancestors
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::LET_STMT)?;
    let mut seen_eq = false;
    for &ch in &tree.nodes[let_nid as usize].children {
        match ch {
            Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::EQ => seen_eq = true,
            Child::Node(cid) if seen_eq => {
                let mut cur = cid;
                while tree.nodes[cur as usize].kind == SyntaxKind::PAREN_EXPR {
                    let Some(next) = tree.child_nodes(cur).next() else {
                        break;
                    };
                    cur = next;
                }
                if tree.nodes[cur as usize].kind == SyntaxKind::CLOSURE_EXPR {
                    return Some(cur);
                }
                break;
            }
            _ => {}
        }
    }
    None
}

/// Format `SignatureHelpInfo` for a closure expression (`let f = |a: i32, b: &str| { a }`,
/// `let q = |u: i32| outer(u, 1)`, or `(|arg: Point| arg.y)(v)`) combining AST parameter names
/// with Tier 2 inferred parameter & return types.
fn build_closure_signature_help(
    tree: &SyntaxTree,
    src: &str,
    closure_nid: u32,
    inferred_ty: Option<&TypeExpr>,
    active_parameter: u32,
) -> Option<SignatureHelpInfo> {
    let is_async = inferred_ty.is_some_and(TypeExpr::is_async_closure)
        || tree.nodes[closure_nid as usize].children.iter().any(|c| {
            matches!(*c, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ASYNC_KW)
        });
    let mut param_parts: Vec<String> = Vec::new();
    if let Some(pl) = tree.find_child(closure_nid, SyntaxKind::PARAM_LIST) {
        let mut idx = 0usize;
        for param in tree.child_nodes(pl) {
            if tree.nodes[param as usize].kind != SyntaxKind::PARAM {
                continue;
            }
            let mut pat_node = None;
            let mut ty_node = None;
            let mut seen_colon = false;
            for &ch in &tree.nodes[param as usize].children {
                match ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::COLON => {
                        seen_colon = true;
                    }
                    Child::Node(cid) => {
                        let ck = tree.nodes[cid as usize].kind;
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
            let pat_txt = pat_node
                .map(|p| tree.node_text(src, p).trim())
                .unwrap_or("_");
            let ty_txt = if let Some(tn) = ty_node {
                clean_sig_attrs(tree.node_text(src, tn).trim())
            } else if let Some(it) = inferred_ty.and_then(|t| t.args.get(idx)) {
                it.display_string()
            } else {
                "_".to_owned()
            };
            param_parts.push(format!("{pat_txt}: {ty_txt}"));
            idx += 1;
        }
    }
    let ret_str = inferred_ty
        .and_then(TypeExpr::callable_output)
        .map(TypeExpr::display_string)
        .or_else(|| {
            tree.find_child(closure_nid, SyntaxKind::RET_TYPE)
                .map(|rn| {
                    let raw = tree.node_text(src, rn).trim();
                    clean_sig_attrs(raw.strip_prefix("->").unwrap_or(raw).trim())
                })
        })
        .filter(|r| !r.is_empty() && r != "()" && r != "_");
    let head = if is_async { "impl AsyncFn" } else { "impl Fn" };
    let label = match ret_str {
        Some(r) => format!("{head}({}) -> {r}", param_parts.join(", ")),
        None => format!("{head}({})", param_parts.join(", ")),
    };
    Some(build_sig_help_no_doc(label, false, active_parameter))
}

/// Format `SignatureHelpInfo` for a local callable parameter (`f: fn(i32) -> i32` or `impl Fn(...)`).
fn build_callable_type_signature_help(
    ty: &TypeExpr,
    active_parameter: u32,
) -> Option<SignatureHelpInfo> {
    let params_str: Vec<String> = ty.args.iter().map(TypeExpr::display_string).collect();
    let ret_str = ty
        .callable_output()
        .map(TypeExpr::display_string)
        .filter(|r| !r.is_empty() && r != "()" && r != "_");
    let head = if ty.is_fn_ptr() {
        "fn"
    } else if ty.is_async_closure() {
        "impl AsyncFn"
    } else {
        "impl Fn"
    };
    let label = match ret_str {
        Some(r) => format!("{head}({}) -> {r}", params_str.join(", ")),
        None => format!("{head}({})", params_str.join(", ")),
    };
    Some(build_sig_help_no_doc(label, false, active_parameter))
}
