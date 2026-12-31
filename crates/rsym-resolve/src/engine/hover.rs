//! Hover (`textDocument/hover`, `experimental/hoverRange`), doc comment/macro extraction,
//! cross-crate privacy formatting, and built-in keyword/lint/literal hover synthesis.

use super::hover_fmt::*;
use super::*;

impl NavEngine {
    pub fn hover(&self, file: &Path, line: u32, col: u32) -> io::Result<Option<HoverInfo>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        let mut loc_cache = EphemeralLineCache::default();
        self.hover_in_source_inner(
            SourcePosCtx {
                crate_id,
                file_id,
                resolved_path: &resolved_path,
                src: &src,
                byte_offset,
                overlay: None,
            },
            &mut loc_cache,
            0,
        )
    }

    /// Hover at an exact byte offset, optionally using an unsaved editor buffer `src_override`.
    pub fn hover_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Option<HoverInfo>> {
        self.hover_with_overlay(file, byte_offset, src_override, None)
    }

    pub fn hover_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<HoverInfo>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.hover_with_overlay_cache(file, byte_offset, src_override, overlay, &mut loc_cache)
    }

    pub fn hover_with_overlay_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<HoverInfo>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                self.hover_in_source_inner(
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

    fn hover_in_source_inner(
        &self,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
        macro_unwrap_depth: u8,
    ) -> io::Result<Option<HoverInfo>> {
        let SourcePosCtx {
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            overlay,
        } = pos;
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            overlay,
        );
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);

        // Unwrap enclosing item/expression macros (`assert!(...)`, `assert_eq!(...)`, `format!(...)`,
        // `vec![...]`, `cfg_rt! { ... }`, `pin_project! { ... }`) with exact 1-to-1 byte offsets
        // so hover inside macro arguments matches `goto_def`!
        let cursor_is_string_lit = tree
            .find_token_at(byte_offset)
            .is_some_and(|tid| tree.tokens[tid as usize].kind == SyntaxKind::STRING);
        if macro_unwrap_depth < 3
            && !cursor_is_string_lit
            && (analysis.target.is_none()
                || crate::cursor::is_inside_macro_token_tree(&tree, byte_offset))
            && !matches!(analysis.target, Some(CursorTarget::MacroCall { .. }))
            && !crate::cursor::is_inside_attr(&tree, byte_offset)
            && let Some(unwrapped) = Self::try_unwrap_macro_source_at(&tree, src, byte_offset)
            && let Some(info) = self.hover_in_source_inner(
                pos.with_src(&unwrapped),
                loc_cache,
                macro_unwrap_depth + 1,
            )?
        {
            return Ok(Some(info));
        }

        // Run ephemeral Tier 2 analysis ONLY when inside a function body (skipping top-level
        // items, `DefName`s, `use` paths, and macro invocations) to obtain instantiated local/method/field types!
        let needs_t2 = analysis.enclosing_fn_name.is_some()
            && !matches!(
                analysis.target,
                Some(
                    CursorTarget::DefName { .. }
                        | CursorTarget::UsePath { .. }
                        | CursorTarget::MacroCall { .. }
                )
            );
        let t2 = if needs_t2 {
            self.analyze_fn_at_cursor(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                byte_offset,
                overlay,
            )
        } else {
            None
        };

        // 1. Hovering a local variable (`let x`, closure param `|x|`, `for x`, `if let`, `match`, fn param):
        if let Some(ref t2res) = t2
            && let Some((ref name, ref ty, decl_start, decl_len)) = t2res.cursor_local
            && !matches!(
                analysis.target,
                Some(
                    CursorTarget::MethodCall { .. }
                        | CursorTarget::FieldAccess { .. }
                        | CursorTarget::RecordField { .. }
                        | CursorTarget::UsePath { .. }
                        | CursorTarget::MacroCall { .. }
                )
            )
            && self
                .resolve_const_or_unit_ident_pat(
                    &tree,
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    resolved_path,
                    overlay,
                    loc_cache,
                )
                .is_none()
        {
            let disp = ty.display_string();
            let mut def = self.format_local_def(
                crate_id,
                resolved_path,
                src,
                name,
                decl_start,
                decl_len,
                Some(&disp),
            );
            // Distinguish fn/closure parameters & `self` from `let` bindings (`param: i32`, `self: &Scene`).
            if name == "self" || is_param_binding_decl(&tree, decl_start) {
                def.signature = format!("{name}: {disp}");
            }
            return Ok(Some(HoverInfo {
                def,
                doc: None,
                container: None,
                instantiated_type: Some(disp),
                span: analysis.cursor_span,
            }));
        }

        // 1b. Hovering a generic type/const parameter (`T: Copy` in signature, body, or decl):
        if let Some(gp) = resolve_generic_type_param_in_tree(&tree, src, byte_offset) {
            let def = self.format_generic_param_def(crate_id, resolved_path, src, &gp);
            return Ok(Some(bare_hover(def, analysis.cursor_span)));
        }

        // 1c. Hovering a tuple index field (`pair.0` on a tuple struct or `tup.0` on a tuple):
        if let Some(ref t2res) = t2
            && let Some((adt_opt, fidx, is_pub, ref fty)) = t2res.cursor_tuple_field
        {
            if let Some(adt_def) = adt_opt {
                let raw_fty_opt = self.resolver.def_info(adt_def, overlay).and_then(|info| {
                    let (_, tfields) = parse_adt_generics_and_tuple_fields(&info.signature);
                    tfields.get(fidx).cloned()
                });
                let display_fty = raw_fty_opt.as_ref().unwrap_or(fty);
                if let Some(def) = self.format_tuple_field_def(
                    adt_def,
                    fidx,
                    is_pub,
                    display_fty,
                    overlay,
                    loc_cache,
                ) {
                    let inst = {
                        let raw_s = display_fty.display_string();
                        let concrete_s = fty.display_string();
                        (raw_s != concrete_s).then_some(concrete_s)
                    };
                    return Ok(Some(HoverInfo {
                        def,
                        doc: None,
                        container: None,
                        instantiated_type: inst,
                        span: analysis.cursor_span,
                    }));
                }
            }
            let ty_str = fty.display_string();
            let mut def = self.format_local_def(
                crate_id,
                resolved_path,
                src,
                &fidx.to_string(),
                byte_offset,
                1,
                None,
            );
            def.signature = format!("{fidx}: {ty_str}");
            return Ok(Some(bare_hover(def, analysis.cursor_span)));
        }

        // 1c-bis. Hovering a numeric tuple struct field in a record literal/pattern (`Foo { 0: 0 }`).
        if let Some(CursorTarget::RecordField {
            ref struct_path,
            is_global,
            ref field_name,
        }) = analysis.target
            && let Ok(fidx) = field_name.parse::<usize>()
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let segs: Vec<&str> = struct_path.iter().map(String::as_str).collect();
            for ty_def in self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &segs,
                is_global,
                0,
                overlay,
            ) {
                let concrete = self
                    .resolver
                    .unwrap_type_alias_with_overlay(ty_def, 0, overlay);
                if let Some(info) = self.resolver.def_info(concrete, overlay) {
                    let (_, tfields) = parse_adt_generics_and_tuple_fields(&info.signature);
                    if let Some(fty) = tfields.get(fidx) {
                        let is_pub = is_tuple_field_pub(&info.signature, fidx);
                        if let Some(def) = self
                            .format_tuple_field_def(concrete, fidx, is_pub, fty, overlay, loc_cache)
                        {
                            return Ok(Some(bare_hover(def, analysis.cursor_span)));
                        }
                    }
                }
            }
        }

        // 1c-ter. Bare `IDENT_PAT` matching a `const` / unit `Variant` / unit `struct` (`hover_const_pat`).
        if let Some(pat_defs) = self.resolve_const_or_unit_ident_pat(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            resolved_path,
            overlay,
            loc_cache,
        ) && let Some(first) = pat_defs.first()
            && first.local_def < u32::MAX - 2
            && let Some(hov) = self.build_hover_for_def(
                GlobalDefId {
                    crate_id: first.crate_id,
                    local_def: first.local_def,
                },
                None,
                analysis.cursor_span,
                overlay,
                loc_cache,
            )
        {
            return Ok(Some(hov));
        }

        // 1d. Hovering a lexically scoped nested `fn` inside a function body (shadows same-named globals).
        match crate::refs::lookup_nested_fn_at_cursor(
            &tree,
            src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            resolved_path,
        ) {
            crate::refs::NestedFnLookup::Unique(def) => {
                return Ok(Some(bare_hover(def, analysis.cursor_span)));
            }
            crate::refs::NestedFnLookup::Ambiguous(_) => {
                return Ok(None);
            }
            crate::refs::NestedFnLookup::NotFound => {}
        }

        // Check block-local item associated paths (`struct u8; impl u8 { const MAX: i32 = 12; } u8::MAX`)
        // before module/primitive resolution so shadowed names never show wrong Hover info.
        if let Some(CursorTarget::Path {
            ref segments,
            is_global,
        }) = analysis.target
            && !is_global
            && segments.len() >= 2
            && let Some(LexicalTypeBinding::LocalItem {
                block_nid,
                item_nid,
                kind,
            }) =
                self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, &segments[0])
        {
            if segments.len() == 2 {
                let defs = self.resolve_local_item_assoc_defs(
                    &tree,
                    pos,
                    block_nid,
                    item_nid,
                    kind,
                    &segments[1],
                );
                if defs.len() == 1 {
                    return Ok(Some(bare_hover(
                        defs.into_iter().next().unwrap(),
                        analysis.cursor_span,
                    )));
                }
            }
            return Ok(None);
        }

        // 2. Non-local symbol: reuse `t2` directly (eliminates duplicate Tier 2 analysis!) and
        //    enforce strict zero-lie Hover policy:
        //    - `Exact` / `Inferred`: render authoritative signature + instantiated type + docs.
        //    - `Fallback` (global FST name guess): NEVER impersonate an unrelated symbol!
        //    - `Ambiguous` (>1 semantic target): disambiguate non-macro for non-macro paths; if
        //      still genuinely ambiguous, refuse to impersonate an arbitrary single target.
        let resolution = self.resolve_cursor_target_with_confidence(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            &analysis,
            overlay,
            t2.as_ref(),
        );
        let target_id = match resolution.confidence {
            ResolutionConfidence::Fallback => None,
            ResolutionConfidence::Exact | ResolutionConfidence::Inferred => {
                resolution.defs.into_iter().next()
            }
            ResolutionConfidence::Ambiguous => {
                if matches!(analysis.target, Some(CursorTarget::UsePath { .. })) {
                    // Inside `use self::my::Bar;` on `my`, prefer `DefKind::Module` when
                    // followed by `::` so a same-named `fn my()` never blocks module hover.
                    let is_mod_prefix =
                        next_path_segment_after_cursor(&tree, src, byte_offset).is_some();
                    let mods: Vec<GlobalDefId> = if is_mod_prefix {
                        resolution
                            .defs
                            .iter()
                            .copied()
                            .filter(|&gid| {
                                matches!(
                                    self.resolver.def_kind(gid, overlay),
                                    Some(DefKind::Module | DefKind::Enum | DefKind::Trait)
                                )
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let single_non_macro = || -> Option<GlobalDefId> {
                        let mut found = None;
                        for &gid in &resolution.defs {
                            if self.resolver.def_kind(gid, overlay).is_some_and(|kind| {
                                !matches!(kind, DefKind::MacroRules | DefKind::MacroDef)
                            }) {
                                if found.is_some() {
                                    return None;
                                }
                                found = Some(gid);
                            }
                        }
                        found
                    };
                    if mods.len() == 1 {
                        Some(mods[0])
                    } else {
                        single_non_macro()
                    }
                } else if matches!(analysis.target, Some(CursorTarget::Path { .. })) {
                    let mut found = None;
                    for &gid in &resolution.defs {
                        if self.resolver.def_kind(gid, overlay).is_some_and(|kind| {
                            !matches!(kind, DefKind::MacroRules | DefKind::MacroDef)
                        }) {
                            if found.is_some() {
                                found = None;
                                break;
                            }
                            found = Some(gid);
                        }
                    }
                    found
                } else {
                    None
                }
            }
        };
        let Some(target_id) = target_id else {
            let ast = NavAstCtx {
                tree: &tree,
                crate_id,
                file_id,
                src,
                overlay,
            };
            // Hover on block-local item declaration `DefName` inside a const/fn block
            // (e.g. `mod m { const _: () = { mod m2 { const C: () = (); } }; }`).
            if let Some(CursorTarget::DefName { byte_start, .. }) = analysis.target
                && let Some(hov) = self.hover_block_scoped_def_name(
                    &tree,
                    crate_id,
                    src,
                    resolved_path,
                    byte_start,
                    analysis.cursor_span,
                )
            {
                return Ok(Some(hov));
            }
            // Hover on `#[derive(Copy)]` input macro (`hover_derive_input`).
            if analysis.target.is_none()
                && let Some((segs, is_global, is_final)) =
                    crate::cursor::derive_macro_at(&tree, src, byte_offset)
                && is_final
                && let Some((from_mod, inline_path, enclosing_item)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            {
                let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                let path_hits = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &seg_refs,
                    is_global,
                    0,
                    overlay,
                );
                if let Some(gid) = path_hits.into_iter().find(|&g| {
                    self.resolver
                        .def_kind(g, overlay)
                        .is_some_and(|k| matches!(k, DefKind::MacroDef | DefKind::MacroRules))
                }) && let Some(hov) =
                    self.build_hover_for_def(gid, None, analysis.cursor_span, overlay, loc_cache)
                {
                    return Ok(Some(hov));
                }
            }
            // Hover on `use self as foo;` / `use crate as foo;` / `use super as foo;` / `use bar::{self as foo};`.
            if let Some(hov) = self.hover_use_rename_special(ast, byte_offset, loc_cache) {
                return Ok(Some(hov));
            }
            // Hover on `#[derive(Trait)]` associated fn call (`Foo::clone()`).
            if let Some(CursorTarget::Path {
                ref segments,
                is_global,
            }) = analysis.target
                && segments.len() >= 2
                && let Some((from_mod, inline_path, enclosing_item)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                && let Some(hov) = self.hover_derived_trait_assoc_call(
                    NavCursor {
                        tree: &tree,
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
                    segments,
                    is_global,
                    loc_cache,
                )
            {
                return Ok(Some(hov));
            }
            // Hover on overloaded operators (`*s` -> `impl Deref for Struct\nfn deref(...)`).
            if analysis.target.is_none()
                && let Some(op_defs) =
                    self.resolve_operator_goto(&tree, crate_id, file_id, src, byte_offset, overlay)
                && let Some(gid) = op_defs.into_iter().next()
                && let Some(hov) =
                    self.build_hover_for_def(gid, None, analysis.cursor_span, overlay, loc_cache)
            {
                return Ok(Some(hov));
            }
            // Intra-doc link hover (`[Point]`, `[foo::helper]`, `[label](Self::One)`, `#[doc = "..."]`).
            if let Some((doc_segs, is_global, link_span)) =
                crate::cursor::extract_doc_link_at_offset(src, byte_offset)
            {
                let resolved = self.resolve_doc_link_defs(ast, byte_offset, &doc_segs, is_global);
                if let Some(gid) = resolved.into_iter().next() {
                    return Ok(self.build_hover_for_def(
                        gid,
                        None,
                        Some(link_span),
                        overlay,
                        loc_cache,
                    ));
                }
            }
            // Short builtin primitive hover (`i32`, `u8`, `bool`, `str`, `usize`, etc.), preferring
            // `mod prim_<name>` docs in `libstd`/`std`/`core` when present!
            if let Some(ref ident) = analysis.ident_at_cursor
                && let Some(prim_doc) = builtin_primitive_hover_doc(ident)
                && is_type_position_token(&tree, byte_offset)
            {
                let std_doc = self
                    .find_primitive_doc_module(crate_id, ident, overlay)
                    .and_then(|gid| self.read_def_doc_with_fallback(gid, overlay, loc_cache));
                let mut def = self.format_local_def(
                    crate_id,
                    resolved_path,
                    src,
                    ident,
                    byte_offset,
                    ident.len() as u32,
                    None,
                );
                def.kind = "primitive".to_owned();
                def.module_path = "primitive".to_owned();
                def.crate_name = "primitive".to_owned();
                def.signature = ident.clone();
                return Ok(Some(HoverInfo {
                    def,
                    doc: Some(std_doc.unwrap_or_else(|| prim_doc.to_owned())),
                    container: None,
                    instantiated_type: None,
                    span: analysis.cursor_span,
                }));
            }
            // Hover on implicit format string argument (`format_args!("{aaaaa}")`, `foo!(r"{aaaaa}")`).
            if let Some((fmt_ident, fmt_span)) =
                crate::cursor::extract_format_arg_ident_any_macro_at(&tree, src, byte_offset)
            {
                let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
                let cfg_eval =
                    |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
                if let Some(local) = resolve_local_name_in_tree_with_cfg(
                    &tree,
                    src,
                    byte_offset,
                    &fmt_ident,
                    Some(&cfg_eval),
                ) && let Some(lt2) = self.analyze_fn_at_cursor(
                    &tree,
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    local.decl_start,
                    overlay,
                ) && let Some((ref name, ref ty, decl_start, decl_len)) = lt2.cursor_local
                {
                    let disp = ty.display_string();
                    let mut def = self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        name,
                        decl_start,
                        decl_len,
                        Some(&disp),
                    );
                    if name == "self" || is_param_binding_decl(&tree, decl_start) {
                        def.signature = format!("{name}: {disp}");
                    }
                    return Ok(Some(HoverInfo {
                        def,
                        doc: None,
                        container: None,
                        instantiated_type: Some(disp),
                        span: Some(fmt_span),
                    }));
                }
            }
            // Lifetimes (`'lifetime`), keywords (`return`, `move`, `fn`), inert attributes (`#[doc]`),
            // lints, literals (`"..."`, `b"..."`, `c"..."`, `1.0`, `42`), and `_` placeholders.
            if let Some(hov) = self.hover_token_builtin(&tree, pos, loc_cache) {
                return Ok(Some(hov));
            }
            return Ok(None);
        };
        let Some(mut def) = self.format_resolved_def(target_id, overlay, loc_cache) else {
            return Ok(None);
        };
        // Filter inactive `#[cfg]`/`#[cfg_attr]` function parameters before stripping inline attrs
        // (`#[stable(...)]`), keeping Hover consistent with Completion and Signature Help.
        if !def.signature.is_empty() {
            if def.kind == "fn" {
                let eval = |e: &str| self.resolver.is_overlay_cfg_active(target_id.crate_id, e);
                if let Some(filtered) =
                    crate::completion::filter_active_fn_sig_params(&def.signature, &eval)
                {
                    def.signature = filtered;
                }
            }
            def.signature = clean_sig_attrs(&def.signature);
            // Strip anonymous `_: ` parameter labels inside function pointer types (`fn(i32, _: i32)` -> `fn(i32, i32)`).
            if def.kind == "type" && def.signature.contains("fn(") {
                def.signature = strip_fn_ptr_anon_params(&def.signature);
            }
            // Edition-aware raw keyword escaping (`pub fn dyn()` vs `pub fn r#dyn()`) based on
            // the cursor crate's edition (matches rust-analyzer `raw_keyword_different_editions`).
            let cursor_edition = self.resolver.crate_edition(crate_id);
            def.signature =
                adjust_sig_raw_keyword_for_edition(&def.signature, &def.name, cursor_edition);
            // Missing type annotation on `static`/`const` (`pub static BAR_ = ...`) renders `{error}`.
            if matches!(def.kind.as_str(), "static" | "const") {
                def.signature = insert_missing_static_const_error_type(&def.signature);
            }
        }
        // Format `extern crate std as abc` with alias & prepend outer `/// Decl docs!` when hovering `extern crate`.
        let mut extern_crate_decl_doc: Option<String> = None;
        if def.kind == "crate"
            && let Some(tid) = tree.find_token_at(byte_offset)
            && let Some(&ec_nid) = tree
                .ancestors(tree.tokens[tid as usize].parent)
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::EXTERN_CRATE)
        {
            if let Some(ren) = tree.find_child(ec_nid, SyntaxKind::RENAME)
                && let Some(nm) = tree.find_child(ren, SyntaxKind::NAME)
            {
                let alias = crate::sig::strip_raw_ident(tree.node_text(src, nm).trim());
                if !alias.is_empty() && alias != "_" {
                    def.signature = format!("extern crate {} as {alias}", def.name);
                }
            }
            extern_crate_decl_doc =
                extract_doc_from_item_or_macro_call(tree.node_text(src, ec_nid), resolved_path)
                    .or_else(|| {
                        extract_leading_doc_from_src(
                            src,
                            tree.nodes[ec_nid as usize].byte_start as usize,
                            resolved_path,
                        )
                    });
        }
        // Cross-crate struct / tuple-struct / union private-field filtering (`hover_filters_private_*`).
        if matches!(def.kind.as_str(), "struct" | "union")
            && def.crate_id != crate_id
            && let Some(filtered_adt) =
                self.format_cross_crate_adt_signature(target_id, &def, overlay)
        {
            def.signature = filtered_adt;
        }
        if def.kind == "variant" && def.signature.trim_end().ends_with("{ ... }") {
            let mut field_parts = Vec::new();
            for child in self.resolver.direct_children_fast(target_id, overlay) {
                if let Some(fi) = self.resolver.def_info(child, overlay)
                    && fi.kind == DefKind::Field
                    && !fi.signature.is_empty()
                {
                    field_parts.push(clean_sig_attrs(fi.signature.trim()));
                    if field_parts.len() >= 8 {
                        break;
                    }
                }
            }
            if !field_parts.is_empty() {
                def.signature = format!("{} {{ {}, }}", def.name, field_parts.join(", "));
            }
        }

        // Compute instantiated generic display for generic method calls, concrete default trait
        // methods (`Self = ConcreteType`), & generic fields!
        let parent_trait_name: Option<String> = self
            .resolver
            .def_info(target_id, overlay)
            .and_then(|di| di.parent_def)
            .and_then(|pg| self.resolver.def_info(pg, overlay))
            .filter(|pi| pi.kind == DefKind::Trait)
            .map(|pi| pi.name);
        let target_is_trait_default_method = parent_trait_name.is_some();
        let mut instantiated_type = if let Some(ref t2res) = t2 {
            if let Some(ref hit) = t2res.cursor_method {
                let fn_inst = tier2::format_instantiated_fn_display(
                    &def.signature,
                    &hit.subst,
                    t2res.cursor_method_ret_ty.as_ref(),
                );
                if target_is_trait_default_method && t2res.cursor_method_self_concrete {
                    let mut self_unref = hit.receiver_step_ty.clone();
                    self_unref.is_ref = false;
                    self_unref.is_mut_ref = false;
                    self_unref.outer_wrapper = crate::sig::OuterWrapper::None;
                    let self_disp = self_unref.display_string();
                    if !self_disp.is_empty() && self_disp != "_" && self_disp != "Self" {
                        match fn_inst {
                            Some(s) => Some(format!("Self = {self_disp}; {s}")),
                            None => Some(format!("Self = {self_disp}")),
                        }
                    } else {
                        fn_inst
                    }
                } else {
                    fn_inst
                }
            } else if let Some((_, ref fty)) = t2res.cursor_field {
                let raw_fty = parse_field_type(&def.signature).map(|t| t.display_string());
                let inst = fty.display_string();
                if raw_fty.as_deref() != Some(inst.as_str()) {
                    Some(inst)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        // Inherited trait associated item accessed through a concrete Self type (`<()>::B`, `<i32>::B`,
        // `Foo::B`): surface `Self = <ConcreteType>` matching rust-analyzer's substituted generics.
        if instantiated_type.is_none()
            && let Some(ref trait_name) = parent_trait_name
            && let Some(CursorTarget::Path { segments, .. }) = &analysis.target
            && segments.len() >= 2
        {
            let qual = segments[segments.len() - 2].as_str();
            if qual != trait_name.as_str()
                && qual != "Self"
                && (qual == "()" || crate::sig::is_primitive_type(qual))
            {
                instantiated_type = Some(format!("Self = {qual}"));
            }
        }

        // Extract doc comment & container cleanly for both live `OverlayDef` and shard `DefRecord`!
        if is_overlay_def(target_id.local_def) {
            let (doc, container) = if let Some(ov) = overlay
                && let Some((of, odef)) = ov.get_def(target_id)
            {
                let container = odef.parent_overlay.and_then(|pi| {
                    let p = of.defs.get(pi as usize)?;
                    match p.kind {
                        DefKind::Impl => Some(if !p.signature.is_empty() {
                            p.signature.clone()
                        } else {
                            format!("impl {}", p.name)
                        }),
                        DefKind::Trait
                        | DefKind::Struct
                        | DefKind::Enum
                        | DefKind::Union
                        | DefKind::Fn => Some(format!("{} {}", p.kind.as_str(), p.name)),
                        _ => None,
                    }
                });
                (of.def_doc(odef), container)
            } else {
                (None, None)
            };
            let doc = doc.or_else(|| self.fallback_hover_doc(target_id, &def, overlay, loc_cache));
            return Ok(Some(HoverInfo {
                def,
                doc,
                container,
                instantiated_type,
                span: analysis.cursor_span,
            }));
        }

        let Some(shard) = self.cache.get_shard(def.crate_id) else {
            return Ok(Some(HoverInfo {
                def,
                doc: None,
                container: None,
                instantiated_type,
                span: analysis.cursor_span,
            }));
        };
        let view = shard.view();
        let all_defs = view.defs();
        let Some(rec) = all_defs.get(def.local_def as usize) else {
            let fb_doc = self.fallback_hover_doc(target_id, &def, overlay, loc_cache);
            let doc = match (extern_crate_decl_doc, fb_doc) {
                (Some(d1), Some(d2)) if d1 != d2 => Some(format!("{d1}\n\n{d2}")),
                (Some(d1), _) => Some(d1),
                (None, d2) => d2,
            };
            return Ok(Some(HoverInfo {
                def,
                doc,
                container: None,
                instantiated_type,
                span: analysis.cursor_span,
            }));
        };

        let doc = read_doc_comment(Path::new(&def.location.file), rec)
            .filter(|s| !s.is_empty())
            .or_else(|| self.read_def_doc_with_fallback(target_id, overlay, loc_cache))
            .or_else(|| self.fallback_hover_doc(target_id, &def, overlay, loc_cache));
        let doc = match (extern_crate_decl_doc, doc) {
            (Some(d1), Some(d2)) if d1 != d2 => Some(format!("{d1}\n\n{d2}")),
            (Some(d1), _) => Some(d1),
            (None, d2) => d2,
        };

        let container = if rec.parent_def != u32::MAX
            && let Some(pdef) = all_defs.get(rec.parent_def as usize)
        {
            let pkind = unpack_kind(pdef.kind_flags);
            match pkind {
                DefKind::Impl => {
                    let (_, psig) = view.def_sig(pdef);
                    if !psig.is_empty() {
                        Some(psig.to_owned())
                    } else {
                        let pname = view.def_name(pdef);
                        if pname.is_empty() {
                            None
                        } else {
                            Some(format!("impl {pname}"))
                        }
                    }
                }
                DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Fn => {
                    let pname = view.def_name(pdef);
                    if pname.is_empty() {
                        None
                    } else {
                        Some(format!("{} {pname}", pkind.as_str()))
                    }
                }
                DefKind::Module => None,
                _ => None,
            }
        } else {
            None
        };

        // Prepend `impl ...` or `trait ...` container header into hover signature for associated items
        // (matches rust-analyzer's `impl<T> Foo<T>\nfn foo<U>(...)` and `trait MyTrait\nfn m()` hover).
        if let Some(ref c) = container
            && (c.starts_with("impl") || c.starts_with("trait ") || c.starts_with("pub trait "))
            && matches!(def.kind.as_str(), "fn" | "const" | "type")
            && !def.signature.is_empty()
            && !def.signature.starts_with("impl")
            && !def.signature.starts_with("trait ")
            && !def.signature.starts_with("pub trait ")
        {
            def.signature = format_container_and_item_sig(c, &def.signature);
        }

        // Evaluate and display enum variant discriminants (`One = 0`, `A = 8`, `A = 12 (0xC)`).
        if def.kind == "variant" {
            self.format_enum_variant_discriminant(target_id, &mut def, overlay, loc_cache);
        }

        // When hovering an identifier argument inside a `MACRO_CALL` (`m!(abc$0)`) that expands
        // into multiple item definitions with docs (`Outer` and `Inner`), aggregate all docs!
        let mut final_doc = doc;
        if crate::cursor::is_inside_macro_token_tree(&tree, byte_offset)
            && let Some(agg_doc) = self.collect_macro_descend_hover_docs(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                overlay,
                loc_cache,
            )
        {
            final_doc = Some(agg_doc);
        }

        Ok(Some(HoverInfo {
            def,
            doc: final_doc,
            container,
            instantiated_type,
            span: analysis.cursor_span,
        }))
    }

    /// Range-based hover (`experimental/hoverRange`): infers the type of the tightest
    /// expression matching `[start_byte, end_byte]` inside its enclosing function.
    pub fn hover_range_with_overlay_cache(
        &self,
        file: &Path,
        start_byte: u32,
        end_byte: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<HoverInfo>> {
        if end_byte <= start_byte {
            return self.hover_with_overlay_cache(
                file,
                start_byte,
                src_override,
                overlay,
                loc_cache,
            );
        }
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                let tree = self.resolver.build_syntax_tree_for_offset(
                    crate_id,
                    file_id,
                    src,
                    start_byte,
                    eff_overlay,
                );
                if let Some((mod_id, inline_path, enclosing_impl)) =
                    self.scope_context_at(crate_id, file_id, start_byte, eff_overlay)
                    && let Some((ty, expr_start, expr_end)) = tier2::infer_expr_type_in_range(
                        &tree,
                        &self.resolver,
                        eff_overlay,
                        tier2::Tier2Scope {
                            crate_id,
                            from_mod: mod_id,
                            inline_path: &inline_path,
                            enclosing_item: enclosing_impl,
                            src,
                        },
                        (start_byte, end_byte),
                    )
                {
                    let disp = ty.display_string();
                    if !disp.is_empty() && disp != "_" {
                        let mut def = self.format_local_def(
                            crate_id,
                            resolved_path,
                            src,
                            &disp,
                            expr_start,
                            expr_end.saturating_sub(expr_start),
                            None,
                        );
                        def.signature = disp.clone();
                        return Ok(Some(HoverInfo {
                            def,
                            doc: None,
                            container: None,
                            instantiated_type: Some(disp),
                            span: Some((expr_start, expr_end)),
                        }));
                    }
                }
                // Only fall back to point hover when `[start_byte, end_byte]` tightly selects a single
                // token (never return an enclosing `fn` hover for invalid multi-token ranges like `1, 2, 3`).
                let range_is_single_token = tree.find_token_at(start_byte).is_some_and(|tid| {
                    let tok = tree.tokens[tid as usize];
                    tok.byte_start >= start_byte && tok.byte_end <= end_byte && {
                        let tail = src
                            .get(tok.byte_end as usize..end_byte as usize)
                            .unwrap_or("");
                        tail.trim().is_empty()
                    }
                });
                if !range_is_single_token {
                    return Ok(None);
                }
                self.hover_in_source_inner(
                    SourcePosCtx {
                        crate_id,
                        file_id,
                        resolved_path,
                        src,
                        byte_offset: start_byte,
                        overlay: eff_overlay,
                    },
                    loc_cache,
                    0,
                )
            },
        )
    }

    fn build_hover_for_def(
        &self,
        target_id: GlobalDefId,
        instantiated_type: Option<String>,
        span: Option<(u32, u32)>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<HoverInfo> {
        let mut def = self.format_resolved_def(target_id, overlay, loc_cache)?;
        if !def.signature.is_empty() {
            if def.kind == "fn" {
                let eval = |e: &str| self.resolver.is_overlay_cfg_active(target_id.crate_id, e);
                if let Some(filtered) =
                    crate::completion::filter_active_fn_sig_params(&def.signature, &eval)
                {
                    def.signature = filtered;
                }
            }
            def.signature = clean_sig_attrs(&def.signature);
        }
        let container = self
            .resolver
            .def_info(target_id, overlay)
            .and_then(|di| di.parent_def)
            .and_then(|pid| self.resolver.def_info(pid, overlay))
            .and_then(|pi| match pi.kind {
                DefKind::Impl if !pi.signature.is_empty() => Some(pi.signature),
                DefKind::Trait if !pi.name.is_empty() => {
                    let vis_p = if pi.vis == rsym_store::Visibility::Pub {
                        "pub "
                    } else {
                        ""
                    };
                    Some(format!("{vis_p}trait {}", pi.name))
                }
                _ => None,
            });
        if let Some(ref c) = container
            && (c.starts_with("impl") || c.starts_with("trait ") || c.starts_with("pub trait "))
            && matches!(def.kind.as_str(), "fn" | "const" | "type")
            && !def.signature.is_empty()
            && !def.signature.starts_with("impl")
            && !def.signature.starts_with("trait ")
            && !def.signature.starts_with("pub trait ")
        {
            def.signature = format!("{c}\n{}", def.signature);
        }
        // Evaluate and display enum variant discriminants (`One = 0`, `A = 8`, `A = 12 (0xC)`).
        if def.kind == "variant" {
            self.format_enum_variant_discriminant(target_id, &mut def, overlay, loc_cache);
        }
        let doc = self
            .read_def_doc_with_fallback(target_id, overlay, loc_cache)
            .or_else(|| self.fallback_hover_doc(target_id, &def, overlay, loc_cache));
        Some(HoverInfo {
            def,
            doc,
            container,
            instantiated_type,
            span,
        })
    }

    /// Fallback hover documentation:
    /// 1. Concrete `impl Trait for T { fn m }` inherits the trait item's doc comment.
    /// 2. `type A = B` without its own docs inherits target `B`'s documentation.
    /// 3. Out-of-line `mod foo;` / crate roots read leading `//!` inner doc comments from the target `.rs` file.
    fn fallback_hover_doc(
        &self,
        target_id: GlobalDefId,
        def: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<String> {
        if let Some(trait_item) = self
            .resolver
            .resolve_trait_item_for_impl_item(target_id, overlay)
            && let Some(tr_def) = self.format_resolved_def(trait_item, overlay, loc_cache)
            && let Some(doc) = self.read_def_doc(trait_item, overlay, &tr_def.location.file)
        {
            return Some(doc);
        }
        if def.kind == "type" {
            let target = self
                .resolver
                .unwrap_type_alias_with_overlay(target_id, 0, overlay);
            if target != target_id
                && let Some(tdef) = self.format_resolved_def(target, overlay, loc_cache)
                && let Some(tdoc) = self.read_def_doc_with_fallback(target, overlay, loc_cache)
            {
                let vis_prefix = if tdef.visibility == "pub" { "pub " } else { "" };
                return Some(format!(
                    "*This is the documentation for* `{vis_prefix}{} {}`\n\n{tdoc}",
                    tdef.kind, tdef.name
                ));
            }
        }
        if def.kind == "mod"
            || def.kind == "crate"
            || target_id.local_def == crate::module_tree::MOD_ROOT
        {
            let target_file = self
                .format_resolved_def_for_goto(target_id, overlay, loc_cache)
                .map(|rd| rd.location.file)
                .unwrap_or_else(|| def.location.file.clone());
            if let Some(doc) = read_module_inner_doc(Path::new(&target_file), loc_cache) {
                return Some(doc);
            }
        }
        None
    }

    pub(crate) fn read_def_doc(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        file_path: &str,
    ) -> Option<String> {
        if is_overlay_def(target_id.local_def) {
            return overlay
                .and_then(|ov| ov.get_def(target_id))
                .and_then(|(of, odef)| of.def_doc(odef));
        }
        let shard = self.cache.get_shard(target_id.crate_id)?;
        let view = shard.view();
        let rec = view.defs().get(target_id.local_def as usize)?;
        read_doc_comment(Path::new(file_path), rec).filter(|s| !s.is_empty())
    }

    /// Build `HoverInfo` directly from a `GlobalDefId`, optionally skipping zero-copy `pread` doc comments.
    pub fn hover_for_def(&self, id: GlobalDefId, include_docs: bool) -> Option<HoverInfo> {
        let def = self.resolve_def_by_id(id)?;
        let Some(shard) = self.cache.get_shard(def.crate_id) else {
            return Some(bare_hover(def, None));
        };
        let view = shard.view();
        let all_defs = view.defs();
        let Some(rec) = all_defs.get(def.local_def as usize) else {
            return Some(bare_hover(def, None));
        };
        let doc = if include_docs {
            read_doc_comment(Path::new(&def.location.file), rec).filter(|s| !s.is_empty())
        } else {
            None
        };
        let container = if rec.parent_def != u32::MAX
            && let Some(pdef) = all_defs.get(rec.parent_def as usize)
        {
            let pkind = unpack_kind(pdef.kind_flags);
            match pkind {
                DefKind::Impl => {
                    let (_, psig) = view.def_sig(pdef);
                    if !psig.is_empty() {
                        Some(psig.to_owned())
                    } else {
                        let pname = view.def_name(pdef);
                        (!pname.is_empty()).then(|| format!("impl {pname}"))
                    }
                }
                DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Fn => {
                    let pname = view.def_name(pdef);
                    (!pname.is_empty()).then(|| format!("{} {pname}", pkind.as_str()))
                }
                _ => None,
            }
        } else {
            None
        };
        Some(HoverInfo {
            def,
            doc,
            container,
            instantiated_type: None,
            span: None,
        })
    }

    /// Enhanced doc reader supporting `#[doc = concat!(...)]`, `#[doc = include_str!(...)]`,
    /// macro-argument `#[doc = ...]` (`doc_comment!`), and macro-template `///` / `#[doc = "..."]`.
    fn read_def_doc_with_fallback(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<String> {
        if is_overlay_def(target_id.local_def) {
            return overlay
                .and_then(|ov| ov.get_def(target_id))
                .and_then(|(of, odef)| of.def_doc(odef));
        }
        let shard = self.cache.get_shard(target_id.crate_id)?;
        let view = shard.view();
        let rec = view.defs().get(target_id.local_def as usize)?;
        let file_path = view.file_path(rec.file_id).to_owned();
        if let Some(doc) = read_doc_comment(Path::new(&file_path), rec).filter(|s| !s.is_empty()) {
            return Some(doc);
        }
        let (src_arc, _) = loc_cache.get_or_load(&file_path)?;
        let src_arc = Arc::clone(src_arc);
        // 1. Evaluate `#[doc = concat!(...)]` / `#[doc = include_str!(...)]` / `#[doc = "..."]`
        //    / `#[doc = user_macro!(...)]` directly on or preceding `rec.span_start`!
        let s = (rec.span_start as usize).min(src_arc.len());
        let e = (rec.span_start.saturating_add(rec.span_len) as usize).min(src_arc.len());
        if let Some(doc) =
            extract_leading_doc_from_src_with_macros(&src_arc, s, Path::new(&file_path))
        {
            return Some(doc);
        }
        if s < e
            && src_arc.is_char_boundary(s)
            && src_arc.is_char_boundary(e)
            && let Some(doc) =
                extract_doc_from_item_or_macro_call(&src_arc[s..e], Path::new(&file_path))
        {
            return Some(doc);
        }
        // 2. If `rec` was expanded from a `macro_rules!` invocation in this file (e.g. `bar!(Bar);`),
        //    expand it via `rsym_mbe` so `stringify!($SelfT)` / `concat!` evaluate with concrete args,
        //    then fall back to inspecting the raw `macro_rules!` template!
        if s < e && src_arc.is_char_boundary(s) && src_arc.is_char_boundary(e) {
            let call_slice = &src_arc[s..e];
            if let Some(bang) = call_slice.find('!') {
                let mac_name = call_slice[..bang]
                    .trim()
                    .rsplit("::")
                    .next()
                    .unwrap_or("")
                    .trim();
                let def_name = view.def_name(rec);
                if !mac_name.is_empty() && !def_name.is_empty() {
                    if let Some(doc) = expand_and_find_macro_item_doc(
                        &src_arc,
                        call_slice,
                        mac_name,
                        def_name,
                        Path::new(&file_path),
                    ) {
                        return Some(doc);
                    }
                    if let Some(doc) =
                        find_macro_template_doc(&src_arc, mac_name, def_name, Path::new(&file_path))
                    {
                        return Some(doc);
                    }
                }
            }
        }
        None
    }

    /// Format cross-crate `struct` / tuple `struct` / `union` hover signature, filtering out
    /// non-`pub` fields and inserting `/* … */` whenever private fields are elided.
    fn format_cross_crate_adt_signature(
        &self,
        target_id: GlobalDefId,
        def: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<String> {
        let sig = def.signature.trim();
        // Tuple struct: `pub struct Foo(pub i32, i32, pub(crate) i32)`
        if def.kind == "struct"
            && let Some(open_p) = sig.find('(')
            && let Some(close_p) = find_matching_delim(sig, open_p, b'(', b')')
        {
            let head = &sig[..open_p];
            let (_, tfields) = parse_adt_generics_and_tuple_fields(sig);
            if !tfields.is_empty() {
                let mut parts: Vec<String> = Vec::new();
                let mut omitted = false;
                for (idx, fty) in tfields.iter().enumerate() {
                    if is_tuple_field_pub(sig, idx) {
                        parts.push(format!("pub {}", fty.display_string()));
                    } else {
                        omitted = true;
                    }
                }
                if omitted {
                    parts.push("/* … */".to_owned());
                    let tail = sig[close_p + 1..].trim();
                    let semi = if tail.ends_with(';') { "" } else { ";" };
                    return Some(format!("{head}({}){tail}{semi}", parts.join(", ")));
                }
            }
            return None;
        }
        // Record struct / union: inspect `DefKind::Field` children for visibility!
        let mut pub_fields: Vec<String> = Vec::new();
        let mut omitted = false;
        for child in self.resolver.direct_children_fast(target_id, overlay) {
            if let Some(fi) = self.resolver.def_info(child, overlay)
                && fi.kind == DefKind::Field
            {
                if fi.vis == rsym_store::Visibility::Pub {
                    let fsig = clean_sig_attrs(fi.signature.trim());
                    if !fsig.is_empty() {
                        pub_fields.push(fsig);
                    }
                } else {
                    omitted = true;
                }
            }
        }
        if omitted {
            let hdr = sig.split('{').next().unwrap_or(sig).trim();
            let mut body = String::new();
            for f in &pub_fields {
                body.push_str("    ");
                body.push_str(f);
                body.push_str(",\n");
            }
            body.push_str("    /* … */\n");
            return Some(format!("{hdr} {{\n{body}}}"));
        }
        None
    }

    /// Hover on a `DefName` inside a block scope (e.g. `const _: () = { mod m2 { const C: () = (); } };`)
    /// that wasn't indexed as a top-level shard definition.
    fn hover_block_scoped_def_name(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        resolved_path: &Path,
        byte_start: u32,
        cursor_span: Option<(u32, u32)>,
    ) -> Option<HoverInfo> {
        let tid = tree.find_token_at(byte_start)?;
        let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
        let parent_nid = *ancs.get(1)?;
        let pk = tree.nodes[parent_nid as usize].kind;
        let kind_str = match pk {
            SyntaxKind::CONST => "const",
            SyntaxKind::STATIC => "static",
            SyntaxKind::FN => "fn",
            SyntaxKind::STRUCT => "struct",
            SyntaxKind::ENUM => "enum",
            SyntaxKind::UNION => "union",
            SyntaxKind::TRAIT => "trait",
            SyntaxKind::TYPE_ALIAS => "type",
            SyntaxKind::MODULE => "mod",
            _ => return None,
        };
        let name = tree.tok_text(src, tid).to_owned();
        let raw_txt = tree.node_text(src, parent_nid).trim();
        let sig = if pk == SyntaxKind::CONST || pk == SyntaxKind::STATIC {
            clean_sig_attrs(raw_txt.trim_end_matches(';').trim())
        } else {
            clean_sig_attrs(
                raw_txt
                    .split('{')
                    .next()
                    .unwrap_or(raw_txt)
                    .trim()
                    .trim_end_matches(';'),
            )
        };
        let mut mod_parts: Vec<String> = Vec::new();
        for &a in &ancs[2..] {
            if tree.nodes[a as usize].kind == SyntaxKind::MODULE
                && let Some(nn) = tree.find_child(a, SyntaxKind::NAME)
            {
                let mn = crate::sig::strip_raw_ident(tree.node_text(src, nn).trim());
                if !mn.is_empty() {
                    mod_parts.push(mn.to_owned());
                }
            }
        }
        mod_parts.reverse();
        let mod_path = if mod_parts.is_empty() {
            "crate".to_owned()
        } else {
            format!("crate::{}", mod_parts.join("::"))
        };
        let mut def = self.format_span_def(
            crate_id,
            resolved_path,
            src,
            tree.tokens[tid as usize].byte_start,
            tree.tokens[tid as usize].byte_end,
            name,
            kind_str,
        );
        def.signature = sig;
        def.module_path = mod_path;
        Some(HoverInfo {
            def,
            doc: extract_leading_doc_from_src(
                src,
                tree.nodes[parent_nid as usize].byte_start as usize,
                resolved_path,
            ),
            container: None,
            instantiated_type: None,
            span: cursor_span,
        })
    }

    /// Hover on `use self as foo;` / `use crate as foo;` / `use super as foo;` / `use bar::{self as foo};`.
    fn hover_use_rename_special(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<HoverInfo> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let tid = tree.find_token_at(byte_offset)?;
        let tok = tree.tokens[tid as usize];
        let ancs = tree.ancestors(tok.parent);
        if !ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::RENAME)
        {
            return None;
        }
        let analysis = analyze_cursor_in_tree(tree, src, byte_offset);
        let Some(CursorTarget::UsePath {
            ref segments,
            is_global: false,
        }) = analysis.target
        else {
            return None;
        };
        let (from_mod, inline_path, _) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;
        if segments.len() == 1 {
            let target_mod_id = match segments[0].as_str() {
                "crate" => Some(crate::module_tree::MOD_ROOT),
                "self" => {
                    if inline_path.is_empty() {
                        Some(from_mod)
                    } else {
                        self.resolver
                            .exact_shard_mod(crate_id, from_mod, &inline_path)
                    }
                }
                "super" => {
                    if inline_path.len() >= 2 {
                        self.resolver.exact_shard_mod(
                            crate_id,
                            from_mod,
                            &inline_path[..inline_path.len() - 1],
                        )
                    } else if inline_path.len() == 1 {
                        Some(from_mod)
                    } else {
                        self.resolver
                            .get_mod_tree(crate_id)
                            .and_then(|mt| mt.mod_parent.get(&from_mod).copied())
                            .or(Some(crate::module_tree::MOD_ROOT))
                    }
                }
                _ => None,
            }?;
            let gid = GlobalDefId {
                crate_id,
                local_def: target_mod_id,
            };
            return self.build_hover_for_def(gid, None, analysis.cursor_span, overlay, loc_cache);
        }
        None
    }

    /// Hover on `Foo::clone()` where `Foo` has `#[derive(Clone)]` (shows `impl Clone for Foo\npub fn clone(...)`).
    fn hover_derived_trait_assoc_call(
        &self,
        cursor: NavCursor<'_>,
        scope: NavScopeCtx<'_>,
        segments: &[String],
        is_global: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<HoverInfo> {
        let (adt_def, hits) =
            self.resolve_adt_derived_assoc_gids(cursor, scope, segments, is_global, loc_cache)?;
        for (dname, m_gid) in hits {
            if let Some(mut hov) =
                self.build_hover_for_def(m_gid, None, None, scope.overlay, loc_cache)
            {
                let container = format!("impl {dname} for {}", adt_def.name);
                if !hov.def.signature.starts_with("impl") {
                    hov.def.signature = format!("{container}\n{}", hov.def.signature);
                }
                hov.container = Some(container);
                return Some(hov);
            }
        }
        None
    }

    /// Hover on lifetimes (`'a`), Rust keywords (`return`, `move`, `fn` pointer), inert attributes
    /// (`#[doc]`), lint names (`#![allow(arithmetic_overflow)]`, `#![allow(clippy::almost_swapped)]`),
    /// literals (`"..."`, `b"..."`, `c"..."`, `1.0`, `42`), and `_` placeholders!
    fn hover_token_builtin(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<HoverInfo> {
        let SourcePosCtx {
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            overlay,
        } = pos;
        let mut ident_tid = tree.find_token_at(byte_offset);
        if byte_offset > 0
            && ident_tid.is_none_or(|t| {
                !matches!(
                    tree.tokens[t as usize].kind,
                    SyntaxKind::IDENT | SyntaxKind::UNDERSCORE
                )
            })
            && let Some(prev) = tree.find_token_at(byte_offset - 1)
            && matches!(
                tree.tokens[prev as usize].kind,
                SyntaxKind::IDENT | SyntaxKind::UNDERSCORE
            )
        {
            ident_tid = Some(prev);
        }
        let nav_tid = find_nav_token_at(tree, byte_offset);

        let make_prim_hover_at = |tid: u32, sig: String, doc: Option<String>| -> HoverInfo {
            let tok = tree.tokens[tid as usize];
            let mut def = self.format_local_def(
                crate_id,
                resolved_path,
                src,
                &sig,
                tok.byte_start,
                tok.byte_end.saturating_sub(tok.byte_start),
                None,
            );
            def.kind = "primitive".to_owned();
            def.module_path = "primitive".to_owned();
            def.crate_name = "primitive".to_owned();
            def.signature = sig;
            HoverInfo {
                def,
                doc,
                container: None,
                instantiated_type: None,
                span: Some((tok.byte_start, tok.byte_end)),
            }
        };

        // 1. Inside `#[...]` / `#![...]`: inert attrs (`#[doc]`) and lints (`#[allow(...)]`).
        //    Use `ident_tid` (`tree.find_token_at`) so right-boundary cursors (`#[doc| = ""]`,
        //    `allow(arithmetic_overflow|)]`) step left onto the identifier!
        if let Some(tid) = ident_tid {
            let tok = tree.tokens[tid as usize];
            let tok_txt = tree.tok_text(src, tid);
            let ancs = tree.ancestors(tok.parent);
            if let Some(&attr_nid) = ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
            {
                let attr_txt = tree.node_text(src, attr_nid);
                if tok.kind == SyntaxKind::IDENT
                    && let Some((attr_sig, attr_doc)) = builtin_inert_attr_hover(tok_txt, attr_txt)
                {
                    return Some(make_prim_hover_at(
                        tid,
                        attr_sig.to_owned(),
                        Some(attr_doc.to_owned()),
                    ));
                }
                if tok.kind == SyntaxKind::IDENT
                    && (attr_txt.contains("allow(")
                        || attr_txt.contains("warn(")
                        || attr_txt.contains("deny(")
                        || attr_txt.contains("expect(")
                        || attr_txt.contains("forbid("))
                {
                    let prev_k = (0..tid as usize)
                        .rev()
                        .find(|&ti| !tree.tokens[ti].kind.is_trivia())
                        .map(|ti| tree.tokens[ti].kind);
                    let full_lint =
                        if matches!(prev_k, Some(SyntaxKind::COLON | SyntaxKind::COLON2)) {
                            if let Some((segs, _)) =
                                Self::extract_token_tree_path_prefix(tree, src, tid)
                            {
                                segs.join("::")
                            } else {
                                tok_txt.to_owned()
                            }
                        } else {
                            tok_txt.to_owned()
                        };
                    if let Some(lint_doc) = builtin_lint_hover_doc(&full_lint) {
                        return Some(make_prim_hover_at(
                            tid,
                            full_lint,
                            Some(lint_doc.to_owned()),
                        ));
                    }
                }
            }

            // 1b. `_` placeholder (`let _ = 0;`, `let (_,) = (0,);`, `_ = 0;`, `(_,) = (0,);`,
            //     `let x: _ = 0;`, `let x: (_,) = (0,);`) -> infer RHS expr type and project tuples!
            if tok.kind == SyntaxKind::UNDERSCORE
                && !ancs
                    .iter()
                    .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
                && let Some((mod_id, inline_path, enclosing_impl)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            {
                // Collect enclosing tuple element indices (innermost -> outermost), then reverse
                // so we can index into a RHS `TUPLE_EXPR` (e.g. `(0,)` at `[0]` -> `0`).
                let mut tuple_indices: Vec<usize> = Vec::new();
                let mut child_nid = tok.parent;
                for &a in &ancs {
                    let ak = tree.nodes[a as usize].kind;
                    if matches!(
                        ak,
                        SyntaxKind::TUPLE_PAT | SyntaxKind::TUPLE_EXPR | SyntaxKind::TUPLE_TYPE
                    ) {
                        if let Some(idx) = tree.child_nodes(a).position(|c| c == child_nid) {
                            tuple_indices.push(idx);
                        }
                    } else if matches!(ak, SyntaxKind::LET_STMT | SyntaxKind::BIN_EXPR) {
                        break;
                    }
                    child_nid = a;
                }
                tuple_indices.reverse();

                let rhs_nid = ancs.iter().find_map(|&a| {
                    let ak = tree.nodes[a as usize].kind;
                    if ak == SyntaxKind::LET_STMT || ak == SyntaxKind::BIN_EXPR {
                        let mut seen_eq = false;
                        for &ch in &tree.nodes[a as usize].children {
                            match ch {
                                Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::EQ => {
                                    seen_eq = true;
                                }
                                Child::Node(cid) if seen_eq => return Some(cid),
                                _ => {}
                            }
                        }
                    }
                    None
                });
                if let Some(mut rnid) = rhs_nid {
                    // Walk down RHS `TUPLE_EXPR` along `tuple_indices` when present.
                    for idx in tuple_indices {
                        if tree.nodes[rnid as usize].kind == SyntaxKind::TUPLE_EXPR
                            && let Some(elem) = tree.child_nodes(rnid).nth(idx)
                        {
                            rnid = elem;
                        } else {
                            break;
                        }
                    }
                    let r_ty = self
                        .infer_expr_head_type(
                            tree,
                            NavScopeCtx {
                                crate_id,
                                from_mod: mod_id,
                                inline_path: &inline_path,
                                enclosing_item: enclosing_impl,
                                overlay,
                            },
                            src,
                            rnid,
                        )
                        .or_else(|| {
                            if tree.nodes[rnid as usize].kind == SyntaxKind::LITERAL {
                                literal_token_hover_type(
                                    tree.tokens[tree.first_token_in(rnid)? as usize].kind,
                                    tree.node_text(src, rnid).trim(),
                                )
                            } else {
                                None
                            }
                        });
                    if let Some(ty_s) = r_ty {
                        return Some(make_prim_hover_at(tid, ty_s, None));
                    }
                }
            }

            // 1c. Literal tokens (`"..."`, `r"..."`, `c"..."`, `b"..."`, `b'...'`, `'a'`, `1.0`, `42`).
            if matches!(
                tok.kind,
                SyntaxKind::STRING
                    | SyntaxKind::C_STRING
                    | SyntaxKind::BYTE_STRING
                    | SyntaxKind::BYTE
                    | SyntaxKind::CHAR
                    | SyntaxKind::FLOAT_NUMBER
                    | SyntaxKind::INT_NUMBER
            ) && !ancs.iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::ATTR
                        | SyntaxKind::FIELD_EXPR
                        | SyntaxKind::RECORD_EXPR_FIELD
                        | SyntaxKind::RECORD_PAT_FIELD
                )
            }) && let Some(lit_ty) = literal_token_hover_type(tok.kind, tok_txt)
            {
                return Some(make_prim_hover_at(tid, lit_ty, None));
            }
        }

        let tid = nav_tid?;
        let tok = tree.tokens[tid as usize];
        let tok_txt = tree.tok_text(src, tid);

        // 2. Lifetime (`'lifetime`)
        if tok.kind == SyntaxKind::LIFETIME_IDENT {
            return Some(make_prim_hover_at(tid, tok_txt.to_owned(), None));
        }

        let ancs = tree.ancestors(tok.parent);

        // 3. `fn` keyword in function-pointer type (`type F = fn(i32) -> i32;`) -> `mod prim_fn`.
        if tok.kind == SyntaxKind::FN_KW
            && ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN_PTR_TYPE)
            && let Some(prim_gid) = self.find_primitive_doc_module(crate_id, "fn", overlay)
            && let Some(doc) = self.read_def_doc_with_fallback(prim_gid, overlay, loc_cache)
        {
            return Some(make_prim_hover_at(tid, "fn".to_owned(), Some(doc)));
        }

        // 4. Rust keywords with `mod <kw>_keyword` or `#[doc(keyword = "<kw>")]` in std/libstd/core.
        if tok.kind.is_keyword(Edition::Edition2024)
            && !matches!(tok.kind, SyntaxKind::SELF_KW | SyntaxKind::SELF_TYPE_KW)
            && let Some(kw_doc) = self.find_keyword_doc(crate_id, tok_txt, overlay, loc_cache)
        {
            return Some(make_prim_hover_at(tid, tok_txt.to_owned(), Some(kw_doc)));
        }

        None
    }

    /// Look up documentation for a Rust keyword in reachable `std` / `libstd` / `core` crates
    /// (`mod <kw>_keyword` or any module annotated with `#[doc(keyword = "<kw>")]`).
    fn find_keyword_doc(
        &self,
        crate_id: u16,
        kw: &str,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<String> {
        let mod_name = format!("{kw}_keyword");
        let world = self.world();
        for (cid, ldef, kind) in world.lookup_exact_symbol(&mod_name) {
            if kind != DefKind::Module {
                continue;
            }
            if cid != crate_id && !world.crate_reaches(cid, crate_id) {
                continue;
            }
            let gid = GlobalDefId {
                crate_id: cid,
                local_def: ldef,
            };
            if let Some(doc) = self.read_def_doc_with_fallback(gid, overlay, loc_cache) {
                return Some(doc);
            }
        }
        // Check `#[doc(keyword = "<kw>")]` in reachable `std` / `libstd` / `core` crate roots.
        let needle = format!("keyword = \"{kw}\"");
        for c in world.crates() {
            if c.crate_id != crate_id && !world.crate_reaches(c.crate_id, crate_id) {
                continue;
            }
            let cname = world.crate_name(c.crate_id);
            if c.crate_id != crate_id
                && !matches!(cname, "std" | "libstd" | "core" | "libcore" | "minicore")
            {
                continue;
            }
            let Some(sh) = self.cache.get_shard(c.crate_id) else {
                continue;
            };
            let vw = sh.view();
            let root_path = vw.file_path(c.root_file_idx).to_owned();
            if let Some((src_arc, _)) = loc_cache.get_or_load(&root_path)
                && let Some(pos) = src_arc.find(&needle)
            {
                // Collect `///` lines immediately after `#[doc(keyword = "...")]` or before it.
                let after = &src_arc[pos..];
                let mut lines: Vec<String> = Vec::new();
                for ln in after.lines().skip(1) {
                    let t = ln.trim_start();
                    if let Some(r) = t.strip_prefix("///") {
                        lines.push(r.strip_prefix(' ').unwrap_or(r).to_owned());
                    } else if t.starts_with("#[") {
                        continue;
                    } else {
                        break;
                    }
                }
                if !lines.is_empty() {
                    return Some(lines.join("\n").trim().to_owned());
                }
            }
        }
        None
    }
}
