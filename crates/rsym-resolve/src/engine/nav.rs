//! Go-to-Definition, Go-to-Declaration, Go-to-Type-Definition, Go-to-Implementation, and
//! specialized Rust navigation resolvers (lifetimes, control-flow keywords, `include!`,
//! `offset_of!`, intra-doc links, and proc-macros).

use super::*;

impl NavEngine {
    pub fn goto_def(&self, file: &Path, line: u32, col: u32) -> io::Result<Vec<ResolvedDef>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        self.goto_def_in_source_inner(
            SourcePosCtx {
                crate_id,
                file_id,
                resolved_path: &resolved_path,
                src: &src,
                byte_offset,
                overlay: None,
            },
            &mut EphemeralLineCache::default(),
            0,
        )
    }

    /// Go-to-Definition at an exact byte offset, optionally using an unsaved editor buffer `src_override`.
    pub fn goto_def_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.goto_def_with_overlay(file, byte_offset, src_override, None)
    }

    /// Go-to-Definition with optional shared multi-file `DirtyOverlay`.
    pub fn goto_def_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Vec<ResolvedDef>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.goto_def_with_overlay_cache(file, byte_offset, src_override, overlay, &mut loc_cache)
    }

    /// Go-to-Definition reusing a caller-owned ephemeral `EphemeralLineCache` (zero duplicate file reads).
    pub fn goto_def_with_overlay_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                self.goto_def_in_source_inner(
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

    fn goto_def_in_source_inner(
        &self,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
        macro_unwrap_depth: u8,
    ) -> io::Result<Vec<ResolvedDef>> {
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
        let ast = NavAstCtx {
            tree: &tree,
            crate_id,
            file_id,
            src,
            overlay,
        };
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);

        // 00. Multi-position MBE argument descent (`foo!(foo$0)` expanding to `fn foo(Foo { foo }: Foo)`
        //     or `foo!(bar$0)` expanding to `let _: bar = bar;`): when a `macro_rules!` expands
        //     the cursor argument into multiple distinct positions/namespaces, resolve every
        //     occurrence in the expanded tree and return all targets (matches rust-analyzer).
        if macro_unwrap_depth == 0
            && crate::cursor::is_inside_macro_token_tree(&tree, byte_offset)
            && !matches!(analysis.target, Some(CursorTarget::MacroCall { .. }))
            && !crate::cursor::is_inside_attr(&tree, byte_offset)
            && let Some(multi_defs) = self.try_goto_def_in_macro_multi(&tree, pos, loc_cache)
        {
            return Ok(multi_defs);
        }

        // 0. If cursor sits inside a `MACRO_CALL` `TOKEN_TREE` (item-wrapper macros such as
        //    `cfg_rt! { ... }`, `feature! { #![unix] ... }`, `pin_project! { ... }` OR
        //    expression-argument macros such as `assert_eq!(...)`, `assert!(...)`, `tri!(...)`,
        //    `format!(...)`, `matches!(...)`), construct a 1-byte-for-1-byte offset-preserving
        //    unwrapped view and re-run full AST + Tier 2 resolution!
        if macro_unwrap_depth < 3
            && (analysis.target.is_none()
                || crate::cursor::is_inside_macro_token_tree(&tree, byte_offset))
            && !matches!(analysis.target, Some(CursorTarget::MacroCall { .. }))
            && !crate::cursor::is_inside_attr(&tree, byte_offset)
            && let Some(unwrapped) = Self::try_unwrap_macro_source_at(&tree, src, byte_offset)
        {
            let res = self.goto_def_in_source_inner(
                pos.with_src(&unwrapped),
                loc_cache,
                macro_unwrap_depth + 1,
            )?;
            if !res.is_empty() {
                return Ok(res);
            }
        }

        // 0b. `#[derive(...)]` and `#[macro_use(...)]` attributes: resolve strictly in the
        //     macro / derive namespace (builtin `pub macro Copy` or `#[proc_macro_derive(Name)]`)
        //     instead of colliding with same-named traits or arbitrary attribute argument idents.
        if analysis.target.is_none()
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            if let Some((segs, is_global, is_final)) =
                crate::cursor::derive_macro_at(&tree, src, byte_offset)
            {
                let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                let fn_uses = self.collect_active_fn_local_uses(&tree, crate_id, src, byte_offset);
                if !is_final {
                    // Prefix segment (e.g. `clap` in `#[derive(clap::Args)]`): normal path/crate lookup.
                    let mut ids = Vec::new();
                    if seg_refs.len() == 1
                        && !is_global
                        && let Some(ext_cid) = self.resolver.resolve_extern_crate_with_overlay(
                            crate_id,
                            seg_refs[0],
                            overlay,
                        )
                    {
                        ids.push(GlobalDefId {
                            crate_id: ext_cid,
                            local_def: crate::module_tree::MOD_ROOT,
                        });
                    }
                    if ids.is_empty() {
                        ids = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            &seg_refs,
                            is_global,
                            0,
                            overlay,
                        );
                    }
                    let mut out = Vec::with_capacity(ids.len());
                    for id in ids {
                        if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache)
                        {
                            out.push(rd);
                        }
                    }
                    return Ok(out);
                }

                // Final derive name segment:
                // 1) Prefer builtin/declarative macros (`pub macro Copy`, `#[rustc_builtin_macro]`).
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
                let macro_hits: Vec<GlobalDefId> = path_hits
                    .iter()
                    .copied()
                    .filter(|&gid| {
                        self.resolver
                            .def_kind(gid, overlay)
                            .is_some_and(|k| matches!(k, DefKind::MacroDef | DefKind::MacroRules))
                    })
                    .collect();
                if !macro_hits.is_empty() {
                    let mut out = Vec::with_capacity(macro_hits.len());
                    for id in macro_hits {
                        if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache)
                        {
                            out.push(rd);
                        }
                    }
                    return Ok(out);
                }

                // 2) Trace `use` / `pub use` chains to `#[proc_macro_derive(Name)] pub fn ...`.
                let pm_defs = self.resolve_proc_macro_defs(
                    NavScopeCtx {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item: None,
                        overlay,
                    },
                    &seg_refs,
                    is_global,
                    &fn_uses,
                    true,
                    loc_cache,
                );
                if !pm_defs.is_empty() {
                    return Ok(pm_defs);
                }

                // Never impersonate a same-named `trait` (e.g. `clap_builder::Parser`) when
                // the derive proc-macro itself couldn't be resolved.
                return Ok(Vec::new());
            }

            if let Some((ext_name, mac_name)) =
                crate::cursor::macro_use_attr_at(&tree, src, byte_offset)
                && let Some(ext_cid) = self
                    .resolver
                    .resolve_extern_crate_with_overlay(crate_id, &ext_name, overlay)
            {
                let hits = self
                    .resolver
                    .resolve_extern_crate_exported_macro(crate_id, ext_cid, &mac_name, overlay);
                let mut out = Vec::with_capacity(hits.len());
                for id in hits {
                    if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache) {
                        out.push(rd);
                    }
                }
                return Ok(out);
            }

            if let Some((fn_name, fn_start)) =
                crate::cursor::proc_macro_derive_decl_fn_at(&tree, src, byte_offset)
            {
                let mut found: Option<GlobalDefId> = None;
                if let Some(ov) = overlay
                    && let Some(of) = ov.get(crate_id, file_id)
                {
                    found = of
                        .defs
                        .iter()
                        .find(|d| {
                            d.kind == DefKind::Fn
                                && crate::sig::strip_raw_ident(&d.name) == fn_name
                                && d.span_start >= fn_start
                        })
                        .or_else(|| {
                            of.defs.iter().find(|d| {
                                d.kind == DefKind::Fn
                                    && crate::sig::strip_raw_ident(&d.name) == fn_name
                            })
                        })
                        .map(|d| of.global_def_id(d.idx));
                }
                if found.is_none()
                    && let Some(shard) = self.cache.get_shard(crate_id)
                {
                    let view = shard.view();
                    let defs = view.defs();
                    let mut best: Option<(u32, u32)> = None;
                    for (idx, d) in defs.iter().enumerate() {
                        if d.file_id == file_id
                            && unpack_kind(d.kind_flags) == DefKind::Fn
                            && crate::sig::strip_raw_ident(view.def_name(d)) == fn_name
                        {
                            let dist = d.span_start.abs_diff(fn_start);
                            if best.is_none_or(|(bd, _)| dist < bd) {
                                best = Some((dist, idx as u32));
                            }
                        }
                    }
                    if let Some((_, local_def)) = best {
                        found = Some(GlobalDefId {
                            crate_id,
                            local_def,
                        });
                    }
                }
                if let Some(gid) = found
                    && let Some(rd) = self.format_resolved_def_for_goto(gid, overlay, loc_cache)
                {
                    return Ok(vec![rd]);
                }
            }
        }

        // `Self` inside an `impl` block (inherent `impl Foo` or trait `impl Trait for Foo`) or
        // directly inside a `struct`/`enum`/`union` definition (`storage: salsa::Storage<Self>`):
        // matches rust-analyzer's `goto_definition_on_self` by navigating to the self type.
        if matches!(
            analysis.target,
            Some(CursorTarget::Path { ref segments, is_global: false })
                if segments.len() == 1 && segments[0] == "Self"
        ) && let Some(tid) = tree.find_token_at(byte_offset)
            && tree.tokens[tid as usize].kind == SyntaxKind::SELF_TYPE_KW
        {
            if let Some(impl_nid) =
                find_enclosing_impl_before_trait(&tree, tree.tokens[tid as usize].parent)
                && let Some((fs, fl)) = impl_self_ty_focus_span(&tree, impl_nid)
            {
                let name = src
                    .get(fs as usize..fs.saturating_add(fl) as usize)
                    .unwrap_or("Self");
                return Ok(vec![self.format_local_def(
                    crate_id,
                    resolved_path,
                    src,
                    name,
                    fs,
                    fl,
                    None,
                )]);
            }
            for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
                let ak = tree.nodes[anc as usize].kind;
                if matches!(ak, SyntaxKind::IMPL | SyntaxKind::TRAIT) {
                    break;
                }
                if matches!(
                    ak,
                    SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION
                ) && let Some(nn) = tree.find_child(anc, SyntaxKind::NAME)
                    && let Some(ntid) = tree.first_ident_tok(nn)
                {
                    let ntok = tree.tokens[ntid as usize];
                    let fs = ntok.byte_start;
                    let fl = ntok.byte_end.saturating_sub(ntok.byte_start);
                    let name = tree.tok_text(src, ntid);
                    return Ok(vec![self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        name,
                        fs,
                        fl,
                        None,
                    )]);
                }
            }
        }

        // Bare `IDENT_PAT` in `match` / `if let` / `while let` / range patterns (`BLOCK_EXPR =>`,
        // `FOO =>`, `START..=END`, `UnitStruct =>`): in Rust, an unannotated identifier pattern
        // resolves to a `const`, unit enum `Variant`, or unit `struct` in scope BEFORE binding a
        // fresh local variable!
        if let Some(pat_defs) = self.resolve_const_or_unit_ident_pat(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            resolved_path,
            overlay,
            loc_cache,
        ) {
            return Ok(pat_defs);
        }

        // Local variable goto-definition (including `&self` param decl, pattern bindings `let Point { x, y: yy }`,
        // and shorthand `Point { x }`) jumps to lexical declaration in the same file (1:1 with rust-analyzer;
        // `typeDefinition` jumps to `Self`'s type). On shorthand struct literal/pattern fields (`Point { x }` /
        // `let Point { x }`), also append the struct field definition for dual identity.
        let eligible_for_local = analysis.target.is_none()
            || matches!(
                analysis.target,
                Some(CursorTarget::Path { ref segments, is_global: false }) if segments.len() == 1
            );
        let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
        let cfg_eval =
            |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
        let resolved_local = if eligible_for_local {
            crate::locals::resolve_local_in_tree_with_cfg(
                &tree,
                src,
                byte_offset,
                None,
                Some(&cfg_eval),
            )
            .and_then(|local| {
                // Fast zero-overhead re-verification: if the local's declaration came from a bare
                // pattern binding (not `self`, not a `PARAM`) whose name resolves to an in-scope
                // `const`, unit `struct`, or unit `enum` variant (e.g. glob-imported `IDENT` in
                // `IDENT if p.nth_at(2, IDENT) => ...`), re-run with `is_scope_value_pat_item` so
                // the pattern does not shadow the item inside match guards / arms!
                let decl_in_param = tree.find_token_at(local.decl_start).is_some_and(|tid| {
                    let mut cur = tree.tokens[tid as usize].parent;
                    while cur != u32::MAX {
                        let k = tree.nodes[cur as usize].kind;
                        if k == SyntaxKind::PARAM {
                            return true;
                        }
                        if matches!(
                            k,
                            SyntaxKind::MATCH_ARM
                                | SyntaxKind::LET_STMT
                                | SyntaxKind::LET_EXPR
                                | SyntaxKind::FOR_EXPR
                                | SyntaxKind::FN
                                | SyntaxKind::CLOSURE_EXPR
                        ) {
                            return false;
                        }
                        cur = tree.nodes[cur as usize].parent;
                    }
                    false
                });
                if local.name != "self"
                    && !decl_in_param
                    && let Some((from_mod, inline_path, enclosing_item)) =
                        self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                    && self.is_scope_value_pat_item(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &local.name,
                        overlay,
                    )
                {
                    let extra_check = |name: &str| {
                        self.is_scope_value_pat_item(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            name,
                            overlay,
                        )
                    };
                    crate::locals::resolve_local_in_tree_with_cfg(
                        &tree,
                        src,
                        byte_offset,
                        Some(&extra_check),
                        Some(&cfg_eval),
                    )
                } else {
                    Some(local)
                }
            })
        } else {
            None
        };
        if let Some(local) = resolved_local {
            let mut out = vec![self.format_local_def(
                crate_id,
                resolved_path,
                src,
                &local.name,
                local.decl_start,
                local.decl_len,
                None,
            )];
            if let Some((struct_path, is_global, field_name)) =
                crate::cursor::shorthand_record_field_at(&tree, src, byte_offset)
            {
                // First check block-local struct / enum-variant declarations
                // (e.g. `Opt { arg }` or `LocalEnum::Var { field }`).
                let mut found_local_field = false;
                if !is_global
                    && let Some(rd) = self.resolve_local_record_path_field_def(
                        &tree,
                        pos,
                        &struct_path,
                        &field_name,
                    )
                {
                    out.push(rd);
                    found_local_field = true;
                }
                if !found_local_field {
                    let field_analysis = CursorAnalysis {
                        target: Some(CursorTarget::RecordField {
                            struct_path,
                            is_global,
                            field_name,
                        }),
                        ident_at_cursor: analysis.ident_at_cursor,
                        cursor_span: analysis.cursor_span,
                        self_type: analysis.self_type,
                        enclosing_fn_name: analysis.enclosing_fn_name,
                    };
                    let field_res = self.resolve_cursor_target_with_confidence(
                        &tree,
                        crate_id,
                        file_id,
                        src,
                        byte_offset,
                        &field_analysis,
                        overlay,
                        None,
                    );
                    if field_res.confidence != ResolutionConfidence::Fallback {
                        for fid in field_res.defs {
                            if let Some(rd) =
                                self.format_resolved_def_for_goto(fid, overlay, loc_cache)
                            {
                                out.push(rd);
                            }
                        }
                    }
                }
            }
            return Ok(out);
        }

        // Check enclosing block-local items (`struct Opt`, `enum Sub`, `trait`, `type`, `mod`) and
        // block-local `use` shadowing BEFORE generic type parameters & module-level resolution!
        // Fixes function-local structs shadowing other files (`tests/derive/*.rs` `struct Opt`) AND
        // `fn item<bar: Qux>() { use foo::bar; bar::baz(); }` where inner `use` shadows `<bar>`.
        if let Some(CursorTarget::Path {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() == 1
            && let Some(binding) =
                self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, &segments[0])
        {
            match binding {
                LexicalTypeBinding::LocalItem { item_nid, kind, .. } => {
                    if let Some(rd) = self.format_local_item_def(
                        &tree,
                        crate_id,
                        src,
                        resolved_path,
                        item_nid,
                        kind,
                    ) {
                        return Ok(vec![rd]);
                    }
                }
                LexicalTypeBinding::LocalUse(imp) => {
                    // Check block-local module items (`fn main() { mod m { struct S; } use m::S; S }`)
                    // when module-level resolution doesn't find the local module.
                    if !imp.is_global
                        && imp.path.len() >= 2
                        && let Some(LexicalTypeBinding::LocalItem {
                            item_nid: mod_nid,
                            kind: SyntaxKind::MODULE,
                            ..
                        }) = self.lookup_lexical_type_binding(
                            &tree,
                            crate_id,
                            src,
                            byte_offset,
                            &imp.path[0],
                        )
                        && let Some(rd) = self.resolve_nested_local_mod_item(
                            &tree,
                            crate_id,
                            src,
                            resolved_path,
                            mod_nid,
                            &imp.path[1..],
                        )
                    {
                        return Ok(vec![rd]);
                    }
                    if let Some((from_mod, inline_path, enclosing_item)) =
                        self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                    {
                        let full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        let mut ids = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            &full,
                            imp.is_global,
                            0,
                            overlay,
                        );
                        // Primitive type name (`u8`, `str`, ...) in a pure type position is
                        // NEVER shadowed by a `mod u8` import (Rust primitive-vs-module rule;
                        // fixes `const_shadow_by_module`!).
                        if is_rust_primitive_name(&segments[0])
                            && is_cursor_in_pure_type_pos(&tree, byte_offset)
                            && !ids.is_empty()
                            && ids.iter().all(|&gid| {
                                self.resolver.def_kind(gid, overlay) == Some(DefKind::Module)
                            })
                        {
                            return Ok(Vec::new());
                        }
                        self.filter_path_defs_by_syntax_ns(&tree, byte_offset, &mut ids, overlay);
                        let mut out = Vec::with_capacity(ids.len());
                        for id in ids {
                            if let Some(rd) =
                                self.format_resolved_def_for_goto(id, overlay, loc_cache)
                            {
                                out.push(rd);
                            }
                        }
                        return Ok(out);
                    }
                }
                LexicalTypeBinding::GenericTypeParam | LexicalTypeBinding::GenericConstParam => {}
            }
        }

        // Block-local `Enum::Variant` and `LocalStruct::assoc_fn` inside function bodies
        // (e.g. `enum Tok { Int, Pipe }` -> `Tok::Int`, `struct S;` + `impl S { fn new() }` -> `S::new`).
        if let Some(CursorTarget::Path {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() == 2
            && let Some(LexicalTypeBinding::LocalItem { item_nid, kind, .. }) =
                self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, &segments[0])
            && let Some((member_nid, member_kind)) = self.resolve_local_type_member_nid(
                &tree,
                src,
                byte_offset,
                item_nid,
                kind,
                &segments[0],
                &segments[1],
            )
            && let Some(rd) = self.format_local_item_def(
                &tree,
                crate_id,
                src,
                resolved_path,
                member_nid,
                member_kind,
            )
        {
            return Ok(vec![rd]);
        }

        // Block-local `use nice_module::NiceStruct;` where `nice_module` is a block-local `mod`
        // (`use_inside_body`).
        if let Some(CursorTarget::UsePath {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() >= 2
            && let Some(LexicalTypeBinding::LocalItem {
                item_nid: mod_nid,
                kind: SyntaxKind::MODULE,
                ..
            }) =
                self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, &segments[0])
            && let Some(rd) = self.resolve_nested_local_mod_item(
                &tree,
                crate_id,
                src,
                resolved_path,
                mod_nid,
                &segments[1..],
            )
        {
            return Ok(vec![rd]);
        }

        // Block-local `const` / `static` items declared inside a function or block (e.g.
        // `static HELP: &str = ...;` in `clap` tests, `const NUM_BYTES: usize = 32;` in `tokio`).
        if let Some(CursorTarget::Path {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() == 1
            && let Some((item_nid, kind)) =
                self.lookup_lexical_value_item(&tree, crate_id, src, byte_offset, &segments[0])
            && let Some(rd) =
                self.format_local_item_def(&tree, crate_id, src, resolved_path, item_nid, kind)
        {
            return Ok(vec![rd]);
        }

        // Block-local struct or enum-variant literal/pattern field
        // (`Opt { arg: 42 }` or `LocalEnum::Var { field: x }` inside a function).
        if let Some(CursorTarget::RecordField {
            ref struct_path,
            is_global: false,
            ref field_name,
        }) = analysis.target
            && let Some(rd) =
                self.resolve_local_record_path_field_def(&tree, pos, struct_path, field_name)
        {
            return Ok(vec![rd]);
        }

        // Block-local struct field access (`let o = Opt { ... }; o.field` or `let o: Opt = ...; o.field`).
        if let Some(CursorTarget::FieldAccess { ref field_name, .. }) = analysis.target
            && let Some(rd) = self.resolve_local_field_access_def(
                &tree,
                crate_id,
                src,
                byte_offset,
                resolved_path,
                field_name,
            )
        {
            return Ok(vec![rd]);
        }

        if eligible_for_local
            && let Some(gp) = resolve_generic_type_param_in_tree(&tree, src, byte_offset)
        {
            return Ok(vec![self.format_generic_param_def(
                crate_id,
                resolved_path,
                src,
                &gp,
            )]);
        }

        // Lexically scoped nested `fn` declarations inside function bodies shadow same-named
        // global functions (consistent with `refs` / `resolve_position_target` / `hover`).
        if let Some(nested_defs) = self.resolve_nested_fn_or_tls_at_cursor(&tree, pos, true) {
            return Ok(nested_defs);
        }

        // Tuple field index (`pair.0`, `tup.1`): jump directly to the tuple struct field span
        // (`pub i32` / `pub u8`) and return empty for anonymous tuples (never FST guesses!).
        if let Some(CursorTarget::FieldAccess { ref field_name, .. }) = analysis.target
            && field_name.parse::<usize>().is_ok()
        {
            if let Some(t2) = self.analyze_fn_at_cursor(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                byte_offset,
                overlay,
            ) && let Some((Some(adt_def), fidx, is_pub, ref fty)) = t2.cursor_tuple_field
                && let Some(rd) =
                    self.format_tuple_field_def(adt_def, fidx, is_pub, fty, overlay, loc_cache)
            {
                return Ok(vec![rd]);
            }
            return Ok(Vec::new());
        }

        // `?` (`TRY_EXPR` -> `Try::branch`), `.await` (`AWAIT_EXPR` -> `Future::poll`), and
        // range operators (`..` / `..=` -> `core::ops::Range*`).
        if analysis.target.is_none()
            && let Some(op_defs) =
                self.resolve_operator_goto(&tree, crate_id, file_id, src, byte_offset, overlay)
        {
            let mut out = Vec::with_capacity(op_defs.len());
            for id in op_defs {
                if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache) {
                    out.push(rd);
                }
            }
            return Ok(out);
        }

        // Field/variant navigation inside `offset_of!(Type, field)` / `core::mem::offset_of!(Bar, 0.Abc.0.field)`.
        if let Some(rds) = self.resolve_offset_of_goto(ast, byte_offset, loc_cache) {
            return Ok(rds);
        }

        // Lifetimes (`'a`) and loop/block labels (`'lbl:`), control-flow keywords (`return`,
        // `break`, `continue`, `for`, `fn`, `match`, `=>`, `if`/`else`), and `include!`/`include_str!`/
        // `include_bytes!` target files.
        if analysis.target.is_none() {
            if let Some(rd) = self.resolve_lifetime_or_label_goto(
                &tree,
                crate_id,
                src,
                byte_offset,
                resolved_path,
            ) {
                return Ok(vec![rd]);
            }
            if let Some(rd) = self.resolve_control_flow_keyword_goto(
                &tree,
                crate_id,
                src,
                byte_offset,
                resolved_path,
            ) {
                return Ok(vec![rd]);
            }
            if let Some(rd) =
                self.resolve_include_macro_goto(&tree, crate_id, src, byte_offset, resolved_path)
            {
                return Ok(vec![rd]);
            }
            // Implicit format argument (`format_args!("hello {a}")` / `format!("hello {Bar}")`):
            // resolve active local binding first, else module-scoped path.
            if let Some((fmt_ident, _)) =
                crate::cursor::extract_format_arg_ident_at(&tree, src, byte_offset)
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
                ) {
                    return Ok(vec![self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        &local.name,
                        local.decl_start,
                        local.decl_len,
                        None,
                    )]);
                }
                if let Some((from_mod, inline_path, enclosing_item)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                {
                    let resolved = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &[fmt_ident.as_str()],
                        false,
                        0,
                        overlay,
                    );
                    if !resolved.is_empty() {
                        let mut out = Vec::with_capacity(resolved.len());
                        for id in resolved {
                            if let Some(rd) =
                                self.format_resolved_def_for_goto(id, overlay, loc_cache)
                            {
                                out.push(rd);
                            }
                        }
                        return Ok(out);
                    }
                }
            }
        }

        // Fully-qualified UFCS `<SelfTy as Trait<Args>>::item`: when `SelfTy` resolves to a
        // concrete nominal/primitive/slice/ref type and a unique reachable `impl Trait<Args> for SelfTy`
        // defines `item`, jump directly to the concrete impl item (1:1 with rust-analyzer & SCIP).
        if let Some(crate::cursor::QualifiedAsTrait {
            self_segs,
            self_is_global,
            self_ty_raw,
            trait_segs,
            trait_first_arg_head,
            item_name,
        }) = crate::cursor::qualified_as_trait_at(&tree, src, byte_offset)
            && let Some(trait_head) = trait_segs.last().map(String::as_str)
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let self_te_opt = crate::sig::parse_type_expr(&self_ty_raw);
            let concrete_self = if !self_segs.is_empty() {
                let srefs: Vec<&str> = self_segs.iter().map(String::as_str).collect();
                let self_defs = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &srefs,
                    self_is_global,
                    0,
                    overlay,
                );
                self_defs.into_iter().find(|&g| {
                    self.resolver.def_kind(g, overlay).is_some_and(|k| {
                        matches!(k, DefKind::Struct | DefKind::Enum | DefKind::Union)
                    })
                })
            } else {
                None
            };
            struct UfcsSelfLookup {
                head: String,
                owner_crate: Option<u16>,
                expect_ref: bool,
                expect_mut: bool,
                expect_slice_elem: Option<String>,
            }
            let lookup_info: Option<UfcsSelfLookup> = if let Some(self_gid) = concrete_self
                && let Some(sinfo) = self.resolver.def_info(self_gid, overlay)
            {
                let is_ref = self_te_opt.as_ref().is_some_and(|t| t.is_ref);
                let is_mut = self_te_opt.as_ref().is_some_and(|t| t.is_mut_ref);
                Some(UfcsSelfLookup {
                    head: crate::sig::strip_raw_ident(&sinfo.name).to_owned(),
                    owner_crate: Some(self_gid.crate_id),
                    expect_ref: is_ref,
                    expect_mut: is_mut,
                    expect_slice_elem: None,
                })
            } else if let Some(ref ste) = self_te_opt
                && let Some(head) = ste.head_name()
                && (ste.is_slice() || crate::sig::is_primitive_type(head) || head == "()")
            {
                let slice_elem = if ste.is_slice() {
                    ste.args
                        .first()
                        .and_then(|a| a.head_name().map(str::to_owned))
                } else {
                    None
                };
                Some(UfcsSelfLookup {
                    head: head.to_owned(),
                    owner_crate: None,
                    expect_ref: ste.is_ref,
                    expect_mut: ste.is_mut_ref,
                    expect_slice_elem: slice_elem,
                })
            } else {
                None
            };
            if let Some(UfcsSelfLookup {
                head: self_head,
                owner_crate,
                expect_ref,
                expect_mut,
                expect_slice_elem,
            }) = lookup_info
            {
                let self_has_enclosing_gen_arg = self_te_opt.as_ref().is_some_and(|ste| {
                    ste.args.iter().any(|a| {
                        a.path.len() == 1
                            && !a.is_global
                            && matches!(
                                self.lookup_lexical_type_binding(
                                    &tree,
                                    crate_id,
                                    src,
                                    byte_offset,
                                    &a.path[0],
                                ),
                                Some(LexicalTypeBinding::GenericTypeParam)
                            )
                    })
                });
                let trait_head_clean = crate::sig::strip_raw_ident(trait_head);
                let mut exact_arg_hits: Vec<GlobalDefId> = Vec::new();
                let mut generic_arg_hits: Vec<GlobalDefId> = Vec::new();
                let mut impl_hits: Vec<GlobalDefId> = Vec::new();
                self.for_each_reachable_impl(
                    crate_id,
                    &self_head,
                    true,
                    owner_crate,
                    |impl_gid, isig, hdr| {
                        if hdr.trait_head.as_deref() != Some(trait_head_clean) {
                            return;
                        }
                        if self_has_enclosing_gen_arg {
                            let full = crate::sig::parse_full_impl(isig);
                            let has_bounds = full
                                .generics
                                .type_params
                                .iter()
                                .any(|gp| !gp.bounds.is_empty())
                                || !full.generics.where_preds.is_empty();
                            if has_bounds {
                                return;
                            }
                        }
                        if let Some(impl_self_te) =
                            crate::sig::parse_type_expr(&hdr.self_type_display)
                        {
                            if impl_self_te.is_ref != expect_ref
                                || (expect_ref && impl_self_te.is_mut_ref != expect_mut)
                            {
                                return;
                            }
                            if let Some(ref want_elem) = expect_slice_elem
                                && impl_self_te.is_slice()
                                && let Some(impl_elem) =
                                    impl_self_te.args.first().and_then(|a| a.head_name())
                                && impl_elem != want_elem.as_str()
                            {
                                let full = crate::sig::parse_full_impl(isig);
                                if !full
                                    .generics
                                    .type_params
                                    .iter()
                                    .any(|gp| gp.name == impl_elem)
                                {
                                    return;
                                }
                            }
                        }
                        for child in self
                            .resolver
                            .find_direct_child_by_name(impl_gid, &item_name, false, overlay)
                        {
                            if let Some(ref want) = trait_first_arg_head {
                                let full = crate::sig::parse_full_impl(isig);
                                if let Some(tr_ty) = full.trait_ty {
                                    let exact = tr_ty.args.iter().any(|a| {
                                        a.peel_smart_ptr().head_name() == Some(want.as_str())
                                    });
                                    if exact {
                                        if !exact_arg_hits.contains(&child) {
                                            exact_arg_hits.push(child);
                                        }
                                    } else if tr_ty.args.iter().any(|a| {
                                        a.peel_smart_ptr().head_name().is_some_and(|ah| {
                                            full.generics.type_params.iter().any(|gp| gp.name == ah)
                                        })
                                    }) && !generic_arg_hits.contains(&child)
                                    {
                                        generic_arg_hits.push(child);
                                    }
                                }
                            }
                            if !impl_hits.contains(&child) {
                                impl_hits.push(child);
                            }
                        }
                    },
                );
                let picked = if exact_arg_hits.len() == 1 {
                    Some(exact_arg_hits[0])
                } else if trait_first_arg_head.is_some() && generic_arg_hits.len() == 1 {
                    Some(generic_arg_hits[0])
                } else if impl_hits.len() == 1 {
                    Some(impl_hits[0])
                } else {
                    None
                };
                if let Some(hit_gid) = picked
                    && let Some(rd) = self.format_resolved_def_for_goto(hit_gid, overlay, loc_cache)
                {
                    return Ok(vec![rd]);
                }
            }
        }

        // Explicit rustdoc intra-doc link `[Point]` / `[foo::helper]` / `[label](Self::One)` navigation.
        if analysis.target.is_none()
            && let Some((doc_segs, is_global, _span)) =
                crate::cursor::extract_doc_link_at_offset(src, byte_offset)
        {
            let resolved = self.resolve_doc_link_defs(ast, byte_offset, &doc_segs, is_global);
            if !resolved.is_empty() {
                let mut out = Vec::with_capacity(resolved.len());
                for id in resolved {
                    if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache) {
                        out.push(rd);
                    }
                }
                return Ok(out);
            }
        }

        // Lexical type-namespace binding BEFORE module/primitive dispatch: handles function/block-local
        // `struct u8; impl u8 { const MAX: i32 = 12; } u8::MAX` and prevents shadowed local items
        // or generic parameters from ever falling back to `core::primitive::*`.
        let mut lexical_blocks_prim_fallback = false;
        if let Some(CursorTarget::Path {
            ref segments,
            is_global,
        }) = analysis.target
            && !is_global
            && segments.len() >= 2
        {
            match self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, &segments[0])
            {
                Some(LexicalTypeBinding::LocalItem {
                    block_nid,
                    item_nid,
                    kind,
                }) => {
                    if segments.len() == 2 {
                        let local_hits = self.resolve_local_item_assoc_defs(
                            &tree,
                            pos,
                            block_nid,
                            item_nid,
                            kind,
                            &segments[1],
                        );
                        if !local_hits.is_empty() {
                            return Ok(local_hits);
                        }
                        if let Some((from_mod, inline_path, enclosing_item)) =
                            self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                        {
                            let derived = self.resolve_local_item_derived_assoc_defs(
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
                                item_nid,
                                &segments[1],
                                loc_cache,
                            );
                            if !derived.is_empty() {
                                return Ok(derived);
                            }
                        }
                    }
                    // Function-local type alias targeting an outer module/crate type
                    // (e.g. `type Bmv = BinaryMetadataValue; Bmv::from_shared_unchecked(...)`):
                    // expand the alias RHS and resolve `<Target>::<rest...>` in scope!
                    if kind == SyntaxKind::TYPE_ALIAS
                        && let Some(rhs) =
                            crate::sig::parse_type_alias_target(tree.node_text(src, item_nid))
                        && !rhs.path.is_empty()
                    {
                        let mut rewritten_segs = rhs.path;
                        rewritten_segs.extend(segments[1..].iter().cloned());
                        let mut rewritten_analysis = analysis.clone();
                        rewritten_analysis.target = Some(CursorTarget::Path {
                            segments: rewritten_segs,
                            is_global: rhs.is_global,
                        });
                        let alias_ids = self.resolve_cursor_target(
                            &tree,
                            crate_id,
                            file_id,
                            src,
                            byte_offset,
                            &rewritten_analysis,
                            overlay,
                        );
                        if !alias_ids.is_empty() {
                            let mut out = Vec::with_capacity(alias_ids.len());
                            for id in alias_ids {
                                if let Some(rd) = self.format_resolved_def(id, overlay, loc_cache)
                                    && !out.iter().any(|x: &ResolvedDef| {
                                        x.location.file == rd.location.file
                                            && x.location.byte_start == rd.location.byte_start
                                    })
                                {
                                    out.push(rd);
                                }
                            }
                            if !out.is_empty() {
                                return Ok(out);
                            }
                        }
                    }
                    return Ok(Vec::new());
                }
                Some(
                    LexicalTypeBinding::GenericTypeParam | LexicalTypeBinding::GenericConstParam,
                ) => {
                    lexical_blocks_prim_fallback = true;
                }
                Some(LexicalTypeBinding::LocalUse(_)) | None => {}
            }
        }

        let mut ids = self.resolve_cursor_target(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            &analysis,
            overlay,
        );

        // Preserve rsym's existing `goto_def` contract on `impl Trait for Type { fn foo }`
        // (verified in `bench/run_bench.py` `def impl Trait method fn cx -> SolverDelegate::cx`):
        // jumping from the overriding impl item's own `DefName` directly to its trait declaration.
        if matches!(analysis.target, Some(CursorTarget::DefName { .. }))
            && ids.len() == 1
            && let Some(trait_item) = self
                .resolver
                .resolve_trait_item_for_impl_item(ids[0], overlay)
        {
            ids[0] = trait_item;
        }

        // For `Self::AssocType` inside `impl Trait for Type`, jump to the trait's associated
        // type declaration (1:1 with `rust-analyzer` SCIP & RA conformance), while keeping
        // `Resolver` returning the impl's concrete `type Assoc = ...;` for Tier 2 type inference.
        if let Some(CursorTarget::Path {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() == 2
            && segments[0] == "Self"
        {
            for id in &mut ids {
                if self.resolver.def_kind(*id, overlay) == Some(DefKind::TypeAlias)
                    && let Some(trait_item) =
                        self.resolver.resolve_trait_item_for_impl_item(*id, overlay)
                {
                    *id = trait_item;
                }
            }
            let mut deduped = Vec::with_capacity(ids.len());
            for id in ids {
                if !deduped.contains(&id) {
                    deduped.push(id);
                }
            }
            ids = deduped;
        }

        // Disambiguate same-name type-ns vs value-ns items (e.g. `struct Foo {}` + `fn Foo() {}`
        // in `let x: bar::Foo`) using the cursor's syntactic namespace.
        if matches!(analysis.target, Some(CursorTarget::Path { .. })) && ids.len() > 1 {
            self.filter_path_defs_by_syntax_ns(&tree, byte_offset, &mut ids, overlay);
        }

        // UFCS trait method calls (`Trait::<Args>::method(concrete_recv, ...)`) jump to the
        // concrete overriding `impl Trait for ConcreteRecv { fn method }` when unambiguous, while
        // keeping defaulted methods, 0-self static trait fns, and generic receivers on the trait.
        if let Some(CursorTarget::Path { ref segments, .. }) = analysis.target
            && segments.len() >= 2
            && ids.len() == 1
            && let Some(impl_method) =
                self.resolve_ufcs_trait_method_call_goto(ast, byte_offset, ids[0])
        {
            ids = vec![impl_method];
        }

        // In Rust, a primitive builtin type prefix (`str::f()`, `u8::MAX`) is NOT a same-named
        // `mod str` when the following path segment (`f`) does not exist in `mod str`!
        if let Some(CursorTarget::Path {
            ref segments,
            is_global: false,
        }) = analysis.target
            && segments.len() == 1
            && is_rust_primitive_name(&segments[0])
            && !ids.is_empty()
            && ids
                .iter()
                .all(|&gid| self.resolver.def_kind(gid, overlay) == Some(DefKind::Module))
            && let Some(next_seg) = next_path_segment_after_cursor(&tree, src, byte_offset)
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let two_segs = [segments[0].as_str(), next_seg.as_str()];
            let full_hits = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &two_segs,
                false,
                0,
                overlay,
            );
            if full_hits.is_empty() {
                ids.clear();
            }
        }

        // Conversion method redirects matching rust-analyzer Go-to-Def semantics:
        // `.into()` -> concrete `From::from`, `.try_into()` -> `TryFrom::try_from`,
        // `.parse()` -> `FromStr::from_str`, `.to_string()` -> `Display::fmt`.
        if let Some(CursorTarget::MethodCall {
            ref method_name, ..
        }) = analysis.target
            && matches!(
                method_name.as_str(),
                "into" | "try_into" | "parse" | "to_string"
            )
            && self.is_conversion_trait_or_empty(&ids, method_name, overlay)
            && let Some(conv_ids) =
                self.resolve_conversion_method_goto(ast, byte_offset, method_name)
        {
            ids = conv_ids;
        }

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(rd) = self.format_resolved_def_for_goto(id, overlay, loc_cache) {
                let template_rd =
                    self.resolve_macro_template_def_target(id, &rd, overlay, loc_cache);
                out.push(rd);
                if let Some(trd) = template_rd {
                    out.push(trd);
                }
            }
        }
        // Tier-2 inferred block-local struct field access (`if let Some(parent) = stack.last_mut() { parent.vis }`):
        // when `resolve_cursor_target` finds no module-level field, check whether Tier 2 inferred a
        // block-local `struct` type for the receiver expression.
        if out.is_empty()
            && let Some(CursorTarget::FieldAccess { ref field_name, .. }) = analysis.target
            && field_name.parse::<usize>().is_err()
            && let Some(tok_id) = tree.find_token_at(byte_offset)
            && let Some(t2) = self.analyze_fn_at_cursor(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                byte_offset,
                overlay,
            )
            && let Some((recv_ty, None)) = t2
                .field_accesses
                .get(&tree.tokens[tok_id as usize].byte_start)
            && let Some(head) = recv_ty.head_name()
            && !head.is_empty()
            && let Some(LexicalTypeBinding::LocalItem { item_nid, kind, .. }) =
                self.lookup_lexical_type_binding(&tree, crate_id, src, byte_offset, head)
            && let Some(rd) =
                self.resolve_local_record_field_def(&tree, pos, item_nid, kind, field_name)
        {
            return Ok(vec![rd]);
        }

        // Function-like proc-macro calls (`fn_macro!()`, `mac::fn_macro!()`): resolve
        // `#[proc_macro]` functions in proc-macro crates even when unexported in test fixtures.
        if out.is_empty()
            && let Some(CursorTarget::MacroCall {
                ref segments,
                is_global,
            }) = analysis.target
            && let Some((from_mod, inline_path, _)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let seg_refs: Vec<&str> = segments.iter().map(String::as_str).collect();
            let fn_uses = self.collect_active_fn_local_uses(&tree, crate_id, src, byte_offset);
            let pm_defs = self.resolve_proc_macro_defs(
                NavScopeCtx {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                &seg_refs,
                is_global,
                &fn_uses,
                false,
                loc_cache,
            );
            if !pm_defs.is_empty() {
                return Ok(pm_defs);
            }
        }
        // Builtin primitive type navigation (`&str` -> `mod prim_str` in `libstd` / `std` / `core`).
        if out.is_empty()
            && !lexical_blocks_prim_fallback
            && let Some(CursorTarget::Path {
                ref segments,
                is_global: false,
            }) = analysis.target
            && segments.len() == 1
            && is_rust_primitive_name(&segments[0])
            && is_type_position_token(&tree, byte_offset)
            && let Some(prim_gid) = self.find_primitive_doc_module(crate_id, &segments[0], overlay)
            && let Some(rd) = self.format_resolved_def_for_goto(prim_gid, overlay, loc_cache)
        {
            return Ok(vec![rd]);
        }
        // Proc-macro derive re-exports (`pub use clap_derive::{Args, ValueEnum};` /
        // `pub use serde_derive::{Deserialize, Serialize};`): resolve to `#[proc_macro_derive(Name)]`.
        if out.is_empty()
            && let Some(CursorTarget::UsePath {
                ref segments,
                is_global,
            }) = analysis.target
            && segments.len() >= 2
            && let Some((from_mod, inline_path, _)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let seg_refs: Vec<&str> = segments.iter().map(String::as_str).collect();
            let pm_defs = self.resolve_proc_macro_defs(
                NavScopeCtx {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                &seg_refs,
                is_global,
                &[],
                true,
                loc_cache,
            );
            if !pm_defs.is_empty() {
                return Ok(pm_defs);
            }
        }
        // Block-local method call resolution (`fn outer() { struct S; impl S { fn peek(&self) {} } }`
        // and `impl T for S { fn a(&self) {} }` + `#[derive(Parser)] struct Opt`).
        // A block-local inherent `impl` on a block-local struct ALWAYS shadows same-named
        // module-level/external structs (e.g. local `struct Parser` vs `rsym_cfg::Parser`).
        if let Some(CursorTarget::MethodCall {
            ref method_name, ..
        }) = analysis.target
            && let Some(rd) = self.resolve_block_local_method_call(
                &tree,
                pos,
                method_name,
                loc_cache,
                !out.is_empty(),
            )
        {
            return Ok(vec![rd]);
        }
        // Non-fn initializer method call fallback (`const X: TokenSet = A.union(B);`,
        // `struct Struct { field: () = S.foo() }`).
        if out.is_empty()
            && analysis.enclosing_fn_name.is_none()
            && let Some(CursorTarget::MethodCall {
                ref method_name, ..
            }) = analysis.target
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            && let Some(m_gid) = self.resolve_const_expr_method_call(
                &tree,
                NavScopeCtx {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item,
                    overlay,
                },
                src,
                byte_offset,
                method_name,
            )
            && let Some(rd) = self.format_resolved_def_for_goto(m_gid, overlay, loc_cache)
        {
            return Ok(vec![rd]);
        }
        // Module-level `#[derive(...)]` associated fn calls (`Opt::try_parse_from(...)` where
        // `#[derive(Parser)] struct Opt` is declared at module scope).
        if out.is_empty()
            && !lexical_blocks_prim_fallback
            && let Some(CursorTarget::Path {
                ref segments,
                is_global,
            }) = analysis.target
            && segments.len() >= 2
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let derived = self.resolve_adt_derived_assoc_defs(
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
            );
            if !derived.is_empty() {
                return Ok(derived);
            }
        }
        // On-demand sysroot macro-generated primitive associated item lookup (e.g.
        // `core::primitive::u8::MAX` generated by `uint_impl!` inside `impl u8` in
        // `core/src/num/mod.rs`, which exceeds index-time MBE expansion budget).
        if out.is_empty()
            && !lexical_blocks_prim_fallback
            && let Some(CursorTarget::Path {
                ref segments,
                is_global,
            }) = analysis.target
            && segments.len() >= 2
            && let Some((from_mod, inline_path, _)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        {
            let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
            out = self.resolve_primitive_macro_assoc_defs(
                NavCursor {
                    tree: &tree,
                    src,
                    byte_offset,
                },
                NavScopeCtx {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                &segs,
                is_global,
                loc_cache,
            );
        }
        Ok(out)
    }

    /// Go-to-Declaration (`textDocument/declaration`): jumps from `impl Trait for Type` items
    /// OR trait-impl method calls straight to the `trait` declaration (walking super-traits),
    /// or to local variable declarations; falls back to `goto_def`.
    pub fn goto_declaration_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.goto_declaration_with_overlay(file, byte_offset, src_override, None)
    }

    pub fn goto_declaration_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Vec<ResolvedDef>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.goto_declaration_with_overlay_cache(
            file,
            byte_offset,
            src_override,
            overlay,
            &mut loc_cache,
        )
    }

    pub fn goto_declaration_with_overlay_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                let tree = self.resolver.build_syntax_tree_for_offset(
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    eff_overlay,
                );
                let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
                let eligible_for_local = analysis.target.is_none()
                    || matches!(
                        analysis.target,
                        Some(CursorTarget::Path { ref segments, is_global: false }) if segments.len() == 1
                    );
                let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
                let cfg_eval =
                    |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
                if eligible_for_local
                    && let Some(local) = crate::locals::resolve_local_in_tree_with_cfg(
                        &tree,
                        src,
                        byte_offset,
                        None,
                        Some(&cfg_eval),
                    )
                {
                    return Ok(vec![self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        &local.name,
                        local.decl_start,
                        local.decl_len,
                        None,
                    )]);
                }

                if eligible_for_local
                    && let Some(gp) = resolve_generic_type_param_in_tree(&tree, src, byte_offset)
                {
                    return Ok(vec![self.format_generic_param_def(
                        crate_id,
                        resolved_path,
                        src,
                        &gp,
                    )]);
                }

                if let Some(nested_defs) = self.resolve_nested_fn_or_tls_at_cursor(
                    &tree,
                    SourcePosCtx {
                        crate_id,
                        file_id,
                        resolved_path,
                        src,
                        byte_offset,
                        overlay: eff_overlay,
                    },
                    false,
                ) {
                    return Ok(nested_defs);
                }

                if let Some(CursorTarget::FieldAccess { ref field_name, .. }) = analysis.target
                    && field_name.parse::<usize>().is_ok()
                {
                    if let Some(t2) = self.analyze_fn_at_cursor(
                        &tree,
                        crate_id,
                        file_id,
                        src,
                        byte_offset,
                        byte_offset,
                        eff_overlay,
                    ) && let Some((Some(adt_def), fidx, is_pub, ref fty)) = t2.cursor_tuple_field
                        && let Some(rd) = self.format_tuple_field_def(
                            adt_def,
                            fidx,
                            is_pub,
                            fty,
                            eff_overlay,
                            loc_cache,
                        )
                    {
                        return Ok(vec![rd]);
                    }
                    return Ok(Vec::new());
                }

                let ids = self.resolve_cursor_target(
                    &tree,
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    &analysis,
                    eff_overlay,
                );
                let mut mapped = Vec::with_capacity(ids.len());
                for id in ids {
                    if let Some(tr_item) = self
                        .resolver
                        .resolve_trait_item_for_impl_item(id, eff_overlay)
                    {
                        if !mapped.contains(&tr_item) {
                            mapped.push(tr_item);
                        }
                    } else if !mapped.contains(&id) {
                        mapped.push(id);
                    }
                }
                let mut out = Vec::with_capacity(mapped.len());
                for id in mapped {
                    if let Some(rd) = self.format_resolved_def(id, eff_overlay, loc_cache) {
                        out.push(rd);
                    }
                }
                Ok(out)
            },
        )
    }

    // ========================================================================
    // 1b. Go-to-Type-Definition & Go-to-Implementation (for LSP)
    // ========================================================================

    /// Resolve the underlying type definition of the expression/binding/item under `byte_offset`.
    pub fn goto_type_def_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.goto_type_def_with_overlay(file, byte_offset, src_override, None)
    }

    pub fn goto_type_def_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Vec<ResolvedDef>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.goto_type_def_with_overlay_cache(
            file,
            byte_offset,
            src_override,
            overlay,
            &mut loc_cache,
        )
    }

    pub fn goto_type_def_with_overlay_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ResolvedDef>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, resolved_path, src, eff_overlay| {
                self.goto_type_def_in_source_inner(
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

    fn goto_type_def_in_source_inner(
        &self,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
        macro_unwrap_depth: u8,
    ) -> io::Result<Vec<ResolvedDef>> {
        let SourcePosCtx {
            crate_id,
            file_id,
            src,
            byte_offset,
            overlay: eff_overlay,
            ..
        } = pos;
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        );
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);

        // 0. Unwrap enclosing macro (`id! { fn bar() { let f = Foo {}; } }`, etc.) with exact byte offsets.
        if macro_unwrap_depth < 3
            && (analysis.target.is_none()
                || crate::cursor::is_inside_macro_token_tree(&tree, byte_offset))
            && !crate::cursor::is_inside_attr(&tree, byte_offset)
            && let Some(unwrapped) = Self::try_unwrap_macro_source_at(&tree, src, byte_offset)
        {
            let res = self.goto_type_def_in_source_inner(
                pos.with_src(&unwrapped),
                loc_cache,
                macro_unwrap_depth + 1,
            )?;
            if !res.is_empty() {
                return Ok(res);
            }
        }

        let mut type_ids: Vec<GlobalDefId> = Vec::new();
        let mut seen = FxHashSet::default();

        // 0b. Implicit format argument (`format_args!("hello {a}")` / `format_args!("hello {Bar}")`).
        if let Some((fmt_ident, _)) =
            crate::cursor::extract_format_arg_ident_at(&tree, src, byte_offset)
            && let Some((mod_id, inline_path, enclosing_impl)) =
                self.scope_context_at(crate_id, file_id, byte_offset, eff_overlay)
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
            ) && let Some(t2) = self.analyze_fn_at_scope(
                &tree,
                crate_id,
                mod_id,
                &inline_path,
                enclosing_impl,
                src,
                local.decl_start,
                eff_overlay,
            ) && let Some((_, ref ty, _, _)) = t2.cursor_local
            {
                let peeled = ty.peel_smart_ptr();
                self.collect_type_defs_from_expr(
                    NavScopeCtx {
                        crate_id,
                        from_mod: mod_id,
                        inline_path: &inline_path,
                        enclosing_item: enclosing_impl,
                        overlay: eff_overlay,
                    },
                    peeled,
                    0,
                    &mut seen,
                    &mut type_ids,
                );
            }
            if type_ids.is_empty() {
                for did in self.resolver.resolve_path_with_overlay(
                    crate_id,
                    mod_id,
                    &inline_path,
                    enclosing_impl,
                    &[fmt_ident.as_str()],
                    false,
                    0,
                    eff_overlay,
                ) {
                    self.collect_item_value_type_defs(did, eff_overlay, &mut seen, &mut type_ids);
                }
            }
        }

        // 0c. Record literal / record pattern field (both explicit `Foo { foo: bar }` and shorthand
        //     `Foo { foo }` / `let Foo { foo }`): resolve the struct field's declared type FIRST
        //     so shorthand field names never collide with same-named functions or outer expr types!
        if type_ids.is_empty() {
            let rec_field_target = match &analysis.target {
                Some(CursorTarget::RecordField {
                    struct_path,
                    is_global,
                    field_name,
                }) => Some((struct_path.clone(), *is_global, field_name.clone())),
                _ => crate::cursor::shorthand_record_field_at(&tree, src, byte_offset),
            };
            if let Some((struct_path, is_global, field_name)) = rec_field_target {
                let field_analysis = CursorAnalysis {
                    target: Some(CursorTarget::RecordField {
                        struct_path,
                        is_global,
                        field_name,
                    }),
                    ident_at_cursor: analysis.ident_at_cursor.clone(),
                    cursor_span: analysis.cursor_span,
                    self_type: analysis.self_type.clone(),
                    enclosing_fn_name: analysis.enclosing_fn_name.clone(),
                };
                let defs = self.resolve_cursor_target(
                    &tree,
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    &field_analysis,
                    eff_overlay,
                );
                for did in defs {
                    self.collect_item_value_type_defs(did, eff_overlay, &mut seen, &mut type_ids);
                }
            }
        }

        // 1. Tier 2 ephemeral single-function inference (handles pattern destructuring, closures,
        //    iterators, `.await`, `for`, custom `Deref`, generic instantiations, locals, expressions!).
        if type_ids.is_empty()
            && analysis.enclosing_fn_name.is_some()
            && let Some((mod_id, inline_path, enclosing_impl)) =
                self.scope_context_at(crate_id, file_id, byte_offset, eff_overlay)
            && let Some(t2) = self.analyze_fn_at_scope(
                &tree,
                crate_id,
                mod_id,
                &inline_path,
                enclosing_impl,
                src,
                byte_offset,
                eff_overlay,
            )
        {
            let candidate_ty = t2
                .cursor_local
                .as_ref()
                .map(|(_, ty, _, _)| ty)
                .or(t2.cursor_field.as_ref().map(|(_, ty)| ty))
                .or(t2.cursor_tuple_field.as_ref().map(|(_, _, _, ty)| ty))
                .or(t2.cursor_method_ret_ty.as_ref())
                .or(t2.cursor_expr_ty.as_ref());
            if let Some(ty) = candidate_ty
                && !ty.is_closure()
                && !ty.is_fn_ptr()
            {
                let peeled = ty.peel_smart_ptr();
                self.collect_type_defs_from_expr(
                    NavScopeCtx {
                        crate_id,
                        from_mod: mod_id,
                        inline_path: &inline_path,
                        enclosing_item: enclosing_impl,
                        overlay: eff_overlay,
                    },
                    peeled,
                    0,
                    &mut seen,
                    &mut type_ids,
                );
            }
        }

        // 2. Otherwise resolve cursor definition and jump to its value/alias/type definition.
        if type_ids.is_empty() {
            let defs = self.resolve_cursor_target(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                &analysis,
                eff_overlay,
            );
            for did in defs {
                self.collect_item_value_type_defs(did, eff_overlay, &mut seen, &mut type_ids);
            }
        }

        let mut out = Vec::with_capacity(type_ids.len());
        for id in type_ids {
            if let Some(rd) = self.format_resolved_def(id, eff_overlay, loc_cache) {
                out.push(rd);
            }
        }
        Ok(out)
    }

    /// Resolve implementations of the trait or type under `byte_offset` (LSP `textDocument/implementation`).
    pub fn goto_impl_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        limit: usize,
    ) -> io::Result<Vec<ImplInfo>> {
        self.goto_impl_with_overlay(file, byte_offset, src_override, None, limit)
    }

    pub fn goto_impl_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<Vec<ImplInfo>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.goto_impl_with_overlay_cancel_cache(
            file,
            byte_offset,
            src_override,
            overlay,
            limit,
            None,
            &mut loc_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn goto_impl_with_overlay_cancel_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ImplInfo>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(Vec::new());
        }
        let defs =
            self.goto_def_with_overlay_cache(file, byte_offset, src_override, overlay, loc_cache)?;
        let Some(first) = defs.first() else {
            // Builtin primitive types (`bool`, `u8`, `str`, ...) OR block-local item declarations
            // (`fn test() { struct Foo; impl Foo {} }`, `fn test() { trait Foo { fn foo() {} } }`)!
            if let Ok((crate_id, file_id, resolved_path)) = self.locate_file(file) {
                let owned;
                let src = match src_override {
                    Some(s) => s,
                    None => {
                        owned = fs::read_to_string(&resolved_path)?;
                        &owned
                    }
                };
                let tree = self.resolver.build_syntax_tree_for_offset(
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    overlay,
                );
                let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
                if let Some(CursorTarget::DefName { byte_start, name }) = analysis.target
                    && let Some(tid) = tree.find_token_at(byte_start)
                {
                    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
                    if ancs
                        .iter()
                        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)
                        && let Some(&parent_nid) = ancs.get(1)
                    {
                        let kind_str = match tree.nodes[parent_nid as usize].kind {
                            SyntaxKind::STRUCT => Some("struct"),
                            SyntaxKind::ENUM => Some("enum"),
                            SyntaxKind::UNION => Some("union"),
                            SyntaxKind::TRAIT => Some("trait"),
                            SyntaxKind::FN => Some("fn"),
                            SyntaxKind::CONST => Some("const"),
                            SyntaxKind::TYPE_ALIAS => Some("type"),
                            _ => None,
                        };
                        if let Some(ks) = kind_str {
                            let tok = tree.tokens[tid as usize];
                            let synth = self.format_span_def(
                                crate_id,
                                &resolved_path,
                                src,
                                tok.byte_start,
                                tok.byte_end,
                                name,
                                ks,
                            );
                            if let Some(local_impls) = self.find_block_local_impls_for_target(
                                file,
                                src_override,
                                &synth,
                                overlay,
                                loc_cache,
                            ) {
                                return Ok(local_impls);
                            }
                        }
                    }
                }
                if let Some(ref ident) = analysis.ident_at_cursor
                    && is_rust_primitive_name(ident)
                {
                    return Ok(self.find_impls_for_target_cancel_cache(
                        ident,
                        ImplFilter::ForType,
                        None,
                        limit,
                        overlay,
                        cancel,
                        loc_cache,
                    ));
                }
            }
            return Ok(Vec::new());
        };
        // Block-local ADT / trait / trait-method implementations inside function bodies
        // (`goto_adt_implementation_inside_block` / `goto_trait_implementation_inside_block`).
        let first_gid_check = GlobalDefId {
            crate_id: first.crate_id,
            local_def: first.local_def,
        };
        if (first.local_def >= u32::MAX - 16
            || self.resolver.def_info(first_gid_check, overlay).is_none())
            && matches!(
                first.kind.as_str(),
                "struct" | "enum" | "union" | "trait" | "fn" | "const" | "type"
            )
            && let Some(local_impls) = self.find_block_local_impls_for_target(
                file,
                src_override,
                first,
                overlay,
                loc_cache,
            )
        {
            return Ok(local_impls);
        }
        let first_gid = GlobalDefId {
            crate_id: first.crate_id,
            local_def: first.local_def,
        };
        let (query_name, filter, target_def) = match first.kind.as_str() {
            "trait" => (first.name.clone(), ImplFilter::ForTrait, Some(first_gid)),
            "struct" | "enum" | "union" => {
                let name = self
                    .resolver
                    .def_info(first_gid, overlay)
                    .map(|i| i.name)
                    .unwrap_or_else(|| first.name.clone());
                (name, ImplFilter::ForType, Some(first_gid))
            }
            "fn" | "const" | "type" => {
                // On a trait method/assoc item (declaration, `dyn Trait` call, concrete receiver
                // trait call, or overriding impl method), return the concrete OVERRIDING impl items
                // (empty for un-overridden default trait methods!).
                let item_kind = match first.kind.as_str() {
                    "fn" => DefKind::Fn,
                    "const" => DefKind::Const,
                    _ => DefKind::TypeAlias,
                };
                let trait_gid_opt = if let Some(info) = self.resolver.def_info(first_gid, overlay)
                    && let Some(pid) = info.parent_def
                    && let Some(pinfo) = self.resolver.def_info(pid, overlay)
                    && pinfo.kind == DefKind::Trait
                {
                    Some((pid, pinfo.name))
                } else if let Some(tr_item) = self
                    .resolver
                    .resolve_trait_item_for_impl_item(first_gid, overlay)
                    && let Some(ti) = self.resolver.def_info(tr_item, overlay)
                    && let Some(pid) = ti.parent_def
                    && let Some(pinfo) = self.resolver.def_info(pid, overlay)
                    && pinfo.kind == DefKind::Trait
                {
                    Some((pid, pinfo.name))
                } else {
                    None
                };
                if let Some((trait_gid, trait_name)) = trait_gid_opt {
                    let overrides = self.find_trait_item_override_defs(
                        trait_gid,
                        &trait_name,
                        &first.name,
                        item_kind,
                        limit,
                        overlay,
                        cancel,
                    );
                    let mut out = Vec::with_capacity(overrides.len());
                    for (oid, self_type) in overrides {
                        if let Some(rd) = self.format_resolved_def(oid, overlay, loc_cache) {
                            out.push(ImplInfo {
                                crate_name: rd.crate_name,
                                signature: rd.signature,
                                trait_name: Some(trait_name.clone()),
                                self_type,
                                is_inherent: false,
                                location: rd.location,
                            });
                        }
                    }
                    return Ok(out);
                }
                if first.kind == "type" {
                    let unwrapped = self
                        .resolver
                        .unwrap_type_alias_with_overlay(first_gid, 0, overlay);
                    let name = self
                        .resolver
                        .def_info(unwrapped, overlay)
                        .map(|i| i.name)
                        .unwrap_or_else(|| first.name.clone());
                    (name, ImplFilter::ForType, Some(unwrapped))
                } else {
                    return Ok(Vec::new());
                }
            }
            _ => return Ok(Vec::new()),
        };
        let mut results = self.find_impls_for_target_cancel_cache(
            &query_name,
            filter,
            target_def,
            limit,
            overlay,
            cancel,
            loc_cache,
        );
        // Also merge impls written via reachable `type Alias = Target;` aliases (`impl Bar {}` for `struct Foo`).
        if filter == ImplFilter::ForType
            && let Some(td) = target_def
            && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            let mut seen_locs: FxHashSet<(String, u32, String)> = results
                .iter()
                .map(|r| {
                    (
                        r.location.file.clone(),
                        r.location.byte_start,
                        r.signature.clone(),
                    )
                })
                .collect();
            let mut alias_names: Vec<(String, GlobalDefId)> = Vec::new();
            let world = self.world();
            // Fast path: narrow workspace crates & files using item-level identifier postings
            // for `query_name` (`fn_idx == u16::MAX`) instead of linearly scanning every shard!
            let use_postings_filter = world.header().num_ident_keys > 0;
            let mut posting_ws_crates: FxHashSet<u16> = FxHashSet::default();
            let mut posting_ws_paths: FxHashSet<&str> = FxHashSet::default();
            if use_postings_filter {
                let mut postings_buf: Vec<(u32, u16, u8)> = Vec::new();
                world.decode_ident_postings_u32(hash64_str(&query_name), &mut postings_buf);
                let ws_files = world.ws_files();
                for &(wf_idx, fn_idx, _) in &postings_buf {
                    if fn_idx != u16::MAX {
                        continue;
                    }
                    if let Some(wf) = ws_files.get(wf_idx as usize) {
                        posting_ws_crates.insert(wf.crate_id);
                        posting_ws_paths.insert(world.ws_file_path_u32(wf_idx));
                    }
                }
            }
            // Include live dirty-overlay `type Alias = Target;` declarations.
            if let Some(ov) = overlay {
                for of in ov.all_files() {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        break;
                    }
                    if of.crate_id != td.crate_id && !world.crate_reaches(td.crate_id, of.crate_id)
                    {
                        continue;
                    }
                    if !self.resolver.is_overlay_file_active(of, overlay) {
                        continue;
                    }
                    for od in &of.defs {
                        if od.kind != DefKind::TypeAlias
                            || !od.signature.contains(&query_name)
                            || !self.resolver.is_overlay_def_cfg_active(of, od)
                        {
                            continue;
                        }
                        let agid = of.global_def_id(od.idx);
                        if self
                            .resolver
                            .unwrap_type_alias_with_overlay(agid, 0, overlay)
                            == td
                            && !od.name.is_empty()
                            && od.name != query_name
                        {
                            alias_names.push((od.name.clone(), agid));
                        }
                    }
                }
            }
            for c in world.crates() {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                if c.crate_id != td.crate_id && !world.crate_reaches(td.crate_id, c.crate_id) {
                    continue;
                }
                if c.is_workspace == 0 && c.crate_id != td.crate_id {
                    continue;
                }
                if c.is_workspace != 0
                    && use_postings_filter
                    && !posting_ws_crates.contains(&c.crate_id)
                {
                    continue;
                }
                let Some(sh) = self.cache.get_shard(c.crate_id) else {
                    continue;
                };
                let vw = sh.view();
                for (di, rec) in vw.defs().iter().enumerate() {
                    if (di & 0xFF) == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        break;
                    }
                    if unpack_kind(rec.kind_flags) != DefKind::TypeAlias {
                        continue;
                    }
                    if overlay.is_some_and(|ov| ov.is_file_dirty(c.crate_id, rec.file_id)) {
                        continue;
                    }
                    if c.is_workspace != 0
                        && use_postings_filter
                        && !posting_ws_paths.contains(vw.file_path(rec.file_id))
                    {
                        continue;
                    }
                    let (_, sig) = vw.def_sig(rec);
                    if !sig.contains(&query_name) {
                        continue;
                    }
                    let agid = GlobalDefId {
                        crate_id: c.crate_id,
                        local_def: di as u32,
                    };
                    if self
                        .resolver
                        .unwrap_type_alias_with_overlay(agid, 0, overlay)
                        == td
                    {
                        let aname = vw.def_name(rec).to_owned();
                        if !aname.is_empty() && aname != query_name {
                            alias_names.push((aname, agid));
                        }
                    }
                }
            }
            let world = self.world();
            for (aname, agid) in alias_names {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                for imp in self.find_impls_for_target_cancel_cache(
                    &aname,
                    ImplFilter::ForType,
                    None,
                    limit,
                    overlay,
                    cancel,
                    loc_cache,
                ) {
                    // Guard against same-named types in unrelated workspace crates!
                    let in_scope = self
                        .locate_file(Path::new(&imp.location.file))
                        .ok()
                        .is_some_and(|(imp_cid, _, _)| {
                            imp_cid == agid.crate_id || world.crate_reaches(agid.crate_id, imp_cid)
                        });
                    if !in_scope {
                        continue;
                    }
                    if seen_locs.insert((
                        imp.location.file.clone(),
                        imp.location.byte_start,
                        imp.signature.clone(),
                    )) {
                        results.push(imp);
                    }
                }
            }
        }
        Ok(results)
    }

    /// Resolve goto-definition on lifetimes (`'a`) and loop/block labels (`'lbl:`).
    fn resolve_lifetime_or_label_goto(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        resolved_path: &Path,
    ) -> Option<ResolvedDef> {
        let tid = find_nav_token_at(tree, byte_offset)?;
        let tok = tree.tokens[tid as usize];
        if tok.kind != SyntaxKind::LIFETIME_IDENT {
            return None;
        }
        let name = tree.tok_text(src, tid);
        let ancs = tree.ancestors(tok.parent);
        let is_label_site = ancs.iter().take(3).any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::LABEL | SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR
            )
        });
        if is_label_site {
            for &anc in &ancs {
                let k = tree.nodes[anc as usize].kind;
                if matches!(k, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR) {
                    break;
                }
                if let Some(lbl) = tree.find_child(anc, SyntaxKind::LABEL)
                    && let Some(lt) = tree.find_child(lbl, SyntaxKind::LIFETIME)
                    && let Some(lt_tid) = node_child_tokens(tree, lt)
                        .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::LIFETIME_IDENT)
                    && tree.tok_text(src, lt_tid) == name
                {
                    let ltok = tree.tokens[lt_tid as usize];
                    return Some(self.format_span_def(
                        crate_id,
                        resolved_path,
                        src,
                        ltok.byte_start,
                        ltok.byte_end,
                        name.to_owned(),
                        "label",
                    ));
                }
            }
            return None;
        }

        // Lifetime param/use: find innermost enclosing `LIFETIME_PARAM` declaring `name`.
        for &anc in &ancs {
            let k = tree.nodes[anc as usize].kind;
            if matches!(
                k,
                SyntaxKind::FN
                    | SyntaxKind::IMPL
                    | SyntaxKind::STRUCT
                    | SyntaxKind::ENUM
                    | SyntaxKind::UNION
                    | SyntaxKind::TRAIT
                    | SyntaxKind::TYPE_ALIAS
                    | SyntaxKind::FOR_TYPE
                    | SyntaxKind::WHERE_PRED
            ) && let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST)
            {
                for gp in tree.child_nodes(gpl) {
                    if tree.nodes[gp as usize].kind == SyntaxKind::LIFETIME_PARAM
                        && let Some(lt) = tree.find_child(gp, SyntaxKind::LIFETIME)
                        && let Some(lt_tid) = node_child_tokens(tree, lt)
                            .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::LIFETIME_IDENT)
                        && tree.tok_text(src, lt_tid) == name
                    {
                        let ltok = tree.tokens[lt_tid as usize];
                        return Some(self.format_span_def(
                            crate_id,
                            resolved_path,
                            src,
                            ltok.byte_start,
                            ltok.byte_end,
                            name.to_owned(),
                            "lifetime",
                        ));
                    }
                }
            }
        }
        None
    }

    /// Resolve goto-definition on control-flow keywords (`return`, `break`, `continue`,
    /// `for`, `fn`, `match`, `=>`, `if`/`else`), matching rust-analyzer's control-flow targets.
    fn resolve_control_flow_keyword_goto(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        resolved_path: &Path,
    ) -> Option<ResolvedDef> {
        let tid = find_nav_token_at(tree, byte_offset)?;
        let tok = tree.tokens[tid as usize];
        let parent = tok.parent;
        if parent == u32::MAX {
            return None;
        }
        let pk = tree.nodes[parent as usize].kind;
        let ancs = tree.ancestors(parent);

        match tok.kind {
            SyntaxKind::MATCH_KW if pk == SyntaxKind::MATCH_EXPR => Some(self.format_span_def(
                crate_id,
                resolved_path,
                src,
                tok.byte_start,
                tok.byte_end,
                "match".to_owned(),
                "keyword",
            )),
            SyntaxKind::FAT_ARROW if pk == SyntaxKind::MATCH_ARM => Some(self.format_span_def(
                crate_id,
                resolved_path,
                src,
                tok.byte_start,
                tok.byte_end,
                "=>".to_owned(),
                "keyword",
            )),
            SyntaxKind::FOR_KW if pk == SyntaxKind::FOR_EXPR => Some(self.format_span_def(
                crate_id,
                resolved_path,
                src,
                tok.byte_start,
                tok.byte_end,
                "for".to_owned(),
                "keyword",
            )),
            SyntaxKind::FN_KW if pk == SyntaxKind::FN => Some(self.format_span_def(
                crate_id,
                resolved_path,
                src,
                tok.byte_start,
                tok.byte_end,
                "fn".to_owned(),
                "keyword",
            )),
            SyntaxKind::IF_KW | SyntaxKind::ELSE_KW if pk == SyntaxKind::IF_EXPR => {
                // Walk up chained `if ... else if ... else` to the outermost `IF_EXPR` root.
                let mut root_if = parent;
                loop {
                    let p = tree.nodes[root_if as usize].parent;
                    if p != u32::MAX && tree.nodes[p as usize].kind == SyntaxKind::IF_EXPR {
                        root_if = p;
                    } else {
                        break;
                    }
                }
                let if_tid = node_child_tokens(tree, root_if)
                    .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::IF_KW)?;
                let itok = tree.tokens[if_tid as usize];
                Some(self.format_span_def(
                    crate_id,
                    resolved_path,
                    src,
                    itok.byte_start,
                    itok.byte_end,
                    "if".to_owned(),
                    "keyword",
                ))
            }
            SyntaxKind::RETURN_KW if pk == SyntaxKind::RETURN_EXPR => {
                for &anc in &ancs {
                    let ak = tree.nodes[anc as usize].kind;
                    match ak {
                        SyntaxKind::CLOSURE_EXPR => {
                            // Jump to opening `|` of the closure's `PARAM_LIST`.
                            let pl = tree.find_child(anc, SyntaxKind::PARAM_LIST).unwrap_or(anc);
                            let p_tid = node_child_tokens(tree, pl).find(|&t| {
                                matches!(
                                    tree.tokens[t as usize].kind,
                                    SyntaxKind::PIPE | SyntaxKind::PIPE2
                                )
                            })?;
                            let ptok = tree.tokens[p_tid as usize];
                            return Some(self.format_span_def(
                                crate_id,
                                resolved_path,
                                src,
                                ptok.byte_start,
                                ptok.byte_start + 1,
                                "|".to_owned(),
                                "keyword",
                            ));
                        }
                        SyntaxKind::BLOCK_EXPR => {
                            if let Some(a_tid) = node_child_tokens(tree, anc)
                                .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::ASYNC_KW)
                            {
                                let atok = tree.tokens[a_tid as usize];
                                return Some(self.format_span_def(
                                    crate_id,
                                    resolved_path,
                                    src,
                                    atok.byte_start,
                                    atok.byte_end,
                                    "async".to_owned(),
                                    "keyword",
                                ));
                            }
                        }
                        SyntaxKind::FN => {
                            let f_tid = node_child_tokens(tree, anc)
                                .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::FN_KW)?;
                            let ftok = tree.tokens[f_tid as usize];
                            return Some(self.format_span_def(
                                crate_id,
                                resolved_path,
                                src,
                                ftok.byte_start,
                                ftok.byte_end,
                                "fn".to_owned(),
                                "keyword",
                            ));
                        }
                        _ => {}
                    }
                }
                None
            }
            SyntaxKind::BREAK_KW | SyntaxKind::CONTINUE_KW
                if matches!(pk, SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR) =>
            {
                let target_label: Option<&str> = tree
                    .find_child(parent, SyntaxKind::LIFETIME)
                    .and_then(|lt| {
                        node_child_tokens(tree, lt)
                            .find(|&t| tree.tokens[t as usize].kind == SyntaxKind::LIFETIME_IDENT)
                    })
                    .map(|t| tree.tok_text(src, t));
                for &anc in &ancs {
                    let ak = tree.nodes[anc as usize].kind;
                    if matches!(ak, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR) {
                        break;
                    }
                    if let Some(want_lbl) = target_label {
                        if let Some(lbl_nid) = tree.find_child(anc, SyntaxKind::LABEL)
                            && let Some(lt) = tree.find_child(lbl_nid, SyntaxKind::LIFETIME)
                            && let Some(lt_tid) = node_child_tokens(tree, lt).find(|&t| {
                                tree.tokens[t as usize].kind == SyntaxKind::LIFETIME_IDENT
                            })
                            && tree.tok_text(src, lt_tid) == want_lbl
                        {
                            if matches!(
                                ak,
                                SyntaxKind::LOOP_EXPR
                                    | SyntaxKind::FOR_EXPR
                                    | SyntaxKind::WHILE_EXPR
                            ) {
                                let kw_tid = node_child_tokens(tree, anc).find(|&t| {
                                    matches!(
                                        tree.tokens[t as usize].kind,
                                        SyntaxKind::LOOP_KW
                                            | SyntaxKind::FOR_KW
                                            | SyntaxKind::WHILE_KW
                                    )
                                })?;
                                let ktok = tree.tokens[kw_tid as usize];
                                return Some(self.format_span_def(
                                    crate_id,
                                    resolved_path,
                                    src,
                                    ktok.byte_start,
                                    ktok.byte_end,
                                    tree.tok_text(src, kw_tid).to_owned(),
                                    "keyword",
                                ));
                            }
                            let lnd = &tree.nodes[lbl_nid as usize];
                            return Some(self.format_span_def(
                                crate_id,
                                resolved_path,
                                src,
                                lnd.byte_start,
                                lnd.byte_end,
                                want_lbl.to_owned(),
                                "label",
                            ));
                        }
                    } else if matches!(
                        ak,
                        SyntaxKind::LOOP_EXPR | SyntaxKind::FOR_EXPR | SyntaxKind::WHILE_EXPR
                    ) {
                        let kw_tid = node_child_tokens(tree, anc).find(|&t| {
                            matches!(
                                tree.tokens[t as usize].kind,
                                SyntaxKind::LOOP_KW | SyntaxKind::FOR_KW | SyntaxKind::WHILE_KW
                            )
                        })?;
                        let ktok = tree.tokens[kw_tid as usize];
                        return Some(self.format_span_def(
                            crate_id,
                            resolved_path,
                            src,
                            ktok.byte_start,
                            ktok.byte_end,
                            tree.tok_text(src, kw_tid).to_owned(),
                            "keyword",
                        ));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Resolve goto-definition on `include!("...")`, `include_str!("...")`, `include_bytes!("...")`
    /// (including `concat!(...)` eager arguments and `#[doc = include_str!("...")]`) to the target file.
    fn resolve_include_macro_goto(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        resolved_path: &Path,
    ) -> Option<ResolvedDef> {
        let tid = tree.find_token_at(byte_offset)?;
        let tok = tree.tokens[tid as usize];
        if tok.kind != SyntaxKind::STRING {
            return None;
        }
        let ancs = tree.ancestors(tok.parent);
        // Look for an enclosing `MACRO_CALL` (`include!`, `include_str!`, `include_bytes!`)
        // OR `#[doc = include_str!("...")]` inside an `ATTR` token tree.
        let mut inc_args_text: Option<&str> = None;
        for &anc in &ancs {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::MACRO_CALL
                && let Some(path_nid) = tree.find_child(anc, SyntaxKind::PATH)
            {
                let (segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
                if let Some(mac_name) = segs.last().map(String::as_str)
                    && matches!(mac_name, "include" | "include_str" | "include_bytes")
                {
                    // If unqualified `include!` is shadowed by a user-defined `macro_rules! include`
                    // in this file (`goto_shadow_include`), do NOT treat it as the builtin macro
                    // (ignoring `#[rustc_builtin_macro]` stubs injected by minicore/RA fixtures!).
                    if !is_global && segs.len() == 1 {
                        let shadowed = tree.nodes.iter().enumerate().any(|(nid, nd)| {
                            matches!(nd.kind, SyntaxKind::MACRO_RULES | SyntaxKind::MACRO_DEF)
                                && !tree.child_nodes(nid as u32).any(|c| {
                                    tree.nodes[c as usize].kind == SyntaxKind::ATTR
                                        && tree.node_text(src, c).contains("rustc_builtin_macro")
                                })
                                && tree
                                    .find_child(nid as u32, SyntaxKind::NAME)
                                    .and_then(|nn| tree.first_ident_tok(nn))
                                    .is_some_and(|t| {
                                        crate::sig::strip_raw_ident(tree.tok_text(src, t))
                                            == mac_name
                                    })
                        });
                        if shadowed {
                            return None;
                        }
                    }
                    if let Some(tt) = tree.find_child(anc, SyntaxKind::TOKEN_TREE) {
                        let tt_txt = tree.node_text(src, tt).trim();
                        if tt_txt.len() >= 2 {
                            inc_args_text = Some(&tt_txt[1..tt_txt.len() - 1]);
                        }
                    }
                    break;
                }
            }
            if ak == SyntaxKind::ATTR {
                let attr_txt = tree.node_text(src, anc);
                for kw in ["include_str!", "include_bytes!", "include!"] {
                    if let Some(pos) = attr_txt.find(kw) {
                        let rest = attr_txt[pos + kw.len()..].trim_start();
                        if let Some(inner) = rest.strip_prefix('(')
                            && let Some(close) = inner.rfind(')')
                        {
                            inc_args_text = Some(&inner[..close]);
                            break;
                        }
                    }
                }
                if inc_args_text.is_some() {
                    break;
                }
            }
        }
        let args = inc_args_text?.trim();
        let target_path = resolve_include_arg_path(args, resolved_path)?;
        if !target_path.is_file() {
            return None;
        }
        let fname = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_owned();
        let target_len = fs::metadata(&target_path).map_or(0, |m| m.len() as u32);
        Some(ResolvedDef {
            crate_name: self.world.crate_name(crate_id).to_owned(),
            crate_id,
            local_def: u32::MAX - 2,
            name: fname.clone(),
            kind: "file".to_owned(),
            visibility: "pub".to_owned(),
            signature: fname,
            module_path: "crate".to_owned(),
            location: Location {
                file: target_path.to_string_lossy().into_owned(),
                line: 1,
                col: 1,
                end_line: 1,
                end_col: 1,
                byte_start: 0,
                byte_len: target_len,
            },
        })
    }

    /// Resolve goto-definition on field/variant chains inside `offset_of!(Type, field)` /
    /// `core::mem::offset_of!(Bar, 0.Abc.0.field)`.
    fn resolve_nested_fn_or_tls_at_cursor(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        adjust_name_span: bool,
    ) -> Option<Vec<ResolvedDef>> {
        let adjust_nested = |mut nested: ResolvedDef| -> ResolvedDef {
            if adjust_name_span {
                let span_start = nested.location.byte_start;
                let span_end = span_start.saturating_add(nested.location.byte_len);
                if let Some((ns, nl)) =
                    find_def_name_span(pos.src, span_start, span_end, DefKind::Fn, &nested.name)
                {
                    let idx = LineIndex::new(pos.src);
                    let (ln, cl) = idx.line_col(ns);
                    let (eln, ecl) = idx.line_col(ns.saturating_add(nl));
                    nested.location.line = ln;
                    nested.location.col = cl;
                    nested.location.end_line = eln;
                    nested.location.end_col = ecl;
                    nested.location.byte_start = ns;
                    nested.location.byte_len = nl;
                }
            }
            nested
        };
        match crate::refs::lookup_nested_fn_at_cursor(
            tree,
            pos.src,
            pos.byte_offset,
            pos.crate_id,
            self.world.crate_name(pos.crate_id),
            pos.resolved_path,
        ) {
            crate::refs::NestedFnLookup::Unique(nested) => Some(vec![adjust_nested(nested)]),
            crate::refs::NestedFnLookup::Ambiguous(cands) => {
                Some(cands.into_iter().map(adjust_nested).collect())
            }
            crate::refs::NestedFnLookup::NotFound => {
                crate::refs::collect_nested_macro_local_static_occurrences(
                    tree,
                    pos.src,
                    pos.byte_offset,
                    pos.crate_id,
                    self.world.crate_name(pos.crate_id),
                    pos.resolved_path,
                )
                .map(|(tls_def, _, _)| vec![tls_def])
            }
        }
    }

    fn resolve_offset_of_goto(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<Vec<ResolvedDef>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let tid = tree.find_token_at(byte_offset)?;
        let tok = tree.tokens[tid as usize];
        if !crate::syntax_tree::is_ident_like(tok.kind) && tok.kind != SyntaxKind::INT_NUMBER {
            return None;
        }
        let mac_nid = tree
            .ancestors(tok.parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
        let path_nid = tree.find_child(mac_nid, SyntaxKind::PATH)?;
        let (msegs, _) = crate::cursor::extract_path_segments(tree, src, path_nid);
        if msegs.last().map(String::as_str) != Some("offset_of") {
            return None;
        }
        let tt = tree.find_child(mac_nid, SyntaxKind::TOKEN_TREE)?;
        let tt_nd = &tree.nodes[tt as usize];
        if tt_nd.byte_end <= tt_nd.byte_start + 2 {
            return None;
        }
        let inner = src.get((tt_nd.byte_start + 1) as usize..(tt_nd.byte_end - 1) as usize)?;
        let comma = inner.find(',')?;
        let comma_abs = tt_nd.byte_start + 1 + comma as u32;
        if tok.byte_start <= comma_abs {
            return None;
        }
        let ty_str = inner[..comma].trim();
        let is_global = ty_str.starts_with("::");
        let ty_clean = ty_str
            .trim_start_matches("::")
            .split('<')
            .next()
            .unwrap_or("")
            .trim();
        let ty_segs: Vec<&str> = ty_clean.split("::").filter(|s| !s.is_empty()).collect();
        if ty_segs.is_empty() {
            return None;
        }
        // Extract dot-separated field/variant chain from `,` up through the cursor token!
        let chain_slice = src.get((comma_abs + 1) as usize..tok.byte_end as usize)?;
        let chain_parts: Vec<&str> = chain_slice
            .split('.')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if chain_parts.is_empty() {
            return None;
        }
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;
        let mut cur_defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &ty_segs,
            is_global,
            0,
            overlay,
        );
        let resolve_ty_str = |raw_ty: &str| -> Vec<GlobalDefId> {
            let trimmed = raw_ty.trim().trim_end_matches(',').trim();
            let parsed = crate::sig::parse_type_expr(trimmed);
            let Some(te) = parsed else {
                return Vec::new();
            };
            let peeled = te.peel_smart_ptr();
            if peeled.path.is_empty() {
                return Vec::new();
            }
            let psegs: Vec<&str> = peeled.path.iter().map(String::as_str).collect();
            self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &psegs,
                peeled.is_global,
                0,
                overlay,
            )
        };
        let mut final_targets: Vec<GlobalDefId> = Vec::new();
        for (step_idx, part) in chain_parts.iter().enumerate() {
            let is_last = step_idx + 1 == chain_parts.len();
            let mut next_defs: Vec<GlobalDefId> = Vec::new();
            for &cd in &cur_defs {
                if let Ok(tup_idx) = part.parse::<usize>() {
                    if let Some(di) = self.resolver.def_info(cd, overlay)
                        && let Some(open_p) = di.signature.find('(')
                        && let Some(close_p) =
                            find_matching_delim(&di.signature, open_p, b'(', b')')
                        && let Some(fty) =
                            split_top_level_csv(&di.signature[open_p + 1..close_p]).get(tup_idx)
                    {
                        let fty_clean = strip_vis_prefix(fty.trim());
                        for nd in resolve_ty_str(fty_clean) {
                            if !next_defs.contains(&nd) {
                                next_defs.push(nd);
                            }
                        }
                    }
                } else {
                    for fd in self
                        .resolver
                        .find_direct_child_by_name(cd, part, false, overlay)
                    {
                        let fk = self.resolver.def_kind(fd, overlay);
                        if matches!(fk, Some(DefKind::Field | DefKind::Variant)) {
                            if is_last {
                                if !final_targets.contains(&fd) {
                                    final_targets.push(fd);
                                }
                            } else if fk == Some(DefKind::Variant) {
                                if !next_defs.contains(&fd) {
                                    next_defs.push(fd);
                                }
                            } else if let Some(fi) = self.resolver.def_info(fd, overlay)
                                && let Some((_, rhs)) = fi.signature.split_once(':')
                            {
                                for nd in resolve_ty_str(rhs) {
                                    if !next_defs.contains(&nd) {
                                        next_defs.push(nd);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cur_defs = next_defs;
        }
        let mut out = Vec::with_capacity(final_targets.len());
        for fd in final_targets {
            if let Some(rd) = self.format_resolved_def_for_goto(fd, overlay, loc_cache) {
                out.push(rd);
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// Resolve `#[proc_macro_derive(Name)]` (`is_derive == true`) or `#[proc_macro]` (`is_derive == false`)
    /// `pub fn` definitions in the defining proc-macro crate's `lib.rs`.
    fn resolve_proc_macro_defs(
        &self,
        scope: NavScopeCtx<'_>,
        segs: &[&str],
        is_global: bool,
        fn_uses: &[crate::module_tree::ParsedImport],
        is_derive: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<ResolvedDef> {
        let targets = self.resolver.trace_proc_macro_derive_targets(
            crate::resolver::ResolveScope {
                crate_id: scope.crate_id,
                mod_id: scope.from_mod,
                inline_mod_path: scope.inline_path,
                enclosing_item: None,
                overlay: scope.overlay,
            },
            (segs, is_global),
            fn_uses,
        );
        let mut out: Vec<ResolvedDef> = Vec::new();
        let mut seen_defs: FxHashSet<GlobalDefId> = FxHashSet::default();
        for (target_cid, mac_name) in targets {
            let Some(crate_entry) = self.world.crates().get(target_cid as usize) else {
                continue;
            };
            let Some(shard) = self.cache.get_shard(target_cid) else {
                continue;
            };
            let view = shard.view();
            let root_fid = crate_entry.root_file_idx;
            let root_path = view.file_path(root_fid).to_owned();
            if root_path.is_empty() {
                continue;
            }
            let Some((root_src_arc, _)) = loc_cache.get_or_load(&root_path) else {
                continue;
            };
            let root_src = Arc::clone(root_src_arc);
            let target_fn_name = if is_derive {
                let Some(fn_name) = find_proc_macro_derive_fn_name(&root_src, &mac_name) else {
                    continue;
                };
                fn_name
            } else {
                if !has_proc_macro_fn_attr(&root_src, &mac_name) {
                    continue;
                }
                crate::sig::strip_raw_ident(&mac_name).to_owned()
            };
            for (def_idx, rec) in view.defs().iter().enumerate() {
                if rec.file_id != root_fid || unpack_kind(rec.kind_flags) != DefKind::Fn {
                    continue;
                }
                if crate::sig::strip_raw_ident(view.def_name(rec)) == target_fn_name {
                    let gid = GlobalDefId {
                        crate_id: target_cid,
                        local_def: def_idx as u32,
                    };
                    if seen_defs.insert(gid)
                        && let Some(rd) =
                            self.format_resolved_def_for_goto(gid, scope.overlay, loc_cache)
                    {
                        out.push(rd);
                    }
                    if is_derive {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Bounded recursive type-definition collector (max depth 3, max 8 concrete types) so
    /// compound types like `(Point, u8)` return `[Point]` and `Option<Range>` returns `[Option, Range]`
    /// while preserving outer-first ordering.
    fn collect_type_defs_from_expr(
        &self,
        scope: NavScopeCtx<'_>,
        ty: &TypeExpr,
        depth: u8,
        seen: &mut FxHashSet<GlobalDefId>,
        out: &mut Vec<GlobalDefId>,
    ) {
        const MAX_DEPTH: u8 = 3;
        const MAX_TYPES: usize = 8;
        if depth > MAX_DEPTH || out.len() >= MAX_TYPES || ty.is_closure() || ty.is_fn_ptr() {
            return;
        }
        let mut unref = ty.clone();
        unref.is_ref = false;
        unref.is_mut_ref = false;

        if !unref.is_tuple() && !unref.is_slice() {
            for did in self.resolver.resolve_type_expr_with_overlay(
                scope.crate_id,
                scope.from_mod,
                scope.inline_path,
                scope.enclosing_item,
                &unref,
                0,
                scope.overlay,
            ) {
                let concrete = self
                    .resolver
                    .unwrap_type_alias_with_overlay(did, 0, scope.overlay);
                if seen.insert(concrete) {
                    out.push(concrete);
                    if out.len() >= MAX_TYPES {
                        return;
                    }
                }
            }
        }

        if depth < MAX_DEPTH {
            for arg in &unref.args {
                self.collect_type_defs_from_expr(scope, arg, depth + 1, seen, out);
                if out.len() >= MAX_TYPES {
                    return;
                }
            }
            for (_, bty) in &unref.assoc_bindings {
                self.collect_type_defs_from_expr(scope, bty, depth + 1, seen, out);
                if out.len() >= MAX_TYPES {
                    return;
                }
            }
        }
    }

    /// Resolve the underlying concrete type definition(s) of a non-local item (`const`/`static`/
    /// `field`/`variant`/`type` alias/ADT/trait) for `textDocument/typeDefinition`.
    fn collect_item_value_type_defs(
        &self,
        def_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        seen: &mut FxHashSet<GlobalDefId>,
        out: &mut Vec<GlobalDefId>,
    ) {
        let Some(info) = self.resolver.def_info(def_id, overlay) else {
            return;
        };
        match info.kind {
            DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Trait => {
                if seen.insert(def_id) {
                    out.push(def_id);
                }
            }
            DefKind::TypeAlias => {
                let concrete = self
                    .resolver
                    .unwrap_type_alias_with_overlay(def_id, 0, overlay);
                if concrete != def_id {
                    self.collect_item_value_type_defs(concrete, overlay, seen, out);
                } else if seen.insert(def_id) {
                    out.push(def_id);
                }
            }
            DefKind::Const | DefKind::Static | DefKind::Field => {
                if let Some(ty) = parse_field_type(&info.signature) {
                    let peeled = ty.peel_smart_ptr();
                    self.collect_type_defs_from_expr(
                        NavScopeCtx {
                            crate_id: def_id.crate_id,
                            from_mod: info.owner_mod,
                            inline_path: &[],
                            enclosing_item: None,
                            overlay,
                        },
                        peeled,
                        0,
                        seen,
                        out,
                    );
                }
            }
            DefKind::Variant => {
                if let Some(parent) = info.parent_def {
                    self.collect_item_value_type_defs(parent, overlay, seen, out);
                }
            }
            _ => {}
        }
    }

    /// Resolve a rustdoc intra-doc link (`[Point]`, `[Self::One]`, `[Self::do_something]`,
    /// `#[doc = "..."]`, `#![doc = "..."]`), expanding `Self::...` against the documented item.
    pub(super) fn resolve_doc_link_defs(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        doc_segs: &[String],
        is_global: bool,
    ) -> Vec<GlobalDefId> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        if doc_segs.is_empty() {
            return Vec::new();
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        else {
            return Vec::new();
        };

        // Expand `Self::...` against the item attached to this outer/inner doc comment.
        if !is_global
            && doc_segs[0] == "Self"
            && let Some(self_name) = find_documented_item_name(tree, src, byte_offset)
        {
            let mut expanded: Vec<&str> = Vec::with_capacity(doc_segs.len());
            expanded.push(self_name.as_str());
            for s in &doc_segs[1..] {
                expanded.push(s.as_str());
            }
            let hits = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &expanded,
                false,
                0,
                overlay,
            );
            if !hits.is_empty() {
                return hits;
            }
        }

        let seg_refs: Vec<&str> = doc_segs.iter().map(String::as_str).collect();
        let hits = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &seg_refs,
            is_global,
            0,
            overlay,
        );
        if !hits.is_empty() {
            return hits;
        }
        // Fallback for `///` on a nested module or inside an inner doc attr `#![doc = "..."]`
        // where `inline_path` may need one parent adjustment.
        if !is_global && !inline_path.is_empty() && seg_refs[0] == "super" {
            let parent_inline = &inline_path[..inline_path.len() - 1];
            let hits = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                parent_inline,
                enclosing_item,
                &seg_refs[1..],
                false,
                0,
                overlay,
            );
            if !hits.is_empty() {
                return hits;
            }
        }
        Vec::new()
    }

    /// Find `mod prim_<name>` (e.g. `mod prim_str`, `mod prim_fn`) in reachable std/core crates.
    pub(super) fn find_primitive_doc_module(
        &self,
        crate_id: u16,
        prim_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<GlobalDefId> {
        let mod_name = format!("prim_{prim_name}");
        let world = self.world();
        for (cid, ldef, kind) in world.lookup_exact_symbol(&mod_name) {
            if kind != DefKind::Module {
                continue;
            }
            if cid != crate_id && !world.crate_reaches(cid, crate_id) {
                continue;
            }
            let cname = world.crate_name(cid);
            if cid == crate_id
                || matches!(cname, "std" | "libstd" | "core" | "libcore" | "minicore")
            {
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if self.resolver.def_kind(gid, overlay) == Some(DefKind::Module) {
                    return Some(gid);
                }
            }
        }
        None
    }
}

/// Find the Rust identifier of the item documented by an outer or inner doc comment at `byte_offset`
/// (supports `enum`, `trait`, `struct`, `union`, `impl`).
fn find_documented_item_name(tree: &SyntaxTree, src: &str, byte_offset: u32) -> Option<String> {
    // 1. Check if `byte_offset` is already inside an enclosing item (inner doc `//!` / `#![doc]`).
    if let Some(tid) = tree.find_token_at(byte_offset) {
        for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
            let k = tree.nodes[anc as usize].kind;
            if matches!(
                k,
                SyntaxKind::ENUM | SyntaxKind::TRAIT | SyntaxKind::STRUCT | SyntaxKind::UNION
            ) && let Some(nn) = tree.find_child(anc, SyntaxKind::NAME)
            {
                let nm = crate::sig::strip_raw_ident(tree.node_text(src, nn).trim());
                if !nm.is_empty() {
                    return Some(nm.to_owned());
                }
            } else if k == SyntaxKind::IMPL {
                let hdr =
                    parse_impl_header(tree.node_text(src, anc).split('{').next().unwrap_or(""));
                if !hdr.self_type_head.is_empty() {
                    return Some(hdr.self_type_head);
                }
            }
        }
    }
    // 2. Otherwise find the first item starting at or immediately after `byte_offset`.
    let mut best: Option<(u32, String)> = None;
    for (nid, nd) in tree.nodes.iter().enumerate() {
        if nd.byte_start < byte_offset {
            continue;
        }
        let name_opt = match nd.kind {
            SyntaxKind::ENUM | SyntaxKind::TRAIT | SyntaxKind::STRUCT | SyntaxKind::UNION => tree
                .find_child(nid as u32, SyntaxKind::NAME)
                .map(|nn| crate::sig::strip_raw_ident(tree.node_text(src, nn).trim()).to_owned()),
            SyntaxKind::IMPL => {
                let hdr = parse_impl_header(
                    tree.node_text(src, nid as u32)
                        .split('{')
                        .next()
                        .unwrap_or(""),
                );
                (!hdr.self_type_head.is_empty()).then_some(hdr.self_type_head)
            }
            _ => None,
        };
        if let Some(nm) = name_opt
            && !nm.is_empty()
        {
            match &best {
                Some((prev_s, _)) if *prev_s <= nd.byte_start => {}
                _ => best = Some((nd.byte_start, nm)),
            }
        }
    }
    best.map(|(_, nm)| nm)
}

/// Check if `src` (a proc-macro crate root) annotates `fn <mac_name>` with `#[proc_macro]`
/// or `#[proc_macro_attribute]`.
fn has_proc_macro_fn_attr(src: &str, mac_name: &str) -> bool {
    let target = crate::sig::strip_raw_ident(mac_name);
    if target.is_empty() || !src.contains("proc_macro") {
        return false;
    }
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
    }
    let n = toks.len();
    for i in 0..n {
        if toks[i].0 == SyntaxKind::IDENT {
            let txt = &src[toks[i].1..toks[i].2];
            if matches!(txt, "proc_macro" | "proc_macro_attribute") {
                let limit = (i + 32).min(n);
                for j in (i + 1)..limit {
                    if toks[j].0 == SyntaxKind::FN_KW
                        && j + 1 < n
                        && toks[j + 1].0 == SyntaxKind::IDENT
                    {
                        let fname = crate::sig::strip_raw_ident(&src[toks[j + 1].1..toks[j + 1].2]);
                        if fname == target {
                            return true;
                        }
                        break;
                    }
                }
            }
        }
    }
    false
}

/// Scan a proc-macro crate root source file for `#[proc_macro_derive(DeriveName, ...)]`
/// and return the Rust identifier of the immediately following `pub fn <name>`.
fn find_proc_macro_derive_fn_name(src: &str, derive_name: &str) -> Option<String> {
    let target = crate::sig::strip_raw_ident(derive_name);
    if target.is_empty() || (!src.contains("proc_macro_derive") && !src.contains("decl_derive")) {
        return None;
    }
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let mut non_trivia: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        non_trivia.push((k, r.start, r.end));
    }
    let n = non_trivia.len();
    let mut i = 0usize;
    while i < n {
        if non_trivia[i].0 == SyntaxKind::IDENT {
            let (_, s, e) = non_trivia[i];
            if &src[s..e] == "decl_derive"
                && non_trivia.get(i + 1).map(|t| t.0) == Some(SyntaxKind::BANG)
                && matches!(
                    non_trivia.get(i + 2).map(|t| t.0),
                    Some(SyntaxKind::L_PAREN | SyntaxKind::L_CURLY)
                )
                && non_trivia.get(i + 3).map(|t| t.0) == Some(SyntaxKind::L_BRACK)
                && non_trivia.get(i + 4).map(|t| t.0) == Some(SyntaxKind::IDENT)
            {
                let (_, ds, de) = non_trivia[i + 4];
                if crate::sig::strip_raw_ident(&src[ds..de]) == target {
                    return Some(target.to_owned());
                }
            }
            if &src[s..e] == "proc_macro_derive"
                && non_trivia.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_PAREN)
                && non_trivia.get(i + 2).map(|t| t.0) == Some(SyntaxKind::IDENT)
            {
                let (_, ds, de) = non_trivia[i + 2];
                if crate::sig::strip_raw_ident(&src[ds..de]) == target {
                    // Advance to the next `fn <ident>` at top-level after this attribute.
                    let mut j = i + 3;
                    let mut paren = 1i32;
                    let mut brack = 1i32;
                    while j < n && (paren > 0 || brack > 0) {
                        match non_trivia[j].0 {
                            SyntaxKind::L_PAREN => paren += 1,
                            SyntaxKind::R_PAREN => paren = (paren - 1).max(0),
                            SyntaxKind::L_BRACK => brack += 1,
                            SyntaxKind::R_BRACK => brack = (brack - 1).max(0),
                            _ => {}
                        }
                        j += 1;
                    }
                    // Skip any additional `#[...]` attributes before `pub fn <name>`.
                    let mut scan = j;
                    let limit = (scan + 64).min(n);
                    while scan < limit {
                        match non_trivia[scan].0 {
                            SyntaxKind::POUND
                                if non_trivia.get(scan + 1).map(|t| t.0)
                                    == Some(SyntaxKind::L_BRACK) =>
                            {
                                let mut bd = 1i32;
                                scan += 2;
                                while scan < n && bd > 0 {
                                    match non_trivia[scan].0 {
                                        SyntaxKind::L_BRACK => bd += 1,
                                        SyntaxKind::R_BRACK => bd -= 1,
                                        _ => {}
                                    }
                                    scan += 1;
                                }
                                continue;
                            }
                            SyntaxKind::FN_KW => {
                                if let Some(&(SyntaxKind::IDENT, fs, fe)) = non_trivia.get(scan + 1)
                                {
                                    return Some(
                                        crate::sig::strip_raw_ident(&src[fs..fe]).to_owned(),
                                    );
                                }
                                break;
                            }
                            SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON => break,
                            _ => scan += 1,
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

pub(super) fn resolve_include_arg_path(args: &str, current_file: &Path) -> Option<PathBuf> {
    let trimmed = args.trim();
    let rel = if let Some(inner) = trimmed
        .strip_prefix("concat!")
        .map(str::trim_start)
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
    {
        let mut combined = String::new();
        for part in split_top_level_csv(inner) {
            let p = part.trim();
            let lit = p.strip_prefix('"').and_then(|s| s.strip_suffix('"'))?;
            combined.push_str(lit);
        }
        combined
    } else {
        let lit = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))?;
        lit.to_owned()
    };
    if rel.is_empty() {
        return None;
    }
    let p = Path::new(&rel);
    if p.is_absolute() {
        Some(p.to_path_buf())
    } else {
        current_file.parent().map(|dir| dir.join(p))
    }
}

/// Walk upward from `start_nid` to find the innermost enclosing `SyntaxKind::IMPL`, returning
/// `None` if a `SyntaxKind::TRAIT` is encountered first (inside a `trait`, `Self` refers to the trait).
pub(crate) fn find_enclosing_impl_before_trait(tree: &SyntaxTree, start_nid: u32) -> Option<u32> {
    let mut cur = start_nid;
    while cur != u32::MAX {
        match tree.nodes[cur as usize].kind {
            SyntaxKind::IMPL => return Some(cur),
            SyntaxKind::TRAIT => return None,
            _ => cur = tree.nodes[cur as usize].parent,
        }
    }
    None
}

/// Extract the focus span `(byte_start, byte_len)` of an `IMPL` block's `SelfTy`
/// (e.g. `Foo` in `impl Foo`, `impl<T> Foo<T>`, or `impl Trait for Foo`).
pub(crate) fn impl_self_ty_focus_span(tree: &SyntaxTree, impl_nid: u32) -> Option<(u32, u32)> {
    let impl_node = &tree.nodes[impl_nid as usize];
    if impl_node.kind != SyntaxKind::IMPL {
        return None;
    }
    let has_for = impl_node.children.iter().any(
        |&ch| matches!(ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::FOR_KW),
    );
    let mut seen_for = !has_for;
    let mut self_ty_nid = None;
    for &ch in &impl_node.children {
        match ch {
            Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::FOR_KW => {
                seen_for = true;
            }
            Child::Node(nid) => {
                let k = tree.nodes[nid as usize].kind;
                if matches!(k, SyntaxKind::WHERE_CLAUSE | SyntaxKind::ASSOC_ITEM_LIST) {
                    break;
                }
                if seen_for
                    && !matches!(
                        k,
                        SyntaxKind::ATTR | SyntaxKind::GENERIC_PARAM_LIST | SyntaxKind::VISIBILITY
                    )
                {
                    self_ty_nid = Some(nid);
                    break;
                }
            }
            _ => {}
        }
    }
    let ty_nid = self_ty_nid?;
    // For `PATH_TYPE` (`Foo`, `Foo<T>`, `mod_a::Foo<T>`), narrow to the final `NAME_REF` ident token.
    if tree.nodes[ty_nid as usize].kind == SyntaxKind::PATH_TYPE
        && let Some(path_nid) = tree.find_child(ty_nid, SyntaxKind::PATH)
    {
        let mut last_name_ref = None;
        let mut stack = vec![path_nid];
        while let Some(n) = stack.pop() {
            if tree.nodes[n as usize].kind == SyntaxKind::NAME_REF {
                last_name_ref = Some(n);
            } else if matches!(
                tree.nodes[n as usize].kind,
                SyntaxKind::PATH | SyntaxKind::PATH_SEGMENT
            ) {
                let kids: Vec<u32> = tree.child_nodes(n).collect();
                for ch in kids.into_iter().rev() {
                    stack.push(ch);
                }
            }
        }
        if let Some(nr) = last_name_ref
            && let Some(tid) = tree.first_ident_tok(nr)
        {
            let tok = tree.tokens[tid as usize];
            return Some((tok.byte_start, tok.byte_end.saturating_sub(tok.byte_start)));
        }
    }
    let n = &tree.nodes[ty_nid as usize];
    if n.byte_start != u32::MAX && n.byte_end > n.byte_start {
        Some((n.byte_start, n.byte_end - n.byte_start))
    } else {
        None
    }
}

impl NavEngine {
    /// For a macro-generated definition whose name does NOT appear in the macro call's arguments
    /// (e.g. `define_fn!()` generating `fn foo() {}`, or `m!()` generating `pub struct Foo;`),
    /// also resolve the literal declaration token inside the `macro_rules!` template body so
    /// Go-to-Def returns both the call site and the macro template definition (1:1 with RA).
    fn resolve_macro_template_def_target(
        &self,
        id: GlobalDefId,
        rd: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        if is_overlay_def(id.local_def) {
            return None;
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        let rec = view.defs().get(id.local_def as usize)?;
        let kind = unpack_kind(rec.kind_flags);
        if matches!(
            kind,
            DefKind::Impl | DefKind::MacroRules | DefKind::MacroDef
        ) {
            return None;
        }
        // Only fires when `format_resolved_def_for_goto` left the location at the macro call
        // itself (meaning `find_macro_wrapped_def_name_span` found no matching name in call args).
        let call_file = rd.location.file.clone();
        let (call_src_arc, _) = loc_cache.get_or_load(&call_file)?;
        let call_src_arc = Arc::clone(call_src_arc);
        let s = rec.span_start as usize;
        let e = (rec.span_start.saturating_add(rec.span_len) as usize).min(call_src_arc.len());
        if s >= e || !call_src_arc.is_char_boundary(s) || !call_src_arc.is_char_boundary(e) {
            return None;
        }
        let slice = &call_src_arc[s..e];
        let (mac_segs, is_global) = extract_leading_macro_call_path(slice)?;
        if find_macro_wrapped_def_name_span(rec, &view, &call_src_arc).is_some() {
            return None;
        }
        let from_mod = self
            .resolver
            .get_mod_tree(id.crate_id)
            .map(|mt| mt.def_owning_mod(&view, id.local_def))
            .unwrap_or(crate::module_tree::MOD_ROOT);
        let seg_refs: Vec<&str> = mac_segs.iter().map(String::as_str).collect();
        let mac_defs = self.resolver.resolve_path_with_overlay(
            id.crate_id,
            from_mod,
            &[],
            None,
            &seg_refs,
            is_global,
            0,
            overlay,
        );
        let mac_gid = mac_defs.into_iter().find(|&gid| {
            self.resolver
                .def_kind(gid, overlay)
                .is_some_and(|k| matches!(k, DefKind::MacroRules | DefKind::MacroDef))
        })?;
        let mac_rd = self.format_resolved_def(mac_gid, overlay, loc_cache)?;
        let (mac_file_src, _) = loc_cache.get_or_load(&mac_rd.location.file)?;
        let mac_file_src = Arc::clone(mac_file_src);
        let (ms, me) = if !is_overlay_def(mac_gid.local_def)
            && let Some(msh) = self.cache.get_shard(mac_gid.crate_id)
            && let Some(mrec) = msh.view().defs().get(mac_gid.local_def as usize)
        {
            (
                mrec.span_start as usize,
                (mrec.span_start.saturating_add(mrec.span_len) as usize).min(mac_file_src.len()),
            )
        } else {
            (0, mac_file_src.len())
        };
        if ms >= me || !mac_file_src.is_char_boundary(ms) || !mac_file_src.is_char_boundary(me) {
            return None;
        }
        let (rel_off, rel_len) =
            find_any_item_decl_in_macro_template(&mac_file_src[ms..me], kind, &rd.name)?;
        let abs_off = (ms + rel_off) as u32;
        let mut out = rd.clone();
        out.location = loc_cache.format_location(&mac_rd.location.file, abs_off, rel_len as u32);
        Some(out)
    }

    /// Expand a user-defined `macro_rules!` invocation when the cursor sits on an identifier
    /// argument inside its `TOKEN_TREE`, and resolve every occurrence of that argument in the
    /// expanded AST when it lands in >= 2 positions/namespaces (e.g. `foo!(foo)` expanding to
    /// `fn foo(Foo { foo }: Foo) {}` or `foo!(bar)` expanding to `let _: bar = bar;`).
    fn try_goto_def_in_macro_multi(
        &self,
        tree: &SyntaxTree,
        pos: SourcePosCtx<'_>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<Vec<ResolvedDef>> {
        let SourcePosCtx {
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            overlay,
        } = pos;
        let mut tok_id = tree.find_token_at(byte_offset)?;
        if tree.tokens[tok_id as usize].kind != SyntaxKind::IDENT
            && byte_offset > 0
            && let Some(prev_tid) = tree.find_token_at(byte_offset - 1)
            && tree.tokens[prev_tid as usize].kind == SyntaxKind::IDENT
        {
            tok_id = prev_tid;
        }
        let tok = tree.tokens[tok_id as usize];
        if tok.kind != SyntaxKind::IDENT {
            return None;
        }
        let cursor_ident = crate::sig::strip_raw_ident(tree.raw_tok_text(src, tok_id));
        if cursor_ident.is_empty() {
            return None;
        }
        let mc_nid = tree
            .ancestors(tok.parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
        let path_nid = tree.find_child(mc_nid, SyntaxKind::PATH)?;
        let tt_nid = tree.find_child(mc_nid, SyntaxKind::TOKEN_TREE)?;
        let tt_node = &tree.nodes[tt_nid as usize];
        if tok.byte_start < tt_node.byte_start || tok.byte_end > tt_node.byte_end {
            return None;
        }
        let (mac_segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
        if mac_segs.is_empty() {
            return None;
        }
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;
        let seg_refs: Vec<&str> = mac_segs.iter().map(String::as_str).collect();
        let mac_defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &seg_refs,
            is_global,
            0,
            overlay,
        );
        let mac_gid = mac_defs.into_iter().find(|&gid| {
            self.resolver
                .def_kind(gid, overlay)
                .is_some_and(|k| k == DefKind::MacroRules)
        })?;
        let mac_rd = self.format_resolved_def(mac_gid, overlay, loc_cache)?;
        let (_, mac_bs, mac_bl, _) = self.def_file_and_span(mac_gid, overlay)?;
        let (mac_src_arc, _) = loc_cache.get_or_load(&mac_rd.location.file)?;
        let mac_src_arc = Arc::clone(mac_src_arc);
        let ms = mac_bs as usize;
        let me = (mac_bs.saturating_add(mac_bl) as usize).min(mac_src_arc.len());
        if ms >= me || !mac_src_arc.is_char_boundary(ms) || !mac_src_arc.is_char_boundary(me) {
            return None;
        }
        let mdef = rsym_mbe::MacroDef::parse(
            mac_rd.name,
            &mac_src_arc[ms..me],
            "crate".to_owned(),
            false,
        )?;
        let tt_s = tt_node.byte_start as usize;
        let tt_e = (tt_node.byte_end as usize).min(src.len());
        if tt_e < tt_s + 2 {
            return None;
        }
        let args_inner = src.get(tt_s + 1..tt_e - 1)?;
        // Count how many times `cursor_ident` already appears in the call arguments so pass-through
        // macros like `id!({ let y = x; let z = y; })` (where `y` appears twice in the input args,
        // NOT duplicated by the macro template) stay on normal macro unwrapping.
        let args_ident_count = {
            let lexed = LexedStr::new(Edition::Edition2024, args_inner);
            (0..lexed.len())
                .filter(|&i| {
                    lexed.kind(i) == SyntaxKind::IDENT
                        && crate::sig::strip_raw_ident(lexed.text(i)) == cursor_ident
                })
                .count()
        };
        let expanded = mdef.expand_str(args_inner)?;
        let exp_tree = SyntaxTree::build_for_range(&expanded, 0, expanded.len() as u32, 1);

        // Collect every `IDENT` token in the expanded tree matching `cursor_ident`.
        let occs: Vec<u32> = exp_tree
            .tokens
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                (t.kind == SyntaxKind::IDENT
                    && crate::sig::strip_raw_ident(exp_tree.raw_tok_text(&expanded, i as u32))
                        == cursor_ident)
                    .then_some(i as u32)
            })
            .collect();
        if occs.len() < 2 || occs.len() <= args_ident_count {
            return None;
        }

        let arg_start = tok.byte_start;
        let arg_len = tok.byte_end.saturating_sub(tok.byte_start);
        let mut results: Vec<ResolvedDef> = Vec::new();
        for occ_tid in occs {
            let otok = exp_tree.tokens[occ_tid as usize];
            let oparent = otok.parent;
            let oparent_kind = exp_tree.nodes[oparent as usize].kind;
            let ogrand = exp_tree.nodes[oparent as usize].parent;
            let ogrand_kind = if ogrand != u32::MAX {
                Some(exp_tree.nodes[ogrand as usize].kind)
            } else {
                None
            };
            if oparent_kind == SyntaxKind::NAME {
                if ogrand_kind == Some(SyntaxKind::IDENT_PAT) {
                    // Check for shorthand record pattern field (`Foo { foo }`): dual identity!
                    if let Some((struct_path, sp_global, field_name)) =
                        crate::cursor::shorthand_record_field_at(
                            &exp_tree,
                            &expanded,
                            otok.byte_start,
                        )
                    {
                        let sp_refs: Vec<&str> = struct_path.iter().map(String::as_str).collect();
                        let st_defs = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            &sp_refs,
                            sp_global,
                            0,
                            overlay,
                        );
                        for st_gid in st_defs {
                            for fgid in self.resolver.resolve_field_with_overlay(
                                st_gid,
                                &field_name,
                                overlay,
                            ) {
                                if let Some(rd) =
                                    self.format_resolved_def_for_goto(fgid, overlay, loc_cache)
                                {
                                    results.push(rd);
                                }
                            }
                        }
                    }
                    results.push(self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        cursor_ident,
                        arg_start,
                        arg_len,
                        None,
                    ));
                } else {
                    // Item declaration (`fn foo`, `struct foo`, etc.) generated from macro arg.
                    results.push(self.format_local_def(
                        crate_id,
                        resolved_path,
                        src,
                        cursor_ident,
                        arg_start,
                        arg_len,
                        None,
                    ));
                }
            } else if oparent_kind == SyntaxKind::NAME_REF {
                // Only resolve leading unqualified `PATH_SEGMENT`s (never `.field`/`.method`/`a::b`).
                if ogrand_kind != Some(SyntaxKind::PATH_SEGMENT) {
                    continue;
                }
                let path_nid = exp_tree.nodes[ogrand as usize].parent;
                if path_nid != u32::MAX
                    && exp_tree.nodes[path_nid as usize].kind == SyntaxKind::PATH
                    && exp_tree.find_child(path_nid, SyntaxKind::PATH).is_some()
                {
                    continue;
                }
                if let Some(lres) =
                    crate::locals::resolve_local_in_tree(&exp_tree, &expanded, otok.byte_start)
                {
                    if lres.name == cursor_ident {
                        results.push(self.format_local_def(
                            crate_id,
                            resolved_path,
                            src,
                            cursor_ident,
                            arg_start,
                            arg_len,
                            None,
                        ));
                    }
                    continue;
                }
                let mut ids = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &[cursor_ident],
                    false,
                    0,
                    overlay,
                );
                if ids.len() > 1 {
                    self.filter_path_defs_by_syntax_ns(
                        &exp_tree,
                        otok.byte_start,
                        &mut ids,
                        overlay,
                    );
                }
                for gid in ids {
                    if let Some(rd) = self.format_resolved_def_for_goto(gid, overlay, loc_cache) {
                        results.push(rd);
                    }
                }
            }
        }
        (!results.is_empty()).then_some(results)
    }
}
