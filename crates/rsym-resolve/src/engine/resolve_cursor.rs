//! Core cursor-target resolution (`resolve_cursor_target*`), function-local `use`/glob import
//! collection, syntax-namespace path filtering, and const/unit-variant pattern disambiguation.

use super::*;

impl NavEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_cursor_target(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        analysis: &CursorAnalysis,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let res = self.resolve_cursor_target_with_confidence(
            tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            analysis,
            overlay,
            None,
        );
        // Semantic navigation (`goto_def`, `goto_declaration`, `goto_type_def`) only accepts
        // targets verified by scope, reachability, or type inference (`Exact`, `Inferred`, or
        // semantically `Ambiguous`). Global same-name FST guesses (`Fallback`) are reserved for
        // explicit symbol search and CLI unresolved-target candidate diagnostics.
        if res.confidence == ResolutionConfidence::Fallback {
            Vec::new()
        } else {
            res.defs
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_cursor_target_with_confidence(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        analysis: &CursorAnalysis,
        overlay: Option<&DirtyOverlay>,
        existing_t2: Option<&tier2::FnInferResult>,
    ) -> CursorResolution {
        let exact_or_ambig = |defs: Vec<GlobalDefId>| -> CursorResolution {
            let confidence = if defs.len() > 1 {
                ResolutionConfidence::Ambiguous
            } else {
                ResolutionConfidence::Exact
            };
            CursorResolution { defs, confidence }
        };
        let empty_exact = || CursorResolution {
            defs: Vec::new(),
            confidence: ResolutionConfidence::Exact,
        };
        let fallback_res = |defs: Vec<GlobalDefId>| CursorResolution {
            defs,
            confidence: ResolutionConfidence::Fallback,
        };

        let Some(ref target) = analysis.target else {
            // Cursor inside a macro `TOKEN_TREE` (NEVER inside an `ATTR` like `#[arg(default_value = "42")]`!):
            // 1. Match definitions anchored at this macro invocation span ONLY if not preceded by `.` or `::`.
            // 2. If preceded by `.`, return empty (field/method access inside unexpanded DSL macro must
            //    NEVER resolve as a bare module-level item such as `std::io` or `mod scheduler`!).
            // 3. If preceded by `::`, reconstruct the FULL qualified path (`EngineChoice::Default`,
            //    `SyntaxKind::C_STRING`, `crate::runtime::io::Handle`) and resolve THAT exact path!
            if let Some(ref ident) = analysis.ident_at_cursor
                && let Some(tok_id) = tree.find_token_at(byte_offset)
                && tree
                    .ancestors(tree.tokens[tok_id as usize].parent)
                    .iter()
                    .any(|&a| {
                        matches!(
                            tree.nodes[a as usize].kind,
                            SyntaxKind::TOKEN_TREE | SyntaxKind::MACRO_CALL
                        )
                    })
            {
                // Inside an attribute (`#[arg(default_value = "42")]`), NEVER resolve bare
                // non-macro argument keys as module paths — allow ONLY macro invocations
                // immediately followed by `!` (e.g. `#[doc = concat!(A!())]`) OR value
                // expressions on the RHS of `=` (e.g. `#[command(version = VERSION)]`,
                // `#[arg(value_parser = BoolishValueParser::new())]`)!
                if crate::cursor::is_inside_attr(tree, byte_offset) {
                    let next_non_trivia = ((tok_id as usize + 1)..tree.tokens.len())
                        .find(|&ti| !tree.tokens[ti].kind.is_trivia())
                        .map(|ti| tree.tokens[ti].kind);
                    if next_non_trivia != Some(SyntaxKind::BANG)
                        && !crate::cursor::is_attr_value_expr(tree, tok_id)
                    {
                        return empty_exact();
                    }
                }
                let prev_non_trivia = (0..tok_id as usize)
                    .rev()
                    .find(|&ti| !tree.tokens[ti].kind.is_trivia())
                    .map(|ti| tree.tokens[ti].kind);
                if prev_non_trivia == Some(SyntaxKind::DOT) {
                    return empty_exact();
                }
                if matches!(
                    prev_non_trivia,
                    Some(SyntaxKind::COLON2 | SyntaxKind::COLON)
                ) {
                    if let Some((path_segs, is_global)) =
                        Self::extract_token_tree_path_prefix(tree, src, tok_id)
                        && let Some((from_mod, inline_path, enclosing_item)) =
                            self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                    {
                        let seg_refs: Vec<&str> = path_segs.iter().map(String::as_str).collect();
                        return exact_or_ambig(self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            &seg_refs,
                            is_global,
                            0,
                            overlay,
                        ));
                    }
                    return empty_exact();
                }
                if let Some(shard) = self.cache.get_shard(crate_id)
                    && let Some(mt) = self.resolver.get_mod_tree(crate_id)
                    && let Some(def_idx) =
                        mt.find_def_at_name_offset(&shard.view(), file_id, byte_offset, ident)
                {
                    return exact_or_ambig(vec![GlobalDefId {
                        crate_id,
                        local_def: def_idx,
                    }]);
                }
                if let Some((from_mod, inline_path, enclosing_item)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
                {
                    return exact_or_ambig(self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &[ident.as_str()],
                        false,
                        0,
                        overlay,
                    ));
                }
            }
            return empty_exact();
        };
        let Some((mut from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)
        else {
            return empty_exact();
        };
        // Guard against macro-wrapped inline `mod` spans (`cfg_sync! { pub mod futures { ... } mod once_cell; pub use self::once_cell::SetError; }`):
        // ONLY when the file wasn't huge-file sliced (`src.len() <= 32 KiB`) AND `mrec`'s span
        // begins on a macro wrapper (`cfg_*! { ... }`, NOT a normal `pub mod` / `mod` declaration),
        // verify against `tree` that `byte_offset` actually lies inside a `SyntaxKind::MODULE`
        // node with that name; otherwise step up to `mod_parent`!
        if from_mod != crate::module_tree::MOD_ROOT
            && inline_path.is_empty()
            && src.len() <= 32 * 1024
            && let Some(mt) = self.resolver.get_mod_tree(crate_id)
            && let Some(shard) = self.cache.get_shard(crate_id)
            && let Some(tid) = tree.find_token_at(byte_offset)
        {
            let vw = shard.view();
            let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
            let ast_inline_mods: Vec<&str> = ancs
                .iter()
                .filter(|&&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
                .filter_map(|&a| {
                    tree.find_child(a, SyntaxKind::NAME)
                        .map(|nn| crate::sig::strip_raw_ident(tree.node_text(src, nn).trim()))
                })
                .collect();
            let mut hops = 0u8;
            while from_mod != crate::module_tree::MOD_ROOT && hops < 8 {
                let Some(mrec) = vw.defs().get(from_mod as usize) else {
                    break;
                };
                if mrec.file_id != file_id || (mrec.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0 {
                    break;
                }
                let mname = crate::sig::strip_raw_ident(vw.def_name(mrec));
                if ast_inline_mods.contains(&mname) {
                    break;
                }
                from_mod = mt
                    .mod_parent
                    .get(&from_mod)
                    .copied()
                    .unwrap_or(crate::module_tree::MOD_ROOT);
                hops += 1;
            }
        }

        match target {
            CursorTarget::DefName { byte_start, name } => {
                // Check live `DirtyOverlay` first so unsaved new/moved definitions match exact spans!
                if let Some(ov) = overlay
                    && let Some(of) = ov.get(crate_id, file_id)
                    && let Some(od) = of
                        .find_def_at_offset(*byte_start, name)
                        .or_else(|| of.find_def_at_offset(byte_offset, name))
                {
                    return exact_or_ambig(vec![of.global_def_id(od.idx)]);
                }
                if let Some(shard) = self.cache.get_shard(crate_id)
                    && let Some(mt) = self.resolver.get_mod_tree(crate_id)
                {
                    let view = shard.view();
                    if let Some(def_idx) =
                        mt.find_def_at_name_offset(&view, file_id, *byte_start, name)
                    {
                        return exact_or_ambig(vec![GlobalDefId {
                            crate_id,
                            local_def: def_idx,
                        }]);
                    } else if let Some(def_idx) =
                        mt.find_def_at_name_offset(&view, file_id, byte_offset, name)
                    {
                        return exact_or_ambig(vec![GlobalDefId {
                            crate_id,
                            local_def: def_idx,
                        }]);
                    }
                }
                empty_exact()
            }
            CursorTarget::UsePath {
                segments,
                is_global,
            } => {
                let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
                if segs.len() == 1 {
                    if segs[0] == "crate" {
                        return exact_or_ambig(vec![GlobalDefId {
                            crate_id,
                            local_def: crate::module_tree::MOD_ROOT,
                        }]);
                    }
                    if let Some(ext_cid) = self
                        .resolver
                        .resolve_extern_crate_with_overlay(crate_id, segs[0], overlay)
                    {
                        return exact_or_ambig(vec![GlobalDefId {
                            crate_id: ext_cid,
                            local_def: crate::module_tree::MOD_ROOT,
                        }]);
                    }
                }
                let res = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &segs,
                    *is_global,
                    0,
                    overlay,
                );
                if !res.is_empty() {
                    return exact_or_ambig(res);
                }
                // Unresolved `use` paths (multi-segment, global, or unresolvable root) must never
                // jump to an unrelated symbol via global FST last-segment guessing.
                empty_exact()
            }
            CursorTarget::Path {
                segments,
                is_global,
            } => {
                // Bare identifier inside a macro `TOKEN_TREE` (e.g. `define!(callee)` / `call!(callee)`):
                // check macro-generated definition anchored at this exact byte offset FIRST!
                let in_macro_tt = !*is_global
                    && segments.len() == 1
                    && crate::cursor::is_inside_macro_token_tree(tree, byte_offset);
                if in_macro_tt
                    && let Some(shard) = self.cache.get_shard(crate_id)
                    && let Some(mt) = self.resolver.get_mod_tree(crate_id)
                    && let Some(def_idx) = mt.find_def_at_name_offset(
                        &shard.view(),
                        file_id,
                        byte_offset,
                        &segments[0],
                    )
                {
                    return exact_or_ambig(vec![GlobalDefId {
                        crate_id,
                        local_def: def_idx,
                    }]);
                }
                if segments.len() == 1
                    && !*is_global
                    && segments[0] == "self"
                    && let Some(ref self_ty) = analysis.self_type
                    && let Some(def_id) = self
                        .resolver
                        .resolve_type_expr_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            self_ty,
                            0,
                            overlay,
                        )
                        .into_iter()
                        .next()
                        .map(|d| self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay))
                {
                    return exact_or_ambig(vec![def_id]);
                }
                if segments.len() == 1 && !*is_global && segments[0] == "crate" {
                    return exact_or_ambig(vec![GlobalDefId {
                        crate_id,
                        local_def: crate::module_tree::MOD_ROOT,
                    }]);
                }
                let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
                // 1. Bind the leading segment in the lexical type namespace FIRST:
                //    - Block-local item (`struct u8;`, `struct Byte;`): shadows module & primitive.
                //    - Enclosing generic type/const param (`fn f<T: Source>()`, `fn b<u8>()`):
                //      shadows module-level `struct T` and bare primitives (`u8`).
                //    - Active block-local `use` (strictly in enclosing blocks, never exited blocks):
                //      resolves before outer module bindings.
                if !*is_global && segs.len() >= 2 {
                    match self.lookup_lexical_type_binding(
                        tree,
                        crate_id,
                        src,
                        byte_offset,
                        segs[0],
                    ) {
                        Some(LexicalTypeBinding::LocalItem { .. }) => {
                            return empty_exact();
                        }
                        Some(
                            LexicalTypeBinding::GenericTypeParam
                            | LexicalTypeBinding::GenericConstParam,
                        ) => {
                            if (segs.len() == 2 || segs.len() == 3)
                                && let Some(gp_hits) = self.resolve_generic_param_assoc_path(
                                    tree,
                                    NavScopeCtx {
                                        crate_id,
                                        from_mod,
                                        inline_path: &inline_path,
                                        enclosing_item,
                                        overlay,
                                    },
                                    src,
                                    byte_offset,
                                    &segs,
                                )
                            {
                                return exact_or_ambig(gp_hits);
                            }
                            return empty_exact();
                        }
                        Some(LexicalTypeBinding::LocalUse(imp)) => {
                            let mut full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                            full.extend_from_slice(&segs[1..]);
                            let local_hits = self.resolver.resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                &inline_path,
                                enclosing_item,
                                &full,
                                imp.is_global,
                                0,
                                overlay,
                            );
                            if !local_hits.is_empty() {
                                return exact_or_ambig(local_hits);
                            }
                            let prim_hits = self.resolve_primitive_assoc_path(
                                tree,
                                NavScopeCtx {
                                    crate_id,
                                    from_mod,
                                    inline_path: &inline_path,
                                    enclosing_item,
                                    overlay,
                                },
                                src,
                                byte_offset,
                                &segs,
                                false,
                            );
                            return exact_or_ambig(prim_hits);
                        }
                        None => {}
                    }
                }
                let res = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &segs,
                    *is_global,
                    0,
                    overlay,
                );
                if !res.is_empty() {
                    return exact_or_ambig(res);
                }
                // Check enclosing-block `use ...;` items on miss (both explicit imports like
                // `use std::sync::atomic::AtomicBool;` AND glob imports like `use self::MyEnum::*;`).
                if !*is_global && !segs.is_empty() {
                    let local_hits = self.resolve_fn_local_use_path(
                        tree,
                        src,
                        NavScopeCtx {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        byte_offset,
                        &segs,
                    );
                    if !local_hits.is_empty() {
                        return exact_or_ambig(local_hits);
                    }
                }
                // Check generic type parameter associated paths (`T::ping_mark`, `T::MY_TAG`,
                // `T::Item`, `S::Error::error_io`) using inline + `where` bounds and
                // namespace/kind-filtered super-trait lookup BEFORE the multi-segment guard.
                if !*is_global
                    && (segs.len() == 2 || segs.len() == 3)
                    && let Some(gp_hits) = self.resolve_generic_param_assoc_path(
                        tree,
                        NavScopeCtx {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        src,
                        byte_offset,
                        &segs,
                    )
                {
                    return exact_or_ambig(gp_hits);
                }
                // Check primitive inherent & trait associated paths (`core::primitive::u8::MAX`,
                // `::std::primitive::u8::MAX`, `u8::MAX`, `usize::f(0i32)`) after verifying
                // unshadowed `core`/`std`/`primitive` identity BEFORE the multi-segment guard.
                if segs.len() >= 2 {
                    let prim_hits = self.resolve_primitive_assoc_path(
                        tree,
                        NavScopeCtx {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        src,
                        byte_offset,
                        &segs,
                        *is_global,
                    );
                    if !prim_hits.is_empty() {
                        return exact_or_ambig(prim_hits);
                    }
                }
                // Multi-segment, absolute, or unexpanded macro-token-tree paths MUST NOT fall back
                // to global FST last-segment guessing.
                if segments.len() > 1 || *is_global || in_macro_tt {
                    return empty_exact();
                }
                if segments.len() == 1
                    && let Some(ext_cid) = self.resolver.resolve_extern_crate_with_overlay(
                        crate_id,
                        &segments[0],
                        overlay,
                    )
                {
                    return exact_or_ambig(vec![GlobalDefId {
                        crate_id: ext_cid,
                        local_def: crate::module_tree::MOD_ROOT,
                    }]);
                }
                if let Some(last) = segments.last() {
                    return fallback_res(self.resolver.fallback_fst_lookup(
                        crate_id,
                        last,
                        FstKindHint::Any,
                        overlay,
                    ));
                }
                empty_exact()
            }
            CursorTarget::MacroCall {
                segments,
                is_global,
            } => {
                let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
                let is_path_accessible_macro =
                    |gid: GlobalDefId| -> bool {
                        if is_overlay_def(gid.local_def) {
                            return overlay.and_then(|ov| ov.get_def(gid)).is_some_and(
                                |(of, d)| self.resolver.is_overlay_def_exported_macro(of, d),
                            );
                        }
                        let Some(shard) = self.cache.get_shard(gid.crate_id) else {
                            return false;
                        };
                        let view = shard.view();
                        let Some(rec) = view.defs().get(gid.local_def as usize) else {
                            return false;
                        };
                        match unpack_kind(rec.kind_flags) {
                            DefKind::MacroDef => true,
                            DefKind::MacroRules => {
                                unpack_vis(rec.kind_flags) == rsym_store::Visibility::Pub
                            }
                            _ => false,
                        }
                    };
                let only_path_macros = |defs: Vec<GlobalDefId>| -> Vec<GlobalDefId> {
                    defs.into_iter()
                        .filter(|&gid| is_path_accessible_macro(gid))
                        .collect()
                };

                // 1. Qualified macro path (`dep::mac!()`, `crate::own_mac!()`, `::dep::mac!()`):
                //    strictly path-scoped (`#[macro_export] macro_rules!`, `macro` 2.0, or `pub use`
                //    re-exports). Unexported `macro_rules!` is NOT accessible via `crate::foo!()`,
                //    and unresolved qualified macro paths NEVER fall back to global FST guessing!
                if segs.len() > 1 || *is_global {
                    let res = only_path_macros(self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &segs,
                        *is_global,
                        0,
                        overlay,
                    ));
                    if !res.is_empty() {
                        return exact_or_ambig(res);
                    }
                    return empty_exact();
                }

                // 2. Unqualified `foo!(...)`:
                //    (a) Textual `macro_rules!` in current module & `#[macro_use] mod` children
                //        (last preceding definition wins textual shadowing, respecting DirtyOverlay).
                //    (b) Explicit & glob `use` imports in current module (respecting DirtyOverlay).
                //    (c) Ancestor module textual `macro_rules!` up to `MOD_ROOT`.
                //    (d) `#[macro_use] extern crate` at `MOD_ROOT` in reverse textual order.
                //    (e) Sysroot prelude macros (`std` / `core` / `alloc`).
                if segs.len() == 1 {
                    let name = segs[0];
                    let current_overlay_file = overlay.and_then(|ov| {
                        ov.all_files()
                            .find(|of| of.crate_id == crate_id && of.file_id == file_id)
                            .map(std::sync::Arc::as_ref)
                    });

                    // (a) Textual `macro_rules!` in the current file/module (with reverse-offset
                    //     textual shadowing for repeated `macro_rules! repeat_mac`).
                    if let Some(of) = current_overlay_file {
                        let ov_macs: Vec<GlobalDefId> = of
                            .find_textual_macros_in_mod(&inline_path, name, Some(byte_offset))
                            .into_iter()
                            .filter(|d| {
                                self.resolver
                                    .is_overlay_cfg_active(crate_id, of.def_cfg_expr(d.idx))
                            })
                            .map(|d| of.global_def_id(d.idx))
                            .collect();
                        if let Some(&winner) = ov_macs.last() {
                            return exact_or_ambig(vec![winner]);
                        }
                    } else if let Some(mt) = self.resolver.get_mod_tree(crate_id)
                        && let Some(shard) = self.cache.get_shard(crate_id)
                    {
                        let view = shard.view();
                        let sdefs = view.defs();
                        // Resolve active inline module def_id when inside an inline `mod`.
                        let mut cur_mod_id = from_mod;
                        for seg in &inline_path {
                            if let Some(next_id) =
                                mt.mod_item_defs(cur_mod_id, seg.as_str()).and_then(|v| {
                                    v.iter().copied().find(|&d| {
                                        sdefs.get(d as usize).is_some_and(|r| {
                                            unpack_kind(r.kind_flags) == DefKind::Module
                                        })
                                    })
                                })
                            {
                                cur_mod_id = next_id;
                            }
                        }
                        if let Some(defs) = mt.mod_item_defs(cur_mod_id, name) {
                            let mut same_file_preceding: Vec<(u32, GlobalDefId)> = Vec::new();
                            let mut other_file_macs: Vec<GlobalDefId> = Vec::new();
                            for &d in defs {
                                let Some(rec) = sdefs.get(d as usize) else {
                                    continue;
                                };
                                let dkind = unpack_kind(rec.kind_flags);
                                if !matches!(dkind, DefKind::MacroRules | DefKind::MacroDef) {
                                    continue;
                                }
                                if let Some(ov) = overlay {
                                    let is_outline =
                                        (rec.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                                    if ov.shadows_shard_def(
                                        crate_id,
                                        rec.file_id,
                                        dkind,
                                        is_outline,
                                        name,
                                    ) {
                                        continue;
                                    }
                                }
                                // Skip `#[macro_export]` macros hoisted to `MOD_ROOT` from a
                                // non-`#[macro_use]` submodule (those are path-only `crate::m!()`).
                                if cur_mod_id == crate::module_tree::MOD_ROOT
                                    && rec.parent_def != u32::MAX
                                    && rec.parent_def != crate::module_tree::MOD_ROOT
                                {
                                    let mut p = rec.parent_def;
                                    let mut hoisted_by_macro_use = true;
                                    let mut steps = 0u8;
                                    while p != u32::MAX
                                        && p != crate::module_tree::MOD_ROOT
                                        && steps < 16
                                    {
                                        if let Some(prec) = sdefs.get(p as usize) {
                                            if (prec.kind_flags & rsym_store::DEF_FLAG_MACRO_USE)
                                                == 0
                                            {
                                                hoisted_by_macro_use = false;
                                                break;
                                            }
                                            p = prec.parent_def;
                                        } else {
                                            hoisted_by_macro_use = false;
                                            break;
                                        }
                                        steps += 1;
                                    }
                                    if !hoisted_by_macro_use {
                                        continue;
                                    }
                                }
                                let gid = GlobalDefId {
                                    crate_id,
                                    local_def: d,
                                };
                                if rec.file_id == file_id {
                                    if rec.span_start < byte_offset {
                                        same_file_preceding.push((rec.span_start, gid));
                                    }
                                } else {
                                    other_file_macs.push(gid);
                                }
                            }
                            if let Some(&(_, winner)) =
                                same_file_preceding.iter().max_by_key(|&&(s, _)| s)
                            {
                                return exact_or_ambig(vec![winner]);
                            }
                            if !other_file_macs.is_empty() {
                                return exact_or_ambig(other_file_macs);
                            }
                        }
                    }

                    // (b) Explicit `use` / glob `use` macro imports in current module (checks
                    //     DirtyOverlay imports first and skips shard imports shadowed by overlay!).
                    if let Some(of) = current_overlay_file {
                        for imp in of.imports_in_mod(&inline_path) {
                            if !imp.is_extern_crate
                                && !imp.is_glob
                                && imp.local_name() == Some(name)
                                && !imp.path.is_empty()
                            {
                                let isegs: Vec<&str> =
                                    imp.path.iter().map(String::as_str).collect();
                                let hits =
                                    only_path_macros(self.resolver.resolve_path_with_overlay(
                                        crate_id,
                                        from_mod,
                                        &inline_path,
                                        None,
                                        &isegs,
                                        imp.is_global,
                                        0,
                                        overlay,
                                    ));
                                if !hits.is_empty() {
                                    return exact_or_ambig(hits);
                                }
                            }
                        }
                    }
                    if let Some(mt) = self.resolver.get_mod_tree(crate_id) {
                        for imp in mt.mod_imports(from_mod) {
                            if overlay
                                .is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id))
                            {
                                continue;
                            }
                            if !imp.is_extern_crate
                                && !imp.is_glob
                                && imp.local_name() == Some(name)
                                && !imp.path_is_empty()
                            {
                                let isegs = imp.path_refs();
                                let hits =
                                    only_path_macros(self.resolver.resolve_path_with_overlay(
                                        crate_id,
                                        from_mod,
                                        &inline_path,
                                        None,
                                        &isegs,
                                        imp.is_global,
                                        0,
                                        overlay,
                                    ));
                                if !hits.is_empty() {
                                    return exact_or_ambig(hits);
                                }
                            }
                        }
                    }
                    // Also check path/glob resolution in current module (strictly path-accessible macros).
                    let path_hits = only_path_macros(self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &segs,
                        false,
                        0,
                        overlay,
                    ));
                    if !path_hits.is_empty() {
                        return exact_or_ambig(path_hits);
                    }

                    // (c) Walk ancestor modules (inline ancestors + parent modules up to `MOD_ROOT`)
                    //     for textual `macro_rules!`, honoring DirtyOverlay shadowing!
                    if let Some(of) = current_overlay_file
                        && !inline_path.is_empty()
                    {
                        for depth in (0..inline_path.len()).rev() {
                            let anc = &inline_path[..depth];
                            let anc_macs: Vec<GlobalDefId> = of
                                .find_textual_macros_in_mod(anc, name, Some(byte_offset))
                                .into_iter()
                                .filter(|d| {
                                    self.resolver
                                        .is_overlay_cfg_active(crate_id, of.def_cfg_expr(d.idx))
                                })
                                .map(|d| of.global_def_id(d.idx))
                                .collect();
                            if let Some(&winner) = anc_macs.last() {
                                return exact_or_ambig(vec![winner]);
                            }
                        }
                    }
                    if let Some(mt) = self.resolver.get_mod_tree(crate_id)
                        && let Some(shard) = self.cache.get_shard(crate_id)
                    {
                        let view = shard.view();
                        let sdefs = view.defs();
                        let mut cur_mod = if from_mod == crate::module_tree::MOD_ROOT {
                            None
                        } else {
                            Some(
                                mt.mod_parent
                                    .get(&from_mod)
                                    .copied()
                                    .unwrap_or(crate::module_tree::MOD_ROOT),
                            )
                        };
                        let mut hops = 0u8;
                        while let Some(mod_id) = cur_mod {
                            if let Some(ov) = overlay {
                                for of in ov.files_in_mod(crate_id, mod_id) {
                                    let ov_macs: Vec<GlobalDefId> = of
                                        .find_textual_macros_in_mod(&[], name, None)
                                        .into_iter()
                                        .filter(|d| {
                                            self.resolver.is_overlay_cfg_active(
                                                crate_id,
                                                of.def_cfg_expr(d.idx),
                                            )
                                        })
                                        .map(|d| of.global_def_id(d.idx))
                                        .collect();
                                    if let Some(&winner) = ov_macs.last() {
                                        return exact_or_ambig(vec![winner]);
                                    }
                                }
                            }
                            if let Some(defs) = mt.mod_item_defs(mod_id, name) {
                                let macs: Vec<GlobalDefId> = defs
                                    .iter()
                                    .copied()
                                    .filter(|&d| {
                                        let Some(rec) = sdefs.get(d as usize) else {
                                            return false;
                                        };
                                        let dkind = unpack_kind(rec.kind_flags);
                                        if !matches!(dkind, DefKind::MacroRules | DefKind::MacroDef)
                                        {
                                            return false;
                                        }
                                        if let Some(ov) = overlay {
                                            let is_outline = (rec.kind_flags
                                                & rsym_store::DEF_FLAG_OUTLINE_MOD)
                                                != 0;
                                            if ov.shadows_shard_def(
                                                crate_id,
                                                rec.file_id,
                                                dkind,
                                                is_outline,
                                                name,
                                            ) {
                                                return false;
                                            }
                                        }
                                        true
                                    })
                                    .map(|local_def| GlobalDefId {
                                        crate_id,
                                        local_def,
                                    })
                                    .collect();
                                if let Some(&winner) = macs.last() {
                                    return exact_or_ambig(vec![winner]);
                                }
                            }
                            if mod_id == crate::module_tree::MOD_ROOT || hops >= 16 {
                                break;
                            }
                            cur_mod = Some(
                                mt.mod_parent
                                    .get(&mod_id)
                                    .copied()
                                    .unwrap_or(crate::module_tree::MOD_ROOT),
                            );
                            hops += 1;
                        }

                        // (d) Check `#[macro_use] extern crate dep;` at crate root (strictly
                        //     exported macros + `pub use` re-export chains ONLY — NEVER traverse
                        //     private or `pub(crate)` imports inside `ext_cid`, respect allowlists,
                        //     and honor Rust reverse textual shadowing order).
                        let mut macro_use_externs: Vec<crate::module_tree::ParsedImport> =
                            Vec::new();
                        for imp in mt.mod_imports(crate::module_tree::MOD_ROOT) {
                            if overlay
                                .is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id))
                            {
                                continue;
                            }
                            if imp.is_extern_crate && imp.is_macro_use {
                                macro_use_externs.push(imp.to_parsed());
                            }
                        }
                        if let Some(ov) = overlay {
                            for of in ov.files_in_mod(crate_id, crate::module_tree::MOD_ROOT) {
                                for imp in of.imports_in_mod(&[]) {
                                    if imp.is_extern_crate && imp.is_macro_use {
                                        macro_use_externs.push(imp.clone());
                                    }
                                }
                            }
                        }
                        for imp in macro_use_externs.into_iter().rev() {
                            if !imp.macro_use_allows(name) {
                                continue;
                            }
                            if let Some(cname) = imp.path.first()
                                && let Some(ext_cid) = self
                                    .resolver
                                    .resolve_extern_crate_with_overlay(crate_id, cname, overlay)
                            {
                                let ext_hits = self.resolver.resolve_extern_crate_exported_macro(
                                    crate_id, ext_cid, name, overlay,
                                );
                                if !ext_hits.is_empty() {
                                    return exact_or_ambig(ext_hits);
                                }
                            }
                        }
                    }

                    // (e) Check sysroot prelude macros (`std` / `core` / `alloc` crate root exports).
                    for sys_cid in self.resolver.sysroot_crate_ids().into_iter().flatten() {
                        let macs = self
                            .resolver
                            .resolve_extern_crate_exported_macro(crate_id, sys_cid, name, overlay);
                        if !macs.is_empty() {
                            return exact_or_ambig(macs);
                        }
                    }
                }

                empty_exact()
            }
            CursorTarget::MethodCall { method_name, .. } => {
                // Unified Tier 2: strict Rust Autoderef + Inherent-vs-Trait-in-Scope Method Probe
                // powered by `ra-ap-rustc_next_trait_solver` & bidirectional local type inference!
                let owned_t2;
                let t2_opt = if let Some(t2) = existing_t2 {
                    Some(t2)
                } else {
                    owned_t2 = self.analyze_fn_at_scope(
                        tree,
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        src,
                        byte_offset,
                        overlay,
                    );
                    owned_t2.as_ref()
                };
                if let Some(t2) = t2_opt
                    && let Some(ref hit) = t2.cursor_method
                {
                    if hit.ambiguous_defs.len() >= 2 {
                        return CursorResolution {
                            defs: hit.ambiguous_defs.clone(),
                            confidence: ResolutionConfidence::Ambiguous,
                        };
                    }
                    let refined = self.refine_pin_self_method_hit(
                        tree,
                        crate_id,
                        src,
                        byte_offset,
                        hit,
                        overlay,
                    );
                    return CursorResolution {
                        defs: vec![refined],
                        confidence: ResolutionConfidence::Inferred,
                    };
                }
                fallback_res(self.resolver.fallback_fst_lookup(
                    crate_id,
                    method_name,
                    FstKindHint::Method,
                    overlay,
                ))
            }
            CursorTarget::FieldAccess { field_name, .. } => {
                if field_name.parse::<usize>().is_ok() {
                    // Tuple index `.0`/`.1` is handled via `cursor_tuple_field`; never FST-guess!
                    return empty_exact();
                }
                let owned_t2;
                let t2_opt = if let Some(t2) = existing_t2 {
                    Some(t2)
                } else {
                    owned_t2 = self.analyze_fn_at_scope(
                        tree,
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        src,
                        byte_offset,
                        overlay,
                    );
                    owned_t2.as_ref()
                };
                if let Some(t2) = t2_opt
                    && let Some((field_def, _)) = t2.cursor_field
                {
                    return CursorResolution {
                        defs: vec![field_def],
                        confidence: ResolutionConfidence::Inferred,
                    };
                }
                fallback_res(self.resolver.fallback_fst_lookup(
                    crate_id,
                    field_name,
                    FstKindHint::Field,
                    overlay,
                ))
            }
            CursorTarget::RecordField {
                struct_path,
                is_global,
                field_name,
            } => {
                let segs: Vec<&str> = struct_path.iter().map(String::as_str).collect();
                let mut ty_defs = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &segs,
                    *is_global,
                    0,
                    overlay,
                );
                if ty_defs.is_empty() && !*is_global && !segs.is_empty() {
                    ty_defs = self.resolve_fn_local_use_path(
                        tree,
                        src,
                        NavScopeCtx {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        byte_offset,
                        &segs,
                    );
                }
                for ty_def in &ty_defs {
                    let concrete = self
                        .resolver
                        .unwrap_type_alias_with_overlay(*ty_def, 0, overlay);
                    let hits = self
                        .resolver
                        .resolve_field_with_overlay(concrete, field_name, overlay);
                    if !hits.is_empty() {
                        return exact_or_ambig(hits);
                    }
                }
                if struct_path.len() > 1 || *is_global || !ty_defs.is_empty() {
                    return empty_exact();
                }
                fallback_res(self.resolver.fallback_fst_lookup(
                    crate_id,
                    field_name,
                    FstKindHint::Field,
                    overlay,
                ))
            }
        }
    }

    /// Shared walker collecting active `use` items from enclosing `BLOCK_EXPR` scopes (innermost
    /// first, direct `STMT_LIST` children only — never leaking imports from exited sibling blocks).
    fn collect_active_fn_local_uses_filtered(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        mut keep: impl FnMut(&crate::module_tree::ParsedImport) -> bool,
    ) -> Vec<crate::module_tree::ParsedImport> {
        let mut out = Vec::new();
        let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        }) else {
            return out;
        };
        for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::MODULE {
                break;
            }
            if k != SyntaxKind::BLOCK_EXPR {
                continue;
            }
            let stmt_list = tree.find_child(anc, SyntaxKind::STMT_LIST).unwrap_or(anc);
            for ch in tree.child_nodes(stmt_list) {
                if tree.nodes[ch as usize].kind != SyntaxKind::USE {
                    continue;
                }
                let use_txt = tree.node_text(src, ch);
                if !self.is_syntax_item_cfg_active(crate_id, use_txt) {
                    continue;
                }
                for imp in crate::overlay::parse_use_statement_text(use_txt, false) {
                    if !imp.is_extern_crate && !imp.path.is_empty() && keep(&imp) {
                        out.push(imp);
                    }
                }
            }
        }
        out
    }

    /// Collect active `use` items strictly from enclosing `BLOCK_EXPR` scopes (innermost first,
    /// direct `STMT_LIST` children only — never leaking imports from exited sibling blocks).
    pub(super) fn collect_active_fn_local_uses(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
    ) -> Vec<crate::module_tree::ParsedImport> {
        self.collect_active_fn_local_uses_filtered(tree, crate_id, src, byte_offset, |imp| {
            !imp.is_glob && imp.alias != "_"
        })
    }

    /// Collect active glob `use ...::*;` items strictly from enclosing `BLOCK_EXPR` scopes
    /// (innermost first — e.g. `use self::StandardStreamKind::*;`).
    fn collect_active_fn_local_glob_uses(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
    ) -> Vec<crate::module_tree::ParsedImport> {
        self.collect_active_fn_local_uses_filtered(tree, crate_id, src, byte_offset, |imp| {
            imp.is_glob
        })
    }

    /// Filter ambiguous multi-target `CursorTarget::Path` results by the cursor's Rust syntactic
    /// namespace (type-only positions keep type-ns defs; pure value-expression positions keep
    /// value-ns defs). Never empties `ids` if no element matches the preferred namespace.
    pub(super) fn filter_path_defs_by_syntax_ns(
        &self,
        tree: &SyntaxTree,
        byte_offset: u32,
        ids: &mut Vec<GlobalDefId>,
        overlay: Option<&DirtyOverlay>,
    ) {
        if ids.len() <= 1 {
            return;
        }
        let Some(tid) = tree.find_token_at(byte_offset) else {
            return;
        };
        let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);
        let Some(ps_pos) = ancestors
            .iter()
            .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        else {
            return;
        };
        let Some(&path_nid) = ancestors.get(ps_pos + 1) else {
            return;
        };
        if tree.nodes[path_nid as usize].kind != SyntaxKind::PATH {
            return;
        }
        // Only filter the final segment of a path (prefix segments before `::` are always type/module-ns!).
        let Some(&parent_of_path) = ancestors.get(ps_pos + 2) else {
            return;
        };
        let pk = tree.nodes[parent_of_path as usize].kind;
        if pk == SyntaxKind::PATH {
            // Prefix segment before `::` -> type/module namespace!
            let filtered: Vec<GlobalDefId> = ids
                .iter()
                .copied()
                .filter(|&gid| {
                    self.resolver.def_kind(gid, overlay).is_some_and(|k| {
                        matches!(
                            k,
                            DefKind::Module
                                | DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::Trait
                                | DefKind::TypeAlias
                        )
                    })
                })
                .collect();
            if !filtered.is_empty() {
                *ids = filtered;
            }
            return;
        }
        if matches!(
            pk,
            SyntaxKind::PATH_TYPE
                | SyntaxKind::TYPE_BOUND
                | SyntaxKind::RECORD_EXPR
                | SyntaxKind::RECORD_PAT
        ) {
            let filtered: Vec<GlobalDefId> = ids
                .iter()
                .copied()
                .filter(|&gid| {
                    self.resolver.def_kind(gid, overlay).is_some_and(|k| {
                        matches!(
                            k,
                            DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::Trait
                                | DefKind::TypeAlias
                                | DefKind::Module
                        )
                    })
                })
                .collect();
            if !filtered.is_empty() {
                *ids = filtered;
            }
        } else if pk == SyntaxKind::PATH_EXPR {
            // In Rust, a unit/tuple struct cannot coexist with a same-named fn/const/static in
            // the same scope (E0428), so whenever an explicit value-ns item is present in a
            // `PATH_EXPR`, it strictly wins over type-ns items (like braced `struct Foo {}`).
            let pure_val: Vec<GlobalDefId> = ids
                .iter()
                .copied()
                .filter(|&gid| {
                    self.resolver.def_kind(gid, overlay).is_some_and(|k| {
                        matches!(
                            k,
                            DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant
                        )
                    })
                })
                .collect();
            if !pure_val.is_empty() {
                *ids = pure_val;
            } else {
                let ctor_struct: Vec<GlobalDefId> = ids
                    .iter()
                    .copied()
                    .filter(|&gid| self.resolver.def_kind(gid, overlay) == Some(DefKind::Struct))
                    .collect();
                if !ctor_struct.is_empty() {
                    *ids = ctor_struct;
                }
            }
        }
    }

    /// Resolve a bare `IDENT_PAT` inside `match` / `if let` / `while let` / range patterns when
    /// it actually refers to an in-scope `const`, unit enum `Variant`, or unit `struct` rather
    /// than binding a fresh local variable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_const_or_unit_ident_pat(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        resolved_path: &Path,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<Vec<ResolvedDef>> {
        let tok_id = tree.find_token_at(byte_offset)?;
        let tok = tree.tokens[tok_id as usize];
        if !crate::syntax_tree::is_ident_like(tok.kind) {
            return None;
        }
        let name_nid = tok.parent;
        if name_nid == u32::MAX || tree.nodes[name_nid as usize].kind != SyntaxKind::NAME {
            return None;
        }
        let ident_pat = tree.nodes[name_nid as usize].parent;
        if ident_pat == u32::MAX || tree.nodes[ident_pat as usize].kind != SyntaxKind::IDENT_PAT {
            return None;
        }
        // Any `ref` / `mut` / `@` modifier forces a fresh local binding (never a const/unit pat!).
        for tid in node_child_tokens(tree, ident_pat) {
            if matches!(
                tree.tokens[tid as usize].kind,
                SyntaxKind::REF_KW | SyntaxKind::MUT_KW | SyntaxKind::AT
            ) {
                return None;
            }
        }
        // Only intercept match/if-let/while-let/range/or patterns (not `fn` params or simple `let x = ...`).
        let mut in_refutable_pat = false;
        for anc in tree.ancestors(tree.nodes[ident_pat as usize].parent) {
            match tree.nodes[anc as usize].kind {
                SyntaxKind::MATCH_ARM
                | SyntaxKind::RANGE_PAT
                | SyntaxKind::OR_PAT
                | SyntaxKind::LET_EXPR => {
                    in_refutable_pat = true;
                    break;
                }
                SyntaxKind::PARAM | SyntaxKind::LET_STMT | SyntaxKind::FOR_EXPR => {
                    return None;
                }
                SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR | SyntaxKind::BLOCK_EXPR => break,
                _ => {}
            }
        }
        if !in_refutable_pat {
            return None;
        }
        let name = tree.tok_text(src, tok_id);
        if name == "_" || name.is_empty() {
            return None;
        }

        // 1. Block-local `const` or unit `struct` in enclosing block!
        if let Some((item_nid, kind)) =
            self.lookup_lexical_value_item(tree, crate_id, src, byte_offset, name)
            && kind == SyntaxKind::CONST
            && let Some(rd) =
                self.format_local_item_def(tree, crate_id, src, resolved_path, item_nid, kind)
        {
            return Some(vec![rd]);
        }
        if let Some(LexicalTypeBinding::LocalItem { item_nid, kind, .. }) =
            self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, name)
            && kind == SyntaxKind::STRUCT
            && tree
                .find_child(item_nid, SyntaxKind::RECORD_FIELD_LIST)
                .is_none()
            && tree
                .find_child(item_nid, SyntaxKind::TUPLE_FIELD_LIST)
                .is_none()
            && let Some(rd) =
                self.format_local_item_def(tree, crate_id, src, resolved_path, item_nid, kind)
        {
            return Some(vec![rd]);
        }

        // 2. Module-level or fn-local-use `Const`, `Variant`, or unit `Struct` (strictly non-Fallback!).
        let pat_analysis = CursorAnalysis {
            target: Some(CursorTarget::Path {
                segments: vec![name.to_owned()],
                is_global: false,
            }),
            ident_at_cursor: Some(name.to_owned()),
            cursor_span: Some((tok.byte_start, tok.byte_end)),
            self_type: None,
            enclosing_fn_name: None,
        };
        let res = self.resolve_cursor_target_with_confidence(
            tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            &pat_analysis,
            overlay,
            None,
        );
        if res.confidence == ResolutionConfidence::Fallback || res.defs.is_empty() {
            return None;
        }
        let mut matching: Vec<GlobalDefId> = res
            .defs
            .into_iter()
            .filter(|&gid| match self.resolver.def_kind(gid, overlay) {
                Some(DefKind::Const | DefKind::Variant) => true,
                Some(DefKind::Struct) => {
                    self.resolver.def_info(gid, overlay).is_some_and(|di| {
                        !di.signature.contains('{') && !di.signature.contains('(')
                    }) && !self
                        .resolver
                        .def_children(gid, overlay)
                        .into_iter()
                        .any(|c| self.resolver.def_kind(c, overlay) == Some(DefKind::Field))
                }
                _ => false,
            })
            .collect();
        if matching.is_empty() {
            return None;
        }
        // In Rust (E0428), a unit struct occupies the value namespace and cannot coexist with a
        // same-named `const` or `Variant`, so any coexisting `Struct` must be braced (`struct S {}`).
        if matching.iter().any(|&gid| {
            matches!(
                self.resolver.def_kind(gid, overlay),
                Some(DefKind::Const | DefKind::Variant)
            )
        }) {
            matching.retain(|&gid| {
                matches!(
                    self.resolver.def_kind(gid, overlay),
                    Some(DefKind::Const | DefKind::Variant)
                )
            });
        }
        let mut out = Vec::with_capacity(matching.len());
        for gid in matching {
            if let Some(rd) = self.format_resolved_def_for_goto(gid, overlay, loc_cache) {
                if rd.kind == "struct"
                    && let Some((fsrc, _)) = loc_cache.get_or_load(&rd.location.file)
                    && let Some(raw) = fsrc.get(
                        rd.location.byte_start as usize
                            ..rd.location.byte_start.saturating_add(rd.location.byte_len) as usize,
                    )
                    && (raw.contains('{') || raw.contains('('))
                {
                    continue;
                }
                out.push(rd);
            }
        }
        (!out.is_empty()).then_some(out)
    }

    fn resolve_fn_local_use_path(
        &self,
        tree: &SyntaxTree,
        src: &str,
        scope: NavScopeCtx<'_>,
        byte_offset: u32,
        segs: &[&str],
    ) -> Vec<GlobalDefId> {
        let mut hits = Vec::new();
        let fn_uses = self.collect_active_fn_local_uses(tree, scope.crate_id, src, byte_offset);
        for imp in &fn_uses {
            if imp.local_name() == Some(segs[0]) {
                let mut full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                full.extend_from_slice(&segs[1..]);
                for d in self.resolver.resolve_path_with_overlay(
                    scope.crate_id,
                    scope.from_mod,
                    scope.inline_path,
                    scope.enclosing_item,
                    &full,
                    imp.is_global,
                    0,
                    scope.overlay,
                ) {
                    if !hits.contains(&d) {
                        hits.push(d);
                    }
                }
            }
        }
        if hits.is_empty() {
            let fn_globs =
                self.collect_active_fn_local_glob_uses(tree, scope.crate_id, src, byte_offset);
            for imp in &fn_globs {
                let mut full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                full.extend_from_slice(segs);
                for d in self.resolver.resolve_path_with_overlay(
                    scope.crate_id,
                    scope.from_mod,
                    scope.inline_path,
                    scope.enclosing_item,
                    &full,
                    imp.is_global,
                    0,
                    scope.overlay,
                ) {
                    if !hits.contains(&d) {
                        hits.push(d);
                    }
                }
            }
        }
        hits
    }
}
