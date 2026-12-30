//! Structural code actions (`textDocument/codeAction`), module navigation
//! (`experimental/parentModule`, `experimental/childModules`), and external docs URLs.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rsym_parser::SyntaxKind;
use rsym_store::{DefKind, LineIndex, Visibility, read_file_slice, unpack_kind};
use rustc_hash::FxHashSet;

use crate::cursor::{CursorTarget, analyze_cursor_in_tree};
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{parse_impl_header, strip_raw_ident};
use crate::syntax_tree::{Child, SyntaxTree};
use crate::types::{GlobalDefId, ResolutionConfidence, ResolvedDef};

use super::{ExternalDocsTarget, QuickActionEdit, StructuralAction};
#[cfg(test)]
use super::{folding_ranges_in_source, selection_ranges_in_source, syntax_diagnostics_in_source};

impl NavEngine {
    /// Single-cursor structural Code Actions (`textDocument/codeAction`):
    /// 1. **Auto-import unresolved symbol**: when cursor sits on an unresolved single-segment
    ///    identifier, offers safe visibility-verified `use ...;` imports (up to 5 candidates).
    /// 2. **Fill missing struct fields**: when cursor sits inside a struct literal/pattern
    ///    without `..base`, offers filling all remaining visible fields (refusing external
    ///    `#[non_exhaustive]` or partially-private structs).
    pub fn structural_code_actions_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<StructuralAction> {
        let mut actions = Vec::new();
        let Ok(loaded) = self.resolve_file_overlay(file, src_override, overlay) else {
            return actions;
        };
        let (crate_id, file_id, resolved_path, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &*loaded.src,
            loaded.overlay(),
        );
        if (byte_offset as usize) > src.len() {
            return actions;
        }

        // 1. Fill missing struct fields (lightweight brace scan, zero full-file AST).
        if let Some(act) =
            self.fill_struct_fields_action(crate_id, file_id, src, byte_offset, eff_overlay)
        {
            actions.push(act);
        }

        // 2. Implement missing trait members inside `impl Trait for Type { ... }`.
        if let Some(act) = self.implement_missing_trait_members_action(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        ) {
            actions.push(act);
        }

        // 3. Fill missing match arms inside `match expr { ... }`.
        if let Some(act) = self.fill_match_arms_action(
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            eff_overlay,
        ) {
            actions.push(act);
        }

        // 4. Auto-import unresolved single-segment symbol at cursor.
        self.collect_auto_import_actions(
            crate_id,
            file_id,
            resolved_path,
            src,
            byte_offset,
            eff_overlay,
            &mut actions,
        );

        actions
    }

    fn fill_struct_fields_action(
        &self,
        from_crate: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<StructuralAction> {
        let ctx = crate::completion::detect_record_context_anywhere(src, byte_offset as usize)?;
        if ctx.has_dotdot
            || !ctx.has_closing_brace
            || ctx.close_brace >= src.len()
            || ctx.open_brace >= ctx.close_brace
        {
            return None;
        }
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(from_crate, file_id, byte_offset, overlay)?;
        let segs: Vec<&str> = ctx.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            &inline_path,
            enclosing_item,
            &segs,
            ctx.is_global,
            0,
            overlay,
        );
        let mut target_gid = None;
        for gid in resolved {
            let unwrapped = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            if let Some(info) = self.resolver.def_info(unwrapped, overlay)
                && matches!(info.kind, DefKind::Struct | DefKind::Variant)
            {
                if info.signature.contains("non_exhaustive") {
                    return None;
                }
                target_gid = Some((unwrapped, info));
                break;
            }
        }
        // Build a lightweight ephemeral syntax tree at `open_brace` to classify `RECORD_PAT` vs
        // `RECORD_EXPR` reliably even for nested record patterns (`Some(Foo { a }) =>`,
        // `(Foo { a }, _) =>`) and reuse it if local struct fallback is needed.
        let brace_tree = self.resolver.build_syntax_tree_for_offset(
            from_crate,
            file_id,
            src,
            ctx.open_brace as u32,
            overlay,
        );
        let is_pattern =
            crate::completion::classify_record_brace_is_pattern(&brace_tree, ctx.open_brace)
                .unwrap_or(ctx.is_pattern);

        // Fallback: function-local `struct LocalName { field: Ty, ... }` declared inside the
        // enclosing function body (e.g. `Some(ExtractedDirtyFile { ... })`).
        let (target_name, missing_fields): (String, Vec<String>) =
            if let Some((target_gid, target_info)) = target_gid {
                // Soundness guard: for external crates, `extract.rs` prunes private struct fields.
                // Read the small struct declaration snippet (<= 4 KiB) to verify no private fields or
                // `#[non_exhaustive]` attribute exist before offering a struct-fill edit!
                let target_is_ws = self
                    .world
                    .crates()
                    .get(target_gid.crate_id as usize)
                    .is_some_and(|c| c.is_workspace != 0);
                if target_gid.crate_id != from_crate && !target_is_ws {
                    let shard = self.cache.get_shard(target_gid.crate_id)?;
                    let view = shard.view();
                    let rec = view.defs().get(target_gid.local_def as usize)?;
                    if rec.span_len == 0 || rec.span_len > 4096 {
                        return None;
                    }
                    let fpath = Path::new(view.file_path(rec.file_id));
                    let snippet = read_file_slice(fpath, rec.span_start, rec.span_len).ok()?;
                    if snippet.contains("non_exhaustive") {
                        return None;
                    }
                    let lb = snippet.find('{')?;
                    let rb = snippet.rfind('}')?;
                    if rb <= lb {
                        return None;
                    }
                    let body = &snippet[lb + 1..rb];
                    for line in body.split(',') {
                        let t = line.trim();
                        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") {
                            continue;
                        }
                        let decl = t.lines().map(str::trim).find(|l| {
                            !l.is_empty() && !l.starts_with('#') && !l.starts_with("//")
                        })?;
                        if decl.contains(':')
                            && !decl.starts_with("pub ")
                            && !decl.starts_with("pub(")
                        {
                            return None;
                        }
                    }
                }

                let (target_mod, target_inline): (u32, Vec<String>) =
                    if is_overlay_def(target_gid.local_def) {
                        overlay
                            .and_then(|ov| ov.get_def(target_gid))
                            .map(|(of, odef)| (of.owning_mod, odef.inline_mod_path.clone()))
                            .unwrap_or((MOD_ROOT, Vec::new()))
                    } else {
                        let tm = self
                            .cache
                            .get_shard(target_gid.crate_id)
                            .map(|sh| {
                                crate::resolver::Resolver::def_owner_mod_fast(
                                    &sh.view(),
                                    target_gid.local_def,
                                )
                            })
                            .unwrap_or(MOD_ROOT);
                        (tm, Vec::new())
                    };

                let mut missing: Vec<String> = Vec::new();
                for child in self.resolver.direct_children_fast(target_gid, overlay) {
                    if let Some(fi) = self.resolver.def_info(child, overlay)
                        && fi.kind == DefKind::Field
                        && !fi.name.is_empty()
                    {
                        let visible = self.resolver.item_visible_from(
                            from_crate,
                            from_mod,
                            &inline_path,
                            target_gid.crate_id,
                            target_mod,
                            &target_inline,
                            fi.vis,
                            None,
                            (fi.vis == Visibility::PubIn).then_some(fi.signature.as_str()),
                            overlay,
                        );
                        if !visible {
                            // Any inaccessible field makes the struct non-constructible from this module.
                            return None;
                        }
                        if !ctx.existing_fields.contains(&fi.name) {
                            missing.push(fi.name);
                        }
                    }
                }
                (target_info.name, missing)
            } else if segs.len() == 1 && !ctx.is_global {
                let local_fields = find_local_struct_fields_in_tree(
                    &brace_tree,
                    src,
                    byte_offset,
                    strip_raw_ident(segs[0]),
                )?;
                let missing: Vec<String> = local_fields
                    .into_iter()
                    .filter(|f| !ctx.existing_fields.contains(f))
                    .collect();
                (strip_raw_ident(segs[0]).to_owned(), missing)
            } else {
                return None;
            };
        if missing_fields.is_empty() {
            return None;
        }

        // Format insertion cleanly before closing `}` matching single-line or multi-line style
        // while preserving any trailing inline comment (never appending `,` onto a `// comment`).
        let body = &src[ctx.open_brace + 1..ctx.close_brace];
        let trimmed_body = body.trim();
        let is_multiline = body.contains('\n');
        let line_start = src[..ctx.open_brace].rfind('\n').map_or(0, |i| i + 1);
        let base_indent: String = src[line_start..ctx.open_brace]
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let field_indent = format!("{base_indent}    ");

        let rendered: Vec<String> = missing_fields
            .iter()
            .map(|f| {
                if is_pattern {
                    f.clone()
                } else {
                    format!("{f}: todo!()")
                }
            })
            .collect();

        let (insert_pos, edit_end, new_text) = if trimmed_body.is_empty() {
            let joined = rendered.join(", ");
            (
                (ctx.open_brace + 1) as u32,
                ctx.close_brace as u32,
                if is_multiline {
                    format!(
                        "\n{field_indent}{},\n{base_indent}",
                        rendered.join(&format!(",\n{field_indent}"))
                    )
                } else {
                    format!(" {joined} ")
                },
            )
        } else {
            let inner_lex = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, body);
            let mut last_non_trivia: Option<(SyntaxKind, usize)> = None;
            for i in 0..inner_lex.len() {
                let k = inner_lex.kind(i);
                if !matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                    last_non_trivia = Some((k, inner_lex.text_range(i).end));
                }
            }
            let needs_comma = last_non_trivia
                .is_some_and(|(k, _)| k != SyntaxKind::COMMA && k != SyntaxKind::L_CURLY);
            let last_non_ws = body.trim_end().len();
            if needs_comma {
                let tok_end = last_non_trivia.unwrap().1;
                let after_tok = &body[tok_end..last_non_ws];
                let insert_at = (ctx.open_brace + 1 + tok_end) as u32;
                if is_multiline {
                    if after_tok.trim().is_empty() {
                        (
                            insert_at,
                            (ctx.open_brace + 1 + last_non_ws) as u32,
                            format!(
                                ",\n{field_indent}{},",
                                rendered.join(&format!(",\n{field_indent}"))
                            ),
                        )
                    } else {
                        (
                            insert_at,
                            (ctx.open_brace + 1 + last_non_ws) as u32,
                            format!(
                                ",{after_tok}\n{field_indent}{},",
                                rendered.join(&format!(",\n{field_indent}"))
                            ),
                        )
                    }
                } else {
                    (
                        (ctx.open_brace + 1 + last_non_ws) as u32,
                        (ctx.open_brace + 1 + last_non_ws) as u32,
                        format!(", {}", rendered.join(", ")),
                    )
                }
            } else {
                let insert_at = (ctx.open_brace + 1 + last_non_ws) as u32;
                if is_multiline {
                    (
                        insert_at,
                        insert_at,
                        format!(
                            "\n{field_indent}{},",
                            rendered.join(&format!(",\n{field_indent}"))
                        ),
                    )
                } else {
                    (insert_at, insert_at, format!(" {}", rendered.join(", ")))
                }
            }
        };

        Some(StructuralAction {
            title: format!("Fill missing fields of `{target_name}`"),
            kind: "quickfix",
            edits: vec![QuickActionEdit {
                byte_start: insert_pos,
                byte_end: edit_end,
                new_text,
            }],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_auto_import_actions(
        &self,
        from_crate: u16,
        file_id: u16,
        resolved_path: &Path,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
        out: &mut Vec<StructuralAction>,
    ) {
        let mut tree = SyntaxTree::build_for_offset(src, byte_offset);
        let mut unwrapped_owned: Option<String> = None;
        let mut analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
        if analysis.target.is_none()
            && let Some(unwrapped) = Self::try_unwrap_macro_source_at(&tree, src, byte_offset)
        {
            tree = SyntaxTree::build_for_offset(&unwrapped, byte_offset);
            analysis = analyze_cursor_in_tree(&tree, &unwrapped, byte_offset);
            unwrapped_owned = Some(unwrapped);
        }
        let work_src: &str = unwrapped_owned.as_deref().unwrap_or(src);
        let (segments, is_macro_call) = match analysis.target {
            Some(CursorTarget::Path {
                ref segments,
                is_global: false,
            }) => (segments, false),
            Some(CursorTarget::MacroCall {
                ref segments,
                is_global: false,
            }) => (segments, true),
            _ => return,
        };
        if segments.is_empty() {
            return;
        }
        // Support BOTH single-segment unresolved symbols (`HashMap`, `memchr`) AND the first
        // segment of an unresolved multi-segment path (`fs::remove_file`, `io::Result`).
        let is_multi_seg = segments.len() > 1;
        let ident = strip_raw_ident(&segments[0]);
        if ident.is_empty()
            || matches!(
                ident,
                "self"
                    | "Self"
                    | "super"
                    | "crate"
                    | "bool"
                    | "char"
                    | "str"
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
            )
        {
            return;
        }
        // Locate the exact byte span of `segments[0]` in the `PATH` AST node so multi-segment
        // paths (`fs::remove_file` with cursor on `remove_file`) qualify `fs` rather than
        // overwriting `remove_file` -> `fs::std::fs`!
        let seg0_span: Option<(u32, u32)> = tree.find_token_at(byte_offset).and_then(|tid| {
            let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
            let mut top_path = None;
            for &a in &ancs {
                if tree.nodes[a as usize].kind == SyntaxKind::PATH {
                    top_path = Some(a);
                } else if top_path.is_some() {
                    break;
                }
            }
            let mut cur = top_path?;
            while let Some(inner) = tree.find_child(cur, SyntaxKind::PATH) {
                cur = inner;
            }
            let seg = tree.find_child(cur, SyntaxKind::PATH_SEGMENT)?;
            let tok = tree.first_ident_tok(seg)?;
            let t = tree.tokens[tok as usize];
            Some((t.byte_start, t.byte_end))
        });
        let seg0_offset = seg0_span.map_or(byte_offset, |(s, _)| s);

        // Skip local variables and generic type params (including `T::Item` when `T` is a generic param).
        if (!is_multi_seg
            && crate::locals::resolve_local_in_tree(&tree, work_src, byte_offset).is_some())
            || crate::locals::resolve_generic_type_param_in_tree(&tree, work_src, seg0_offset)
                .is_some()
        {
            return;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(from_crate, file_id, byte_offset, overlay)
        else {
            return;
        };
        // Skip if `segments[0]` is ALREADY resolvable in scope (imported, local item, prelude, or dep crate).
        if !self
            .resolver
            .resolve_path_with_overlay(
                from_crate,
                from_mod,
                &inline_path,
                enclosing_item,
                &[ident],
                false,
                0,
                overlay,
            )
            .is_empty()
        {
            return;
        }

        // Detect syntactic context of `ident` so value-position calls (`memchr(...)`) prefer
        // `DefKind::Fn` over internal `DefKind::Module`, and multi-segment prefixes (`fs::...`)
        // prefer `Module`/`Struct`/`Enum`/`Trait` over `Fn`!
        let ident_end = {
            let mut end = (byte_offset as usize).min(src.len());
            while end < src.len() && !src.is_char_boundary(end) {
                end += 1;
            }
            for ch in src[end..].chars() {
                if ch == '_' || ch.is_alphanumeric() {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            end
        };
        let next_non_ws_ch = src[ident_end..].trim_start().chars().next();
        let is_call_pos = !is_multi_seg && !is_macro_call && next_non_ws_ch == Some('(');
        let is_pascal = ident.chars().next().is_some_and(|c| c.is_uppercase());

        // When the cursor sits directly on the trait head of `impl<...> Trait<...> for SelfTy { fn m ... }`,
        // collect implemented method names so `auto_import` ranks traits that actually define those
        // methods (`tower_service::Service` with `poll_ready`) ahead of colliding traits (`hyper::service::Service`).
        let impl_trait_methods: Vec<String> =
            if !is_multi_seg && !is_macro_call {
                tree.find_token_at(byte_offset)
                    .and_then(|tid| {
                        let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
                        let mut impl_nid = None;
                        for &a in &ancs {
                            match tree.nodes[a as usize].kind {
                                SyntaxKind::GENERIC_ARG_LIST | SyntaxKind::ASSOC_ITEM_LIST => {
                                    return None;
                                }
                                SyntaxKind::IMPL => {
                                    impl_nid = Some(a);
                                    break;
                                }
                                _ => {}
                            }
                        }
                        let impl_nid = impl_nid?;
                        let for_byte = tree.nodes[impl_nid as usize].children.iter().find_map(
                            |ch| match *ch {
                                crate::syntax_tree::Child::Tok(kt)
                                    if tree.tokens[kt as usize].kind == SyntaxKind::FOR_KW =>
                                {
                                    Some(tree.tokens[kt as usize].byte_start)
                                }
                                _ => None,
                            },
                        )?;
                        if byte_offset >= for_byte {
                            return None;
                        }
                        let assoc_list = tree.find_child(impl_nid, SyntaxKind::ASSOC_ITEM_LIST)?;
                        let mut mnames = Vec::new();
                        for cn in tree.child_nodes(assoc_list) {
                            if tree.nodes[cn as usize].kind == SyntaxKind::FN
                                && let Some(nn) = tree.find_child(cn, SyntaxKind::NAME)
                            {
                                let nm = strip_raw_ident(tree.node_text(work_src, nn).trim());
                                if !nm.is_empty() && !mnames.iter().any(|x| x == nm) {
                                    mnames.push(nm.to_owned());
                                }
                            }
                        }
                        Some(mnames)
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        let is_impl_trait_head = !impl_trait_methods.is_empty();

        let line_idx = LineIndex::new(src);
        let mut seen_imports: FxHashSet<String> = FxHashSet::default();
        type ImportRankKey = (u8, u8, u8, usize, u8, usize, String);
        let mut ranked: Vec<(ImportRankKey, StructuralAction)> = Vec::new();
        let num_ws = self.world.header().num_ws_crates;
        let from_is_sysroot = matches!(self.world.crate_name(from_crate), "core" | "alloc" | "std");
        let hits = self.world.lookup_exact_symbol(ident);
        // Filter reachable crates and skip non-importable associated items (`impl` methods/assoc types)
        // BEFORE capping so crates like `tower_service::Service` are never truncated behind dozens of
        // `impl Layer { type Service = ... }` definitions!
        let mut probed = 0usize;
        for (cid, ldef, dkind) in hits.into_iter().filter(|&(cid, _, dkind)| {
            (cid == from_crate || self.world.crate_reaches(cid, from_crate))
                && (!is_impl_trait_head || dkind == DefKind::Trait)
        }) {
            if !matches!(
                dkind,
                DefKind::Struct
                    | DefKind::Enum
                    | DefKind::Trait
                    | DefKind::Union
                    | DefKind::TypeAlias
                    | DefKind::Fn
                    | DefKind::Const
                    | DefKind::Static
                    | DefKind::MacroRules
                    | DefKind::MacroDef
                    | DefKind::Module
            ) {
                continue;
            }
            let gid = GlobalDefId {
                crate_id: cid,
                local_def: ldef,
            };
            // Skip associated items inside `impl` / `trait` blocks (not importable via `use`).
            if matches!(dkind, DefKind::Fn | DefKind::TypeAlias | DefKind::Const)
                && self
                    .resolver
                    .def_info(gid, overlay)
                    .and_then(|i| i.parent_def)
                    .and_then(|p| self.resolver.def_kind(p, overlay))
                    .is_some_and(|pk| matches!(pk, DefKind::Impl | DefKind::Trait))
            {
                continue;
            }
            // Skip unstable sysroot items/modules (e.g. `core::slice::memchr` under `slice_internals`)
            // when suggesting imports in non-sysroot user crates.
            if !from_is_sysroot && matches!(self.world.crate_name(cid), "core" | "alloc" | "std") {
                if self.sysroot_trait_member_stability(gid, overlay).0 {
                    continue;
                }
                if let Some(info) = self.resolver.def_info(gid, overlay)
                    && info.owner_mod != MOD_ROOT
                    && self
                        .sysroot_trait_member_stability(
                            GlobalDefId {
                                crate_id: cid,
                                local_def: info.owner_mod,
                            },
                            overlay,
                        )
                        .0
                {
                    continue;
                }
            }
            probed += 1;
            if probed > 96 {
                break;
            }
            // For multi-segment `fs::remove_file`, pass `offset` anchored at `segments[0]` (or use
            // `compute_auto_import_edit_at_resolved` directly with `ident`) so `flyimport` doesn't
            // mis-redirect the identifier!
            let ai_opt = if is_multi_seg {
                self.compute_auto_import_edit_at_resolved(
                    from_crate,
                    file_id,
                    from_mod,
                    &inline_path,
                    src,
                    byte_offset,
                    gid,
                    ident,
                    overlay,
                )
            } else {
                self.compute_auto_import_edit_at(
                    resolved_path,
                    gid,
                    ident,
                    byte_offset,
                    Some(src),
                    overlay,
                )
            };
            let Some(ai) = ai_opt else {
                continue;
            };

            let trait_impl_rank: u8 = if is_impl_trait_head {
                if dkind != DefKind::Trait {
                    2
                } else if impl_trait_methods.iter().all(|m| {
                    !self
                        .resolver
                        .find_trait_assoc_item(gid, m, true, overlay)
                        .is_empty()
                }) {
                    0
                } else {
                    1
                }
            } else {
                0
            };

            let ns_rank: u8 = if is_macro_call {
                if matches!(dkind, DefKind::MacroRules | DefKind::MacroDef) {
                    0
                } else {
                    3
                }
            } else if is_multi_seg {
                if matches!(
                    dkind,
                    DefKind::Module
                        | DefKind::Struct
                        | DefKind::Enum
                        | DefKind::Trait
                        | DefKind::TypeAlias
                ) {
                    0
                } else {
                    2
                }
            } else if is_call_pos {
                if matches!(dkind, DefKind::Fn | DefKind::Struct | DefKind::Variant) {
                    0
                } else if dkind == DefKind::Module {
                    3
                } else {
                    1
                }
            } else if is_pascal {
                if matches!(
                    dkind,
                    DefKind::Struct
                        | DefKind::Enum
                        | DefKind::Trait
                        | DefKind::TypeAlias
                        | DefKind::Union
                ) {
                    0
                } else {
                    2
                }
            } else if matches!(
                dkind,
                DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Module
            ) {
                0
            } else {
                1
            };

            if let Some(qpath) = ai.qualified_path {
                if !seen_imports.insert(qpath.clone()) {
                    continue;
                }
                let seg_depth = qpath.split("::").count();
                let internal_pen = u8::from(
                    qpath.contains("::arch::")
                        || qpath.contains("::os::")
                        || qpath.contains("::__private::")
                        || qpath.contains("::private::"),
                );
                let (q_start, q_end) = if let Some((s0, e0)) = seg0_span {
                    (s0, e0)
                } else {
                    let mut start = (byte_offset as usize).min(src.len());
                    while start > 0 && !src.is_char_boundary(start) {
                        start -= 1;
                    }
                    while start > 0 {
                        let Some(prev_ch) = src[..start].chars().next_back() else {
                            break;
                        };
                        if prev_ch == '_' || prev_ch.is_alphanumeric() {
                            start -= prev_ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    (start as u32, ident_end as u32)
                };
                let crate_tier: u8 = if qpath.starts_with("crate::")
                    || qpath.starts_with("super::")
                    || qpath.starts_with("self::")
                {
                    0
                } else if u32::from(cid) < num_ws {
                    1
                } else {
                    2
                };
                let qlen = qpath.len();
                let key = (
                    trait_impl_rank,
                    ns_rank,
                    crate_tier,
                    seg_depth,
                    internal_pen,
                    qlen,
                    qpath.clone(),
                );
                ranked.push((
                    key,
                    StructuralAction {
                        title: format!("Qualify as `{qpath}`"),
                        kind: "quickfix",
                        edits: vec![QuickActionEdit {
                            byte_start: q_start,
                            byte_end: q_end,
                            new_text: qpath,
                        }],
                    },
                ));
                continue;
            }
            let display_path = ai
                .new_text
                .trim()
                .trim_start_matches("use ")
                .trim_end_matches(';')
                .trim()
                .to_owned();
            if display_path.is_empty() || !seen_imports.insert(display_path.clone()) {
                continue;
            }
            let seg_depth = display_path.split("::").count();
            let internal_pen = u8::from(
                display_path.contains("::arch::")
                    || display_path.contains("::os::")
                    || display_path.contains("::__private::")
                    || display_path.contains("::private::"),
            );
            let insert_byte = line_idx
                .offset_from_utf16(src, ai.insert_line, ai.insert_col)
                .unwrap_or(src.len() as u32);
            let end_byte = match (ai.replace_end_line, ai.replace_end_col) {
                (Some(el), Some(ec)) => line_idx
                    .offset_from_utf16(src, el, ec)
                    .unwrap_or(insert_byte),
                _ => insert_byte,
            };
            let crate_tier: u8 = if display_path.starts_with("crate::")
                || display_path.starts_with("super::")
                || display_path.starts_with("self::")
            {
                0
            } else if u32::from(cid) < num_ws {
                1
            } else {
                2
            };
            let dlen = display_path.len();
            let key = (
                trait_impl_rank,
                ns_rank,
                crate_tier,
                seg_depth,
                internal_pen,
                dlen,
                display_path.clone(),
            );
            ranked.push((
                key,
                StructuralAction {
                    title: format!("Import `{display_path}`"),
                    kind: "quickfix",
                    edits: vec![QuickActionEdit {
                        byte_start: insert_byte,
                        byte_end: end_byte,
                        new_text: ai.new_text,
                    }],
                },
            ));
        }
        ranked.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, act) in ranked.into_iter().take(5) {
            out.push(act);
        }
    }

    fn implement_missing_trait_members_action(
        &self,
        from_crate: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<StructuralAction> {
        use crate::syntax_tree::Child;

        let tree = self.resolver.build_syntax_tree_for_offset(
            from_crate,
            file_id,
            src,
            byte_offset,
            overlay,
        );
        // Find innermost `IMPL` node covering `byte_offset`.
        let mut impl_node: Option<u32> = None;
        for idx in 0..tree.nodes.len() {
            let n = &tree.nodes[idx];
            if n.kind == SyntaxKind::IMPL
                && n.byte_start <= byte_offset
                && byte_offset <= n.byte_end
                && impl_node.is_none_or(|prev| {
                    let pn = &tree.nodes[prev as usize];
                    (n.byte_end - n.byte_start) < (pn.byte_end - pn.byte_start)
                })
            {
                impl_node = Some(idx as u32);
            }
        }
        let impl_idx = impl_node?;
        let impl_n = &tree.nodes[impl_idx as usize];
        let (impl_s, impl_e) = (impl_n.byte_start as usize, impl_n.byte_end as usize);
        if impl_s >= impl_e || impl_e > src.len() {
            return None;
        }

        // Locate `ASSOC_ITEM_LIST` (`{ ... }`) and `for` keyword inside the `IMPL` header.
        let mut assoc_list: Option<u32> = None;
        let mut for_start: Option<u32> = None;
        let mut trait_type_node: Option<u32> = None;
        for &ch in &impl_n.children {
            match ch {
                Child::Node(cidx) => {
                    let cn = &tree.nodes[cidx as usize];
                    if cn.kind == SyntaxKind::ASSOC_ITEM_LIST {
                        assoc_list = Some(cidx);
                    } else if for_start.is_none() && cn.kind == SyntaxKind::PATH_TYPE {
                        trait_type_node = Some(cidx);
                    }
                }
                Child::Tok(tidx) => {
                    let tok = tree.tokens[tidx as usize];
                    if tok.kind == SyntaxKind::FOR_KW && for_start.is_none() {
                        for_start = Some(tok.byte_start);
                    }
                }
            }
        }
        let _ = for_start?;
        let trait_node_idx = trait_type_node?;
        let assoc_idx = assoc_list?;
        let assoc_n = &tree.nodes[assoc_idx as usize];
        let (open_b, close_b) = (assoc_n.byte_start as usize, assoc_n.byte_end as usize);
        if open_b >= close_b
            || close_b > src.len()
            || !src[open_b..close_b].starts_with('{')
            || !src[open_b..close_b].ends_with('}')
        {
            return None;
        }
        let close_brace = close_b - 1;

        let tn = &tree.nodes[trait_node_idx as usize];
        let trait_raw = src
            .get(tn.byte_start as usize..tn.byte_end as usize)?
            .trim();
        let trait_head = trait_raw.split('<').next()?.trim();
        let is_global = trait_head.starts_with("::");
        let segs: Vec<&str> = trait_head
            .split("::")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if segs.is_empty() {
            return None;
        }

        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(from_crate, file_id, impl_n.byte_start, overlay)?;
        let resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            &inline_path,
            enclosing_item,
            &segs,
            is_global,
            0,
            overlay,
        );
        let trait_gid = resolved.into_iter().find(|&gid| {
            self.resolver
                .def_info(gid, overlay)
                .is_some_and(|i| i.kind == DefKind::Trait)
        })?;

        // Collect names of members already implemented inside this `impl` block.
        let mut implemented: FxHashSet<String> = FxHashSet::default();
        for &ch in &assoc_n.children {
            let Child::Node(item_idx) = ch else {
                continue;
            };
            let item_n = &tree.nodes[item_idx as usize];
            if !matches!(
                item_n.kind,
                SyntaxKind::FN | SyntaxKind::TYPE_ALIAS | SyntaxKind::CONST
            ) {
                continue;
            }
            for &sub in &item_n.children {
                if let Child::Node(sidx) = sub
                    && tree.nodes[sidx as usize].kind == SyntaxKind::NAME
                {
                    let nn = &tree.nodes[sidx as usize];
                    if let Some(name) = src.get(nn.byte_start as usize..nn.byte_end as usize) {
                        implemented.insert(name.trim().to_owned());
                    }
                    break;
                }
            }
        }

        // Collect trait members and classify required vs default.
        let trait_is_sysroot = matches!(
            self.world.crate_name(trait_gid.crate_id),
            "core" | "alloc" | "std"
        );
        let from_is_sysroot = matches!(self.world.crate_name(from_crate), "core" | "alloc" | "std");
        let mut missing_required: Vec<(DefKind, String, String)> = Vec::new();
        let mut missing_default: Vec<(DefKind, String, String)> = Vec::new();
        for child in self.resolver.direct_children_fast(trait_gid, overlay) {
            let Some(info) = self.resolver.def_info(child, overlay) else {
                continue;
            };
            if info.name.is_empty() || implemented.contains(&info.name) {
                continue;
            }
            if !matches!(info.kind, DefKind::Fn | DefKind::TypeAlias | DefKind::Const) {
                continue;
            }
            let (is_unstable, default_body_unstable) = if trait_is_sysroot && !from_is_sysroot {
                self.sysroot_trait_member_stability(child, overlay)
            } else {
                (false, false)
            };
            if is_unstable {
                // Skip unstable sysroot trait methods (e.g. `#[unstable] fn pin_drop` in `core::ops::Drop`)
                // for non-sysroot user crates so generated impls compile on stable Rust.
                continue;
            }
            let has_default_body = !default_body_unstable
                && self.trait_member_has_default_body(child, info.kind, overlay);
            if has_default_body {
                missing_default.push((info.kind, info.name, info.signature));
            } else {
                missing_required.push((info.kind, info.name, info.signature));
            }
        }

        let (title, kind, items) = if !missing_required.is_empty() {
            (
                "Implement missing members".to_owned(),
                "quickfix",
                missing_required,
            )
        } else if !missing_default.is_empty() {
            (
                "Implement default members".to_owned(),
                "refactor",
                missing_default,
            )
        } else {
            return None;
        };

        let line_start = src[..impl_s].rfind('\n').map_or(0, |i| i + 1);
        let base_indent: String = src[line_start..impl_s]
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let item_indent = format!("{base_indent}    ");

        // Build trait generic-parameter -> concrete-argument substitution map (`impl From<u16>`
        // -> `T => "u16"`, `impl TypeFoldable<ArenaInterner<'a>>` -> `I => "ArenaInterner<'a>"`)
        // AND resolve the trait's owning module so out-of-scope / shadowed sibling types (like
        // `fmt::Formatter`, `fmt::Result`, `FallibleTypeFolder`) are qualified cleanly!
        let trait_info = self.resolver.def_info(trait_gid, overlay);
        let trait_sig_str = trait_info.as_ref().map_or("", |i| i.signature.as_str());
        let trait_param_entries = build_trait_impl_param_subst_entries(trait_sig_str, trait_raw);
        let trait_hdr = crate::sig::parse_trait_header(trait_sig_str);
        let trait_short_name = trait_head
            .rsplit("::")
            .next()
            .map(strip_raw_ident)
            .unwrap_or("");
        let (trait_mod, trait_inline_path): (u32, Vec<String>) =
            if is_overlay_def(trait_gid.local_def) {
                overlay
                    .and_then(|ov| ov.get_def(trait_gid))
                    .map_or((MOD_ROOT, Vec::new()), |(of, od)| {
                        (of.owning_mod, od.inline_mod_path.clone())
                    })
            } else {
                let tm = self
                    .cache
                    .get_shard(trait_gid.crate_id)
                    .map(|sh| {
                        crate::resolver::Resolver::def_owner_mod_fast(
                            &sh.view(),
                            trait_gid.local_def,
                        )
                    })
                    .unwrap_or(MOD_ROOT);
                (tm, Vec::new())
            };
        let trait_prefix = trait_head
            .rsplit_once("::")
            .map(|(p, _)| p.trim())
            .filter(|p| !p.is_empty());
        let mut trait_subst = rustc_hash::FxHashMap::default();
        for (pname, raw_val, is_default) in trait_param_entries {
            let eff_val = if is_default {
                self.rewrite_trait_member_sig(
                    &raw_val,
                    &trait_subst,
                    &trait_hdr,
                    trait_gid.crate_id,
                    trait_mod,
                    &trait_inline_path,
                    trait_prefix,
                    from_crate,
                    file_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    overlay,
                )
            } else {
                raw_val
            };
            trait_subst.insert(pname, eff_val);
        }

        let mut rendered = Vec::with_capacity(items.len());
        for (dk, name, sig) in items {
            let clean_sig = sig
                .trim()
                .trim_end_matches(';')
                .trim_end_matches('{')
                .trim();
            let rewritten_sig = self.rewrite_trait_member_sig(
                clean_sig,
                &trait_subst,
                &trait_hdr,
                trait_gid.crate_id,
                trait_mod,
                &trait_inline_path,
                trait_prefix,
                from_crate,
                file_id,
                from_mod,
                &inline_path,
                enclosing_item,
                overlay,
            );
            match dk {
                DefKind::TypeAlias => {
                    let header = extract_type_alias_impl_header(&rewritten_sig, &name);
                    let default_ty = self.choose_assoc_type_placeholder(
                        clean_sig,
                        &rewritten_sig,
                        &name,
                        trait_short_name,
                        impl_idx,
                        &tree,
                        src,
                        trait_gid.crate_id,
                        trait_mod,
                        &trait_inline_path,
                        overlay,
                    )?;
                    rendered.push(format!("{item_indent}{header} = {default_ty};"));
                }
                DefKind::Const => {
                    let lhs = strip_top_level_eq_rhs(&rewritten_sig);
                    rendered.push(format!("{item_indent}{lhs} = todo!();"));
                }
                DefKind::Fn => {
                    let final_sig = refine_rpitit_iter_return(&rewritten_sig);
                    rendered.push(format!(
                        "{item_indent}{final_sig} {{\n{item_indent}    todo!()\n{item_indent}}}"
                    ));
                }
                _ => {}
            }
        }
        if rendered.is_empty() {
            return None;
        }

        let body_inner = &src[open_b + 1..close_brace];
        let new_text = if body_inner.trim().is_empty() {
            format!("\n{}\n{base_indent}", rendered.join("\n\n"))
        } else {
            let prefix = if body_inner.ends_with('\n') {
                "\n"
            } else {
                "\n\n"
            };
            format!("{prefix}{}\n{base_indent}", rendered.join("\n\n"))
        };
        let insert_pos = if body_inner.trim().is_empty() {
            (open_b + 1) as u32
        } else {
            let trimmed_end = open_b + 1 + body_inner.trim_end().len();
            trimmed_end as u32
        };

        Some(StructuralAction {
            title,
            kind,
            edits: vec![QuickActionEdit {
                byte_start: insert_pos,
                byte_end: close_brace as u32,
                new_text,
            }],
        })
    }

    /// Inspect outer stability attributes on a sysroot (`core`/`alloc`/`std`) trait member:
    /// returns `(is_unstable, default_body_unstable)` so `#[unstable(...)]` methods like
    /// `Drop::pin_drop` are omitted and `#[rustc_default_body_unstable(...)]` methods like
    /// `Drop::drop` are treated as required on stable Rust.
    ///
    /// Note: indexed `DefRecord::span_start` starts at the item keyword (`fn`/`type`/`const`),
    /// after outer attributes, whereas overlay spans may include outer attributes; inspect both
    /// the preceding outer-attribute block and any leading attributes inside the span.
    fn sysroot_trait_member_stability(
        &self,
        gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> (bool, bool) {
        const LOOKBACK: u32 = 2048;
        let parts: Option<(String, String)> = if is_overlay_def(gid.local_def) {
            overlay.and_then(|ov| {
                let (of, od) = ov.get_def(gid)?;
                let mut lb = od.span_start.saturating_sub(LOOKBACK) as usize;
                while lb < of.src.len() && !of.src.is_char_boundary(lb) {
                    lb += 1;
                }
                let s = (od.span_start as usize).min(of.src.len());
                let mut ec = od
                    .span_start
                    .saturating_add(od.span_len.min(16 * 1024))
                    .min(of.src.len() as u32) as usize;
                while ec > s && !of.src.is_char_boundary(ec) {
                    ec -= 1;
                }
                Some((of.src.get(lb..s)?.to_owned(), of.src.get(s..ec)?.to_owned()))
            })
        } else {
            self.cache.get_shard(gid.crate_id).and_then(|sh| {
                let view = sh.view();
                let rec = view.defs().get(gid.local_def as usize)?;
                if rec.span_len == 0 {
                    return None;
                }
                let lb = rec.span_start.saturating_sub(LOOKBACK);
                let prefix_len = rec.span_start - lb;
                let head_take = rec.span_len.min(16 * 1024);
                let fpath = Path::new(view.file_path(rec.file_id));
                let raw = read_file_slice(fpath, lb, prefix_len + head_take).ok()?;
                let split = (prefix_len as usize).min(raw.len());
                let mut sc = split;
                while sc > 0 && !raw.is_char_boundary(sc) {
                    sc -= 1;
                }
                Some((raw[..sc].to_owned(), raw[sc..].to_owned()))
            })
        };
        let Some((prefix, head)) = parts else {
            return (false, false);
        };
        scan_outer_stability_attrs(&prefix, &head)
    }

    fn trait_member_has_default_body(
        &self,
        gid: GlobalDefId,
        kind: DefKind,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if kind == DefKind::Fn {
            // For trait methods, even huge (>16 KiB) default bodies end with `}`; read only
            // the tail bytes on disk so size never causes misclassification.
            let tail_opt: Option<String> = if is_overlay_def(gid.local_def) {
                overlay.and_then(|ov| {
                    let (of, od) = ov.get_def(gid)?;
                    let e = od.span_start.saturating_add(od.span_len) as usize;
                    let s = e.saturating_sub(64).max(od.span_start as usize);
                    let mut sc = s;
                    while sc < e && !of.src.is_char_boundary(sc) {
                        sc += 1;
                    }
                    of.src.get(sc..e).map(str::to_owned)
                })
            } else {
                self.cache.get_shard(gid.crate_id).and_then(|sh| {
                    let view = sh.view();
                    let rec = view.defs().get(gid.local_def as usize)?;
                    if rec.span_len == 0 {
                        return None;
                    }
                    let tail_len = rec.span_len.min(64);
                    let tail_start = rec.span_start.saturating_add(rec.span_len - tail_len);
                    let fpath = Path::new(view.file_path(rec.file_id));
                    read_file_slice(fpath, tail_start, tail_len).ok()
                })
            };
            return tail_opt.is_some_and(|t| t.trim_end().ends_with('}'));
        }

        let snippet_opt: Option<String> = if is_overlay_def(gid.local_def) {
            overlay.and_then(|ov| {
                let (of, od) = ov.get_def(gid)?;
                let s = od.span_start as usize;
                let e = od.span_start.saturating_add(od.span_len) as usize;
                of.src.get(s..e).map(str::to_owned)
            })
        } else {
            self.cache.get_shard(gid.crate_id).and_then(|sh| {
                let view = sh.view();
                let rec = view.defs().get(gid.local_def as usize)?;
                if rec.span_len == 0 || rec.span_len > 64 * 1024 {
                    return None;
                }
                let fpath = Path::new(view.file_path(rec.file_id));
                read_file_slice(fpath, rec.span_start, rec.span_len).ok()
            })
        };
        let Some(snippet) = snippet_opt else {
            return false;
        };
        match kind {
            DefKind::TypeAlias | DefKind::Const => {
                // Only treat a top-level `=` AFTER the `type`/`const` keyword (outside
                // `#[doc = "..."]` attributes, `<Item = u8>` bounds, and nested delimiters)
                // as a default value!
                let kw = if kind == DefKind::TypeAlias {
                    SyntaxKind::TYPE_KW
                } else {
                    SyntaxKind::CONST_KW
                };
                has_top_level_default_eq(&snippet, kw)
            }
            _ => false,
        }
    }

    fn fill_match_arms_action(
        &self,
        from_crate: u16,
        file_id: u16,
        resolved_path: &Path,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<StructuralAction> {
        use crate::syntax_tree::Child;

        let tree = self.resolver.build_syntax_tree_for_offset(
            from_crate,
            file_id,
            src,
            byte_offset,
            overlay,
        );
        // Find innermost `MATCH_EXPR` covering `byte_offset`.
        let mut match_node: Option<u32> = None;
        for idx in 0..tree.nodes.len() {
            let n = &tree.nodes[idx];
            if n.kind == SyntaxKind::MATCH_EXPR
                && n.byte_start <= byte_offset
                && byte_offset <= n.byte_end
                && match_node.is_none_or(|prev| {
                    let pn = &tree.nodes[prev as usize];
                    (n.byte_end - n.byte_start) < (pn.byte_end - pn.byte_start)
                })
            {
                match_node = Some(idx as u32);
            }
        }
        let match_idx = match_node?;
        let match_n = &tree.nodes[match_idx as usize];

        let mut scrutinee_node: Option<u32> = None;
        let mut arm_list_node: Option<u32> = None;
        for &ch in &match_n.children {
            let Child::Node(cidx) = ch else {
                continue;
            };
            let ck = tree.nodes[cidx as usize].kind;
            if ck == SyntaxKind::MATCH_ARM_LIST {
                arm_list_node = Some(cidx);
            } else if scrutinee_node.is_none() {
                scrutinee_node = Some(cidx);
            }
        }
        let scrut_idx = scrutinee_node?;
        let arm_list_idx = arm_list_node?;
        let arm_list_n = &tree.nodes[arm_list_idx as usize];
        let (open_b, close_b) = (arm_list_n.byte_start as usize, arm_list_n.byte_end as usize);
        if open_b >= close_b
            || close_b > src.len()
            || !src[open_b..close_b].starts_with('{')
            || !src[open_b..close_b].ends_with('}')
        {
            return None;
        }
        let close_brace = close_b - 1;

        // Inspect existing arms: bail out if wildcard `_` or catch-all binding (`other => ...`)
        // exists, skip guarded arms (`MATCH_GUARD` child, including multi-line guards), and
        // collect covered variant names.
        let mut covered: FxHashSet<String> = FxHashSet::default();
        let mut seen_bare_variants: FxHashSet<String> = FxHashSet::default();
        let mut arm_enum_prefix: Option<String> = None;
        let mut has_bare_variant_arm = false;
        for &ch in &arm_list_n.children {
            let Child::Node(arm_idx) = ch else {
                continue;
            };
            let arm_n = &tree.nodes[arm_idx as usize];
            if arm_n.kind != SyntaxKind::MATCH_ARM {
                continue;
            }
            // Skip guarded arms (`Foo::A if cond => ...`, including multi-line guards).
            let has_guard = arm_n.children.iter().any(|&ac| {
                matches!(ac, Child::Node(c) if tree.nodes[c as usize].kind == SyntaxKind::MATCH_GUARD)
            });
            if has_guard {
                continue;
            }
            // Classify the arm's pattern directly on the parsed `SyntaxTree` AST (`OR_PAT`,
            // `IDENT_PAT`, `WILDCARD_PAT`, `PATH_PAT`, `TUPLE_STRUCT_PAT`, `RECORD_PAT`, etc.).
            let Some(pat_idx) = arm_n.children.iter().find_map(|&ac| match ac {
                Child::Node(c) if tree.nodes[c as usize].kind != SyntaxKind::ATTR => Some(c),
                _ => None,
            }) else {
                continue;
            };
            if collect_match_arm_pattern_branches(
                &tree,
                src,
                pat_idx,
                &mut covered,
                &mut seen_bare_variants,
                &mut arm_enum_prefix,
                &mut has_bare_variant_arm,
            ) {
                return None;
            }
        }

        // Resolve scrutinee enum via Tier 1/2 `goto_type_def_with_overlay` at the semantic probe
        // offset of the scrutinee expression (handles `match x`, `match f(arg)`, `match obj.m(a)`,
        // `match obj.field`, `match &expr`, `match (expr)` without probing argument identifiers!).
        let probe_off = scrutinee_type_probe_offset(&tree, scrut_idx, src);

        let mut enum_gid: Option<GlobalDefId> = None;
        let mut enum_name: Option<String> = None;
        let tdef_src = if overlay.is_some() { Some(src) } else { None };
        if let Ok(tdefs) =
            self.goto_type_def_with_overlay(resolved_path, probe_off, tdef_src, overlay)
        {
            for d in tdefs {
                if d.kind == "enum" && !crate::types::is_synthetic_local_def(d.local_def) {
                    enum_gid = Some(GlobalDefId {
                        crate_id: d.crate_id,
                        local_def: d.local_def,
                    });
                    enum_name = Some(d.name);
                    break;
                }
            }
        }

        // Fallback: if existing arms named `Prefix::Variant`, resolve `Prefix` in scope.
        if enum_gid.is_none()
            && let Some(ref prefix) = arm_enum_prefix
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(from_crate, file_id, match_n.byte_start, overlay)
        {
            let is_global = prefix.starts_with("::");
            let segs: Vec<&str> = prefix
                .split("::")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            for gid in self.resolver.resolve_path_with_overlay(
                from_crate,
                from_mod,
                &inline_path,
                enclosing_item,
                &segs,
                is_global,
                0,
                overlay,
            ) {
                let unwrapped = self
                    .resolver
                    .unwrap_type_alias_with_overlay(gid, 0, overlay);
                if let Some(info) = self.resolver.def_info(unwrapped, overlay)
                    && info.kind == DefKind::Enum
                {
                    enum_gid = Some(unwrapped);
                    enum_name = Some(info.name);
                    break;
                }
            }
        }

        // Fallback: if existing arms used bare prelude variants (`Some`/`None` or `Ok`/`Err`)
        // on a macro scrutinee (e.g. `match futures_util::ready!(...)`), resolve `Option` / `Result`.
        if enum_gid.is_none()
            && has_bare_variant_arm
            && let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(from_crate, file_id, match_n.byte_start, overlay)
        {
            let prelude_enum =
                if seen_bare_variants.contains("Some") || seen_bare_variants.contains("None") {
                    Some("Option")
                } else if seen_bare_variants.contains("Ok") || seen_bare_variants.contains("Err") {
                    Some("Result")
                } else {
                    None
                };
            if let Some(penum) = prelude_enum {
                for gid in self.resolver.resolve_path_with_overlay(
                    from_crate,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &[penum],
                    false,
                    0,
                    overlay,
                ) {
                    let unwrapped = self
                        .resolver
                        .unwrap_type_alias_with_overlay(gid, 0, overlay);
                    if let Some(info) = self.resolver.def_info(unwrapped, overlay)
                        && info.kind == DefKind::Enum
                    {
                        enum_gid = Some(unwrapped);
                        enum_name = Some(info.name);
                        break;
                    }
                }
            }
        }

        // If `match` initializes an unannotated `let x = match ...;` whose existing arms all
        // diverge and `x` is only shared-borrowed (`&x`) into an unsized DST parameter (`&str`,
        // `&Path`, `&OsStr`, `&CStr`, `&[T]`), emit `{ let v: &_ = todo!(); v }` instead of bare
        // `todo!()` so rustc does not unify `x: str` (`E0277: str is not Sized`).
        let arm_body = if self.match_let_binding_needs_sized_ref_placeholder(
            &tree,
            resolved_path,
            src,
            match_idx,
            arm_list_idx,
            overlay,
        ) {
            "{ let v: &_ = todo!(); v }"
        } else {
            "todo!()"
        };

        // Fallback: function-local `enum State { ... }` declared inside the enclosing fn body.
        let mut missing_arms: Vec<String> = Vec::new();
        if let Some(enum_gid) = enum_gid {
            let enum_info = self.resolver.def_info(enum_gid, overlay)?;
            let raw_enum_name = enum_name.unwrap_or_else(|| enum_info.name.clone());
            // Choose a scope-valid qualifier:
            //  1. If existing arms used `Prefix::Variant`, reuse `Prefix`.
            //  2. If existing arms used bare variants (`use Enum::*;`, `Some`/`None`), emit bare variants!
            //  3. If bare `EnumName` resolves to `enum_gid` in current scope, emit `EnumName::Variant`.
            //  4. Otherwise compute an accessible qualified path (`crate::...` / `dep::...`) so the
            //     generated match arm compiles cleanly without `E0433: cannot find type`!
            let qualifier_opt: Option<String> = if let Some(p) = arm_enum_prefix {
                Some(p)
            } else if has_bare_variant_arm {
                None
            } else if let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(from_crate, file_id, match_n.byte_start, overlay)
            {
                let bare_in_scope = self
                    .resolver
                    .resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &[raw_enum_name.as_str()],
                        false,
                        0,
                        overlay,
                    )
                    .into_iter()
                    .any(|g| {
                        self.resolver.unwrap_type_alias_with_overlay(g, 0, overlay) == enum_gid
                    });
                if bare_in_scope {
                    Some(raw_enum_name)
                } else {
                    self.accessible_path_for_def_in_scope(
                        from_crate,
                        file_id,
                        from_mod,
                        &inline_path,
                        enum_gid,
                        &raw_enum_name,
                        overlay,
                    )
                    .or(Some(raw_enum_name))
                }
            } else {
                Some(raw_enum_name)
            };

            for child in self.resolver.direct_children_fast(enum_gid, overlay) {
                let Some(vi) = self.resolver.def_info(child, overlay) else {
                    continue;
                };
                if vi.kind != DefKind::Variant || vi.name.is_empty() || covered.contains(&vi.name) {
                    continue;
                }
                // `extract.rs` & `overlay.rs` stop variant signatures before `{`, storing struct
                // variant fields as `DefKind::Field` children! Check BOTH signature AND children
                // (plus snippet fallback for external pruned variants) so struct variants never
                // emit unit patterns (`E0533`)!
                let is_struct_variant = vi.signature.contains('{')
                    || self
                        .resolver
                        .direct_children_fast(child, overlay)
                        .iter()
                        .any(|&fc| {
                            self.resolver
                                .def_info(fc, overlay)
                                .is_some_and(|fi| fi.kind == DefKind::Field)
                        })
                    || self.variant_snippet_has_braces(child, overlay);
                let is_tuple_variant = !is_struct_variant && vi.signature.contains('(');
                let vhead = match &qualifier_opt {
                    Some(q) => format!("{q}::{}", vi.name),
                    None => vi.name.clone(),
                };
                let pat = if is_struct_variant {
                    format!("{vhead} {{ .. }} => {arm_body},")
                } else if is_tuple_variant {
                    format!("{vhead}(..) => {arm_body},")
                } else {
                    format!("{vhead} => {arm_body},")
                };
                missing_arms.push(pat);
            }
            if enum_info.signature.contains("non_exhaustive") && enum_gid.crate_id != from_crate {
                missing_arms.push(format!("_ => {arm_body},"));
            }
        } else if let Some(ref prefix) = arm_enum_prefix
            && !prefix.contains("::")
            && let Some(local_variants) =
                find_local_enum_variants_in_tree(&tree, src, match_n.byte_start, prefix)
        {
            for (vname, is_struct, is_tuple) in local_variants {
                if covered.contains(&vname) {
                    continue;
                }
                let pat = if is_struct {
                    format!("{prefix}::{vname} {{ .. }} => {arm_body},")
                } else if is_tuple {
                    format!("{prefix}::{vname}(..) => {arm_body},")
                } else {
                    format!("{prefix}::{vname} => {arm_body},")
                };
                missing_arms.push(pat);
            }
        } else {
            return None;
        }
        if missing_arms.is_empty() {
            return None;
        }

        let match_s = match_n.byte_start as usize;
        let line_start = src[..match_s].rfind('\n').map_or(0, |i| i + 1);
        let base_indent: String = src[line_start..match_s]
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let arm_indent = format!("{base_indent}    ");
        let rendered: Vec<String> = missing_arms
            .into_iter()
            .map(|a| format!("{arm_indent}{a}"))
            .collect();

        let body_inner = &src[open_b + 1..close_brace];
        let (insert_pos, new_text) = if body_inner.trim().is_empty() {
            (
                (open_b + 1) as u32,
                format!("\n{}\n{base_indent}", rendered.join("\n")),
            )
        } else {
            // Check whether the last existing arm needs a separating `,` before appending new arms
            // (e.g. `Color::Red => 1` without a trailing comma).
            let inner_lex =
                rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, body_inner);
            let mut last_non_trivia: Option<(SyntaxKind, usize)> = None;
            for i in 0..inner_lex.len() {
                let k = inner_lex.kind(i);
                if !matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                    last_non_trivia = Some((k, inner_lex.text_range(i).end));
                }
            }
            let needs_comma = last_non_trivia
                .is_some_and(|(k, _)| !matches!(k, SyntaxKind::COMMA | SyntaxKind::R_CURLY));
            let trimmed_end = open_b + 1 + body_inner.trim_end().len();
            if needs_comma {
                let tok_end = last_non_trivia.unwrap().1;
                let after_tok = &body_inner[tok_end..body_inner.trim_end().len()];
                if after_tok.trim().is_empty() {
                    (
                        (open_b + 1 + tok_end) as u32,
                        format!(",\n{}\n{base_indent}", rendered.join("\n")),
                    )
                } else {
                    // Preserve any trailing inline comment on the last arm (`Color::Red => 1 // note`).
                    (
                        (open_b + 1 + tok_end) as u32,
                        format!(",{after_tok}\n{}\n{base_indent}", rendered.join("\n")),
                    )
                }
            } else {
                (
                    trimmed_end as u32,
                    format!("\n{}\n{base_indent}", rendered.join("\n")),
                )
            }
        };

        Some(StructuralAction {
            title: "Fill match arms".to_owned(),
            kind: "quickfix",
            edits: vec![QuickActionEdit {
                byte_start: insert_pos,
                byte_end: close_brace as u32,
                new_text,
            }],
        })
    }

    /// Resolve `experimental/parentModule`:
    /// - Inside an inline `mod child { ... }`, returns that inline `mod child` declaration.
    /// - At top-level of an out-of-line module file (`foo.rs`), returns its `mod foo;` declaration
    ///   in the parent module file (`lib.rs`).
    pub fn parent_module_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ResolvedDef>> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, resolved_path, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &*loaded.src,
            loaded.overlay(),
        );

        // 1. Check whether `byte_offset` sits inside an inline `mod inner { ... }` in this file.
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        );
        if let Some(tid) = tree.find_token_at(byte_offset) {
            let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);
            if let Some(&mod_nid) = ancestors
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
                && let Some(name_node) = tree.find_child(mod_nid, SyntaxKind::NAME)
                && let Some(ntok) = tree.first_ident_tok(name_node)
            {
                let mnode = &tree.nodes[mod_nid as usize];
                let tok = tree.tokens[ntok as usize];
                let mname = strip_raw_ident(tree.raw_tok_text(src, ntok)).to_owned();
                // If cursor is on the inline `mod` header itself, jump up to its parent;
                // if cursor is inside the `{ ... }` item list, return this `mod` declaration!
                if let Some(item_list) = tree.find_child(mod_nid, SyntaxKind::ITEM_LIST) {
                    let il = &tree.nodes[item_list as usize];
                    if byte_offset >= il.byte_start && byte_offset <= il.byte_end {
                        let idx = LineIndex::new(src);
                        let (line, col) = idx.line_col(tok.byte_start);
                        let (end_line, end_col) = idx.line_col(tok.byte_end);
                        return Ok(vec![ResolvedDef {
                            crate_name: self.world.crate_name(crate_id).to_owned(),
                            crate_id,
                            local_def: u32::MAX - 2,
                            name: mname,
                            kind: "mod".to_owned(),
                            visibility: "private".to_owned(),
                            signature: src
                                .get(
                                    (mnode.byte_start as usize).min(src.len())
                                        ..(il.byte_start as usize).min(src.len()),
                                )
                                .unwrap_or("")
                                .trim()
                                .to_owned(),
                            module_path: "crate".to_owned(),
                            location: crate::types::Location {
                                file: resolved_path.to_string_lossy().into_owned(),
                                line,
                                col,
                                end_line,
                                end_col,
                                byte_start: tok.byte_start,
                                byte_len: tok.byte_end.saturating_sub(tok.byte_start),
                            },
                        }]);
                    }
                }
            }
        }

        // 2. Otherwise, look up the `mod foo;` declaration that owns this file in `CrateModTree`.
        let Some(mt) = self.resolver.get_mod_tree(crate_id) else {
            return Ok(Vec::new());
        };
        let Some(&owner_mod) = mt.file_to_mod.get(file_id as usize) else {
            return Ok(Vec::new());
        };
        if owner_mod == MOD_ROOT {
            return Ok(Vec::new());
        }
        let mod_gid = GlobalDefId {
            crate_id,
            local_def: owner_mod,
        };
        if let Some(rd) = self.format_resolved_def(mod_gid, eff_overlay, loc_cache) {
            return Ok(vec![rd]);
        }
        Ok(Vec::new())
    }

    /// Resolve `experimental/childModules`: returns direct child `mod` declarations of the
    /// module at `byte_offset` (or the `mod foo;` targeted by cursor).
    pub fn child_modules_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<ResolvedDef>> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &*loaded.src,
            loaded.overlay(),
        );

        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        );
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);

        // If cursor sits directly on a `mod foo;` / module path, target THAT module; otherwise
        // target the module enclosing `byte_offset`.
        let mut target_mod: Option<(u16, u32)> = None;
        if analysis.target.is_some() {
            let res = self.resolve_cursor_target_with_confidence(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                &analysis,
                eff_overlay,
                None,
            );
            if matches!(
                res.confidence,
                ResolutionConfidence::Exact | ResolutionConfidence::Inferred
            ) && let Some(gid) = res.defs.into_iter().next()
                && (gid.local_def == MOD_ROOT
                    || self
                        .resolver
                        .def_info(gid, eff_overlay)
                        .is_some_and(|i| i.kind == DefKind::Module))
            {
                target_mod = Some((gid.crate_id, gid.local_def));
            }
        }
        let (mod_crate, parent_mod) = match target_mod {
            Some(pair) => pair,
            None => {
                let Some((m, _, _)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, eff_overlay)
                else {
                    return Ok(Vec::new());
                };
                (crate_id, m)
            }
        };

        let Some(mt) = self.resolver.get_mod_tree(mod_crate) else {
            return Ok(Vec::new());
        };
        let Some(shard) = self.cache.get_shard(mod_crate) else {
            return Ok(Vec::new());
        };
        let view = shard.view();
        let sdefs = view.defs();

        let mut child_ids: Vec<u32> = mt
            .mod_parent
            .iter()
            .filter_map(|(&child_mod, &pmod)| {
                if pmod == parent_mod
                    && child_mod != MOD_ROOT
                    && sdefs
                        .get(child_mod as usize)
                        .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                {
                    Some(child_mod)
                } else {
                    None
                }
            })
            .collect();
        child_ids.sort_unstable();
        child_ids.dedup();

        let mut out = Vec::with_capacity(child_ids.len());
        for cm in child_ids {
            if let Some(rd) = self.format_resolved_def(
                GlobalDefId {
                    crate_id: mod_crate,
                    local_def: cm,
                },
                eff_overlay,
                loc_cache,
            ) {
                out.push(rd);
            }
        }
        Ok(out)
    }

    /// Resolve `experimental/externalDocs`: builds `(web_url, local_url)` for the resolved
    /// symbol under `byte_offset` (`doc.rust-lang.org/stable/...` for stdlib, `docs.rs/<crate>/<ver>/...`
    /// for Cargo packages with known version).
    pub fn external_docs_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Option<ExternalDocsTarget>> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &*loaded.src,
            loaded.overlay(),
        );
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        );
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
        let res = self.resolve_cursor_target_with_confidence(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            &analysis,
            eff_overlay,
            None,
        );
        if !matches!(
            res.confidence,
            ResolutionConfidence::Exact | ResolutionConfidence::Inferred
        ) {
            return Ok(None);
        }
        let Some(gid) = res.defs.into_iter().next() else {
            return Ok(None);
        };
        let Some(rd) = self.format_resolved_def(gid, eff_overlay, loc_cache) else {
            return Ok(None);
        };

        let crate_name = rd.crate_name.as_str();
        let is_sysroot = matches!(crate_name, "core" | "alloc" | "std" | "proc_macro" | "test");
        let mod_rel = rd
            .module_path
            .strip_prefix("crate::")
            .or_else(|| (rd.module_path != "crate").then_some(rd.module_path.as_str()))
            .unwrap_or("");
        let mod_slashes = if mod_rel.is_empty() {
            String::new()
        } else {
            format!("{}/", mod_rel.replace("::", "/"))
        };

        // Determine page + optional `#anchor` (methods/assoc items link to parent struct/enum/trait!).
        let mut page_opt: Option<(String, Option<String>)> = None;
        if !is_overlay_def(gid.local_def)
            && gid.local_def != MOD_ROOT
            && let Some(info) = self.resolver.def_info(gid, eff_overlay)
            && let Some(pid) = info.parent_def
            && let Some(pinfo) = self.resolver.def_info(pid, eff_overlay)
        {
            match pinfo.kind {
                DefKind::Impl => {
                    let hdr = parse_impl_header(&pinfo.signature);
                    if !hdr.self_type_head.is_empty() {
                        let self_kind = self
                            .world
                            .lookup_exact_symbol(&hdr.self_type_head)
                            .into_iter()
                            .find_map(|(c, _, k)| {
                                (c == gid.crate_id
                                    && matches!(
                                        k,
                                        DefKind::Struct | DefKind::Enum | DefKind::Union
                                    ))
                                .then_some(k)
                            })
                            .unwrap_or(DefKind::Struct);
                        let pfx = rustdoc_kind_prefix(self_kind.as_str());
                        let anchor_pfx = match rd.kind.as_str() {
                            "fn" => "method",
                            "const" => "associatedconstant",
                            "type" => "associatedtype",
                            _ => "method",
                        };
                        page_opt = Some((
                            format!("{pfx}.{}.html", hdr.self_type_head),
                            Some(format!("{anchor_pfx}.{}", rd.name)),
                        ));
                    }
                }
                DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union => {
                    let pfx = rustdoc_kind_prefix(pinfo.kind.as_str());
                    let anchor_pfx = match rd.kind.as_str() {
                        "fn" => "tymethod",
                        "field" => "structfield",
                        "variant" => "variant",
                        "const" => "associatedconstant",
                        "type" => "associatedtype",
                        _ => "method",
                    };
                    page_opt = Some((
                        format!("{pfx}.{}.html", pinfo.name),
                        Some(format!("{anchor_pfx}.{}", rd.name)),
                    ));
                }
                _ => {}
            }
        }

        let (page, anchor) = page_opt.unwrap_or_else(|| {
            if rd.kind == "mod" || rd.kind == "crate" {
                if rd.kind == "mod" && !rd.name.is_empty() {
                    (format!("{}/index.html", rd.name), None)
                } else {
                    ("index.html".to_owned(), None)
                }
            } else {
                let pfx = rustdoc_kind_prefix(&rd.kind);
                (format!("{pfx}.{}.html", rd.name), None)
            }
        });
        let frag = anchor.map_or_else(String::new, |a| format!("#{a}"));

        let web = if is_sysroot {
            Some(format!(
                "https://doc.rust-lang.org/stable/{crate_name}/{mod_slashes}{page}{frag}"
            ))
        } else {
            find_crate_version_for_file(Path::new(&rd.location.file)).map(|ver| {
                format!("https://docs.rs/{crate_name}/{ver}/{crate_name}/{mod_slashes}{page}{frag}")
            })
        };

        let local = if is_sysroot {
            // Map `<sysroot>/lib/rustlib/src/rust/library/...` -> `<sysroot>/share/doc/rust/html/<crate>/<mod><page>`.
            rd.location
                .file
                .split_once("/lib/rustlib/")
                .map(|(sysroot_prefix, _)| {
                    Path::new(sysroot_prefix)
                        .join("share/doc/rust/html")
                        .join(crate_name)
                        .join(&mod_slashes)
                        .join(&page)
                })
                .filter(|p| p.is_file())
                .map(|p| (p, frag.clone()))
        } else {
            let target_dir = std::env::var_os("CARGO_TARGET_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| Path::new(self.workspace_root()).join("target"));
            let doc_root = target_dir
                .join("doc")
                .join(crate_name)
                .join(&mod_slashes)
                .join(&page);
            Some((doc_root, frag))
        };

        if web.is_none() && local.is_none() {
            return Ok(None);
        }
        Ok(Some(ExternalDocsTarget { web, local }))
    }

    fn variant_snippet_has_braces(&self, gid: GlobalDefId, overlay: Option<&DirtyOverlay>) -> bool {
        if is_overlay_def(gid.local_def) {
            return overlay.is_some_and(|ov| {
                ov.get_def(gid).is_some_and(|(of, od)| {
                    let s = od.span_start as usize;
                    let e = od.span_start.saturating_add(od.span_len) as usize;
                    of.src.get(s..e).is_some_and(|sl| sl.contains('{'))
                })
            });
        }
        let Some(sh) = self.cache.get_shard(gid.crate_id) else {
            return false;
        };
        let view = sh.view();
        let Some(rec) = view.defs().get(gid.local_def as usize) else {
            return false;
        };
        if rec.span_len == 0 || rec.span_len > 4096 {
            return false;
        }
        let fpath = Path::new(view.file_path(rec.file_id));
        read_file_slice(fpath, rec.span_start, rec.span_len)
            .ok()
            .is_some_and(|sl| sl.contains('{'))
    }

    /// Rewrite a trait member's signature for insertion inside `impl <TraitPath> for <SelfTy>`:
    /// 1. Substitutes trait generic type/const parameters (`impl From<u16>` -> `T => u16`),
    ///    preserving any method-own generic parameter that shadows a trait parameter.
    /// 2. Qualifies types/traits from the trait's owning module that are missing or shadowed in
    ///    the impl's scope (e.g. `Formatter` -> `fmt::Formatter`, `Result` -> `fmt::Result`,
    ///    `FallibleTypeFolder` -> `rustc_type_ir::FallibleTypeFolder`).
    #[allow(clippy::too_many_arguments)]
    fn rewrite_trait_member_sig(
        &self,
        clean_sig: &str,
        trait_subst: &rustc_hash::FxHashMap<String, String>,
        trait_hdr: &crate::sig::ParsedTraitHeader,
        trait_crate: u16,
        trait_mod: u32,
        trait_inline_path: &[String],
        trait_prefix: Option<&str>,
        from_crate: u16,
        file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        overlay: Option<&DirtyOverlay>,
    ) -> String {
        let method_own_params = extract_member_own_generic_params(clean_sig);
        let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, clean_sig);
        let mut out = String::with_capacity(clean_sig.len() + 32);
        let mut paren_depth = 0i32;
        let mut after_where = false;
        let mut prev_non_trivia: Option<SyntaxKind> = None;
        let mut prev2_non_trivia: Option<SyntaxKind> = None;

        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            let txt = lexed.text(i);
            if matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                out.push_str(txt);
                continue;
            }
            match k {
                SyntaxKind::L_PAREN => paren_depth += 1,
                SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
                SyntaxKind::WHERE_KW => after_where = true,
                _ => {}
            }

            if k == SyntaxKind::IDENT {
                let ident = strip_raw_ident(txt);
                // Note: `LexedStr` lexes `::` as two adjacent `COLON` tokens (not `COLON2`).
                let is_after_colon2 = prev_non_trivia == Some(SyntaxKind::COLON2)
                    || (prev_non_trivia == Some(SyntaxKind::COLON)
                        && prev2_non_trivia == Some(SyntaxKind::COLON));
                let preceded_by_path_or_kw = is_after_colon2
                    || matches!(
                        prev_non_trivia,
                        Some(
                            SyntaxKind::DOT
                                | SyntaxKind::FN_KW
                                | SyntaxKind::TYPE_KW
                                | SyntaxKind::CONST_KW
                                | SyntaxKind::LIFETIME_IDENT
                        )
                    );
                // Look ahead to the next non-trivia token to skip parameter names (`f: &mut ...`)
                // and associated-type binding LHS (`Output = ...`).
                let mut next_non_trivia: Option<SyntaxKind> = None;
                let mut next2_non_trivia: Option<SyntaxKind> = None;
                for j in (i + 1)..lexed.len() {
                    let nk = lexed.kind(j);
                    if !matches!(nk, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                        if next_non_trivia.is_none() {
                            next_non_trivia = Some(nk);
                        } else {
                            next2_non_trivia = Some(nk);
                            break;
                        }
                    }
                }
                let is_colon2_ahead = next_non_trivia == Some(SyntaxKind::COLON)
                    && next2_non_trivia == Some(SyntaxKind::COLON);
                let is_single_colon_ahead =
                    next_non_trivia == Some(SyntaxKind::COLON) && !is_colon2_ahead;
                let is_param_name = paren_depth > 0 && !after_where && is_single_colon_ahead;
                let is_assoc_eq_lhs = next_non_trivia == Some(SyntaxKind::EQ);

                let is_builtin_or_self = matches!(
                    ident,
                    "Self"
                        | "self"
                        | "super"
                        | "crate"
                        | "bool"
                        | "char"
                        | "str"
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
                        | "Sized"
                        | "Send"
                        | "Sync"
                        | "Unpin"
                        | "Copy"
                        | "Clone"
                );

                if !preceded_by_path_or_kw
                    && !is_param_name
                    && !is_assoc_eq_lhs
                    && !is_builtin_or_self
                    && !method_own_params.contains(ident)
                {
                    if let Some(sub) = trait_subst.get(ident) {
                        // When substituting a trait generic parameter `I` in `I::Assoc` with a
                        // concrete type `ConcreteTy` (not already inside `<... as ...>`), qualify
                        // as `<ConcreteTy as BoundTrait>::Assoc` to prevent `rustc E0223`
                        // (`ambiguous associated type`)!
                        let mut emitted_qualified = false;
                        if is_colon2_ahead
                            && prev_non_trivia != Some(SyntaxKind::L_ANGLE)
                            && !sub.starts_with('<')
                        {
                            // Peek the associated item identifier immediately after `::`.
                            let mut seen_colons = 0u8;
                            let mut assoc_ident: Option<&str> = None;
                            for j in (i + 1)..lexed.len() {
                                let nk = lexed.kind(j);
                                if matches!(nk, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                                    continue;
                                }
                                if seen_colons < 2 && nk == SyntaxKind::COLON {
                                    seen_colons += 1;
                                } else if seen_colons == 2 && nk == SyntaxKind::IDENT {
                                    assoc_ident = Some(strip_raw_ident(lexed.text(j)));
                                    break;
                                } else {
                                    break;
                                }
                            }
                            let mut param_bounds: Vec<&crate::sig::ParsedTraitBound> = Vec::new();
                            for gp in &trait_hdr.generics.type_params {
                                if strip_raw_ident(&gp.name) == ident {
                                    param_bounds.extend(gp.bounds.iter());
                                }
                            }
                            for wp in &trait_hdr.generics.where_preds {
                                if wp.bounded_ty.path.len() == 1
                                    && !wp.bounded_ty.is_global
                                    && strip_raw_ident(&wp.bounded_ty.path[0]) == ident
                                {
                                    param_bounds.extend(wp.bounds.iter());
                                }
                            }
                            let mut chosen_bound: Option<(GlobalDefId, String)> = None;
                            let mut fallback_bound: Option<(GlobalDefId, String)> = None;
                            for b in param_bounds {
                                let Some(bhead) = b.head_name() else {
                                    continue;
                                };
                                if matches!(
                                    bhead,
                                    "Sized"
                                        | "Send"
                                        | "Sync"
                                        | "Unpin"
                                        | "Copy"
                                        | "Clone"
                                        | "Debug"
                                        | "PartialEq"
                                        | "Eq"
                                        | "PartialOrd"
                                        | "Ord"
                                        | "Hash"
                                        | "Default"
                                ) {
                                    continue;
                                }
                                let bsegs: Vec<&str> =
                                    b.trait_path.iter().map(String::as_str).collect();
                                let b_res = self.resolver.resolve_path_with_overlay(
                                    trait_crate,
                                    trait_mod,
                                    trait_inline_path,
                                    None,
                                    &bsegs,
                                    b.is_global,
                                    0,
                                    overlay,
                                );
                                let Some(bgid) = b_res.into_iter().find_map(|d| {
                                    let u =
                                        self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
                                    (self.resolver.def_kind(u, overlay) == Some(DefKind::Trait))
                                        .then_some(u)
                                }) else {
                                    continue;
                                };
                                let bname = self
                                    .resolver
                                    .def_info(bgid, overlay)
                                    .map(|di| di.name)
                                    .unwrap_or_else(|| bhead.to_owned());
                                let has_assoc = assoc_ident.is_some_and(|an| {
                                    self.resolver
                                        .direct_children_fast(bgid, overlay)
                                        .into_iter()
                                        .any(|ch| {
                                            self.resolver.def_info(ch, overlay).is_some_and(|ci| {
                                                ci.kind == DefKind::TypeAlias
                                                    && strip_raw_ident(&ci.name) == an
                                            })
                                        })
                                });
                                if has_assoc {
                                    chosen_bound = Some((bgid, bname));
                                    break;
                                }
                                if fallback_bound.is_none() {
                                    fallback_bound = Some((bgid, bname));
                                }
                            }
                            if let Some((bgid, bname)) = chosen_bound.or(fallback_bound) {
                                let impl_res = self.resolver.resolve_path_with_overlay(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &[bname.as_str()],
                                    false,
                                    0,
                                    overlay,
                                );
                                let same_short = impl_res.iter().any(|&g| {
                                    self.resolver.unwrap_type_alias_with_overlay(g, 0, overlay)
                                        == bgid
                                });
                                let bound_path = if same_short {
                                    Some(bname)
                                } else {
                                    self.accessible_path_for_def_in_scope(
                                        from_crate,
                                        file_id,
                                        from_mod,
                                        inline_path,
                                        bgid,
                                        &bname,
                                        overlay,
                                    )
                                };
                                if let Some(bp) = bound_path {
                                    out.push('<');
                                    out.push_str(sub);
                                    out.push_str(" as ");
                                    out.push_str(&bp);
                                    out.push('>');
                                    emitted_qualified = true;
                                }
                            }
                        }
                        if !emitted_qualified {
                            out.push_str(sub);
                        }
                        prev2_non_trivia = prev_non_trivia;
                        prev_non_trivia = Some(k);
                        continue;
                    }
                    // Check whether `ident` names a type/trait/alias/module in the trait's own
                    // module that is missing or shadowed in the impl's module!
                    let trait_res = self.resolver.resolve_path_with_overlay(
                        trait_crate,
                        trait_mod,
                        trait_inline_path,
                        None,
                        &[ident],
                        false,
                        0,
                        overlay,
                    );
                    if let Some((trait_sym_gid, trait_sym_is_alias)) =
                        trait_res.into_iter().find_map(|g| {
                            self.resolver.def_info(g, overlay).and_then(|di| {
                                matches!(
                                    di.kind,
                                    DefKind::Struct
                                        | DefKind::Enum
                                        | DefKind::Union
                                        | DefKind::Trait
                                        | DefKind::TypeAlias
                                        | DefKind::Module
                                )
                                .then_some((g, di.kind == DefKind::TypeAlias))
                            })
                        })
                    {
                        let trait_canon = if trait_sym_is_alias {
                            trait_sym_gid
                        } else {
                            self.resolver
                                .unwrap_type_alias_with_overlay(trait_sym_gid, 0, overlay)
                        };
                        let impl_res = self.resolver.resolve_path_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &[ident],
                            false,
                            0,
                            overlay,
                        );
                        // Never equate a type alias (like `fmt::Result = result::Result<(), Error>`)
                        // with its unwrapped underlying enum (`prelude::Result<T, E>`): they have
                        // different arities!
                        let same_in_impl = impl_res.iter().any(|&g| {
                            g == trait_sym_gid
                                || (!trait_sym_is_alias
                                    && self.resolver.unwrap_type_alias_with_overlay(g, 0, overlay)
                                        == trait_canon)
                        });
                        if !same_in_impl {
                            let mut qualified: Option<String> = None;
                            // Prefer `{trait_prefix}::{ident}` (e.g. `fmt::Formatter`, `std::fmt::Result`).
                            if let Some(pref) = trait_prefix {
                                let is_g = pref.starts_with("::");
                                let mut segs: Vec<&str> = pref
                                    .trim_start_matches("::")
                                    .split("::")
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .collect();
                                segs.push(ident);
                                let pref_res = self.resolver.resolve_path_with_overlay(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &segs,
                                    is_g,
                                    0,
                                    overlay,
                                );
                                if pref_res.iter().any(|&g| {
                                    g == trait_sym_gid
                                        || (!trait_sym_is_alias
                                            && self
                                                .resolver
                                                .unwrap_type_alias_with_overlay(g, 0, overlay)
                                                == trait_canon)
                                }) {
                                    qualified = Some(format!("{pref}::{ident}"));
                                }
                            }
                            if qualified.is_none() {
                                qualified = self.accessible_path_for_def_in_scope(
                                    from_crate,
                                    file_id,
                                    from_mod,
                                    inline_path,
                                    trait_sym_gid,
                                    ident,
                                    overlay,
                                );
                            }
                            if let Some(qp) = qualified {
                                out.push_str(&qp);
                                prev2_non_trivia = prev_non_trivia;
                                prev_non_trivia = Some(k);
                                continue;
                            }
                        }
                    }
                }
            }

            out.push_str(txt);
            prev2_non_trivia = prev_non_trivia;
            prev_non_trivia = Some(k);
        }
        out
    }
}

/// Extract generic type/const parameter names (plus optional defaults like `Rhs = Self`) from a
/// trait definition signature and match them positionally against the concrete arguments in
/// `impl ... Trait<Arg0, Arg1> for ...`.
fn build_trait_impl_param_subst_entries(
    trait_sig: &str,
    trait_raw_in_impl: &str,
) -> Vec<(String, String, bool)> {
    let mut subst = Vec::new();
    let mut params = extract_first_angle_params_with_defaults(trait_sig);
    if params.is_empty() {
        let hdr = crate::sig::parse_trait_header(trait_sig);
        params = hdr
            .generics
            .type_params
            .into_iter()
            .map(|p| (p.name, None))
            .collect();
    }
    if params.is_empty() {
        return subst;
    }
    let mut concrete_args: Vec<String> = Vec::new();
    if let (Some(lt), Some(gt)) = (trait_raw_in_impl.find('<'), trait_raw_in_impl.rfind('>'))
        && gt > lt + 1
    {
        let inner = &trait_raw_in_impl[lt + 1..gt];
        for part in split_top_level_angle_args(inner) {
            let t = part.trim();
            // Skip lifetime args (`'a`) and associated-type bindings (`Item = u8`).
            if t.is_empty() || t.starts_with('\'') || has_top_level_eq(t) {
                continue;
            }
            concrete_args.push(t.to_owned());
        }
    }
    for (idx, (pname, default_opt)) in params.into_iter().enumerate() {
        if let Some(arg) = concrete_args.get(idx) {
            if pname != *arg {
                subst.push((pname, arg.clone(), false));
            }
        } else if let Some(def_ty) = default_opt
            && pname != def_ty
        {
            subst.push((pname, def_ty, true));
        }
    }
    subst
}

fn extract_member_own_generic_params(sig: &str) -> FxHashSet<String> {
    extract_first_angle_params_with_defaults(sig)
        .into_iter()
        .map(|(n, _)| n)
        .collect()
}

/// Extract `(param_name, optional_default_ty)` from the item's own generic parameter list `<...>`,
/// cleanly skipping visibility prefixes like `pub(crate)`, `->` inside `Fn(...) -> Ret` bounds,
/// and balanced `(...)`/`[...]`/`{...}` inside bounds or const defaults.
fn extract_first_angle_params_with_defaults(sig: &str) -> Vec<(String, Option<String>)> {
    let bytes = sig.as_bytes();
    let mut i = 0usize;
    let mut lt: Option<usize> = None;
    let mut paren_depth = 0i32;
    let mut saw_item_kw = false;
    while i < bytes.len() {
        // Advance past `pub(...)` before recognizing `(` as a function parameter list.
        if bytes[i] == b'(' {
            if saw_item_kw && paren_depth == 0 {
                // Reached function param list `fn foo(` before any `<...>` -> no own generics.
                break;
            }
            paren_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b')' {
            paren_depth = (paren_depth - 1).max(0);
            i += 1;
            continue;
        }
        if paren_depth > 0 {
            i += 1;
            continue;
        }
        if matches!(bytes[i], b'{' | b';' | b':' | b'=') {
            break;
        }
        if bytes[i] == b'<' {
            if saw_item_kw {
                lt = Some(i);
            }
            break;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &sig[start..i];
            if word == "where" {
                break;
            }
            if matches!(word, "fn" | "trait" | "type" | "struct" | "enum") {
                saw_item_kw = true;
            }
            continue;
        }
        i += 1;
    }
    let Some(lt) = lt else {
        return Vec::new();
    };
    let mut d_angle = 0i32;
    let mut d_paren = 0i32;
    let mut d_brack = 0i32;
    let mut d_brace = 0i32;
    let mut gt = None;
    let mut j = lt;
    while j < bytes.len() {
        match bytes[j] {
            b'-' if j + 1 < bytes.len() && bytes[j + 1] == b'>' => {
                j += 2;
                continue;
            }
            b'<' => d_angle += 1,
            b'>' => {
                d_angle -= 1;
                if d_angle == 0 && d_paren == 0 && d_brack == 0 && d_brace == 0 {
                    gt = Some(j);
                    break;
                }
            }
            b'(' => d_paren += 1,
            b')' => d_paren = (d_paren - 1).max(0),
            b'[' => d_brack += 1,
            b']' => d_brack = (d_brack - 1).max(0),
            b'{' => d_brace += 1,
            b'}' => d_brace = (d_brace - 1).max(0),
            _ => {}
        }
        j += 1;
    }
    let Some(gt) = gt else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for part in split_top_level_angle_args(&sig[lt + 1..gt]) {
        let t = part.trim();
        if t.is_empty() || t.starts_with('\'') {
            continue;
        }
        let default_opt = split_top_level_eq_rhs(t).map(|rhs| rhs.trim().to_owned());
        let t = t.strip_prefix("const ").unwrap_or(t).trim();
        let name: String = t
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            out.push((name, default_opt.filter(|d| !d.is_empty())));
        }
    }
    out
}

fn split_top_level_eq_rhs(s: &str) -> Option<&str> {
    let idx = crate::text_scan::find_top_level_byte(
        s,
        b'=',
        crate::text_scan::TopLevelScanOpts {
            track_angles: true,
            skip_arrows: true,
            ..Default::default()
        },
    )?;
    Some(&s[idx + 1..])
}

fn split_top_level_angle_args(s: &str) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        b',',
        crate::text_scan::TopLevelScanOpts {
            track_angles: true,
            skip_arrows: true,
            omit_empty_tail: true,
            ..Default::default()
        },
    )
}

fn has_top_level_eq(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut d = 0i32;
    for &b in bytes {
        match b {
            b'<' | b'(' | b'[' | b'{' => d += 1,
            b'>' | b')' | b']' | b'}' => d = (d - 1).max(0),
            b'=' if d == 0 => return true,
            _ => {}
        }
    }
    false
}

/// Find a direct item of `target_kind` named `target_name` inside the innermost lexically enclosing
/// block/item-list of `byte_offset` (respecting Rust block scoping & forward item visibility).
fn find_enclosing_local_item_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    target_kind: SyntaxKind,
    target_name: &str,
) -> Option<u32> {
    use crate::syntax_tree::Child;
    let tid = tree.find_token_at(byte_offset).or_else(|| {
        byte_offset
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    })?;
    for &anc in &tree.ancestors(tree.tokens[tid as usize].parent) {
        let ak = tree.nodes[anc as usize].kind;
        if !matches!(
            ak,
            SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR | SyntaxKind::ITEM_LIST
        ) {
            continue;
        }
        for &ch in &tree.nodes[anc as usize].children {
            let Child::Node(cid) = ch else { continue };
            if tree.nodes[cid as usize].kind != target_kind {
                continue;
            }
            if let Some(name_nid) = tree.find_child(cid, SyntaxKind::NAME) {
                let nn = &tree.nodes[name_nid as usize];
                if src
                    .get(nn.byte_start as usize..nn.byte_end as usize)
                    .is_some_and(|s| strip_raw_ident(s.trim()) == target_name)
                {
                    return Some(cid);
                }
            }
        }
        // Do not cross out of an enclosing `FN` into module scope (already handled by resolver).
        if ak == SyntaxKind::ITEM_LIST {
            break;
        }
    }
    None
}

/// Find fields of a function-local `struct Name { f1: T1, ... }` lexically visible at `byte_offset`.
fn find_local_struct_fields_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    struct_name: &str,
) -> Option<Vec<String>> {
    use crate::syntax_tree::Child;
    let struct_nid =
        find_enclosing_local_item_in_tree(tree, src, byte_offset, SyntaxKind::STRUCT, struct_name)?;
    let field_list = tree.find_child(struct_nid, SyntaxKind::RECORD_FIELD_LIST)?;
    let mut fields = Vec::new();
    for &ch in &tree.nodes[field_list as usize].children {
        let Child::Node(fnid) = ch else { continue };
        if tree.nodes[fnid as usize].kind != SyntaxKind::RECORD_FIELD {
            continue;
        }
        if let Some(f_name_nid) = tree.find_child(fnid, SyntaxKind::NAME) {
            let fn_node = &tree.nodes[f_name_nid as usize];
            if let Some(fname) = src.get(fn_node.byte_start as usize..fn_node.byte_end as usize) {
                let clean = strip_raw_ident(fname.trim());
                if !clean.is_empty() {
                    fields.push(clean.to_owned());
                }
            }
        }
    }
    (!fields.is_empty()).then_some(fields)
}

/// Find variants `(name, is_struct, is_tuple)` of a function-local `enum Name { ... }` lexically visible at `byte_offset`.
fn find_local_enum_variants_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    enum_name: &str,
) -> Option<Vec<(String, bool, bool)>> {
    use crate::syntax_tree::Child;
    let enum_nid =
        find_enclosing_local_item_in_tree(tree, src, byte_offset, SyntaxKind::ENUM, enum_name)?;
    let var_list = tree.find_child(enum_nid, SyntaxKind::VARIANT_LIST)?;
    let mut vars = Vec::new();
    for &ch in &tree.nodes[var_list as usize].children {
        let Child::Node(vnid) = ch else { continue };
        if tree.nodes[vnid as usize].kind != SyntaxKind::VARIANT {
            continue;
        }
        if let Some(v_name_nid) = tree.find_child(vnid, SyntaxKind::NAME) {
            let vn = &tree.nodes[v_name_nid as usize];
            if let Some(vname) = src.get(vn.byte_start as usize..vn.byte_end as usize) {
                let clean = strip_raw_ident(vname.trim());
                if !clean.is_empty() {
                    let is_struct = tree
                        .find_child(vnid, SyntaxKind::RECORD_FIELD_LIST)
                        .is_some();
                    let is_tuple = tree
                        .find_child(vnid, SyntaxKind::TUPLE_FIELD_LIST)
                        .is_some();
                    vars.push((clean.to_owned(), is_struct, is_tuple));
                }
            }
        }
    }
    (!vars.is_empty()).then_some(vars)
}

fn rustdoc_kind_prefix(kind: &str) -> &'static str {
    match kind {
        "struct" => "struct",
        "enum" => "enum",
        "union" => "union",
        "trait" => "trait",
        "fn" => "fn",
        "type" => "type",
        "const" => "constant",
        "static" => "static",
        "macro_rules" | "macro" => "macro",
        _ => "item",
    }
}

/// Walk up from `file` to find its owning package `Cargo.toml` and read `version = "..."`
/// (ephemeral, bounded to first 4 KiB).
fn find_crate_version_for_file(file: &Path) -> Option<String> {
    let mut cur = file.parent();
    for _ in 0..12 {
        let dir = cur?;
        let manifest = dir.join("Cargo.toml");
        if manifest.is_file()
            && let Ok(text) = fs::read_to_string(&manifest)
        {
            let prefix = &text[..text.floor_char_boundary(text.len().min(4096))];
            if prefix.contains("[package]") {
                let mut in_pkg = false;
                for line in prefix.lines() {
                    let t = line.trim();
                    if t.starts_with('[') {
                        in_pkg = t == "[package]";
                        continue;
                    }
                    if in_pkg
                        && let Some(rest) = t.strip_prefix("version")
                        && let Some((_, val)) = rest.split_once('=')
                    {
                        let v = val.trim().trim_matches('"').trim_matches('\'');
                        if !v.is_empty() && !v.starts_with('{') {
                            return Some(v.to_owned());
                        }
                    }
                }
            }
        }
        cur = dir.parent();
    }
    None
}

/// Returns `true` iff `snippet` contains a top-level `=` AFTER `item_kw` (`type`/`const`),
/// ignoring `=` inside attributes (`#[doc = "..."]`), generic/trait bounds (`<Item = u8>`),
/// parenthesized/braced expressions, etc.
fn has_top_level_default_eq(snippet: &str, item_kw: SyntaxKind) -> bool {
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, snippet);
    let mut seen_kw = false;
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        match k {
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT => continue,
            SyntaxKind::L_BRACK => brack_depth += 1,
            SyntaxKind::R_BRACK => brack_depth = (brack_depth - 1).max(0),
            SyntaxKind::L_PAREN => paren_depth += 1,
            SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
            SyntaxKind::L_CURLY => brace_depth += 1,
            SyntaxKind::R_CURLY => brace_depth = (brace_depth - 1).max(0),
            SyntaxKind::L_ANGLE
                if seen_kw && brack_depth == 0 && paren_depth == 0 && brace_depth == 0 =>
            {
                angle_depth += 1;
            }
            SyntaxKind::R_ANGLE
                if seen_kw && brack_depth == 0 && paren_depth == 0 && brace_depth == 0 =>
            {
                angle_depth = (angle_depth - 1).max(0);
            }
            _ => {
                let top =
                    brack_depth == 0 && paren_depth == 0 && brace_depth == 0 && angle_depth == 0;
                if !seen_kw {
                    if top && k == item_kw {
                        seen_kw = true;
                    }
                } else if top {
                    if k == SyntaxKind::EQ {
                        return true;
                    }
                    if k == SyntaxKind::SEMICOLON {
                        return false;
                    }
                }
            }
        }
    }
    false
}

/// Strip any top-level `= default_expr` suffix from a `const` signature while preserving nested
/// `=` inside attributes, bounds, or block expressions.
fn strip_top_level_eq_rhs(sig: &str) -> &str {
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, sig);
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        match k {
            SyntaxKind::L_BRACK => brack_depth += 1,
            SyntaxKind::R_BRACK => brack_depth = (brack_depth - 1).max(0),
            SyntaxKind::L_PAREN => paren_depth += 1,
            SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
            SyntaxKind::L_CURLY => brace_depth += 1,
            SyntaxKind::R_CURLY => brace_depth = (brace_depth - 1).max(0),
            SyntaxKind::L_ANGLE if brack_depth == 0 && paren_depth == 0 && brace_depth == 0 => {
                angle_depth += 1;
            }
            SyntaxKind::R_ANGLE if brack_depth == 0 && paren_depth == 0 && brace_depth == 0 => {
                angle_depth = (angle_depth - 1).max(0);
            }
            SyntaxKind::EQ
                if brack_depth == 0 && paren_depth == 0 && brace_depth == 0 && angle_depth == 0 =>
            {
                return sig[..lexed.text_range(i).start].trim();
            }
            _ => {}
        }
    }
    sig.trim()
}

/// Extract `type Name<...>` from a trait associated type signature (stripping `: Bounds`,
/// `where ...`, and `= Default` while preserving GAT generic parameters).
fn extract_type_alias_impl_header(sig: &str, fallback_name: &str) -> String {
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, sig);
    let mut type_start: Option<usize> = None;
    let mut end_off: Option<usize> = None;
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        match k {
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT => continue,
            SyntaxKind::L_BRACK => brack_depth += 1,
            SyntaxKind::R_BRACK => brack_depth = (brack_depth - 1).max(0),
            SyntaxKind::L_PAREN => paren_depth += 1,
            SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
            SyntaxKind::L_CURLY => brace_depth += 1,
            SyntaxKind::R_CURLY => brace_depth = (brace_depth - 1).max(0),
            SyntaxKind::L_ANGLE
                if type_start.is_some()
                    && brack_depth == 0
                    && paren_depth == 0
                    && brace_depth == 0 =>
            {
                angle_depth += 1;
            }
            SyntaxKind::R_ANGLE
                if type_start.is_some()
                    && brack_depth == 0
                    && paren_depth == 0
                    && brace_depth == 0 =>
            {
                angle_depth = (angle_depth - 1).max(0);
            }
            _ => {
                let top =
                    brack_depth == 0 && paren_depth == 0 && brace_depth == 0 && angle_depth == 0;
                if type_start.is_none() {
                    if top && k == SyntaxKind::TYPE_KW {
                        type_start = Some(lexed.text_range(i).start);
                    }
                } else if top
                    && matches!(
                        k,
                        SyntaxKind::COLON
                            | SyntaxKind::EQ
                            | SyntaxKind::WHERE_KW
                            | SyntaxKind::SEMICOLON
                    )
                {
                    end_off = Some(lexed.text_range(i).start);
                    break;
                }
            }
        }
    }
    if let Some(s) = type_start {
        let e = end_off.unwrap_or(sig.len());
        let header = sig[s..e].trim();
        if !header.is_empty() {
            return header.to_owned();
        }
    }
    format!("type {fallback_name}")
}

/// Choose a compile-sound placeholder type for an unimplemented associated type in
/// `implement_missing_members`:
/// 1. Parse top-level trait bounds on `type Assoc: Bound1 + Bound2;` and resolve each bound in
///    the trait's own defining module `(trait_crate, trait_mod)`.
/// 2. For a domain (non-std/non-marker) trait bound (e.g. `serde::de::Error`,
///    `serde::de::VariantAccess<'de>`), first look for a unique concrete non-generic
///    `impl ... <Bound> for <ConcreteTy>` in the current file; if none, look for a unique concrete
///    `type <Assoc> = <ConcreteTy>;` declared in sibling `impl`s in the current file.
/// 3. For non-trivial domain bounds that cannot be uniquely resolved, return `None` rather than
///    emitting a broken `type Foo = ();` placeholder.
/// 4. Otherwise emit `core::convert::Infallible` ONLY when a bound actually resolves to
///    `core`/`std` `Error` or `Display` (without `Default`), and `()` for unbounded / trivial-std
///    associated types.
impl NavEngine {
    /// Detect `let x = match ... { all diverging arms }; ... call(&x)` where `x` has no explicit
    /// type annotation and is only shared-borrowed into an unsized DST parameter (`&str`, `&Path`,
    /// `&OsStr`, `&CStr`, `&[T]`), where bare `todo!()` would make rustc infer `x: str` (E0277).
    fn match_let_binding_needs_sized_ref_placeholder(
        &self,
        tree: &SyntaxTree,
        resolved_path: &Path,
        src: &str,
        match_idx: u32,
        arm_list_idx: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        use crate::syntax_tree::Child;

        let match_parent = tree.nodes[match_idx as usize].parent;
        if match_parent == u32::MAX
            || tree.nodes[match_parent as usize].kind != SyntaxKind::LET_STMT
        {
            return false;
        }
        let let_node = &tree.nodes[match_parent as usize];
        // Must have NO explicit type annotation (`:` before `=`).
        let mut pat_nid: Option<u32> = None;
        let mut has_type_ann = false;
        let mut seen_eq = false;
        for &ch in &let_node.children {
            match ch {
                Child::Tok(tid) => match tree.tokens[tid as usize].kind {
                    SyntaxKind::COLON if !seen_eq => has_type_ann = true,
                    SyntaxKind::EQ => seen_eq = true,
                    _ => {}
                },
                Child::Node(cid) => {
                    let ck = tree.nodes[cid as usize].kind;
                    if ck == SyntaxKind::ATTR {
                        continue;
                    }
                    if !seen_eq && !has_type_ann && pat_nid.is_none() {
                        pat_nid = Some(cid);
                    }
                }
            }
        }
        if has_type_ann {
            return false;
        }
        let Some(pat_nid) = pat_nid else {
            return false;
        };
        if tree.nodes[pat_nid as usize].kind != SyntaxKind::IDENT_PAT {
            return false;
        }
        let pat_txt = tree.node_text(src, pat_nid).trim();
        if pat_txt.starts_with("mut ") || pat_txt.starts_with("ref ") {
            return false;
        }
        let var_name = strip_raw_ident(pat_txt);
        if var_name.is_empty() || var_name == "_" {
            return false;
        }

        // Check that at least one existing arm exists and EVERY existing arm diverges.
        let mut arm_count = 0usize;
        for &ch in &tree.nodes[arm_list_idx as usize].children {
            let Child::Node(arm_idx) = ch else {
                continue;
            };
            if tree.nodes[arm_idx as usize].kind != SyntaxKind::MATCH_ARM {
                continue;
            }
            arm_count += 1;
            let arm_text = src
                .get(
                    tree.nodes[arm_idx as usize].byte_start as usize
                        ..tree.nodes[arm_idx as usize].byte_end as usize,
                )
                .unwrap_or("");
            let Some((_, rhs)) = arm_text.split_once("=>") else {
                return false;
            };
            if !expr_text_syntactically_diverges(rhs) {
                return false;
            }
        }
        if arm_count == 0 {
            return false;
        }

        // Find enclosing `STMT_LIST` and inspect all subsequent references to `var_name`.
        let stmt_list_nid = let_node.parent;
        if stmt_list_nid == u32::MAX
            || tree.nodes[stmt_list_nid as usize].kind != SyntaxKind::STMT_LIST
        {
            return false;
        }
        let after_let = let_node.byte_end;
        let block_end = tree.nodes[stmt_list_nid as usize].byte_end;
        let mut ref_offsets: Vec<u32> = Vec::new();
        for (tid, tok) in tree.tokens.iter().enumerate() {
            if tok.byte_start < after_let || tok.byte_end > block_end {
                continue;
            }
            if tok.kind != SyntaxKind::IDENT {
                continue;
            }
            if strip_raw_ident(tree.raw_tok_text(src, tid as u32)) != var_name {
                continue;
            }
            let parent = tok.parent;
            if parent == u32::MAX {
                continue;
            }
            let pk = tree.nodes[parent as usize].kind;
            // Ignore field accesses (`x.var_name`), method calls (`x.var_name()`), or shadowing decls.
            if pk == SyntaxKind::NAME {
                // Local re-binding (`let home = ...`) shadows the original binding.
                let gp = tree.nodes[parent as usize].parent;
                if gp != u32::MAX && tree.nodes[gp as usize].kind == SyntaxKind::IDENT_PAT {
                    break;
                }
                continue;
            }
            if pk != SyntaxKind::NAME_REF {
                continue;
            }
            let nr_parent = tree.nodes[parent as usize].parent;
            if nr_parent == u32::MAX {
                continue;
            }
            let nr_pk = tree.nodes[nr_parent as usize].kind;
            if matches!(
                nr_pk,
                SyntaxKind::FIELD_EXPR
                    | SyntaxKind::METHOD_CALL_EXPR
                    | SyntaxKind::RECORD_EXPR_FIELD
            ) {
                continue;
            }
            // Must be a single-segment `PATH_EXPR` directly inside an immutable `REF_EXPR` (`&var_name`).
            let ancs = tree.ancestors(parent);
            let path_expr = ancs
                .iter()
                .copied()
                .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_EXPR);
            let Some(pe_nid) = path_expr else {
                continue;
            };
            // Multi-segment path like `foo::var_name` is not our local variable.
            if tree.node_text(src, pe_nid).contains("::") {
                continue;
            }
            let pe_parent = tree.nodes[pe_nid as usize].parent;
            if pe_parent == u32::MAX || tree.nodes[pe_parent as usize].kind != SyntaxKind::REF_EXPR
            {
                return false;
            }
            let ref_txt = tree.node_text(src, pe_parent).trim_start();
            if ref_txt.starts_with("&mut")
                && ref_txt[4..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_whitespace())
            {
                return false;
            }
            ref_offsets.push(tree.nodes[pe_parent as usize].byte_start);
        }
        if ref_offsets.is_empty() {
            return false;
        }
        let mut loc_cache = EphemeralLineCache::default();
        for off in ref_offsets {
            if let Ok(Some(sh)) = self.signature_help_with_overlay_cache(
                resolved_path,
                off,
                Some(src),
                overlay,
                &mut loc_cache,
            ) && let Some(param) = sh.parameters.get(sh.active_parameter as usize)
            {
                let pty = param
                    .label
                    .split_once(':')
                    .map_or(param.label.as_str(), |(_, rhs)| rhs)
                    .trim();
                if param_type_is_unsized_shared_ref(pty) {
                    return true;
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_assoc_type_placeholder(
        &self,
        trait_member_sig: &str,
        rewritten_sig: &str,
        assoc_name: &str,
        trait_short_name: &str,
        target_impl_nid: u32,
        tree: &SyntaxTree,
        src: &str,
        trait_crate: u16,
        trait_mod: u32,
        trait_inline_path: &[String],
        overlay: Option<&DirtyOverlay>,
    ) -> Option<String> {
        // 0. If the associated type carries an explicit default (`type Foo = DefaultTy`), use it!
        if let Some(default_rhs) = extract_top_level_eq_rhs(rewritten_sig) {
            return Some(default_rhs.to_owned());
        }

        // For huge (> 32 KiB) files, `build_syntax_tree_for_offset` slices `tree` to only the
        // target `impl`; parse a zero-body file skeleton lazily so sibling `impl`s are visible.
        let target_impl_start = tree.nodes[target_impl_nid as usize].byte_start;
        let full_tree_owned;
        let scan_tree = if src.len() > 32 * 1024 {
            full_tree_owned = SyntaxTree::build_for_range(src, 0, 0, 0);
            &full_tree_owned
        } else {
            tree
        };
        let scan_target_nid = if src.len() > 32 * 1024 {
            scan_tree
                .nodes
                .iter()
                .enumerate()
                .find_map(|(i, n)| {
                    (n.kind == SyntaxKind::IMPL && n.byte_start == target_impl_start)
                        .then_some(i as u32)
                })
                .unwrap_or(u32::MAX)
        } else {
            target_impl_nid
        };
        let enclosing_mod_of = |nid: u32| -> Option<u32> {
            scan_tree
                .ancestors(scan_tree.nodes[nid as usize].parent)
                .into_iter()
                .find(|&a| scan_tree.nodes[a as usize].kind == SyntaxKind::MODULE)
        };
        let target_mod_nid = (scan_target_nid != u32::MAX)
            .then(|| enclosing_mod_of(scan_target_nid))
            .flatten();

        // Unbounded associated type (e.g. `type Error;` in `UnifyValue`): check whether ALL
        // sibling impls of the EXACT same trait in the same module scope unanimously agree on a
        // single non-generic, lifetime-free concrete type (e.g. `ut::NoError`).
        let bounds = crate::sig::parse_assoc_type_bounds(trait_member_sig);
        if bounds.is_empty() {
            if !trait_short_name.is_empty() {
                let mut same_trait_rhs: Vec<String> = Vec::new();
                let mut saw_unusable = false;
                for (nid, node) in scan_tree.nodes.iter().enumerate() {
                    let nid = nid as u32;
                    if node.kind != SyntaxKind::IMPL
                        || nid == scan_target_nid
                        || node.byte_start == u32::MAX
                        || enclosing_mod_of(nid) != target_mod_nid
                    {
                        continue;
                    }
                    let s = node.byte_start as usize;
                    let e = (node.byte_end as usize).min(src.len());
                    let Some(impl_src) = src.get(s..e) else {
                        continue;
                    };
                    let Some(brace_rel) = impl_src.find('{') else {
                        continue;
                    };
                    let parsed = crate::sig::parse_full_impl(&impl_src[..brace_rel]);
                    if parsed.trait_ty.as_ref().and_then(|t| t.head_name())
                        != Some(trait_short_name)
                    {
                        continue;
                    }
                    let Some(assoc_list) = scan_tree.find_child(nid, SyntaxKind::ASSOC_ITEM_LIST)
                    else {
                        continue;
                    };
                    for child in scan_tree.child_nodes(assoc_list) {
                        if scan_tree.nodes[child as usize].kind != SyntaxKind::TYPE_ALIAS {
                            continue;
                        }
                        if let Some(name_n) = scan_tree.find_child(child, SyntaxKind::NAME)
                            && let Some(tid) = scan_tree.first_ident_tok(name_n)
                            && strip_raw_ident(scan_tree.raw_tok_text(src, tid)) == assoc_name
                        {
                            let ctxt = scan_tree.node_text(src, child);
                            let rhs_raw = ctxt
                                .split_once('=')
                                .map(|(_, r)| r.trim().trim_end_matches(';').trim())
                                .unwrap_or("");
                            if let Some(rhs) = crate::sig::parse_type_alias_target(ctxt)
                                && !rhs.path.is_empty()
                                && rhs.args.is_empty()
                                && !rhs_raw.contains('\'')
                                && rhs.head_name() != Some("Self")
                                && !parsed
                                    .generics
                                    .type_params
                                    .iter()
                                    .any(|gp| Some(gp.name.as_str()) == rhs.head_name())
                            {
                                let disp = if rhs.is_ref || rhs.is_tuple() || rhs.is_slice() {
                                    rhs.display_string()
                                } else if rhs.is_global {
                                    format!("::{}", rhs.path.join("::"))
                                } else {
                                    rhs.path.join("::")
                                };
                                if !disp.is_empty() && !same_trait_rhs.contains(&disp) {
                                    same_trait_rhs.push(disp);
                                }
                            } else {
                                saw_unusable = true;
                            }
                        }
                    }
                }
                if !saw_unusable && same_trait_rhs.len() == 1 {
                    return Some(same_trait_rhs.pop().unwrap());
                }
            }
            return Some(default_assoc_type_placeholder(trait_member_sig).to_owned());
        }
        let mut needs_std_error_or_display = false;
        let mut needs_default = false;
        let mut domain_bounds: Vec<(String, Option<GlobalDefId>)> = Vec::new();

        for b in &bounds {
            let Some(head) = b.head_name() else {
                continue;
            };
            if head == "Default" {
                needs_default = true;
                continue;
            }
            if matches!(
                head,
                "Sized"
                    | "Send"
                    | "Sync"
                    | "Unpin"
                    | "Copy"
                    | "Clone"
                    | "Debug"
                    | "PartialEq"
                    | "Eq"
                    | "PartialOrd"
                    | "Ord"
                    | "Hash"
            ) {
                continue;
            }
            let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
            let resolved = self.resolver.resolve_path_with_overlay(
                trait_crate,
                trait_mod,
                trait_inline_path,
                None,
                &segs,
                b.is_global,
                0,
                overlay,
            );
            let trait_def = resolved.into_iter().find_map(|d| {
                let u = self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
                (self.resolver.def_kind(u, overlay) == Some(DefKind::Trait)).then_some(u)
            });
            if let Some(td) = trait_def {
                let cname = self.world.crate_name(td.crate_id);
                let tname = self
                    .resolver
                    .def_info(td, overlay)
                    .map(|i| i.name)
                    .unwrap_or_else(|| head.to_owned());
                if matches!(cname, "core" | "std" | "alloc") {
                    if matches!(tname.as_str(), "Error" | "Display") {
                        needs_std_error_or_display = true;
                    } else if !matches!(
                        tname.as_str(),
                        "Sized"
                            | "Send"
                            | "Sync"
                            | "Unpin"
                            | "Copy"
                            | "Clone"
                            | "Debug"
                            | "PartialEq"
                            | "Eq"
                            | "PartialOrd"
                            | "Ord"
                            | "Hash"
                            | "Default"
                    ) {
                        domain_bounds.push((tname, Some(td)));
                    }
                } else {
                    domain_bounds.push((tname, Some(td)));
                }
            } else if matches!(head, "Display" | "StdError") {
                needs_std_error_or_display = true;
            } else {
                // Non-trivial unresolved domain bound (never blindly substitute `()`!).
                domain_bounds.push((head.to_owned(), None));
            }
        }

        if let Some((bname, bound_gid_opt)) = domain_bounds.first() {
            // 1. Collect all `impl ... <BoundName> for <SelfTy>` in this module scope (both
            //    non-generic concrete impls AND lifetime/generic-parameterized impls), plus
            //    sibling `type <assoc_name> = <ConcreteTy>;` declarations.
            let mut impl_candidates: Vec<String> = Vec::new();
            let mut all_bound_impl_heads: Vec<String> = Vec::new();
            let mut saw_parameterized_bound_impl = false;
            let mut sibling_assoc_candidates: Vec<String> = Vec::new();
            let mut saw_unusable_sibling = false;
            for (nid, node) in scan_tree.nodes.iter().enumerate() {
                let nid = nid as u32;
                if node.kind != SyntaxKind::IMPL
                    || nid == scan_target_nid
                    || node.byte_start == u32::MAX
                    || enclosing_mod_of(nid) != target_mod_nid
                {
                    continue;
                }
                let s = node.byte_start as usize;
                let e = (node.byte_end as usize).min(src.len());
                let Some(impl_src) = src.get(s..e) else {
                    continue;
                };
                let Some(brace_rel) = impl_src.find('{') else {
                    continue;
                };
                let hdr_src = &impl_src[..brace_rel];
                let parsed = crate::sig::parse_full_impl(hdr_src);
                if let Some(ref tty) = parsed.trait_ty
                    && tty.head_name() == Some(bname.as_str())
                    && let Some(ref sty) = parsed.self_ty
                {
                    if let Some(sh) = sty.head_name()
                        && !sh.is_empty()
                        && !all_bound_impl_heads.iter().any(|x| x == sh)
                    {
                        all_bound_impl_heads.push(sh.to_owned());
                    }
                    if parsed.generics.type_params.is_empty()
                        && sty.args.is_empty()
                        && (!hdr_src.contains('\'')
                            || impl_header_self_is_lifetime_universal(hdr_src))
                    {
                        let disp = sty.display_string();
                        if !disp.is_empty() && !impl_candidates.contains(&disp) {
                            impl_candidates.push(disp);
                        }
                    } else {
                        saw_parameterized_bound_impl = true;
                    }
                }
                // Also collect sibling `type <assoc_name> = <ConcreteTy>;` inside trait impls in this scope.
                if parsed.trait_ty.is_some()
                    && let Some(assoc_list) = scan_tree.find_child(nid, SyntaxKind::ASSOC_ITEM_LIST)
                {
                    for child in scan_tree.child_nodes(assoc_list) {
                        if scan_tree.nodes[child as usize].kind == SyntaxKind::TYPE_ALIAS {
                            let ctxt = scan_tree.node_text(src, child);
                            if let Some(name_n) = scan_tree.find_child(child, SyntaxKind::NAME)
                                && let Some(tid) = scan_tree.first_ident_tok(name_n)
                                && crate::sig::strip_raw_ident(scan_tree.raw_tok_text(src, tid))
                                    == assoc_name
                            {
                                let rhs_raw = ctxt
                                    .split_once('=')
                                    .map(|(_, r)| r.trim().trim_end_matches(';').trim())
                                    .unwrap_or("");
                                if let Some(rhs) = crate::sig::parse_type_alias_target(ctxt)
                                    && !rhs.path.is_empty()
                                    && rhs.head_name() != Some("Self")
                                    && !rhs_raw.contains('\'')
                                    && !parsed
                                        .generics
                                        .type_params
                                        .iter()
                                        .any(|gp| Some(gp.name.as_str()) == rhs.head_name())
                                {
                                    let disp = rhs.display_string();
                                    if disp == "()" {
                                        saw_unusable_sibling = true;
                                    } else if !disp.is_empty()
                                        && !sibling_assoc_candidates.contains(&disp)
                                    {
                                        sibling_assoc_candidates.push(disp);
                                    }
                                } else {
                                    saw_unusable_sibling = true;
                                }
                            }
                        }
                    }
                }
            }
            // Also collect world-wide impl self-type heads for a resolved domain bound (bounded
            // to 64 active impls) so cross-file impls of `<BoundName>` both enable `Self` field /
            // `PhantomData<Inner>` derivation AND prevent emitting broken `type X = ();` when
            // `()` does not implement `<BoundName>`!
            let mut world_has_bound_impls = false;
            let mut world_has_unit_impl = false;
            if let Some(bound_gid) = *bound_gid_opt {
                for rec in self
                    .world
                    .impls_for_trait(rsym_store::hash64_str(bname))
                    .iter()
                    .take(64)
                {
                    let icid = rec.crate_idx();
                    if !self.world.is_cfg_active(icid, rec.cfg_id()) {
                        continue;
                    }
                    if icid != bound_gid.crate_id
                        && !self.world.crate_reaches(bound_gid.crate_id, icid)
                    {
                        continue;
                    }
                    let Some(sh) = self.cache.get_shard(icid) else {
                        continue;
                    };
                    let vw = sh.view();
                    let Some(def) = vw.defs().get(rec.local_def_id() as usize) else {
                        continue;
                    };
                    let (dcfg, sig) = vw.def_sig(def);
                    if !self.world.is_cfg_active(icid, dcfg) {
                        continue;
                    }
                    let parsed = crate::sig::parse_full_impl(sig);
                    let Some(ref sty) = parsed.self_ty else {
                        continue;
                    };
                    world_has_bound_impls = true;
                    if sty.is_tuple() && sty.args.is_empty() {
                        world_has_unit_impl = true;
                    }
                    if let Some(sh_head) = sty.head_name()
                        && !sh_head.is_empty()
                        && !all_bound_impl_heads.iter().any(|x| x == sh_head)
                    {
                        all_bound_impl_heads.push(sh_head.to_owned());
                    }
                }
            }

            // 2. If `Self` is a struct declared in this module carrying a unique field or
            //    `PhantomData<Inner>` whose type implements `<BoundName>` in scope (e.g.
            //    `struct TyVidEqKey<'a> { _marker: PhantomData<TypeVariableValue<'a>> }` with
            //    `impl<'a> UnifyValue for TypeVariableValue<'a>`), derive `Inner` directly!
            if !all_bound_impl_heads.is_empty()
                && scan_target_nid != u32::MAX
                && let Some(target_impl_src) = src.get(
                    scan_tree.nodes[scan_target_nid as usize].byte_start as usize
                        ..(scan_tree.nodes[scan_target_nid as usize].byte_end as usize)
                            .min(src.len()),
                )
                && let Some(tbrace) = target_impl_src.find('{')
                && let Some(target_self_head) =
                    crate::sig::parse_full_impl(&target_impl_src[..tbrace])
                        .self_ty
                        .and_then(|st| st.head_name().map(str::to_owned))
            {
                let mut field_matches: Vec<String> = Vec::new();
                for (snid, snode) in scan_tree.nodes.iter().enumerate() {
                    let snid = snid as u32;
                    if snode.kind != SyntaxKind::STRUCT
                        || snode.byte_start == u32::MAX
                        || enclosing_mod_of(snid) != target_mod_nid
                    {
                        continue;
                    }
                    let Some(sname_n) = scan_tree.find_child(snid, SyntaxKind::NAME) else {
                        continue;
                    };
                    let Some(stid) = scan_tree.first_ident_tok(sname_n) else {
                        continue;
                    };
                    if strip_raw_ident(scan_tree.raw_tok_text(src, stid)) != target_self_head {
                        continue;
                    }
                    for fty_raw in extract_struct_field_or_phantom_inner_types(scan_tree, snid, src)
                    {
                        if let Some(parsed_ft) = crate::sig::parse_type_expr(&fty_raw)
                            && let Some(fh) = parsed_ft.head_name()
                            && all_bound_impl_heads.iter().any(|h| h == fh)
                            && !field_matches.contains(&fty_raw)
                        {
                            field_matches.push(fty_raw);
                        }
                    }
                }
                if field_matches.len() == 1 {
                    return Some(field_matches.pop().unwrap());
                }
            }

            if !saw_parameterized_bound_impl && impl_candidates.len() == 1 {
                return Some(impl_candidates.pop().unwrap());
            }
            if !saw_parameterized_bound_impl
                && !saw_unusable_sibling
                && impl_candidates.is_empty()
                && sibling_assoc_candidates.len() == 1
            {
                return Some(sibling_assoc_candidates.pop().unwrap());
            }
            // Refuse emitting a broken `()` placeholder when concrete/parameterized impls of
            // the domain bound exist (in-file or cross-file without `impl Bound for ()`) or
            // conflicting sibling assoc types exist in scope!
            if saw_parameterized_bound_impl
                || impl_candidates.len() >= 2
                || !sibling_assoc_candidates.is_empty()
                || saw_unusable_sibling
                || (world_has_bound_impls && !world_has_unit_impl)
            {
                return None;
            }
        }

        if needs_std_error_or_display && !needs_default {
            Some("core::convert::Infallible".to_owned())
        } else {
            Some("()".to_owned())
        }
    }
}

/// Extract concrete field type spellings (plus inner `T` of `PhantomData<T>`) from a struct's
/// `RECORD_FIELD_LIST` / `TUPLE_FIELD_LIST` AST node, avoiding attribute parens (`#[derive(...)]`)
/// and preserving lifetime syntax (e.g. `TypeVariableValue<'a>`).
fn extract_struct_field_or_phantom_inner_types(
    tree: &SyntaxTree,
    struct_nid: u32,
    src: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    let (field_list_nid, is_record) =
        if let Some(rl) = tree.find_child(struct_nid, SyntaxKind::RECORD_FIELD_LIST) {
            (rl, true)
        } else if let Some(tl) = tree.find_child(struct_nid, SyntaxKind::TUPLE_FIELD_LIST) {
            (tl, false)
        } else {
            return out;
        };
    let field_txt = tree.node_text(src, field_list_nid).trim();
    let inner = if is_record {
        field_txt
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
    } else {
        field_txt
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
    };
    let Some(body) = inner else {
        return out;
    };
    for part in split_top_level_commas_str(body) {
        let cleaned = strip_leading_field_attrs(part.trim());
        let ty_str = if is_record {
            let Some((_, rhs)) = cleaned.split_once(':') else {
                continue;
            };
            rhs.trim()
        } else {
            strip_leading_vis(cleaned).trim()
        };
        if ty_str.is_empty() {
            continue;
        }
        // Unwrap `PhantomData<Inner>` / `core::marker::PhantomData<Inner>` preserving lifetimes.
        if let Some(lt) = ty_str.find('<')
            && let Some(gt) = ty_str.rfind('>')
            && gt > lt
        {
            let head = ty_str[..lt].trim().rsplit("::").next().unwrap_or("");
            if head == "PhantomData" {
                let inner_ty = ty_str[lt + 1..gt].trim();
                if !inner_ty.is_empty() {
                    out.push(inner_ty.to_owned());
                    continue;
                }
            }
        }
        out.push(ty_str.to_owned());
    }
    out
}

/// Returns `true` iff a lifetime-parameterized trait impl header like
/// `impl<'de> VariantAccess<'de> for UnitVariant` universally implements the trait for a
/// concrete, lifetime-free `Self` type (`for<'de> UnitVariant: VariantAccess<'de>`), with no
/// type/const parameters, no `where` clause, no lifetime bounds (`'a: 'b`), no `'static`
/// pinning, and no repeated lifetime equality constraints (`Trait<'a, 'a>`).
fn impl_header_self_is_lifetime_universal(hdr_src: &str) -> bool {
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, hdr_src);
    let toks: Vec<(SyntaxKind, &str)> = (0..lexed.len())
        .filter_map(|i| {
            let k = lexed.kind(i);
            (!matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT))
                .then_some((k, lexed.text(i)))
        })
        .collect();
    let Some(impl_pos) = toks.iter().position(|(k, _)| *k == SyntaxKind::IMPL_KW) else {
        return false;
    };
    let mut i = impl_pos + 1;
    let mut declared_lts: Vec<&str> = Vec::new();
    if toks.get(i).is_some_and(|(k, _)| *k == SyntaxKind::L_ANGLE) {
        i += 1;
        while i < toks.len() && toks[i].0 != SyntaxKind::R_ANGLE {
            match toks[i].0 {
                SyntaxKind::LIFETIME_IDENT => {
                    let lt = toks[i].1;
                    if lt == "'static" || lt == "'_" || declared_lts.contains(&lt) {
                        return false;
                    }
                    declared_lts.push(lt);
                    i += 1;
                }
                SyntaxKind::COMMA => i += 1,
                _ => return false,
            }
        }
        if toks.get(i).is_none_or(|(k, _)| *k != SyntaxKind::R_ANGLE) {
            return false;
        }
        i += 1;
    }
    if declared_lts.is_empty() {
        return false;
    }
    let mut depth = 0i32;
    let mut for_pos = None;
    for (j, (k, _)) in toks.iter().enumerate().skip(i) {
        match k {
            SyntaxKind::L_ANGLE | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => depth += 1,
            SyntaxKind::R_ANGLE | SyntaxKind::R_PAREN | SyntaxKind::R_BRACK => depth -= 1,
            SyntaxKind::WHERE_KW if depth == 0 => return false,
            SyntaxKind::FOR_KW if depth == 0 && for_pos.is_none() => for_pos = Some(j),
            _ => {}
        }
    }
    let Some(for_pos) = for_pos else {
        return false;
    };
    let trait_toks = &toks[i..for_pos];
    let self_toks = &toks[for_pos + 1..];
    if trait_toks.is_empty() || self_toks.is_empty() {
        return false;
    }
    let mut used_lts: Vec<&str> = Vec::new();
    for &(k, txt) in trait_toks {
        if k == SyntaxKind::LIFETIME_IDENT {
            if !declared_lts.contains(&txt) || used_lts.contains(&txt) {
                return false;
            }
            used_lts.push(txt);
        }
    }
    self_toks.iter().all(|(k, _)| {
        matches!(
            k,
            SyntaxKind::IDENT
                | SyntaxKind::COLON
                | SyntaxKind::COLON2
                | SyntaxKind::SELF_TYPE_KW
                | SyntaxKind::CRATE_KW
                | SyntaxKind::SUPER_KW
        )
    })
}

fn strip_leading_field_attrs(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("#[") {
            let mut depth = 1i32;
            let mut end = None;
            for (i, b) in rest.bytes().enumerate() {
                match b {
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(i + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(e) = end {
                s = &rest[e..];
                continue;
            }
        }
        return s;
    }
}

fn strip_leading_vis(s: &str) -> &str {
    let s = s.trim_start();
    let Some(rest) = s.strip_prefix("pub") else {
        return s;
    };
    if rest.starts_with('(') {
        if let Some(close) = rest.find(')') {
            return rest[close + 1..].trim_start();
        }
    } else if rest.chars().next().is_some_and(char::is_whitespace) {
        return rest.trim_start();
    }
    s
}

fn refine_rpitit_iter_return(sig: &str) -> String {
    if !sig.contains("impl ") || !sig.contains("Iterator<") {
        return sig.to_owned();
    }
    // Locate top-level `->` outside parens/angles/brackets.
    let bytes = sig.as_bytes();
    let mut paren = 0i32;
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut arrow_pos = None;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'-' if paren == 0 && angle == 0 && brack == 0 && bytes[i + 1] == b'>' => {
                arrow_pos = Some(i + 2);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let Some(ret_start) = arrow_pos else {
        return sig.to_owned();
    };
    let ret_end =
        find_top_level_where_pos(&sig[ret_start..]).map_or(sig.len(), |rel| ret_start + rel);
    let ret_slice = &sig[ret_start..ret_end];
    let Some(impl_rel) = ret_slice.find("impl ") else {
        return sig.to_owned();
    };
    let after_impl = &ret_slice[impl_rel + 5..];
    let trimmed = after_impl.trim_start();
    let trim_skip = after_impl.len() - trimmed.len();
    let trait_rest = trimmed
        .strip_prefix("core::iter::")
        .or_else(|| trimmed.strip_prefix("std::iter::"))
        .unwrap_or(trimmed);
    let after_trait_name = trait_rest
        .strip_prefix("IntoIterator")
        .or_else(|| trait_rest.strip_prefix("Iterator"));
    let Some(after_tn) = after_trait_name else {
        return sig.to_owned();
    };
    let after_tn = after_tn.trim_start();
    if !after_tn.starts_with('<') {
        return sig.to_owned();
    }
    // Find balanced closing `>` of `IntoIterator<Item = ...>`.
    let mut depth = 0i32;
    let mut close_rel = None;
    for (idx, b) in after_tn.bytes().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    close_rel = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close_idx) = close_rel else {
        return sig.to_owned();
    };
    let inner = after_tn[1..close_idx].trim();
    let Some(item_ty) = inner.strip_prefix("Item").and_then(|s| {
        let s = s.trim_start();
        s.strip_prefix('=').map(str::trim)
    }) else {
        return sig.to_owned();
    };
    if item_ty.is_empty() {
        return sig.to_owned();
    }
    // Calculate end offset of `impl ...Iterator<Item = ...>` inside `ret_slice`.
    let trait_prefix_len = (trimmed.len() - after_tn.len()) + close_idx + 1;
    let replace_start = ret_start + impl_rel;
    let replace_end = ret_start + impl_rel + 5 + trim_skip + trait_prefix_len;
    // Don't rewrite if followed by extra `+ ExtraBound` that `core::iter::Empty` may not satisfy.
    if sig[replace_end..ret_end].trim_start().starts_with('+') {
        return sig.to_owned();
    }
    format!(
        "{}core::iter::Empty<{item_ty}>{}",
        &sig[..replace_start],
        &sig[replace_end..]
    )
}

fn find_top_level_where_pos(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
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
                && s[i..].starts_with("where")
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
                && bytes
                    .get(i + 5)
                    .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_') =>
            {
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_top_level_eq_rhs(sig: &str) -> Option<&str> {
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut brack = 0i32;
    for (i, b) in sig.bytes().enumerate() {
        match b {
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'=' if angle == 0 && paren == 0 && brack == 0 => {
                let rhs = sig[i + 1..].trim().trim_end_matches(';').trim();
                return (!rhs.is_empty()).then_some(rhs);
            }
            _ => {}
        }
    }
    None
}

fn expr_text_syntactically_diverges(rhs: &str) -> bool {
    let mut t = rhs.trim().trim_end_matches(',').trim();
    if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        t = inner.trim();
        if let Some(last) = t.rsplit(';').find(|s| !s.trim().is_empty()) {
            t = last.trim();
        }
    }
    t.starts_with("return")
        && t[6..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_')
        || t.starts_with("break")
            && t[5..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric() && c != '_')
        || t.starts_with("continue")
            && t[8..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric() && c != '_')
        || t.starts_with("todo!")
        || t.starts_with("unimplemented!")
        || t.starts_with("unreachable!")
        || t.starts_with("panic!")
}

fn param_type_is_unsized_shared_ref(ty_str: &str) -> bool {
    let mut s = ty_str.trim();
    let Some(rest) = s.strip_prefix('&') else {
        return false;
    };
    s = rest.trim_start();
    // Skip optional lifetime `'a `
    if let Some(after_lt) = s.strip_prefix('\'') {
        s = after_lt
            .trim_start_matches(|c: char| c.is_alphanumeric() || c == '_')
            .trim_start();
    }
    if s.starts_with("mut") && s[3..].chars().next().is_some_and(|c| c.is_whitespace()) {
        return false;
    }
    if s.starts_with('[') && s.ends_with(']') && !s.contains(';') {
        return true;
    }
    let last_seg = s.rsplit("::").next().unwrap_or(s).trim();
    matches!(last_seg, "str" | "Path" | "OsStr" | "CStr")
}

fn default_assoc_type_placeholder(trait_member_sig: &str) -> &'static str {
    let Some((_, after_colon)) = trait_member_sig.split_once(':') else {
        return "()";
    };
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, after_colon);
    let mut angle = 0i32;
    let mut needs_error_or_display = false;
    let mut needs_default = false;
    let mut prev_seg = "";
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() {
            continue;
        }
        match k {
            SyntaxKind::L_ANGLE => angle += 1,
            SyntaxKind::R_ANGLE => angle = (angle - 1).max(0),
            SyntaxKind::EQ | SyntaxKind::SEMICOLON if angle == 0 => break,
            SyntaxKind::PLUS if angle == 0 => prev_seg = "",
            SyntaxKind::IDENT if angle == 0 => {
                let t = lexed.text(i);
                // Ignore path prefixes (`std::error::Error` -> wait for final segment before `+`/EOF/`<`)
                let next_non_trivia = ((i + 1)..lexed.len())
                    .find(|&j| !lexed.kind(j).is_trivia())
                    .map(|j| lexed.kind(j));
                if next_non_trivia == Some(SyntaxKind::COLON) {
                    prev_seg = t;
                    continue;
                }
                match t {
                    "Display" | "StdError" => needs_error_or_display = true,
                    "Error" if !matches!(prev_seg, "de" | "ser" | "serde") => {
                        needs_error_or_display = true;
                    }
                    "Default" => needs_default = true,
                    _ => {}
                }
                prev_seg = t;
            }
            _ => {}
        }
    }
    if needs_error_or_display && !needs_default {
        "core::convert::Infallible"
    } else {
        "()"
    }
}

/// Split a delimiter inner slice on top-level `,` tokens (outside nested `()`, `{}`, `[]`).
fn split_top_level_commas_str(s: &str) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        b',',
        crate::text_scan::TopLevelScanOpts {
            trim_non_empty: true,
            ..Default::default()
        },
    )
}

/// Returns `true` when `IDENT_PAT` is an irrefutable variable binding (`x`, `_x`, `mut x`, `ref y`)
/// rather than a bare uppercase unit-variant/const path (`None`, `Red`).
fn ast_ident_pat_is_binding(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    pat_idx: u32,
) -> bool {
    let n = &tree.nodes[pat_idx as usize];
    let has_binding_kw = n.children.iter().any(|&c| {
        matches!(
            c,
            Child::Tok(t) if matches!(tree.tokens[t as usize].kind, SyntaxKind::REF_KW | SyntaxKind::MUT_KW)
        )
    });
    if has_binding_kw {
        return true;
    }
    let Some(name_node) = tree.find_child(pat_idx, SyntaxKind::NAME) else {
        return false;
    };
    let Some(tid) = tree.first_ident_tok(name_node) else {
        return false;
    };
    let ident = crate::sig::strip_raw_ident(tree.tok_text(src, tid));
    ident
        .chars()
        .next()
        .is_some_and(|c| c == '_' || c.is_lowercase())
}

/// Syntax-tree irrefutability check for sub-patterns inside enum variant payloads (`_`, `..`,
/// `[ref] [mut] x`, `&[mut] <irrefutable>`, `(<irrefutable>, ...)`, `x @ <irrefutable>`).
/// Conservatively returns `false` for nominal constructors (`Some(...)`, `None`, `Err(...)`),
/// literals, ranges, slice patterns, and macros so `fill_match_arms` never drops required arms.
fn ast_pat_is_irrefutable(tree: &crate::syntax_tree::SyntaxTree, src: &str, pat_idx: u32) -> bool {
    let n = &tree.nodes[pat_idx as usize];
    match n.kind {
        SyntaxKind::WILDCARD_PAT | SyntaxKind::REST_PAT => true,
        SyntaxKind::PAREN_PAT | SyntaxKind::REF_PAT | SyntaxKind::BOX_PAT => n
            .children
            .iter()
            .find_map(|&c| match c {
                Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => Some(cid),
                _ => None,
            })
            .is_some_and(|inner| ast_pat_is_irrefutable(tree, src, inner)),
        SyntaxKind::IDENT_PAT => {
            if let Some(sub) = n.children.iter().find_map(|&c| match c {
                Child::Node(cid)
                    if !matches!(
                        tree.nodes[cid as usize].kind,
                        SyntaxKind::NAME | SyntaxKind::ATTR
                    ) =>
                {
                    Some(cid)
                }
                _ => None,
            }) {
                ast_pat_is_irrefutable(tree, src, sub)
            } else {
                ast_ident_pat_is_binding(tree, src, pat_idx)
            }
        }
        SyntaxKind::TUPLE_PAT => n
            .children
            .iter()
            .filter_map(|&c| match c {
                Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => Some(cid),
                _ => None,
            })
            .all(|el| ast_pat_is_irrefutable(tree, src, el)),
        SyntaxKind::OR_PAT => n
            .children
            .iter()
            .filter_map(|&c| match c {
                Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => Some(cid),
                _ => None,
            })
            .any(|br| ast_pat_is_irrefutable(tree, src, br)),
        _ => false,
    }
}

/// Extract `(optional_prefix, variant_name)` from a `PATH` AST node inside a match arm pattern.
fn extract_pat_path_prefix_and_variant(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    path_idx: u32,
) -> Option<(Option<String>, String)> {
    let raw = tree.node_text(src, path_idx);
    let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    if let Some((prefix, vname)) = compact.rsplit_once("::") {
        if !vname.is_empty() {
            return Some((Some(prefix.to_owned()), vname.to_owned()));
        }
        return None;
    }
    Some((None, compact))
}

/// Walk a `MATCH_ARM` pattern AST node (`OR_PAT`, `@` bindings, `PATH_PAT`, `TUPLE_STRUCT_PAT`,
/// `RECORD_PAT`, etc.), recording irrefutably-covered enum variants. Returns `true` if any branch
/// is an irrefutable catch-all (`_`, `other`, `&x`, `..`) so `fill_match_arms` should bail out.
fn collect_match_arm_pattern_branches(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    pat_idx: u32,
    covered: &mut FxHashSet<String>,
    seen_bare_variants: &mut FxHashSet<String>,
    arm_enum_prefix: &mut Option<String>,
    has_bare_variant_arm: &mut bool,
) -> bool {
    let n = &tree.nodes[pat_idx as usize];
    match n.kind {
        SyntaxKind::WILDCARD_PAT | SyntaxKind::REST_PAT => true,
        SyntaxKind::OR_PAT => n.children.iter().any(|&c| match c {
            Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => {
                collect_match_arm_pattern_branches(
                    tree,
                    src,
                    cid,
                    covered,
                    seen_bare_variants,
                    arm_enum_prefix,
                    has_bare_variant_arm,
                )
            }
            _ => false,
        }),
        SyntaxKind::PAREN_PAT | SyntaxKind::REF_PAT | SyntaxKind::BOX_PAT => n
            .children
            .iter()
            .find_map(|&c| match c {
                Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => Some(cid),
                _ => None,
            })
            .is_some_and(|inner| {
                collect_match_arm_pattern_branches(
                    tree,
                    src,
                    inner,
                    covered,
                    seen_bare_variants,
                    arm_enum_prefix,
                    has_bare_variant_arm,
                )
            }),
        SyntaxKind::IDENT_PAT => {
            if let Some(sub) = n.children.iter().find_map(|&c| match c {
                Child::Node(cid)
                    if !matches!(
                        tree.nodes[cid as usize].kind,
                        SyntaxKind::NAME | SyntaxKind::ATTR
                    ) =>
                {
                    Some(cid)
                }
                _ => None,
            }) {
                return collect_match_arm_pattern_branches(
                    tree,
                    src,
                    sub,
                    covered,
                    seen_bare_variants,
                    arm_enum_prefix,
                    has_bare_variant_arm,
                );
            }
            if ast_ident_pat_is_binding(tree, src, pat_idx) {
                return true;
            }
            if let Some(name_node) = tree.find_child(pat_idx, SyntaxKind::NAME)
                && let Some(tid) = tree.first_ident_tok(name_node)
            {
                let vname = tree.tok_text(src, tid);
                if vname.chars().next().is_some_and(|c| c.is_uppercase()) {
                    seen_bare_variants.insert(vname.to_owned());
                    covered.insert(vname.to_owned());
                    *has_bare_variant_arm = true;
                }
            }
            false
        }
        SyntaxKind::PATH_PAT | SyntaxKind::TUPLE_STRUCT_PAT | SyntaxKind::RECORD_PAT => {
            let Some(path_node) = tree.find_child(pat_idx, SyntaxKind::PATH) else {
                return false;
            };
            let Some((prefix_opt, vname)) =
                extract_pat_path_prefix_and_variant(tree, src, path_node)
            else {
                return false;
            };
            let irrefutable = match n.kind {
                SyntaxKind::PATH_PAT => true,
                SyntaxKind::TUPLE_STRUCT_PAT => n
                    .children
                    .iter()
                    .filter_map(|&c| match c {
                        Child::Node(cid)
                            if !matches!(
                                tree.nodes[cid as usize].kind,
                                SyntaxKind::PATH | SyntaxKind::ATTR
                            ) =>
                        {
                            Some(cid)
                        }
                        _ => None,
                    })
                    .all(|arg| ast_pat_is_irrefutable(tree, src, arg)),
                SyntaxKind::RECORD_PAT => tree
                    .find_child(pat_idx, SyntaxKind::RECORD_PAT_FIELD_LIST)
                    .is_none_or(|fl| {
                        tree.nodes[fl as usize]
                            .children
                            .iter()
                            .filter_map(|&c| match c {
                                Child::Node(cid) => Some(cid),
                                _ => None,
                            })
                            .all(|field_or_rest| {
                                let fk = tree.nodes[field_or_rest as usize].kind;
                                if matches!(fk, SyntaxKind::REST_PAT | SyntaxKind::ATTR) {
                                    return true;
                                }
                                if fk != SyntaxKind::RECORD_PAT_FIELD {
                                    return ast_pat_is_irrefutable(tree, src, field_or_rest);
                                }
                                // `RECORD_PAT_FIELD` contains either `NAME_REF : <pat>` or shorthand `IDENT_PAT`.
                                let mut saw_pat = false;
                                for &fc in &tree.nodes[field_or_rest as usize].children {
                                    if let Child::Node(fcid) = fc {
                                        let fck = tree.nodes[fcid as usize].kind;
                                        if matches!(fck, SyntaxKind::NAME_REF | SyntaxKind::ATTR) {
                                            continue;
                                        }
                                        saw_pat = true;
                                        if !ast_pat_is_irrefutable(tree, src, fcid) {
                                            return false;
                                        }
                                    }
                                }
                                saw_pat
                            })
                    }),
                _ => false,
            };
            if let Some(prefix) = prefix_opt {
                if irrefutable {
                    covered.insert(vname);
                }
                if arm_enum_prefix.is_none() {
                    *arm_enum_prefix = Some(prefix);
                }
            } else if vname.chars().next().is_some_and(|c| c.is_uppercase()) {
                seen_bare_variants.insert(vname.clone());
                if irrefutable {
                    covered.insert(vname);
                }
                *has_bare_variant_arm = true;
            }
            false
        }
        _ => false,
    }
}

/// Compute the semantic byte offset to query `goto_type_def` for a `match` scrutinee expression,
/// avoiding argument identifiers inside `match make_color(other_arg)` or `match map.get(&key)`.
fn scrutinee_type_probe_offset(
    tree: &crate::syntax_tree::SyntaxTree,
    mut node_idx: u32,
    src: &str,
) -> u32 {
    use crate::syntax_tree::Child;

    for _ in 0..8 {
        let n = &tree.nodes[node_idx as usize];
        match n.kind {
            SyntaxKind::PAREN_EXPR
            | SyntaxKind::REF_EXPR
            | SyntaxKind::PREFIX_EXPR
            | SyntaxKind::TRY_EXPR
            | SyntaxKind::AWAIT_EXPR
            | SyntaxKind::CALL_EXPR => {
                if let Some(child_idx) = n.children.iter().find_map(|&ch| match ch {
                    Child::Node(c)
                        if !matches!(
                            tree.nodes[c as usize].kind,
                            SyntaxKind::ARG_LIST | SyntaxKind::GENERIC_ARG_LIST
                        ) =>
                    {
                        Some(c)
                    }
                    _ => None,
                }) {
                    node_idx = child_idx;
                    continue;
                }
                break;
            }
            SyntaxKind::METHOD_CALL_EXPR | SyntaxKind::FIELD_EXPR => {
                if let Some(nr) = n.children.iter().find_map(|&ch| match ch {
                    Child::Node(c) if tree.nodes[c as usize].kind == SyntaxKind::NAME_REF => {
                        Some(c)
                    }
                    _ => None,
                }) {
                    return tree.nodes[nr as usize].byte_start;
                }
                break;
            }
            _ => break,
        }
    }
    let n = &tree.nodes[node_idx as usize];
    let Some(slice) = src.get(n.byte_start as usize..n.byte_end as usize) else {
        return n.byte_start;
    };
    let mut last_ident_start: Option<usize> = None;
    for (idx, ch) in slice.trim_end().char_indices().rev() {
        if ch == '_' || ch.is_alphanumeric() {
            last_ident_start = Some(idx);
            break;
        }
    }
    match last_ident_start {
        Some(rel) => n.byte_start + rel as u32,
        None => n.byte_start,
    }
}

/// Scan outer attributes immediately preceding (`prefix`) and leading (`head`) a sysroot trait
/// member for `#[unstable(...)]` and `#[rustc_default_body_unstable(...)]`, stopping at any
/// previous item or declaration token so attributes from sibling items never bleed across.
fn scan_outer_stability_attrs(prefix: &str, head: &str) -> (bool, bool) {
    let mut is_unstable = false;
    let mut default_body_unstable = false;

    let mut check_attr = |attr: &str| {
        let t = attr.trim();
        if t.starts_with("#[unstable(") {
            is_unstable = true;
        } else if t.starts_with("#[rustc_default_body_unstable(") {
            default_body_unstable = true;
        }
    };

    // 1. Scan backward across outer attributes / comments / blank lines before `span_start`.
    let mut bracket_depth: i32 = 0;
    let mut attr_lines_rev: Vec<&str> = Vec::new();
    for line in prefix.lines().rev() {
        let t = line.trim();
        if bracket_depth == 0 {
            if t.is_empty() || t.starts_with("//") {
                continue;
            }
            if t.ends_with(']') {
                if t.starts_with("#[") && t.matches('[').count() == t.matches(']').count() {
                    for seg in t.split("#[").skip(1) {
                        let reconstructed = format!("#[{seg}");
                        check_attr(&reconstructed);
                    }
                    continue;
                }
                let opens = t.matches('[').count() as i32;
                let closes = t.matches(']').count() as i32;
                bracket_depth += closes - opens;
                attr_lines_rev.push(t);
                if bracket_depth <= 0 {
                    bracket_depth = 0;
                    let joined = attr_lines_rev.drain(..).rev().collect::<Vec<_>>().join(" ");
                    check_attr(&joined);
                }
                continue;
            }
            break;
        } else {
            let opens = t.matches('[').count() as i32;
            let closes = t.matches(']').count() as i32;
            bracket_depth += closes - opens;
            attr_lines_rev.push(t);
            if bracket_depth <= 0 {
                bracket_depth = 0;
                let joined = attr_lines_rev.drain(..).rev().collect::<Vec<_>>().join(" ");
                check_attr(&joined);
            }
        }
    }

    // 2. Scan forward across any leading outer attributes inside `span_start..`.
    let mut fwd_depth: i32 = 0;
    let mut fwd_buf = String::new();
    for line in head.lines() {
        let t = line.trim();
        if fwd_depth == 0 {
            if t.is_empty() || t.starts_with("//") {
                continue;
            }
            if t.starts_with("#[") {
                let opens = t.matches('[').count() as i32;
                let closes = t.matches(']').count() as i32;
                if opens <= closes {
                    for seg in t.split("#[").skip(1) {
                        let reconstructed = format!("#[{seg}");
                        check_attr(&reconstructed);
                    }
                } else {
                    fwd_depth = opens - closes;
                    fwd_buf.clear();
                    fwd_buf.push_str(t);
                }
                continue;
            }
            break;
        } else {
            fwd_buf.push(' ');
            fwd_buf.push_str(t);
            let opens = t.matches('[').count() as i32;
            let closes = t.matches(']').count() as i32;
            fwd_depth += opens - closes;
            if fwd_depth <= 0 {
                fwd_depth = 0;
                check_attr(&fwd_buf);
                fwd_buf.clear();
            }
        }
    }

    (is_unstable, default_body_unstable)
}

#[cfg(test)]
mod tests {
    use rsym_parser::Edition;

    use super::{
        folding_ranges_in_source, scan_outer_stability_attrs, selection_ranges_in_source,
        syntax_diagnostics_in_source,
    };

    #[test]
    fn scan_outer_stability_attrs_handles_preceding_and_multiline_without_bleed() {
        // Rust 1.100.1 `core::ops::Drop::drop`: attributes sit BEFORE `rec.span_start` (`fn drop`).
        let prefix = concat!(
            "    /// Doc comment\n",
            "    #[stable(feature = \"rust1\", since = \"1.0.0\")]\n",
            "    #[rustc_default_body_unstable(feature = \"pin_ergonomics\", issue = \"130494\")]\n",
            "    ",
        );
        let head =
            "fn drop(&mut self) {\n    unsafe { Drop::pin_drop(Pin::new_unchecked(self)) }\n}";
        assert_eq!(scan_outer_stability_attrs(prefix, head), (false, true));

        // Multi-line `#[unstable(\n...\n)]` before `span_start`.
        let multi = "    #[unstable(\n        feature = \"pin_ergonomics\",\n        issue = \"130494\",\n    )]\n    ";
        assert_eq!(
            scan_outer_stability_attrs(multi, "fn pin_drop(self: Pin<&mut Self>) {}"),
            (true, false)
        );

        // Must NOT bleed attributes across a sibling item's closing brace or semicolon.
        let no_bleed =
            "    #[unstable(feature = \"x\", issue = \"1\")]\n    fn prev(&self) {}\n\n    ";
        assert_eq!(
            scan_outer_stability_attrs(no_bleed, "fn next(&self);"),
            (false, false)
        );

        // `#[rustc_const_unstable(...)]` must NOT mark a stable method as unstable.
        let const_u = "    #[rustc_const_unstable(feature = \"const_ops\", issue = \"1\")]\n    ";
        assert_eq!(
            scan_outer_stability_attrs(const_u, "fn next(&self);"),
            (false, false)
        );
    }

    #[test]
    fn syntax_diagnostics_respects_rust_edition_for_gen_identifier() {
        let src = "fn gen() -> u32 { 1 }\n";
        assert!(
            syntax_diagnostics_in_source(src, Edition::Edition2021, 16).is_empty(),
            "Rust 2021 must accept `fn gen()` without syntax errors"
        );
        assert!(
            !syntax_diagnostics_in_source(src, Edition::Edition2024, 16).is_empty(),
            "Rust 2024 reserves `gen` as a keyword"
        );
    }

    #[test]
    fn selection_ranges_start_at_cursor_point_and_expand_monotonically() {
        let src = "fn f(x: u32) { let y = x.saturating_add(1); }\n";
        let off = src.find("saturating_add").unwrap() as u32;
        let chains = selection_ranges_in_source(src, &[off]);
        assert_eq!(chains.len(), 1);
        let chain = &chains[0];
        assert_eq!(chain[0], (off, off));
        assert_eq!(chain[1], (off, off + "saturating_add".len() as u32));
        for w in chain.windows(2) {
            assert!(w[1].0 <= w[0].0 && w[1].1 >= w[0].1 && w[1] != w[0]);
        }
        assert_eq!(chain.last().copied(), Some((0, src.len() as u32)));
    }

    #[test]
    fn folding_ranges_phase2_return_type_params_comments_mods_consts_and_match_arms() {
        // 1. Multi-line `-> (\n bool,\n bool,\n)` emits exactly ONE return-type fold (no dup parens/fn).
        let ret_src = "\nfn foo()-> (\n    bool,\n    bool,\n) { (true, true) }\n";
        let ret_folds = folding_ranges_in_source(ret_src);
        assert_eq!(ret_folds.len(), 1, "ret_folds: {ret_folds:?}");
        assert_eq!(
            &ret_src[ret_folds[0].start_byte as usize..ret_folds[0].end_byte as usize],
            "-> (\n    bool,\n    bool,\n)"
        );

        // 2. Multi-line fn params with single-line `{}` body folds both function and arglist.
        let param_src = "\nfn foo(\n    x: i32,\n    y: String,\n) {}\n";
        let param_folds = folding_ranges_in_source(param_src);
        assert_eq!(param_folds.len(), 2, "param_folds: {param_folds:?}");

        // 3. Comment flavors (`///` vs `//`) stay separate; `// region`..`// endregion` emits region.
        let cmt_src = "/// doc1\n/// doc2\n// c1\n// c2\n// region demo\nconst A: u8 = 1;\nconst B: u8 = 2;\n// endregion\n";
        let cmt_folds = folding_ranges_in_source(cmt_src);
        assert!(
            cmt_folds.iter().any(|f| f.kind == Some("comment")
                && &cmt_src[f.start_byte as usize..f.end_byte as usize] == "/// doc1\n/// doc2"),
            "doc comment group: {cmt_folds:?}"
        );
        assert!(
            cmt_folds.iter().any(|f| f.kind == Some("comment")
                && &cmt_src[f.start_byte as usize..f.end_byte as usize] == "// c1\n// c2"),
            "plain comment group: {cmt_folds:?}"
        );
        assert!(
            cmt_folds.iter().any(|f| f.kind == Some("region")),
            "region fold: {cmt_folds:?}"
        );
        assert!(
            cmt_folds.iter().any(|f| f.kind.is_none()
                && &cmt_src[f.start_byte as usize..f.end_byte as usize]
                    == "const A: u8 = 1;\nconst B: u8 = 2;"),
            "consecutive const fold: {cmt_folds:?}"
        );

        // 4. Multi-line tail expr without 2-dot chain overlap.
        let tail_src = "\nfn f() {\n    let x = 1;\n\n    some_function()\n        .chain()\n        .method()\n}\n";
        let tail_folds = folding_ranges_in_source(tail_src);
        assert_eq!(tail_folds.len(), 2, "tail_folds: {tail_folds:?}");
    }

    #[test]
    fn selection_ranges_phase2_lists_strings_comments_and_macros() {
        // 1. Word-boundary list item must select the identifier, never adjacent space `' '`.
        let list_src = "fn foo<T: Copy + Display>() {}";
        let copy_end = (list_src.find("Copy").unwrap() + "Copy".len()) as u32;
        let chain = &selection_ranges_in_source(list_src, &[copy_end])[0];
        let texts: Vec<&str> = chain
            .iter()
            .skip(1)
            .map(|&(s, e)| &list_src[s as usize..e as usize])
            .collect();
        assert_eq!(texts[0], "Copy", "first step: {texts:?}");
        assert_eq!(texts[1], "Copy + ", "second step with `+ `: {texts:?}");

        // 2. Single-line string selects word first; wide non-word chars jump straight to literal.
        let str_src = "fn f() { let _ = \"hello world\"; let _ = \"════\"; }";
        let word_off = (str_src.find("world").unwrap() + 2) as u32;
        let wide_off = (str_src.find('═').unwrap() + '═'.len_utf8()) as u32;
        let res = selection_ranges_in_source(str_src, &[word_off, wide_off]);
        assert_eq!(
            &str_src[res[0][1].0 as usize..res[0][1].1 as usize],
            "world"
        );
        assert_eq!(
            &str_src[res[1][1].0 as usize..res[1][1].1 as usize],
            "\"════\""
        );

        // 3. Comment word -> comment -> contiguous comment group.
        let cmt_src = "// alpha beta\n// gamma\nfn f() {}\n";
        let beta_off = (cmt_src.find("beta").unwrap() + 1) as u32;
        let cchain = &selection_ranges_in_source(cmt_src, &[beta_off])[0];
        let ctexts: Vec<&str> = cchain
            .iter()
            .skip(1)
            .map(|&(s, e)| &cmt_src[s as usize..e as usize])
            .collect();
        assert_eq!(ctexts[0], "beta", "comment word: {ctexts:?}");
        assert_eq!(ctexts[1], "// alpha beta", "single comment: {ctexts:?}");
        assert_eq!(
            ctexts[2], "// alpha beta\n// gamma",
            "comment group: {ctexts:?}"
        );

        // 4. Inner AST unwrapping inside macro call token tree.
        let mac_src = "m! { fn foo(name: usize) {} }";
        let name_off = (mac_src.find("name").unwrap() + 1) as u32;
        let mchain = &selection_ranges_in_source(mac_src, &[name_off])[0];
        let mtexts: Vec<&str> = mchain
            .iter()
            .skip(1)
            .map(|&(s, e)| &mac_src[s as usize..e as usize])
            .collect();
        assert_eq!(mtexts[0], "name", "macro inner ident: {mtexts:?}");
        assert!(
            mtexts.contains(&"name: usize"),
            "macro inner param: {mtexts:?}"
        );
    }

    #[test]
    fn folding_ranges_try_op_breaks_method_chain_while_unbroken_chain_folds() {
        // `?` breaks a dot-method chain -> only block + let-stmt fold (2 folds, matching RA).
        let try_src = concat!(
            "fn main() {\n",
            "    let result = some_value\n",
            "        .method1()\n",
            "        .method2()?\n",
            "        .method3();\n",
            "}\n",
        );
        let try_folds = folding_ranges_in_source(try_src);
        assert_eq!(
            try_folds.len(),
            2,
            "expected block + stmt folds: {try_folds:?}"
        );

        // Unbroken 3-dot chain still emits its method-chain fold (`lsp_e2e` contract).
        let unbroken = concat!(
            "fn main() {\n",
            "    let _c = [1, 2, 3]\n",
            "        .iter()\n",
            "        .copied()\n",
            "        .count();\n",
            "}\n",
        );
        let unbroken_folds = folding_ranges_in_source(unbroken);
        assert!(
            unbroken_folds.len() >= 3,
            "unbroken chain must fold: {unbroken_folds:?}"
        );
    }
}
