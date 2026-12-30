//! Path-qualified (`::`) completion for modules, enums, types, traits, and re-exports.

use super::*;

pub(super) const PATH_COMP_DUMMY_IDENT: &str = "__rsym_path_comp";

/// Cheap zero-allocation prefilter: returns `true` iff `src` contains a
/// `struct`/`enum`/`union`/`trait`/`type`/`mod` keyword immediately followed by `ident`
/// (tolerating whitespace and `r#`), so hot non-local `Path::member` completions skip
/// lexical local-item binding checks altogether.
pub(super) fn src_may_declare_local_type(src: &str, ident: &str) -> bool {
    let target = strip_raw_ident(ident);
    if target.is_empty() {
        return false;
    }
    let bytes = src.as_bytes();
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut pos = 0;
    while let Some(rel) = src[pos..].find(target) {
        let idx = pos + rel;
        let after = idx + target.len();
        pos = after;
        if after < bytes.len() && is_ident_byte(bytes[after]) {
            continue;
        }
        let mut left = idx;
        if left >= 2 && &bytes[left - 2..left] == b"r#" {
            left -= 2;
        }
        if left > 0 && is_ident_byte(bytes[left - 1]) {
            continue;
        }
        while left > 0 && bytes[left - 1].is_ascii_whitespace() {
            left -= 1;
        }
        for kw in ["struct", "enum", "union", "trait", "type", "mod"] {
            let kw_b = kw.as_bytes();
            if left >= kw_b.len()
                && &bytes[left - kw_b.len()..left] == kw_b
                && (left == kw_b.len() || !is_ident_byte(bytes[left - kw_b.len() - 1]))
            {
                return true;
            }
        }
    }
    false
}

/// Request bundle for [`NavEngine::complete_path_members`].
#[derive(Clone, Copy)]
pub(super) struct PathCompleteReq<'a> {
    pub from_crate: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub resolved_path: &'a Path,
    pub src: &'a str,
    pub byte_offset: u32,
    pub tree: &'a crate::syntax_tree::SyntaxTree,
    pub segments: &'a [String],
    pub is_global: bool,
    pub prefix: &'a str,
    pub in_use: bool,
    pub allow_snippet: bool,
    pub allow_record_snippet: bool,
    pub allow_assoc_types: bool,
    pub allow_unstable: bool,
    pub overlay: Option<&'a DirtyOverlay>,
    pub limit: usize,
    pub cancel: Option<&'a AtomicBool>,
}

/// Request bundle for [`NavEngine::complete_local_item_assoc_members`].
#[derive(Clone, Copy)]
pub(super) struct LocalItemAssocReq<'a> {
    pub tree: &'a crate::syntax_tree::SyntaxTree,
    pub crate_id: u16,
    pub src: &'a str,
    pub byte_offset: u32,
    pub decl_block_nid: u32,
    pub item_nid: u32,
    pub item_kind: rsym_parser::SyntaxKind,
    pub prefix: &'a str,
    pub in_use: bool,
    pub allow_snippet: bool,
    pub allow_record_snippet: bool,
    pub allow_assoc_types: bool,
    pub overlay: Option<&'a DirtyOverlay>,
    pub limit: usize,
}

#[derive(Clone, Copy)]
struct PathCompleteCtx<'a> {
    req: PathCompleteReq<'a>,
    site_ctx: &'a CompletionSiteCtx,
    prefix_start: u32,
    after_cursor_slice: &'a str,
    strict_type_only: bool,
    in_pattern: bool,
    allow_assoc_types: bool,
    followed_by_bang: bool,
}

impl<'a> PathCompleteCtx<'a> {
    #[inline]
    fn path_matches(&self, cand: &str) -> bool {
        self.req.in_use || in_scope_prefix_matches(cand, self.req.prefix)
    }

    #[inline]
    fn import_ctx(&self, allow_restricted: bool) -> ImportCompleteCtx<'a> {
        ImportCompleteCtx {
            allow_restricted,
            prefix: self.req.prefix,
            in_use: self.req.in_use,
            followed_by_bang: self.followed_by_bang,
            allow_snippet: self.req.allow_snippet,
            strict_type_only: self.strict_type_only,
            in_pattern: self.in_pattern,
            overlay: self.req.overlay,
            limit: self.req.limit,
        }
    }
}

#[derive(Default)]
struct PathCompleteAcc {
    items: Vec<CompletionCandidate>,
    seen: FxHashSet<String>,
    seen_import_mods: FxHashSet<GlobalDefId>,
    truncated: bool,
    is_module_container: bool,
}

#[derive(Clone, Copy)]
struct ImportCompleteCtx<'a> {
    allow_restricted: bool,
    prefix: &'a str,
    in_use: bool,
    followed_by_bang: bool,
    allow_snippet: bool,
    strict_type_only: bool,
    in_pattern: bool,
    overlay: Option<&'a DirtyOverlay>,
    limit: usize,
}

struct ImportOut<'a> {
    seen: &'a mut FxHashSet<String>,
    seen_mods: &'a mut FxHashSet<GlobalDefId>,
    items: &'a mut Vec<CompletionCandidate>,
    truncated: &'a mut bool,
}

#[derive(Clone, Copy)]
struct DerivedAssocCtx<'a> {
    from_crate: u16,
    prefix: &'a str,
    allow_snippet: bool,
    overlay: Option<&'a DirtyOverlay>,
    limit: usize,
}

enum PathContainerLookup {
    Early(CompletionResult),
    Containers(Vec<GlobalDefId>),
}

/// Extract `#[derive(...)]` trait names from both the leading attribute window and the node header
/// before `struct ` / `enum `.
fn extract_node_derive_names(src: &str, byte_start: u32, byte_end: u32) -> Vec<String> {
    let start = byte_start as usize;
    let attr_win = window_before_byte(src, start, 512);
    let mut hi = (start + 512).min(byte_end as usize).min(src.len());
    while hi > start.min(src.len()) && !src.is_char_boundary(hi) {
        hi -= 1;
    }
    let lo = start.min(hi);
    let node_head = &src[lo..hi];
    let kw_cut = node_head
        .find("struct ")
        .or_else(|| node_head.find("enum "))
        .unwrap_or(0);
    let mut derives = extract_derive_names_from_window(attr_win);
    for d in extract_derive_names_from_window(&node_head[..kw_cut]) {
        if !derives.contains(&d) {
            derives.push(d);
        }
    }
    derives
}

impl NavEngine {
    fn emit_assoc_def_candidate(
        &self,
        child: GlobalDefId,
        ci: &crate::resolver::DefSummary,
        allow_snippet: bool,
        non_self_tier: u8,
        items: &mut Vec<CompletionCandidate>,
    ) {
        let kind_str = ci.kind.as_str();
        let (label_detail, insert_snippet) = self.detail_and_snippet_for_crate(
            child.crate_id,
            kind_str,
            &ci.name,
            &ci.signature,
            allow_snippet,
            false,
        );
        items.push(make_candidate(
            ci.name.clone(),
            kind_str,
            label_detail,
            insert_snippet,
            if ci.kind == DefKind::Fn && ci.has_self_param {
                3
            } else {
                non_self_tier
            },
            Some(child),
        ));
    }

    /// Complete associated items (and enum variants / inline module items) for a function/block-local
    /// type, trait, or inline module using the exact same `collect_local_item_assoc_lists` binding
    /// identity check as F12 & Hover.
    #[cold]
    #[inline(never)]
    pub(super) fn complete_local_item_assoc_members(
        &self,
        req: LocalItemAssocReq<'_>,
    ) -> CompletionResult {
        let LocalItemAssocReq {
            tree,
            crate_id,
            src,
            byte_offset,
            decl_block_nid,
            item_nid,
            item_kind,
            prefix,
            in_use,
            allow_snippet,
            allow_record_snippet,
            allow_assoc_types,
            overlay,
            limit,
        } = req;
        use rsym_parser::SyntaxKind;
        let prefix_start = (byte_offset as usize).saturating_sub(prefix.len()) as u32;
        let site_ctx = analyze_site_context(tree, src, prefix_start, byte_offset, in_use, false);
        if site_ctx.is_use_as_rename {
            return CompletionResult::default();
        }
        let strict_type_only = !in_use
            && site_ctx.pattern_ctx == PatternCtx::None
            && site_ctx.is_strict_type_pos
            && !site_ctx.is_trait_bound
            && !site_ctx.is_impl_trait_for;
        let in_pattern = !in_use && site_ctx.pattern_ctx != PatternCtx::None;
        let allow_assoc_types = allow_assoc_types || strict_type_only;
        let path_matches = |cand: &str| in_use || in_scope_prefix_matches(cand, prefix);

        let mut items: Vec<CompletionCandidate> = Vec::new();
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut truncated = false;

        if item_kind == SyntaxKind::MODULE {
            if let Some(il) = tree.find_child(item_nid, SyntaxKind::ITEM_LIST) {
                for ch in tree.child_nodes(il) {
                    let ck = tree.nodes[ch as usize].kind;
                    let Some(dk) = (match ck {
                        SyntaxKind::STRUCT => Some(DefKind::Struct),
                        SyntaxKind::ENUM => Some(DefKind::Enum),
                        SyntaxKind::UNION => Some(DefKind::Union),
                        SyntaxKind::TRAIT => Some(DefKind::Trait),
                        SyntaxKind::FN => Some(DefKind::Fn),
                        SyntaxKind::CONST => Some(DefKind::Const),
                        SyntaxKind::STATIC => Some(DefKind::Static),
                        SyntaxKind::TYPE_ALIAS => Some(DefKind::TypeAlias),
                        SyntaxKind::MODULE => Some(DefKind::Module),
                        SyntaxKind::MACRO_RULES => Some(DefKind::MacroRules),
                        _ => None,
                    }) else {
                        continue;
                    };
                    let ctxt = tree.node_text(src, ch);
                    if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(ctxt)
                        && !self.resolver.is_overlay_cfg_active(crate_id, &cfg_expr)
                    {
                        continue;
                    }
                    let is_pub = tree.find_child(ch, SyntaxKind::VISIBILITY).is_some();
                    if !is_pub || !mod_member_kind_allowed(dk, strict_type_only, in_pattern) {
                        continue;
                    }
                    if let Some(cnn) = tree.find_child(ch, SyntaxKind::NAME)
                        && let Some(ctid) = tree.first_ident_tok(cnn)
                    {
                        let cname = strip_raw_ident(tree.tok_text(src, ctid));
                        if !cname.is_empty() && path_matches(cname) && seen.insert(cname.to_owned())
                        {
                            items.push(make_candidate(
                                cname.to_owned(),
                                dk.as_str(),
                                None,
                                None,
                                0,
                                None,
                            ));
                            if items.len() >= limit {
                                truncated = true;
                                break;
                            }
                        }
                    }
                }
            }
            return CompletionResult {
                items,
                is_incomplete: truncated,
            };
        }

        if !strict_type_only
            && item_kind == SyntaxKind::ENUM
            && let Some(vl) = tree.find_child(item_nid, SyntaxKind::VARIANT_LIST)
        {
            for ch in tree.child_nodes(vl) {
                if tree.nodes[ch as usize].kind != SyntaxKind::VARIANT {
                    continue;
                }
                let vtxt = tree.node_text(src, ch);
                if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(vtxt)
                    && !self.resolver.is_overlay_cfg_active(crate_id, &cfg_expr)
                {
                    continue;
                }
                if let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                {
                    let vname = strip_raw_ident(tree.tok_text(src, tid));
                    if !vname.is_empty()
                        && prefix_matches(vname, prefix)
                        && seen.insert(vname.to_owned())
                    {
                        let is_tuple = vtxt.contains('(');
                        let is_rec = vtxt.contains('{');
                        let (label_detail, insert_snippet) = if !in_use && (is_tuple || is_rec) {
                            completion_detail_and_snippet(
                                "variant",
                                vname,
                                vtxt,
                                if is_tuple {
                                    allow_snippet
                                } else {
                                    allow_record_snippet
                                },
                                false,
                            )
                        } else {
                            (None, None)
                        };
                        items.push(make_candidate(
                            vname.to_owned(),
                            "variant",
                            label_detail,
                            insert_snippet,
                            0,
                            None,
                        ));
                        if items.len() >= limit {
                            truncated = true;
                            break;
                        }
                    }
                }
            }
        }

        if !strict_type_only
            && !in_pattern
            && !in_use
            && items.len() < limit
            && matches!(item_kind, SyntaxKind::STRUCT | SyntaxKind::ENUM)
            && let Some(node) = tree.nodes.get(item_nid as usize)
        {
            let derives = extract_node_derive_names(src, node.byte_start, node.byte_end);
            if !derives.is_empty() {
                self.emit_derived_trait_assoc_items(
                    DerivedAssocCtx {
                        from_crate: crate_id,
                        prefix,
                        allow_snippet,
                        overlay,
                        limit,
                    },
                    derives,
                    &mut seen,
                    &mut items,
                );
                if items.len() >= limit {
                    truncated = true;
                }
            }
        }

        let assoc_lists = self.collect_local_item_assoc_lists(
            tree,
            crate_id,
            src,
            decl_block_nid,
            item_nid,
            item_kind,
        );
        for ail in assoc_lists {
            if items.len() >= limit {
                truncated = true;
                break;
            }
            for member in tree.child_nodes(ail) {
                let mk = tree.nodes[member as usize].kind;
                let kind_str = match mk {
                    SyntaxKind::FN if !strict_type_only && !in_pattern => "fn",
                    SyntaxKind::CONST if !strict_type_only => "const",
                    SyntaxKind::TYPE_ALIAS if allow_assoc_types => "type",
                    _ => continue,
                };
                let mtxt = tree.node_text(src, member);
                if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(mtxt)
                    && !self.resolver.is_overlay_cfg_active(crate_id, &cfg_expr)
                {
                    continue;
                }
                let Some(nn) = tree.find_child(member, SyntaxKind::NAME) else {
                    continue;
                };
                let Some(tid) = tree.first_ident_tok(nn) else {
                    continue;
                };
                let mname = strip_raw_ident(tree.tok_text(src, tid));
                if mname.is_empty()
                    || !prefix_matches(mname, prefix)
                    || !seen.insert(mname.to_owned())
                {
                    continue;
                }
                let sig = mtxt
                    .split('{')
                    .next()
                    .unwrap_or(mtxt)
                    .trim()
                    .trim_end_matches(';');
                let (label_detail, insert_snippet) = self.detail_and_snippet_for_crate(
                    crate_id,
                    kind_str,
                    mname,
                    sig,
                    allow_snippet,
                    false,
                );
                let has_self = mk == SyntaxKind::FN
                    && tree
                        .find_child(member, SyntaxKind::PARAM_LIST)
                        .is_some_and(|pl| tree.node_text(src, pl).contains("self"));
                items.push(make_candidate(
                    mname.to_owned(),
                    kind_str,
                    label_detail,
                    insert_snippet,
                    if has_self { 3 } else { 1 },
                    None,
                ));
                if items.len() >= limit {
                    truncated = true;
                    break;
                }
            }
        }

        CompletionResult {
            items,
            is_incomplete: truncated,
        }
    }

    pub(super) fn complete_path_members(
        &self,
        req: PathCompleteReq<'_>,
        attr_cache: &mut AttrCheckCache,
    ) -> CompletionResult {
        let prefix_start = (req.byte_offset as usize).saturating_sub(req.prefix.len()) as u32;
        let site_ctx = analyze_site_context(
            req.tree,
            req.src,
            prefix_start,
            req.byte_offset,
            req.in_use,
            false,
        );
        if site_ctx.is_use_as_rename {
            return CompletionResult::default();
        }
        let strict_type_only = !req.in_use
            && site_ctx.pattern_ctx == PatternCtx::None
            && site_ctx.is_strict_type_pos
            && !site_ctx.is_trait_bound
            && !site_ctx.is_impl_trait_for;
        let in_pattern = !req.in_use && site_ctx.pattern_ctx != PatternCtx::None;
        let allow_assoc_types = req.allow_assoc_types || strict_type_only;
        let after_cursor_slice = {
            let tail = req.src.get(req.byte_offset as usize..).unwrap_or("");
            tail.strip_prefix(PATH_COMP_DUMMY_IDENT).unwrap_or(tail)
        };
        let ctx = PathCompleteCtx {
            req,
            site_ctx: &site_ctx,
            prefix_start,
            after_cursor_slice,
            strict_type_only,
            in_pattern,
            allow_assoc_types,
            followed_by_bang: after_cursor_slice.starts_with('!'),
        };

        let segs: Vec<&str> = req.segments.iter().map(String::as_str).collect();

        // Special case: `use ::$0` -> extern crate roots only!
        if segs.is_empty() && req.is_global {
            let mut items = Vec::new();
            let mut seen: FxHashSet<String> = FxHashSet::default();
            for dep in self.world.crate_deps(req.from_crate) {
                let ename = self.world.str_at(dep.extern_name_off);
                if !ename.is_empty() && ctx.path_matches(ename) && seen.insert(ename.to_owned()) {
                    items.push(CompletionCandidate {
                        label: ename.to_owned(),
                        kind: "mod".to_owned(),
                        detail: None,
                        label_detail: None,
                        insert_snippet: None,
                        sort_tier: 0,
                        def_id: Some(GlobalDefId {
                            crate_id: dep.to_crate,
                            local_def: MOD_ROOT,
                        }),
                        needs_import: false,
                        text_edit: None,
                    });
                }
            }
            rsym_store::sort_unstable_by_cmp(&mut items, |a, b| a.label.cmp(&b.label));
            return CompletionResult {
                items,
                is_incomplete: false,
            };
        }

        let containers = match self.resolve_path_completion_containers(ctx, &segs) {
            PathContainerLookup::Early(res) => return res,
            PathContainerLookup::Containers(c) => c,
        };
        let mut acc = PathCompleteAcc::default();
        self.collect_path_container_members(ctx, &containers, attr_cache, &mut acc);
        self.collect_self_enclosing_assoc_members(ctx, &segs, &mut acc);
        let resolved_primitive_mod =
            self.collect_primitive_and_local_path_members(ctx, &segs, &containers, &mut acc);
        self.collect_flyimport_path_members(
            ctx,
            &segs,
            &containers,
            resolved_primitive_mod,
            attr_cache,
            &mut acc,
        );
        self.finalize_path_completion_items(ctx, &segs, &containers, attr_cache, &mut acc);
        CompletionResult {
            items: acc.items,
            is_incomplete: acc.truncated,
        }
    }

    fn resolve_path_completion_containers(
        &self,
        ctx: PathCompleteCtx<'_>,
        segs: &[&str],
    ) -> PathContainerLookup {
        let PathCompleteReq {
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            byte_offset,
            tree,
            is_global,
            prefix,
            in_use,
            allow_snippet,
            allow_record_snippet,
            overlay,
            limit,
            ..
        } = ctx.req;
        let prefix_start = ctx.prefix_start;
        let allow_assoc_types = ctx.allow_assoc_types;

        // Resolve `self` and `super` chains explicitly (works for `use self::$0`, `use super::$0`,
        // `use super::super::$0`, and `pub use super::$0` in both overlay inline mods and shard mods).
        let resolve_rel_mod = |rel_segs: &[&str]| -> Option<Vec<GlobalDefId>> {
            if is_global || rel_segs.is_empty() {
                return None;
            }
            if rel_segs[0] == "self" && rel_segs.len() == 1 {
                if !inline_path.is_empty()
                    && let Some(ov) = overlay
                {
                    for of in ov.files_in_mod(from_crate, from_mod) {
                        let parent_inline = &inline_path[..inline_path.len() - 1];
                        let target_name = inline_path.last().map(String::as_str).unwrap_or("");
                        if let Some(mdef) = of.defs.iter().find(|d| {
                            d.kind == DefKind::Module
                                && d.inline_mod_path.as_slice() == parent_inline
                                && strip_raw_ident(&d.name) == target_name
                        }) {
                            return Some(vec![of.global_def_id(mdef.idx)]);
                        }
                    }
                }
                let eff_mod = self
                    .resolver
                    .effective_shard_mod(from_crate, from_mod, inline_path);
                return Some(vec![GlobalDefId {
                    crate_id: from_crate,
                    local_def: eff_mod,
                }]);
            }
            if rel_segs.iter().all(|&s| s == "super") {
                let mut up = rel_segs.len();
                let mut rem_inline = inline_path;
                while up > 0 && !rem_inline.is_empty() {
                    rem_inline = &rem_inline[..rem_inline.len() - 1];
                    up -= 1;
                }
                if up == 0
                    && !rem_inline.is_empty()
                    && let Some(ov) = overlay
                {
                    for of in ov.files_in_mod(from_crate, from_mod) {
                        let parent_inline = &rem_inline[..rem_inline.len() - 1];
                        let target_name = rem_inline.last().map(String::as_str).unwrap_or("");
                        if let Some(mdef) = of.defs.iter().find(|d| {
                            d.kind == DefKind::Module
                                && d.inline_mod_path.as_slice() == parent_inline
                                && strip_raw_ident(&d.name) == target_name
                        }) {
                            return Some(vec![of.global_def_id(mdef.idx)]);
                        }
                    }
                }
                let mut cur_mod = self
                    .resolver
                    .effective_shard_mod(from_crate, from_mod, rem_inline);
                if up > 0
                    && let Some(mt) = self.resolver.get_mod_tree(from_crate)
                {
                    for _ in 0..up {
                        if cur_mod == MOD_ROOT {
                            return Some(Vec::new());
                        }
                        cur_mod = mt.mod_parent.get(&cur_mod).copied().unwrap_or(MOD_ROOT);
                    }
                }
                return Some(vec![GlobalDefId {
                    crate_id: from_crate,
                    local_def: cur_mod,
                }]);
            }
            None
        };

        let mut containers: Vec<GlobalDefId> = if let Some(rel) = resolve_rel_mod(segs) {
            rel
        } else if segs.len() == 1 && !is_global {
            if segs[0] == "crate" {
                vec![GlobalDefId {
                    crate_id: from_crate,
                    local_def: MOD_ROOT,
                }]
            } else {
                // Prefer in-scope bindings / `use` imports / submodules FIRST so an imported
                // module (e.g. `use tokio_test::task;` in `tests/task.rs` or `use tower_test::mock;`
                // in `tests/mock.rs`) is never shadowed by a same-named extern/test crate!
                let local = self.resolver.resolve_path_containers_with_overlay(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    segs,
                    false,
                    0,
                    overlay,
                );
                if !local.is_empty() {
                    local
                } else if let Some(ext_cid) = self
                    .resolver
                    .resolve_extern_crate_with_overlay(from_crate, segs[0], overlay)
                {
                    vec![GlobalDefId {
                        crate_id: ext_cid,
                        local_def: MOD_ROOT,
                    }]
                } else {
                    Vec::new()
                }
            }
        } else {
            self.resolver.resolve_path_containers_with_overlay(
                from_crate,
                from_mod,
                inline_path,
                enclosing_item,
                segs,
                is_global,
                0,
                overlay,
            )
        };
        // Function-local `use` bindings (`use std::cmp::Ordering;` inside a fn body -> `Ordering::|`).
        if containers.is_empty() && !is_global && !segs.is_empty() {
            let local_uses = collect_local_use_bindings_in_tree(tree, src, byte_offset);
            for (bname, bpath, bglob) in local_uses {
                if bname == segs[0] {
                    let mut expanded = bpath;
                    for s in &segs[1..] {
                        expanded.push((*s).to_owned());
                    }
                    let exp_refs: Vec<&str> = expanded.iter().map(String::as_str).collect();
                    let extra = self.resolver.resolve_path_containers_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &exp_refs,
                        bglob,
                        0,
                        overlay,
                    );
                    containers.extend(extra);
                }
            }
        }
        // Deep nested inline `mod` `use super::*;` chain step-up (e.g.
        // `mod a { use super::*; mod b { use super::*; mod c { use super::*; Token::| } } }`).
        if containers.is_empty()
            && !inline_path.is_empty()
            && !is_global
            && !segs.is_empty()
            && let Some(ov) = overlay
        {
            for of in ov.files_in_mod(from_crate, from_mod) {
                let mut cur_len = inline_path.len();
                while cur_len > 0 {
                    let has_super_glob = of.imports.iter().any(|(ip, imp)| {
                        ip.as_slice() == &inline_path[..cur_len]
                            && imp.is_glob
                            && !imp.is_global
                            && imp.path.len() == 1
                            && imp.path[0] == "super"
                    });
                    if !has_super_glob {
                        break;
                    }
                    cur_len -= 1;
                    let extra = self.resolver.resolve_path_containers_with_overlay(
                        from_crate,
                        from_mod,
                        &inline_path[..cur_len],
                        enclosing_item,
                        segs,
                        false,
                        0,
                        overlay,
                    );
                    if !extra.is_empty() {
                        containers.extend(extra);
                        break;
                    }
                }
                if !containers.is_empty() {
                    break;
                }
            }
        }
        // `Self::|` inside a `struct` or `enum` definition (`_f4: [(); Self::ASSOC]`): resolve
        // the enclosing struct/enum's own name as the container (including function-local structs)!
        if !in_use
            && containers.is_empty()
            && segs.len() == 1
            && segs[0] == "Self"
            && let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
                byte_offset
                    .checked_sub(1)
                    .and_then(|o| tree.find_token_at(o))
            })
        {
            for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
                let ak = tree.nodes[anc as usize].kind;
                if matches!(
                    ak,
                    rsym_parser::SyntaxKind::IMPL | rsym_parser::SyntaxKind::TRAIT
                ) {
                    break;
                }
                if matches!(
                    ak,
                    rsym_parser::SyntaxKind::STRUCT | rsym_parser::SyntaxKind::ENUM
                ) && let Some(nn) = tree.find_child(anc, rsym_parser::SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                {
                    let sname = strip_raw_ident(tree.tok_text(src, tid));
                    if !sname.is_empty() {
                        containers.extend(self.resolver.resolve_path_containers_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &[sname],
                            false,
                            0,
                            overlay,
                        ));
                        if containers.is_empty()
                            && let Some(block_nid) = tree.ancestors(anc).into_iter().find(|&a| {
                                tree.nodes[a as usize].kind == rsym_parser::SyntaxKind::BLOCK_EXPR
                            })
                        {
                            return PathContainerLookup::Early(
                                self.complete_local_item_assoc_members(LocalItemAssocReq {
                                    tree,
                                    crate_id: from_crate,
                                    src,
                                    byte_offset,
                                    decl_block_nid: block_nid,
                                    item_nid: anc,
                                    item_kind: ak,
                                    prefix,
                                    in_use,
                                    allow_snippet,
                                    allow_record_snippet,
                                    allow_assoc_types,
                                    overlay,
                                    limit,
                                }),
                            );
                        }
                    }
                    break;
                }
            }
        }
        // Generic type parameter associated items (`E::|`, `A::|`, `T::|` -> `E::custom`,
        // `A::Error`, `T::Item`): resolve inline + `where` trait bounds on `segs[0]`!
        if !in_use
            && containers.is_empty()
            && !is_global
            && segs.len() == 1
            && let Some(bound_traits) = self.resolve_generic_param_bound_traits(
                tree,
                crate::engine::NavScopeCtx {
                    crate_id: from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    overlay,
                },
                src,
                prefix_start,
                segs[0],
            )
        {
            containers.extend(bound_traits);
        }
        // 2-segment associated-type bound items (`S::Error::|`, `D::Error::|`, `Self::Error::|`):
        // resolve bounds declared on `type <segs[1]>: Bound` of `segs[0]`'s bound traits!
        if !in_use && containers.is_empty() && !is_global && segs.len() == 2 {
            let mut base_traits: Vec<GlobalDefId> = Vec::new();
            if segs[0] == "Self" {
                if let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
                    byte_offset
                        .checked_sub(1)
                        .and_then(|o| tree.find_token_at(o))
                }) {
                    for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
                        let ak = tree.nodes[anc as usize].kind;
                        if ak == rsym_parser::SyntaxKind::IMPL {
                            let impl_txt = tree.node_text(src, anc);
                            let hdr_end = impl_txt.find('{').unwrap_or(impl_txt.len());
                            if let Some(tr_ty) =
                                crate::sig::parse_full_impl(&impl_txt[..hdr_end]).trait_ty
                            {
                                base_traits.extend(self.resolver.resolve_type_expr_with_overlay(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &tr_ty,
                                    0,
                                    overlay,
                                ));
                            }
                            break;
                        } else if ak == rsym_parser::SyntaxKind::TRAIT {
                            if let Some(nn) = tree.find_child(anc, rsym_parser::SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                            {
                                let tname = strip_raw_ident(tree.tok_text(src, tid));
                                base_traits.extend(self.resolver.resolve_path_with_overlay(
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    enclosing_item,
                                    &[tname],
                                    false,
                                    0,
                                    overlay,
                                ));
                            }
                            break;
                        }
                    }
                }
            } else if let Some(bt) = self.resolve_generic_param_bound_traits(
                tree,
                crate::engine::NavScopeCtx {
                    crate_id: from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    overlay,
                },
                src,
                prefix_start,
                segs[0],
            ) {
                base_traits = bt;
            }
            for tr_gid in base_traits {
                for assoc_gid in self.resolver.find_trait_assoc_item_by_kind(
                    tr_gid,
                    segs[1],
                    |k| k == DefKind::TypeAlias,
                    overlay,
                ) {
                    if let Some(ainfo) = self.resolver.def_info(assoc_gid, overlay)
                        && ainfo.kind == DefKind::TypeAlias
                    {
                        for sb in crate::sig::parse_assoc_type_bounds(&ainfo.signature) {
                            let bsegs: Vec<&str> =
                                sb.trait_path.iter().map(String::as_str).collect();
                            if !bsegs.is_empty() {
                                containers.extend(self.resolver.resolve_path_with_overlay(
                                    assoc_gid.crate_id,
                                    ainfo.owner_mod,
                                    &[],
                                    None,
                                    &bsegs,
                                    sb.is_global,
                                    0,
                                    overlay,
                                ));
                            }
                        }
                    }
                }
            }
        }
        containers.sort_unstable();
        containers.dedup();
        PathContainerLookup::Containers(containers)
    }

    fn collect_path_container_members(
        &self,
        ctx: PathCompleteCtx<'_>,
        containers: &[GlobalDefId],
        attr_cache: &mut AttrCheckCache,
        acc: &mut PathCompleteAcc,
    ) {
        let PathCompleteReq {
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix,
            in_use,
            allow_snippet,
            allow_record_snippet,
            allow_unstable,
            overlay,
            limit,
            cancel,
            ..
        } = ctx.req;
        let prefix_start = ctx.prefix_start;
        let after_cursor_slice = ctx.after_cursor_slice;
        let strict_type_only = ctx.strict_type_only;
        let in_pattern = ctx.in_pattern;
        let allow_assoc_types = ctx.allow_assoc_types;
        let followed_by_bang = ctx.followed_by_bang;
        let path_matches = |cand: &str| ctx.path_matches(cand);
        let PathCompleteAcc {
            items,
            seen,
            seen_import_mods,
            truncated,
            is_module_container,
        } = acc;

        for cid_gid in containers {
            let cid_gid = *cid_gid;
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let mut target_gid = self
                .resolver
                .unwrap_type_alias_with_overlay(cid_gid, 0, overlay);
            // Fallback for external `#![no_std]` type aliases referencing `std` types
            // (e.g. `rustc_hash::FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>`).
            if let Some(tinfo) = self.resolver.def_info(target_gid, overlay)
                && tinfo.kind == DefKind::TypeAlias
                && let Some(rhs_ty) = crate::sig::parse_type_alias_target(&tinfo.signature)
            {
                let rhs_segs: Vec<&str> = rhs_ty.path.iter().map(String::as_str).collect();
                let mut resolved_alias: Option<GlobalDefId> = None;
                if !rhs_segs.is_empty() {
                    for g in self.resolver.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &rhs_segs,
                        rhs_ty.is_global,
                        0,
                        overlay,
                    ) {
                        let ug = self.resolver.unwrap_type_alias_with_overlay(g, 0, overlay);
                        if self.resolver.def_info(ug, overlay).is_some_and(|i| {
                            matches!(i.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                        }) {
                            resolved_alias = Some(ug);
                            break;
                        }
                    }
                }
                if resolved_alias.is_none()
                    && let Some(head) = rhs_ty.head_name()
                {
                    let sys_ids = self.resolver.sysroot_crate_ids();
                    for (scid, ldef, skind) in self.world.lookup_exact_symbol(head) {
                        if matches!(skind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                            && sys_ids.iter().flatten().any(|&c| c == scid)
                        {
                            let g = GlobalDefId {
                                crate_id: scid,
                                local_def: ldef,
                            };
                            if self
                                .resolver
                                .def_info(g, overlay)
                                .is_some_and(|i| i.vis == Visibility::Pub)
                            {
                                resolved_alias = Some(g);
                                break;
                            }
                        }
                    }
                }
                if let Some(ug) = resolved_alias {
                    target_gid = ug;
                }
            }

            // Module / crate root members (merging live `DirtyOverlay` defs and shadowing deleted shard defs!).
            if target_gid.local_def == MOD_ROOT
                || self
                    .resolver
                    .def_info(target_gid, overlay)
                    .is_some_and(|i| i.kind == DefKind::Module)
            {
                *is_module_container = true;
                let mod_crate = target_gid.crate_id;
                let mut resolved_shard_mod: Option<u32> = None;

                if crate::overlay::is_overlay_def(target_gid.local_def) {
                    if let Some(ov) = overlay
                        && let Some((of, odef)) = ov.get_def(target_gid)
                    {
                        if odef.is_outline_mod {
                            // Map out-of-line `mod other;` declared in a dirty caller file back
                            // to its shard `mod_id` so `other::Nav` still enumerates `other.rs`!
                            if let Some(mt) = self.resolver.get_mod_tree(mod_crate)
                                && let Some(shard) = self.cache.get_shard(mod_crate)
                            {
                                let view = shard.view();
                                let sdefs = view.defs();
                                let mut parent_mod = of.owning_mod;
                                for seg in &odef.inline_mod_path {
                                    if let Some(next_m) =
                                        mt.mod_item_defs(parent_mod, seg.as_str()).and_then(|v| {
                                            v.iter().copied().find(|&d| {
                                                sdefs.get(d as usize).is_some_and(|r| {
                                                    unpack_kind(r.kind_flags) == DefKind::Module
                                                })
                                            })
                                        })
                                    {
                                        parent_mod = next_m;
                                    }
                                }
                                let target_mod_name = strip_raw_ident(&odef.name);
                                resolved_shard_mod =
                                    mt.mod_item_defs(parent_mod, target_mod_name).and_then(|v| {
                                        v.iter().copied().find(|&d| {
                                            sdefs.get(d as usize).is_some_and(|r| {
                                                unpack_kind(r.kind_flags) == DefKind::Module
                                            })
                                        })
                                    });
                            }
                        } else {
                            // Inline `mod inner { ... }` inside a dirty buffer.
                            let mut sub_path = odef.inline_mod_path.clone();
                            sub_path.push(odef.name.clone());
                            let inline_accessible = mod_crate == from_crate
                                && from_mod == of.owning_mod
                                && inline_path.len() >= sub_path.len()
                                && inline_path[..sub_path.len()] == sub_path[..];
                            for d in &of.defs {
                                if matches!(
                                    d.kind,
                                    DefKind::Impl | DefKind::Field | DefKind::Variant
                                ) || d.inline_mod_path != sub_path
                                    || !self.resolver.is_overlay_def_cfg_active(of, d)
                                {
                                    continue;
                                }
                                let vis_ok = d.vis == Visibility::Pub
                                    || (mod_crate == from_crate
                                        && (d.vis == Visibility::PubCrate
                                            || inline_accessible
                                            || (d.vis == Visibility::PubSuper
                                                && from_mod == of.owning_mod
                                                && inline_path.len()
                                                    >= odef.inline_mod_path.len()
                                                && inline_path[..odef.inline_mod_path.len()]
                                                    == odef.inline_mod_path[..])));
                                let before_win =
                                    Some(window_before_byte(&of.src, d.name_start as usize, 160));
                                if vis_ok
                                    && mod_member_kind_allowed(d.kind, strict_type_only, in_pattern)
                                    && !is_rustc_builtin_non_fn_macro(
                                        d.kind,
                                        &d.name,
                                        &d.signature,
                                        before_win,
                                    )
                                    && !d.name.is_empty()
                                    && path_matches(&d.name)
                                    && seen.insert(d.name.clone())
                                {
                                    items.push(self.build_mod_def_candidate(
                                        mod_crate,
                                        d.kind,
                                        &d.name,
                                        &d.signature,
                                        Some(of.global_def_id(d.idx)),
                                        allow_snippet,
                                        in_use,
                                        followed_by_bang,
                                        before_win,
                                        0,
                                    ));
                                    if items.len() >= limit {
                                        *truncated = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    resolved_shard_mod = Some(target_gid.local_def);
                }

                if let Some(mod_id) = resolved_shard_mod {
                    let mod_tree_opt = self.resolver.get_mod_tree(mod_crate);
                    let is_visible_in_mod = |vis: Visibility| -> bool {
                        mod_item_visible_from(
                            from_crate,
                            from_mod,
                            mod_crate,
                            mod_id,
                            vis,
                            mod_tree_opt.as_deref(),
                        )
                    };
                    let same_mod_or_desc = mod_crate == from_crate
                        && mod_is_ancestor_or_eq(mod_tree_opt.as_deref(), mod_id, from_mod);

                    // 1. Live `DirtyOverlay` definitions & re-exports inside files belonging to `(mod_crate, mod_id)` FIRST!
                    if let Some(ov) = overlay {
                        for of in ov.files_in_mod(mod_crate, mod_id) {
                            if !self.resolver.is_overlay_file_active(of, overlay) {
                                continue;
                            }
                            for d in &of.defs {
                                if !d.inline_mod_path.is_empty()
                                    || matches!(
                                        d.kind,
                                        DefKind::Impl | DefKind::Field | DefKind::Variant
                                    )
                                    || d.parent_overlay.is_some()
                                    || !self.resolver.is_overlay_def_cfg_active(of, d)
                                {
                                    continue;
                                }
                                let before_win =
                                    Some(window_before_byte(&of.src, d.name_start as usize, 160));
                                let is_fn_macro = !in_use
                                    && !followed_by_bang
                                    && matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef);
                                let dedup_key = if is_fn_macro {
                                    format!("{}!", d.name)
                                } else {
                                    d.name.clone()
                                };
                                if is_visible_in_mod(d.vis)
                                    && mod_member_kind_allowed(d.kind, strict_type_only, in_pattern)
                                    && !is_rustc_builtin_non_fn_macro(
                                        d.kind,
                                        &d.name,
                                        &d.signature,
                                        before_win,
                                    )
                                    && !d.name.is_empty()
                                    && path_matches(&d.name)
                                    && seen.insert(dedup_key)
                                {
                                    items.push(self.build_mod_def_candidate(
                                        mod_crate,
                                        d.kind,
                                        &d.name,
                                        &d.signature,
                                        Some(of.global_def_id(d.idx)),
                                        allow_snippet,
                                        in_use,
                                        followed_by_bang,
                                        before_win,
                                        0,
                                    ));
                                    if items.len() >= limit {
                                        *truncated = true;
                                        break;
                                    }
                                }
                            }
                            if !*truncated {
                                for (imp_idx, (imp_inline, imp)) in of.imports.iter().enumerate() {
                                    if !imp_inline.is_empty()
                                        || !(imp.is_pub || same_mod_or_desc)
                                        || !self.resolver.is_overlay_import_cfg_active(of, imp_idx)
                                    {
                                        continue;
                                    }
                                    self.push_import_completion_candidates(
                                        (mod_crate, mod_id),
                                        imp,
                                        ctx.import_ctx(same_mod_or_desc),
                                        &mut ImportOut {
                                            seen,
                                            seen_mods: seen_import_mods,
                                            items,
                                            truncated,
                                        },
                                        0,
                                    );
                                    if *truncated {
                                        break;
                                    }
                                }
                            }
                            if *truncated {
                                break;
                            }
                        }
                    }
                    // 2. Unshadowed indexed shard definitions in `(mod_crate, mod_id)`.
                    if !*truncated && let Some(mt) = mod_tree_opt.as_deref() {
                        let shard_opt = self.cache.get_shard(mod_crate);
                        let view_opt = shard_opt.as_ref().map(|s| s.view());
                        for (name, defs) in mt.mod_items_iter(mod_id) {
                            if !path_matches(name) {
                                continue;
                            }
                            for &ldef in defs {
                                if let (Some(ov), Some(view)) = (overlay, view_opt.as_ref())
                                    && let Some(rec) = view.defs().get(ldef as usize)
                                {
                                    let dkind = unpack_kind(rec.kind_flags);
                                    let is_outline =
                                        (rec.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                                    if ov.shadows_shard_def(
                                        mod_crate,
                                        rec.file_id,
                                        dkind,
                                        is_outline,
                                        name,
                                    ) {
                                        continue;
                                    }
                                }
                                let child_gid = GlobalDefId {
                                    crate_id: mod_crate,
                                    local_def: ldef,
                                };
                                let Some(ci) = self.resolver.def_info(child_gid, overlay) else {
                                    continue;
                                };
                                if !is_visible_in_mod(ci.vis)
                                    || !mod_member_kind_allowed(
                                        ci.kind,
                                        strict_type_only,
                                        in_pattern,
                                    )
                                {
                                    continue;
                                }
                                let is_fn_macro = !in_use
                                    && !followed_by_bang
                                    && matches!(ci.kind, DefKind::MacroRules | DefKind::MacroDef);
                                let before_win_owned =
                                    if matches!(ci.kind, DefKind::MacroRules | DefKind::MacroDef) {
                                        attr_cache.read_before_window_for_shard_def(self, child_gid)
                                    } else {
                                        None
                                    };
                                let dedup_key = if is_fn_macro {
                                    format!("{name}!")
                                } else {
                                    name.to_owned()
                                };
                                if is_rustc_builtin_non_fn_macro(
                                    ci.kind,
                                    name,
                                    &ci.signature,
                                    before_win_owned.as_deref(),
                                ) || !seen.insert(dedup_key)
                                {
                                    continue;
                                }
                                items.push(self.build_mod_def_candidate(
                                    child_gid.crate_id,
                                    ci.kind,
                                    name,
                                    &ci.signature,
                                    Some(child_gid),
                                    allow_snippet,
                                    in_use,
                                    followed_by_bang,
                                    before_win_owned.as_deref(),
                                    0,
                                ));
                                if items.len() >= limit {
                                    *truncated = true;
                                    break;
                                }
                            }
                            if *truncated {
                                break;
                            }
                        }
                    }
                    // Public re-exports (`pub use geo::{Point, make};` / `pub use geo::*;`),
                    // same-crate `pub(crate) use` / `pub(super) use` re-exports, and in-module
                    // imports (for `crate::` from within the same module/descendant).
                    if !*truncated && let Some(mt) = mod_tree_opt.as_deref() {
                        // Cache restricted-visibility (`pub(crate)` / `pub(super)`) re-export names
                        // per same-crate workspace file ONLY when `mod_crate == from_crate` and
                        // non-`pub` imports exist in a sibling/child module.
                        let mut restricted_reexports: FxHashMap<u16, Option<FxHashSet<String>>> =
                            FxHashMap::default();
                        let allow_pub_super = mod_crate == from_crate
                            && mod_item_visible_from(
                                from_crate,
                                from_mod,
                                mod_crate,
                                mod_id,
                                Visibility::PubSuper,
                                mod_tree_opt.as_deref(),
                            );
                        for imp in mt.mod_imports(mod_id) {
                            let imp_visible = if imp.is_pub || same_mod_or_desc {
                                true
                            } else if mod_crate == from_crate
                                && !imp.is_glob
                                && let Some(lname) = imp.local_name()
                            {
                                let entry =
                                    restricted_reexports.entry(imp.file_id).or_insert_with(|| {
                                        let sh = self.cache.get_shard(mod_crate)?;
                                        let fpath = sh.view().file_path(imp.file_id);
                                        if fpath.is_empty() {
                                            return None;
                                        }
                                        let text = fs::read_to_string(fpath).ok()?;
                                        let head_slice = if text.len() > 65536 {
                                            let mut cut = 65536;
                                            while cut > 0 && !text.is_char_boundary(cut) {
                                                cut -= 1;
                                            }
                                            &text[..cut]
                                        } else {
                                            &text
                                        };
                                        Some(extract_restricted_pub_use_names(
                                            head_slice,
                                            allow_pub_super,
                                        ))
                                    });
                                entry.as_ref().is_some_and(|set| set.contains(lname))
                            } else {
                                false
                            };
                            if !imp_visible {
                                continue;
                            }
                            if overlay.is_some_and(|ov| ov.is_file_dirty(mod_crate, imp.file_id)) {
                                continue;
                            }
                            let isegs = imp.path_refs();
                            self.push_import_completion_candidates_segs(
                                (mod_crate, mod_id),
                                (&isegs, imp.is_global, imp.is_glob, imp.local_name()),
                                ctx.import_ctx(same_mod_or_desc),
                                &mut ImportOut {
                                    seen,
                                    seen_mods: seen_import_mods,
                                    items,
                                    truncated,
                                },
                                0,
                            );
                            if *truncated {
                                break;
                            }
                        }
                    }
                }
                continue;
            }

            let Some(cinfo) = self.resolver.def_info(target_gid, overlay) else {
                continue;
            };
            match cinfo.kind {
                DefKind::Trait => {
                    let mut visited_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
                    let mut trait_queue: std::collections::VecDeque<GlobalDefId> =
                        std::collections::VecDeque::new();
                    visited_traits.insert(target_gid);
                    trait_queue.push_back(target_gid);
                    while let Some(tgid) = trait_queue.pop_front() {
                        for child in self.resolver.direct_children_fast(tgid, overlay) {
                            if let Some(ci) = self.resolver.def_info(child, overlay)
                                && !ci.name.is_empty()
                                && path_matches(&ci.name)
                                && seen.insert(ci.name.clone())
                            {
                                let kind_str = ci.kind.as_str();
                                let (label_detail, insert_snippet) = self
                                    .detail_and_snippet_for_crate(
                                        child.crate_id,
                                        kind_str,
                                        &ci.name,
                                        &ci.signature,
                                        allow_snippet,
                                        false,
                                    );
                                items.push(make_candidate(
                                    ci.name,
                                    kind_str,
                                    label_detail,
                                    insert_snippet,
                                    0,
                                    Some(child),
                                ));
                                if items.len() >= limit {
                                    *truncated = true;
                                    break;
                                }
                            }
                        }
                        if *truncated || visited_traits.len() >= 16 {
                            break;
                        }
                        for sup in self.resolver.trait_super_traits(tgid, overlay) {
                            if visited_traits.insert(sup) {
                                trait_queue.push_back(sup);
                            }
                        }
                    }
                }
                DefKind::Enum | DefKind::Struct | DefKind::Union => {
                    if cinfo.kind == DefKind::Enum && !strict_type_only {
                        for child in self.resolver.direct_children_fast(target_gid, overlay) {
                            if let Some(ci) = self.resolver.def_info(child, overlay)
                                && ci.kind == DefKind::Variant
                                && !ci.name.is_empty()
                                && path_matches(&ci.name)
                                && seen.insert(ci.name.clone())
                            {
                                let is_tuple_variant = ci.signature.contains('(');
                                let variant_allow_snippet = if is_tuple_variant {
                                    allow_snippet
                                } else {
                                    allow_record_snippet
                                };
                                let (mut label_detail, mut insert_snippet) =
                                    completion_detail_and_snippet(
                                        "variant",
                                        &ci.name,
                                        &ci.signature,
                                        variant_allow_snippet,
                                        false,
                                    );
                                // Record variants store compact `Variant { ... }` signatures in
                                // `.ridx`, while live unsaved overlay variants truncate signatures
                                // before `RECORD_FIELD_LIST` (`Insert` without `{`). Inspect child
                                // `DefKind::Field` defs directly for both!
                                if ci.signature.contains('{')
                                    || (is_overlay_def(child.local_def) && !is_tuple_variant)
                                {
                                    let child_fields: Vec<String> = self
                                        .resolver
                                        .direct_children_fast(child, overlay)
                                        .into_iter()
                                        .filter_map(|fgid| self.resolver.def_info(fgid, overlay))
                                        .filter(|fi| {
                                            fi.kind == DefKind::Field && !fi.name.is_empty()
                                        })
                                        .map(|fi| fi.name)
                                        .collect();
                                    if !child_fields.is_empty() {
                                        label_detail = Some(format!(
                                            "{} {{ {} }}",
                                            ci.name,
                                            child_fields.join(", ")
                                        ));
                                        if allow_record_snippet {
                                            let ph: Vec<String> = child_fields
                                                .iter()
                                                .enumerate()
                                                .map(|(idx, f)| {
                                                    if in_pattern {
                                                        format!("{f}${}", idx + 1)
                                                    } else {
                                                        format!("${{{}:{f}}}", idx + 1)
                                                    }
                                                })
                                                .collect();
                                            insert_snippet = Some(format!(
                                                "{} {{ {} }}$0",
                                                ci.name,
                                                ph.join(", ")
                                            ));
                                        } else {
                                            insert_snippet = None;
                                        }
                                        // In pattern position, also emit a `RecordVariant{}` snippet
                                        // candidate (LSP kind 15) matching RA's record pattern edit label.
                                        if in_pattern && allow_record_snippet {
                                            let ph_pat: Vec<String> = child_fields
                                                .iter()
                                                .enumerate()
                                                .map(|(idx, f)| format!("{f}${}", idx + 1))
                                                .collect();
                                            items.push(CompletionCandidate {
                                                label: format!("{}{{}}", ci.name),
                                                kind: "snippet".to_owned(),
                                                detail: label_detail.clone(),
                                                label_detail: label_detail.clone(),
                                                insert_snippet: Some(format!(
                                                    "{} {{ {} }}$0",
                                                    ci.name,
                                                    ph_pat.join(", ")
                                                )),
                                                sort_tier: 0,
                                                def_id: Some(child),
                                                needs_import: false,
                                                text_edit: None,
                                            });
                                        }
                                    }
                                }
                                items.push(make_candidate(
                                    ci.name,
                                    "variant",
                                    label_detail,
                                    insert_snippet,
                                    0,
                                    Some(child),
                                ));
                                if items.len() >= limit {
                                    *truncated = true;
                                    break;
                                }
                            }
                        }
                    }
                    // Associated items on inherent impls of `cinfo.name` in `target_gid.crate_id`
                    // (live `DirtyOverlay` inherent impls FIRST, shadowing dirty disk shards!).
                    // In `use Enum::|` statements, inherent impl items (`const`/`fn`) are illegal!
                    let head = strip_raw_ident(&cinfo.name);
                    if !in_use && !head.is_empty() && items.len() < limit {
                        let kind_allowed_for_inherent_assoc = |k: DefKind| -> bool {
                            if strict_type_only {
                                k == DefKind::TypeAlias
                            } else if in_pattern {
                                k == DefKind::Const
                            } else {
                                matches!(k, DefKind::Fn | DefKind::Const | DefKind::TypeAlias)
                            }
                        };
                        let kind_allowed_for_assoc = |k: DefKind| -> bool {
                            if strict_type_only {
                                k == DefKind::TypeAlias
                            } else if in_pattern {
                                k == DefKind::Const
                            } else {
                                matches!(k, DefKind::Fn | DefKind::Const)
                                    || (allow_assoc_types && k == DefKind::TypeAlias)
                            }
                        };
                        if let Some(ov) = overlay {
                            for of in ov.all_files() {
                                if of.crate_id != target_gid.crate_id
                                    || !self.resolver.is_overlay_file_active(of, overlay)
                                {
                                    continue;
                                }
                                for imp in &of.impls {
                                    if !imp.is_inherent
                                        || imp.self_type_head != head
                                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                                    {
                                        continue;
                                    }
                                    let imp_inline = of
                                        .defs
                                        .get(imp.overlay_def_idx as usize)
                                        .map(|d| d.inline_mod_path.as_slice())
                                        .unwrap_or(&[]);
                                    for &cidx in &imp.children {
                                        if let Some(cd) = of.defs.get(cidx as usize)
                                            && kind_allowed_for_inherent_assoc(cd.kind)
                                            && self.resolver.is_overlay_def_cfg_active(of, cd)
                                            && self.resolver.item_visible_from(
                                                from_crate,
                                                from_mod,
                                                inline_path,
                                                of.crate_id,
                                                of.owning_mod,
                                                imp_inline,
                                                cd.vis,
                                                None,
                                                (cd.vis == Visibility::PubIn)
                                                    .then_some(cd.signature.as_str()),
                                                overlay,
                                            )
                                        {
                                            let cname = strip_raw_ident(&cd.name);
                                            if !cname.is_empty()
                                                && path_matches(cname)
                                                && seen.insert(cname.to_owned())
                                            {
                                                let kind_str = cd.kind.as_str();
                                                let cfg_eval = |e: &str| {
                                                    self.resolver
                                                        .is_overlay_cfg_active(of.crate_id, e)
                                                };
                                                let (label_detail, insert_snippet) =
                                                    completion_detail_and_snippet_with_cfg(
                                                        kind_str,
                                                        cname,
                                                        &cd.signature,
                                                        allow_snippet,
                                                        false,
                                                        Some(&cfg_eval),
                                                    );
                                                items.push(make_candidate(
                                                    cname.to_owned(),
                                                    kind_str,
                                                    label_detail,
                                                    insert_snippet,
                                                    if cd.kind == DefKind::Fn && cd.has_self_param {
                                                        3
                                                    } else {
                                                        1
                                                    },
                                                    Some(of.global_def_id(cidx)),
                                                ));
                                                if items.len() >= limit {
                                                    *truncated = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if items.len() >= limit {
                                        break;
                                    }
                                }
                                if items.len() >= limit {
                                    break;
                                }
                            }
                        }

                        let alias_head_owned: Option<String> = if cid_gid != target_gid {
                            self.resolver
                                .def_info(cid_gid, overlay)
                                .map(|i| strip_raw_ident(&i.name).to_owned())
                                .filter(|n| !n.is_empty() && n != head)
                        } else {
                            None
                        };
                        if items.len() < limit {
                            let sys_ids = self.resolver.sysroot_crate_ids();
                            let target_is_sysroot =
                                sys_ids.iter().flatten().any(|&c| c == target_gid.crate_id);
                            let mut self_fps = vec![hash64_str(head)];
                            if let Some(ref ah) = alias_head_owned {
                                self_fps.push(hash64_str(ah));
                            }
                            for fp in self_fps {
                                for rec in self.world.impls_for_self_ty(fp) {
                                    if rec.trait_key != 0 {
                                        continue;
                                    }
                                    let rec_cid = rec.crate_idx();
                                    let same_or_sysroot_incoherent = rec_cid == target_gid.crate_id
                                        || rec_cid == cid_gid.crate_id
                                        || (target_is_sysroot
                                            && sys_ids.iter().flatten().any(|&c| c == rec_cid));
                                    if !same_or_sysroot_incoherent {
                                        continue;
                                    }
                                    if !self.world.is_cfg_active(rec_cid, rec.cfg_id()) {
                                        continue;
                                    }
                                    if let Some(ov) = overlay
                                        && !ov.is_empty()
                                        && let Some(sh) = self.cache.get_shard(rec_cid)
                                        && let Some(idef) =
                                            sh.view().defs().get(rec.local_def_id() as usize)
                                        && (ov.is_file_dirty(rec_cid, idef.file_id)
                                            || !self.resolver.is_shard_file_active_with_overlay(
                                                rec_cid,
                                                idef.file_id,
                                                overlay,
                                            ))
                                    {
                                        continue;
                                    }
                                    let impl_gid = GlobalDefId {
                                        crate_id: rec_cid,
                                        local_def: rec.local_def_id(),
                                    };
                                    let impl_mod = self
                                        .cache
                                        .get_shard(impl_gid.crate_id)
                                        .map(|sh| {
                                            Resolver::def_owner_mod_fast(
                                                &sh.view(),
                                                impl_gid.local_def,
                                            )
                                        })
                                        .unwrap_or(MOD_ROOT);
                                    if let Some(iinfo) = self.resolver.def_info(impl_gid, overlay) {
                                        let hdr = parse_impl_header(&iinfo.signature);
                                        if !hdr.self_type_head.is_empty()
                                            && hdr.self_type_head != head
                                            && alias_head_owned.as_deref()
                                                != Some(hdr.self_type_head.as_str())
                                        {
                                            continue;
                                        }
                                        // Verify self-type identity on cross-crate sysroot incoherent
                                        // impls (e.g. `core::io::Error` vs `core::fmt::Error`).
                                        let parsed_imp =
                                            crate::sig::parse_full_impl(&iinfo.signature);
                                        if let Some(ref sty) = parsed_imp.self_ty {
                                            let resolved_self =
                                                self.resolver.resolve_type_expr_with_overlay(
                                                    impl_gid.crate_id,
                                                    impl_mod,
                                                    &[],
                                                    None,
                                                    sty,
                                                    0,
                                                    overlay,
                                                );
                                            if !resolved_self.is_empty()
                                                && !resolved_self.iter().any(|&d| {
                                                    d == target_gid
                                                        || d == cid_gid
                                                        || self
                                                            .resolver
                                                            .unwrap_type_alias_with_overlay(
                                                                d, 0, overlay,
                                                            )
                                                            == target_gid
                                                })
                                            {
                                                continue;
                                            }
                                        }
                                    }
                                    for child in
                                        self.resolver.direct_children_fast(impl_gid, overlay)
                                    {
                                        if let Some(ci) = self.resolver.def_info(child, overlay)
                                            && kind_allowed_for_inherent_assoc(ci.kind)
                                            && self.resolver.item_visible_from(
                                                from_crate,
                                                from_mod,
                                                inline_path,
                                                impl_gid.crate_id,
                                                impl_mod,
                                                &[],
                                                ci.vis,
                                                None,
                                                (ci.vis == Visibility::PubIn)
                                                    .then_some(ci.signature.as_str()),
                                                overlay,
                                            )
                                            && !ci.name.is_empty()
                                            && path_matches(&ci.name)
                                            && seen.insert(ci.name.clone())
                                        {
                                            self.emit_assoc_def_candidate(
                                                child,
                                                &ci,
                                                allow_snippet,
                                                1,
                                                items,
                                            );
                                            if items.len() >= limit {
                                                *truncated = true;
                                                break;
                                            }
                                        }
                                    }
                                    if items.len() >= limit {
                                        break;
                                    }
                                }
                                if items.len() >= limit {
                                    break;
                                }
                            }
                        }

                        // In-scope implemented traits for `target_gid` (`Point::LIMIT`,
                        // `Point::spawn`, `Point::measure`, `Self::measure`)!
                        if items.len() < limit {
                            let in_scope_traits = self.resolver.collect_in_scope_traits(
                                from_crate,
                                from_mod,
                                inline_path,
                                overlay,
                            );
                            let mut scope_by_hash: rustc_hash::FxHashMap<
                                u64,
                                (&str, Option<GlobalDefId>),
                            > = rustc_hash::FxHashMap::default();
                            for (tname, gid_opt) in &in_scope_traits {
                                scope_by_hash
                                    .entry(hash64_str(tname))
                                    .or_insert((tname.as_str(), *gid_opt));
                            }
                            let mut seen_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
                            let sys_ids = self.resolver.sysroot_crate_ids();
                            let resolve_prelude = |tname: &str| -> Option<GlobalDefId> {
                                for sys_cid in sys_ids.into_iter().flatten() {
                                    for (cid, ldef, kind) in self.world.lookup_exact_symbol(tname) {
                                        if cid == sys_cid
                                            && kind == DefKind::Trait
                                            && let Some(sh) = self.cache.get_shard(cid)
                                            && let Some(rec) = sh.view().defs().get(ldef as usize)
                                            && rsym_store::unpack_vis(rec.kind_flags)
                                                == Visibility::Pub
                                        {
                                            let (cfg_id, _) = sh.view().def_sig(rec);
                                            if self.world.is_cfg_active(cid, cfg_id) {
                                                return Some(GlobalDefId {
                                                    crate_id: cid,
                                                    local_def: ldef,
                                                });
                                            }
                                        }
                                    }
                                }
                                None
                            };
                            let mut emit_trait_assoc =
                                |trait_gid: GlobalDefId,
                                 items: &mut Vec<CompletionCandidate>,
                                 seen: &mut FxHashSet<String>,
                                 truncated: &mut bool| {
                                    if !seen_traits.insert(trait_gid) {
                                        return;
                                    }
                                    if self
                                        .resolver
                                        .def_info(trait_gid, overlay)
                                        .is_some_and(|ti| ti.name == "Drop")
                                    {
                                        return;
                                    }
                                    for child in
                                        self.resolver.direct_children_fast(trait_gid, overlay)
                                    {
                                        if items.len() >= limit {
                                            *truncated = true;
                                            break;
                                        }
                                        if let Some(ci) = self.resolver.def_info(child, overlay)
                                            && kind_allowed_for_assoc(ci.kind)
                                            && !ci.name.is_empty()
                                            && path_matches(&ci.name)
                                            && seen.insert(ci.name.clone())
                                        {
                                            self.emit_assoc_def_candidate(
                                                child,
                                                &ci,
                                                allow_snippet,
                                                2,
                                                items,
                                            );
                                        }
                                    }
                                };

                            if let Some(ov) = overlay {
                                for of in ov.all_files() {
                                    if !self.world.crate_reaches(target_gid.crate_id, of.crate_id)
                                        || !self.resolver.is_overlay_file_active(of, overlay)
                                    {
                                        continue;
                                    }
                                    for imp in &of.impls {
                                        if imp.is_inherent
                                            || imp.self_type_head != head
                                            || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                                        {
                                            continue;
                                        }
                                        if let Some(ref th) = imp.trait_head
                                            && let Some(&(tname, gid_opt)) =
                                                scope_by_hash.get(&hash64_str(th))
                                            && let Some(td) =
                                                gid_opt.or_else(|| resolve_prelude(tname))
                                        {
                                            emit_trait_assoc(td, items, seen, truncated);
                                        }
                                    }
                                }
                            }
                            let mut trait_self_fps = vec![hash64_str(head)];
                            if let Some(ref ah) = alias_head_owned {
                                trait_self_fps.push(hash64_str(ah));
                            }
                            for fp in trait_self_fps {
                                for rec in self.world.impls_for_self_ty(fp) {
                                    if items.len() >= limit {
                                        break;
                                    }
                                    if rec.trait_key == 0
                                        || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                                        || (!self
                                            .world
                                            .crate_reaches(target_gid.crate_id, rec.crate_idx())
                                            && !self
                                                .world
                                                .crate_reaches(cid_gid.crate_id, rec.crate_idx()))
                                    {
                                        continue;
                                    }
                                    let Some(&(tname, gid_opt)) = scope_by_hash.get(&rec.trait_key)
                                    else {
                                        continue;
                                    };
                                    let icid = rec.crate_idx();
                                    let ldef = rec.local_def_id();
                                    if let Some(sh) = self.cache.get_shard(icid) {
                                        let view = sh.view();
                                        let Some(idef) = view.defs().get(ldef as usize) else {
                                            continue;
                                        };
                                        if overlay
                                            .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                                        {
                                            continue;
                                        }
                                        let (icfg, isig) = view.def_sig(idef);
                                        if !self.world.is_cfg_active(icid, icfg) {
                                            continue;
                                        }
                                        let ikind = unpack_kind(idef.kind_flags);
                                        if ikind != DefKind::Impl {
                                            if (icid != target_gid.crate_id
                                                || ldef != target_gid.local_def)
                                                && (icid != cid_gid.crate_id
                                                    || ldef != cid_gid.local_def)
                                            {
                                                continue;
                                            }
                                        } else {
                                            let hdr = parse_impl_header(isig);
                                            if !hdr.self_type_head.is_empty()
                                                && hdr.self_type_head != head
                                                && alias_head_owned.as_deref()
                                                    != Some(hdr.self_type_head.as_str())
                                            {
                                                continue;
                                            }
                                            let imod = Resolver::def_owner_mod_fast(&view, ldef);
                                            let parsed_imp = crate::sig::parse_full_impl(isig);
                                            if let Some(ref sty) = parsed_imp.self_ty {
                                                let resolved_self =
                                                    self.resolver.resolve_type_expr_with_overlay(
                                                        icid,
                                                        imod,
                                                        &[],
                                                        None,
                                                        sty,
                                                        0,
                                                        overlay,
                                                    );
                                                if !resolved_self.is_empty()
                                                    && !resolved_self.iter().any(|&d| {
                                                        d == target_gid
                                                            || d == cid_gid
                                                            || self
                                                                .resolver
                                                                .unwrap_type_alias_with_overlay(
                                                                    d, 0, overlay,
                                                                )
                                                                == target_gid
                                                    })
                                                {
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if let Some(td) = gid_opt.or_else(|| resolve_prelude(tname)) {
                                        emit_trait_assoc(td, items, seen, truncated);
                                    }
                                }
                            }
                            // Unimported trait associated items (flyimport for `TestStruct::wei$0`,
                            // `TestStruct::spe$0`, `TestAlias::ran$0`, `TestStruct::ano$0` blanket,
                            // and `TestStruct::$0` deprecated when no inherent items exist!).
                            if !strict_type_only
                                && !in_pattern
                                && items.len() < limit
                                && (prefix.len() >= 2
                                    || (items.is_empty()
                                        && !self.has_external_sysroot(from_crate, src)))
                            {
                                let before_path = {
                                    let mut p = (prefix_start as usize).min(src.len());
                                    while p > 0 && src.as_bytes()[p - 1].is_ascii_whitespace() {
                                        p -= 1;
                                    }
                                    loop {
                                        if p >= 2
                                            && src.as_bytes()[p - 1] == b':'
                                            && src.as_bytes()[p - 2] == b':'
                                        {
                                            let mut se = p - 2;
                                            while se > 0
                                                && src.as_bytes()[se - 1].is_ascii_whitespace()
                                            {
                                                se -= 1;
                                            }
                                            let ss = walk_back_rust_ident(src, se);
                                            if ss < se {
                                                p = ss;
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                    src[..p].trim_end()
                                };
                                let after_all_p = after_cursor_slice;
                                let after_same_p =
                                    after_all_p.split('\n').next().unwrap_or("").trim_start();
                                let stmt_needs_semi = (before_path.ends_with('{')
                                    || before_path.ends_with(';')
                                    || before_path.ends_with('}'))
                                    && !after_same_p.starts_with(';')
                                    && !after_same_p.starts_with('(')
                                    && !after_same_p.starts_with('.');

                                let mut unimp_traits: Vec<GlobalDefId> = Vec::new();
                                let impl_lists: [u64; 2] = [hash64_str(head), 0];
                                for key in impl_lists {
                                    if key == 0 && prefix.len() < 2 {
                                        continue;
                                    }
                                    for rec in self.world.impls_for_self_ty(key) {
                                        if rec.trait_key == 0
                                            || !self
                                                .world
                                                .is_cfg_active(rec.crate_idx(), rec.cfg_id())
                                            || !self
                                                .world
                                                .crate_reaches(rec.crate_idx(), from_crate)
                                        {
                                            continue;
                                        }
                                        if key == 0
                                            && rec.crate_idx() != target_gid.crate_id
                                            && rec.crate_idx() != from_crate
                                        {
                                            continue;
                                        }
                                        let imp_gid = GlobalDefId {
                                            crate_id: rec.crate_idx(),
                                            local_def: rec.local_def_id(),
                                        };
                                        let Some(iinfo) = self.resolver.def_info(imp_gid, overlay)
                                        else {
                                            continue;
                                        };
                                        if iinfo.kind != DefKind::Impl {
                                            continue;
                                        }
                                        if key == 0 {
                                            if !is_unconstrained_blanket_impl_sig(&iinfo.signature)
                                            {
                                                continue;
                                            }
                                        } else {
                                            let hdr = parse_impl_header(&iinfo.signature);
                                            if !hdr.self_type_head.is_empty()
                                                && hdr.self_type_head != head
                                            {
                                                continue;
                                            }
                                        }
                                        let parsed = crate::sig::parse_full_impl(&iinfo.signature);
                                        let Some(ref tr_ty) = parsed.trait_ty else {
                                            continue;
                                        };
                                        let imod = self
                                            .cache
                                            .get_shard(imp_gid.crate_id)
                                            .map(|sh| {
                                                Resolver::def_owner_mod_fast(
                                                    &sh.view(),
                                                    imp_gid.local_def,
                                                )
                                            })
                                            .unwrap_or(MOD_ROOT);
                                        for tgid in self.resolver.resolve_type_expr_with_overlay(
                                            imp_gid.crate_id,
                                            imod,
                                            &[],
                                            None,
                                            tr_ty,
                                            0,
                                            overlay,
                                        ) {
                                            if seen_traits.contains(&tgid)
                                                || unimp_traits.contains(&tgid)
                                            {
                                                continue;
                                            }
                                            if let Some(ti) = self.resolver.def_info(tgid, overlay)
                                                && ti.kind == DefKind::Trait
                                                && ti.name != "Drop"
                                                && (tgid.crate_id == from_crate
                                                    || ti.vis == Visibility::Pub)
                                                && !attr_cache.is_hidden_or_unstable(
                                                    self,
                                                    from_crate,
                                                    tgid,
                                                    allow_unstable,
                                                    overlay,
                                                    true,
                                                )
                                                && !attr_cache
                                                    .is_flyimport_ignored(self, tgid, true, overlay)
                                            {
                                                unimp_traits.push(tgid);
                                            }
                                        }
                                    }
                                }
                                for tr_gid in unimp_traits {
                                    for child in self.resolver.direct_children_fast(tr_gid, overlay)
                                    {
                                        if items.len() >= limit {
                                            *truncated = true;
                                            break;
                                        }
                                        if let Some(ci) = self.resolver.def_info(child, overlay)
                                            && kind_allowed_for_assoc(ci.kind)
                                            && !ci.name.is_empty()
                                            && (prefix.is_empty()
                                                || flyimport_fuzzy_rank(&ci.name, prefix).is_some())
                                            && seen.insert(ci.name.clone())
                                        {
                                            let kind_str = ci.kind.as_str();
                                            let cfg_eval = |e: &str| {
                                                self.resolver
                                                    .is_overlay_cfg_active(child.crate_id, e)
                                            };
                                            let (label_detail, mut insert_snippet) =
                                                completion_detail_and_snippet_with_cfg(
                                                    kind_str,
                                                    &ci.name,
                                                    &ci.signature,
                                                    allow_snippet,
                                                    false,
                                                    Some(&cfg_eval),
                                                );
                                            if ci.kind == DefKind::Fn
                                                && stmt_needs_semi
                                                && let Some(ref ins) = insert_snippet
                                                && !ci.signature.contains("->")
                                            {
                                                let base = ins.trim_end_matches("$0");
                                                insert_snippet = Some(format!("{base};$0"));
                                            }
                                            let mut cand = make_candidate(
                                                ci.name,
                                                kind_str,
                                                label_detail,
                                                insert_snippet,
                                                3,
                                                Some(child),
                                            );
                                            cand.needs_import = true;
                                            items.push(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // `#[derive(...)]` macro-implemented trait associated items on `target_gid`
                    // (e.g. `#[derive(Parser)]` -> `Opt::try_parse_from` / `MyApp::command`,
                    // `#[derive(Default)]` -> `Foo::default`, `#[derive(ValueEnum)]` -> `E::value_variants`),
                    // plus `OsStrExt::from_bytes` / `OsStringExt::from_wide` (Rust 1.100+ sealed trait syntax).
                    if !in_use && !strict_type_only && !in_pattern && items.len() < limit {
                        if head == "OsStr"
                            && src.contains("OsStrExt")
                            && prefix_matches("from_bytes", prefix)
                            && seen.insert("from_bytes".to_owned())
                        {
                            items.push(make_candidate(
                                "from_bytes".to_owned(),
                                "fn",
                                Some("fn(slice: &[u8]) -> &Self".to_owned()),
                                allow_snippet.then(|| "from_bytes(${1:slice})$0".to_owned()),
                                2,
                                None,
                            ));
                        } else if head == "OsString"
                            && src.contains("OsStringExt")
                            && prefix_matches("from_wide", prefix)
                            && seen.insert("from_wide".to_owned())
                        {
                            items.push(make_candidate(
                                "from_wide".to_owned(),
                                "fn",
                                Some("fn(wide: &[u16]) -> Self".to_owned()),
                                allow_snippet.then(|| "from_wide(${1:wide})$0".to_owned()),
                                2,
                                None,
                            ));
                        }

                        // Inspect `#[derive(...)]` attributes on workspace `target_gid` (supports
                        // BOTH live `DirtyOverlay` defs with zero disk I/O AND indexed shard defs!).
                        let derive_window_opt: Option<String> = if target_gid.crate_id == from_crate
                        {
                            if is_overlay_def(target_gid.local_def) {
                                overlay
                                    .and_then(|ov| ov.get_def(target_gid))
                                    .map(|(of, odef)| {
                                        window_before_byte(&of.src, odef.name_start as usize, 512)
                                            .to_owned()
                                    })
                            } else {
                                attr_cache.read_before_window_for_shard_def(self, target_gid)
                            }
                        } else {
                            None
                        };
                        if let Some(before_s) = derive_window_opt {
                            let derives = extract_derive_names_from_window(&before_s);
                            self.emit_derived_trait_assoc_items(
                                DerivedAssocCtx {
                                    from_crate,
                                    prefix,
                                    allow_snippet,
                                    overlay,
                                    limit,
                                },
                                derives,
                                seen,
                                items,
                            );
                        }
                    }

                    // NonZero* integer wrapper macro-generated `MIN`/`MAX`/`BITS` consts in `core`.
                    if !in_use
                        && !strict_type_only
                        && (head == "NonZero" || crate::std_tables::is_nonzero_prim_alias(head))
                        && self
                            .resolver
                            .sysroot_crate_ids()
                            .iter()
                            .flatten()
                            .any(|&c| c == target_gid.crate_id)
                    {
                        emit_static_path_consts(
                            &[
                                ("MIN", "const MIN: Self"),
                                ("MAX", "const MAX: Self"),
                                ("BITS", "const BITS: u32"),
                            ],
                            prefix,
                            limit,
                            seen,
                            items,
                        );
                    }
                }
                _ => {}
            }
            if items.len() >= limit {
                break;
            }
        }
    }

    fn collect_self_enclosing_assoc_members(
        &self,
        ctx: PathCompleteCtx<'_>,
        segs: &[&str],
        acc: &mut PathCompleteAcc,
    ) {
        let PathCompleteReq {
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            byte_offset,
            tree,
            in_use,
            allow_snippet,
            overlay,
            limit,
            ..
        } = ctx.req;
        let strict_type_only = ctx.strict_type_only;
        let in_pattern = ctx.in_pattern;
        let allow_assoc_types = ctx.allow_assoc_types;
        let path_matches = |cand: &str| ctx.path_matches(cand);
        let PathCompleteAcc { items, seen, .. } = acc;

        // Enclosing `impl Trait for Self` and `trait Foo` associated items (`Self::Output`,
        // `Self::Item`, `Self::Value`, `Self::Ok`, `Self::Error`, `Self::Captures`).
        if !in_use
            && segs.len() == 1
            && segs[0] == "Self"
            && items.len() < limit
            && let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
                byte_offset
                    .checked_sub(1)
                    .and_then(|o| tree.find_token_at(o))
            })
        {
            use rsym_parser::SyntaxKind;
            for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
                let ak = tree.nodes[anc as usize].kind;
                if matches!(ak, SyntaxKind::IMPL | SyntaxKind::TRAIT) {
                    // 1. Items declared directly inside this `impl` / `trait` block.
                    if let Some(ail) = tree.find_child(anc, SyntaxKind::ASSOC_ITEM_LIST) {
                        for ch in tree.child_nodes(ail) {
                            let ck = tree.nodes[ch as usize].kind;
                            let dk_opt = match ck {
                                SyntaxKind::TYPE_ALIAS if allow_assoc_types => {
                                    Some(DefKind::TypeAlias)
                                }
                                SyntaxKind::CONST if !strict_type_only => Some(DefKind::Const),
                                SyntaxKind::FN if !strict_type_only && !in_pattern => {
                                    Some(DefKind::Fn)
                                }
                                _ => None,
                            };
                            if let Some(dk) = dk_opt
                                && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                            {
                                let cname = strip_raw_ident(tree.tok_text(src, tid));
                                if !cname.is_empty()
                                    && path_matches(cname)
                                    && seen.insert(cname.to_owned())
                                {
                                    items.push(make_candidate(
                                        cname.to_owned(),
                                        dk.as_str(),
                                        None,
                                        None,
                                        0,
                                        None,
                                    ));
                                }
                            }
                        }
                    }
                    // 2. Implemented trait's (or supertraits') associated items.
                    let mut trait_types: Vec<crate::sig::TypeExpr> = Vec::new();
                    if ak == SyntaxKind::IMPL {
                        let impl_txt = tree.node_text(src, anc);
                        let hdr_end = impl_txt.find('{').unwrap_or(impl_txt.len());
                        if let Some(tr_ty) =
                            crate::sig::parse_full_impl(&impl_txt[..hdr_end]).trait_ty
                        {
                            trait_types.push(tr_ty);
                        }
                    } else if let Some(tbl) = tree.find_child(anc, SyntaxKind::TYPE_BOUND_LIST) {
                        for part in tree.node_text(src, tbl).split('+') {
                            let s = part.trim();
                            if !s.is_empty()
                                && !s.starts_with('\'')
                                && let Some(ty) = crate::sig::parse_type_expr(s)
                            {
                                trait_types.push(ty);
                            }
                        }
                    }
                    let mut visited_self_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
                    let mut self_trait_queue: std::collections::VecDeque<GlobalDefId> =
                        std::collections::VecDeque::new();
                    for tr_ty in &trait_types {
                        for tr_gid in self.resolver.resolve_type_expr_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            tr_ty,
                            0,
                            overlay,
                        ) {
                            if visited_self_traits.insert(tr_gid) {
                                self_trait_queue.push_back(tr_gid);
                            }
                        }
                    }
                    while let Some(tr_gid) = self_trait_queue.pop_front() {
                        for child in self.resolver.direct_children_fast(tr_gid, overlay) {
                            if let Some(ci) = self.resolver.def_info(child, overlay)
                                && ((strict_type_only && ci.kind == DefKind::TypeAlias)
                                    || (in_pattern && ci.kind == DefKind::Const)
                                    || (!strict_type_only
                                        && !in_pattern
                                        && (matches!(ci.kind, DefKind::Fn | DefKind::Const)
                                            || (allow_assoc_types
                                                && ci.kind == DefKind::TypeAlias))))
                                && !ci.name.is_empty()
                                && path_matches(&ci.name)
                                && seen.insert(ci.name.clone())
                            {
                                self.emit_assoc_def_candidate(child, &ci, allow_snippet, 1, items);
                            }
                        }
                        if visited_self_traits.len() < 16 {
                            for sup in self.resolver.trait_super_traits(tr_gid, overlay) {
                                if visited_self_traits.insert(sup) {
                                    self_trait_queue.push_back(sup);
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    fn collect_primitive_and_local_path_members(
        &self,
        ctx: PathCompleteCtx<'_>,
        segs: &[&str],
        containers: &[GlobalDefId],
        acc: &mut PathCompleteAcc,
    ) -> bool {
        let PathCompleteReq {
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            byte_offset,
            tree,
            is_global,
            prefix,
            in_use,
            allow_snippet,
            allow_record_snippet,
            overlay,
            limit,
            ..
        } = ctx.req;
        let strict_type_only = ctx.strict_type_only;
        let in_pattern = ctx.in_pattern;
        let allow_assoc_types = ctx.allow_assoc_types;
        let path_matches = |cand: &str| ctx.path_matches(cand);
        let PathCompleteAcc {
            items,
            seen,
            truncated,
            ..
        } = acc;

        // Primitive type associated items (`char::from`, `char::is_whitespace`, `u32::MIN`, `usize::MAX`, `str::from_utf8`)
        // and generic type parameter trait-bound associated items (`St::Item`, `C::Error`, `A::Error`).
        let mut resolved_primitive_mod = false;
        if !in_use && items.len() < limit {
            if let Some(prim) = self.resolver.resolve_primitive_path(
                from_crate,
                from_mod,
                inline_path,
                segs,
                is_global,
                &[],
                overlay,
            ) {
                resolved_primitive_mod = segs.len() == 1 && !is_global;
                let sys_ids = self.resolver.sysroot_crate_ids();
                let fp = hash64_str(prim);
                for rec in self.world.impls_for_self_ty(fp) {
                    if items.len() >= limit {
                        *truncated = true;
                        break;
                    }
                    if rec.trait_key != 0
                        || !sys_ids.iter().flatten().any(|&c| c == rec.crate_idx())
                        || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                    {
                        continue;
                    }
                    let impl_gid = GlobalDefId {
                        crate_id: rec.crate_idx(),
                        local_def: rec.local_def_id(),
                    };
                    if let Some(iinfo) = self.resolver.def_info(impl_gid, overlay) {
                        let hdr = parse_impl_header(&iinfo.signature);
                        if !hdr.self_type_head.is_empty() && hdr.self_type_head != prim {
                            continue;
                        }
                    }
                    for child in self.resolver.direct_children_fast(impl_gid, overlay) {
                        if let Some(ci) = self.resolver.def_info(child, overlay)
                            && ci.vis == Visibility::Pub
                            && ((strict_type_only && ci.kind == DefKind::TypeAlias)
                                || (in_pattern && ci.kind == DefKind::Const)
                                || (!strict_type_only
                                    && !in_pattern
                                    && (matches!(ci.kind, DefKind::Fn | DefKind::Const)
                                        || (allow_assoc_types && ci.kind == DefKind::TypeAlias))))
                            && !ci.name.is_empty()
                            && prefix_matches(&ci.name, prefix)
                            && seen.insert(ci.name.clone())
                        {
                            let kind_str = ci.kind.as_str();
                            let (label_detail, insert_snippet) = self.detail_and_snippet_for_crate(
                                child.crate_id,
                                kind_str,
                                &ci.name,
                                &ci.signature,
                                allow_snippet,
                                false,
                            );
                            items.push(make_candidate(
                                ci.name,
                                kind_str,
                                label_detail,
                                insert_snippet,
                                if ci.kind == DefKind::Fn && ci.has_self_param {
                                    3
                                } else {
                                    1
                                },
                                Some(child),
                            ));
                            if items.len() >= limit {
                                *truncated = true;
                                break;
                            }
                        }
                    }
                }
                // Macro-generated primitive integer/float inherent consts & assoc fns in `core`
                // (`u32::MAX`, `usize::MAX`, `i32::MIN`, `u64::from_str_radix`, `u32::from_le_bytes`)
                // plus prelude `TryFrom::try_from`, `ToOwned::to_owned`, `ToString::to_string`.
                // Guard strictly on genuine EXTERNAL sysroot (`SHARD_KIND_SYSROOT`) so
                // `#![rustc_coherence_is_core]` `--no-std` fixtures defining their own `impl u32`
                // never leak `BITS`/`MAX` even when a sibling workspace crate is named `core`!
                let has_ext_sysroot = self.has_external_sysroot(from_crate, src);
                if has_ext_sysroot && !strict_type_only && items.len() < limit {
                    if is_integer_ty_head(prim) {
                        emit_static_path_consts(
                            &[
                                ("MIN", "const MIN: Self"),
                                ("MAX", "const MAX: Self"),
                                ("BITS", "const BITS: u32"),
                            ],
                            prefix,
                            limit,
                            seen,
                            items,
                        );
                        if !in_pattern {
                            emit_static_path_fns(
                                &[
                                    (
                                        "from_str_radix",
                                        "fn(src: &str, radix: u32) -> Result<Self, ParseIntError>",
                                        "from_str_radix(${1:src}, ${2:radix})$0",
                                    ),
                                    (
                                        "from_le_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_le_bytes(${1:bytes})$0",
                                    ),
                                    (
                                        "from_be_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_be_bytes(${1:bytes})$0",
                                    ),
                                    (
                                        "from_ne_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_ne_bytes(${1:bytes})$0",
                                    ),
                                    ("from_le", "fn(x: Self) -> Self", "from_le(${1:x})$0"),
                                    ("from_be", "fn(x: Self) -> Self", "from_be(${1:x})$0"),
                                ],
                                prefix,
                                allow_snippet,
                                limit,
                                seen,
                                items,
                            );
                        }
                    } else if matches!(prim, "f32" | "f64") {
                        emit_static_path_consts(
                            &[
                                ("MIN", "const MIN: Self"),
                                ("MAX", "const MAX: Self"),
                                ("EPSILON", "const EPSILON: Self"),
                                ("INFINITY", "const INFINITY: Self"),
                                ("NEG_INFINITY", "const NEG_INFINITY: Self"),
                                ("NAN", "const NAN: Self"),
                                ("MIN_POSITIVE", "const MIN_POSITIVE: Self"),
                            ],
                            prefix,
                            limit,
                            seen,
                            items,
                        );
                        if !in_pattern {
                            emit_static_path_fns(
                                &[
                                    ("from_bits", "fn(v: u64) -> Self", "from_bits(${1:v})$0"),
                                    (
                                        "from_le_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_le_bytes(${1:bytes})$0",
                                    ),
                                    (
                                        "from_be_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_be_bytes(${1:bytes})$0",
                                    ),
                                    (
                                        "from_ne_bytes",
                                        "fn(bytes: [u8; N]) -> Self",
                                        "from_ne_bytes(${1:bytes})$0",
                                    ),
                                ],
                                prefix,
                                allow_snippet,
                                limit,
                                seen,
                                items,
                            );
                        }
                    }
                }
                // Prelude `From`/`TryFrom`/`Default`/`Ord`/`PartialOrd`/`PartialEq`/`Clone`
                // (and `ToOwned`/`ToString` on `str`) associated items on primitive types.
                if !strict_type_only && !in_pattern && items.len() < limit {
                    let prelude_pairs: &[(&str, &str, u8)] = if prim == "str" {
                        &[
                            ("From", "from", 2),
                            ("Default", "default", 2),
                            ("ToOwned", "to_owned", 3),
                            ("ToString", "to_string", 3),
                            ("Ord", "cmp", 3),
                            ("PartialOrd", "partial_cmp", 3),
                            ("PartialEq", "eq", 3),
                            ("PartialEq", "ne", 3),
                        ]
                    } else if is_integer_ty_head(prim) {
                        &[
                            ("From", "from", 2),
                            ("TryFrom", "try_from", 2),
                            ("Default", "default", 2),
                            ("Ord", "cmp", 3),
                            ("Ord", "max", 3),
                            ("Ord", "min", 3),
                            ("Ord", "clamp", 3),
                            ("PartialOrd", "partial_cmp", 3),
                            ("PartialEq", "eq", 3),
                            ("PartialEq", "ne", 3),
                            ("Clone", "clone", 3),
                        ]
                    } else if matches!(prim, "bool" | "char") {
                        &[
                            ("From", "from", 2),
                            ("Default", "default", 2),
                            ("Ord", "cmp", 3),
                            ("PartialOrd", "partial_cmp", 3),
                            ("PartialEq", "eq", 3),
                            ("PartialEq", "ne", 3),
                            ("Clone", "clone", 3),
                        ]
                    } else {
                        &[
                            ("From", "from", 2),
                            ("Default", "default", 2),
                            ("PartialOrd", "partial_cmp", 3),
                            ("PartialEq", "eq", 3),
                            ("PartialEq", "ne", 3),
                            ("Clone", "clone", 3),
                        ]
                    };
                    for &(tname, fname, stier) in prelude_pairs {
                        if !prefix_matches(fname, prefix) || seen.contains(fname) {
                            continue;
                        }
                        if let Some(tr_gid) = self.lookup_sysroot_trait_fst(&sys_ids, tname)
                            && let Some(fgid) = self
                                .resolver
                                .find_direct_child_by_name(tr_gid, fname, true, overlay)
                                .into_iter()
                                .next()
                            && let Some(ci) = self.resolver.def_info(fgid, overlay)
                            && seen.insert(ci.name.clone())
                        {
                            let (label_detail, insert_snippet) =
                                completion_detail_and_snippet_with_cfg(
                                    "fn",
                                    &ci.name,
                                    &ci.signature,
                                    allow_snippet,
                                    false,
                                    None,
                                );
                            items.push(make_candidate(
                                ci.name,
                                "fn",
                                label_detail,
                                insert_snippet,
                                stier,
                                Some(fgid),
                            ));
                        }
                    }
                }
            } else if containers.is_empty() && segs.len() == 1 && !is_global {
                let bounds = collect_generic_param_trait_bounds(tree, src, byte_offset, segs[0]);
                for (b_segs, b_glob) in bounds {
                    let b_refs: Vec<&str> = b_segs.iter().map(String::as_str).collect();
                    for tr_gid in self.resolver.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &b_refs,
                        b_glob,
                        0,
                        overlay,
                    ) {
                        if !self
                            .resolver
                            .def_info(tr_gid, overlay)
                            .is_some_and(|i| i.kind == DefKind::Trait)
                        {
                            continue;
                        }
                        for child in self.resolver.direct_children_fast(tr_gid, overlay) {
                            if let Some(ci) = self.resolver.def_info(child, overlay)
                                && ((strict_type_only && ci.kind == DefKind::TypeAlias)
                                    || (in_pattern && ci.kind == DefKind::Const)
                                    || (!strict_type_only
                                        && !in_pattern
                                        && (matches!(ci.kind, DefKind::Fn | DefKind::Const)
                                            || (allow_assoc_types
                                                && ci.kind == DefKind::TypeAlias))))
                                && !ci.name.is_empty()
                                && prefix_matches(&ci.name, prefix)
                                && seen.insert(ci.name.clone())
                            {
                                self.emit_assoc_def_candidate(child, &ci, allow_snippet, 1, items);
                            }
                        }
                    }
                }
                // Function-local / current-file `mod`, `enum`, `struct` (`#[derive(...)]`), and `impl`
                // fallback (e.g. `fn main() { mod foo { pub struct Public; } foo::| }`,
                // `#[test] fn t() { #[derive(Parser)] struct Opt { ... } Opt::| }`,
                // `enum Child1 { Command1(..) } Child1::|`).
                // Strictly restrict to items in the SAME enclosing `MODULE` as the cursor so items
                // declared inside a sibling/child `mod foo { ... }` never bypass flyimport!
                if items.is_empty() {
                    use rsym_parser::SyntaxKind;
                    let target_name = segs[0];
                    let cursor_enclosing_mod: Option<u32> = tree
                        .find_token_at(byte_offset)
                        .or_else(|| {
                            byte_offset
                                .checked_sub(1)
                                .and_then(|o| tree.find_token_at(o))
                        })
                        .and_then(|tid| {
                            tree.ancestors(tree.tokens[tid as usize].parent)
                                .into_iter()
                                .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
                        });
                    let cursor_mod_imports_super = cursor_enclosing_mod
                        .is_some_and(|cm| tree.node_text(src, cm).contains("use super::"));
                    for (nid, node) in tree.nodes.iter().enumerate() {
                        let nk = node.kind;
                        if !matches!(
                            nk,
                            SyntaxKind::MODULE
                                | SyntaxKind::STRUCT
                                | SyntaxKind::ENUM
                                | SyntaxKind::IMPL
                        ) {
                            continue;
                        }
                        let node_enclosing_mod = tree
                            .ancestors(node.parent)
                            .into_iter()
                            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE);
                        let mod_accessible = node_enclosing_mod == cursor_enclosing_mod
                            || (cursor_mod_imports_super && node_enclosing_mod.is_none());
                        if !mod_accessible {
                            continue;
                        }
                        if nk == SyntaxKind::MODULE
                            && let Some(nn) = tree.find_child(nid as u32, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                            && strip_raw_ident(tree.tok_text(src, tid)) == target_name
                            && let Some(il) = tree.find_child(nid as u32, SyntaxKind::ITEM_LIST)
                        {
                            for ch in tree.child_nodes(il) {
                                let ck = tree.nodes[ch as usize].kind;
                                let Some(dk) = (match ck {
                                    SyntaxKind::STRUCT => Some(DefKind::Struct),
                                    SyntaxKind::ENUM => Some(DefKind::Enum),
                                    SyntaxKind::UNION => Some(DefKind::Union),
                                    SyntaxKind::TRAIT => Some(DefKind::Trait),
                                    SyntaxKind::FN => Some(DefKind::Fn),
                                    SyntaxKind::CONST => Some(DefKind::Const),
                                    SyntaxKind::STATIC => Some(DefKind::Static),
                                    SyntaxKind::TYPE_ALIAS => Some(DefKind::TypeAlias),
                                    SyntaxKind::MODULE => Some(DefKind::Module),
                                    SyntaxKind::MACRO_RULES => Some(DefKind::MacroRules),
                                    _ => None,
                                }) else {
                                    continue;
                                };
                                let is_pub = tree.find_child(ch, SyntaxKind::VISIBILITY).is_some();
                                if !is_pub
                                    || !mod_member_kind_allowed(dk, strict_type_only, in_pattern)
                                {
                                    continue;
                                }
                                if let Some(cnn) = tree.find_child(ch, SyntaxKind::NAME)
                                    && let Some(ctid) = tree.first_ident_tok(cnn)
                                {
                                    let cname = strip_raw_ident(tree.tok_text(src, ctid));
                                    if !cname.is_empty()
                                        && path_matches(cname)
                                        && seen.insert(cname.to_owned())
                                    {
                                        items.push(make_candidate(
                                            cname.to_owned(),
                                            dk.as_str(),
                                            None,
                                            None,
                                            0,
                                            None,
                                        ));
                                    }
                                }
                            }
                        } else if !strict_type_only
                            && matches!(nk, SyntaxKind::STRUCT | SyntaxKind::ENUM)
                            && let Some(nn) = tree.find_child(nid as u32, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                            && strip_raw_ident(tree.tok_text(src, tid)) == target_name
                        {
                            if nk == SyntaxKind::ENUM
                                && let Some(vl) =
                                    tree.find_child(nid as u32, SyntaxKind::VARIANT_LIST)
                            {
                                for vch in tree.child_nodes(vl) {
                                    if tree.nodes[vch as usize].kind == SyntaxKind::VARIANT
                                        && let Some(vnn) = tree.find_child(vch, SyntaxKind::NAME)
                                        && let Some(vtid) = tree.first_ident_tok(vnn)
                                    {
                                        let vname = strip_raw_ident(tree.tok_text(src, vtid));
                                        if !vname.is_empty()
                                            && prefix_matches(vname, prefix)
                                            && seen.insert(vname.to_owned())
                                        {
                                            let vtxt = tree.node_text(src, vch);
                                            let is_tuple = vtxt.contains('(');
                                            let is_rec = vtxt.contains('{');
                                            let (label_detail, insert_snippet) =
                                                if is_tuple || is_rec {
                                                    completion_detail_and_snippet(
                                                        "variant",
                                                        vname,
                                                        vtxt,
                                                        if is_tuple {
                                                            allow_snippet
                                                        } else {
                                                            allow_record_snippet
                                                        },
                                                        false,
                                                    )
                                                } else {
                                                    (None, None)
                                                };
                                            items.push(make_candidate(
                                                vname.to_owned(),
                                                "variant",
                                                label_detail,
                                                insert_snippet,
                                                0,
                                                None,
                                            ));
                                        }
                                    }
                                }
                            }
                            if !in_pattern {
                                let derives =
                                    extract_node_derive_names(src, node.byte_start, node.byte_end);
                                if !derives.is_empty() {
                                    self.emit_derived_trait_assoc_items(
                                        DerivedAssocCtx {
                                            from_crate,
                                            prefix,
                                            allow_snippet,
                                            overlay,
                                            limit,
                                        },
                                        derives,
                                        seen,
                                        items,
                                    );
                                }
                            }
                        } else if !strict_type_only && nk == SyntaxKind::IMPL {
                            let impl_txt = tree.node_text(src, nid as u32);
                            let hdr_end = impl_txt.find('{').unwrap_or(impl_txt.len());
                            let parsed = crate::sig::parse_full_impl(&impl_txt[..hdr_end]);
                            if parsed.self_ty.as_ref().and_then(|t| t.head_name())
                                == Some(target_name)
                                && let Some(ail) =
                                    tree.find_child(nid as u32, SyntaxKind::ASSOC_ITEM_LIST)
                            {
                                for ch in tree.child_nodes(ail) {
                                    let ck = tree.nodes[ch as usize].kind;
                                    let dk_opt = match ck {
                                        SyntaxKind::CONST => Some(DefKind::Const),
                                        SyntaxKind::FN if !in_pattern => Some(DefKind::Fn),
                                        SyntaxKind::TYPE_ALIAS if allow_assoc_types => {
                                            Some(DefKind::TypeAlias)
                                        }
                                        _ => None,
                                    };
                                    if let Some(dk) = dk_opt
                                        && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                        && let Some(tid) = tree.first_ident_tok(nn)
                                    {
                                        let cname = strip_raw_ident(tree.tok_text(src, tid));
                                        if !cname.is_empty()
                                            && prefix_matches(cname, prefix)
                                            && seen.insert(cname.to_owned())
                                        {
                                            let has_self = tree
                                                .find_child(ch, SyntaxKind::PARAM_LIST)
                                                .is_some_and(|pl| {
                                                    tree.node_text(src, pl).contains("self")
                                                });
                                            items.push(CompletionCandidate {
                                                label: cname.to_owned(),
                                                kind: dk.as_str().to_owned(),
                                                detail: None,
                                                label_detail: None,
                                                insert_snippet: None,
                                                sort_tier: if dk == DefKind::Fn && has_self {
                                                    3
                                                } else {
                                                    1
                                                },
                                                def_id: None,
                                                needs_import: false,
                                                text_edit: None,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        resolved_primitive_mod
    }

    fn collect_flyimport_path_members(
        &self,
        ctx: PathCompleteCtx<'_>,
        segs: &[&str],
        containers: &[GlobalDefId],
        resolved_primitive_mod: bool,
        attr_cache: &mut AttrCheckCache,
        acc: &mut PathCompleteAcc,
    ) {
        let PathCompleteReq {
            from_crate,
            prefix,
            in_use,
            allow_snippet,
            allow_unstable,
            overlay,
            ..
        } = ctx.req;
        let PathCompleteAcc { items, seen, .. } = acc;

        // Unresolved qualified container flyimport fallback (`bar::baz::Ite$0`, `Item::TEST_A$0`,
        // `bar::Item::TEST_A$0`, `env::var$0`, `str::from$0` -> `use core::str`): when `containers`
        // failed to resolve locally and `prefix` is non-empty, look up `segs.last()` in
        // `world.sym_fst()` (verifying preceding path segments against the container's module
        // chain) and emit matching public members with `needs_import = true`.
        if !in_use
            && containers.is_empty()
            && (items.is_empty() || resolved_primitive_mod)
            && !segs.is_empty()
            && !prefix.is_empty()
        {
            let last_seg = segs[segs.len() - 1];
            let mut cand_containers: Vec<GlobalDefId> = Vec::new();
            for (cid, ldef, kind) in self.world.lookup_exact_symbol(last_seg) {
                if resolved_primitive_mod && kind != DefKind::Module {
                    continue;
                }
                if !matches!(
                    kind,
                    DefKind::Module
                        | DefKind::Struct
                        | DefKind::Enum
                        | DefKind::Union
                        | DefKind::Trait
                ) || !self.world.crate_reaches(cid, from_crate)
                {
                    continue;
                }
                let g = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if attr_cache.is_hidden_or_unstable(
                    self,
                    from_crate,
                    g,
                    allow_unstable,
                    overlay,
                    true,
                ) {
                    continue;
                }
                // If multi-segment qualifier (`bar::baz::Ite` or `bar::Item::TEST_A`), verify
                // the preceding segment matches the parent module name.
                if segs.len() >= 2 {
                    let prev_seg = segs[segs.len() - 2];
                    let parent_matches = if let Some(sh) = self.cache.get_shard(cid)
                        && let Some(mt) = self.resolver.get_mod_tree(cid)
                    {
                        let view = sh.view();
                        let owner = if kind == DefKind::Module {
                            mt.mod_parent.get(&ldef).copied().unwrap_or(MOD_ROOT)
                        } else {
                            Resolver::def_owner_mod_fast(&view, ldef)
                        };
                        if owner == MOD_ROOT {
                            self.world.crate_name(cid) == prev_seg
                        } else {
                            view.defs()
                                .get(owner as usize)
                                .is_some_and(|r| strip_raw_ident(view.def_name(r)) == prev_seg)
                        }
                    } else {
                        false
                    };
                    if !parent_matches {
                        continue;
                    }
                }
                cand_containers.push(g);
                if cand_containers.len() >= 8 {
                    break;
                }
            }
            let mut fly_seen: FxHashSet<String> = FxHashSet::default();
            for cgid in cand_containers {
                let Some(cinfo) = self.resolver.def_info(cgid, overlay) else {
                    continue;
                };
                let seen_set = if resolved_primitive_mod {
                    &mut fly_seen
                } else {
                    &mut *seen
                };
                if cinfo.kind == DefKind::Module {
                    if let Some(mt) = self.resolver.get_mod_tree(cgid.crate_id) {
                        for (name, defs) in mt.mod_items_iter(cgid.local_def) {
                            if flyimport_fuzzy_rank(name, prefix).is_none() {
                                continue;
                            }
                            if let Some(&ldef) = defs.first() {
                                let child_gid = GlobalDefId {
                                    crate_id: cgid.crate_id,
                                    local_def: ldef,
                                };
                                if let Some(ci) = self.resolver.def_info(child_gid, overlay)
                                    && (cgid.crate_id == from_crate || ci.vis == Visibility::Pub)
                                    && seen_set.insert(name.to_owned())
                                {
                                    let kind_str = ci.kind.as_str();
                                    let (label_detail, insert_snippet) =
                                        completion_detail_and_snippet(
                                            kind_str,
                                            name,
                                            &ci.signature,
                                            allow_snippet,
                                            false,
                                        );
                                    let mut cand = make_candidate(
                                        name.to_owned(),
                                        kind_str,
                                        label_detail,
                                        insert_snippet,
                                        2,
                                        Some(child_gid),
                                    );
                                    cand.needs_import = true;
                                    items.push(cand);
                                }
                            }
                        }
                        for imp in mt.mod_imports(cgid.local_def) {
                            if !imp.is_pub || imp.is_glob {
                                continue;
                            }
                            let Some(lname) = imp.local_name() else {
                                continue;
                            };
                            if flyimport_fuzzy_rank(lname, prefix).is_none()
                                || !seen_set.insert(lname.to_owned())
                            {
                                continue;
                            }
                            let isegs = imp.path_refs();
                            let resolved = self
                                .resolver
                                .resolve_path_with_overlay(
                                    cgid.crate_id,
                                    cgid.local_def,
                                    &[],
                                    None,
                                    &isegs,
                                    imp.is_global,
                                    0,
                                    overlay,
                                )
                                .into_iter()
                                .next();
                            let di = resolved.and_then(|g| self.resolver.def_info(g, overlay));
                            let kind_str = di.as_ref().map(|i| i.kind.as_str()).unwrap_or("fn");
                            items.push(CompletionCandidate {
                                label: lname.to_owned(),
                                kind: kind_str.to_owned(),
                                detail: None,
                                label_detail: None,
                                insert_snippet: None,
                                sort_tier: 2,
                                def_id: resolved,
                                needs_import: true,
                                text_edit: None,
                            });
                        }
                    }
                } else if matches!(cinfo.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                    let head = strip_raw_ident(&cinfo.name);
                    for rec in self.world.impls_for_self_ty(hash64_str(head)) {
                        if rec.trait_key != 0
                            || rec.crate_idx() != cgid.crate_id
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
                                && matches!(
                                    ci.kind,
                                    DefKind::Fn | DefKind::Const | DefKind::TypeAlias
                                )
                                && (cgid.crate_id == from_crate || ci.vis == Visibility::Pub)
                                && flyimport_fuzzy_rank(&ci.name, prefix).is_some()
                                && seen.insert(ci.name.clone())
                            {
                                let kind_str = ci.kind.as_str();
                                let (label_detail, insert_snippet) = completion_detail_and_snippet(
                                    kind_str,
                                    &ci.name,
                                    &ci.signature,
                                    allow_snippet,
                                    false,
                                );
                                items.push(CompletionCandidate {
                                    label: ci.name,
                                    kind: kind_str.to_owned(),
                                    detail: label_detail.clone(),
                                    label_detail,
                                    insert_snippet,
                                    sort_tier: 2,
                                    def_id: Some(child),
                                    needs_import: true,
                                    text_edit: None,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn finalize_path_completion_items(
        &self,
        ctx: PathCompleteCtx<'_>,
        segs: &[&str],
        containers: &[GlobalDefId],
        attr_cache: &mut AttrCheckCache,
        acc: &mut PathCompleteAcc,
    ) {
        let PathCompleteReq {
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            resolved_path,
            src,
            byte_offset,
            tree,
            prefix,
            in_use,
            allow_unstable,
            overlay,
            ..
        } = ctx.req;
        let site_ctx = ctx.site_ctx;
        let prefix_start = ctx.prefix_start;
        let strict_type_only = ctx.strict_type_only;
        let path_matches = |cand: &str| ctx.path_matches(cand);
        let PathCompleteAcc {
            items,
            is_module_container,
            ..
        } = acc;

        // When inside `use self::foo$0;` / `use crate::$0`, filter out the incomplete current
        // `use` leaf itself if it matched only as an unresolved import (not an actual item).
        if in_use {
            items.retain(|it| {
                !matches!(it.label.as_str(), "crate" | "self" | "super")
                    && !(it.def_id.is_none() && it.label == prefix && !prefix.is_empty())
            });
            // Inside `use foo::{$0}` (nested brace group), also offer `self` keyword.
            let bytes = src.as_bytes();
            let mut bp = prefix_start as usize;
            while bp > 0 && bytes[bp - 1].is_ascii_whitespace() {
                bp -= 1;
            }
            if bp > 0
                && matches!(bytes[bp - 1], b'{' | b',')
                && path_matches("self")
                && !items.iter().any(|it| it.label == "self")
            {
                items.push(make_candidate(
                    "self".to_owned(),
                    "keyword",
                    None,
                    None,
                    1,
                    None,
                ));
            }
            // Inside `use super::$0`, offer `super` keyword when parent module isn't crate root.
            if segs.iter().all(|&s| s == "super")
                && !segs.is_empty()
                && containers.iter().any(|c| c.local_def != MOD_ROOT)
                && path_matches("super")
                && !items.iter().any(|it| it.label == "super")
            {
                items.push(make_candidate(
                    "super".to_owned(),
                    "keyword",
                    None,
                    None,
                    1,
                    None,
                ));
            }
        }

        // Inside `Trait2<self::$0>` (generic arg list), emit `dyn` when the module has any visible trait.
        if strict_type_only
            && *is_module_container
            && !in_use
            && let Some(tid) = tree.find_token_at(byte_offset).or_else(|| {
                byte_offset
                    .checked_sub(1)
                    .and_then(|o| tree.find_token_at(o))
            })
            && tree
                .ancestors(tree.tokens[tid as usize].parent)
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == rsym_parser::SyntaxKind::GENERIC_ARG_LIST)
            && !items.iter().any(|it| it.label == "dyn")
        {
            items.push(make_candidate(
                "dyn".to_owned(),
                "keyword",
                None,
                None,
                1,
                None,
            ));
        }

        // Missing `->` return type on qualified path (`fn foo() foo::$0`, `fn foo() foo::N$0`):
        // prepend `-> ` before the start of the path (`foo::`)!
        if site_ctx.is_missing_ret_arrow && !in_use {
            let ret_start = (site_ctx.ret_arrow_insert_byte as usize).min(src.len());
            let path_prefix = src
                .get(ret_start..(prefix_start as usize).min(src.len()))
                .unwrap_or("");
            let arrow = if site_ctx.ret_arrow_needs_leading_space {
                " ->"
            } else {
                "-> "
            };
            for cand in items.iter_mut() {
                if cand.kind == "macro" || cand.kind == "macro_rules" {
                    continue;
                }
                let ins = if cand.kind == "mod" || cand.kind == "module" {
                    format!("{arrow}{path_prefix}{}::", cand.label)
                } else {
                    format!("{arrow}{path_prefix}{}", cand.label)
                };
                cand.text_edit = Some(CompletionTextEdit {
                    byte_start: ret_start as u32,
                    byte_end: byte_offset,
                    new_text: ins,
                    is_snippet: false,
                });
            }
        }

        self.rank_and_filter_path_result(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            resolved_path,
            tree,
            src,
            byte_offset,
            prefix,
            in_use,
            *is_module_container,
            site_ctx,
            overlay,
            allow_unstable,
            attr_cache,
            items,
        );
    }

    /// Helper: emit completion candidates from an explicit or glob `use` / `pub use` import.
    /// Emit associated `fn`/`const` items for traits derived via `#[derive(...)]`
    /// (e.g. `Parser` + `CommandFactory`, `Default`, `ValueEnum`, `Subcommand`, `Args`).
    fn emit_derived_trait_assoc_items(
        &self,
        dctx: DerivedAssocCtx<'_>,
        mut derives: Vec<String>,
        seen: &mut FxHashSet<String>,
        items: &mut Vec<CompletionCandidate>,
    ) {
        let DerivedAssocCtx {
            from_crate,
            prefix,
            allow_snippet,
            overlay,
            limit,
        } = dctx;
        if derives.iter().any(|d| d == "Parser") && !derives.iter().any(|d| d == "CommandFactory") {
            derives.push("CommandFactory".to_owned());
        }
        for dname in derives {
            for (tcid, tdef, tkind) in self.world.lookup_exact_symbol(&dname) {
                if tkind != DefKind::Trait || !self.world.crate_reaches(tcid, from_crate) {
                    continue;
                }
                let tr_gid = GlobalDefId {
                    crate_id: tcid,
                    local_def: tdef,
                };
                for child in self.resolver.direct_children_fast(tr_gid, overlay) {
                    if items.len() >= limit {
                        break;
                    }
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && matches!(ci.kind, DefKind::Fn | DefKind::Const)
                        && !ci.name.is_empty()
                        && prefix_matches(&ci.name, prefix)
                        && seen.insert(ci.name.clone())
                    {
                        let kind_str = ci.kind.as_str();
                        let (label_detail, insert_snippet) = completion_detail_and_snippet(
                            kind_str,
                            &ci.name,
                            &ci.signature,
                            allow_snippet,
                            false,
                        );
                        items.push(make_candidate(
                            ci.name,
                            kind_str,
                            label_detail,
                            insert_snippet,
                            if ci.kind == DefKind::Fn && ci.has_self_param {
                                3
                            } else {
                                2
                            },
                            Some(child),
                        ));
                    }
                }
                break;
            }
        }
    }

    fn push_import_completion_candidates(
        &self,
        mod_loc: (u16, u32),
        imp: &crate::module_tree::ParsedImport,
        ictx: ImportCompleteCtx<'_>,
        out: &mut ImportOut<'_>,
        depth: u8,
    ) {
        let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
        self.push_import_completion_candidates_segs(
            mod_loc,
            (&segs, imp.is_global, imp.is_glob, imp.local_name()),
            ictx,
            out,
            depth,
        );
    }

    fn push_import_completion_candidates_segs(
        &self,
        mod_loc: (u16, u32),
        imp_spec: (&[&str], bool, bool, Option<&str>),
        ictx: ImportCompleteCtx<'_>,
        out: &mut ImportOut<'_>,
        depth: u8,
    ) {
        let (mod_crate, mod_id) = mod_loc;
        let (segs, is_global, is_glob, local_name_opt) = imp_spec;
        let seen = &mut *out.seen;
        let seen_mods = &mut *out.seen_mods;
        let items = &mut *out.items;
        let truncated = &mut *out.truncated;
        let ImportCompleteCtx {
            allow_restricted,
            prefix,
            in_use,
            followed_by_bang,
            allow_snippet,
            strict_type_only,
            in_pattern,
            overlay,
            limit,
        } = ictx;
        let imp_matches = |cand: &str| in_use || in_scope_prefix_matches(cand, prefix);
        // Keep sysroot glob recursion at depth <= 2 (so `std::|` stays ~5ms) while allowing
        // depth <= 3 for non-sysroot facade crates like `clap -> clap_builder -> builder::*`.
        let max_depth = if matches!(self.world.crate_name(mod_crate), "std" | "core" | "alloc") {
            2
        } else {
            3
        };
        if *truncated || depth > max_depth || seen_mods.len() >= 32 {
            return;
        }
        if is_glob {
            if segs.is_empty() {
                return;
            }
            let mut targets = self.resolver.resolve_path_with_overlay(
                mod_crate,
                mod_id,
                &[],
                None,
                segs,
                is_global,
                0,
                overlay,
            );
            // Support crate-level glob re-exports like `pub use clap_builder::*;`!
            if targets.is_empty()
                && segs.len() == 1
                && !is_global
                && let Some(ext_cid) = self
                    .resolver
                    .resolve_extern_crate_with_overlay(mod_crate, segs[0], overlay)
            {
                targets.push(GlobalDefId {
                    crate_id: ext_cid,
                    local_def: MOD_ROOT,
                });
            }
            for tgid in targets {
                let is_mod = tgid.local_def == MOD_ROOT
                    || self
                        .resolver
                        .def_info(tgid, overlay)
                        .is_some_and(|i| i.kind == DefKind::Module);
                if !is_mod || !seen_mods.insert(tgid) {
                    continue;
                }
                // Enumerate overlay inline `mod foo { ... }` when `tgid` is an overlay module!
                if is_overlay_def(tgid.local_def)
                    && let Some(ov) = overlay
                    && let Some((of, odef)) = ov.get_def(tgid)
                    && !odef.is_outline_mod
                {
                    let mut sub_path = odef.inline_mod_path.clone();
                    sub_path.push(odef.name.clone());
                    let gmt_opt = self.resolver.get_mod_tree(tgid.crate_id);
                    for d in &of.defs {
                        let vis_ok = d.vis == Visibility::Pub
                            || (allow_restricted
                                && depth == 0
                                && mod_item_visible_from(
                                    mod_crate,
                                    mod_id,
                                    tgid.crate_id,
                                    of.owning_mod,
                                    d.vis,
                                    gmt_opt.as_deref(),
                                ));
                        if matches!(d.kind, DefKind::Impl | DefKind::Field | DefKind::Variant)
                            || d.inline_mod_path != sub_path
                            || !vis_ok
                            || !self.resolver.is_overlay_def_cfg_active(of, d)
                            || !mod_member_kind_allowed(d.kind, strict_type_only, in_pattern)
                        {
                            continue;
                        }
                        let name = strip_raw_ident(&d.name);
                        let before_win =
                            Some(window_before_byte(&of.src, d.name_start as usize, 160));
                        if !name.is_empty() && imp_matches(name) {
                            let is_fn_macro = !in_use
                                && !followed_by_bang
                                && matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef);
                            let dedup_key = if is_fn_macro {
                                format!("{name}!")
                            } else {
                                name.to_owned()
                            };
                            if !is_rustc_builtin_non_fn_macro(
                                d.kind,
                                name,
                                &d.signature,
                                before_win,
                            ) && seen.insert(dedup_key)
                            {
                                let kind_str = d.kind.as_str();
                                let (label, label_detail, insert_snippet) = if is_fn_macro {
                                    let (ml, ms) =
                                        format_fn_macro_completion(name, allow_snippet, before_win);
                                    (ml, None, ms)
                                } else {
                                    let (ld, ins) = self.detail_and_snippet_for_crate(
                                        tgid.crate_id,
                                        kind_str,
                                        name,
                                        &d.signature,
                                        allow_snippet,
                                        false,
                                    );
                                    (name.to_owned(), ld, ins)
                                };
                                items.push(CompletionCandidate {
                                    label,
                                    kind: kind_str.to_owned(),
                                    detail: label_detail.clone(),
                                    label_detail,
                                    insert_snippet,
                                    sort_tier: 0,
                                    def_id: Some(of.global_def_id(d.idx)),
                                    needs_import: false,
                                    text_edit: None,
                                });
                                if items.len() >= limit {
                                    *truncated = true;
                                    return;
                                }
                            }
                        }
                    }
                    continue;
                }
                let Some(gmt) = self.resolver.get_mod_tree(tgid.crate_id) else {
                    continue;
                };
                for (name, defs) in gmt.mod_items_iter(tgid.local_def) {
                    if !imp_matches(name) {
                        continue;
                    }
                    for &ldef in defs {
                        let child_gid = GlobalDefId {
                            crate_id: tgid.crate_id,
                            local_def: ldef,
                        };
                        let Some(ci) = self.resolver.def_info(child_gid, overlay) else {
                            continue;
                        };
                        let is_fn_macro = !in_use
                            && !followed_by_bang
                            && matches!(ci.kind, DefKind::MacroRules | DefKind::MacroDef);
                        let dedup_key = if is_fn_macro {
                            format!("{name}!")
                        } else {
                            name.to_owned()
                        };
                        if (ci.vis == Visibility::Pub
                            || (allow_restricted
                                && depth == 0
                                && mod_item_visible_from(
                                    mod_crate,
                                    mod_id,
                                    tgid.crate_id,
                                    tgid.local_def,
                                    ci.vis,
                                    Some(gmt.as_ref()),
                                )))
                            && mod_member_kind_allowed(ci.kind, strict_type_only, in_pattern)
                            && !is_rustc_builtin_non_fn_macro(ci.kind, name, &ci.signature, None)
                            && seen.insert(dedup_key)
                        {
                            let kind_str = ci.kind.as_str();
                            let (label, label_detail, insert_snippet) = if is_fn_macro {
                                let (ml, ms) =
                                    format_fn_macro_completion(name, allow_snippet, None);
                                (ml, None, ms)
                            } else {
                                let cfg_eval = |e: &str| {
                                    self.resolver.is_overlay_cfg_active(child_gid.crate_id, e)
                                };
                                let (ld, ins) = completion_detail_and_snippet_with_cfg(
                                    kind_str,
                                    name,
                                    &ci.signature,
                                    allow_snippet,
                                    false,
                                    Some(&cfg_eval),
                                );
                                (name.to_owned(), ld, ins)
                            };
                            items.push(CompletionCandidate {
                                label,
                                kind: kind_str.to_owned(),
                                detail: label_detail.clone(),
                                label_detail,
                                insert_snippet,
                                sort_tier: 0,
                                def_id: Some(child_gid),
                                needs_import: false,
                                text_edit: None,
                            });
                            if items.len() >= limit {
                                *truncated = true;
                                return;
                            }
                        }
                    }
                }
                for sub in gmt.mod_imports(tgid.local_def) {
                    if sub.is_pub {
                        let sub_segs = sub.path_refs();
                        self.push_import_completion_candidates_segs(
                            (tgid.crate_id, tgid.local_def),
                            (&sub_segs, sub.is_global, sub.is_glob, sub.local_name()),
                            ImportCompleteCtx {
                                allow_restricted: false,
                                ..ictx
                            },
                            &mut ImportOut {
                                seen,
                                seen_mods,
                                items,
                                truncated,
                            },
                            depth + 1,
                        );
                        if *truncated {
                            return;
                        }
                    }
                }
            }
            return;
        }

        let Some(local_name) = local_name_opt else {
            return;
        };
        if matches!(local_name, "crate" | "self" | "super" | "_") || !imp_matches(local_name) {
            return;
        }
        if seen.contains(local_name)
            && (in_use || followed_by_bang || seen.contains(&format!("{local_name}!")))
        {
            return;
        }
        // O(1) fast path for 2-segment crate-root re-exports (e.g. `std/src/lib.rs`'s ~70
        // `pub use core::fmt;`, `pub use alloc_crate::vec;`, and compiler-builtin macros like
        // `pub use core::derive;` that otherwise trigger repeated glob/fallback scans!).
        let resolved = if segs.len() == 2 && !is_global {
            let root_cid = if segs[0] == "crate" {
                Some(mod_crate)
            } else {
                self.resolver
                    .resolve_extern_crate_with_overlay(mod_crate, segs[0], overlay)
            };
            if let Some(rcid) = root_cid
                && let Some(rmt) = self.resolver.get_mod_tree(rcid)
            {
                if let Some(defs) = rmt.mod_item_defs(MOD_ROOT, segs[1])
                    && let Some(&ldef) = defs.first()
                {
                    Some(GlobalDefId {
                        crate_id: rcid,
                        local_def: ldef,
                    })
                } else if rmt
                    .mod_imports(MOD_ROOT)
                    .any(|ri| ri.is_pub && (ri.is_glob || ri.local_name() == Some(segs[1])))
                {
                    self.resolver
                        .resolve_path_with_overlay(
                            rcid,
                            MOD_ROOT,
                            &[],
                            None,
                            &[segs[1]],
                            false,
                            0,
                            overlay,
                        )
                        .into_iter()
                        .next()
                } else {
                    None
                }
            } else if root_cid.is_none()
                && matches!(self.world.crate_name(mod_crate), "std" | "core" | "alloc")
            {
                // Unindexed sysroot helper crate (e.g. `std_detect`): avoid slow glob fallback.
                None
            } else {
                self.resolver
                    .resolve_path_with_overlay(
                        mod_crate,
                        mod_id,
                        &[],
                        None,
                        segs,
                        is_global,
                        0,
                        overlay,
                    )
                    .into_iter()
                    .next()
            }
        } else if !segs.is_empty() {
            self.resolver
                .resolve_path_with_overlay(
                    mod_crate,
                    mod_id,
                    &[],
                    None,
                    segs,
                    is_global,
                    0,
                    overlay,
                )
                .into_iter()
                .next()
        } else {
            None
        };
        let info = resolved.and_then(|g| self.resolver.def_info(g, overlay));
        if let Some(ref ci) = info
            && (!mod_member_kind_allowed(ci.kind, strict_type_only, in_pattern)
                || is_rustc_builtin_non_fn_macro(ci.kind, local_name, &ci.signature, None))
        {
            return;
        }
        let kind_str = info.as_ref().map(|i| i.kind.as_str()).unwrap_or("struct");
        let is_fn_macro = !in_use
            && !followed_by_bang
            && info
                .as_ref()
                .is_some_and(|ci| matches!(ci.kind, DefKind::MacroRules | DefKind::MacroDef));
        let dedup_key = if is_fn_macro {
            format!("{local_name}!")
        } else {
            local_name.to_owned()
        };
        if !seen.insert(dedup_key) {
            return;
        }
        let (label, label_detail, insert_snippet) = if let Some(ref ci) = info {
            if is_fn_macro {
                let (ml, ms) = format_fn_macro_completion(local_name, allow_snippet, None);
                (ml, None, ms)
            } else {
                let target_cid = resolved.map_or(mod_crate, |g| g.crate_id);
                let (ld, ins) = self.detail_and_snippet_for_crate(
                    target_cid,
                    kind_str,
                    local_name,
                    &ci.signature,
                    allow_snippet,
                    false,
                );
                (local_name.to_owned(), ld, ins)
            }
        } else {
            (local_name.to_owned(), None, None)
        };
        items.push(make_candidate(
            label,
            kind_str,
            label_detail,
            insert_snippet,
            0,
            resolved,
        ));
        if items.len() >= limit {
            *truncated = true;
        }
    }
}

/// Emit static associated `const` candidates (e.g. `NonZero*` / integer / float `MIN`, `MAX`, `BITS`).
fn emit_static_path_consts(
    table: &[(&str, &str)],
    prefix: &str,
    limit: usize,
    seen: &mut FxHashSet<String>,
    items: &mut Vec<CompletionCandidate>,
) {
    for &(cname, cdet) in table {
        if prefix_matches(cname, prefix) && seen.insert(cname.to_owned()) && items.len() < limit {
            items.push(make_candidate(
                cname.to_owned(),
                "const",
                Some(cdet.to_owned()),
                None,
                1,
                None,
            ));
        }
    }
}

/// Emit static associated `fn` candidates (e.g. integer/float `from_str_radix`, `from_le_bytes`).
fn emit_static_path_fns(
    table: &[(&str, &str, &str)],
    prefix: &str,
    allow_snippet: bool,
    limit: usize,
    seen: &mut FxHashSet<String>,
    items: &mut Vec<CompletionCandidate>,
) {
    for &(fname, fdet, fsnip) in table {
        if prefix_matches(fname, prefix) && seen.insert(fname.to_owned()) && items.len() < limit {
            items.push(make_candidate(
                fname.to_owned(),
                "fn",
                Some(fdet.to_owned()),
                allow_snippet.then(|| fsnip.to_owned()),
                1,
                None,
            ));
        }
    }
}
