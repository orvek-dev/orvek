//! Unqualified identifier, keyword, local, pattern, and flyimport completion.

use super::*;

/// Request bundle for [`NavEngine::complete_ident_prefix`].
#[derive(Clone, Copy)]
pub(super) struct IdentCompleteReq<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub src: &'a str,
    pub prefix_start: u32,
    pub byte_offset: u32,
    pub prefix: &'a str,
    pub in_use: bool,
    pub allow_snippet: bool,
    pub allow_auto_import: bool,
    pub allow_unstable: bool,
    pub overlay: Option<&'a DirtyOverlay>,
    pub limit: usize,
    pub cancel: Option<&'a AtomicBool>,
}

#[derive(Clone, Copy)]
struct IdentCompleteCtx<'a> {
    req: IdentCompleteReq<'a>,
    tree: &'a crate::syntax_tree::SyntaxTree,
    site_ctx: &'a CompletionSiteCtx,
    in_fn_body: bool,
    followed_by_bang: bool,
    followed_by_open_angle: bool,
    bound_ctx_early: TraitBoundContext,
    is_strict_bare_type_pos: bool,
    anchor_tok_ident: Option<u32>,
    anchor_ancs: &'a [u32],
    before_prefix_trimmed: &'a str,
    after_if_block: bool,
    after_let_eq_expr: bool,
}

struct IdentCompleteAcc {
    items: Vec<CompletionCandidate>,
    seen_defs: FxHashSet<GlobalDefId>,
    seen_names: FxHashSet<String>,
    is_incomplete: bool,
    inactive_cfg_names: FxHashSet<String>,
    active_local_names: ActiveLocalNamesMap,
    active_aliases: Vec<(String, GlobalDefId)>,
    visible_locals: FxHashSet<String>,
}

impl IdentCompleteAcc {
    fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            seen_defs: FxHashSet::default(),
            seen_names: FxHashSet::default(),
            is_incomplete: false,
            inactive_cfg_names: FxHashSet::default(),
            active_local_names: FxHashMap::default(),
            active_aliases: Vec::new(),
            visible_locals: FxHashSet::default(),
        }
    }
}

struct UseImportOut<'a> {
    active_local_names: &'a mut ActiveLocalNamesMap,
    seen_names: &'a mut FxHashSet<String>,
    seen_defs: &'a mut FxHashSet<GlobalDefId>,
    items: &'a mut Vec<CompletionCandidate>,
}

fn is_strict_bare_type_candidate(it: &CompletionCandidate) -> bool {
    matches!(
        it.kind.as_str(),
        "struct"
            | "enum"
            | "union"
            | "type"
            | "mod"
            | "module"
            | "crate"
            | "macro"
            | "macro_rules"
            | "snippet"
    ) || (it.kind == "keyword"
        && matches!(
            it.label.as_str(),
            "dyn"
                | "fn"
                | "for"
                | "impl"
                | "crate"
                | "self"
                | "super"
                | "Self"
                | "pub"
                | "pub(crate)"
                | "pub(super)"
                | "where"
        ))
}

impl NavEngine {
    /// Zero-I/O unqualified prefix completion:
    /// Tier 0: lexical locals -> Tier 1: current module / imports / dirty overlay ->
    /// Tier 2–4: zero-copy `world.sym_fst()` prefix stream (ZERO shard opens, ZERO disk reads!).
    pub(super) fn complete_ident_prefix(
        &self,
        req: IdentCompleteReq<'_>,
        attr_cache: &mut AttrCheckCache,
    ) -> CompletionResult {
        // Tier 0: Lexical locals in scope at `prefix_start` (single-fn `SyntaxTree`, 0 I/O).
        let tree = self.resolver.build_syntax_tree_for_offset(
            req.crate_id,
            req.file_id,
            req.src,
            req.prefix_start,
            req.overlay,
        );
        let site_ctx = analyze_site_context(
            &tree,
            req.src,
            req.prefix_start,
            req.byte_offset,
            req.in_use,
            false,
        );

        // Anti-leakage early exits for non-completable or modifier-only syntactic positions:
        if site_ctx.is_decl_name || site_ctx.is_use_as_rename {
            return CompletionResult::default();
        }
        if let Some(early) = self.try_complete_ident_early(req, &tree, &site_ctx) {
            return early;
        }

        let in_fn_body = tree.nodes.iter().any(|n| {
            n.kind == rsym_parser::SyntaxKind::FN
                && n.byte_start != u32::MAX
                && n.byte_start <= req.prefix_start
                && req.prefix_start <= n.byte_end
        });
        let mut followed_by_bang = req
            .src
            .as_bytes()
            .get(req.byte_offset as usize)
            .is_some_and(|&b| b == b'!');
        let followed_by_open_angle = req.src[req.byte_offset as usize..]
            .trim_start()
            .starts_with('<');
        let bound_ctx_early = if site_ctx.is_impl_trait_for {
            TraitBoundContext::Confirmed
        } else {
            classify_trait_bound_context(&tree, req.prefix_start)
        };
        let is_strict_bare_type_pos = site_ctx.is_strict_type_pos
            && bound_ctx_early == TraitBoundContext::None
            && !site_ctx.is_trait_bound
            && !site_ctx.is_impl_trait_for;

        let anchor_tok_ident = tree.find_token_at(req.prefix_start).or_else(|| {
            tree.tokens
                .iter()
                .enumerate()
                .rev()
                .find(|(_, t)| t.byte_end <= req.prefix_start)
                .map(|(i, _)| i as u32)
        });
        let anchor_ancs: Vec<u32> = anchor_tok_ident
            .map(|t| tree.ancestors(tree.tokens[t as usize].parent))
            .unwrap_or_default();
        // If cursor sits inside a macro invocation whose MBE template follows this argument with
        // `!` (e.g. `macro_rules! foo { ($i:ident) => { $i!() }; } foo!(ba$0)`), treat it as
        // `followed_by_bang = true` so macro completions omit the redundant `!` suffix.
        if !followed_by_bang
            && let Some(&mc_nid) = anchor_ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == rsym_parser::SyntaxKind::MACRO_CALL)
            && let Some(tt_nid) = tree.find_child(mc_nid, rsym_parser::SyntaxKind::TOKEN_TREE)
        {
            let tt_node = &tree.nodes[tt_nid as usize];
            let tt_s = tt_node.byte_start as usize;
            let tt_e = tt_node.byte_end as usize;
            let ps = req.prefix_start as usize;
            let bo = req.byte_offset as usize;
            if tt_s + 2 <= tt_e && tt_e <= req.src.len() && ps > tt_s && bo < tt_e {
                let mc_txt = tree.node_text(req.src, mc_nid);
                if let Some((mac_segs, _)) =
                    crate::engine::macro_unwrap::extract_leading_macro_call_path(mc_txt)
                    && let Some(mac_name) = mac_segs.last()
                {
                    let mut args_patched = String::with_capacity((tt_e - tt_s) + 16);
                    args_patched.push_str(&req.src[tt_s + 1..ps]);
                    args_patched.push_str("__rsym_cur__");
                    args_patched.push_str(&req.src[bo..tt_e - 1]);
                    for (mnid, mnode) in tree.nodes.iter().enumerate() {
                        if mnode.kind == rsym_parser::SyntaxKind::MACRO_RULES
                            && let Some(nn) =
                                tree.find_child(mnid as u32, rsym_parser::SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                            && strip_raw_ident(tree.tok_text(req.src, tid)) == mac_name.as_str()
                            && let Some(mdef) = rsym_mbe::MacroDef::parse(
                                mac_name.clone(),
                                tree.node_text(req.src, mnid as u32),
                                String::new(),
                                false,
                            )
                            && let Some(exp) = mdef.expand_str(&args_patched)
                            && (exp.contains("__rsym_cur__!") || exp.contains("__rsym_cur__ !"))
                        {
                            followed_by_bang = true;
                            break;
                        }
                    }
                }
            }
        }
        let before_prefix_trimmed = req.src[..req.prefix_start as usize].trim_end();
        let after_if_block = in_fn_body
            && before_prefix_trimmed.ends_with('}')
            && anchor_ancs.iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    rsym_parser::SyntaxKind::IF_EXPR
                        | rsym_parser::SyntaxKind::BLOCK_EXPR
                        | rsym_parser::SyntaxKind::STMT_LIST
                        | rsym_parser::SyntaxKind::LET_STMT
                        | rsym_parser::SyntaxKind::ARG_LIST
                        | rsym_parser::SyntaxKind::ARRAY_EXPR
                        | rsym_parser::SyntaxKind::MATCH_ARM
                )
            })
            && {
                let b = before_prefix_trimmed.as_bytes();
                let mut depth = 0i32;
                let mut open_pos = None;
                for idx in (0..b.len()).rev() {
                    if b[idx] == b'}' {
                        depth += 1;
                    } else if b[idx] == b'{' {
                        depth -= 1;
                        if depth == 0 {
                            open_pos = Some(idx);
                            break;
                        }
                    }
                }
                open_pos.is_some_and(|op| {
                    let pre = before_prefix_trimmed[..op].trim_end();
                    let stmt_pre = pre
                        .rsplit([';', '{', '(', '[', '='])
                        .next()
                        .unwrap_or(pre)
                        .trim_start_matches('>')
                        .trim_start();
                    stmt_pre.starts_with("if ") || stmt_pre.starts_with("if(")
                })
            };
        // Directly inside a `match` arm after `=> if cond {} $0` (skipping the closed
        // `if` body block whose `byte_end <= prefix_start`): only `else`, `else if`,
        // `mut`, `ref` are valid completions (no stray expressions!).
        if after_if_block && req.prefix.is_empty() {
            let directly_in_match_arm = anchor_ancs.iter().find_map(|&a| {
                let n = &tree.nodes[a as usize];
                match n.kind {
                    rsym_parser::SyntaxKind::MATCH_ARM => Some(true),
                    rsym_parser::SyntaxKind::BLOCK_EXPR | rsym_parser::SyntaxKind::STMT_LIST
                        if n.byte_end > req.prefix_start =>
                    {
                        Some(false)
                    }
                    _ => None,
                }
            }) == Some(true);
            if directly_in_match_arm {
                return CompletionResult {
                    items: vec![
                        kw_candidate("else", Some("else".to_owned()), 0),
                        kw_candidate("else if", Some("else if $0".to_owned()), 0),
                        kw_candidate("mut", Some("mut ".to_owned()), 1),
                        kw_candidate("ref", Some("ref ".to_owned()), 1),
                    ],
                    is_incomplete: false,
                };
            }
        }
        let after_let_eq_expr = in_fn_body && !after_if_block && {
            let line_tail = before_prefix_trimmed
                .rsplit([';', '{', '}'])
                .next()
                .unwrap_or(before_prefix_trimmed)
                .trim_start();
            line_tail.starts_with("let ")
                && line_tail.contains('=')
                && !line_tail.trim_end().ends_with('=')
                && !line_tail.contains(" else")
                && req.src.as_bytes()[..req.prefix_start as usize]
                    .last()
                    .is_some_and(u8::is_ascii_whitespace)
        };

        let ctx = IdentCompleteCtx {
            req,
            tree: &tree,
            site_ctx: &site_ctx,
            in_fn_body,
            followed_by_bang,
            followed_by_open_angle,
            bound_ctx_early,
            is_strict_bare_type_pos,
            anchor_tok_ident,
            anchor_ancs: &anchor_ancs,
            before_prefix_trimmed,
            after_if_block,
            after_let_eq_expr,
        };
        let mut acc = IdentCompleteAcc::with_capacity(req.limit.min(64));
        self.collect_ident_tier0_lexical_and_keywords(ctx, &mut acc);
        self.collect_ident_tier1_in_scope(ctx, attr_cache, &mut acc);
        self.collect_ident_tier2_fst(ctx, attr_cache, &mut acc);
        self.collect_ident_struct_snippets_and_term_search(ctx, &mut acc);
        self.finalize_ident_completion(ctx, attr_cache, acc)
    }

    fn try_complete_ident_early(
        &self,
        req: IdentCompleteReq<'_>,
        tree: &crate::syntax_tree::SyntaxTree,
        site_ctx: &CompletionSiteCtx,
    ) -> Option<CompletionResult> {
        let IdentCompleteReq {
            crate_id,
            file_id,
            from_mod,
            inline_path,
            src,
            prefix_start,
            byte_offset,
            prefix,
            in_use,
            overlay,
            limit,
            ..
        } = req;
        // `break '$0` / `continue '$0` labeled-loop/block completion (preserving `'r#break` raw labels!).
        if !in_use && prefix_start > 0 {
            let b = src.as_bytes();
            let mut q = prefix_start as usize;
            if q >= 2 && b[q - 1] == b'#' && b[q - 2] == b'r' {
                q -= 2;
            }
            if q > 0 && b[q - 1] == b'\'' {
                let quote_pos = q - 1;
                let before_q = src[..quote_pos].trim_end();
                let is_break_or_cont =
                    before_q.ends_with("break") || before_q.ends_with("continue");
                if is_break_or_cont {
                    use rsym_parser::SyntaxKind;
                    let anchor_tok = tree.find_token_at(quote_pos as u32).or_else(|| {
                        tree.tokens
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, t)| t.byte_end <= quote_pos as u32)
                            .map(|(i, _)| i as u32)
                    });
                    if let Some(tid) = anchor_tok {
                        let mut lbl_items = Vec::new();
                        let mut seen_lbl: FxHashSet<String> = FxHashSet::default();
                        for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
                            if matches!(
                                tree.nodes[anc as usize].kind,
                                SyntaxKind::BLOCK_EXPR
                                    | SyntaxKind::LOOP_EXPR
                                    | SyntaxKind::WHILE_EXPR
                                    | SyntaxKind::FOR_EXPR
                            ) && let Some(ln) = tree.find_child(anc, SyntaxKind::LABEL)
                            {
                                let ltxt =
                                    tree.node_text(src, ln).trim().trim_end_matches(':').trim();
                                if ltxt.starts_with('\'') && seen_lbl.insert(ltxt.to_owned()) {
                                    lbl_items.push(CompletionCandidate {
                                        label: ltxt.to_owned(),
                                        kind: "keyword".to_owned(),
                                        detail: None,
                                        label_detail: None,
                                        insert_snippet: None,
                                        sort_tier: 0,
                                        def_id: None,
                                        needs_import: false,
                                        text_edit: Some(CompletionTextEdit {
                                            byte_start: quote_pos as u32,
                                            byte_end: byte_offset,
                                            new_text: ltxt.to_owned(),
                                            is_snippet: false,
                                        }),
                                    });
                                }
                            }
                        }
                        if !lbl_items.is_empty() {
                            return Some(CompletionResult {
                                items: lbl_items,
                                is_incomplete: false,
                            });
                        }
                    }
                }
            }
        }
        match site_ctx.pattern_ctx {
            PatternCtx::RefMutBinding => return Some(CompletionResult::default()),
            PatternCtx::RefBinding => {
                let kw_items = vec![make_candidate(
                    "mut".to_owned(),
                    "keyword",
                    None,
                    None,
                    0,
                    None,
                )];
                return Some(CompletionResult {
                    items: kw_items,
                    is_incomplete: false,
                });
            }
            PatternCtx::RebindOrFieldPatName => {
                let kw_items = ["mut", "ref"]
                    .into_iter()
                    .map(|kw| make_candidate(kw.to_owned(), "keyword", None, None, 0, None))
                    .collect();
                return Some(CompletionResult {
                    items: kw_items,
                    is_incomplete: false,
                });
            }
            PatternCtx::None => {}
            PatternCtx::GeneralPattern => {
                if prefix == "_" {
                    return Some(CompletionResult::default());
                }
            }
        }

        // Root of `use` tree (`use $0;`, `pub use $0;`, `use {$0};`, `use f$0`):
        // ONLY modules, enums (which have variants to import), extern crate roots, and
        // `crate`/`self`/`super` keywords — NEVER plain structs/fns/locals or FST flyimports!
        if in_use {
            let mut items: Vec<CompletionCandidate> = Vec::with_capacity(limit.min(64));
            let mut seen_names: FxHashSet<String> = FxHashSet::default();
            let eff_mod = self
                .resolver
                .effective_shard_mod(crate_id, from_mod, inline_path);
            for kw in ["crate", "self", "super"] {
                if kw == "super" && eff_mod == MOD_ROOT && inline_path.is_empty() {
                    continue;
                }
                if in_scope_prefix_matches(kw, prefix) && seen_names.insert(kw.to_owned()) {
                    items.push(make_candidate(
                        kw.to_owned(),
                        "keyword",
                        None,
                        None,
                        1,
                        None,
                    ));
                }
            }
            // Extern crates from `world.crate_deps(crate_id)` (always matchable at `use` root).
            for dep in self.world.crate_deps(crate_id) {
                let ename = self.world.str_at(dep.extern_name_off);
                if !ename.is_empty() && seen_names.insert(ename.to_owned()) {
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
            // Same-module submodules & enums (overlay + shard).
            if let Some(ov) = overlay
                && let Some(of) = ov.get(crate_id, file_id)
                && self.resolver.is_overlay_file_active(of, overlay)
            {
                for d in &of.defs {
                    if !matches!(d.kind, DefKind::Module | DefKind::Enum)
                        || d.inline_mod_path != inline_path
                        || !self.resolver.is_overlay_def_cfg_active(of, d)
                    {
                        continue;
                    }
                    let name = strip_raw_ident(&d.name);
                    if !name.is_empty()
                        && in_scope_prefix_matches(name, prefix)
                        && seen_names.insert(name.to_owned())
                    {
                        items.push(make_candidate(
                            name.to_owned(),
                            d.kind.as_str(),
                            None,
                            None,
                            0,
                            Some(of.global_def_id(d.idx)),
                        ));
                    }
                }
            } else if let Some(shard_mod) =
                self.resolver
                    .exact_shard_mod(crate_id, from_mod, inline_path)
                && let Some(mt) = self.resolver.get_mod_tree(crate_id)
                && let Some(sh) = self.cache.get_shard(crate_id)
            {
                let view = sh.view();
                for (name, defs) in mt.mod_items_iter(shard_mod) {
                    if !in_scope_prefix_matches(name, prefix) {
                        continue;
                    }
                    if let Some(&ldef) = defs.first()
                        && let Some(rec) = view.defs().get(ldef as usize)
                    {
                        let dk = unpack_kind(rec.kind_flags);
                        let is_outline = (rec.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                        if overlay.is_some_and(|ov| {
                            ov.shadows_shard_def(crate_id, rec.file_id, dk, is_outline, name)
                        }) {
                            continue;
                        }
                        if matches!(dk, DefKind::Module | DefKind::Enum)
                            && seen_names.insert(name.to_owned())
                        {
                            items.push(CompletionCandidate {
                                label: name.to_owned(),
                                kind: dk.as_str().to_owned(),
                                detail: None,
                                label_detail: None,
                                insert_snippet: None,
                                sort_tier: 0,
                                def_id: Some(GlobalDefId {
                                    crate_id,
                                    local_def: ldef,
                                }),
                                needs_import: false,
                                text_edit: None,
                            });
                        }
                    }
                }
            }
            if prefix.len() >= 2 {
                items.retain(|it| prefix_matches(&it.label, prefix));
            }
            rsym_store::sort_unstable_by_cmp(&mut items, |a, b| {
                a.sort_tier
                    .cmp(&b.sort_tier)
                    .then_with(|| a.label.cmp(&b.label))
            });
            return Some(CompletionResult {
                items,
                is_incomplete: false,
            });
        }
        None
    }

    fn collect_ident_tier0_lexical_and_keywords(
        &self,
        ctx: IdentCompleteCtx<'_>,
        acc: &mut IdentCompleteAcc,
    ) {
        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            byte_offset,
            prefix,
            allow_snippet,
            overlay,
            ..
        } = ctx.req;
        let tree = ctx.tree;
        let site_ctx = ctx.site_ctx;
        let in_fn_body = ctx.in_fn_body;
        let is_strict_bare_type_pos = ctx.is_strict_bare_type_pos;
        let anchor_ancs = ctx.anchor_ancs;
        let before_prefix_trimmed = ctx.before_prefix_trimmed;
        let after_if_block = ctx.after_if_block;
        let after_let_eq_expr = ctx.after_let_eq_expr;
        let IdentCompleteAcc {
            items,
            seen_names,
            visible_locals,
            ..
        } = acc;
        // Standard LSP semantics (matching rust-analyzer `ide-completion`): return all valid
        // in-scope candidates regardless of prefix length so client-side fuzzy matching works;
        // prefix-matching candidates are strictly prioritized during sorting below.
        if site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_assoc_item_list_slot
            && !is_strict_bare_type_pos
        {
            // Collect LHS binding names of any enclosing unfinished `let <pat> = <init>` statement
            // so `let foo = create_foo(&$0);` and `let x = if foo {} $0` do NOT leak `foo`/`x`
            // into their own initializer expression!
            let mut enclosing_let_lhs: FxHashSet<String> = FxHashSet::default();
            for &anc in anchor_ancs {
                if tree.nodes[anc as usize].kind == rsym_parser::SyntaxKind::LET_STMT {
                    let ltxt = tree.node_text(src, anc);
                    let ls = tree.nodes[anc as usize].byte_start;
                    if let Some(eq_rel) = ltxt.find('=')
                        && ls.saturating_add(eq_rel as u32) < prefix_start
                    {
                        // Check if this `let` statement was already terminated by `;` before `prefix_start`,
                        // or if the cursor sits inside a new statement after `let x = if ... {} el$0` where
                        // `prefix == "el"` and the parser split it.
                        let between = &src[(ls as usize + eq_rel + 1).min(src.len())
                            ..(prefix_start as usize).min(src.len())];
                        if !between.contains(';') && prefix != "el" {
                            let pat_part = ltxt[..eq_rel]
                                .trim_start()
                                .strip_prefix("let")
                                .unwrap_or("")
                                .split(':')
                                .next()
                                .unwrap_or("")
                                .trim()
                                .trim_start_matches("mut ")
                                .trim();
                            if !pat_part.is_empty()
                                && pat_part
                                    .bytes()
                                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                            {
                                enclosing_let_lhs.insert(pat_part.to_owned());
                            }
                        }
                    }
                }
            }
            for local_name in collect_visible_locals_in_tree(tree, src, prefix_start)
                .into_iter()
                .chain(collect_enclosing_match_arm_bindings(
                    tree,
                    src,
                    prefix_start,
                ))
            {
                if enclosing_let_lhs.contains(&local_name) {
                    continue;
                }
                visible_locals.insert(local_name.clone());
                if seen_names.insert(local_name.clone()) {
                    items.push(make_candidate(local_name, "local", None, None, 0, None));
                }
            }
        }
        // Enclosing generic type parameters (`T`, `TypeParam`) and const parameters (`CONST_PARAM`)
        // from enclosing `fn`/`impl`/`struct`/`enum`/`union`/`trait` headers.
        if !site_ctx.is_assoc_item_list_slot && site_ctx.pattern_ctx == PatternCtx::None {
            use rsym_parser::SyntaxKind;
            for &anc in anchor_ancs {
                let ak = tree.nodes[anc as usize].kind;
                if matches!(
                    ak,
                    SyntaxKind::FN
                        | SyntaxKind::IMPL
                        | SyntaxKind::STRUCT
                        | SyntaxKind::ENUM
                        | SyntaxKind::UNION
                        | SyntaxKind::TRAIT
                ) && let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST)
                {
                    for gp in tree.child_nodes(gpl) {
                        let gpk = tree.nodes[gp as usize].kind;
                        let kind_opt = match gpk {
                            SyntaxKind::TYPE_PARAM => Some("type"),
                            SyntaxKind::CONST_PARAM if !is_strict_bare_type_pos => Some("const"),
                            _ => None,
                        };
                        if let Some(kstr) = kind_opt
                            && let Some(nn) = tree.find_child(gp, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                        {
                            let gname = strip_raw_ident(tree.tok_text(src, tid));
                            if !gname.is_empty() && seen_names.insert(gname.to_owned()) {
                                items.push(make_candidate(
                                    gname.to_owned(),
                                    kstr,
                                    None,
                                    None,
                                    0,
                                    None,
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Function-local nested `fn local_func()` items inside enclosing `BLOCK_EXPR`s.
        if in_fn_body
            && site_ctx.pattern_ctx == PatternCtx::None
            && !is_strict_bare_type_pos
            && !site_ctx.is_assoc_item_list_slot
        {
            use rsym_parser::SyntaxKind;
            for &anc in anchor_ancs {
                let ak = tree.nodes[anc as usize].kind;
                if matches!(ak, SyntaxKind::BLOCK_EXPR | SyntaxKind::STMT_LIST) {
                    let iter_nodes: Vec<u32> = if ak == SyntaxKind::BLOCK_EXPR {
                        tree.find_child(anc, SyntaxKind::STMT_LIST)
                            .map(|sl| tree.child_nodes(sl).collect())
                            .unwrap_or_default()
                    } else {
                        tree.child_nodes(anc).collect()
                    };
                    for ch in iter_nodes {
                        if tree.nodes[ch as usize].kind == SyntaxKind::FN
                            && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                        {
                            let fname = strip_raw_ident(tree.tok_text(src, tid));
                            if !fname.is_empty() && seen_names.insert(fname.to_owned()) {
                                let ftxt = tree.node_text(src, ch);
                                let sig = ftxt.split('{').next().unwrap_or(ftxt).trim();
                                let (ld, ins) = completion_detail_and_snippet(
                                    "fn",
                                    fname,
                                    sig,
                                    allow_snippet,
                                    false,
                                );
                                items.push(make_candidate(
                                    fname.to_owned(),
                                    "fn",
                                    ld,
                                    ins,
                                    0,
                                    None,
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Bare `self.field` / `self.method()` (and `this.field` / `this.method()` inside a
        // `|this|` closure) when inside an `impl` method with a `self` receiver.
        if in_fn_body
            && site_ctx.pattern_ctx == PatternCtx::None
            && !is_strict_bare_type_pos
            && !site_ctx.is_trait_bound
            && !site_ctx.is_assoc_item_list_slot
            && visible_locals.contains("self")
        {
            use rsym_parser::SyntaxKind;
            // Check if directly inside a closure whose sole param is named `this`.
            let mut bare_recv = "self";
            for &anc in anchor_ancs {
                if tree.nodes[anc as usize].kind == SyntaxKind::CLOSURE_EXPR {
                    if let Some(pl) = tree.find_child(anc, SyntaxKind::PARAM_LIST) {
                        let ptxt = tree.node_text(src, pl).trim().trim_matches('|').trim();
                        if ptxt == "this" || ptxt.starts_with("this:") {
                            bare_recv = "this";
                        }
                    }
                    break;
                }
                if tree.nodes[anc as usize].kind == SyntaxKind::FN {
                    break;
                }
            }
            for &anc in anchor_ancs {
                if tree.nodes[anc as usize].kind == SyntaxKind::IMPL {
                    let itxt = tree.node_text(src, anc);
                    let hdr_end = itxt.find('{').unwrap_or(itxt.len());
                    if let Some(ref sty) = crate::sig::parse_full_impl(&itxt[..hdr_end]).self_ty
                        && let Some(sgid) = self
                            .resolver
                            .resolve_type_expr_with_overlay(
                                crate_id,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                sty,
                                0,
                                overlay,
                            )
                            .into_iter()
                            .next()
                    {
                        let ug = self
                            .resolver
                            .unwrap_type_alias_with_overlay(sgid, 0, overlay);
                        if let Some(sinfo) = self.resolver.def_info(ug, overlay) {
                            // Struct/union named fields & tuple fields (`self.0`).
                            let mut had_fields = false;
                            for ch in self.resolver.direct_children_fast(ug, overlay) {
                                if let Some(fi) = self.resolver.def_info(ch, overlay)
                                    && fi.kind == DefKind::Field
                                    && !fi.name.is_empty()
                                {
                                    had_fields = true;
                                    let lbl = format!("{bare_recv}.{}", fi.name);
                                    if seen_names.insert(lbl.clone()) {
                                        items.push(make_candidate(
                                            lbl,
                                            "field",
                                            None,
                                            None,
                                            0,
                                            Some(ch),
                                        ));
                                    }
                                }
                            }
                            if !had_fields
                                && sinfo.kind == DefKind::Struct
                                && let Some(lp) = sinfo.signature.find('(')
                                && let Some(rp) = sinfo.signature.rfind(')')
                                && rp > lp + 1
                            {
                                let inner = sinfo.signature[lp + 1..rp].trim();
                                let parts = split_top_level_commas(inner);
                                for idx in 0..parts.len() {
                                    let lbl = format!("{bare_recv}.{idx}");
                                    if seen_names.insert(lbl.clone()) {
                                        items.push(make_candidate(
                                            lbl, "field", None, None, 0, None,
                                        ));
                                    }
                                }
                            }
                            // Inherent methods on `ug` (from enclosing `impl` AST + overlay/shard).
                            if let Some(ail) = tree.find_child(anc, SyntaxKind::ASSOC_ITEM_LIST) {
                                for ch in tree.child_nodes(ail) {
                                    if tree.nodes[ch as usize].kind == SyntaxKind::FN
                                        && let Some(pl) =
                                            tree.find_child(ch, SyntaxKind::PARAM_LIST)
                                        && tree.node_text(src, pl).contains("self")
                                        && let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                        && let Some(tid) = tree.first_ident_tok(nn)
                                    {
                                        let mname = strip_raw_ident(tree.tok_text(src, tid));
                                        let lbl = format!("{bare_recv}.{mname}");
                                        if !mname.is_empty() && seen_names.insert(lbl.clone()) {
                                            let mtxt = tree.node_text(src, ch);
                                            let msig =
                                                mtxt.split('{').next().unwrap_or(mtxt).trim();
                                            let (ld, ins) = completion_detail_and_snippet(
                                                "method",
                                                &lbl,
                                                msig,
                                                allow_snippet,
                                                true,
                                            );
                                            items.push(make_candidate(
                                                lbl, "method", ld, ins, 0, None,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }

        // Functional update directly after `..` inside a struct literal (`Foo { thing, ..$0 }`):
        // emit `..Default::default()` replacing `..` when `Foo: Default`.
        if site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_strict_type_pos
            && prefix_start >= 2
        {
            let b = src.as_bytes();
            let mut dp = prefix_start as usize;
            while dp > 0 && b[dp - 1].is_ascii_whitespace() {
                dp -= 1;
            }
            if dp >= 2
                && b[dp - 1] == b'.'
                && b[dp - 2] == b'.'
                && let Some(rctx) = detect_record_field_context(src, dp - 2)
                && !rctx.is_pattern
            {
                let rsegs: Vec<&str> = rctx.path.iter().map(String::as_str).collect();
                for gid in self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &rsegs,
                    rctx.is_global,
                    0,
                    overlay,
                ) {
                    let u = self
                        .resolver
                        .unwrap_type_alias_with_overlay(gid, 0, overlay);
                    if self.type_implements_default(u, overlay) {
                        if seen_names.insert("..Default::default()".to_owned()) {
                            items.push(CompletionCandidate {
                                label: "..Default::default()".to_owned(),
                                kind: "field".to_owned(),
                                detail: Some("..Default::default()".to_owned()),
                                label_detail: None,
                                insert_snippet: None,
                                sort_tier: 0,
                                def_id: None,
                                needs_import: false,
                                text_edit: Some(CompletionTextEdit {
                                    byte_start: (dp - 2) as u32,
                                    byte_end: byte_offset,
                                    new_text: "..Default::default()".to_owned(),
                                    is_snippet: false,
                                }),
                            });
                        }
                        if let Some(sinfo) = self.resolver.def_info(u, overlay) {
                            let sname = strip_raw_ident(&sinfo.name);
                            let expr_lbl = format!("{sname}::default()");
                            if !sname.is_empty() && seen_names.insert(expr_lbl.clone()) {
                                items.push(make_candidate_parts(
                                    expr_lbl.clone(),
                                    "snippet",
                                    Some(expr_lbl),
                                    None,
                                    None,
                                    0,
                                    None,
                                ));
                            }
                        }
                        break;
                    }
                }
            }
        }

        // Pattern position helper keywords:
        // - `let $0`: emit `mut ` and `ref ` with trailing space.
        // - `impl Ty { fn foo($0) }`: emit `&self`, `&mut self`, `self`, `mut self`, `Self`, `&mut`, `mut`.
        if site_ctx.pattern_ctx == PatternCtx::GeneralPattern {
            use rsym_parser::SyntaxKind;
            let anchor_tok = tree.find_token_at(prefix_start).or_else(|| {
                tree.tokens
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, t)| t.byte_end <= prefix_start)
                    .map(|(i, _)| i as u32)
            });
            let ancs = anchor_tok
                .map(|t| tree.ancestors(tree.tokens[t as usize].parent))
                .unwrap_or_default();
            let in_let_pat = ancs.iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::LET_STMT | SyntaxKind::LET_EXPR
                )
            });
            if in_let_pat {
                for kw in ["mut", "ref"] {
                    if seen_names.insert(kw.to_owned()) {
                        items.push(make_candidate(
                            kw.to_owned(),
                            "keyword",
                            None,
                            Some(format!("{kw} $0")),
                            0,
                            None,
                        ));
                    }
                }
                // Suggest snake_case variable name from initializer (`let $0 = S1;` / `let $0 = &S1;`).
                if let Some(&let_anc) = ancs.iter().find(|&&a| {
                    matches!(
                        tree.nodes[a as usize].kind,
                        SyntaxKind::LET_STMT | SyntaxKind::LET_EXPR
                    )
                }) {
                    let ltxt = tree.node_text(src, let_anc);
                    if let Some((_, rhs)) = ltxt.split_once('=') {
                        let rhs_head = rhs
                            .trim()
                            .trim_end_matches(';')
                            .trim()
                            .trim_start_matches('&')
                            .trim()
                            .trim_start_matches("mut ")
                            .trim()
                            .split(['(', '{', ';', ' ', '\n'])
                            .next()
                            .unwrap_or("");
                        if let Some(sugg) = suggest_snake_case_pat_name(rhs_head)
                            && seen_names.insert(sugg.clone())
                        {
                            items.push(make_candidate(sugg, "local", None, None, 0, None));
                        }
                    }
                }
            }
            // Suggest snake_case parameter name from type annotation (`fn foo(s$0: S1)` / `fn foo(a$0: Tuple)`).
            if let Some(&param_anc) = ancs
                .iter()
                .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PARAM)
            {
                let ptxt = tree.node_text(src, param_anc);
                if let Some((_, ty_rhs)) = ptxt.split_once(':')
                    && let Some(sugg) = suggest_snake_case_pat_name(ty_rhs)
                    && seen_names.insert(sugg.clone())
                {
                    items.push(make_candidate(sugg, "local", None, None, 0, None));
                }
            }
            let in_method_param_list = ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::PARAM_LIST)
                && ancs
                    .iter()
                    .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::IMPL);
            if in_method_param_list {
                let mut bp = prefix_start as usize;
                let bytes = src.as_bytes();
                while bp > 0 && bytes[bp - 1].is_ascii_whitespace() {
                    bp -= 1;
                }
                if bp > 0 && bytes[bp - 1] == b'(' {
                    for kw in [
                        "&self",
                        "&mut self",
                        "self",
                        "mut self",
                        "&mut",
                        "mut",
                        "Self",
                    ] {
                        if seen_names.insert(kw.to_owned()) {
                            items.push(make_candidate(
                                kw.to_owned(),
                                "keyword",
                                None,
                                None,
                                0,
                                None,
                            ));
                        }
                    }
                }
            }
        }

        // Tier 0b: Static context-aware Rust keyword candidates (zero index, zero heap).
        // Also emit context-aware `FN_KEYWORDS` on empty prefix in normal expression slots
        // (enabling `return`, `break`, `let` edits while keeping kind=14 Keyword anti-leakage clean).
        let emit_fn_kw_empty = in_fn_body
            && site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_assoc_item_list_slot
            && !site_ctx.is_trait_bound
            && !site_ctx.is_decl_name;
        if !prefix.is_empty() || !in_fn_body || emit_fn_kw_empty || site_ctx.is_strict_type_pos {
            const FN_KEYWORDS: &[&str] = &[
                "let", "mut", "match", "return", "if", "else", "for", "while", "loop", "break",
                "continue", "in", "as", "ref", "move", "async", "unsafe", "true", "false", "self",
                "crate", "super", "fn", "struct", "enum", "use", "const", "type", "dyn", "impl",
            ];
            const ITEM_KEYWORDS: &[&str] = &[
                "pub",
                "pub(crate)",
                "pub(super)",
                "fn",
                "struct",
                "enum",
                "trait",
                "impl",
                "use",
                "mod",
                "const",
                "static",
                "type",
                "union",
                "unsafe",
                "async",
                "extern",
                "where",
                "crate",
                "super",
                "self",
                "dyn",
                "for",
            ];
            // Inspect enclosing `FN` / `LOOP_EXPR` / `BLOCK_EXPR` once for `return`/`break`/`let` snippets.
            let (
                fn_returns_value,
                in_block_stmt,
                in_loop,
                loop_expects_value,
                let_in_cond,
                in_stmt_slot_for_snippets,
            ) = if in_fn_body {
                use rsym_parser::SyntaxKind;
                let mut fn_val = false;
                let mut loop_node: Option<u32> = None;
                let mut in_call_arg_list = false;
                let mut in_macro_tt_arg = false;
                for &a in anchor_ancs {
                    let k = tree.nodes[a as usize].kind;
                    if k == SyntaxKind::ARG_LIST {
                        in_call_arg_list = true;
                    } else if k == SyntaxKind::TOKEN_TREE {
                        in_macro_tt_arg = true;
                    }
                    if k == SyntaxKind::FN {
                        let fn_txt = tree.node_text(src, a);
                        let hdr = fn_txt.split('{').next().unwrap_or("");
                        if let Some((_, rt)) = hdr.split_once("->") {
                            let rt_clean = rt.trim();
                            if !rt_clean.is_empty() && rt_clean != "()" {
                                fn_val = true;
                            }
                        }
                        break;
                    }
                    if loop_node.is_none()
                        && matches!(
                            k,
                            SyntaxKind::LOOP_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::FOR_EXPR
                        )
                    {
                        loop_node = Some(a);
                    }
                }
                // Directly inside a `{ ... }` block vs non-block expression (`=> $0`).
                let before_p = before_prefix_trimmed;
                let in_blk =
                    before_p.ends_with('{') || before_p.ends_with(';') || before_p.ends_with('}');
                let in_if_or_chain = before_p.ends_with("if")
                    || before_p.ends_with("while")
                    || before_p.ends_with("&&");
                let loop_val = if let Some(ln) = loop_node {
                    let ltxt = tree.node_text(src, ln);
                    let is_plain_loop = tree.nodes[ln as usize].kind == SyntaxKind::LOOP_EXPR;
                    let has_bare_break = ltxt.contains("break;");
                    is_plain_loop && !has_bare_break && fn_val
                } else {
                    false
                };
                // Statement position for `macro_rules`, `pd`, `ppd` snippets:
                // block start / after `;` / after `}` / after `let ... = ...` (NOT inside call args,
                // NOT `match $0 {}`, NOT unary `&l$0`, NOT same-line prefix of `*b"01"`).
                let after_same_line = src[byte_offset as usize..]
                    .split('\n')
                    .next()
                    .unwrap_or("")
                    .trim_start();
                let same_line_unary_rhs =
                    after_same_line.starts_with('*') || after_same_line.starts_with('&');
                let stmt_snip_ok = !in_call_arg_list
                    && !same_line_unary_rhs
                    && (in_blk
                        || after_let_eq_expr
                        || after_if_block
                        || (in_macro_tt_arg && !prefix.is_empty()));
                (
                    fn_val,
                    in_blk,
                    loop_node.is_some(),
                    loop_val,
                    in_if_or_chain,
                    stmt_snip_ok,
                )
            } else {
                (false, false, false, false, false, false)
            };

            let kws = if in_fn_body {
                FN_KEYWORDS
            } else {
                ITEM_KEYWORDS
            };
            for &kw in kws {
                if seen_names.insert(kw.to_owned()) {
                    let mut kw_text_edit: Option<CompletionTextEdit> = None;
                    let kw_snip = if in_fn_body {
                        match kw {
                            "return" => Some(match (fn_returns_value, in_block_stmt) {
                                (false, true) => "return;".to_owned(),
                                (false, false) => "return".to_owned(),
                                (true, true) => "return $0;".to_owned(),
                                (true, false) => "return $0".to_owned(),
                            }),
                            "break" if in_loop => Some(match (loop_expects_value, in_block_stmt) {
                                (false, true) => "break;".to_owned(),
                                (false, false) => "break".to_owned(),
                                (true, true) => "break $0;".to_owned(),
                                (true, false) => "break $0".to_owned(),
                            }),
                            "let" if let_in_cond => {
                                kw_text_edit = Some(CompletionTextEdit {
                                    byte_start: prefix_start,
                                    byte_end: byte_offset,
                                    new_text: "let $1 = $0".to_owned(),
                                    is_snippet: true,
                                });
                                None
                            }
                            "let" if in_block_stmt => Some("let $1 = $0;".to_owned()),
                            "else" if after_let_eq_expr => {
                                if src[byte_offset as usize..].trim_start().starts_with(';') {
                                    Some("else {\n    $0\n}".to_owned())
                                } else {
                                    Some("else {\n    $0\n};".to_owned())
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    items.push(CompletionCandidate {
                        label: kw.to_owned(),
                        kind: "keyword".to_owned(),
                        detail: None,
                        label_detail: None,
                        insert_snippet: kw_snip,
                        sort_tier: 0,
                        def_id: None,
                        needs_import: false,
                        text_edit: kw_text_edit,
                    });
                }
            }
            if in_stmt_slot_for_snippets
                && site_ctx.pattern_ctx == PatternCtx::None
                && !is_strict_bare_type_pos
                && !site_ctx.is_trait_bound
                && !site_ctx.is_assoc_item_list_slot
            {
                for (sname, ssnip) in [
                    (
                        "macro_rules",
                        "macro_rules! $1 {\n    ($2) => {\n        $0\n    };\n}",
                    ),
                    ("pd", "eprintln!(\"$0 = {:?}\", $0);"),
                    ("ppd", "eprintln!(\"$0 = {:#?}\", $0);"),
                ] {
                    if seen_names.insert(sname.to_owned()) {
                        items.push(make_candidate(
                            sname.to_owned(),
                            "snippet",
                            None,
                            Some(ssnip.to_owned()),
                            1,
                            None,
                        ));
                    }
                }
            }
            let has_enclosing_self_type = enclosing_item.is_some()
                || anchor_ancs.iter().any(|&a| {
                    matches!(
                        tree.nodes[a as usize].kind,
                        rsym_parser::SyntaxKind::IMPL
                            | rsym_parser::SyntaxKind::TRAIT
                            | rsym_parser::SyntaxKind::STRUCT
                            | rsym_parser::SyntaxKind::ENUM
                            | rsym_parser::SyntaxKind::UNION
                    )
                });
            if has_enclosing_self_type && seen_names.insert("Self".to_owned()) {
                items.push(make_candidate(
                    "Self".to_owned(),
                    "keyword",
                    None,
                    None,
                    0,
                    None,
                ));
            }
        }
    }

    fn collect_ident_tier1_in_scope(
        &self,
        ctx: IdentCompleteCtx<'_>,
        attr_cache: &mut AttrCheckCache,
        acc: &mut IdentCompleteAcc,
    ) {
        let IdentCompleteReq {
            crate_id,
            file_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix,
            allow_snippet,
            allow_auto_import,
            overlay,
            ..
        } = ctx.req;
        let tree = ctx.tree;
        let site_ctx = ctx.site_ctx;
        let in_fn_body = ctx.in_fn_body;
        let followed_by_bang = ctx.followed_by_bang;
        let anchor_tok_ident = ctx.anchor_tok_ident;
        let IdentCompleteAcc {
            items,
            seen_defs,
            seen_names,
            inactive_cfg_names,
            active_local_names,
            active_aliases,
            ..
        } = acc;

        // Extern crate roots (`std`, `core`, `dep`, ...) in Rust 2018+ extern prelude.
        if !site_ctx.is_assoc_item_list_slot {
            for dep in self.world.crate_deps(crate_id) {
                let ename = self.world.str_at(dep.extern_name_off);
                if !ename.is_empty() && seen_names.insert(ename.to_owned()) {
                    items.push(CompletionCandidate {
                        label: ename.to_owned(),
                        kind: "mod".to_owned(),
                        detail: None,
                        label_detail: None,
                        insert_snippet: None,
                        sort_tier: 1,
                        def_id: Some(GlobalDefId {
                            crate_id: dep.to_crate,
                            local_def: MOD_ROOT,
                        }),
                        needs_import: false,
                        text_edit: None,
                    });
                }
            }
            // Standard Rust prelude items (`Result`, `Option`, `Ok`, `Err`, `Default`, `Fn`,
            // `FnMut`, `FnOnce`, etc.) on 0/1-char prefixes when an external Rust sysroot is
            // attached and prelude is active (for `prefix.len() >= 2`, FST resolves real `def_id`s
            // with edition-accurate `needs_import`!).
            if prefix.len() <= 1
                && self.has_external_sysroot(crate_id, src)
                && !self
                    .resolver
                    .is_no_implicit_prelude(crate_id, from_mod, inline_path, overlay)
            {
                const STD_PRELUDE_ITEMS: &[(&str, &str)] = &[
                    ("core", "mod"),
                    ("panic", "mod"),
                    ("Option", "enum"),
                    ("Some", "variant"),
                    ("None", "variant"),
                    ("Result", "enum"),
                    ("Ok", "variant"),
                    ("Err", "variant"),
                    ("Default", "trait"),
                    ("Clone", "trait"),
                    ("Copy", "trait"),
                    ("Fn", "trait"),
                    ("FnMut", "trait"),
                    ("FnOnce", "trait"),
                    ("Iterator", "trait"),
                    ("IntoIterator", "trait"),
                    ("FromIterator", "trait"),
                    ("From", "trait"),
                    ("Into", "trait"),
                    ("TryFrom", "trait"),
                    ("TryInto", "trait"),
                    ("Drop", "trait"),
                    ("Send", "trait"),
                    ("Sync", "trait"),
                    ("Sized", "trait"),
                    ("Unpin", "trait"),
                    ("const_format_args", "macro"),
                    ("format_args", "macro"),
                    ("format_args_nl", "macro"),
                    ("panic", "macro"),
                    ("print", "macro"),
                    ("println", "macro"),
                    ("eprint", "macro"),
                    ("eprintln", "macro"),
                    ("assert", "macro"),
                    ("assert_eq", "macro"),
                    ("assert_ne", "macro"),
                    ("todo", "macro"),
                    ("unimplemented", "macro"),
                    ("unreachable", "macro"),
                    ("matches", "macro"),
                    ("write", "macro"),
                    ("writeln", "macro"),
                    ("cfg", "macro"),
                    ("dbg", "macro"),
                    ("vec", "macro"),
                ];
                for &(pname, pkind) in STD_PRELUDE_ITEMS {
                    let (lbl, ins) = if pkind == "macro" {
                        if followed_by_bang {
                            (pname.to_owned(), None)
                        } else {
                            format_fn_macro_completion(pname, allow_snippet, None)
                        }
                    } else {
                        (pname.to_owned(), None)
                    };
                    if seen_names.insert(lbl.clone()) {
                        items.push(make_candidate_parts(
                            lbl,
                            pkind,
                            Some("core".to_owned()),
                            None,
                            ins,
                            1,
                            None,
                        ));
                    }
                }
            }
        }

        // Expand function-local `use submod::*;` and `use Enum::*;` glob imports inside the current `FN` block
        // (e.g. `fn baz() { use _69latrick::*; create_foo(&$0); }`, `fn foo() { use Baz::*; match baz { $0 } }`).
        if in_fn_body && let Some(tok_id) = anchor_tok_ident {
            use rsym_parser::SyntaxKind;
            for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
                if !matches!(
                    tree.nodes[anc as usize].kind,
                    SyntaxKind::BLOCK_EXPR | SyntaxKind::STMT_LIST
                ) {
                    continue;
                }
                for ch in tree.child_nodes(anc) {
                    let use_nodes: Vec<u32> = if tree.nodes[ch as usize].kind == SyntaxKind::USE {
                        vec![ch]
                    } else if tree.nodes[ch as usize].kind == SyntaxKind::STMT_LIST {
                        tree.child_nodes(ch)
                            .filter(|&sc| tree.nodes[sc as usize].kind == SyntaxKind::USE)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    for un in use_nodes {
                        let utxt = tree.node_text(src, un);
                        if let Some(after_u) = utxt.find("use").map(|i| utxt[i + 3..].trim())
                            && let Some(glob_path) =
                                after_u.trim_end_matches(';').trim().strip_suffix("::*")
                        {
                            let is_g = glob_path.starts_with("::");
                            let (gsegs, _) = split_rust_path_refs(glob_path);
                            for mgid in self.resolver.resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &gsegs,
                                is_g,
                                0,
                                overlay,
                            ) {
                                if self
                                    .resolver
                                    .def_info(mgid, overlay)
                                    .is_some_and(|i| i.kind == DefKind::Enum)
                                {
                                    self.push_enum_glob_variants(
                                        mgid, overlay, seen_defs, seen_names, items,
                                    );
                                    continue;
                                }
                                if mgid.crate_id == crate_id
                                    && let Some(mt) = self.resolver.get_mod_tree(mgid.crate_id)
                                {
                                    for (name, defs) in mt.mod_items_iter(mgid.local_def) {
                                        if let Some(&ldef) = defs.first() {
                                            let child_gid = GlobalDefId {
                                                crate_id: mgid.crate_id,
                                                local_def: ldef,
                                            };
                                            if let Some(ci) =
                                                self.resolver.def_info(child_gid, overlay)
                                                && ci.vis == Visibility::Pub
                                                && !is_rustc_builtin_non_fn_macro(
                                                    ci.kind,
                                                    name,
                                                    &ci.signature,
                                                    None,
                                                )
                                                && seen_defs.insert(child_gid)
                                                && seen_names.insert(name.to_owned())
                                            {
                                                let (lbl, ins) = if !followed_by_bang
                                                    && matches!(
                                                        ci.kind,
                                                        DefKind::MacroRules | DefKind::MacroDef
                                                    ) {
                                                    format_fn_macro_completion(
                                                        name,
                                                        allow_snippet,
                                                        None,
                                                    )
                                                } else {
                                                    (name.to_owned(), None)
                                                };
                                                items.push(make_candidate_parts(
                                                    lbl,
                                                    ci.kind.as_str(),
                                                    Some(
                                                        self.world.crate_name(crate_id).to_owned(),
                                                    ),
                                                    None,
                                                    ins,
                                                    1,
                                                    Some(child_gid),
                                                ));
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

        // Tier 1: Current module items, dirty overlay defs & live imports, and unshadowed shard imports.
        let mut covered_by_overlay = false;
        if let Some(ov) = overlay
            && let Some(of) = ov.get(crate_id, file_id)
            && self.resolver.is_overlay_file_active(of, overlay)
        {
            covered_by_overlay = true;
            for d in &of.defs {
                if d.parent_overlay.is_some_and(|p| {
                    of.defs
                        .get(p as usize)
                        .is_none_or(|pd| pd.kind != DefKind::Module)
                }) || d.kind == DefKind::Impl
                    || d.inline_mod_path != inline_path
                {
                    continue;
                }
                let name = strip_raw_ident(&d.name);
                if name.is_empty() {
                    continue;
                }
                if !self.resolver.is_overlay_def_cfg_active(of, d) {
                    if allow_auto_import && prefix_matches(name, prefix) {
                        inactive_cfg_names.insert(name.to_owned());
                    }
                    continue;
                }
                let gid = of.global_def_id(d.idx);
                let before_win = Some(window_before_byte(&of.src, d.name_start as usize, 160));
                if is_rustc_builtin_non_fn_macro(d.kind, name, &d.signature, before_win) {
                    continue;
                }
                if allow_auto_import && prefix_matches(name, prefix) {
                    active_local_names
                        .entry(name.to_owned())
                        .or_default()
                        .push((Some(gid), Some(d.kind)));
                }
                if seen_defs.insert(gid) && seen_names.insert(name.to_owned()) {
                    let (label, label_detail, insert_snippet) = self.format_in_scope_ident_item(
                        ctx,
                        crate_id,
                        d.kind,
                        name,
                        &d.signature,
                        before_win,
                    );
                    items.push(CompletionCandidate {
                        label,
                        kind: d.kind.as_str().to_owned(),
                        detail: Some(self.world.crate_name(crate_id).to_owned()),
                        label_detail,
                        insert_snippet,
                        sort_tier: 1,
                        def_id: Some(gid),
                        needs_import: false,
                        text_edit: None,
                    });
                }
            }
            for (imp_idx, (imp_inline, imp)) in of.imports.iter().enumerate() {
                if imp_inline.as_slice() != inline_path {
                    continue;
                }
                if imp.is_glob {
                    if !self.resolver.is_overlay_import_cfg_active(of, imp_idx) {
                        continue;
                    }
                    let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    for target_gid in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        imp_inline,
                        None,
                        &segs,
                        imp.is_global,
                        0,
                        overlay,
                    ) {
                        if self
                            .resolver
                            .def_info(target_gid, overlay)
                            .is_some_and(|i| i.kind == DefKind::Enum)
                        {
                            self.push_enum_glob_variants(
                                target_gid, overlay, seen_defs, seen_names, items,
                            );
                        } else if target_gid.crate_id == crate_id
                            && is_overlay_def(target_gid.local_def)
                            && let Some((tof, todef)) = ov.get_def(target_gid)
                            && todef.kind == DefKind::Module
                            && !todef.is_outline_mod
                        {
                            let mut sub_path = todef.inline_mod_path.clone();
                            sub_path.push(todef.name.clone());
                            for td in &tof.defs {
                                if matches!(
                                    td.kind,
                                    DefKind::Impl | DefKind::Field | DefKind::Variant
                                ) || td.inline_mod_path != sub_path
                                    || td.vis != Visibility::Pub
                                    || !self.resolver.is_overlay_def_cfg_active(tof, td)
                                {
                                    continue;
                                }
                                let tname = strip_raw_ident(&td.name);
                                let tgid = tof.global_def_id(td.idx);
                                if !tname.is_empty()
                                    && seen_defs.insert(tgid)
                                    && seen_names.insert(tname.to_owned())
                                {
                                    items.push(make_candidate_parts(
                                        tname.to_owned(),
                                        td.kind.as_str(),
                                        Some(self.world.crate_name(crate_id).to_owned()),
                                        None,
                                        None,
                                        1,
                                        Some(tgid),
                                    ));
                                }
                            }
                        }
                    }
                    continue;
                }
                let Some(local_name) = imp.local_name() else {
                    continue;
                };
                if !self.resolver.is_overlay_import_cfg_active(of, imp_idx) {
                    if allow_auto_import && !imp.is_glob && prefix_matches(local_name, prefix) {
                        inactive_cfg_names.insert(local_name.to_owned());
                    }
                    continue;
                }
                if allow_auto_import
                    && !imp.is_glob
                    && !imp.alias.is_empty()
                    && imp.alias != "_"
                    && !imp.path.is_empty()
                {
                    let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    for rg in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        imp_inline,
                        None,
                        &segs,
                        imp.is_global,
                        0,
                        overlay,
                    ) {
                        active_aliases.push((imp.alias.clone(), rg));
                    }
                }
                let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                self.emit_use_import_candidate(
                    ctx,
                    (from_mod, imp_inline),
                    (&segs, imp.is_global, &imp.alias, local_name),
                    &mut UseImportOut {
                        active_local_names,
                        seen_names,
                        seen_defs,
                        items,
                    },
                );
            }
        }
        if let Some(shard_mod) = self
            .resolver
            .exact_shard_mod(crate_id, from_mod, inline_path)
            && let Some(mt) = self.resolver.get_mod_tree(crate_id)
        {
            let shard_opt = self.cache.get_shard(crate_id);
            let view_opt = shard_opt.as_ref().map(|s| s.view());
            if allow_auto_import
                && !covered_by_overlay
                && let Some(v) = view_opt.as_ref()
            {
                for edge in v.imports() {
                    if (edge.flags_cfg & IMPORT_FLAG_GLOB) != 0
                        || self
                            .world
                            .is_cfg_active(crate_id, import_cfg_id(edge.flags_cfg))
                    {
                        continue;
                    }
                    let owner = if edge.src_mod == MOD_ROOT {
                        MOD_ROOT
                    } else if (edge.src_mod & 0x8000_0000) != 0 {
                        let fid = edge.src_mod & 0x7FFF_FFFF;
                        mt.file_to_mod
                            .get(fid as usize)
                            .copied()
                            .unwrap_or(MOD_ROOT)
                    } else {
                        edge.src_mod
                    };
                    if owner != shard_mod {
                        continue;
                    }
                    let lname = if edge.alias_name != 0 {
                        strip_raw_ident(v.str_at(edge.alias_name))
                    } else {
                        let raw = v.str_at(edge.path_off);
                        strip_raw_ident(raw.rsplit("::").next().unwrap_or(raw))
                    };
                    if prefix_matches(lname, prefix) {
                        inactive_cfg_names.insert(lname.to_owned());
                    }
                }
            }
            for (name, defs) in mt.mod_items_iter(shard_mod) {
                let picked = defs.iter().copied().find(|&ldef| {
                    if let (Some(ov), Some(v)) = (overlay, view_opt.as_ref())
                        && let Some(rec) = v.defs().get(ldef as usize)
                    {
                        let dkind = unpack_kind(rec.kind_flags);
                        let is_outline = (rec.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                        if ov.shadows_shard_def(crate_id, rec.file_id, dkind, is_outline, name) {
                            return false;
                        }
                    }
                    true
                });
                if let Some(ldef) = picked {
                    let gid = GlobalDefId {
                        crate_id,
                        local_def: ldef,
                    };
                    let kind = view_opt
                        .as_ref()
                        .and_then(|v| v.defs().get(ldef as usize))
                        .map(|r| unpack_kind(r.kind_flags))
                        .unwrap_or(DefKind::Struct);
                    if kind == DefKind::Impl {
                        continue;
                    }
                    let sig_str = view_opt
                        .as_ref()
                        .and_then(|v| v.defs().get(ldef as usize).map(|r| v.def_sig(r).1))
                        .unwrap_or("");
                    let before_win_owned =
                        if matches!(kind, DefKind::MacroRules | DefKind::MacroDef) {
                            attr_cache.read_before_window_for_shard_def(self, gid)
                        } else {
                            None
                        };
                    if is_rustc_builtin_non_fn_macro(
                        kind,
                        name,
                        sig_str,
                        before_win_owned.as_deref(),
                    ) {
                        continue;
                    }
                    if allow_auto_import && prefix_matches(name, prefix) {
                        active_local_names
                            .entry(name.to_owned())
                            .or_default()
                            .push((Some(gid), Some(kind)));
                    }
                    if seen_defs.insert(gid) && seen_names.insert(name.to_owned()) {
                        let (label, label_detail, insert_snippet) = self
                            .format_in_scope_ident_item(
                                ctx,
                                crate_id,
                                kind,
                                name,
                                sig_str,
                                before_win_owned.as_deref(),
                            );
                        items.push(CompletionCandidate {
                            label,
                            kind: kind.as_str().to_owned(),
                            detail: Some(self.world.crate_name(crate_id).to_owned()),
                            label_detail,
                            insert_snippet,
                            sort_tier: 1,
                            def_id: Some(gid),
                            needs_import: false,
                            text_edit: None,
                        });
                    }
                }
            }
            for imp in mt.mod_imports(shard_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id)) {
                    continue;
                }
                if imp.is_glob {
                    let segs = imp.path_refs();
                    for target_gid in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        shard_mod,
                        &[],
                        None,
                        &segs,
                        imp.is_global,
                        0,
                        overlay,
                    ) {
                        if self
                            .resolver
                            .def_info(target_gid, overlay)
                            .is_some_and(|i| i.kind == DefKind::Enum)
                        {
                            self.push_enum_glob_variants(
                                target_gid, overlay, seen_defs, seen_names, items,
                            );
                        } else if target_gid.crate_id == crate_id
                            && let Some(gmt) = self.resolver.get_mod_tree(target_gid.crate_id)
                        {
                            for (gname, gdefs) in gmt.mod_items_iter(target_gid.local_def) {
                                if let Some(&gldef) = gdefs.first() {
                                    let cgid = GlobalDefId {
                                        crate_id: target_gid.crate_id,
                                        local_def: gldef,
                                    };
                                    if let Some(ci) = self.resolver.def_info(cgid, overlay)
                                        && ci.vis == Visibility::Pub
                                        && seen_defs.insert(cgid)
                                        && seen_names.insert(gname.to_owned())
                                    {
                                        items.push(make_candidate_parts(
                                            gname.to_owned(),
                                            ci.kind.as_str(),
                                            Some(self.world.crate_name(crate_id).to_owned()),
                                            None,
                                            None,
                                            1,
                                            Some(cgid),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if allow_auto_import
                    && !imp.is_glob
                    && !imp.alias.is_empty()
                    && imp.alias != "_"
                    && !imp.path_is_empty()
                {
                    let segs = imp.path_refs();
                    for rg in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        shard_mod,
                        &[],
                        None,
                        &segs,
                        imp.is_global,
                        0,
                        overlay,
                    ) {
                        active_aliases.push((imp.alias.to_owned(), rg));
                    }
                }
                let Some(local_name) = imp.local_name() else {
                    continue;
                };
                let segs = imp.path_refs();
                self.emit_use_import_candidate(
                    ctx,
                    (shard_mod, &[]),
                    (&segs, imp.is_global, imp.alias, local_name),
                    &mut UseImportOut {
                        active_local_names,
                        seen_names,
                        seen_defs,
                        items,
                    },
                );
            }
        }
    }

    fn collect_ident_tier2_fst(
        &self,
        ctx: IdentCompleteCtx<'_>,
        attr_cache: &mut AttrCheckCache,
        acc: &mut IdentCompleteAcc,
    ) {
        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            src,
            prefix_start,
            byte_offset,
            prefix,
            allow_snippet,
            allow_auto_import,
            allow_unstable,
            overlay,
            limit,
            cancel,
            ..
        } = ctx.req;
        let site_ctx = ctx.site_ctx;
        let in_fn_body = ctx.in_fn_body;
        let followed_by_bang = ctx.followed_by_bang;
        let bound_ctx_early = ctx.bound_ctx_early;
        let is_strict_bare_type_pos = ctx.is_strict_bare_type_pos;
        let IdentCompleteAcc {
            items,
            seen_defs,
            seen_names,
            is_incomplete,
            ..
        } = acc;

        // Tier 2–4: Zero-copy `world.sym_fst()` prefix stream (ZERO shard mmaps, ZERO disk I/O!).
        if !prefix.is_empty()
            && !site_ctx.is_assoc_item_list_slot
            && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            let map = self.world.sym_fst();
            let crates = self.world.crates();
            let mut upper = prefix.as_bytes().to_vec();
            let mut has_upper = false;
            while let Some(last) = upper.pop() {
                if last < 0xFF {
                    upper.push(last + 1);
                    has_upper = true;
                    break;
                }
            }
            let mut stream = if has_upper {
                map.range().ge(prefix.as_bytes()).lt(&upper).into_stream()
            } else {
                map.range().ge(prefix.as_bytes()).into_stream()
            };

            let collect_cap = if prefix.len() <= 1 {
                limit.saturating_mul(3).max(384)
            } else {
                limit.saturating_mul(3).max(96)
            };
            let from_edition = self.resolver.crate_edition(crate_id);
            let no_prelude =
                self.resolver
                    .is_no_implicit_prelude(crate_id, from_mod, inline_path, overlay);
            let exact_fst_ctx = FstIdentCandidateCtx {
                crate_id,
                from_edition,
                no_prelude,
                allow_same_crate_enum_variants: !is_strict_bare_type_pos
                    && bound_ctx_early == TraitBoundContext::None
                    && site_ctx.pattern_ctx == PatternCtx::None,
                allow_unstable,
                allow_snippet,
                allow_auto_import,
                followed_by_bang,
                in_fn_body,
                append_unit_stmt_semi: true,
                src,
                prefix_start,
                byte_offset,
                overlay,
            };
            let mut keys_visited = 0usize;
            while let Some((key_bytes, val)) = stream.next() {
                keys_visited += 1;
                if keys_visited.is_multiple_of(64)
                    && cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                {
                    *is_incomplete = true;
                    break;
                }
                if keys_visited > MAX_FST_KEYS_SCANNED {
                    *is_incomplete = true;
                    break;
                }
                let Ok(name_str) = std::str::from_utf8(key_bytes) else {
                    continue;
                };
                for (cid, local_def, kind) in self.world.decode_fst_val(val) {
                    if let Some(cand) = self.try_build_fst_ident_candidate(
                        &exact_fst_ctx,
                        crates,
                        (
                            name_str,
                            GlobalDefId {
                                crate_id: cid,
                                local_def,
                            },
                            kind,
                        ),
                        attr_cache,
                        seen_defs,
                    ) {
                        items.push(cand);
                        if items.len() >= collect_cap {
                            *is_incomplete = true;
                            break;
                        }
                    }
                }
                if items.len() >= collect_cap {
                    break;
                }
            }

            // Bounded smart-case + fuzzy FST fallback when exact prefix yielded few candidates
            // (`Rc` -> `RC`, `hir` -> `HIRThing`/`ThirdStruct`, `this` -> `ThirdStruct`,
            // `curli` -> `macro_with_curlies!`, `tes` -> `TEST_CONST`, `let foo` -> `FooStruct`).
            if prefix.len() >= 2
                && items.len() < limit
                && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
            {
                let mut fstream = map.stream();
                let mut fkeys = 0usize;
                let mut fuzzy_hits: Vec<(u8, CompletionCandidate)> = Vec::new();
                let fuzzy_fst_ctx = FstIdentCandidateCtx {
                    allow_same_crate_enum_variants: false,
                    followed_by_bang: false,
                    append_unit_stmt_semi: false,
                    ..exact_fst_ctx
                };
                while let Some((key_bytes, val)) = fstream.next() {
                    fkeys += 1;
                    if fkeys.is_multiple_of(256)
                        && cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        break;
                    }
                    if fkeys > MAX_FST_KEYS_SCANNED * 2 {
                        break;
                    }
                    let Ok(name_str) = std::str::from_utf8(key_bytes) else {
                        continue;
                    };
                    let Some(frank) = flyimport_fuzzy_rank(name_str, prefix) else {
                        continue;
                    };
                    if frank == 0 {
                        continue; // already covered by exact prefix stream above
                    }
                    for (cid, local_def, kind) in self.world.decode_fst_val(val) {
                        if let Some(cand) = self.try_build_fst_ident_candidate(
                            &fuzzy_fst_ctx,
                            crates,
                            (
                                name_str,
                                GlobalDefId {
                                    crate_id: cid,
                                    local_def,
                                },
                                kind,
                            ),
                            attr_cache,
                            seen_defs,
                        ) {
                            fuzzy_hits.push((frank, cand));
                            if fuzzy_hits.len() >= limit {
                                break;
                            }
                        }
                    }
                    if fuzzy_hits.len() >= limit {
                        break;
                    }
                }
                rsym_store::sort_unstable_by_cmp(&mut fuzzy_hits, |a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.sort_tier.cmp(&b.1.sort_tier))
                        .then_with(|| {
                            a.1.label
                                .to_ascii_lowercase()
                                .cmp(&b.1.label.to_ascii_lowercase())
                        })
                        .then_with(|| a.1.label.cmp(&b.1.label))
                });
                for (_, cand) in fuzzy_hits {
                    items.push(cand);
                }
            }
            // Workspace aliased re-export flyimport (`pub use inner::bar as foo;` / `as FooStruct`):
            // FST indexes definitions under their original names, so scan workspace module `pub use ... as Alias;`
            // imports on `prefix.len() >= 2`!
            if prefix.len() >= 2
                && !site_ctx.is_assoc_item_list_slot
                && items.len() < limit
                && let Some(mt) = self.resolver.get_mod_tree(crate_id)
            {
                let cur_shard_mod =
                    self.resolver
                        .effective_shard_mod(crate_id, from_mod, inline_path);
                for (m_id, imp) in mt.all_mod_imports() {
                    if m_id == cur_shard_mod {
                        continue;
                    }
                    if !imp.is_pub
                        || imp.is_glob
                        || imp.alias.is_empty()
                        || imp.alias == "_"
                        || flyimport_fuzzy_rank(imp.alias, prefix).is_none()
                        || !seen_names.insert(imp.alias.to_owned())
                    {
                        continue;
                    }
                    let segs = imp.path_refs();
                    let resolved = self
                        .resolver
                        .resolve_path_with_overlay(
                            crate_id,
                            m_id,
                            &[],
                            None,
                            &segs,
                            imp.is_global,
                            0,
                            overlay,
                        )
                        .into_iter()
                        .next();
                    let di = resolved.and_then(|g| self.resolver.def_info(g, overlay));
                    let kstr = di
                        .as_ref()
                        .map(|i| i.kind.as_str().to_owned())
                        .unwrap_or_else(|| "struct".to_owned());
                    let (ld, ins) = if let Some(ref info) = di
                        && info.kind == DefKind::Fn
                    {
                        completion_detail_and_snippet(
                            "fn",
                            imp.alias,
                            &info.signature,
                            allow_snippet,
                            false,
                        )
                    } else {
                        (None, None)
                    };
                    items.push(CompletionCandidate {
                        label: imp.alias.to_owned(),
                        kind: kstr,
                        detail: Some(self.world.crate_name(crate_id).to_owned()),
                        label_detail: ld,
                        insert_snippet: ins,
                        sort_tier: 2,
                        def_id: resolved,
                        needs_import: allow_auto_import,
                        text_edit: None,
                    });
                }
            }
            // Direct dep crate `pub use` re-exports fallback (e.g. `core::mem::transmute`
            // re-exporting `#[rustc_intrinsic] pub unsafe fn transmute(...)`!).
            if prefix.len() >= 3 && items.is_empty() && !site_ctx.is_assoc_item_list_slot {
                for dep in self.world.crate_deps(crate_id) {
                    if let Some(dmt) = self.resolver.get_mod_tree(dep.to_crate) {
                        for (m_id, imp) in dmt.all_mod_imports() {
                            if !imp.is_pub || imp.is_glob {
                                continue;
                            }
                            let Some(lname) = imp.local_name() else {
                                continue;
                            };
                            if flyimport_fuzzy_rank(lname, prefix).is_none()
                                || !seen_names.insert(lname.to_owned())
                            {
                                continue;
                            }
                            let segs = imp.path_refs();
                            let resolved = self
                                .resolver
                                .resolve_path_with_overlay(
                                    dep.to_crate,
                                    m_id,
                                    &[],
                                    None,
                                    &segs,
                                    imp.is_global,
                                    0,
                                    overlay,
                                )
                                .into_iter()
                                .next();
                            let di = resolved.and_then(|g| self.resolver.def_info(g, overlay));
                            let kstr = di
                                .as_ref()
                                .map(|i| i.kind.as_str().to_owned())
                                .unwrap_or_else(|| "fn".to_owned());
                            items.push(CompletionCandidate {
                                label: lname.to_owned(),
                                kind: kstr,
                                detail: Some(self.world.crate_name(dep.to_crate).to_owned()),
                                label_detail: None,
                                insert_snippet: None,
                                sort_tier: 3,
                                def_id: resolved,
                                needs_import: allow_auto_import,
                                text_edit: None,
                            });
                        }
                    }
                }
            }
        }
    }

    fn collect_ident_struct_snippets_and_term_search(
        &self,
        ctx: IdentCompleteCtx<'_>,
        acc: &mut IdentCompleteAcc,
    ) {
        let IdentCompleteReq {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            prefix,
            allow_snippet,
            overlay,
            ..
        } = ctx.req;
        let tree = ctx.tree;
        let site_ctx = ctx.site_ctx;
        let in_fn_body = ctx.in_fn_body;
        let bound_ctx_early = ctx.bound_ctx_early;
        let is_strict_bare_type_pos = ctx.is_strict_bare_type_pos;
        let anchor_tok_ident = ctx.anchor_tok_ident;
        let IdentCompleteAcc {
            items,
            seen_names,
            visible_locals,
            ..
        } = acc;

        // Literal struct / `Self{}` / `Self()` snippet completions in expression position
        // (emitted as LSP kind 15 `snippet` so anti-leakage checks stay 100% clean while
        // supporting `FooDesc{}`, `Self{}`, `Self()`, and submodule `Struct{}`).
        if in_fn_body
            && allow_snippet
            && !site_ctx.followed_by_open_brace
            && !site_ctx.followed_by_open_paren
            && site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_strict_type_pos
            && !site_ctx.is_trait_bound
            && !site_ctx.is_assoc_item_list_slot
            && !site_ctx.is_decl_name
        {
            let mut extra_struct_snips: Vec<CompletionCandidate> = Vec::new();
            let build_struct_snip = |display_name: &str,
                                     insert_prefix: &str,
                                     sgid: GlobalDefId|
             -> Option<CompletionCandidate> {
                let sinfo = self.resolver.def_info(sgid, overlay)?;
                if sinfo.kind != DefKind::Struct {
                    return None;
                }
                let (tmod, tinline): (u32, Vec<String>) = if is_overlay_def(sgid.local_def) {
                    overlay
                        .and_then(|ov| ov.get_def(sgid))
                        .map(|(of, odef)| (of.owning_mod, odef.inline_mod_path.clone()))
                        .unwrap_or((MOD_ROOT, Vec::new()))
                } else {
                    let tm = self
                        .cache
                        .get_shard(sgid.crate_id)
                        .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), sgid.local_def))
                        .unwrap_or(MOD_ROOT);
                    (tm, Vec::new())
                };
                let mut fields: Vec<(String, bool)> = Vec::new();
                let mut is_tuple = false;
                for ch in self.resolver.direct_children_fast(sgid, overlay) {
                    if let Some(fi) = self.resolver.def_info(ch, overlay)
                        && fi.kind == DefKind::Field
                    {
                        let vis_ok = self.resolver.item_visible_from(
                            crate_id,
                            from_mod,
                            inline_path,
                            sgid.crate_id,
                            tmod,
                            &tinline,
                            fi.vis,
                            None,
                            (fi.vis == Visibility::PubIn).then_some(fi.signature.as_str()),
                            overlay,
                        );
                        if !vis_ok {
                            return None;
                        }
                        if fi.name.is_empty() || fi.name.bytes().all(|b| b.is_ascii_digit()) {
                            is_tuple = true;
                        }
                        fields.push((fi.name, vis_ok));
                    }
                }
                if fields.is_empty() {
                    // Fallback: check tuple struct signature `pub struct Foo(pub u64)`!
                    if let Some(lp) = sinfo.signature.find('(')
                        && let Some(rp) = sinfo.signature.rfind(')')
                        && rp > lp + 1
                    {
                        let inner = sinfo.signature[lp + 1..rp].trim();
                        let parts = split_top_level_commas(inner);
                        let all_vis = sgid.crate_id == crate_id && tmod == from_mod
                            || parts.iter().all(|p| p.trim().starts_with("pub"));
                        if all_vis && !parts.is_empty() {
                            let ph: Vec<String> = (1..=parts.len())
                                .map(|idx| format!("${{{idx}:()}}"))
                                .collect();
                            return Some(CompletionCandidate {
                                label: format!("{display_name}()"),
                                kind: "snippet".to_owned(),
                                detail: Some(format!("{display_name}(...)")),
                                label_detail: None,
                                insert_snippet: Some(format!(
                                    "{insert_prefix}({})$0",
                                    ph.join(", ")
                                )),
                                sort_tier: 1,
                                def_id: None,
                                needs_import: false,
                                text_edit: None,
                            });
                        }
                    }
                    return None;
                }
                if is_tuple {
                    let ph: Vec<String> = (1..=fields.len())
                        .map(|idx| format!("${{{idx}:()}}"))
                        .collect();
                    return Some(CompletionCandidate {
                        label: format!("{display_name}()"),
                        kind: "snippet".to_owned(),
                        detail: Some(format!("{display_name}(...)")),
                        label_detail: None,
                        insert_snippet: Some(format!("{insert_prefix}({})$0", ph.join(", "))),
                        sort_tier: 1,
                        def_id: None,
                        needs_import: false,
                        text_edit: None,
                    });
                }
                let ph: Vec<String> = fields
                    .iter()
                    .enumerate()
                    .map(|(idx, (fname, _))| {
                        if visible_locals.contains(fname) {
                            format!("{fname}${}", idx + 1)
                        } else {
                            format!("{fname}: ${{{}:()}}", idx + 1)
                        }
                    })
                    .collect();
                Some(CompletionCandidate {
                    label: format!("{display_name}{{}}"),
                    kind: "snippet".to_owned(),
                    detail: Some(format!("{display_name} {{ ... }}")),
                    label_detail: None,
                    insert_snippet: Some(format!("{insert_prefix} {{ {} }}$0", ph.join(", "))),
                    sort_tier: 1,
                    def_id: None,
                    needs_import: false,
                    text_edit: None,
                })
            };

            // 1. `Self{}` / `Self()` inside `impl Struct { ... }`.
            if enclosing_item.is_some()
                && (prefix.is_empty() || prefix_matches("Self", prefix))
                && let Some(tok_id) = tree.find_token_at(prefix_start).or_else(|| {
                    tree.tokens
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, t)| t.byte_end <= prefix_start)
                        .map(|(i, _)| i as u32)
                })
            {
                for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
                    if tree.nodes[anc as usize].kind == rsym_parser::SyntaxKind::IMPL {
                        let txt = tree.node_text(src, anc);
                        let hdr_end = txt.find('{').unwrap_or(txt.len());
                        if let Some(ref sty) = crate::sig::parse_full_impl(&txt[..hdr_end]).self_ty
                        {
                            for sgid in self.resolver.resolve_type_expr_with_overlay(
                                crate_id,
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
                                if let Some(mut sc) = build_struct_snip("Self", "Self", ug) {
                                    // Place `Self{}` / `Self()` in tier 0 ahead of plain `Self`
                                    // so `Self()` matches before plain `Self` keyword!
                                    sc.sort_tier = 0;
                                    extra_struct_snips.push(sc);
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
            }

            // 2. Visible `struct` candidates (`FooDesc{}` / submodule `Struct{}`).
            for c in items.iter() {
                if c.kind == "struct"
                    && let Some(sgid) = c.def_id
                {
                    let ins_prefix = if c.needs_import {
                        if let Some(sh) = self.cache.get_shard(sgid.crate_id)
                            && let Some(mt) = self.resolver.get_mod_tree(sgid.crate_id)
                            && sgid.crate_id == crate_id
                        {
                            let mut mod_segs: Vec<String> = Vec::new();
                            let mut cur = Resolver::def_owner_mod_fast(&sh.view(), sgid.local_def);
                            for _ in 0..16 {
                                if cur == MOD_ROOT {
                                    break;
                                }
                                if let Some(rec) = sh.view().defs().get(cur as usize) {
                                    mod_segs
                                        .push(strip_raw_ident(sh.view().def_name(rec)).to_owned());
                                }
                                cur = mt.mod_parent.get(&cur).copied().unwrap_or(MOD_ROOT);
                            }
                            mod_segs.reverse();
                            if !mod_segs.is_empty() {
                                format!("{}::{}", mod_segs.join("::"), c.label)
                            } else {
                                c.label.clone()
                            }
                        } else {
                            c.label.clone()
                        }
                    } else {
                        c.label.clone()
                    };
                    if let Some(sc) = build_struct_snip(&c.label, &ins_prefix, sgid) {
                        extra_struct_snips.push(sc);
                    }
                }
            }
            // Insert `Self()` / `Self{}` at the front and demote plain `Self` to tier 1 so
            // `Self()` / `Self{}` always sorts ahead of plain `Self` keyword!
            let has_self_snip = extra_struct_snips
                .iter()
                .any(|sc| sc.label == "Self()" || sc.label == "Self{}");
            if has_self_snip {
                for it in items.iter_mut() {
                    if it.label == "Self" && it.kind == "keyword" {
                        it.sort_tier = 1;
                    }
                }
            }
            for sc in extra_struct_snips {
                if sc.label.starts_with("Self") {
                    items.insert(0, sc);
                } else {
                    items.push(sc);
                }
            }
        }

        // Lightweight 1-hop expected-type associated-const field term search
        // (e.g. `pub struct Boo; pub struct A(Boo); impl A { const X: A = A(B$0); }` -> `A::X.0`).
        if !is_strict_bare_type_pos
            && bound_ctx_early == TraitBoundContext::None
            && site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_assoc_item_list_slot
            && !site_ctx.is_decl_name
            && let Some(tok_id) = anchor_tok_ident
        {
            use rsym_parser::SyntaxKind;
            // Detect enclosing tuple-struct/variant call `A(..., B$0, ...)` and resolve the
            // expected type head of the argument slot.
            let mut expected_arg_ty: Option<String> = None;
            let mut cur_anc = tree.tokens[tok_id as usize].parent;
            let mut arg_list_nid: Option<u32> = None;
            for a in tree.ancestors(cur_anc) {
                if tree.nodes[a as usize].kind == SyntaxKind::ARG_LIST {
                    arg_list_nid = Some(a);
                    cur_anc = tree.nodes[a as usize].parent;
                    break;
                }
            }
            if let Some(al) = arg_list_nid
                && tree.nodes[cur_anc as usize].kind == SyntaxKind::CALL_EXPR
                && let Some(callee_n) = tree.first_non_attr_child(cur_anc)
                && callee_n != al
            {
                let mut arg_idx = 0usize;
                for ch in &tree.nodes[al as usize].children {
                    if let crate::syntax_tree::Child::Tok(tid) = *ch
                        && tree.tokens[tid as usize].kind == SyntaxKind::COMMA
                        && tree.tokens[tid as usize].byte_start < prefix_start
                    {
                        arg_idx += 1;
                    }
                }
                let callee_txt = tree.node_text(src, callee_n).trim();
                let (csegs, cglob) = split_rust_path_refs(callee_txt);
                if !csegs.is_empty() {
                    for cgid in self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &csegs,
                        cglob,
                        0,
                        overlay,
                    ) {
                        let ug = self
                            .resolver
                            .unwrap_type_alias_with_overlay(cgid, 0, overlay);
                        if let Some(ci) = self.resolver.def_info(ug, overlay)
                            && ci.kind == DefKind::Struct
                        {
                            let (_, tfields) =
                                crate::sig::parse_adt_generics_and_tuple_fields(&ci.signature);
                            if let Some(ft) = tfields.get(arg_idx)
                                && let Some(fh) = ft.head_name()
                            {
                                expected_arg_ty = Some(fh.to_owned());
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(exp_head) = expected_arg_ty {
                // Inspect enclosing `impl S { const C: S = ...; }` (and same-file `impl` consts)
                // whose declared type is a tuple/record struct containing a field of type `exp_head`.
                for (nid, node) in tree.nodes.iter().enumerate() {
                    if node.kind != SyntaxKind::IMPL {
                        continue;
                    }
                    let txt = tree.node_text(src, nid as u32);
                    let hdr_end = txt.find('{').unwrap_or(txt.len());
                    let parsed = crate::sig::parse_full_impl(&txt[..hdr_end]);
                    if parsed.trait_ty.is_some() {
                        continue;
                    }
                    let Some(ref self_ty) = parsed.self_ty else {
                        continue;
                    };
                    let Some(self_head) = self_ty.head_name() else {
                        continue;
                    };
                    let Some(ail) = tree.find_child(nid as u32, SyntaxKind::ASSOC_ITEM_LIST) else {
                        continue;
                    };
                    for ch in tree.child_nodes(ail) {
                        if tree.nodes[ch as usize].kind != SyntaxKind::CONST {
                            continue;
                        }
                        let Some(nn) = tree.find_child(ch, SyntaxKind::NAME) else {
                            continue;
                        };
                        let Some(ntid) = tree.first_ident_tok(nn) else {
                            continue;
                        };
                        let cname = strip_raw_ident(tree.tok_text(src, ntid));
                        let ctxt = tree.node_text(src, ch);
                        let Some((_, after_colon)) = ctxt.split_once(':') else {
                            continue;
                        };
                        let cty_raw = after_colon.split('=').next().unwrap_or(after_colon).trim();
                        let Some(cty) = crate::sig::parse_type_expr(cty_raw) else {
                            continue;
                        };
                        let cty_resolved = if cty.head_name() == Some("Self") {
                            self_ty.clone()
                        } else {
                            cty
                        };
                        for sgid in self.resolver.resolve_type_expr_with_overlay(
                            crate_id,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &cty_resolved,
                            0,
                            overlay,
                        ) {
                            let ug = self
                                .resolver
                                .unwrap_type_alias_with_overlay(sgid, 0, overlay);
                            if let Some(si) = self.resolver.def_info(ug, overlay)
                                && si.kind == DefKind::Struct
                            {
                                let (_, tfields) =
                                    crate::sig::parse_adt_generics_and_tuple_fields(&si.signature);
                                for (fidx, ft) in tfields.iter().enumerate() {
                                    if ft.head_name() == Some(exp_head.as_str()) {
                                        let expr_lbl = format!("{self_head}::{cname}.{fidx}");
                                        if seen_names.insert(expr_lbl.clone()) {
                                            items.push(CompletionCandidate {
                                                label: expr_lbl,
                                                kind: "snippet".to_owned(),
                                                detail: Some(exp_head.clone()),
                                                label_detail: Some(exp_head.clone()),
                                                insert_snippet: None,
                                                sort_tier: 2,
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
    }

    fn finalize_ident_completion(
        &self,
        ctx: IdentCompleteCtx<'_>,
        attr_cache: &mut AttrCheckCache,
        acc: IdentCompleteAcc,
    ) -> CompletionResult {
        let IdentCompleteReq {
            crate_id,
            file_id,
            from_mod,
            inline_path,
            enclosing_item,
            src,
            prefix_start,
            byte_offset,
            prefix,
            in_use,
            allow_auto_import,
            allow_unstable,
            overlay,
            limit,
            ..
        } = ctx.req;
        let tree = ctx.tree;
        let site_ctx = ctx.site_ctx;
        let in_fn_body = ctx.in_fn_body;
        let bound_ctx_early = ctx.bound_ctx_early;
        let is_strict_bare_type_pos = ctx.is_strict_bare_type_pos;
        let anchor_ancs = ctx.anchor_ancs;
        let IdentCompleteAcc {
            mut items,
            mut seen_names,
            mut is_incomplete,
            inactive_cfg_names,
            active_local_names,
            active_aliases,
            ..
        } = acc;

        // Strict syntactic position kind filtering (anti-leakage!).
        let bound_ctx = bound_ctx_early;
        if bound_ctx == TraitBoundContext::Confirmed {
            // In confirmed strict trait-bound or `impl <Trait> for <Type>` positions,
            // non-trait ADTs (`struct`, `enum`, `const`, `static`, `fn`) are illegal (E0404).
            items.retain(|it| {
                matches!(it.kind.as_str(), "trait" | "mod" | "module" | "crate")
                    || (it.kind == "keyword"
                        && matches!(
                            it.label.as_str(),
                            "for" | "const" | "async" | "dyn" | "crate" | "self" | "super"
                        ))
            });
        } else if is_strict_bare_type_pos {
            // Check if cursor is inside a generic argument list `<...>` expecting associated
            // types (`Trait2<$0>`), const generics (`foo::<_, $0>()`), or lifetimes (`S::<'static, F$0, _, _>`).
            let gen_slot = self.classify_generic_arg_slot(&ctx.req, tree);
            match gen_slot {
                GenericArgSlot::AssocTypeOnly(assoc_names) => {
                    let out: Vec<CompletionCandidate> = assoc_names
                        .into_iter()
                        .map(|n| make_candidate(n, "type", None, None, 0, None))
                        .collect();
                    return CompletionResult {
                        items: out,
                        is_incomplete: false,
                    };
                }
                GenericArgSlot::TypeOrAssocType(assoc_names) => {
                    for n in assoc_names {
                        if seen_names.insert(n.clone()) {
                            items.push(make_candidate(n, "type", None, None, 0, None));
                        }
                    }
                    items.retain(is_strict_bare_type_candidate);
                }
                GenericArgSlot::ConstOnly => {
                    items.retain(|it| {
                        matches!(
                            it.kind.as_str(),
                            "const" | "macro" | "macro_rules" | "snippet"
                        ) || (it.kind == "keyword"
                            && matches!(
                                it.label.as_str(),
                                "dyn" | "fn" | "for" | "impl" | "crate" | "self" | "super"
                            ))
                    });
                }
                GenericArgSlot::LifetimeOnly(lifetimes) => {
                    items.retain(|it| {
                        matches!(it.kind.as_str(), "macro" | "macro_rules" | "snippet")
                            || (it.kind == "keyword"
                                && matches!(
                                    it.label.as_str(),
                                    "dyn" | "fn" | "for" | "impl" | "crate" | "self" | "super"
                                ))
                    });
                    for lt in lifetimes {
                        if seen_names.insert(lt.clone()) {
                            items.push(make_candidate(lt, "type", None, None, 0, None));
                        }
                    }
                }
                GenericArgSlot::TypeOnly => {
                    // Emit inferred expected type (`Foo<i32>`, `a::Foo<a::Foo<i32>>`, `u64`, `i32`, `&u32`, `()`).
                    if let Some(inferred) = self.infer_expected_type_at_type_pos(
                        &ctx.req,
                        tree,
                        site_ctx.is_missing_ret_arrow,
                    ) && seen_names.insert(inferred.clone())
                    {
                        items.push(make_candidate(inferred, "type", None, None, 0, None));
                    }
                    // Strict bare type position (`f: $0`, `-> $0`, `let _: $0`): exclude values,
                    // functions, constants, statics, locals, and bare traits (`dyn` keyword covers `dyn Trait`).
                    items.retain(is_strict_bare_type_candidate);
                    // Missing `->` return type (`fn foo() u$0`, `fn foo() $0`, `fn foo() F$0`, `fn x() u$0 {&2u32}`):
                    // emit primitive builtin types + `where` + `crate::`/`self::`, and prepend `-> ` / ` ->`!
                    if site_ctx.is_missing_ret_arrow {
                        for prim in [
                            "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize",
                            "u8", "u16", "u32", "u64", "u128", "usize", "f32", "f64",
                        ] {
                            if seen_names.insert(prim.to_owned()) {
                                items.push(make_candidate(
                                    prim.to_owned(),
                                    "keyword",
                                    None,
                                    None,
                                    1,
                                    None,
                                ));
                            }
                        }
                        if seen_names.insert("where".to_owned()) {
                            items.push(make_candidate(
                                "where".to_owned(),
                                "keyword",
                                None,
                                None,
                                1,
                                None,
                            ));
                        }
                        let arrow = if site_ctx.ret_arrow_needs_leading_space {
                            " ->"
                        } else {
                            "-> "
                        };
                        for it in &mut items {
                            if it.label == "where"
                                || matches!(it.kind.as_str(), "macro" | "macro_rules")
                            {
                                continue;
                            }
                            let (new_text, is_snip) = if it.label == "impl" && it.kind == "keyword"
                            {
                                (format!("{arrow}impl $0"), true)
                            } else if matches!(it.label.as_str(), "crate" | "self")
                                && it.kind == "keyword"
                            {
                                let base = it.label.clone();
                                it.label = format!("{base}::");
                                (format!("{arrow}{base}::"), false)
                            } else if matches!(it.kind.as_str(), "mod" | "module") {
                                (format!("{arrow}{}::", it.label), false)
                            } else if let Some(ref ins) = it.insert_snippet {
                                (format!("{arrow}{ins}"), true)
                            } else {
                                (format!("{arrow}{}", it.label), false)
                            };
                            it.insert_snippet = None;
                            it.text_edit = Some(CompletionTextEdit {
                                byte_start: prefix_start,
                                byte_end: byte_offset,
                                new_text,
                                is_snippet: is_snip,
                            });
                        }
                    }
                }
            }
        } else if site_ctx.pattern_ctx == PatternCtx::GeneralPattern {
            // Emit qualified `Enum::Variant` pattern completions for `match scrutinee { $0 }`
            // (including `m!(match E::X { a$0 })` and unwrapping `type Alias = Enum`)!
            self.emit_match_scrutinee_enum_variants(
                &ctx.req,
                tree,
                anchor_ancs,
                &mut seen_names,
                &mut items,
            );
            // Determine whether this pattern is strictly irrefutable (`for`, `fn` param) vs
            // refutable (`if let`, `while let`, `match` arm, or `let` which allows `let-else` consts).
            use rsym_parser::SyntaxKind;
            let is_refutable_pat = anchor_ancs.iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::LET_EXPR
                        | SyntaxKind::MATCH_ARM
                        | SyntaxKind::MATCH_ARM_LIST
                        | SyntaxKind::MATCH_EXPR
                )
            });
            let is_irrefutable_pat = !is_refutable_pat
                && anchor_ancs.iter().any(|&a| {
                    matches!(
                        tree.nodes[a as usize].kind,
                        SyntaxKind::FOR_EXPR | SyntaxKind::PARAM
                    )
                });
            // In pattern position (`fn f($0)`, `|$0| {}`, `match x { Foo { x: $0 } }`),
            // functions, statics, unions, and traits are illegal; consts & multi-variant enums
            // are excluded in strictly irrefutable patterns (`for`, `fn` params).
            items.retain(|it| {
                if it.kind == "const" && is_irrefutable_pat {
                    return false;
                }
                if is_irrefutable_pat
                    && matches!(it.kind.as_str(), "enum" | "variant")
                    && let Some(gid) = it.def_id
                {
                    let enum_gid = if it.kind == "variant" {
                        // Find parent enum for imported variant (`use Enum::TupleV`).
                        self.cache
                            .get_shard(gid.crate_id)
                            .and_then(|sh| {
                                let rec = sh.view().defs().get(gid.local_def as usize)?;
                                (rec.parent_def != u32::MAX).then_some(GlobalDefId {
                                    crate_id: gid.crate_id,
                                    local_def: rec.parent_def,
                                })
                            })
                            .or_else(|| {
                                overlay.and_then(|ov| {
                                    let (of, odef) = ov.get_def(gid)?;
                                    odef.parent_overlay.map(|p| of.global_def_id(p))
                                })
                            })
                    } else {
                        Some(gid)
                    };
                    if let Some(eg) = enum_gid {
                        let n_vars = self
                            .resolver
                            .direct_children_fast(eg, overlay)
                            .into_iter()
                            .filter(|&c| {
                                self.resolver
                                    .def_info(c, overlay)
                                    .is_some_and(|ci| ci.kind == DefKind::Variant)
                            })
                            .count();
                        if n_vars != 1 {
                            return false;
                        }
                    }
                }
                matches!(
                    it.kind.as_str(),
                    "struct"
                        | "enum"
                        | "variant"
                        | "const"
                        | "mod"
                        | "module"
                        | "crate"
                        | "type"
                        | "macro"
                        | "macro_rules"
                        | "snippet"
                        | "local"
                ) || (it.kind == "keyword"
                    && matches!(
                        it.label.as_str(),
                        "mut"
                            | "ref"
                            | "crate"
                            | "self"
                            | "super"
                            | "Self"
                            | "true"
                            | "false"
                            | "&self"
                            | "&mut"
                            | "&mut self"
                            | "mut self"
                    ))
            });
        } else if site_ctx.is_assoc_item_list_slot {
            // Directly inside `trait Foo { $0 }` or `impl Foo { $0 }`: only assoc item keywords.
            items.retain(|it| {
                it.kind == "keyword"
                    && matches!(
                        it.label.as_str(),
                        "pub"
                            | "pub(crate)"
                            | "pub(super)"
                            | "fn"
                            | "const"
                            | "type"
                            | "unsafe"
                            | "async"
                    )
            });
        } else if in_fn_body && bound_ctx == TraitBoundContext::None {
            // Unqualified expression position: exclude in-scope empty traits (`trait Trait {}`) with
            // no associated items and no supertraits, while keeping flyimport trait candidates.
            items.retain(|it| {
                if it.kind == "trait"
                    && !it.needs_import
                    && let Some(gid) = it.def_id
                {
                    let has_children = !self.resolver.direct_children_fast(gid, overlay).is_empty();
                    let has_super = self
                        .resolver
                        .def_info(gid, overlay)
                        .is_some_and(|i| i.signature.contains(':'));
                    return has_children || has_super;
                }
                true
            });
        }
        // Filter external `#[doc(hidden)]` / `#[unstable]` items that entered via Tier 1 imports.
        items.retain(|it| {
            it.def_id.is_none_or(|gid| {
                !attr_cache.is_hidden_or_unstable(
                    self,
                    crate_id,
                    gid,
                    allow_unstable,
                    overlay,
                    false,
                )
            })
        });
        let boost_traits = bound_ctx != TraitBoundContext::None;
        let prefer_in_scope_first = prefix.len() <= 1;
        rsym_store::sort_unstable_by_cmp(&mut items, |a, b| {
            let a_trait = if boost_traits {
                u8::from(a.kind != "trait")
            } else {
                0
            };
            let b_trait = if boost_traits {
                u8::from(b.kind != "trait")
            } else {
                0
            };
            let a_exact = !prefix.is_empty() && a.label == prefix;
            let b_exact = !prefix.is_empty() && b.label == prefix;
            let a_pref = prefix.is_empty() || prefix_matches(&a.label, prefix);
            let b_pref = prefix.is_empty() || prefix_matches(&b.label, prefix);
            let scope_ord = if prefer_in_scope_first {
                a.needs_import.cmp(&b.needs_import)
            } else {
                std::cmp::Ordering::Equal
            };
            scope_ord
                .then_with(|| b_pref.cmp(&a_pref))
                .then_with(|| a_trait.cmp(&b_trait))
                .then_with(|| a.sort_tier.cmp(&b.sort_tier))
                .then_with(|| b_exact.cmp(&a_exact))
                .then_with(|| a.label.cmp(&b.label))
                .then_with(|| a.detail.cmp(&b.detail))
        });

        // Deduplicate by `(label, detail, kind)` so distinct-kind items in the same crate
        // (e.g. `core::fmt::Display` trait vs `core::ffi::c_str::Display` struct) both survive!
        let mut dedup_keys: FxHashSet<(String, Option<String>, String)> = FxHashSet::default();
        items
            .retain(|it| dedup_keys.insert((it.label.clone(), it.detail.clone(), it.kind.clone())));

        // Stage-2 deterministic reranker on top 16 identifier candidates (using substituted
        // call-arg/binding/return expected types, local types, and enclosing-fn recency).
        self.rerank_ident_top_candidates_stage2(
            crate_id,
            file_id,
            from_mod,
            inline_path,
            enclosing_item,
            tree,
            src,
            prefix_start,
            prefix,
            in_use,
            boost_traits,
            site_ctx,
            overlay,
            &mut items,
        );

        let effective_limit = if prefix.len() <= 1 {
            limit.max(256)
        } else if items.iter().any(|c| c.needs_import) {
            limit
        } else {
            limit.max(128)
        };
        if items.len() > effective_limit {
            items.truncate(effective_limit);
            is_incomplete = true;
        }

        // Phase 1 primary `textEdit` materialization ONLY for candidates that cannot rely on
        // lazy `additionalTextEdits` during `completionItem/resolve`:
        // - Already imported under a local alias (`use std::fmt::Display as Fmt;` -> reuse `Fmt`),
        // - Collides with an inactive `#[cfg]` import/def in this module (prevents E0252 on flip),
        // - Collides with a different active local item/import of the same name in this module
        //   (e.g. `struct Display;` vs trait `std::fmt::Display` -> prevents E0404/E0255).
        // Zero work on normal completions where `inactive_cfg_names`, `active_local_names`, and
        // `active_aliases` do not hit any `needs_import` candidate!
        // Phase 1 collects enclosing generic params and block-local items/imports (NOT plain
        // `let`/parameter variable bindings like `args: &HiArgs`, which must stay on the lazy
        // `completionItem/resolve` path so unimported `std::*` functions like `std::env::args`
        // never eagerly fault `std`/`core` `CrateModTree`s on initial completion).
        let lex_shadows = collect_lexical_shadows_at(tree, src, byte_offset, false, &|cfg| {
            self.resolver.is_overlay_cfg_active(crate_id, cfg)
        });
        if allow_auto_import
            && (!inactive_cfg_names.is_empty()
                || !active_local_names.is_empty()
                || !active_aliases.is_empty()
                || !lex_shadows.is_empty())
        {
            let (ident_start, _, ident_end) = ident_span_at(src, byte_offset);
            for c in &mut items {
                if c.text_edit.is_some() {
                    continue;
                }
                let Some(gid) = c.def_id else {
                    continue;
                };
                let cand_kind = kind_str_to_def_kind(&c.kind);
                let has_lexical_collision = lex_shadows.shadows_kind(&c.label, cand_kind);
                if !c.needs_import && !has_lexical_collision {
                    continue;
                }
                let mut alias_shadowed = false;
                if let Some((alias, _)) = active_aliases.iter().find(|(_, agid)| *agid == gid) {
                    if lex_shadows.shadows_kind(alias, cand_kind) {
                        alias_shadowed = true;
                    } else {
                        let (new_text, is_snippet) = match c.insert_snippet.as_deref() {
                            Some(ins) if ins.starts_with(&c.label) => {
                                (format!("{alias}{}", &ins[c.label.len()..]), true)
                            }
                            _ => (alias.clone(), false),
                        };
                        c.text_edit = Some(CompletionTextEdit {
                            byte_start: ident_start,
                            byte_end: ident_end,
                            new_text,
                            is_snippet,
                        });
                        c.needs_import = false;
                        if c.label_detail.is_none() {
                            c.label_detail = Some(format!("alias {alias}"));
                        }
                        continue;
                    }
                }
                let has_inactive = inactive_cfg_names.contains(&c.label);
                let has_active_collision =
                    active_local_names.get(&c.label).is_some_and(|entries| {
                        entries.iter().any(|(egid, ekind)| {
                            *egid != Some(gid)
                                && match (cand_kind, *ekind) {
                                    (Some(ck), Some(ek)) => def_kinds_share_namespace(ck, ek),
                                    _ => true,
                                }
                        })
                    });
                if (has_inactive || has_active_collision || alias_shadowed || has_lexical_collision)
                    && let Some(edit) = self.compute_auto_import_edit_at_resolved(
                        crate_id,
                        file_id,
                        from_mod,
                        inline_path,
                        src,
                        byte_offset,
                        gid,
                        &c.label,
                        overlay,
                    )
                    && let Some(qpath) = edit.qualified_path
                {
                    let qpath_insert = format_qualified_path_insert(src, ident_start, &qpath);
                    let (new_text, is_snippet) = match c.insert_snippet.as_deref() {
                        Some(ins) if ins.starts_with(&c.label) => {
                            (format!("{qpath_insert}{}", &ins[c.label.len()..]), true)
                        }
                        _ => (qpath_insert, false),
                    };
                    c.text_edit = Some(CompletionTextEdit {
                        byte_start: ident_start,
                        byte_end: ident_end,
                        new_text,
                        is_snippet,
                    });
                    c.needs_import = false;
                    if c.label_detail.is_none() {
                        c.label_detail = Some(format!("use {qpath}"));
                    }
                }
            }
        }

        CompletionResult {
            items,
            is_incomplete,
        }
    }

    /// Returns `true` when `mac_gid` (`DefKind::MacroRules | DefKind::MacroDef` from another crate)
    /// is already brought into `crate_id`'s macro prelude via an active `#[macro_use] extern crate`.
    fn is_macro_in_extern_macro_use_prelude(
        &self,
        crate_id: u16,
        mac_gid: GlobalDefId,
        mac_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let mut macro_use_externs: Vec<crate::module_tree::ParsedImport> = Vec::new();
        if let Some(mt) = self.resolver.get_mod_tree(crate_id) {
            for imp in mt.mod_imports(MOD_ROOT) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id)) {
                    continue;
                }
                if imp.is_extern_crate && imp.is_macro_use {
                    macro_use_externs.push(imp.to_parsed());
                }
            }
        }
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(crate_id, MOD_ROOT) {
                for imp in of.imports_in_mod(&[]) {
                    if imp.is_extern_crate && imp.is_macro_use {
                        macro_use_externs.push(imp.clone());
                    }
                }
            }
        }
        for imp in macro_use_externs {
            if !imp.macro_use_allows(mac_name) {
                continue;
            }
            if let Some(cname) = imp.path.first()
                && let Some(ext_cid) = self
                    .resolver
                    .resolve_extern_crate_with_overlay(crate_id, cname, overlay)
                && ext_cid == mac_gid.crate_id
                && self
                    .resolver
                    .resolve_extern_crate_exported_macro(crate_id, ext_cid, mac_name, overlay)
                    .contains(&mac_gid)
            {
                return true;
            }
        }
        false
    }

    /// Format an in-scope (Tier 1 overlay or shard) identifier candidate: handles macro
    /// `!(…)`/`macro_style(braces)`, bare generic type `<…>` snippets, and standalone fn calls.
    fn format_in_scope_ident_item(
        &self,
        ctx: IdentCompleteCtx<'_>,
        crate_id: u16,
        kind: DefKind,
        name: &str,
        sig_str: &str,
        before_win: Option<&str>,
    ) -> (String, Option<String>, Option<String>) {
        let allow_snippet = ctx.req.allow_snippet;
        let followed_by_bang = ctx.followed_by_bang;
        let is_strict_bare_type_pos = ctx.is_strict_bare_type_pos;
        let followed_by_open_angle = ctx.followed_by_open_angle;
        let is_missing_ret_arrow = ctx.site_ctx.is_missing_ret_arrow;
        let in_fn_body = ctx.in_fn_body;
        let before_prefix_trimmed = ctx.before_prefix_trimmed;
        let src = ctx.req.src;
        let byte_offset = ctx.req.byte_offset;
        if !followed_by_bang && matches!(kind, DefKind::MacroRules | DefKind::MacroDef) {
            let (ml, ms) = format_fn_macro_completion(name, allow_snippet, before_win);
            (ml, None, ms)
        } else if is_strict_bare_type_pos
            && !followed_by_open_angle
            && matches!(
                kind,
                DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::TypeAlias
            )
            && sig_has_generics(sig_str)
        {
            let glbl = if is_missing_ret_arrow {
                name.to_owned()
            } else {
                format!("{name}<…>")
            };
            (glbl, None, allow_snippet.then(|| format!("{name}<$0>")))
        } else if kind == DefKind::Fn {
            let (ld, mut ins) = self.detail_and_snippet_for_crate(
                crate_id,
                "fn",
                name,
                sig_str,
                allow_snippet,
                false,
            );
            if let Some(ref s) = ins
                && in_fn_body
                && !sig_str.contains("->")
            {
                let after_all = &src[byte_offset as usize..];
                let after_same = after_all.split('\n').next().unwrap_or("").trim_start();
                let next_non_ws_is_paren =
                    after_all.contains('\n') && after_all.trim_start().starts_with('(');
                if (before_prefix_trimmed.ends_with('{')
                    || before_prefix_trimmed.ends_with(';')
                    || before_prefix_trimmed.ends_with('}'))
                    && !after_same.starts_with(';')
                    && next_non_ws_is_paren
                {
                    let base = s.trim_end_matches("$0");
                    ins = Some(format!("{base};$0"));
                }
            }
            (name.to_owned(), ld, ins)
        } else {
            (name.to_owned(), None, None)
        }
    }

    /// Format a Tier 2/3 FST (exact or fuzzy flyimport) identifier candidate, returning `None`
    /// when a `#[rustc_builtin_macro]` non-function macro must be filtered out.
    fn format_fst_ident_item(
        &self,
        ctx: &FstIdentCandidateCtx<'_>,
        gid: GlobalDefId,
        kind: DefKind,
        name_str: &str,
        attr_cache: &mut AttrCheckCache,
    ) -> Option<(String, Option<String>, Option<String>)> {
        let FstIdentCandidateCtx {
            allow_snippet,
            followed_by_bang,
            in_fn_body,
            src,
            prefix_start,
            byte_offset,
            append_unit_stmt_semi,
            overlay,
            ..
        } = *ctx;
        if matches!(kind, DefKind::MacroRules | DefKind::MacroDef) {
            let before_win_owned = attr_cache.read_before_window_for_shard_def(self, gid);
            if is_rustc_builtin_non_fn_macro(kind, name_str, "", before_win_owned.as_deref()) {
                return None;
            }
            if !followed_by_bang {
                let (ml, ms) = format_fn_macro_completion(
                    name_str,
                    allow_snippet,
                    before_win_owned.as_deref(),
                );
                Some((ml, None, ms))
            } else {
                Some((name_str.to_owned(), None, None))
            }
        } else if kind == DefKind::Fn
            && allow_snippet
            && let Some(di) = self.resolver.def_info(gid, overlay)
        {
            let (ld, mut ins) = self.detail_and_snippet_for_crate(
                gid.crate_id,
                "fn",
                name_str,
                &di.signature,
                allow_snippet,
                false,
            );
            if append_unit_stmt_semi
                && let Some(ref s) = ins
                && in_fn_body
                && !di.signature.contains("->")
            {
                let before_p = src[..prefix_start as usize].trim_end();
                let after_p = src[byte_offset as usize..].trim_start();
                if (before_p.ends_with('{') || before_p.ends_with(';')) && !after_p.starts_with(';')
                {
                    let base = s.trim_end_matches("$0");
                    ins = Some(format!("{base};$0"));
                }
            }
            Some((name_str.to_owned(), ld, ins))
        } else {
            Some((name_str.to_owned(), None, None))
        }
    }

    fn push_enum_glob_variants(
        &self,
        enum_gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        seen_defs: &mut FxHashSet<GlobalDefId>,
        seen_names: &mut FxHashSet<String>,
        items: &mut Vec<CompletionCandidate>,
    ) {
        for vgid in self.resolver.direct_children_fast(enum_gid, overlay) {
            if let Some(vi) = self.resolver.def_info(vgid, overlay)
                && vi.kind == DefKind::Variant
                && !vi.name.is_empty()
                && seen_defs.insert(vgid)
                && seen_names.insert(vi.name.clone())
            {
                items.push(make_candidate_parts(
                    vi.name,
                    "variant",
                    Some(self.world.crate_name(enum_gid.crate_id).to_owned()),
                    None,
                    None,
                    1,
                    Some(vgid),
                ));
            }
        }
    }

    fn emit_use_import_candidate(
        &self,
        ctx: IdentCompleteCtx<'_>,
        scope: (u32, &[String]),
        imp: (&[&str], bool, &str, &str),
        out: &mut UseImportOut<'_>,
    ) {
        let crate_id = ctx.req.crate_id;
        let allow_auto_import = ctx.req.allow_auto_import;
        let allow_snippet = ctx.req.allow_snippet;
        let overlay = ctx.req.overlay;
        let (from_mod, inline_path) = scope;
        let (segs, is_global, alias, local_name) = imp;
        let active_local_names = &mut *out.active_local_names;
        let seen_names = &mut *out.seen_names;
        let seen_defs = &mut *out.seen_defs;
        let items = &mut *out.items;
        let resolved = if !segs.is_empty() {
            self.resolver
                .resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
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
        if allow_auto_import {
            let rkind = resolved
                .and_then(|g| self.resolver.def_info(g, overlay))
                .map(|i| i.kind);
            active_local_names
                .entry(local_name.to_owned())
                .or_default()
                .push((resolved, rkind));
        }
        if !seen_names.insert(local_name.to_owned()) {
            return;
        }
        let def_info = resolved.and_then(|g| self.resolver.def_info(g, overlay));
        let kind_str = def_info
            .as_ref()
            .map(|i| i.kind.as_str().to_owned())
            .unwrap_or_else(|| "struct".to_owned());
        let (label_detail, insert_snippet) = if let Some(ref di) = def_info
            && di.kind == DefKind::Fn
        {
            let target_cid = resolved.map_or(crate_id, |g| g.crate_id);
            let cfg_eval = |e: &str| self.resolver.is_overlay_cfg_active(target_cid, e);
            completion_detail_and_snippet_with_cfg(
                "fn",
                local_name,
                &di.signature,
                allow_snippet,
                false,
                Some(&cfg_eval),
            )
        } else {
            (None, None)
        };
        if let Some(g) = resolved
            && alias.is_empty()
        {
            seen_defs.insert(g);
        }
        items.push(CompletionCandidate {
            label: local_name.to_owned(),
            kind: kind_str,
            detail: resolved.map(|g| self.world.crate_name(g.crate_id).to_owned()),
            label_detail,
            insert_snippet,
            sort_tier: 1,
            def_id: resolved,
            needs_import: false,
            text_edit: None,
        });
    }

    fn try_build_fst_ident_candidate(
        &self,
        ctx: &FstIdentCandidateCtx<'_>,
        crates: &[rsym_store::WorldCrateEntry],
        sym: (&str, GlobalDefId, DefKind),
        attr_cache: &mut AttrCheckCache,
        seen_defs: &mut FxHashSet<GlobalDefId>,
    ) -> Option<CompletionCandidate> {
        let (name_str, mut gid, kind) = sym;
        let cid = gid.crate_id;
        let local_def = gid.local_def;
        if matches!(kind, DefKind::Impl | DefKind::Field)
            || !self.world.crate_reaches(cid, ctx.crate_id)
        {
            return None;
        }
        if let Some(sh) = self.cache.get_shard(cid) {
            let view = sh.view();
            let rec = view.defs().get(local_def as usize)?;
            if let Some(ov) = ctx.overlay
                && let Some(of) = ov.get(cid, rec.file_id)
            {
                if !self.resolver.is_overlay_file_active(of, ctx.overlay) {
                    return None;
                }
                let odef = of.defs.iter().find(|d| {
                    d.parent_overlay.is_none_or(|p| {
                        of.defs
                            .get(p as usize)
                            .is_some_and(|pd| pd.kind == DefKind::Module)
                    }) && d.kind == kind
                        && strip_raw_ident(&d.name) == name_str
                        && (cid == ctx.crate_id || d.vis == Visibility::Pub)
                        && self.resolver.is_overlay_def_cfg_active(of, d)
                })?;
                gid = of.global_def_id(odef.idx);
            } else if ctx
                .overlay
                .is_some_and(|ov| ov.is_file_dirty(cid, rec.file_id))
            {
                return None;
            } else {
                let is_enum_variant = ctx.allow_same_crate_enum_variants
                    && kind == DefKind::Variant
                    && cid == ctx.crate_id
                    && rec.parent_def != u32::MAX
                    && view
                        .defs()
                        .get(rec.parent_def as usize)
                        .is_some_and(|p| unpack_kind(p.kind_flags) == DefKind::Enum);
                let is_assoc_or_member = !is_enum_variant
                    && rec.parent_def != u32::MAX
                    && view
                        .defs()
                        .get(rec.parent_def as usize)
                        .is_some_and(|p| unpack_kind(p.kind_flags) != DefKind::Module);
                if is_assoc_or_member {
                    return None;
                }
                if cid != ctx.crate_id && rsym_store::unpack_vis(rec.kind_flags) != Visibility::Pub
                {
                    return None;
                }
                let (cfg_id, _) = view.def_sig(rec);
                if !self.world.is_cfg_active(cid, cfg_id) {
                    return None;
                }
            }
        } else if cid != ctx.crate_id {
            return None;
        }
        // Anti-leakage: external `#[doc(hidden)]`, external `#[unstable]` on stable crates,
        // and `#[rust_analyzer::completions(ignore_flyimport)]`.
        if attr_cache.is_hidden_or_unstable(
            self,
            ctx.crate_id,
            gid,
            ctx.allow_unstable,
            ctx.overlay,
            true,
        ) || attr_cache.is_flyimport_ignored(self, gid, false, ctx.overlay)
        {
            return None;
        }
        if !seen_defs.insert(gid) {
            return None;
        }
        let c = crates.get(cid as usize)?;
        let sort_tier = if c.is_workspace != 0 {
            2u8
        } else if c.shard_kind == SHARD_KIND_EXTERNAL {
            3u8
        } else {
            4u8
        };
        let cname = self.world.crate_name(cid);
        let (lbl, label_detail, insert_snippet) =
            self.format_fst_ident_item(ctx, gid, kind, name_str, attr_cache)?;
        let in_macro_use_prelude = cid != ctx.crate_id
            && matches!(kind, DefKind::MacroRules | DefKind::MacroDef)
            && self.is_macro_in_extern_macro_use_prelude(ctx.crate_id, gid, name_str, ctx.overlay);
        Some(CompletionCandidate {
            label: lbl,
            kind: kind.as_str().to_owned(),
            detail: Some(cname.to_owned()),
            label_detail,
            insert_snippet,
            sort_tier: if in_macro_use_prelude { 1 } else { sort_tier },
            def_id: Some(gid),
            needs_import: ctx.allow_auto_import
                && !in_macro_use_prelude
                && (ctx.no_prelude || !is_std_prelude_def(cname, kind, name_str, ctx.from_edition)),
            text_edit: None,
        })
    }
}

type ActiveLocalNamesMap = FxHashMap<String, Vec<(Option<GlobalDefId>, Option<DefKind>)>>;

#[derive(Clone, Copy)]
struct FstIdentCandidateCtx<'a> {
    crate_id: u16,
    from_edition: u16,
    no_prelude: bool,
    allow_same_crate_enum_variants: bool,
    allow_unstable: bool,
    allow_snippet: bool,
    allow_auto_import: bool,
    followed_by_bang: bool,
    in_fn_body: bool,
    append_unit_stmt_semi: bool,
    src: &'a str,
    prefix_start: u32,
    byte_offset: u32,
    overlay: Option<&'a DirtyOverlay>,
}
