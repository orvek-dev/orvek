//! Overloaded operator (`..`, `?`, `.await`, index/prefix/binary ops) and conversion method
//! (`.into()`, `.try_into()`, `.parse()`, `.to_string()`) go-to-definition resolution.

use super::*;

impl NavEngine {
    /// Resolve `?` (`TRY_EXPR` -> `Try::branch` / `Option::branch` / `Result::branch`) and
    /// `.await` (`AWAIT_EXPR` -> concrete `impl Future for T::poll` or `Future::poll`).
    pub(super) fn resolve_operator_goto(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<Vec<GlobalDefId>> {
        let tid = find_nav_token_at(tree, byte_offset)?;
        let tok = tree.tokens[tid as usize];
        let sys_ids = self.resolver.sysroot_crate_ids();
        let parent_kind = if tok.parent != u32::MAX {
            Some(tree.nodes[tok.parent as usize].kind)
        } else {
            None
        };
        if matches!(tok.kind, SyntaxKind::DOT2 | SyntaxKind::DOT2EQ)
            && matches!(
                parent_kind,
                Some(SyntaxKind::RANGE_EXPR | SyntaxKind::RANGE_PAT)
            )
        {
            let range_nid = tok.parent;
            let mut has_lhs = false;
            let mut has_rhs = false;
            for ch in tree.child_nodes(range_nid) {
                let cn = &tree.nodes[ch as usize];
                if cn.kind == SyntaxKind::ATTR {
                    continue;
                }
                if cn.byte_end <= tok.byte_start {
                    has_lhs = true;
                } else if cn.byte_start >= tok.byte_end {
                    has_rhs = true;
                }
            }
            let range_name = match (tok.kind, has_lhs, has_rhs) {
                (SyntaxKind::DOT2, true, true) => "Range",
                (SyntaxKind::DOT2, true, false) => "RangeFrom",
                (SyntaxKind::DOT2, false, true) => "RangeTo",
                (SyntaxKind::DOT2, false, false) => "RangeFull",
                (SyntaxKind::DOT2EQ, true, true) => "RangeInclusive",
                (SyntaxKind::DOT2EQ, false, true) => "RangeToInclusive",
                _ => return None,
            };
            // 1. Check sysroot `core` first.
            if let Some(sys_cid) = self.sysroot_core_crate_id() {
                for (cid, ldef, kind) in self.world.lookup_exact_symbol(range_name) {
                    if cid == sys_cid && kind == DefKind::Struct {
                        return Some(vec![GlobalDefId {
                            crate_id: cid,
                            local_def: ldef,
                        }]);
                    }
                }
            }
            // 2. Check `core::ops::<RangeName>` / minicore via resolver & reachable crates.
            if let Some((mod_id, inline_path, enclosing_impl)) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            {
                let hits = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    mod_id,
                    &inline_path,
                    enclosing_impl,
                    &["core", "ops", range_name],
                    false,
                    0,
                    overlay,
                );
                if !hits.is_empty() {
                    return Some(hits);
                }
            }
            let world = self.world();
            for (cid, ldef, kind) in world.lookup_exact_symbol(range_name) {
                if kind == DefKind::Struct
                    && (cid == crate_id || world.crate_reaches(cid, crate_id))
                    && matches!(world.crate_name(cid), "core" | "minicore" | "std")
                {
                    return Some(vec![GlobalDefId {
                        crate_id: cid,
                        local_def: ldef,
                    }]);
                }
            }
            return None;
        }
        if tok.kind == SyntaxKind::QUESTION && parent_kind == Some(SyntaxKind::TRY_EXPR) {
            let inner_node = tree.first_non_attr_child(tok.parent)?;
            let inner_off = tree.nodes[inner_node as usize].byte_start;
            let (mod_id, inline_path, enclosing_impl) =
                self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;

            // 0. If `expr?` converts `Result<_, SrcErr>` into enclosing fn's `Result<_, RetErr>`
            //    via a concrete `impl From<SrcErr> for RetErr { fn from }`, prefer `From::from`!
            let scope = NavScopeCtx {
                crate_id,
                from_mod: mod_id,
                inline_path: &inline_path,
                enclosing_item: enclosing_impl,
                overlay,
            };
            if let Some(from_ids) =
                self.resolve_try_from_conversion_goto(tree, scope, src, tok.parent, inner_node)
            {
                return Some(from_ids);
            }

            let mut recv_head = self
                .analyze_fn_at_scope(
                    tree,
                    crate_id,
                    mod_id,
                    &inline_path,
                    enclosing_impl,
                    src,
                    inner_off,
                    overlay,
                )
                .and_then(|t2| {
                    t2.cursor_expr_ty
                        .as_ref()
                        .and_then(TypeExpr::head_name)
                        .map(str::to_owned)
                });
            // Unit struct literal expression (`Struct?;`) directly resolves its head name.
            if recv_head.is_none()
                && tree.nodes[inner_node as usize].kind == SyntaxKind::PATH_EXPR
                && let Some(path_nid) = tree.find_child(inner_node, SyntaxKind::PATH)
            {
                let (segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
                let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
                for gid in self.resolver.resolve_path_with_overlay(
                    crate_id,
                    mod_id,
                    &inline_path,
                    enclosing_impl,
                    &srefs,
                    is_global,
                    0,
                    overlay,
                ) {
                    if let Some(di) = self.resolver.def_info(gid, overlay)
                        && matches!(di.kind, DefKind::Struct | DefKind::Enum)
                    {
                        recv_head = Some(crate::sig::strip_raw_ident(&di.name).to_owned());
                        break;
                    }
                }
            }
            let recv_head = recv_head?;
            // 1. Check reachable concrete `impl Try for <recv_head> { fn branch }` across workspace + core.
            let mut concrete_branches = Vec::new();
            self.for_each_reachable_impl(crate_id, &recv_head, true, None, |impl_gid, _, hdr| {
                if hdr.trait_head.as_deref() != Some("Try") {
                    return;
                }
                for b in self
                    .resolver
                    .find_direct_child_by_name(impl_gid, "branch", true, overlay)
                {
                    if !concrete_branches.contains(&b) {
                        concrete_branches.push(b);
                    }
                }
            });
            if !concrete_branches.is_empty() {
                return Some(concrete_branches);
            }
            // 2. Fall back to `core::ops::try_trait::Try::branch` when sysroot `core` is indexed.
            return self
                .find_sysroot_core_trait_fn("Try", "branch")
                .map(|g| vec![g]);
        }
        if tok.kind == SyntaxKind::AWAIT_KW && parent_kind == Some(SyntaxKind::AWAIT_EXPR) {
            // 1. Try to infer the awaited expression's concrete Future type via Tier 2 and jump
            //    to its concrete `impl Future for <Type> { fn poll }` when unambiguous!
            let mut is_abstract_future = false;
            if let Some(inner_node) = tree.first_non_attr_child(tok.parent)
                && let Some((mod_id, inline_path, enclosing_impl)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            {
                let probe_off = if tree.nodes[inner_node as usize].kind
                    == SyntaxKind::METHOD_CALL_EXPR
                    && let Some(nr) = tree.find_child(inner_node, SyntaxKind::NAME_REF)
                    && let Some(mtok) = tree.first_ident_tok(nr)
                {
                    tree.tokens[mtok as usize].byte_start
                } else {
                    tree.nodes[inner_node as usize].byte_start
                };
                if let Some(t2) = self.analyze_fn_at_scope(
                    tree,
                    crate_id,
                    mod_id,
                    &inline_path,
                    enclosing_impl,
                    src,
                    probe_off,
                    overlay,
                ) {
                    let awaited_ty =
                        if tree.nodes[inner_node as usize].kind == SyntaxKind::METHOD_CALL_EXPR {
                            t2.cursor_method_ret_ty
                                .as_ref()
                                .or(t2.cursor_expr_ty.as_ref())
                        } else {
                            t2.cursor_expr_ty.as_ref()
                        };
                    if let Some(fut_ty) = awaited_ty
                        && type_expr_is_known(fut_ty)
                    {
                        let peeled = fut_ty.peel_smart_ptr();
                        if peeled.is_impl_trait || peeled.is_dyn_trait {
                            is_abstract_future = true;
                        } else if let Some(fut_head) = peeled.head_name() {
                            if self
                                .lookup_lexical_type_binding(
                                    tree,
                                    crate_id,
                                    src,
                                    byte_offset,
                                    fut_head,
                                )
                                .is_some_and(|b| matches!(b, LexicalTypeBinding::GenericTypeParam))
                            {
                                is_abstract_future = true;
                            }
                            let mut fut_defs: Vec<GlobalDefId> = Vec::new();
                            if !peeled.path.is_empty() {
                                let psegs: Vec<&str> =
                                    peeled.path.iter().map(String::as_str).collect();
                                // Resolve in the Future type's stamped defining scope (`peeled.origin`)
                                // FIRST so a same-name import in the caller (e.g. `use std::future::Ready;`
                                // when awaiting `tower::util::Ready`) never hijacks the target!
                                if let Some((oc, om)) = peeled.origin {
                                    fut_defs = self.resolver.resolve_path_with_overlay(
                                        oc,
                                        om,
                                        &[],
                                        None,
                                        &psegs,
                                        peeled.is_global,
                                        0,
                                        overlay,
                                    );
                                }
                                if fut_defs.is_empty() {
                                    fut_defs = self.resolver.resolve_path_with_overlay(
                                        crate_id,
                                        mod_id,
                                        &inline_path,
                                        enclosing_impl,
                                        &psegs,
                                        peeled.is_global,
                                        0,
                                        overlay,
                                    );
                                }
                            }
                            let fut_owner_crate = fut_defs
                                .first()
                                .map(|d| d.crate_id)
                                .or_else(|| peeled.origin.map(|(cid, _)| cid))
                                .or_else(|| {
                                    t2.cursor_method.as_ref().map(|h| h.method_def.crate_id)
                                });
                            let mut fut_def_files: Vec<(u16, u16)> = fut_defs
                                .iter()
                                .filter_map(|fd| {
                                    let sh = self.cache.get_shard(fd.crate_id)?;
                                    let rec = sh.view().defs().get(fd.local_def as usize)?;
                                    Some((fd.crate_id, rec.file_id))
                                })
                                .collect();
                            let world = self.world();
                            // If `fut_defs` was empty (e.g. `JoinHandle` returned by `tokio::spawn`
                            // in an integration test that did not directly import `JoinHandle`),
                            // collect active `pub` nominal definitions of `fut_head` in reachable
                            // crates so we can disambiguate `join.rs` over private/mock copies!
                            if fut_def_files.is_empty() {
                                for (scid, sldef, skind) in world.lookup_exact_symbol(fut_head) {
                                    if !matches!(skind, DefKind::Struct | DefKind::Enum) {
                                        continue;
                                    }
                                    if scid != crate_id && !world.crate_reaches(scid, crate_id) {
                                        continue;
                                    }
                                    if let Some(fc) = fut_owner_crate
                                        && scid != fc
                                    {
                                        continue;
                                    }
                                    if let Some(sh) = self.cache.get_shard(scid) {
                                        let vw = sh.view();
                                        if let Some(rec) = vw.defs().get(sldef as usize)
                                            && unpack_vis(rec.kind_flags)
                                                == rsym_store::Visibility::Pub
                                            && world.is_cfg_active(scid, vw.def_sig(rec).0)
                                        {
                                            let key = (scid, rec.file_id);
                                            if !fut_def_files.contains(&key) {
                                                fut_def_files.push(key);
                                            }
                                        }
                                    }
                                }
                            }
                            let mut concrete_polls: Vec<GlobalDefId> = Vec::new();
                            self.for_each_reachable_impl(
                                crate_id,
                                fut_head,
                                true,
                                fut_owner_crate,
                                |impl_gid, _, hdr| {
                                    if hdr.trait_head.as_deref() != Some("Future") {
                                        return;
                                    }
                                    for p in self
                                        .resolver
                                        .find_direct_child_by_name(impl_gid, "poll", true, overlay)
                                    {
                                        if !concrete_polls.contains(&p) {
                                            concrete_polls.push(p);
                                        }
                                    }
                                },
                            );
                            if concrete_polls.len() > 1 && !fut_def_files.is_empty() {
                                let same_file: Vec<GlobalDefId> = concrete_polls
                                    .iter()
                                    .copied()
                                    .filter(|p| {
                                        self.cache
                                            .get_shard(p.crate_id)
                                            .and_then(|sh| {
                                                sh.view()
                                                    .defs()
                                                    .get(p.local_def as usize)
                                                    .map(|r| r.file_id)
                                            })
                                            .is_some_and(|fid| {
                                                fut_def_files.contains(&(p.crate_id, fid))
                                            })
                                    })
                                    .collect();
                                if !same_file.is_empty() {
                                    concrete_polls = same_file;
                                }
                            }
                            if concrete_polls.len() > 1
                                && let Some(fc) = fut_owner_crate
                            {
                                let same_owner: Vec<GlobalDefId> = concrete_polls
                                    .iter()
                                    .copied()
                                    .filter(|p| p.crate_id == fc)
                                    .collect();
                                if !same_owner.is_empty() {
                                    concrete_polls = same_owner;
                                }
                            }
                            if let Some(ov) = overlay {
                                for of in ov.all_files() {
                                    if of.crate_id != crate_id
                                        && !world.crate_reaches(of.crate_id, crate_id)
                                    {
                                        continue;
                                    }
                                    for imp in &of.impls {
                                        if imp.trait_head.as_deref() != Some("Future")
                                            || imp.self_type_head != fut_head
                                            || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                                        {
                                            continue;
                                        }
                                        for &cidx in &imp.children {
                                            if let Some(cd) = of.defs.get(cidx as usize)
                                                && cd.kind == DefKind::Fn
                                                && crate::sig::strip_raw_ident(&cd.name) == "poll"
                                            {
                                                let gid = of.global_def_id(cidx);
                                                if !concrete_polls.contains(&gid) {
                                                    concrete_polls.push(gid);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if concrete_polls.len() == 1 {
                                return Some(concrete_polls);
                            }
                            // Check `impl IntoFuture for <fut_head> { type IntoFuture = <InnerFut>; }`
                            // when no direct `impl Future for <fut_head>` exists!
                            if concrete_polls.is_empty()
                                && let Some(into_polls) = self.resolve_into_future_poll(
                                    crate_id,
                                    fut_head,
                                    fut_owner_crate,
                                    overlay,
                                )
                            {
                                return Some(into_polls);
                            }
                        }
                    }
                }
                // Unit struct `PATH_EXPR` directly awaited (e.g. `MyFut.await;` or `Futurable.await;`)
                // when Tier 2 returned no type (e.g. non-async fn or unannotated minicore fixture).
                if !is_abstract_future
                    && tree.nodes[inner_node as usize].kind == SyntaxKind::PATH_EXPR
                    && let Some(path_nid) = tree.find_child(inner_node, SyntaxKind::PATH)
                {
                    let (segs, is_global) =
                        crate::cursor::extract_path_segments(tree, src, path_nid);
                    let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
                    let path_defs = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        mod_id,
                        &inline_path,
                        enclosing_impl,
                        &srefs,
                        is_global,
                        0,
                        overlay,
                    );
                    if let Some(gid) = path_defs.into_iter().find(|&g| {
                        self.resolver
                            .def_kind(g, overlay)
                            .is_some_and(|k| matches!(k, DefKind::Struct | DefKind::Enum))
                    }) && let Some(di) = self.resolver.def_info(gid, overlay)
                    {
                        let head = crate::sig::strip_raw_ident(&di.name);
                        if let Some(polls) = self.resolve_concrete_future_poll_by_head(
                            crate_id,
                            head,
                            Some(gid.crate_id),
                            overlay,
                        ) {
                            return Some(polls);
                        }
                        if let Some(polls) = self.resolve_into_future_poll(
                            crate_id,
                            head,
                            Some(gid.crate_id),
                            overlay,
                        ) {
                            return Some(polls);
                        }
                    }
                }
            }

            // When sysroot `core` is present, ONLY fall back to `core::future::Future::poll` for
            // genuinely abstract futures (`impl Future`, `dyn Future`, or generic `F: Future`).
            // For concrete structs or unknown awaited types, return honest unresolved rather than
            // jumping to the trait declaration instead of the concrete `impl Future::poll`!
            if !is_abstract_future && sys_ids.iter().any(Option::is_some) {
                return None;
            }

            // 2. Fall back to `Future::poll` trait declaration (sysroot `core` or minicore/in-scope).
            if let Some(gid) = self.find_sysroot_core_trait_fn("Future", "poll") {
                return Some(vec![gid]);
            }
            // Workspace / minicore fallback when sysroot `core` isn't indexed (e.g. conformance tests).
            if sys_ids.iter().all(Option::is_none)
                && let Some((mod_id, inline_path, enclosing_impl)) =
                    self.scope_context_at(crate_id, file_id, byte_offset, overlay)
            {
                for path in [
                    &["core", "future", "Future", "poll"][..],
                    &["Future", "poll"][..],
                ] {
                    let hits = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        mod_id,
                        &inline_path,
                        enclosing_impl,
                        path,
                        false,
                        0,
                        overlay,
                    );
                    if !hits.is_empty() {
                        return Some(hits);
                    }
                }
            }
        }

        // Overloaded index (`a[i]`, `a[i] = v`), prefix (`*a`, `-a`, `!a`), and binary
        // (`+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`,
        // compound assign) operators -> resolve to concrete reachable `core::ops::*` / `PartialEq` /
        // `PartialOrd` impl methods!
        let ast = NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        };
        if matches!(tok.kind, SyntaxKind::L_BRACK | SyntaxKind::R_BRACK)
            && parent_kind == Some(SyntaxKind::INDEX_EXPR)
        {
            return self.resolve_index_op_goto(ast, tok.parent);
        }
        if matches!(
            tok.kind,
            SyntaxKind::STAR | SyntaxKind::MINUS | SyntaxKind::BANG
        ) && parent_kind == Some(SyntaxKind::PREFIX_EXPR)
        {
            return self.resolve_prefix_op_goto(ast, tok.kind, tok.parent);
        }
        if parent_kind == Some(SyntaxKind::BIN_EXPR)
            && let Some(op_hits) = self.resolve_bin_op_goto(ast, tok.kind, tok.parent)
        {
            return Some(op_hits);
        }
        None
    }

    fn resolve_concrete_future_poll_by_head(
        &self,
        crate_id: u16,
        fut_head: &str,
        fut_owner_crate: Option<u16>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<Vec<GlobalDefId>> {
        let mut concrete_polls: Vec<GlobalDefId> = Vec::new();
        self.for_each_reachable_impl(
            crate_id,
            fut_head,
            true,
            fut_owner_crate,
            |impl_gid, _, hdr| {
                if hdr.trait_head.as_deref() != Some("Future") {
                    return;
                }
                for p in self
                    .resolver
                    .find_direct_child_by_name(impl_gid, "poll", true, overlay)
                {
                    if !concrete_polls.contains(&p) {
                        concrete_polls.push(p);
                    }
                }
            },
        );
        (concrete_polls.len() == 1).then_some(concrete_polls)
    }

    fn resolve_into_future_poll(
        &self,
        crate_id: u16,
        self_head: &str,
        owner_crate: Option<u16>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<Vec<GlobalDefId>> {
        match self.try_for_each_reachable_impl(
            crate_id,
            self_head,
            true,
            None,
            |impl_gid, _, hdr| {
                if hdr.trait_head.as_deref() != Some("IntoFuture") {
                    return std::ops::ControlFlow::Continue(());
                }
                for child in self.resolver.def_children(impl_gid, overlay) {
                    if let Some(ci) = self.resolver.def_info(child, overlay)
                        && ci.kind == DefKind::TypeAlias
                        && crate::sig::strip_raw_ident(&ci.name) == "IntoFuture"
                        && let Some((_, rhs)) = ci.signature.split_once('=')
                        && let Some(inner_ty) = crate::sig::parse_type_expr(rhs.trim())
                        && let Some(inner_head) = inner_ty.head_name()
                        && let Some(polls) = self.resolve_concrete_future_poll_by_head(
                            crate_id,
                            inner_head,
                            owner_crate.or(Some(impl_gid.crate_id)),
                            overlay,
                        )
                    {
                        return std::ops::ControlFlow::Break(polls);
                    }
                }
                std::ops::ControlFlow::Continue(())
            },
        ) {
            std::ops::ControlFlow::Break(polls) => Some(polls),
            std::ops::ControlFlow::Continue(()) => None,
        }
    }

    /// True if `ids` is empty or resolves only to the standard conversion trait method
    /// (`Into::into`, `TryInto::try_into`, `str::parse`, `ToString::to_string`).
    pub(super) fn is_conversion_trait_or_empty(
        &self,
        ids: &[GlobalDefId],
        method_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if ids.is_empty() {
            return true;
        }
        let expected_owner = match method_name {
            "into" => "Into",
            "try_into" => "TryInto",
            "to_string" => "ToString",
            "parse" => "str",
            _ => return false,
        };
        ids.iter().all(|&gid| {
            self.resolver
                .def_info(gid, overlay)
                .and_then(|di| di.parent_def)
                .and_then(|pid| self.resolver.def_info(pid, overlay))
                .is_some_and(|pi| {
                    pi.name == expected_owner
                        || (pi.kind == DefKind::Impl
                            && parse_impl_header(&pi.signature).trait_head.as_deref()
                                == Some(expected_owner))
                        || (method_name == "parse"
                            && pi.kind == DefKind::Impl
                            && parse_impl_header(&pi.signature).self_type_head == "str")
                })
        })
    }

    /// Redirect `.into()` / `.try_into()` / `.parse()` / `.to_string()` to the concrete
    /// reachable `From::from` / `TryFrom::try_from` / `FromStr::from_str` / `Display::fmt` impl.
    pub(super) fn resolve_conversion_method_goto(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        method_name: &str,
    ) -> Option<Vec<GlobalDefId>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let tid = tree.find_token_at(byte_offset)?;
        let mcall = tree
            .ancestors(tree.tokens[tid as usize].parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::METHOD_CALL_EXPR)?;
        let recv_nid = tree.first_non_attr_child(mcall)?;
        let (mod_id, inline_path, enclosing_impl) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;

        let scope = NavScopeCtx {
            crate_id,
            from_mod: mod_id,
            inline_path: &inline_path,
            enclosing_item: enclosing_impl,
            overlay,
        };
        let recv_head = self.infer_expr_head_type(tree, scope, src, recv_nid);

        if method_name == "to_string" {
            let src_head = recv_head?;
            return self.find_trait_impl_method_for_type(
                crate_id, "Display", "fmt", &src_head, None, overlay,
            );
        }

        // Determine expected destination type from turbofish `::<Dst>`, enclosing `let x: Dst = ...`,
        // or enclosing `fn ... -> Dst` return type.
        let mut expected_ty = extract_method_call_turbofish_ty(tree, src, mcall)
            .or_else(|| extract_expected_type_for_expr(tree, src, mcall))?;
        if matches!(method_name, "try_into" | "parse")
            && expected_ty.head_name() == Some("Result")
            && let Some(ok_ty) = expected_ty.args.first()
        {
            expected_ty = ok_ty.clone();
        }
        let dst_head = expected_ty.peel_smart_ptr().head_name()?.to_owned();
        if dst_head.is_empty() || dst_head == "_" {
            return None;
        }
        match method_name {
            "into" => self.find_trait_impl_method_for_type(
                crate_id,
                "From",
                "from",
                &dst_head,
                recv_head.as_deref(),
                overlay,
            ),
            "try_into" => self.find_trait_impl_method_for_type(
                crate_id,
                "TryFrom",
                "try_from",
                &dst_head,
                recv_head.as_deref(),
                overlay,
            ),
            "parse" => self.find_trait_impl_method_for_type(
                crate_id, "FromStr", "from_str", &dst_head, None, overlay,
            ),
            _ => None,
        }
    }

    /// Resolve `?` on `Result<_, SrcErr>` inside a function returning `Result<_, RetErr>` to
    /// concrete reachable `impl From<SrcErr> for RetErr { fn from }` when `SrcErr != RetErr`.
    fn resolve_try_from_conversion_goto(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        try_nid: u32,
        inner_node: u32,
    ) -> Option<Vec<GlobalDefId>> {
        let NavScopeCtx {
            crate_id,
            from_mod: mod_id,
            inline_path,
            enclosing_item: enclosing_impl,
            overlay,
        } = scope;
        // 1. Extract enclosing fn's return error type `RetErr` from `-> Result<_, RetErr>`.
        let fn_nid = tree.enclosing_fn(try_nid)?;
        let ret_nid = tree.find_child(fn_nid, SyntaxKind::RET_TYPE)?;
        let ret_txt = tree.node_text(src, ret_nid).trim();
        let ret_ty = crate::sig::parse_type_expr(ret_txt.strip_prefix("->").unwrap_or(ret_txt))?;
        if ret_ty.head_name() != Some("Result") || ret_ty.args.len() < 2 {
            return None;
        }
        let ret_err = ret_ty.args[1].peel_smart_ptr().head_name()?.to_owned();
        if ret_err.is_empty() || ret_err == "_" {
            return None;
        }

        // 2. Extract source error type `SrcErr` from `Err(Foo)?` or Tier 2 `Result<_, SrcErr>`.
        let mut src_err: Option<String> = None;
        if tree.nodes[inner_node as usize].kind == SyntaxKind::CALL_EXPR
            && let Some(callee) = tree.first_non_attr_child(inner_node)
            && tree.node_text(src, callee).trim().ends_with("Err")
            && let Some(al) = tree.find_child(inner_node, SyntaxKind::ARG_LIST)
            && let Some(arg0) = tree.first_non_attr_child(al)
        {
            src_err = self.infer_expr_head_type(tree, scope, src, arg0);
        }
        if src_err.is_none() {
            let inner_off = tree.nodes[inner_node as usize].byte_start;
            if let Some(t2) = self.analyze_fn_at_scope(
                tree,
                crate_id,
                mod_id,
                inline_path,
                enclosing_impl,
                src,
                inner_off,
                overlay,
            ) && let Some(ref ety) = t2.cursor_expr_ty
                && ety.head_name() == Some("Result")
                && ety.args.len() >= 2
            {
                src_err = ety.args[1].peel_smart_ptr().head_name().map(str::to_owned);
            }
        }
        let src_err = src_err?;
        if src_err == ret_err || src_err.is_empty() || src_err == "_" {
            return None;
        }
        self.find_trait_impl_method_for_type(
            crate_id,
            "From",
            "from",
            &ret_err,
            Some(&src_err),
            overlay,
        )
    }

    fn resolve_index_op_goto(
        &self,
        ast: NavAstCtx<'_>,
        index_nid: u32,
    ) -> Option<Vec<GlobalDefId>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let mut exprs = tree
            .child_nodes(index_nid)
            .filter(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR);
        let base_nid = exprs.next()?;
        let idx_nid = exprs.next();
        let (mod_id, inline_path, enclosing_impl) = self.scope_context_at(
            crate_id,
            file_id,
            tree.nodes[index_nid as usize].byte_start,
            overlay,
        )?;
        let scope = NavScopeCtx {
            crate_id,
            from_mod: mod_id,
            inline_path: &inline_path,
            enclosing_item: enclosing_impl,
            overlay,
        };
        let base_head = self.infer_expr_head_type(tree, scope, src, base_nid)?;
        let idx_head = idx_nid.and_then(|n| self.infer_expr_head_type(tree, scope, src, n));
        let is_mut = is_expr_in_mut_place(tree, index_nid);
        if is_mut
            && let Some(hits) = self.find_trait_impl_method_for_type(
                crate_id,
                "IndexMut",
                "index_mut",
                &base_head,
                idx_head.as_deref(),
                overlay,
            )
        {
            return Some(hits);
        }
        self.find_trait_impl_method_for_type(
            crate_id,
            "Index",
            "index",
            &base_head,
            idx_head.as_deref(),
            overlay,
        )
    }

    fn resolve_prefix_op_goto(
        &self,
        ast: NavAstCtx<'_>,
        op_kind: SyntaxKind,
        prefix_nid: u32,
    ) -> Option<Vec<GlobalDefId>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let inner_nid = tree.first_non_attr_child(prefix_nid)?;
        let (mod_id, inline_path, enclosing_impl) = self.scope_context_at(
            crate_id,
            file_id,
            tree.nodes[prefix_nid as usize].byte_start,
            overlay,
        )?;
        let scope = NavScopeCtx {
            crate_id,
            from_mod: mod_id,
            inline_path: &inline_path,
            enclosing_item: enclosing_impl,
            overlay,
        };
        let inner_head = self.infer_expr_head_type(tree, scope, src, inner_nid)?;
        match op_kind {
            SyntaxKind::STAR => {
                if is_expr_in_mut_place(tree, prefix_nid)
                    && let Some(hits) = self.find_trait_impl_method_for_type(
                        crate_id,
                        "DerefMut",
                        "deref_mut",
                        &inner_head,
                        None,
                        overlay,
                    )
                {
                    return Some(hits);
                }
                self.find_trait_impl_method_for_type(
                    crate_id,
                    "Deref",
                    "deref",
                    &inner_head,
                    None,
                    overlay,
                )
            }
            SyntaxKind::MINUS => self.find_trait_impl_method_for_type(
                crate_id,
                "Neg",
                "neg",
                &inner_head,
                None,
                overlay,
            ),
            SyntaxKind::BANG => self.find_trait_impl_method_for_type(
                crate_id,
                "Not",
                "not",
                &inner_head,
                None,
                overlay,
            ),
            _ => None,
        }
    }

    fn resolve_bin_op_goto(
        &self,
        ast: NavAstCtx<'_>,
        op_kind: SyntaxKind,
        bin_nid: u32,
    ) -> Option<Vec<GlobalDefId>> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let (trait_name, primary_method, fallback_method) = match op_kind {
            SyntaxKind::PLUS => ("Add", "add", None),
            SyntaxKind::MINUS => ("Sub", "sub", None),
            SyntaxKind::STAR => ("Mul", "mul", None),
            SyntaxKind::SLASH => ("Div", "div", None),
            SyntaxKind::PERCENT => ("Rem", "rem", None),
            SyntaxKind::AMP => ("BitAnd", "bitand", None),
            SyntaxKind::PIPE => ("BitOr", "bitor", None),
            SyntaxKind::CARET => ("BitXor", "bitxor", None),
            SyntaxKind::SHL => ("Shl", "shl", None),
            SyntaxKind::SHR => ("Shr", "shr", None),
            SyntaxKind::PLUSEQ => ("AddAssign", "add_assign", None),
            SyntaxKind::MINUSEQ => ("SubAssign", "sub_assign", None),
            SyntaxKind::STAREQ => ("MulAssign", "mul_assign", None),
            SyntaxKind::SLASHEQ => ("DivAssign", "div_assign", None),
            SyntaxKind::PERCENTEQ => ("RemAssign", "rem_assign", None),
            SyntaxKind::AMPEQ => ("BitAndAssign", "bitand_assign", None),
            SyntaxKind::PIPEEQ => ("BitOrAssign", "bitor_assign", None),
            SyntaxKind::CARETEQ => ("BitXorAssign", "bitxor_assign", None),
            SyntaxKind::SHLEQ => ("ShlAssign", "shl_assign", None),
            SyntaxKind::SHREQ => ("ShrAssign", "shr_assign", None),
            SyntaxKind::EQ2 => ("PartialEq", "eq", None),
            SyntaxKind::NEQ => ("PartialEq", "ne", Some("eq")),
            SyntaxKind::L_ANGLE => ("PartialOrd", "lt", Some("partial_cmp")),
            SyntaxKind::LTEQ => ("PartialOrd", "le", Some("partial_cmp")),
            SyntaxKind::R_ANGLE => ("PartialOrd", "gt", Some("partial_cmp")),
            SyntaxKind::GTEQ => ("PartialOrd", "ge", Some("partial_cmp")),
            _ => return None,
        };
        let mut exprs = tree
            .child_nodes(bin_nid)
            .filter(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR);
        let lhs_nid = exprs.next()?;
        let rhs_nid = exprs.next();
        let (mod_id, inline_path, enclosing_impl) = self.scope_context_at(
            crate_id,
            file_id,
            tree.nodes[bin_nid as usize].byte_start,
            overlay,
        )?;
        let scope = NavScopeCtx {
            crate_id,
            from_mod: mod_id,
            inline_path: &inline_path,
            enclosing_item: enclosing_impl,
            overlay,
        };
        let lhs_head = self.infer_expr_head_type(tree, scope, src, lhs_nid)?;
        let rhs_head = rhs_nid.and_then(|n| self.infer_expr_head_type(tree, scope, src, n));
        if let Some(hits) = self.find_trait_impl_method_for_type(
            crate_id,
            trait_name,
            primary_method,
            &lhs_head,
            rhs_head.as_deref(),
            overlay,
        ) {
            return Some(hits);
        }
        if let Some(fb) = fallback_method {
            return self.find_trait_impl_method_for_type(
                crate_id,
                trait_name,
                fb,
                &lhs_head,
                rhs_head.as_deref(),
                overlay,
            );
        }
        None
    }

    /// Infer the `TypeExpr` of an arbitrary expression node (`a`, `self.inner.undo_log`, `f.foo()`,
    /// `&expr`, `(expr)`), probing field/method `NAME_REF` tokens accurately when `expr_nid` is a
    /// `FIELD_EXPR` or `METHOD_CALL_EXPR`.
    fn infer_expr_type_expr(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        expr_nid: u32,
    ) -> Option<TypeExpr> {
        let mut cur = expr_nid;
        while matches!(
            tree.nodes[cur as usize].kind,
            SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR
        ) {
            if let Some(next) = tree.first_non_attr_child(cur) {
                cur = next;
            } else {
                break;
            }
        }
        let kind = tree.nodes[cur as usize].kind;
        let probe_off = match kind {
            SyntaxKind::FIELD_EXPR | SyntaxKind::METHOD_CALL_EXPR => tree
                .find_child(cur, SyntaxKind::NAME_REF)
                .map(|nr| tree.nodes[nr as usize].byte_start)
                .unwrap_or_else(|| tree.nodes[cur as usize].byte_start),
            _ => tree.nodes[cur as usize].byte_start,
        };
        let t2 = self.analyze_fn_at_scope(
            tree,
            scope.crate_id,
            scope.from_mod,
            scope.inline_path,
            scope.enclosing_item,
            src,
            probe_off,
            scope.overlay,
        )?;
        match kind {
            SyntaxKind::FIELD_EXPR => t2
                .cursor_field
                .as_ref()
                .map(|(_, ty)| ty.clone())
                .or_else(|| {
                    t2.cursor_tuple_field
                        .as_ref()
                        .map(|(_, _, _, ty)| ty.clone())
                })
                .or(t2.cursor_expr_ty),
            SyntaxKind::METHOD_CALL_EXPR => t2.cursor_method_ret_ty.or(t2.cursor_expr_ty),
            _ => t2
                .cursor_local
                .as_ref()
                .map(|(_, ty, _, _)| ty.clone())
                .or_else(|| t2.cursor_field.as_ref().map(|(_, ty)| ty.clone()))
                .or(t2.cursor_method_ret_ty)
                .or(t2.cursor_expr_ty),
        }
    }

    /// Infer the nominal/primitive head type name of an expression node (`a`, `Struct`, `0usize`,
    /// `[1, 2, 3]`, `&foo`, `fn_call()`), combining Tier 2 with fast literal & unit-struct fallbacks.
    pub(super) fn infer_expr_head_type(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        expr_nid: u32,
    ) -> Option<String> {
        let mut cur = expr_nid;
        while matches!(
            tree.nodes[cur as usize].kind,
            SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR
        ) {
            if let Some(next) = tree.first_non_attr_child(cur) {
                cur = next;
            } else {
                break;
            }
        }
        let kind = tree.nodes[cur as usize].kind;
        // Fast literal suffix check (`0usize`, `0i32`, `0i64`, `"abc"`, `true`).
        if kind == SyntaxKind::LITERAL {
            let txt = tree.node_text(src, cur).trim();
            if txt == "true" || txt == "false" {
                return Some("bool".to_owned());
            }
            if txt.starts_with('"') || txt.starts_with("r#") || txt.starts_with("r\"") {
                return Some("str".to_owned());
            }
            if txt.starts_with('\'') {
                return Some("char".to_owned());
            }
            if let Some(suf) = crate::std_tables::parse_numeric_literal_suffix(txt) {
                return Some(suf.to_owned());
            }
        }
        if let Some(ty) = self.infer_expr_type_expr(tree, scope, src, cur)
            && let Some(h) = ty.peel_smart_ptr().head_name()
            && !h.is_empty()
            && h != "_"
            && h != "{unknown}"
        {
            return Some(h.to_owned());
        }
        // Unit struct literal (`Struct`, `Foo`): resolve path directly.
        if kind == SyntaxKind::PATH_EXPR
            && let Some(p) = tree.find_child(cur, SyntaxKind::PATH)
        {
            let (segs, is_g) = crate::cursor::extract_path_segments(tree, src, p);
            let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
            for gid in self.resolver.resolve_path_with_overlay(
                scope.crate_id,
                scope.from_mod,
                scope.inline_path,
                scope.enclosing_item,
                &srefs,
                is_g,
                0,
                scope.overlay,
            ) {
                if let Some(di) = self.resolver.def_info(gid, scope.overlay)
                    && matches!(di.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                {
                    return Some(crate::sig::strip_raw_ident(&di.name).to_owned());
                }
            }
        }
        if kind == SyntaxKind::RECORD_EXPR
            && let Some(p) = tree.find_child(cur, SyntaxKind::PATH)
        {
            let (segs, _) = crate::cursor::extract_path_segments(tree, src, p);
            if let Some(last) = segs.last() {
                return Some(last.clone());
            }
        }
        None
    }

    /// Resolve a UFCS trait method call `Trait::<Args>::method(recv, ...)` directly to the
    /// concrete overriding `impl Trait for ConcreteRecv { fn method }` when `method` takes `self`,
    /// `recv` infers to a concrete non-generic type, and a unique reachable impl overrides it.
    /// Defaulted trait methods, 0-self static trait functions, and generic receivers stay on the
    /// trait declaration.
    pub(super) fn resolve_ufcs_trait_method_call_goto(
        &self,
        ast: NavAstCtx<'_>,
        byte_offset: u32,
        trait_method_gid: GlobalDefId,
    ) -> Option<GlobalDefId> {
        let NavAstCtx {
            tree,
            crate_id,
            file_id,
            src,
            overlay,
        } = ast;
        let minfo = self.resolver.def_info(trait_method_gid, overlay)?;
        if minfo.kind != DefKind::Fn {
            return None;
        }
        let parent_trait_gid = minfo.parent_def?;
        let tinfo = self.resolver.def_info(parent_trait_gid, overlay)?;
        if tinfo.kind != DefKind::Trait {
            return None;
        }
        let trait_name = crate::sig::strip_raw_ident(&tinfo.name);
        let method_name = crate::sig::strip_raw_ident(&minfo.name);

        let tid = tree.find_token_at(byte_offset)?;
        let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
        let pe_pos = ancs
            .iter()
            .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_EXPR)?;
        let path_expr_nid = ancs[pe_pos];
        let call_nid = *ancs.get(pe_pos + 1)?;
        if tree.nodes[call_nid as usize].kind != SyntaxKind::CALL_EXPR
            || tree.first_non_attr_child(call_nid) != Some(path_expr_nid)
        {
            return None;
        }

        let (mod_id, inline_path, enclosing_impl) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;

        let (recv_ty, expect_ref, expect_mut, check_offset) = if minfo.has_self_param {
            let arg_list_nid = tree.find_child(call_nid, SyntaxKind::ARG_LIST)?;
            let arg0_nid = tree
                .child_nodes(arg_list_nid)
                .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR)?;
            let scope = NavScopeCtx {
                crate_id,
                from_mod: mod_id,
                inline_path: &inline_path,
                enclosing_item: enclosing_impl,
                overlay,
            };
            let raw_recv_ty = self.infer_expr_type_expr(tree, scope, src, arg0_nid)?;
            let mut recv_ty = raw_recv_ty.clone();
            while matches!(
                recv_ty.effective_outer_wrapper(),
                crate::sig::OuterWrapper::SharedRef | crate::sig::OuterWrapper::MutableRef
            ) {
                recv_ty = recv_ty.peel_one_wrapper();
            }
            // For `self: Pin<&mut Self>` / `self: Pin<&Self>` UFCS calls (`Write::poll_shutdown(pin, cx)`),
            // peel one `Pin<&mut _>` / `Pin<&_>` layer to recover `Self`.
            if has_pin_ref_self_receiver(&minfo.signature)
                && recv_ty.head_name() == Some("Pin")
                && recv_ty.args.len() == 1
                && matches!(
                    recv_ty.args[0].effective_outer_wrapper(),
                    crate::sig::OuterWrapper::SharedRef | crate::sig::OuterWrapper::MutableRef
                )
            {
                recv_ty = recv_ty.args[0].peel_one_wrapper();
            }
            (
                recv_ty,
                false,
                false,
                tree.nodes[arg0_nid as usize].byte_start,
            )
        } else {
            // 0-self static trait calls returning `Self` / `Result<Self, _>` / `Option<Self>`
            // (e.g. `let s: &str = Decode::<Postgres>::decode(value)?;`, `log_settings: Default::default(),`):
            // infer concrete `Self` from explicit `LET_STMT` type annotation or `RECORD_EXPR_FIELD`.
            let fsig = crate::sig::parse_fn_sig(&minfo.signature);
            let ret_ty = fsig.ret_ty?;
            let returns_self = ret_ty.head_name() == Some("Self");
            let ret_wrapper: Option<&str> = if returns_self {
                None
            } else if let Some(rh) = ret_ty.head_name()
                && matches!(rh, "Result" | "Option" | "Poll" | "Box" | "Arc" | "Rc")
                && ret_ty
                    .args
                    .first()
                    .and_then(|a| a.head_name())
                    .is_some_and(|ah| ah == "Self")
            {
                Some(rh)
            } else {
                return None;
            };
            let mut expr_nid = call_nid;
            let mut unwrapped_try = false;
            loop {
                let p = tree.nodes[expr_nid as usize].parent;
                if p == u32::MAX {
                    break;
                }
                match tree.nodes[p as usize].kind {
                    SyntaxKind::TRY_EXPR => {
                        unwrapped_try = true;
                        expr_nid = p;
                    }
                    SyntaxKind::PAREN_EXPR | SyntaxKind::AWAIT_EXPR => {
                        expr_nid = p;
                    }
                    _ => break,
                }
            }
            let parent_nid = tree.nodes[expr_nid as usize].parent;
            if parent_nid == u32::MAX {
                return None;
            }
            let mut expected_ty = match tree.nodes[parent_nid as usize].kind {
                SyntaxKind::LET_STMT => {
                    tree.nodes[parent_nid as usize]
                        .children
                        .iter()
                        .find_map(|ch| match *ch {
                            crate::syntax_tree::Child::Node(cn)
                                if matches!(
                                    tree.nodes[cn as usize].kind,
                                    SyntaxKind::PATH_TYPE
                                        | SyntaxKind::REF_TYPE
                                        | SyntaxKind::SLICE_TYPE
                                        | SyntaxKind::ARRAY_TYPE
                                        | SyntaxKind::TUPLE_TYPE
                                        | SyntaxKind::PTR_TYPE
                                ) =>
                            {
                                crate::sig::parse_type_expr(tree.node_text(src, cn))
                            }
                            _ => None,
                        })?
                }
                SyntaxKind::RECORD_EXPR_FIELD => {
                    let field_name = tree
                        .find_child(parent_nid, SyntaxKind::NAME_REF)
                        .map(|nr| crate::sig::strip_raw_ident(tree.node_text(src, nr).trim()))?;
                    let flist = tree.nodes[parent_nid as usize].parent;
                    let rec = (flist != u32::MAX
                        && tree.nodes[flist as usize].kind == SyntaxKind::RECORD_EXPR_FIELD_LIST)
                        .then(|| tree.nodes[flist as usize].parent)
                        .filter(|&r| {
                            r != u32::MAX && tree.nodes[r as usize].kind == SyntaxKind::RECORD_EXPR
                        })?;
                    let path_nid = tree.find_child(rec, SyntaxKind::PATH)?;
                    let (psegs, pis_global) =
                        crate::cursor::extract_path_segments(tree, src, path_nid);
                    let struct_gid = if psegs.len() == 1 && !pis_global && psegs[0] == "Self" {
                        enclosing_impl
                            .and_then(|eid| {
                                self.resolver.def_info(
                                    GlobalDefId {
                                        crate_id,
                                        local_def: eid,
                                    },
                                    overlay,
                                )
                            })
                            .and_then(|einfo| {
                                let hdr = crate::sig::parse_impl_header(&einfo.signature);
                                let srefs: Vec<&str> =
                                    hdr.self_type_path.iter().map(String::as_str).collect();
                                if srefs.is_empty() {
                                    return None;
                                }
                                self.resolver
                                    .resolve_path_with_overlay(
                                        crate_id,
                                        mod_id,
                                        &inline_path,
                                        None,
                                        &srefs,
                                        hdr.self_type_is_global,
                                        0,
                                        overlay,
                                    )
                                    .into_iter()
                                    .next()
                            })
                    } else {
                        let srefs: Vec<&str> = psegs.iter().map(String::as_str).collect();
                        self.resolver
                            .resolve_path_with_overlay(
                                crate_id,
                                mod_id,
                                &inline_path,
                                enclosing_impl,
                                &srefs,
                                pis_global,
                                0,
                                overlay,
                            )
                            .into_iter()
                            .next()
                    }?;
                    let concrete_struct = self
                        .resolver
                        .unwrap_type_alias_with_overlay(struct_gid, 0, overlay);
                    let field_gid = self
                        .resolver
                        .find_direct_child_by_name(concrete_struct, field_name, false, overlay)
                        .into_iter()
                        .find(|&c| self.resolver.def_kind(c, overlay) == Some(DefKind::Field))?;
                    let finfo = self.resolver.def_info(field_gid, overlay)?;
                    crate::sig::parse_field_type(&finfo.signature)?
                }
                _ => return None,
            };
            if !unwrapped_try
                && let Some(rw) = ret_wrapper
                && expected_ty.head_name() == Some(rw)
                && let Some(inner) = expected_ty.args.first().cloned()
            {
                expected_ty = inner;
            }
            let is_ref = expected_ty.is_ref;
            let is_mut = expected_ty.is_mut_ref;
            (expected_ty, is_ref, is_mut, byte_offset)
        };
        if recv_ty.is_impl_trait || recv_ty.is_dyn_trait || recv_ty.path.is_empty() {
            return None;
        }
        let recv_head = recv_ty.head_name()?;
        if recv_head.is_empty() || recv_head == "_" || recv_head == "{unknown}" {
            return None;
        }
        if matches!(
            self.lookup_lexical_type_binding(tree, crate_id, src, check_offset, recv_head,),
            Some(LexicalTypeBinding::GenericTypeParam | LexicalTypeBinding::GenericConstParam)
        ) {
            return None;
        }

        // Optional turbofish first type arg on the trait path (`UndoLogs::<UndoLog<'db>>::...`)
        // to disambiguate multiple `impl Trait<Arg> for Recv` blocks.
        let turbofish_arg_head = extract_path_turbofish_first_ty_head(tree, src, path_expr_nid);
        let world = self.world();
        let mut exact_arg_hits: Vec<GlobalDefId> = Vec::new();
        let mut generic_arg_hits: Vec<GlobalDefId> = Vec::new();
        let mut any_hits: Vec<GlobalDefId> = Vec::new();

        let classify_and_push = |isig: &str,
                                 child: GlobalDefId,
                                 exact: &mut Vec<GlobalDefId>,
                                 generic: &mut Vec<GlobalDefId>,
                                 any: &mut Vec<GlobalDefId>| {
            if let Some(ref want) = turbofish_arg_head {
                let full = parse_full_impl(isig);
                if let Some(tr_ty) = full.trait_ty {
                    if tr_ty
                        .args
                        .iter()
                        .any(|a| a.peel_smart_ptr().head_name() == Some(want.as_str()))
                    {
                        if !exact.contains(&child) {
                            exact.push(child);
                        }
                    } else if tr_ty.args.iter().any(|a| {
                        a.peel_smart_ptr().head_name().is_some_and(|ah| {
                            full.generics.type_params.iter().any(|gp| gp.name == ah)
                        })
                    }) && !generic.contains(&child)
                    {
                        generic.push(child);
                    }
                }
            }
            if !any.contains(&child) {
                any.push(child);
            }
        };

        self.for_each_reachable_impl(crate_id, recv_head, true, None, |impl_gid, isig, hdr| {
            if hdr.trait_head.as_deref() != Some(trait_name) {
                return;
            }
            let impl_is_ref = hdr.self_type_display.trim_start().starts_with('&');
            if impl_is_ref != expect_ref {
                return;
            }
            if expect_ref
                && crate::sig::parse_type_expr(&hdr.self_type_display)
                    .is_some_and(|t| t.is_mut_ref != expect_mut)
            {
                return;
            }
            if impl_gid.crate_id != parent_trait_gid.crate_id
                && !world.crate_reaches(parent_trait_gid.crate_id, impl_gid.crate_id)
            {
                return;
            }
            for ch in self.resolver.find_direct_child_by_name(
                impl_gid,
                method_name,
                minfo.has_self_param,
                overlay,
            ) {
                classify_and_push(
                    isig,
                    ch,
                    &mut exact_arg_hits,
                    &mut generic_arg_hits,
                    &mut any_hits,
                );
            }
        });
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id != crate_id && !world.crate_reaches(of.crate_id, crate_id) {
                    continue;
                }
                if of.crate_id != parent_trait_gid.crate_id
                    && !world.crate_reaches(parent_trait_gid.crate_id, of.crate_id)
                {
                    continue;
                }
                for imp in &of.impls {
                    if imp.trait_head.as_deref() != Some(trait_name)
                        || imp.self_type_head != recv_head
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && crate::sig::strip_raw_ident(&cd.name) == method_name
                        {
                            classify_and_push(
                                &imp.signature,
                                of.global_def_id(cidx),
                                &mut exact_arg_hits,
                                &mut generic_arg_hits,
                                &mut any_hits,
                            );
                        }
                    }
                }
            }
        }

        if exact_arg_hits.len() == 1 {
            return Some(exact_arg_hits[0]);
        }
        if generic_arg_hits.len() == 1 {
            return Some(generic_arg_hits[0]);
        }
        (any_hits.len() == 1).then(|| any_hits[0])
    }

    /// Enforce Rust `self: Pin<&mut Self>` / `self: Pin<&Self>` receiver soundness when a
    /// method probe hit `impl<...> Trait for Pin<...>`.
    ///
    /// A method taking `self: Pin<&mut Self>` on `impl<P> Trait for Pin<P>` actually requires
    /// `self: Pin<&mut Pin<P>>` (double `Pin`). Calling `.poll_*(...)` on a single
    /// `Pin<&mut Inner>` receiver (where `Inner` is not `Pin<...>`, e.g. `Pin<&mut P::Target>`
    /// from `pin_as_deref_mut(self)` inside `impl<P> Write for Pin<P>`) binds `Self = Inner`
    /// and therefore dispatches to `<Inner as Trait>::method` (or the trait declaration when
    /// `Inner` is abstract/associated/generic) — never recursively to `impl<P> Trait for Pin<P>`.
    pub(super) fn refine_pin_self_method_hit(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        byte_offset: u32,
        hit: &tier2::MethodProbeHit,
        overlay: Option<&DirtyOverlay>,
    ) -> GlobalDefId {
        let m_gid = hit.method_def;
        let Some(minfo) = self.resolver.def_info(m_gid, overlay) else {
            return m_gid;
        };
        if minfo.kind != DefKind::Fn || !has_pin_ref_self_receiver(&minfo.signature) {
            return m_gid;
        }
        let Some(parent_impl_gid) = minfo.parent_def else {
            return m_gid;
        };
        let Some(pinfo) = self.resolver.def_info(parent_impl_gid, overlay) else {
            return m_gid;
        };
        if pinfo.kind != DefKind::Impl {
            return m_gid;
        }
        let hdr = parse_impl_header(&pinfo.signature);
        let Some(trait_head) = hdr.trait_head.as_deref() else {
            return m_gid;
        };
        if hdr.self_type_head != "Pin" {
            return m_gid;
        }

        let mut recv = hit.receiver_step_ty.clone();
        while matches!(
            recv.effective_outer_wrapper(),
            crate::sig::OuterWrapper::SharedRef | crate::sig::OuterWrapper::MutableRef
        ) {
            recv = recv.peel_one_wrapper();
        }
        if recv.head_name() != Some("Pin") || recv.args.len() != 1 {
            return m_gid;
        }
        if !matches!(
            recv.args[0].effective_outer_wrapper(),
            crate::sig::OuterWrapper::SharedRef | crate::sig::OuterWrapper::MutableRef
        ) {
            return m_gid;
        }

        // Peel exactly one `&` / `&mut` layer inside `Pin<...>` to recover `Self`.
        let self_ty = recv.args[0].peel_one_wrapper();
        if !self_ty.is_ref && !self_ty.is_raw_ptr && self_ty.head_name() == Some("Pin") {
            // Genuine double `Pin` (`Pin<&mut Pin<P>>`) -> `impl<P> Trait for Pin<P>` is valid!
            return m_gid;
        }

        let Some(trait_item_gid) = self
            .resolver
            .resolve_trait_item_for_impl_item(m_gid, overlay)
        else {
            return m_gid;
        };
        let method_name = crate::sig::strip_raw_ident(&minfo.name);

        // If `Self` is a concrete non-generic, non-associated type (e.g. `Pin<&mut MyWriter>`),
        // prefer its unique concrete `impl Trait for MyWriter { fn method }` over the trait decl.
        if !self_ty.is_ref
            && !self_ty.is_raw_ptr
            && !self_ty.is_impl_trait
            && !self_ty.is_dyn_trait
            && self_ty.path.len() == 1
            && let Some(self_head) = self_ty.head_name()
            && !self_head.is_empty()
            && self_head != "_"
            && self_head != "{unknown}"
            && !matches!(
                self.lookup_lexical_type_binding(tree, crate_id, src, byte_offset, self_head),
                Some(LexicalTypeBinding::GenericTypeParam | LexicalTypeBinding::GenericConstParam)
            )
        {
            let world = self.world();
            let trait_crate = hit
                .trait_def
                .map(|g| g.crate_id)
                .unwrap_or(trait_item_gid.crate_id);
            let mut concrete_hits: Vec<GlobalDefId> = Vec::new();
            self.for_each_reachable_impl(crate_id, self_head, true, None, |impl_gid, _, ihdr| {
                if ihdr.trait_head.as_deref() != Some(trait_head)
                    || ihdr.self_type_display.trim_start().starts_with('&')
                {
                    return;
                }
                if impl_gid.crate_id != trait_crate
                    && !world.crate_reaches(trait_crate, impl_gid.crate_id)
                {
                    return;
                }
                for ch in
                    self.resolver
                        .find_direct_child_by_name(impl_gid, method_name, true, overlay)
                {
                    if !concrete_hits.contains(&ch) {
                        concrete_hits.push(ch);
                    }
                }
            });
            if concrete_hits.len() == 1 {
                return concrete_hits[0];
            }
        }

        trait_item_gid
    }

    /// Find reachable concrete `impl <trait_name>[<<arg0_head>>] for <self_head> { fn <method_name> }`,
    /// disambiguating multiple trait impls by `arg0_head` (e.g. `Add` default `Self` vs `Add<usize>`,
    /// or `From<A> for B` vs generic `impl<T> From<T> for A`).
    fn find_trait_impl_method_for_type(
        &self,
        crate_id: u16,
        trait_name: &str,
        method_name: &str,
        self_head: &str,
        arg0_head: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<Vec<GlobalDefId>> {
        let world = self.world();
        let mut exact_arg_hits: Vec<GlobalDefId> = Vec::new();
        let mut generic_arg_hits: Vec<GlobalDefId> = Vec::new();
        let mut any_hits: Vec<GlobalDefId> = Vec::new();

        let classify_and_push = |sig: &str,
                                 child: GlobalDefId,
                                 exact_arg_hits: &mut Vec<GlobalDefId>,
                                 generic_arg_hits: &mut Vec<GlobalDefId>,
                                 any_hits: &mut Vec<GlobalDefId>| {
            let fimpl = parse_full_impl(sig);
            let trait_arg0 = fimpl
                .trait_ty
                .as_ref()
                .and_then(|t| t.args.first())
                .and_then(|t| t.peel_smart_ptr().head_name());
            if let Some(want_arg) = arg0_head {
                if let Some(ta) = trait_arg0 {
                    if ta == want_arg {
                        if !exact_arg_hits.contains(&child) {
                            exact_arg_hits.push(child);
                        }
                    } else if fimpl.generics.type_params.iter().any(|tp| tp.name == ta)
                        && !generic_arg_hits.contains(&child)
                    {
                        generic_arg_hits.push(child);
                    }
                } else if want_arg == self_head {
                    // Default RHS = Self (e.g. `impl Add for S` matches `S + S`, `impl PartialEq for Foo`).
                    if !exact_arg_hits.contains(&child) {
                        exact_arg_hits.push(child);
                    }
                }
            }
            if !any_hits.contains(&child) {
                any_hits.push(child);
            }
        };

        self.for_each_reachable_impl(crate_id, self_head, true, None, |impl_gid, isig, hdr| {
            if hdr.trait_head.as_deref() != Some(trait_name)
                || hdr.self_type_display.trim_start().starts_with('&')
            {
                return;
            }
            for ch in self
                .resolver
                .find_direct_child_by_name(impl_gid, method_name, true, overlay)
            {
                classify_and_push(
                    isig,
                    ch,
                    &mut exact_arg_hits,
                    &mut generic_arg_hits,
                    &mut any_hits,
                );
            }
        });
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id != crate_id && !world.crate_reaches(of.crate_id, crate_id) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.trait_head.as_deref() != Some(trait_name)
                        || imp.self_type_head != self_head
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && crate::sig::strip_raw_ident(&cd.name) == method_name
                        {
                            let gid = of.global_def_id(cidx);
                            classify_and_push(
                                &imp.signature,
                                gid,
                                &mut exact_arg_hits,
                                &mut generic_arg_hits,
                                &mut any_hits,
                            );
                        }
                    }
                }
            }
        }

        if !exact_arg_hits.is_empty() {
            return Some(exact_arg_hits);
        }
        if !generic_arg_hits.is_empty() {
            return Some(generic_arg_hits);
        }
        if any_hits.len() == 1 {
            return Some(any_hits);
        }
        None
    }

    /// Infer the head type name of the first call argument of the `CALL_EXPR` owning `byte_offset`
    /// (used to disambiguate `usize::f(0i32)` vs `usize::f(0i64)` across multiple trait impls).
    pub(super) fn infer_first_call_arg_head_at(
        &self,
        tree: &SyntaxTree,
        scope: NavScopeCtx<'_>,
        src: &str,
        byte_offset: u32,
    ) -> Option<String> {
        let tid = tree.find_token_at(byte_offset)?;
        let call_nid = tree
            .ancestors(tree.tokens[tid as usize].parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)?;
        let al = tree.find_child(call_nid, SyntaxKind::ARG_LIST)?;
        let arg0 = tree.first_non_attr_child(al)?;
        self.infer_expr_head_type(tree, scope, src, arg0)
    }
}

/// True when `expr_nid` sits in a mutable place (LHS of `=`/`+=`/... assignment, or `&mut expr`).
fn is_expr_in_mut_place(tree: &SyntaxTree, expr_nid: u32) -> bool {
    let mut cur = expr_nid;
    for _ in 0..4 {
        let parent = tree.nodes[cur as usize].parent;
        if parent == u32::MAX {
            return false;
        }
        match tree.nodes[parent as usize].kind {
            SyntaxKind::PAREN_EXPR => {
                cur = parent;
            }
            SyntaxKind::REF_EXPR => {
                return tree.nodes[parent as usize].children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::MUT_KW)
                });
            }
            SyntaxKind::BIN_EXPR => {
                let is_assign = tree.nodes[parent as usize].children.iter().any(|ch| {
                    matches!(
                        *ch,
                        Child::Tok(t)
                            if matches!(
                                tree.tokens[t as usize].kind,
                                SyntaxKind::EQ
                                    | SyntaxKind::PLUSEQ
                                    | SyntaxKind::MINUSEQ
                                    | SyntaxKind::STAREQ
                                    | SyntaxKind::SLASHEQ
                                    | SyntaxKind::PERCENTEQ
                                    | SyntaxKind::AMPEQ
                                    | SyntaxKind::PIPEEQ
                                    | SyntaxKind::CARETEQ
                                    | SyntaxKind::SHLEQ
                                    | SyntaxKind::SHREQ
                            )
                    )
                });
                if is_assign {
                    // Must be the LHS (first expression child of BIN_EXPR).
                    return tree.first_non_attr_child(parent) == Some(cur);
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

/// Return `true` when `sig` is a method whose first parameter is an explicit pinned-reference
/// receiver (`self: Pin<&mut Self>` / `self: Pin<&Self>`, including qualified `core::pin::Pin`
/// or `std::pin::Pin`).
fn has_pin_ref_self_receiver(sig: &str) -> bool {
    let Some(open_p) = sig.find('(') else {
        return false;
    };
    let Some(close_p) = find_matching_delim(sig, open_p, b'(', b')') else {
        return false;
    };
    let params = &sig[open_p + 1..close_p];
    let first = split_top_level_csv(params)
        .into_iter()
        .next()
        .unwrap_or("")
        .trim();
    let Some((lhs, rhs)) = first.split_once(':') else {
        return false;
    };
    let lhs_clean = lhs.trim().strip_prefix("mut ").unwrap_or(lhs.trim()).trim();
    if lhs_clean != "self" {
        return false;
    }
    let Some(ty) = crate::sig::parse_type_expr(rhs.trim()) else {
        return false;
    };
    ty.head_name() == Some("Pin")
        && ty.args.len() == 1
        && matches!(
            ty.args[0].effective_outer_wrapper(),
            crate::sig::OuterWrapper::SharedRef | crate::sig::OuterWrapper::MutableRef
        )
        && ty.args[0].peel_one_wrapper().head_name() == Some("Self")
}

/// Extract the head type name of the first generic type argument on a qualified trait path
/// expression (e.g. `UndoLogs::<UndoLog<'db>>::num_open_snapshots` -> `Some("UndoLog")`).
fn extract_path_turbofish_first_ty_head(
    tree: &SyntaxTree,
    src: &str,
    path_expr_nid: u32,
) -> Option<String> {
    let outer_path = tree.find_child(path_expr_nid, SyntaxKind::PATH)?;
    let qual_path = tree.find_child(outer_path, SyntaxKind::PATH)?;
    let qual_seg = tree.find_child(qual_path, SyntaxKind::PATH_SEGMENT)?;
    let gal = tree.find_child(qual_seg, SyntaxKind::GENERIC_ARG_LIST)?;
    let targ = tree.find_child(gal, SyntaxKind::TYPE_ARG)?;
    let ty = crate::sig::parse_type_expr(tree.node_text(src, targ).trim())?;
    ty.peel_smart_ptr()
        .head_name()
        .filter(|h| !h.is_empty() && *h != "_")
        .map(str::to_owned)
}

/// Extract turbofish type arg (`expr.parse::<T>()`) from a `METHOD_CALL_EXPR`.
fn extract_method_call_turbofish_ty(
    tree: &SyntaxTree,
    src: &str,
    mcall_nid: u32,
) -> Option<TypeExpr> {
    let gal = tree.find_child(mcall_nid, SyntaxKind::GENERIC_ARG_LIST)?;
    let targ = tree.find_child(gal, SyntaxKind::TYPE_ARG)?;
    let txt = tree.node_text(src, targ).trim();
    if txt.is_empty() {
        return None;
    }
    crate::sig::parse_type_expr(txt)
}

/// Extract expected type for an expression from enclosing `let x: Ty = <expr>;` or fn return type.
fn extract_expected_type_for_expr(tree: &SyntaxTree, src: &str, expr_nid: u32) -> Option<TypeExpr> {
    for anc in tree.ancestors(expr_nid) {
        let k = tree.nodes[anc as usize].kind;
        if k == SyntaxKind::LET_STMT {
            let mut seen_colon = false;
            for &ch in &tree.nodes[anc as usize].children {
                match ch {
                    Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::COLON => {
                        seen_colon = true;
                    }
                    Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::EQ => break,
                    Child::Node(cid) if seen_colon => {
                        let txt = tree.node_text(src, cid).trim();
                        if !txt.is_empty() {
                            return crate::sig::parse_type_expr(txt);
                        }
                    }
                    _ => {}
                }
            }
            return None;
        }
        if k == SyntaxKind::FN {
            if let Some(rn) = tree.find_child(anc, SyntaxKind::RET_TYPE) {
                let raw = tree.node_text(src, rn).trim();
                let ty_s = raw.strip_prefix("->").unwrap_or(raw).trim();
                if !ty_s.is_empty() {
                    return crate::sig::parse_type_expr(ty_s);
                }
            }
            return None;
        }
    }
    None
}
