//! Implementation discovery (`find_impls*`, trait overrides, block-local impls) and workspace
//! symbol search / target resolution (`search_symbols*`, `resolve_symbol_target`).

use super::*;

#[derive(Default, Clone, Copy)]
pub(crate) struct TraitItemOverrideOpts {
    pub workspace_only: bool,
    pub allow_inactive_cfg: bool,
    pub check_ws_file_cfg: bool,
}

impl NavEngine {
    pub fn find_impls(&self, query: &str, filter: ImplFilter, limit: usize) -> Vec<ImplInfo> {
        self.find_impls_with_overlay(query, filter, limit, None)
    }

    pub fn find_impls_with_overlay(
        &self,
        query: &str,
        filter: ImplFilter,
        limit: usize,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<ImplInfo> {
        self.find_impls_for_target(query, filter, None, limit, overlay)
    }

    pub fn find_impls_for_target(
        &self,
        query: &str,
        filter: ImplFilter,
        target_def: Option<GlobalDefId>,
        limit: usize,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<ImplInfo> {
        let mut loc_cache = EphemeralLineCache::default();
        self.find_impls_for_target_cancel_cache(
            query,
            filter,
            target_def,
            limit,
            overlay,
            None,
            &mut loc_cache,
        )
    }

    /// Find all concrete overriding `impl Trait for Type { fn item }` definitions matching
    /// `(trait_gid, trait_name, item_name, item_kind)` across both live `DirtyOverlay` and indexed
    /// `world.ridx` impls. Shared by `textDocument/implementation`, trait-decl `find_refs`, and
    /// `documentHighlight`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_trait_item_override_defs(
        &self,
        trait_gid: GlobalDefId,
        trait_name: &str,
        item_name: &str,
        item_kind: DefKind,
        limit: usize,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
    ) -> Vec<(GlobalDefId, String)> {
        self.find_trait_item_override_defs_opts(
            trait_gid,
            trait_name,
            item_name,
            item_kind,
            limit,
            TraitItemOverrideOpts::default(),
            overlay,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_trait_item_override_defs_opts(
        &self,
        trait_gid: GlobalDefId,
        trait_name: &str,
        item_name: &str,
        item_kind: DefKind,
        limit: usize,
        opts: TraitItemOverrideOpts,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
    ) -> Vec<(GlobalDefId, String)> {
        let head = crate::sig::strip_raw_ident(trait_name);
        let target_item = crate::sig::strip_raw_ident(item_name);
        if head.is_empty() || target_item.is_empty() {
            return Vec::new();
        }
        let crates = self.world.crates();
        let mut out: Vec<(GlobalDefId, String)> = Vec::new();
        let mut seen: FxHashSet<GlobalDefId> = FxHashSet::default();

        // 1. Live DirtyOverlay trait impls first (shadowing dirty files' disk shard impls).
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return out;
                }
                if (opts.workspace_only
                    && !crates
                        .get(of.crate_id as usize)
                        .is_some_and(|c| c.is_workspace != 0))
                    || !self.world.crate_reaches(trait_gid.crate_id, of.crate_id)
                    || !self.resolver.is_overlay_file_active(of, overlay)
                {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.trait_head.as_deref() != Some(head)
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    if let Some(ref tpath) = imp.trait_path {
                        let inline_p = of
                            .defs
                            .get(imp.overlay_def_idx as usize)
                            .map(|d| d.inline_mod_path.as_slice())
                            .unwrap_or(&[]);
                        let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                        let resolved = self.resolver.resolve_path_with_overlay(
                            of.crate_id,
                            of.owning_mod,
                            inline_p,
                            None,
                            &segs,
                            imp.trait_is_global,
                            0,
                            overlay,
                        );
                        if !resolved.is_empty() && !resolved.contains(&trait_gid) {
                            continue;
                        }
                    }
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == item_kind
                            && crate::sig::strip_raw_ident(&cd.name) == target_item
                            && self
                                .resolver
                                .is_overlay_cfg_active(of.crate_id, of.def_cfg_expr(cd.idx))
                        {
                            let gid = of.global_def_id(cidx);
                            if seen.insert(gid) {
                                out.push((gid, imp.self_type_head.clone()));
                                if limit > 0 && out.len() >= limit {
                                    return out;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Indexed `world.ridx` trait impls (skipping DirtyOverlay-shadowed files).
        let key = hash64_str(head);
        let mut seen_impls: FxHashSet<(u16, u32)> = FxHashSet::default();
        for &rec in self.world.impls_for_trait(key) {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let crate_id = rec.crate_idx();
            if opts.workspace_only
                && !crates
                    .get(crate_id as usize)
                    .is_some_and(|c| c.is_workspace != 0)
            {
                continue;
            }
            let impl_idx = rec.local_def_id();
            if !self.world.is_cfg_active(crate_id, rec.cfg_id())
                || !self.world.crate_reaches(trait_gid.crate_id, crate_id)
                || !seen_impls.insert((crate_id, impl_idx))
            {
                continue;
            }
            let Some(shard) = self.cache.get_shard(crate_id) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let Some(idef) = defs.get(impl_idx as usize) else {
                continue;
            };
            if unpack_kind(idef.kind_flags) != DefKind::Impl {
                continue;
            }
            if overlay.is_some_and(|ov| ov.is_file_dirty(crate_id, idef.file_id)) {
                continue;
            }
            let (def_cfg, sig_text) = view.def_sig(idef);
            if !opts.allow_inactive_cfg
                && (!self.world.is_cfg_active(crate_id, def_cfg)
                    || (opts.check_ws_file_cfg
                        && !self.is_ws_file_cfg_active(crate_id, Some(idef.file_id))))
            {
                continue;
            }
            let hdr = parse_impl_header(sig_text);
            if let Some(ref th) = hdr.trait_head
                && th != head
            {
                continue;
            }
            if let Some(ref tpath) = hdr.trait_path {
                let imod = Resolver::def_owner_mod_fast(&view, impl_idx);
                let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                let resolved = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    imod,
                    &[],
                    None,
                    &segs,
                    hdr.trait_is_global,
                    0,
                    overlay,
                );
                if !resolved.is_empty() && !resolved.contains(&trait_gid) {
                    continue;
                }
            }
            let self_type = if !hdr.self_type_display.is_empty() {
                hdr.self_type_display
            } else {
                view.def_name(idef).to_owned()
            };
            let impl_gid = GlobalDefId {
                crate_id,
                local_def: impl_idx,
            };
            for child in self.resolver.direct_children_fast(impl_gid, overlay) {
                if let Some(ci) = self.resolver.def_info(child, overlay)
                    && ci.kind == item_kind
                    && crate::sig::strip_raw_ident(&ci.name) == target_item
                    && seen.insert(child)
                {
                    out.push((child, self_type.clone()));
                    if limit > 0 && out.len() >= limit {
                        return out;
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_impls_for_target_cancel_cache(
        &self,
        query: &str,
        filter: ImplFilter,
        target_def: Option<GlobalDefId>,
        limit: usize,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<ImplInfo> {
        let head = parse_query_head(query);
        if head.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Vec::new();
        }
        let key = hash64_str(head);

        let mut out = Vec::new();
        let mut seen_sigs: FxHashSet<(String, u32, String)> = FxHashSet::default();

        // 0. Include live unsaved `DirtyOverlay` impls!
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if let Some(td) = target_def
                    && !self.world.crate_reaches(td.crate_id, of.crate_id)
                {
                    continue;
                }
                if !self.resolver.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for imp in &of.impls {
                    if !self.resolver.is_overlay_impl_cfg_active(of, imp) {
                        continue;
                    }
                    let matches_trait = matches!(filter, ImplFilter::ForTrait | ImplFilter::All)
                        && imp.trait_head.as_deref() == Some(head);
                    let matches_self = matches!(filter, ImplFilter::ForType | ImplFilter::All)
                        && imp.self_type_head == head
                        && (query.trim_start().starts_with('&')
                            || !imp.self_type_display.trim_start().starts_with('&'));
                    if matches_trait || matches_self {
                        if let Some(td) = target_def {
                            let inline_p = of
                                .defs
                                .get(imp.overlay_def_idx as usize)
                                .map(|d| d.inline_mod_path.as_slice())
                                .unwrap_or(&[]);
                            if matches_trait && let Some(ref tpath) = imp.trait_path {
                                let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                                let resolved = self.resolver.resolve_path_with_overlay(
                                    of.crate_id,
                                    of.owning_mod,
                                    inline_p,
                                    None,
                                    &segs,
                                    imp.trait_is_global,
                                    0,
                                    overlay,
                                );
                                if !resolved.is_empty() && !resolved.contains(&td) {
                                    continue;
                                }
                            } else if matches_self && imp.is_inherent && of.crate_id != td.crate_id
                            {
                                continue;
                            }
                        }
                        let info = of.to_impl_info(imp);
                        if seen_sigs.insert((
                            info.location.file.clone(),
                            info.location.byte_start,
                            info.signature.clone(),
                        )) {
                            out.push(info);
                        }
                    }
                }
            }
        }

        let mut records: Vec<(rsym_store::ImplRecord, bool)> = Vec::new();
        let mut seen: FxHashSet<(u64, u64)> = FxHashSet::default();
        let mut derive_cache: DeriveCache = FxHashMap::default();

        if matches!(filter, ImplFilter::ForTrait | ImplFilter::All) {
            for &rec in self.world.impls_for_trait(key) {
                if seen.insert((rec.impl_def_id, rec.trait_key)) {
                    records.push((rec, true));
                }
            }
        }
        if matches!(filter, ImplFilter::ForType | ImplFilter::All) {
            // Use Tier 2 `rustc_next_trait_solver` for concrete `where`-clause & blanket impl
            // (`impl<T: Bound> Trait for T`) matching!
            let tier2_matched = tier2::filter_and_match_impls_for_type(
                &self.resolver,
                overlay,
                query,
                target_def,
                limit,
                cancel,
            );
            for (cid, ldef, trait_key, _is_blanket) in tier2_matched {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return out;
                }
                let Some(shard) = self.cache.get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let Some(def) = view.defs().get(ldef as usize) else {
                    continue;
                };
                let (def_cfg, sig_text) = view.def_sig(def);
                if !self.world.is_cfg_active(cid, def_cfg) {
                    continue;
                }
                let kind = unpack_kind(def.kind_flags);
                let crate_name = self.world.crate_name(cid).to_owned();
                let file_path = view.file_path(def.file_id);
                let location = loc_cache.format_location(file_path, def.span_start, def.span_len);
                let info = if kind == DefKind::Impl {
                    let hdr = parse_impl_header(sig_text);
                    if !query.trim_start().starts_with('&')
                        && hdr.self_type_display.trim_start().starts_with('&')
                    {
                        continue;
                    }
                    let is_inherent = hdr.trait_head.is_none();
                    let trait_name = if is_inherent {
                        None
                    } else {
                        hdr.trait_display.or(hdr.trait_head)
                    };
                    let self_type = if !hdr.self_type_display.is_empty() {
                        hdr.self_type_display
                    } else {
                        view.def_name(def).to_owned()
                    };
                    let signature = if !sig_text.is_empty() {
                        sig_text.to_owned()
                    } else if let Some(ref tr) = trait_name {
                        format!("impl {tr} for {self_type}")
                    } else {
                        format!("impl {self_type}")
                    };
                    ImplInfo {
                        crate_name,
                        signature,
                        trait_name,
                        self_type,
                        is_inherent,
                        location,
                    }
                } else {
                    let self_type = view.def_name(def).to_owned();
                    let Some((tr, derive_span)) = resolve_derived_trait_name(
                        loc_cache,
                        &mut derive_cache,
                        file_path,
                        def.span_start,
                        def.span_len,
                        trait_key,
                    ) else {
                        continue;
                    };
                    let derive_loc = if let Some((ds, de)) = derive_span {
                        loc_cache.format_location(file_path, ds, de.saturating_sub(ds))
                    } else {
                        location
                    };
                    ImplInfo {
                        crate_name,
                        signature: format!("impl {tr} for {self_type} /* derived */"),
                        trait_name: Some(tr),
                        self_type,
                        is_inherent: false,
                        location: derive_loc,
                    }
                };
                if seen_sigs.insert((
                    info.location.file.clone(),
                    info.location.byte_start,
                    info.signature.clone(),
                )) {
                    out.push(info);
                    if limit > 0 && out.len() >= limit {
                        return out;
                    }
                }
            }
            if filter == ImplFilter::ForType {
                return out;
            }
        }

        let mut derived_out: Vec<ImplInfo> = Vec::new();
        for (rec, matched_via_trait) in records {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            if limit > 0 && out.len() >= limit {
                break;
            }
            let crate_id = rec.crate_idx();
            if !self.world.is_cfg_active(crate_id, rec.cfg_id()) {
                continue;
            }
            let Some(shard) = self.cache.get_shard(crate_id) else {
                continue;
            };
            let view = shard.view();
            let Some(def) = view.defs().get(rec.local_def_id() as usize) else {
                continue;
            };
            let (def_cfg, sig_text) = view.def_sig(def);
            if !self.world.is_cfg_active(crate_id, def_cfg) {
                continue;
            }

            let is_inherent = rec.trait_key == 0;
            let kind = unpack_kind(def.kind_flags);
            let is_derived = kind != DefKind::Impl;
            if is_derived && limit > 0 && out.len() + derived_out.len() >= limit {
                continue;
            }
            let crate_name = self.world.crate_name(crate_id).to_owned();
            let file_path = view.file_path(def.file_id);
            let location = loc_cache.format_location(file_path, def.span_start, def.span_len);

            let info = if !is_derived {
                let hdr = parse_impl_header(sig_text);
                // Guard against hash collisions when signature text is available.
                if matched_via_trait {
                    if let Some(ref th) = hdr.trait_head
                        && th != head
                    {
                        continue;
                    }
                    if let Some(td) = target_def {
                        if !self.world.crate_reaches(td.crate_id, crate_id) {
                            continue;
                        }
                        if let Some(ref tpath) = hdr.trait_path {
                            let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                            let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                            let resolved = self.resolver.resolve_path_with_overlay(
                                crate_id,
                                imod,
                                &[],
                                None,
                                &segs,
                                hdr.trait_is_global,
                                0,
                                overlay,
                            );
                            if !resolved.is_empty() && !resolved.contains(&td) {
                                continue;
                            }
                        }
                    }
                } else if !hdr.self_type_head.is_empty() && hdr.self_type_head != head {
                    continue;
                }

                let trait_name = if is_inherent {
                    None
                } else {
                    hdr.trait_display.or(hdr.trait_head)
                };
                let self_type = if !hdr.self_type_display.is_empty() {
                    hdr.self_type_display
                } else {
                    view.def_name(def).to_owned()
                };
                let signature = if !sig_text.is_empty() {
                    sig_text.to_owned()
                } else if let Some(ref tr) = trait_name {
                    format!("impl {tr} for {self_type}")
                } else {
                    format!("impl {self_type}")
                };

                ImplInfo {
                    crate_name,
                    signature,
                    trait_name,
                    self_type,
                    is_inherent,
                    location,
                }
            } else {
                // Synthesized `#[derive(...)]` impl pointing to the struct/enum definition.
                if matched_via_trait
                    && let Some(td) = target_def
                    && !self.world.crate_reaches(td.crate_id, crate_id)
                {
                    continue;
                }
                let self_type = view.def_name(def).to_owned();
                if !matched_via_trait && self_type != head {
                    continue;
                }
                // Require the struct/enum's actual `#[derive(...)]` list (or std fallback) to
                // match `rec.trait_key` so indirect L1 cold-start supertrait stubs (e.g.
                // `#[derive(Parser)] -> FromArgMatches`, `#[derive(Reflect)] -> TypePath`) stay
                // available for Tier 2 method/bound resolution without flooding `impls <Trait>`.
                let (trait_name, derive_span) = if is_inherent {
                    (None, None)
                } else {
                    match resolve_derived_trait_name(
                        loc_cache,
                        &mut derive_cache,
                        file_path,
                        def.span_start,
                        def.span_len,
                        rec.trait_key,
                    ) {
                        Some((tr, s)) if !matched_via_trait || tr == head => (Some(tr), s),
                        _ => (None, None),
                    }
                };
                if !is_inherent && trait_name.is_none() {
                    continue;
                }
                let derive_loc = if let Some((ds, de)) = derive_span {
                    loc_cache.format_location(file_path, ds, de.saturating_sub(ds))
                } else {
                    location
                };
                let signature = if let Some(ref tr) = trait_name {
                    format!("impl {tr} for {self_type} /* derived */")
                } else {
                    format!("impl {self_type}")
                };
                ImplInfo {
                    crate_name,
                    signature,
                    trait_name,
                    self_type,
                    is_inherent,
                    location: derive_loc,
                }
            };

            if seen_sigs.insert((
                info.location.file.clone(),
                info.location.byte_start,
                info.signature.clone(),
            )) {
                if is_derived {
                    derived_out.push(info);
                } else {
                    out.push(info);
                }
            }
        }

        if !derived_out.is_empty() {
            if limit > 0 {
                let rem = limit.saturating_sub(out.len());
                out.extend(derived_out.into_iter().take(rem));
            } else {
                out.extend(derived_out);
            }
        }

        out
    }

    // ========================================================================
    // 4. Symbol Search (Zero-Copy `fst::Map` Prefix + Bounded Workspace Fuzzy)
    // ========================================================================

    pub fn search_symbols(
        &self,
        query: &str,
        workspace_only: bool,
        limit: usize,
    ) -> Vec<SymbolHit> {
        self.search_symbols_with_overlay_cancel(query, workspace_only, limit, None, None)
    }

    /// Workspace symbol search supporting:
    /// - Live `DirtyOverlay` definitions (shadowing stale disk shard defs in dirty files),
    /// - Qualified module queries (`foo::helper`, `geo::Point`),
    /// - Accurate `container_name` (enclosing struct/enum/trait/impl/module),
    /// - Fast O(log N) FST prefix path + bounded cancellable workspace-first camelCase /
    ///   case-insensitive / subsequence fallback (zero second resident index!).
    pub fn search_symbols_with_overlay_cancel(
        &self,
        query: &str,
        workspace_only: bool,
        limit: usize,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
    ) -> Vec<SymbolHit> {
        let trimmed = query.trim();
        if trimmed.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Vec::new();
        }
        // Reject invalid punctuation/whitespace queries like `"Point #"`.
        if trimmed
            .chars()
            .any(|c| !(c.is_alphanumeric() || c == '_' || c == ':'))
        {
            return Vec::new();
        }
        let parts: Vec<&str> = trimmed.split("::").collect();
        let sym_query = *parts.last().unwrap_or(&"");
        if sym_query.is_empty() {
            return Vec::new();
        }
        let path_filter: Vec<&str> = parts[..parts.len() - 1]
            .iter()
            .copied()
            .filter(|s| !s.is_empty() && *s != "crate")
            .collect();
        if parts.len() > 1 && path_filter.is_empty() {
            return Vec::new();
        }

        let map = self.world.sym_fst();
        let crates = self.world.crates();
        let cap_collect = if limit == 0 {
            usize::MAX
        } else {
            limit.saturating_mul(4).max(64)
        };
        let mut ws_hits: Vec<(u8, SymbolHit)> = Vec::new();
        let mut ext_hits: Vec<(u8, SymbolHit)> = Vec::new();
        let mut seen_defs: FxHashSet<(u16, u32)> = FxHashSet::default();
        let mut loc_cache = EphemeralLineCache::default();

        // Pass 0: Live `DirtyOverlay` definitions (shadowing stale disk defs from dirty files!).
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                let is_ws = crates
                    .get(of.crate_id as usize)
                    .is_some_and(|c| c.is_workspace != 0);
                if (workspace_only && !is_ws) || !self.resolver.is_overlay_file_active(of, overlay)
                {
                    continue;
                }
                let crate_name = self.world.crate_name(of.crate_id);
                let line_idx = LineIndex::new(&of.src);
                for od in &of.defs {
                    if od.kind == DefKind::Impl || od.name.is_empty() {
                        continue;
                    }
                    if !self.resolver.is_overlay_def_cfg_active(of, od) {
                        continue;
                    }
                    let Some(score) = match_symbol_score(&od.name, sym_query) else {
                        continue;
                    };
                    if !path_filter.is_empty() {
                        let mut m_segs: Vec<&str> = vec![crate_name];
                        for s in of.base_module_path.split("::") {
                            if !s.is_empty() && s != "crate" {
                                m_segs.push(s);
                            }
                        }
                        for s in &od.inline_mod_path {
                            m_segs.push(s.as_str());
                        }
                        if !mod_segs_match_filter(&m_segs, &path_filter) {
                            continue;
                        }
                    }
                    let container_name = od
                        .parent_overlay
                        .and_then(|pi| of.defs.get(pi as usize))
                        .and_then(|p| {
                            if p.kind == DefKind::Impl {
                                let hdr = parse_impl_header(&p.signature);
                                (!hdr.self_type_head.is_empty()).then_some(hdr.self_type_head)
                            } else {
                                (!p.name.is_empty()).then(|| p.name.clone())
                            }
                        })
                        .or_else(|| {
                            od.inline_mod_path.last().cloned().or_else(|| {
                                of.base_module_path
                                    .rsplit("::")
                                    .next()
                                    .filter(|s| !s.is_empty() && *s != "crate")
                                    .map(str::to_owned)
                            })
                        })
                        .or_else(|| Some(crate_name.to_owned()));
                    let (line, col) = line_idx.line_col(od.span_start);
                    let (end_line, end_col) =
                        line_idx.line_col(od.span_start.saturating_add(od.span_len));
                    let gid = of.global_def_id(od.idx);
                    if !seen_defs.insert((gid.crate_id, gid.local_def)) {
                        continue;
                    }
                    let hit = SymbolHit {
                        crate_id: gid.crate_id,
                        local_def: gid.local_def,
                        name: od.name.clone(),
                        kind: od.kind.as_str().to_owned(),
                        crate_name: crate_name.to_owned(),
                        container_name,
                        is_workspace: is_ws,
                        signature: od.signature.clone(),
                        location: Location {
                            file: of.path.to_string_lossy().into_owned(),
                            line,
                            col,
                            end_line,
                            end_col,
                            byte_start: od.span_start,
                            byte_len: od.span_len,
                        },
                    };
                    if is_ws {
                        ws_hits.push((score, hit));
                    } else {
                        ext_hits.push((score, hit));
                    }
                }
            }
        }

        let mut try_push_shard_def =
            |crate_id: u16,
             local_def: u32,
             kind: DefKind,
             name_str: &str,
             score: u8,
             ws_only_pass: bool,
             ws_hits: &mut Vec<(u8, SymbolHit)>,
             ext_hits: &mut Vec<(u8, SymbolHit)>| {
                let Some(c) = crates.get(crate_id as usize) else {
                    return;
                };
                let is_ws = c.is_workspace != 0;
                if (workspace_only || ws_only_pass) && !is_ws {
                    return;
                }
                if !is_ws && limit > 0 && ws_hits.len() >= limit {
                    return;
                }
                if !seen_defs.insert((crate_id, local_def)) {
                    return;
                }
                let Some(shard) = self.cache.get_shard(crate_id) else {
                    return;
                };
                let view = shard.view();
                let all_defs = view.defs();
                let Some(def) = all_defs.get(local_def as usize) else {
                    return;
                };
                if overlay.is_some_and(|ov| ov.is_file_dirty(crate_id, def.file_id)) {
                    return;
                }
                let (cfg_id, sig_text) = view.def_sig(def);
                if !self.world.is_cfg_active(crate_id, cfg_id) {
                    return;
                }
                let crate_name = self.world.crate_name(crate_id);
                let owner_mod = Resolver::def_owner_mod_fast(&view, local_def);
                let mod_path = Resolver::module_path_fast(&view, owner_mod);
                if !path_filter.is_empty() {
                    let mut m_segs: Vec<&str> = vec![crate_name];
                    for s in mod_path.split("::") {
                        if !s.is_empty() && s != "crate" {
                            m_segs.push(s);
                        }
                    }
                    if !mod_segs_match_filter(&m_segs, &path_filter) {
                        return;
                    }
                }
                let container_name = if def.parent_def != u32::MAX
                    && let Some(pdef) = all_defs.get(def.parent_def as usize)
                {
                    let pkind = unpack_kind(pdef.kind_flags);
                    if pkind == DefKind::Impl {
                        let (_, psig) = view.def_sig(pdef);
                        let hdr = parse_impl_header(psig);
                        if !hdr.self_type_head.is_empty() {
                            Some(hdr.self_type_head)
                        } else {
                            Some(crate_name.to_owned())
                        }
                    } else {
                        let pname = crate::sig::strip_raw_ident(view.def_name(pdef));
                        if !pname.is_empty() {
                            Some(pname.to_owned())
                        } else {
                            Some(crate_name.to_owned())
                        }
                    }
                } else {
                    mod_path
                        .rsplit("::")
                        .next()
                        .filter(|s| !s.is_empty() && *s != "crate")
                        .map(str::to_owned)
                        .or_else(|| Some(crate_name.to_owned()))
                };

                let file_path = view.file_path(def.file_id);
                let location = loc_cache.format_location(file_path, def.span_start, def.span_len);
                let hit = SymbolHit {
                    crate_id,
                    local_def,
                    name: name_str.to_owned(),
                    kind: kind.as_str().to_owned(),
                    crate_name: crate_name.to_owned(),
                    container_name,
                    is_workspace: is_ws,
                    signature: sig_text.to_owned(),
                    location,
                };
                if is_ws {
                    ws_hits.push((score, hit));
                } else {
                    ext_hits.push((score, hit));
                }
            };

        // Pass 1: Fast O(log N) case-sensitive FST prefix scan.
        let mut upper = sym_query.as_bytes().to_vec();
        let mut has_upper = false;
        while let Some(last) = upper.pop() {
            if last < 0xFF {
                upper.push(last + 1);
                has_upper = true;
                break;
            }
        }
        let mut stream = if has_upper {
            map.range()
                .ge(sym_query.as_bytes())
                .lt(&upper)
                .into_stream()
        } else {
            map.range().ge(sym_query.as_bytes()).into_stream()
        };
        while let Some((key_bytes, val)) = stream.next() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let Ok(name_str) = std::str::from_utf8(key_bytes) else {
                continue;
            };
            let score = if name_str == sym_query { 0 } else { 1 };
            for (crate_id, local_def, kind) in self.world.decode_fst_val(val) {
                try_push_shard_def(
                    crate_id,
                    local_def,
                    kind,
                    name_str,
                    score,
                    false,
                    &mut ws_hits,
                    &mut ext_hits,
                );
                if (limit > 0 && ws_hits.len() >= limit)
                    || ws_hits.len() + ext_hits.len() >= cap_collect
                {
                    break;
                }
            }
            if (limit > 0 && ws_hits.len() >= limit)
                || ws_hits.len() + ext_hits.len() >= cap_collect
            {
                break;
            }
        }

        // Pass 2: Bounded cancellable workspace-only case-insensitive / camelCase / subsequence
        // fallback over `sym_fst()` (zero second resident index, skips external shards completely!).
        // Skipped when Pass 1 already found an exact workspace match (`score == 0`) for a normal
        // non-acronym query so exact symbol lookups keep sub-millisecond latency.
        let has_exact_ws = ws_hits.iter().any(|(sc, _)| *sc == 0);
        let looks_acronym =
            sym_query.len() <= 4 && sym_query.bytes().all(|b| b.is_ascii_uppercase());
        let should_run_fuzzy = !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
            && (limit == 0 || ws_hits.len() < limit)
            && (!has_exact_ws || looks_acronym);
        if should_run_fuzzy {
            const MAX_FUZZY_FST_KEYS: usize = 200_000;
            let mut fstream = map.range().into_stream();
            let mut visited = 0usize;
            while let Some((key_bytes, val)) = fstream.next() {
                visited += 1;
                if visited > MAX_FUZZY_FST_KEYS {
                    break;
                }
                if (visited & 4095) == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let Ok(name_str) = std::str::from_utf8(key_bytes) else {
                    continue;
                };
                // Skip exact/prefix keys already handled in Pass 1.
                if name_str.starts_with(sym_query) {
                    continue;
                }
                let Some(score) = match_symbol_score(name_str, sym_query) else {
                    continue;
                };
                for (crate_id, local_def, kind) in self.world.decode_fst_val(val) {
                    try_push_shard_def(
                        crate_id,
                        local_def,
                        kind,
                        name_str,
                        score,
                        true,
                        &mut ws_hits,
                        &mut ext_hits,
                    );
                    if limit > 0 && ws_hits.len() >= limit {
                        break;
                    }
                }
                if limit > 0 && ws_hits.len() >= limit {
                    break;
                }
            }
        }

        let sort_hits = |v: &mut Vec<(u8, SymbolHit)>| {
            rsym_store::sort_unstable_by_cmp(v, |(sa, a), (sb, b)| {
                sa.cmp(sb)
                    .then_with(|| a.name.len().cmp(&b.name.len()))
                    .then_with(|| a.name.cmp(&b.name))
                    .then_with(|| a.crate_name.cmp(&b.crate_name))
            });
        };
        sort_hits(&mut ws_hits);
        sort_hits(&mut ext_hits);

        let mut out: Vec<SymbolHit> = ws_hits.into_iter().map(|(_, h)| h).collect();
        out.extend(ext_hits.into_iter().map(|(_, h)| h));
        if limit > 0 && out.len() > limit {
            out.truncate(limit);
        }
        out
    }

    /// Resolve a qualified path (`rsym_resolve::NavEngine::goto_def`, `NavEngine::goto_def`)
    /// or exact bare symbol name (`NavEngine`) into ALL matching cfg-active definitions,
    /// sorted workspace-first. Never silently drops ambiguity!
    pub fn resolve_symbol_target(&self, raw_query: &str) -> Vec<ResolvedDef> {
        let trimmed = raw_query.trim().trim_start_matches("::");
        if trimmed.is_empty() {
            return Vec::new();
        }
        let segs: Vec<&str> = trimmed.split("::").filter(|s| !s.is_empty()).collect();
        if segs.is_empty() {
            return Vec::new();
        }

        let mut loc_cache = EphemeralLineCache::default();
        let crates = self.world.crates();
        let mut ids: Vec<GlobalDefId> = Vec::new();
        let mut seen: FxHashSet<GlobalDefId> = FxHashSet::default();

        if segs.len() > 1 {
            // Strategy A: First segment matches a crate name -> walk module/type tree directly!
            let first_norm = segs[0].replace('-', "_");
            for c in crates {
                if self.world.str_at(c.name_off) == first_norm {
                    let hits = self.resolver.resolve_path_with_overlay(
                        c.crate_id,
                        crate::module_tree::MOD_ROOT,
                        &[],
                        None,
                        &segs[1..],
                        false,
                        0,
                        None,
                    );
                    for id in hits {
                        if seen.insert(id) {
                            ids.push(id);
                        }
                    }
                }
            }

            // Strategy B: Suffix path match (e.g. `NavEngine::goto_def`, `engine::NavEngine`,
            // `crate::foo::Bar`) against exact last-segment FST hits.
            if ids.is_empty() {
                let last = crate::sig::strip_raw_ident(segs[segs.len() - 1]);
                let prefix_segs: Vec<&str> = segs[..segs.len() - 1]
                    .iter()
                    .filter(|&&s| s != "crate")
                    .copied()
                    .collect();
                for (cid, local_def, _) in self.world.lookup_exact_symbol(last) {
                    let gid = GlobalDefId {
                        crate_id: cid,
                        local_def,
                    };
                    if seen.contains(&gid) {
                        continue;
                    }
                    let Some(shard) = self.cache.get_shard(cid) else {
                        continue;
                    };
                    let view = shard.view();
                    let Some(rec) = view.defs().get(local_def as usize) else {
                        continue;
                    };
                    let (cfg_id, _) = view.def_sig(rec);
                    if !self.world.is_cfg_active(cid, cfg_id) {
                        continue;
                    }
                    // Build full semantic path segments: `[crate_name, mod..., parent_type/trait?, name]`
                    let mut full_segs: Vec<String> = vec![self.world.crate_name(cid).to_owned()];
                    let owner_mod = Resolver::def_owner_mod_fast(&view, local_def);
                    let mpath = Resolver::module_path_fast(&view, owner_mod);
                    for part in mpath.split("::") {
                        if !part.is_empty() && part != "crate" {
                            full_segs.push(part.to_owned());
                        }
                    }
                    if rec.parent_def != u32::MAX
                        && let Some(pdef) = view.defs().get(rec.parent_def as usize)
                    {
                        let pkind = unpack_kind(pdef.kind_flags);
                        if pkind == DefKind::Impl {
                            let (_, psig) = view.def_sig(pdef);
                            let hdr = parse_impl_header(psig);
                            if !hdr.self_type_head.is_empty() {
                                full_segs.push(hdr.self_type_head);
                            }
                        } else if matches!(
                            pkind,
                            DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Trait
                        ) {
                            let pname = crate::sig::strip_raw_ident(view.def_name(pdef));
                            if !pname.is_empty() {
                                full_segs.push(pname.to_owned());
                            }
                        }
                    }
                    let matches_suffix = full_segs.len() >= prefix_segs.len()
                        && full_segs[full_segs.len() - prefix_segs.len()..]
                            .iter()
                            .zip(prefix_segs.iter())
                            .all(|(a, b)| a == b || a == &b.replace('-', "_"));
                    if matches_suffix && seen.insert(gid) {
                        ids.push(gid);
                    }
                }
            }
        } else {
            // Exact bare name lookup (returning ALL active matches so callers surface ambiguity).
            let name = crate::sig::strip_raw_ident(segs[0]);
            for (cid, local_def, _) in self.world.lookup_exact_symbol(name) {
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def,
                };
                if seen.contains(&gid) {
                    continue;
                }
                let Some(shard) = self.cache.get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let Some(rec) = view.defs().get(local_def as usize) else {
                    continue;
                };
                let (cfg_id, _) = view.def_sig(rec);
                if !self.world.is_cfg_active(cid, cfg_id) {
                    continue;
                }
                if seen.insert(gid) {
                    ids.push(gid);
                }
            }
        }

        // Sort deterministically: workspace crates first, then external, then sysroot.
        rsym_store::sort_unstable_by_cmp(&mut ids, |a, b| {
            let tier = |id: &GlobalDefId| {
                crates.get(id.crate_id as usize).map_or(3u8, |c| {
                    if c.is_workspace != 0 {
                        0
                    } else if c.shard_kind == rsym_store::SHARD_KIND_EXTERNAL {
                        1
                    } else {
                        2
                    }
                })
            };
            (tier(a), a.crate_id, a.local_def).cmp(&(tier(b), b.crate_id, b.local_def))
        });

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(rd) = self.format_resolved_def(id, None, &mut loc_cache) {
                out.push(rd);
            }
        }
        out
    }

    /// Find trait/inherent implementations for an exact `GlobalDefId`, optionally excluding blanket impls.
    pub fn find_impls_for_def(
        &self,
        id: GlobalDefId,
        filter: ImplFilter,
        include_blanket: bool,
        limit: usize,
    ) -> Vec<ImplInfo> {
        let Some(def) = self.resolve_def_by_id(id) else {
            return Vec::new();
        };
        let eff_filter = match filter {
            ImplFilter::All => match def.kind.as_str() {
                "trait" => ImplFilter::ForTrait,
                "struct" | "enum" | "union" | "type" => ImplFilter::ForType,
                _ => ImplFilter::All,
            },
            other => other,
        };
        let fetch_limit = if include_blanket || limit == 0 {
            limit
        } else {
            limit.saturating_mul(4).max(64)
        };
        let mut impls =
            self.find_impls_for_target(&def.name, eff_filter, Some(id), fetch_limit, None);
        if !include_blanket {
            impls.retain(|imp| !is_blanket_impl_info(imp));
        }
        if limit > 0 && impls.len() > limit {
            impls.truncate(limit);
        }
        impls
    }

    /// Find implementations for a block-local `struct`/`enum`/`union`/`trait` or block-local trait
    /// method declared inside a function body (`goto_adt_implementation_inside_block` &
    /// `goto_trait_implementation_inside_block`).
    pub(super) fn find_block_local_impls_for_target(
        &self,
        file: &Path,
        src_override: Option<&str>,
        target: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<Vec<ImplInfo>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file).ok()?;
        let owned;
        let src = match src_override {
            Some(s) => s,
            None => {
                owned = fs::read_to_string(&resolved_path).ok()?;
                &owned
            }
        };
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            target.location.byte_start,
            overlay,
        );
        let tid = tree.find_token_at(target.location.byte_start)?;
        let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
        let block_nid = ancs
            .iter()
            .copied()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)?;
        let item_nid = ancs.iter().copied().find(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::STRUCT
                    | SyntaxKind::ENUM
                    | SyntaxKind::UNION
                    | SyntaxKind::TRAIT
                    | SyntaxKind::FN
                    | SyntaxKind::CONST
                    | SyntaxKind::TYPE_ALIAS
            )
        })?;
        let item_kind = tree.nodes[item_nid as usize].kind;
        let stmt_list = tree
            .find_child(block_nid, SyntaxKind::STMT_LIST)
            .unwrap_or(block_nid);
        let target_file = resolved_path.to_string_lossy().into_owned();
        let crate_name = self.world.crate_name(crate_id).to_owned();
        let mut out: Vec<ImplInfo> = Vec::new();

        // Check if `target` is a method/assoc item inside a block-local `trait Foo { fn foo() {} }`.
        let trait_parent_name: Option<String> = if matches!(
            item_kind,
            SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::TYPE_ALIAS
        ) {
            ancs.iter()
                .copied()
                .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::TRAIT)
                .and_then(|tr_nid| tree.find_child(tr_nid, SyntaxKind::NAME))
                .map(|nn| crate::sig::strip_raw_ident(tree.node_text(src, nn).trim()).to_owned())
        } else {
            None
        };

        // For block-local ADTs (`struct Foo`), also emit `#[derive(...)]` impl entries!
        if matches!(
            item_kind,
            SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION
        ) {
            let nd = &tree.nodes[item_nid as usize];
            for (dname, ds, de) in extract_derived_traits_for_span(
                src,
                nd.byte_start,
                nd.byte_end.saturating_sub(nd.byte_start),
            ) {
                let loc = loc_cache.format_location(&target_file, ds, de.saturating_sub(ds));
                out.push(ImplInfo {
                    crate_name: crate_name.clone(),
                    signature: format!("impl {dname} for {} /* derived */", target.name),
                    trait_name: Some(dname),
                    self_type: target.name.clone(),
                    is_inherent: false,
                    location: loc,
                });
            }
        }

        // Scan `IMPL` blocks inside `stmt_list` matching the local ADT / trait / trait-item.
        let clean_target = crate::sig::strip_raw_ident(&target.name);
        for ch in tree.child_nodes(stmt_list) {
            if tree.nodes[ch as usize].kind != SyntaxKind::IMPL {
                continue;
            }
            let impl_txt = tree.node_text(src, ch);
            let hdr_txt = impl_txt.split('{').next().unwrap_or(impl_txt).trim();
            let hdr = parse_impl_header(hdr_txt);
            if let Some(ref tr_name) = trait_parent_name {
                if hdr.trait_head.as_deref() != Some(tr_name.as_str()) {
                    continue;
                }
                if let Some(ail) = tree.find_child(ch, SyntaxKind::ASSOC_ITEM_LIST) {
                    for mem in tree.child_nodes(ail) {
                        if tree.nodes[mem as usize].kind == item_kind
                            && let Some(nn) = tree.find_child(mem, SyntaxKind::NAME)
                            && let Some(mtid) = tree.first_ident_tok(nn)
                            && crate::sig::strip_raw_ident(tree.tok_text(src, mtid)) == clean_target
                        {
                            let mtok = tree.tokens[mtid as usize];
                            let loc = loc_cache.format_location(
                                &target_file,
                                mtok.byte_start,
                                mtok.byte_end.saturating_sub(mtok.byte_start),
                            );
                            out.push(ImplInfo {
                                crate_name: crate_name.clone(),
                                signature: tree
                                    .node_text(src, mem)
                                    .split('{')
                                    .next()
                                    .unwrap_or("")
                                    .trim()
                                    .to_owned(),
                                trait_name: Some(tr_name.clone()),
                                self_type: hdr.self_type_display.clone(),
                                is_inherent: false,
                                location: loc,
                            });
                        }
                    }
                }
                continue;
            }
            let matches = if item_kind == SyntaxKind::TRAIT {
                hdr.trait_head.as_deref() == Some(clean_target)
            } else {
                hdr.self_type_head == clean_target
                    && !hdr.self_type_display.trim_start().starts_with('&')
            };
            if !matches {
                continue;
            }
            // Point to the self-type span inside `impl ... <SelfTy>` (matching RA's impl target span).
            let self_span = tree
                .child_nodes(ch)
                .rfind(|&c| {
                    matches!(
                        tree.nodes[c as usize].kind,
                        SyntaxKind::PATH_TYPE
                            | SyntaxKind::REF_TYPE
                            | SyntaxKind::TUPLE_TYPE
                            | SyntaxKind::SLICE_TYPE
                    )
                })
                .map(|sn| {
                    let n = &tree.nodes[sn as usize];
                    (n.byte_start, n.byte_end.saturating_sub(n.byte_start))
                })
                .unwrap_or_else(|| {
                    let n = &tree.nodes[ch as usize];
                    (n.byte_start, n.byte_end.saturating_sub(n.byte_start))
                });
            let loc = loc_cache.format_location(&target_file, self_span.0, self_span.1);
            let is_inherent = hdr.trait_head.is_none();
            out.push(ImplInfo {
                crate_name: crate_name.clone(),
                signature: hdr_txt.to_owned(),
                trait_name: hdr.trait_display.or(hdr.trait_head),
                self_type: hdr.self_type_display,
                is_inherent,
                location: loc,
            });
        }
        Some(out)
    }
}

fn is_blanket_impl_info(imp: &ImplInfo) -> bool {
    if imp.is_inherent {
        return false;
    }
    let fimpl = crate::sig::parse_full_impl(&imp.signature);
    let Some(ref st) = fimpl.self_ty else {
        return false;
    };
    let head = st.peel_smart_ptr().head_name().unwrap_or("");
    if head.is_empty() {
        return false;
    }
    fimpl.generics.type_params.iter().any(|gp| gp.name == head)
}

/// Zero-allocation symbol query ranker for `workspace/symbol` (lower score = better match):
/// 0 = exact, 1 = case-sensitive prefix, 2 = case-insensitive exact, 3 = case-insensitive prefix,
/// 4 = camelCase/snake_case word-boundary match (`NE` -> `NetworkEvent`, `NtwkEvt` -> `NetworkEvent`),
/// 5 = case-insensitive subsequence (`nwet` -> `NetworkEntry`, `scle` -> `scale`).
fn match_symbol_score(name: &str, query: &str) -> Option<u8> {
    if query.is_empty() || name.is_empty() {
        return None;
    }
    if name == query {
        return Some(0);
    }
    if name.starts_with(query) {
        return Some(1);
    }
    // Smart-case: uppercase characters in `query` must match exact uppercase characters in `name`
    // (so `Origin` matches `ORIGIN`, `NE` matches `NetworkEvent`, `Dep` matches `DepWidget` but
    // NEVER lowercase `deep`!), while lowercase query characters match either case.
    let smart_eq = |n: u8, q: u8| -> bool {
        if q.is_ascii_uppercase() {
            n == q
        } else {
            n.eq_ignore_ascii_case(&q)
        }
    };
    if name.is_ascii() && query.is_ascii() {
        let nb = name.as_bytes();
        let qb = query.as_bytes();
        if nb.len() == qb.len() && nb.iter().zip(qb.iter()).all(|(&n, &q)| smart_eq(n, q)) {
            return Some(2);
        }
        if nb.len() >= qb.len()
            && nb[..qb.len()]
                .iter()
                .zip(qb.iter())
                .all(|(&n, &q)| smart_eq(n, q))
        {
            return Some(3);
        }
    } else if name.eq_ignore_ascii_case(query) {
        return Some(2);
    }
    // Single-char fuzzy matches would flood the result list; require >= 2 chars for fuzzy/camelCase.
    if query.len() < 2 {
        return None;
    }
    if !query.is_ascii() || !name.is_ascii() {
        let mut q_chars = query.chars().peekable();
        for ch in name.chars() {
            if let Some(&qc) = q_chars.peek()
                && ((qc.is_uppercase() && ch == qc)
                    || (!qc.is_uppercase() && ch.to_lowercase().eq(qc.to_lowercase())))
            {
                q_chars.next();
            }
        }
        return q_chars.peek().is_none().then_some(5);
    }

    let nb = name.as_bytes();
    let qb = query.as_bytes();
    if qb.len() > nb.len() {
        return None;
    }

    // Smart-case subsequence gate + word-boundary check (pure ASCII byte loop, zero alloc).
    let mut qi = 0usize;
    let mut boundary_hits = 0usize;
    let mut prev_matched = false;
    for (ni, &b) in nb.iter().enumerate() {
        if qi >= qb.len() {
            break;
        }
        let is_boundary = ni == 0
            || nb[ni - 1] == b'_'
            || (b.is_ascii_uppercase() && nb[ni - 1].is_ascii_lowercase());
        if smart_eq(b, qb[qi]) {
            if is_boundary || prev_matched {
                boundary_hits += 1;
            }
            prev_matched = true;
            qi += 1;
        } else {
            prev_matched = false;
        }
    }
    if qi < qb.len() {
        return None;
    }

    // For queries containing uppercase letters (`NE`, `NetE`, `NtwkEvt`), prefer / require
    // uppercase query chars to land on word boundaries (camelCase / snake_case / index 0).
    let has_upper = qb.iter().any(u8::is_ascii_uppercase);
    if has_upper {
        let mut q2 = 0usize;
        for (ni, &b) in nb.iter().enumerate() {
            if q2 >= qb.len() {
                break;
            }
            let is_boundary = ni == 0
                || nb[ni - 1] == b'_'
                || (b.is_ascii_uppercase() && nb[ni - 1].is_ascii_lowercase());
            let qch = qb[q2];
            if qch.is_ascii_uppercase() {
                if is_boundary && b == qch {
                    q2 += 1;
                }
            } else if b.eq_ignore_ascii_case(&qch) {
                q2 += 1;
            }
        }
        if q2 == qb.len() {
            return Some(4);
        }
        return None;
    }

    if boundary_hits == qb.len() {
        Some(4)
    } else {
        Some(5)
    }
}

fn mod_segs_match_filter(mod_segs: &[&str], filter: &[&str]) -> bool {
    if filter.is_empty() {
        return true;
    }
    if mod_segs.len() < filter.len() {
        return false;
    }
    mod_segs[mod_segs.len() - filter.len()..]
        .iter()
        .zip(filter.iter())
        .all(|(a, b)| a.eq_ignore_ascii_case(b) || a.replace('-', "_").eq_ignore_ascii_case(b))
}
