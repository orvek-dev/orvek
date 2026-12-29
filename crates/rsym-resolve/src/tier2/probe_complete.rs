//! Dot-member completion (`recv.|` / `recv.pre|`), autoderef method/field collection,
//! associated-type bound probing, and 1-hop `.await.` / `.iter().` / `.into_iter().` chaining.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use rsym_store::{
    DEF_FLAG_HAS_SELF_PARAM, DefKind, Visibility, hash64_str, unpack_kind, unpack_vis,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::module_tree::MOD_ROOT;
use crate::overlay::is_overlay_def;
use crate::resolver::Resolver;
use crate::sig::{TypeExpr, parse_impl_header, strip_raw_ident};
use crate::types::{CompletionCandidate, CompletionResult, GlobalDefId};

use super::FnParamEnv;
use super::helpers::self_ty_fps_for_head;
#[cfg(test)]
use super::probe::probe_counters;
use super::session::{Tier2Session, resolve_path_with_cache};

pub(super) const DOT_COMPLETE_FUZZY_CAP: usize = 32;

/// Zero-allocation fast visibility checker for shard children belonging to a single parent module.
pub(super) struct ShardVisChecker<'a> {
    same_crate: bool,
    priv_ok: bool,
    super_ok_cache: Option<bool>,
    crate_id: u16,
    owner_mod: u32,
    from_crate: u16,
    from_mod: u32,
    eff_from_mod: u32,
    inline_path: &'a [String],
}

impl<'a> ShardVisChecker<'a> {
    pub(super) fn new(
        crate_id: u16,
        owner_mod: u32,
        from_crate: u16,
        from_mod: u32,
        eff_from_mod: u32,
        inline_path: &'a [String],
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
    ) -> Self {
        let same_crate = crate_id == from_crate;
        let priv_ok = same_crate
            && from_crate_view
                .is_some_and(|v| Resolver::mod_is_ancestor_or_eq_fast(v, owner_mod, eff_from_mod));
        Self {
            same_crate,
            priv_ok,
            super_ok_cache: None,
            crate_id,
            owner_mod,
            from_crate,
            from_mod,
            eff_from_mod,
            inline_path,
        }
    }

    pub(super) fn is_visible(
        &mut self,
        resolver: &Resolver,
        overlay: Option<&crate::overlay::DirtyOverlay>,
        view: &rsym_store::ShardSliceView<'_>,
        cdef: &rsym_store::DefRecord,
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
    ) -> bool {
        let vis = unpack_vis(cdef.kind_flags);
        match vis {
            Visibility::Pub => true,
            Visibility::PubCrate => self.same_crate,
            Visibility::Private | Visibility::PubSelf => self.priv_ok,
            Visibility::PubSuper => {
                if !self.same_crate {
                    false
                } else {
                    *self.super_ok_cache.get_or_insert_with(|| {
                        if self.owner_mod == MOD_ROOT {
                            true
                        } else {
                            let parent = Resolver::def_owner_mod_fast(view, self.owner_mod);
                            from_crate_view.is_some_and(|v| {
                                Resolver::mod_is_ancestor_or_eq_fast(v, parent, self.eff_from_mod)
                            })
                        }
                    })
                }
            }
            Visibility::PubIn => {
                if !self.same_crate {
                    false
                } else {
                    let (_, sig) = view.def_sig(cdef);
                    resolver.item_visible_from_fast(
                        self.from_crate,
                        self.from_mod,
                        self.eff_from_mod,
                        self.inline_path,
                        self.crate_id,
                        self.owner_mod,
                        &[],
                        vis,
                        None,
                        Some(sig),
                        from_crate_view,
                        overlay,
                    )
                }
            }
        }
    }
}

/// Zero-allocation reference to an active Overlay or Shard impl block yielded by
/// [`Tier2Session::visit_active_impls_for_head`].
pub(super) enum ActiveImplRef<'a> {
    Overlay {
        of: &'a crate::overlay::OverlayFile,
        imp: &'a crate::overlay::OverlayImpl,
        inline_path: &'a [String],
    },
    Shard {
        crate_id: u16,
        local_def: u32,
        view: &'a rsym_store::ShardSliceView<'a>,
        idef: &'a rsym_store::DefRecord,
        sig: &'a str,
    },
}

/// Borrowed ADT field event yielded by [`Tier2Session::visit_adt_fields`].
pub(super) enum ActiveAdtField<'a> {
    Named {
        name: &'a str,
        sig: &'a str,
        def_id: GlobalDefId,
    },
    TupleStruct {
        sig: &'a str,
        owner_mod: u32,
        inline_path: &'a [String],
    },
}

#[derive(Clone, Copy)]
struct DotCompleteCtx<'a> {
    scope: super::ModScope<'a>,
    eff_from_mod: u32,
    param_env: &'a FnParamEnv,
    opts: super::DotCompleteOpts<'a>,
    allow_fuzzy: bool,
    raw_cap: usize,
}

#[derive(Clone, Copy)]
struct DotTraitCollectSpec<'a> {
    prefix: &'a str,
    allow_fuzzy: bool,
    allow_snippet: bool,
    step_idx: usize,
    tier: u8,
    needs_import: bool,
}

#[derive(Default)]
struct DotCompleteAcc {
    seen_fields: FxHashSet<String>,
    seen_fuzzy_fields: Option<FxHashSet<String>>,
    seen_methods: FxHashSet<String>,
    seen_fuzzy_methods: Option<FxHashSet<String>>,
    /// `(match_rank, sort_tier, step_idx, candidate)`
    raw_items: Vec<(u8, u8, usize, CompletionCandidate)>,
    fuzzy_items: Vec<(u8, u8, usize, CompletionCandidate)>,
    truncated: bool,
}

#[derive(Default)]
struct DotTraitScanState {
    scope_traits_ready: bool,
    filtered_scope_traits_owned: Option<Vec<(String, Option<GlobalDefId>)>>,
    merged_fn_traits_owned: Option<Vec<(String, Option<GlobalDefId>)>>,
    unimported_traits: Vec<(usize, GlobalDefId)>,
    unimported_seen_keys: FxHashSet<u64>,
    scope_by_hash: FxHashMap<u64, (String, Option<GlobalDefId>)>,
    prelude_gid_cache: FxHashMap<String, Option<GlobalDefId>>,
    skipped_trait_keys: FxHashSet<u64>,
    ladder_trait_keys: Option<FxHashSet<u64>>,
}

#[derive(Clone, Copy)]
struct DotStepContext<'a> {
    step_idx: usize,
    step_ty: &'a TypeExpr,
    unref_step: &'a TypeExpr,
    raw_ty_def: Option<GlobalDefId>,
    ty_def: Option<GlobalDefId>,
    ty_head: &'a str,
    alias_head: Option<&'a str>,
    td_file_mod: Option<(u16, u32)>,
}

impl<'r> Tier2Session<'r> {
    /// Zero-allocation iteration over direct shard children of `parent_idx` using the cached
    /// `CrateModTree` when available and falling back to a span-bounded linear scan otherwise.
    /// Returning `false` from `f` stops iteration early.
    pub(super) fn visit_shard_parent_children(
        &self,
        crate_id: u16,
        view: &rsym_store::ShardSliceView<'_>,
        parent_idx: u32,
        parent_def: &rsym_store::DefRecord,
        mut f: impl FnMut(usize, &rsym_store::DefRecord) -> bool,
    ) {
        let defs = view.defs();
        if let Some(mt) = self.resolver.get_cached_mod_tree(crate_id) {
            for &cidx_u32 in mt.parent_children(parent_idx).unwrap_or(&[]) {
                let cidx = cidx_u32 as usize;
                if let Some(cdef) = defs.get(cidx)
                    && cdef.parent_def == parent_idx
                    && !f(cidx, cdef)
                {
                    break;
                }
            }
            return;
        }
        let p_file = parent_def.file_id;
        let p_end = parent_def.span_start.saturating_add(parent_def.span_len);
        let mut stop_idx = defs.len();
        for (cidx, cdef) in defs.iter().enumerate().skip(parent_idx as usize + 1) {
            if cdef.file_id != p_file || cdef.span_start >= p_end {
                stop_idx = cidx;
                break;
            }
            if cdef.parent_def == parent_idx && !f(cidx, cdef) {
                return;
            }
        }
        if stop_idx < defs.len() && defs.len() <= 131_072 {
            for (cidx, cdef) in defs.iter().enumerate().skip(stop_idx) {
                if cdef.parent_def == parent_idx && !f(cidx, cdef) {
                    return;
                }
            }
        }
    }

    /// Verify that a shard/overlay impl's `self_type_path` resolves to `td` (or does not resolve
    /// to any conflicting type). Returns `true` when matching or indeterminate.
    pub(super) fn impl_self_path_matches_adt(
        &mut self,
        td: GlobalDefId,
        icid: u16,
        imod: u32,
        inline_path: &[String],
        self_type_path: &[String],
        self_type_is_global: bool,
    ) -> bool {
        if self_type_path.is_empty() {
            return true;
        }
        let segs: Vec<&str> = self_type_path.iter().map(String::as_str).collect();
        let resolved_self = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            icid,
            imod,
            inline_path,
            None,
            &segs,
            self_type_is_global,
        );
        resolved_self.is_empty()
            || resolved_self.iter().any(|&d| {
                d == td
                    || self
                        .resolver
                        .unwrap_type_alias_with_overlay(d, 0, self.overlay)
                        == td
            })
    }

    fn collect_trait_methods_fast(
        &mut self,
        root_trait: GlobalDefId,
        spec: DotTraitCollectSpec<'_>,
        acc: &mut DotCompleteAcc,
    ) {
        let mut queue: VecDeque<(GlobalDefId, u8)> = VecDeque::new();
        let mut visited: FxHashSet<GlobalDefId> = FxHashSet::default();
        queue.push_back((root_trait, 0));
        visited.insert(root_trait);

        while let Some((td, depth)) = queue.pop_front() {
            if crate::overlay::is_overlay_def(td.local_def) {
                if let Some(ov) = self.overlay
                    && let Some((of, tdef)) = ov.get_def(td)
                {
                    for cdef in of.children_of(tdef.idx) {
                        if cdef.kind != DefKind::Fn
                            || !cdef.has_self_param
                            || !self.resolver.is_overlay_def_cfg_active(of, cdef)
                        {
                            continue;
                        }
                        let cname = strip_raw_ident(&cdef.name);
                        if cname.is_empty() {
                            continue;
                        }
                        let Some(mrank) = Self::rank_dot_name(
                            cname,
                            spec.prefix,
                            spec.allow_fuzzy && acc.raw_items.is_empty(),
                        ) else {
                            continue;
                        };
                        self.try_push_dot_completion_item(
                            "method",
                            cname,
                            &cdef.signature,
                            td.crate_id,
                            of.global_def_id(cdef.idx),
                            spec.allow_snippet,
                            mrank,
                            spec.tier,
                            spec.step_idx,
                            spec.needs_import,
                            &mut acc.seen_methods,
                            &mut acc.seen_fuzzy_methods,
                            &mut acc.raw_items,
                            &mut acc.fuzzy_items,
                        );
                    }
                }
            } else if let Some(sh) = self.resolver.cache().get_shard(td.crate_id) {
                let view = sh.view();
                let defs = view.defs();
                if let Some(pdef) = defs.get(td.local_def as usize) {
                    let world_ref = self.resolver.world();
                    let p_file = pdef.file_id;
                    let p_end = pdef.span_start.saturating_add(pdef.span_len);
                    for (cidx, cdef) in defs.iter().enumerate().skip(td.local_def as usize + 1) {
                        if cdef.file_id != p_file || cdef.span_start >= p_end {
                            break;
                        }
                        if cdef.parent_def != td.local_def
                            || unpack_kind(cdef.kind_flags) != DefKind::Fn
                            || (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) == 0
                        {
                            continue;
                        }
                        let cname = strip_raw_ident(view.def_name(cdef));
                        if cname.is_empty() {
                            continue;
                        }
                        let Some(mrank) = Self::rank_dot_name(
                            cname,
                            spec.prefix,
                            spec.allow_fuzzy && acc.raw_items.is_empty(),
                        ) else {
                            continue;
                        };
                        let (ccfg, csig) = view.def_sig(cdef);
                        if !world_ref.is_cfg_active(td.crate_id, ccfg) {
                            continue;
                        }
                        self.try_push_dot_completion_item(
                            "method",
                            cname,
                            csig,
                            td.crate_id,
                            GlobalDefId {
                                crate_id: td.crate_id,
                                local_def: cidx as u32,
                            },
                            spec.allow_snippet,
                            mrank,
                            spec.tier,
                            spec.step_idx,
                            spec.needs_import,
                            &mut acc.seen_methods,
                            &mut acc.seen_fuzzy_methods,
                            &mut acc.raw_items,
                            &mut acc.fuzzy_items,
                        );
                    }
                }
            }
            if depth < 3 {
                for sup in self.super_traits_cached(td) {
                    if visited.insert(sup) {
                        queue.push_back((sup, depth + 1));
                    }
                }
            }
        }
    }

    /// Shared candidate dedup + formatting + insertion helper for dot-member completions (fields,
    /// inherent methods, and trait methods).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_push_dot_completion_item(
        &self,
        kind: &str,
        name: &str,
        sig: &str,
        cfg_crate_id: u16,
        def_id: GlobalDefId,
        allow_snippet: bool,
        mrank: u8,
        tier: u8,
        step_idx: usize,
        needs_import: bool,
        seen: &mut FxHashSet<String>,
        seen_fuzzy: &mut Option<FxHashSet<String>>,
        raw_items: &mut Vec<(u8, u8, usize, CompletionCandidate)>,
        fuzzy_items: &mut Vec<(u8, u8, usize, CompletionCandidate)>,
    ) {
        let is_fuzzy = mrank >= 3;
        if is_fuzzy {
            if !raw_items.is_empty()
                || fuzzy_items.len() >= DOT_COMPLETE_FUZZY_CAP
                || seen.contains(name)
            {
                return;
            }
            if !seen_fuzzy
                .get_or_insert_with(FxHashSet::default)
                .insert(name.to_owned())
            {
                return;
            }
        } else if seen.contains(name) || !seen.insert(name.to_owned()) {
            return;
        }
        let cfg_eval = |e: &str| self.resolver.is_overlay_cfg_active(cfg_crate_id, e);
        let (label_detail, insert_snippet) =
            crate::completion::completion_detail_and_snippet_with_cfg(
                kind,
                name,
                sig,
                allow_snippet,
                true,
                if kind == "field" {
                    None
                } else {
                    Some(&cfg_eval)
                },
            );
        let cand = CompletionCandidate {
            label: name.to_owned(),
            kind: kind.to_owned(),
            detail: label_detail.clone(),
            label_detail,
            insert_snippet,
            sort_tier: if is_fuzzy {
                tier.saturating_add(4)
            } else {
                tier
            },
            def_id: Some(def_id),
            needs_import,
            text_edit: None,
        };
        if is_fuzzy {
            fuzzy_items.push((mrank, tier, step_idx, cand));
        } else {
            raw_items.push((mrank, tier, step_idx, cand));
        }
    }

    /// Zero-allocation Overlay+Shard visitor over visible, cfg-active fields of a struct/union
    /// `td`. Invokes `on_field` with [`ActiveAdtField::Named`] for each named field, or
    /// [`ActiveAdtField::TupleStruct`] once if no named fields exist on a struct.
    /// Returns `(resolved_ty_head, resolved_td_file_mod)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn visit_adt_fields(
        &self,
        td: GlobalDefId,
        from_crate: u16,
        from_mod: u32,
        eff_from_mod: u32,
        inline_path: &[String],
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
        mut on_field: impl FnMut(ActiveAdtField<'_>),
    ) -> (Option<String>, Option<(u16, u32)>) {
        if crate::overlay::is_overlay_def(td.local_def) {
            let Some(ov) = self.overlay else {
                return (None, None);
            };
            let Some((of, tdef)) = ov.get_def(td) else {
                return (None, None);
            };
            let head = Some(strip_raw_ident(&tdef.name).to_owned());
            if matches!(tdef.kind, DefKind::Struct | DefKind::Union) {
                let td_mod = of.owning_mod;
                let td_inline = tdef.inline_mod_path.as_slice();
                let mut found_named = false;
                for fdef in of.children_of(tdef.idx) {
                    if fdef.kind != DefKind::Field {
                        continue;
                    }
                    found_named = true;
                    if !self.resolver.is_overlay_def_cfg_active(of, fdef) {
                        continue;
                    }
                    if !self.resolver.item_visible_from_fast(
                        from_crate,
                        from_mod,
                        eff_from_mod,
                        inline_path,
                        td.crate_id,
                        td_mod,
                        td_inline,
                        fdef.vis,
                        None,
                        (fdef.vis == Visibility::PubIn).then_some(fdef.signature.as_str()),
                        from_crate_view,
                        self.overlay,
                    ) {
                        continue;
                    }
                    let fname = strip_raw_ident(&fdef.name);
                    if !fname.is_empty() {
                        on_field(ActiveAdtField::Named {
                            name: fname,
                            sig: &fdef.signature,
                            def_id: of.global_def_id(fdef.idx),
                        });
                    }
                }
                if !found_named && tdef.kind == DefKind::Struct {
                    on_field(ActiveAdtField::TupleStruct {
                        sig: &tdef.signature,
                        owner_mod: td_mod,
                        inline_path: td_inline,
                    });
                }
            }
            return (head, None);
        }
        let Some(tshard) = self.resolver.cache().get_shard(td.crate_id) else {
            return (None, None);
        };
        let tview = tshard.view();
        let Some(pdef) = tview.defs().get(td.local_def as usize) else {
            return (None, None);
        };
        let head = Some(strip_raw_ident(tview.def_name(pdef)).to_owned());
        let td_mod = Resolver::def_owner_mod_fast(&tview, td.local_def);
        let file_mod = Some((pdef.file_id, td_mod));
        let pkind = unpack_kind(pdef.kind_flags);
        if matches!(pkind, DefKind::Struct | DefKind::Union) {
            let world_ref = self.resolver.world();
            let mut vis_chk = ShardVisChecker::new(
                td.crate_id,
                td_mod,
                from_crate,
                from_mod,
                eff_from_mod,
                inline_path,
                from_crate_view,
            );
            let mut found_named = false;
            self.visit_shard_parent_children(
                td.crate_id,
                &tview,
                td.local_def,
                pdef,
                |cidx, cdef| {
                    if unpack_kind(cdef.kind_flags) != DefKind::Field {
                        return true;
                    }
                    found_named = true;
                    if !vis_chk.is_visible(
                        self.resolver,
                        self.overlay,
                        &tview,
                        cdef,
                        from_crate_view,
                    ) {
                        return true;
                    }
                    let (fcfg, fsig) = tview.def_sig(cdef);
                    if !world_ref.is_cfg_active(td.crate_id, fcfg) {
                        return true;
                    }
                    let fname = strip_raw_ident(tview.def_name(cdef));
                    if !fname.is_empty() {
                        on_field(ActiveAdtField::Named {
                            name: fname,
                            sig: fsig,
                            def_id: GlobalDefId {
                                crate_id: td.crate_id,
                                local_def: cidx as u32,
                            },
                        });
                    }
                    true
                },
            );
            if !found_named && pkind == DefKind::Struct {
                let (_, tsig) = tview.def_sig(pdef);
                on_field(ActiveAdtField::TupleStruct {
                    sig: tsig,
                    owner_mod: td_mod,
                    inline_path: &[],
                });
            }
        }
        (head, file_mod)
    }

    /// Zero-allocation Overlay+Shard visitor over active impl blocks matching `ty_head` (plus
    /// optional `extra_fps` / `alias_head`). `rec_prefilter` runs BEFORE loading a shard so
    /// cold crates never fault in. Returning `false` from `f` stops iteration early.
    /// Returns `true` if `max_shard_impls` was exceeded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn visit_active_impls_for_head(
        &mut self,
        ty_head: &str,
        alias_head: Option<&str>,
        extra_fps: &[u64],
        inherent_only: bool,
        trait_head_filter: Option<&str>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        max_shard_impls: Option<usize>,
        mut ov_crate_ok: impl FnMut(u16) -> bool,
        mut rec_prefilter: impl FnMut(rsym_store::ImplRecord) -> bool,
        mut f: impl for<'a> FnMut(&mut Self, ActiveImplRef<'a>) -> bool,
    ) -> bool {
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !ov_crate_ok(of.crate_id) || !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if inherent_only && !imp.is_inherent {
                        continue;
                    }
                    if let Some(th) = trait_head_filter
                        && (imp.is_inherent || imp.trait_head.as_deref() != Some(th))
                    {
                        continue;
                    }
                    if imp.self_type_head != ty_head
                        && alias_head != Some(imp.self_type_head.as_str())
                    {
                        continue;
                    }
                    if !self.resolver.is_overlay_impl_cfg_active(of, imp) {
                        continue;
                    }
                    let imp_inline = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.as_slice())
                        .unwrap_or(&[]);
                    if !f(
                        self,
                        ActiveImplRef::Overlay {
                            of,
                            imp,
                            inline_path: imp_inline,
                        },
                    ) {
                        return false;
                    }
                }
            }
        }
        let world_ref = self.resolver.world();
        let cache = self.resolver.cache();
        let ov = self.overlay;
        let mut seen_impls: FxHashSet<(u16, u32)> = FxHashSet::default();
        let mut shard_scanned = 0usize;
        for fp in self_ty_fps_for_head(ty_head)
            .into_iter()
            .flatten()
            .chain(extra_fps.iter().copied())
        {
            for rec in world_ref.impls_for_self_ty(fp) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return false;
                }
                if inherent_only && rec.trait_key != 0 {
                    continue;
                }
                if !rec_prefilter(rec) {
                    continue;
                }
                let icid = rec.crate_idx();
                let impl_idx = rec.local_def_id();
                if !world_ref.is_cfg_active(icid, rec.cfg_id()) {
                    continue;
                }
                if !seen_impls.insert((icid, impl_idx)) {
                    continue;
                }
                shard_scanned += 1;
                if max_shard_impls.is_some_and(|lim| shard_scanned > lim) {
                    return true;
                }
                let Some(shard) = cache.get_shard(icid) else {
                    continue;
                };
                let view = shard.view();
                let Some(idef) = view.defs().get(impl_idx as usize) else {
                    continue;
                };
                if ov.is_some_and(|o| o.is_file_dirty(icid, idef.file_id))
                    || !self.is_shard_file_active(icid, idef.file_id)
                {
                    continue;
                }
                if unpack_kind(idef.kind_flags) != DefKind::Impl {
                    continue;
                }
                let (icfg, isig) = view.def_sig(idef);
                if !world_ref.is_cfg_active(icid, icfg) {
                    continue;
                }
                if !f(
                    self,
                    ActiveImplRef::Shard {
                        crate_id: icid,
                        local_def: impl_idx,
                        view: &view,
                        idef,
                        sig: isig,
                    },
                ) {
                    return false;
                }
            }
        }
        false
    }

    /// Collect dot-member completion candidates (`recv.|` / `recv.pre|`) along the Rust Autoderef
    /// ladder for `receiver_ty` inside the current ephemeral `Tier2Session`.
    ///
    /// Zero doc I/O, zero `CrateModTree` builds on external/sysroot crates (uses `direct_children_fast`),
    /// respects visibility, `prefix`, `cancel`, and caps tightly at `limit`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_dot_members(
        &mut self,
        scope: super::ModScope<'_>,
        param_env: &FnParamEnv,
        receiver_ty: &TypeExpr,
        in_async_ctx: bool,
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
        opts: super::DotCompleteOpts<'_>,
        rank_ctx: super::DotRankContext<'_>,
    ) -> CompletionResult {
        self.collect_dot_members_inner(
            scope,
            param_env,
            receiver_ty,
            in_async_ctx,
            in_scope_traits,
            opts,
            rank_ctx,
            true,
        )
    }

    /// Check whether an impl signature's `self_type_path` matches `ty_def` (or is indeterminate).
    fn impl_sig_self_matches_adt(
        &mut self,
        ty_def: Option<GlobalDefId>,
        icid: u16,
        imod: u32,
        inline_path: &[String],
        imp_sig: &str,
    ) -> bool {
        let Some(td) = ty_def else {
            return true;
        };
        let hdr = parse_impl_header(imp_sig);
        self.impl_self_path_matches_adt(
            td,
            icid,
            imod,
            inline_path,
            &hdr.self_type_path,
            hdr.self_type_is_global,
        )
    }

    /// Validate that an unimported candidate trait `utd` from an impl block is a real, publicly
    /// importable trait with a method matching `prefix` and satisfied impl bounds.
    fn is_valid_unimported_trait_impl(
        &mut self,
        utd: GlobalDefId,
        impl_scope: super::session::BoundScope<'_>,
        imp_sig: &str,
        step: DotStepContext<'_>,
        ctx: DotCompleteCtx<'_>,
    ) -> bool {
        let Some(tinfo) = self.resolver.def_info(utd, self.overlay) else {
            return false;
        };
        tinfo.kind == DefKind::Trait
            && self.trait_has_matching_method(utd, ctx.opts.prefix, false)
            && self.is_unimported_trait_importable(
                utd,
                tinfo.vis,
                strip_raw_ident(&tinfo.name),
                ctx.scope.crate_id,
                ctx.scope.from_mod,
                ctx.scope.inline_path,
            )
            && self.impl_satisfies_completion_bounds(
                super::session::BoundCtx::new(
                    impl_scope,
                    super::session::BoundScope::new(
                        ctx.scope.crate_id,
                        ctx.scope.from_mod,
                        ctx.scope.inline_path,
                    ),
                    ctx.param_env,
                ),
                imp_sig,
                step.unref_step,
                step.ty_def,
            )
    }

    /// Emit a single canonical stdlib trait method candidate (prelude blanket or extra std trait).
    fn emit_std_trait_method_candidate(
        &self,
        trait_gid: GlobalDefId,
        mname: &str,
        rank_tier_import: (u8, u8, bool),
        allow_snippet: bool,
        detail_override: Option<String>,
        acc: &mut DotCompleteAcc,
    ) {
        let (mrank, tier, needs_import) = rank_tier_import;
        let Some(method_gid) = self
            .resolver
            .find_direct_child_by_name(trait_gid, mname, true, self.overlay)
            .into_iter()
            .find(|&d| {
                self.resolver
                    .def_info(d, self.overlay)
                    .is_some_and(|i| i.kind == DefKind::Fn && i.has_self_param)
            })
        else {
            return;
        };
        if !acc.seen_methods.insert(mname.to_owned()) {
            return;
        }
        let msig = self
            .resolver
            .def_info(method_gid, self.overlay)
            .map(|i| i.signature)
            .unwrap_or_default();
        let (mut label_detail, insert_snippet) =
            crate::completion::completion_detail_and_snippet_with_cfg(
                "method",
                mname,
                &msig,
                allow_snippet,
                true,
                None,
            );
        if let Some(ov) = detail_override {
            label_detail = Some(ov);
        }
        acc.raw_items.push((
            mrank,
            tier,
            0,
            CompletionCandidate {
                label: mname.to_owned(),
                kind: "method".to_owned(),
                detail: label_detail.clone(),
                label_detail,
                insert_snippet,
                sort_tier: tier,
                def_id: Some(method_gid),
                needs_import,
                text_edit: None,
            },
        ));
    }

    fn collect_raw_ptr_dot_members(
        receiver_ty: &TypeExpr,
        prefix: &str,
        allow_fuzzy: bool,
        allow_snippet: bool,
    ) -> CompletionResult {
        let is_mut_ptr = matches!(
            receiver_ty.effective_outer_wrapper(),
            crate::sig::OuterWrapper::MutablePtr
        );
        let mut items: Vec<CompletionCandidate> = Vec::new();
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        let extra = if is_mut_ptr {
            crate::std_tables::MUT_PTR_METHODS
        } else {
            &[]
        };
        for &(name, detail, snip) in extra
            .iter()
            .chain(crate::std_tables::CONST_PTR_METHODS.iter())
        {
            if !seen.insert(name) {
                continue;
            }
            if Self::rank_dot_name(name, prefix, allow_fuzzy).is_some() {
                items.push(CompletionCandidate {
                    label: name.to_owned(),
                    kind: "method".to_owned(),
                    detail: Some(detail.to_owned()),
                    label_detail: Some(detail.to_owned()),
                    insert_snippet: if allow_snippet {
                        Some(snip.to_owned())
                    } else {
                        None
                    },
                    def_id: None,
                    needs_import: false,
                    sort_tier: 0,
                    text_edit: None,
                });
            }
        }
        CompletionResult {
            items,
            is_incomplete: false,
        }
    }

    fn collect_async_future_dot_members(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        ladder: &[TypeExpr],
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
        rank_ctx: super::DotRankContext<'_>,
        allow_chain: bool,
        acc: &mut DotCompleteAcc,
    ) {
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            ..
        } = ctx.scope;
        let prefix = ctx.opts.prefix;
        let allow_snippet = ctx.opts.allow_snippet;
        let future_hash = hash64_str("Future");
        let into_future_hash = hash64_str("IntoFuture");
        let mut future_output_ty: Option<Option<TypeExpr>> = None;
        for step in ladder {
            let head = step.head_name().unwrap_or("");
            if (step.is_impl_trait || step.is_dyn_trait) && matches!(head, "Future" | "IntoFuture")
            {
                let out = step
                    .assoc_bindings
                    .iter()
                    .find(|(k, _)| k == "Output")
                    .map(|(_, v)| v.clone());
                future_output_ty = Some(out);
                break;
            }
            if !head.is_empty() && head != "(tuple)" {
                let world_ref = self.resolver.world();
                let has_future_impl = self_ty_fps_for_head(head)
                    .into_iter()
                    .flatten()
                    .flat_map(|fp| world_ref.impls_for_self_ty(fp))
                    .any(|rec| {
                        (rec.trait_key == future_hash || rec.trait_key == into_future_hash)
                            && world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                    });
                if has_future_impl {
                    future_output_ty = Some(None);
                    break;
                }
            }
        }
        let Some(out_ty_opt) = future_output_ty else {
            return;
        };
        if let Some(await_rank) = Self::rank_dot_name("await", prefix, false)
            && await_rank <= 2
        {
            let detail = out_ty_opt
                .as_ref()
                .map(TypeExpr::display_string)
                .or_else(|| Some("await".to_owned()));
            acc.raw_items.push((
                await_rank,
                0,
                0,
                CompletionCandidate {
                    label: "await".to_owned(),
                    kind: "keyword".to_owned(),
                    detail: detail.clone(),
                    label_detail: detail,
                    insert_snippet: None,
                    sort_tier: 0,
                    def_id: None,
                    needs_import: false,
                    text_edit: None,
                },
            ));
        }
        if self.has_sysroot_core
            && let Some(if_rank) = Self::rank_dot_name("into_future", prefix, false)
            && !acc.seen_methods.contains("into_future")
            && let Some(if_trait) = self
                .resolver
                .find_std_lang_trait_fast(from_crate, "IntoFuture")
            && let Some(if_method) = self
                .resolver
                .find_direct_child_by_name(if_trait, "into_future", true, self.overlay)
                .into_iter()
                .next()
        {
            let edition = self.resolver.crate_edition(from_crate);
            let in_prelude = edition >= 2024
                && !self.resolver.is_no_implicit_prelude(
                    from_crate,
                    from_mod,
                    inline_path,
                    self.overlay,
                );
            let in_scope = in_prelude || {
                let mut one_key = FxHashSet::default();
                one_key.insert(into_future_hash);
                self.resolver
                    .collect_in_scope_traits_filtered(
                        from_crate,
                        from_mod,
                        inline_path,
                        self.overlay,
                        Some(&one_key),
                    )
                    .iter()
                    .any(|(_, g)| *g == Some(if_trait))
            };
            if acc.seen_methods.insert("into_future".to_owned()) {
                let msig = self
                    .resolver
                    .def_info(if_method, self.overlay)
                    .map(|i| i.signature)
                    .unwrap_or_default();
                let (label_detail, insert_snippet) =
                    crate::completion::completion_detail_and_snippet_with_cfg(
                        "method",
                        "into_future",
                        &msig,
                        allow_snippet,
                        true,
                        None,
                    );
                acc.raw_items.push((
                    if_rank,
                    3,
                    0,
                    CompletionCandidate {
                        label: "into_future".to_owned(),
                        kind: "method".to_owned(),
                        detail: label_detail.clone(),
                        label_detail,
                        insert_snippet,
                        sort_tier: if in_scope { 2 } else { 3 },
                        def_id: Some(if_method),
                        needs_import: !in_scope,
                        text_edit: None,
                    },
                ));
            }
        }
        if allow_chain
            && let Some(ref out_ty) = out_ty_opt
            && (prefix.is_empty() || prefix.starts_with("await"))
        {
            let inner = self.collect_dot_members_inner(
                ctx.scope,
                ctx.param_env,
                out_ty,
                false,
                in_scope_traits,
                super::DotCompleteOpts {
                    prefix: "",
                    allow_snippet,
                    limit: 24,
                    ..ctx.opts
                },
                rank_ctx,
                false,
            );
            for it in inner.items {
                if it.kind != "method" || it.needs_import {
                    continue;
                }
                let lbl = format!("await.{}", it.label);
                if let Some(mrank) = Self::rank_dot_name(&lbl, prefix, false)
                    .or_else(|| Self::rank_dot_name(&it.label, prefix, false))
                    && acc.seen_methods.insert(lbl.clone())
                {
                    let ins = Some(match it.insert_snippet {
                        Some(s) => format!("await.{s}"),
                        None => format!("await.{}", it.label),
                    });
                    acc.raw_items.push((
                        mrank,
                        2,
                        0,
                        CompletionCandidate {
                            label: lbl,
                            kind: "method".to_owned(),
                            detail: it.detail,
                            label_detail: it.label_detail,
                            insert_snippet: ins,
                            sort_tier: 2,
                            def_id: it.def_id,
                            needs_import: false,
                            text_edit: None,
                        },
                    ));
                }
            }
        }
    }

    fn collect_step_fields_for_dot(
        &self,
        ctx: DotCompleteCtx<'_>,
        step_idx: usize,
        unref_step: &TypeExpr,
        ty_def: Option<GlobalDefId>,
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
        acc: &mut DotCompleteAcc,
    ) -> (Option<String>, Option<(u16, u32)>) {
        let prefix = ctx.opts.prefix;
        if unref_step.is_tuple() {
            for (idx, et) in unref_step.args.iter().enumerate() {
                let label = idx.to_string();
                if let Some(mrank) = Self::rank_dot_name(&label, prefix, false)
                    && acc.seen_fields.insert(label.clone())
                {
                    let ty_str = et.display_string();
                    acc.raw_items.push((
                        mrank,
                        0,
                        step_idx,
                        CompletionCandidate {
                            label,
                            kind: "field".to_owned(),
                            detail: Some(ty_str.clone()),
                            label_detail: Some(ty_str),
                            insert_snippet: None,
                            sort_tier: 0,
                            def_id: None,
                            needs_import: false,
                            text_edit: None,
                        },
                    ));
                }
            }
            return (None, None);
        }
        let Some(td) = ty_def else {
            return (None, None);
        };
        self.visit_adt_fields(
            td,
            ctx.scope.crate_id,
            ctx.scope.from_mod,
            ctx.eff_from_mod,
            ctx.scope.inline_path,
            from_crate_view,
            |ev| match ev {
                ActiveAdtField::Named { name, sig, def_id } => {
                    let Some(mrank) = Self::rank_dot_name(
                        name,
                        prefix,
                        ctx.allow_fuzzy && acc.raw_items.is_empty(),
                    ) else {
                        return;
                    };
                    self.try_push_dot_completion_item(
                        "field",
                        name,
                        sig,
                        td.crate_id,
                        def_id,
                        false,
                        mrank,
                        0,
                        step_idx,
                        false,
                        &mut acc.seen_fields,
                        &mut acc.seen_fuzzy_fields,
                        &mut acc.raw_items,
                        &mut acc.fuzzy_items,
                    );
                }
                ActiveAdtField::TupleStruct {
                    sig: tsig,
                    owner_mod: td_mod,
                    inline_path: td_inline,
                } => {
                    let (pg, tuple_fields) = crate::sig::parse_adt_generics_and_tuple_fields(tsig);
                    if tuple_fields.is_empty() {
                        return;
                    }
                    let vis_details = crate::sig::parse_adt_tuple_field_vis_details(tsig);
                    let mut subst = FxHashMap::default();
                    for (gp, arg) in pg.type_params.iter().zip(unref_step.args.iter()) {
                        subst.insert(gp.name.clone(), arg.clone());
                    }
                    for (idx, fty) in tuple_fields.iter().enumerate() {
                        let (fvis, ref pub_in) = vis_details
                            .get(idx)
                            .cloned()
                            .unwrap_or((Visibility::Private, None));
                        if !self.resolver.item_visible_from_fast(
                            ctx.scope.crate_id,
                            ctx.scope.from_mod,
                            ctx.eff_from_mod,
                            ctx.scope.inline_path,
                            td.crate_id,
                            td_mod,
                            td_inline,
                            fvis,
                            pub_in.as_ref().map(|(s, g)| (s.as_slice(), *g)),
                            None,
                            from_crate_view,
                            self.overlay,
                        ) {
                            continue;
                        }
                        let label = idx.to_string();
                        if let Some(mrank) = Self::rank_dot_name(&label, prefix, false)
                            && acc.seen_fields.insert(label.clone())
                        {
                            let ty_str = fty.substitute_params(&subst).display_string();
                            acc.raw_items.push((
                                mrank,
                                0,
                                step_idx,
                                CompletionCandidate {
                                    label,
                                    kind: "field".to_owned(),
                                    detail: Some(ty_str.clone()),
                                    label_detail: Some(ty_str),
                                    insert_snippet: None,
                                    sort_tier: 0,
                                    def_id: None,
                                    needs_import: false,
                                    text_edit: None,
                                },
                            ));
                        }
                    }
                }
            },
        )
    }

    fn collect_step_inherent_methods_for_dot(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        step: DotStepContext<'_>,
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
        acc: &mut DotCompleteAcc,
    ) {
        if step.ty_head.is_empty() {
            return;
        }
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            ..
        } = ctx.scope;
        let prefix = ctx.opts.prefix;
        let inferred_alias_head = if step.alias_head.is_none()
            && !step.unref_step.args.is_empty()
            && let Some(td) = step.ty_def
        {
            self.find_matching_same_mod_type_alias_for_adt(td, step.ty_head, step.unref_step)
                .map(|(_, name, _)| name)
        } else {
            None
        };
        let eff_alias_head = step.alias_head.or(inferred_alias_head.as_deref());
        let world_ref = self.resolver.world();
        let mut needs_same_crate_disambig: Option<bool> = None;
        let mut extra_fps = [0u64; 2];
        let mut extra_len = 0usize;
        if step.unref_step.is_dyn_trait
            || step
                .ty_def
                .is_some_and(|td| self.resolver.def_kind(td, self.overlay) == Some(DefKind::Trait))
        {
            extra_fps[extra_len] = hash64_str(&format!("dyn {}", step.ty_head));
            extra_len += 1;
        }
        if let Some(ah) = eff_alias_head.filter(|ah| *ah != step.ty_head) {
            extra_fps[extra_len] = hash64_str(ah);
            extra_len += 1;
        }
        let hit_lim = self.visit_active_impls_for_head(
            step.ty_head,
            eff_alias_head,
            &extra_fps[..extra_len],
            true,
            None,
            ctx.opts.cancel,
            Some(128),
            |cid| step.ty_def.is_none_or(|td| cid == td.crate_id),
            |rec| {
                let icid = rec.crate_idx();
                step.ty_def.is_none_or(|td| {
                    icid == td.crate_id
                        || step.raw_ty_def.is_some_and(|rd| icid == rd.crate_id)
                        || (matches!(world_ref.crate_name(td.crate_id), "core" | "alloc" | "std")
                            && matches!(world_ref.crate_name(icid), "core" | "alloc" | "std"))
                })
            },
            |sess, imp_ref| match imp_ref {
                ActiveImplRef::Overlay {
                    of,
                    imp,
                    inline_path: imp_inline,
                } => {
                    let mut imp_bounds_ok: Option<bool> = None;
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && cd.has_self_param
                            && sess.resolver.is_overlay_def_cfg_active(of, cd)
                            && sess.resolver.item_visible_from_fast(
                                from_crate,
                                from_mod,
                                ctx.eff_from_mod,
                                inline_path,
                                of.crate_id,
                                of.owning_mod,
                                imp_inline,
                                cd.vis,
                                None,
                                (cd.vis == Visibility::PubIn).then_some(cd.signature.as_str()),
                                from_crate_view,
                                sess.overlay,
                            )
                        {
                            let cname = strip_raw_ident(&cd.name);
                            if !cname.is_empty()
                                && let Some(mrank) = Self::rank_dot_name(
                                    cname,
                                    prefix,
                                    ctx.allow_fuzzy && acc.raw_items.is_empty(),
                                )
                            {
                                let bounds_ok = *imp_bounds_ok.get_or_insert_with(|| {
                                    if let Some(td) = step.ty_def
                                        && !sess.overlay_inherent_impl_matches_target_def(
                                            td,
                                            of.crate_id,
                                            of.file_id,
                                            of.owning_mod,
                                            imp_inline,
                                            &imp.signature,
                                        )
                                    {
                                        return false;
                                    }
                                    sess.impl_satisfies_completion_bounds(
                                        super::session::BoundCtx::new(
                                            super::session::BoundScope::new(
                                                of.crate_id,
                                                of.owning_mod,
                                                imp_inline,
                                            ),
                                            super::session::BoundScope::new(
                                                from_crate,
                                                from_mod,
                                                inline_path,
                                            ),
                                            ctx.param_env,
                                        ),
                                        &imp.signature,
                                        step.unref_step,
                                        step.ty_def,
                                    )
                                });
                                if !bounds_ok {
                                    break;
                                }
                                sess.try_push_dot_completion_item(
                                    "method",
                                    cname,
                                    &cd.signature,
                                    of.crate_id,
                                    of.global_def_id(cidx),
                                    ctx.opts.allow_snippet,
                                    mrank,
                                    1,
                                    step.step_idx,
                                    false,
                                    &mut acc.seen_methods,
                                    &mut acc.seen_fuzzy_methods,
                                    &mut acc.raw_items,
                                    &mut acc.fuzzy_items,
                                );
                            }
                        }
                    }
                    true
                }
                ActiveImplRef::Shard {
                    crate_id: icid,
                    local_def: impl_idx,
                    view,
                    idef,
                    sig: isig,
                } => {
                    let hdr = parse_impl_header(isig);
                    if !hdr.self_type_head.is_empty()
                        && hdr.self_type_head != step.ty_head
                        && eff_alias_head != Some(hdr.self_type_head.as_str())
                    {
                        return true;
                    }
                    let imod_opt = (icid == from_crate || step.td_file_mod.is_some())
                        .then(|| Resolver::def_owner_mod_fast(view, impl_idx));
                    if let (Some(td), Some((td_file, td_mod)), Some(imod)) =
                        (step.ty_def, step.td_file_mod, imod_opt)
                        && (icid != td.crate_id || idef.file_id != td_file || imod != td_mod)
                        && !hdr.self_type_path.is_empty()
                    {
                        let disambig = icid != td.crate_id
                            || *needs_same_crate_disambig.get_or_insert_with(|| {
                                world_ref
                                    .lookup_exact_symbol(step.ty_head)
                                    .into_iter()
                                    .filter(|&(cid, _, k)| {
                                        cid == td.crate_id
                                            && matches!(
                                                k,
                                                DefKind::Struct
                                                    | DefKind::Enum
                                                    | DefKind::Union
                                                    | DefKind::TypeAlias
                                            )
                                    })
                                    .nth(1)
                                    .is_some()
                            });
                        if disambig
                            && !sess.impl_self_path_matches_adt(
                                td,
                                icid,
                                imod,
                                &[],
                                &hdr.self_type_path,
                                hdr.self_type_is_global,
                            )
                        {
                            return true;
                        }
                    }
                    let impl_mod = imod_opt.unwrap_or(MOD_ROOT);
                    let mut vis_chk = ShardVisChecker::new(
                        icid,
                        impl_mod,
                        from_crate,
                        from_mod,
                        ctx.eff_from_mod,
                        inline_path,
                        from_crate_view,
                    );
                    let mut impl_bounds_ok: Option<bool> = None;

                    let mut matching_methods: Vec<(usize, u8)> = Vec::new();
                    sess.visit_shard_parent_children(icid, view, impl_idx, idef, |idx, cdef| {
                        if unpack_kind(cdef.kind_flags) != DefKind::Fn
                            || (cdef.kind_flags & DEF_FLAG_HAS_SELF_PARAM) == 0
                        {
                            return true;
                        }
                        if !vis_chk.is_visible(
                            sess.resolver,
                            sess.overlay,
                            view,
                            cdef,
                            from_crate_view,
                        ) {
                            return true;
                        }
                        let (ccfg, _) = view.def_sig(cdef);
                        if !world_ref.is_cfg_active(icid, ccfg) {
                            return true;
                        }
                        let cname = strip_raw_ident(view.def_name(cdef));
                        if !cname.is_empty()
                            && let Some(mrank) = Self::rank_dot_name(
                                cname,
                                prefix,
                                ctx.allow_fuzzy && acc.raw_items.is_empty(),
                            )
                        {
                            matching_methods.push((idx, mrank));
                        }
                        true
                    });
                    let defs = view.defs();
                    for (idx, mrank) in matching_methods {
                        let cdef = &defs[idx];
                        let (_, csig) = view.def_sig(cdef);
                        let cname = strip_raw_ident(view.def_name(cdef));
                        let bounds_ok = *impl_bounds_ok.get_or_insert_with(|| {
                            sess.impl_satisfies_completion_bounds(
                                super::session::BoundCtx::new(
                                    super::session::BoundScope::new(icid, impl_mod, &[]),
                                    super::session::BoundScope::new(
                                        from_crate,
                                        from_mod,
                                        inline_path,
                                    ),
                                    ctx.param_env,
                                ),
                                isig,
                                step.unref_step,
                                step.ty_def,
                            )
                        });
                        if !bounds_ok {
                            break;
                        }
                        sess.try_push_dot_completion_item(
                            "method",
                            cname,
                            csig,
                            icid,
                            GlobalDefId {
                                crate_id: icid,
                                local_def: idx as u32,
                            },
                            ctx.opts.allow_snippet,
                            mrank,
                            1,
                            step.step_idx,
                            false,
                            &mut acc.seen_methods,
                            &mut acc.seen_fuzzy_methods,
                            &mut acc.raw_items,
                            &mut acc.fuzzy_items,
                        );
                        if acc.raw_items.len() >= ctx.raw_cap {
                            acc.truncated = true;
                            return false;
                        }
                    }
                    acc.raw_items.len() < ctx.raw_cap
                }
            },
        );
        if hit_lim {
            acc.truncated = true;
        }
    }

    fn collect_step_param_bound_methods_for_dot(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        step_idx: usize,
        unref_step: &TypeExpr,
        acc: &mut DotCompleteAcc,
    ) {
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            enclosing_item,
        } = ctx.scope;
        if unref_step.path.len() == 1
            && !unref_step.is_global
            && let Some(bounds) = ctx.param_env.bounds_by_param.get(&unref_step.path[0])
        {
            for b in bounds {
                let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                for td in self.resolve_path_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &segs,
                    b.is_global,
                ) {
                    self.collect_trait_methods_fast(
                        td,
                        DotTraitCollectSpec {
                            prefix: ctx.opts.prefix,
                            allow_fuzzy: ctx.allow_fuzzy,
                            allow_snippet: ctx.opts.allow_snippet,
                            step_idx,
                            tier: 1,
                            needs_import: false,
                        },
                        acc,
                    );
                }
            }
        } else if unref_step.path.len() == 2
            && !unref_step.is_global
            && let Some(owner_bounds) = ctx.param_env.bounds_by_param.get(&unref_step.path[0])
        {
            let assoc_name = unref_step.path[1].as_str();
            let mut assoc_bound_traits: Vec<GlobalDefId> = Vec::new();
            for ob in owner_bounds {
                let osegs: Vec<&str> = ob.trait_path.iter().map(String::as_str).collect();
                for otd in self.resolve_path_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &osegs,
                    ob.is_global,
                ) {
                    for aid in self.resolver.find_trait_assoc_item_by_kind(
                        otd,
                        assoc_name,
                        |k| k == DefKind::TypeAlias,
                        self.overlay,
                    ) {
                        if let Some(ainfo) = self.resolver.def_info(aid, self.overlay)
                            && ainfo.kind == DefKind::TypeAlias
                        {
                            for sb in crate::sig::parse_assoc_type_bounds(&ainfo.signature) {
                                let bsegs: Vec<&str> =
                                    sb.trait_path.iter().map(String::as_str).collect();
                                for btd in self.resolve_path_cached(
                                    aid.crate_id,
                                    ainfo.owner_mod,
                                    &[],
                                    None,
                                    &bsegs,
                                    sb.is_global,
                                ) {
                                    if !assoc_bound_traits.contains(&btd) {
                                        assoc_bound_traits.push(btd);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !assoc_bound_traits.is_empty() {
                let mut wanted_keys: FxHashSet<u64> = FxHashSet::default();
                for &btd in &assoc_bound_traits {
                    if let Some(bi) = self.resolver.def_info(btd, self.overlay) {
                        wanted_keys.insert(hash64_str(strip_raw_ident(&bi.name)));
                    }
                }
                let scoped = self.resolver.collect_in_scope_traits_filtered(
                    from_crate,
                    from_mod,
                    inline_path,
                    self.overlay,
                    Some(&wanted_keys),
                );
                for btd in assoc_bound_traits {
                    let Some(bi) = self.resolver.def_info(btd, self.overlay) else {
                        continue;
                    };
                    if bi.kind != DefKind::Trait {
                        continue;
                    }
                    let bname = strip_raw_ident(&bi.name);
                    let in_scope = scoped
                        .iter()
                        .any(|(n, gopt)| *gopt == Some(btd) || (gopt.is_none() && n == bname));
                    if !in_scope
                        && !self.is_unimported_trait_importable(
                            btd,
                            bi.vis,
                            bname,
                            from_crate,
                            from_mod,
                            inline_path,
                        )
                    {
                        continue;
                    }
                    self.collect_trait_methods_fast(
                        btd,
                        DotTraitCollectSpec {
                            prefix: ctx.opts.prefix,
                            allow_fuzzy: ctx.allow_fuzzy,
                            allow_snippet: ctx.opts.allow_snippet,
                            step_idx,
                            tier: if in_scope { 1 } else { 2 },
                            needs_import: !in_scope,
                        },
                        acc,
                    );
                }
            }
        }
    }

    fn collect_step_trait_methods_for_dot(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        step: DotStepContext<'_>,
        ladder: &[TypeExpr],
        in_scope_traits: &Option<Vec<(String, Option<GlobalDefId>)>>,
        ts: &mut DotTraitScanState,
        acc: &mut DotCompleteAcc,
    ) {
        if step.ty_head.is_empty() || acc.raw_items.len() >= ctx.raw_cap {
            return;
        }
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            ..
        } = ctx.scope;
        let prefix = ctx.opts.prefix;
        let allow_fuzzy = ctx.allow_fuzzy;
        let allow_snippet = ctx.opts.allow_snippet;
        let world_ref = self.resolver.world();
        let has_any_trait_impl = self_ty_fps_for_head(step.ty_head)
            .into_iter()
            .flatten()
            .any(|fp| {
                world_ref
                    .impls_for_self_ty(fp)
                    .iter()
                    .any(|r| r.trait_key != 0)
            })
            || self.overlay.is_some_and(|ov| {
                ov.all_files().any(|of| {
                    of.impls
                        .iter()
                        .any(|imp| !imp.is_inherent && imp.self_type_head == step.ty_head)
                })
            });
        let has_param_or_trait_obj = step.unref_step.is_impl_trait
            || step.unref_step.is_dyn_trait
            || (!step.unref_step.is_global
                && step.unref_step.path.len() == 1
                && ctx
                    .param_env
                    .bounds_by_param
                    .contains_key(&step.unref_step.path[0]));
        if !has_any_trait_impl && !has_param_or_trait_obj {
            return;
        }
        if step.step_idx > 0
            && in_scope_traits.is_none()
            && step.step_ty.head_name().is_some_and(|h| h != step.ty_head)
        {
            ts.scope_traits_ready = false;
            ts.filtered_scope_traits_owned = None;
            ts.merged_fn_traits_owned = None;
            ts.scope_by_hash.clear();
            ts.ladder_trait_keys = None;
        }
        if !ts.scope_traits_ready {
            ts.scope_traits_ready = true;
            let wanted = ts.ladder_trait_keys.get_or_insert_with(|| {
                let mut keys: FxHashSet<u64> = FxHashSet::default();
                let mut add_head = |h: &str| {
                    if h.is_empty() {
                        return;
                    }
                    for fp in self_ty_fps_for_head(h).into_iter().flatten() {
                        for r in world_ref.impls_for_self_ty(fp) {
                            if r.trait_key != 0 {
                                keys.insert(r.trait_key);
                            }
                        }
                    }
                    if let Some(ov) = self.overlay {
                        for of in ov.all_files() {
                            for imp in &of.impls {
                                if !imp.is_inherent
                                    && imp.self_type_head == h
                                    && let Some(ref th) = imp.trait_head
                                {
                                    keys.insert(hash64_str(th));
                                }
                            }
                        }
                    }
                };
                add_head(step.ty_head);
                for st in ladder {
                    if let Some(h) = st.head_name()
                        && h != step.ty_head
                    {
                        add_head(h);
                    }
                }
                keys
            });
            let base_traits: &[(String, Option<GlobalDefId>)] =
                if let Some(existing) = in_scope_traits.as_deref() {
                    existing
                } else {
                    ts.filtered_scope_traits_owned.get_or_insert_with(|| {
                        self.resolver.collect_in_scope_traits_filtered(
                            from_crate,
                            from_mod,
                            inline_path,
                            self.overlay,
                            Some(wanted),
                        )
                    })
                };
            if !self.pending_fn_local_uses.is_empty() {
                let local_traits =
                    self.resolve_pending_fn_local_traits(from_crate, from_mod, inline_path);
                if !local_traits.is_empty() {
                    let mut combined = base_traits.to_vec();
                    for (name, gid_opt) in local_traits {
                        if !combined.iter().any(|(_, g)| *g == gid_opt) {
                            combined.push((name, gid_opt));
                        }
                    }
                    ts.merged_fn_traits_owned = Some(combined);
                }
            }
            let traits: &[(String, Option<GlobalDefId>)] =
                ts.merged_fn_traits_owned.as_deref().unwrap_or(base_traits);
            for (tname, gid_opt) in traits.iter() {
                ts.scope_by_hash
                    .entry(hash64_str(tname))
                    .or_insert_with(|| (tname.clone(), *gid_opt));
            }
            if let Some((ref enc_tname, enc_tgid)) = ctx.param_env.enclosing_impl_trait {
                ts.scope_by_hash
                    .entry(hash64_str(enc_tname))
                    .or_insert_with(|| (enc_tname.clone(), enc_tgid));
                if let Some(tgid) = enc_tgid {
                    let mut q = std::collections::VecDeque::from([tgid]);
                    let mut seen_sup: FxHashSet<GlobalDefId> = FxHashSet::default();
                    seen_sup.insert(tgid);
                    while let Some(cur) = q.pop_front() {
                        if seen_sup.len() >= 16 {
                            break;
                        }
                        for sup in self.resolver.trait_super_traits(cur, self.overlay) {
                            if seen_sup.insert(sup)
                                && let Some(sinfo) = self.resolver.def_info(sup, self.overlay)
                                && sinfo.kind == DefKind::Trait
                            {
                                ts.scope_by_hash
                                    .entry(hash64_str(&sinfo.name))
                                    .or_insert_with(|| (sinfo.name, Some(sup)));
                                q.push_back(sup);
                            }
                        }
                    }
                }
            }
        }
        let world_ref = self.resolver.world();
        let ty_is_workspace = step.ty_def.is_some_and(|td| {
            is_overlay_def(td.local_def)
                || world_ref
                    .crates()
                    .get(td.crate_id as usize)
                    .is_some_and(|c| c.is_workspace != 0)
        });
        let ty_is_sysroot = step.ty_def.is_none()
            || step.ty_def.is_some_and(|td| {
                matches!(world_ref.crate_name(td.crate_id), "core" | "alloc" | "std")
            });
        let want_unimported = !prefix.is_empty()
            && acc.raw_items.len() < ctx.raw_cap
            && (prefix.len() >= 2 || ty_is_workspace);
        if ts.scope_by_hash.is_empty() && !want_unimported {
            return;
        }
        let max_unimported_traits = if prefix.len() == 1 { 4 } else { 16 };
        let max_unimported_inspect = if prefix.len() == 1 { 8 } else { 24 };
        let mut unimported_inspected = 0usize;
        let mut seen_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
        let mut seen_trait_keys: FxHashSet<u64> = FxHashSet::default();
        let mut unimported_seen_defs: FxHashSet<GlobalDefId> = FxHashSet::default();
        let sys_ids = self.resolver.sysroot_crate_ids();

        let resolve_prelude_trait = |resolver: &Resolver,
                                     tname: &str,
                                     cache: &mut FxHashMap<String, Option<GlobalDefId>>|
         -> Option<GlobalDefId> {
            if let Some(&cached) = cache.get(tname) {
                return cached;
            }
            let mut found = None;
            for sys_cid in sys_ids.into_iter().flatten() {
                for (cid, ldef, kind) in world_ref.lookup_exact_symbol(tname) {
                    if cid == sys_cid
                        && kind == DefKind::Trait
                        && let Some(sh) = resolver.cache().get_shard(cid)
                        && let Some(rec) = sh.view().defs().get(ldef as usize)
                        && unpack_vis(rec.kind_flags) == Visibility::Pub
                    {
                        let (cfg_id, _) = sh.view().def_sig(rec);
                        if world_ref.is_cfg_active(cid, cfg_id) {
                            found = Some(GlobalDefId {
                                crate_id: cid,
                                local_def: ldef,
                            });
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            cache.insert(tname.to_owned(), found);
            found
        };

        let allow_shard_unimp_crate = |icid: u16, empty_raw: bool| -> bool {
            let impl_is_ws = world_ref
                .crates()
                .get(icid as usize)
                .is_some_and(|c| c.is_workspace != 0);
            !matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                && world_ref.crate_reaches(icid, from_crate)
                && if ty_is_sysroot {
                    empty_raw && prefix.len() >= 2 && impl_is_ws
                } else if prefix.len() == 1 {
                    ty_is_workspace && impl_is_ws
                } else {
                    impl_is_ws
                        || world_ref
                            .crate_deps(from_crate)
                            .iter()
                            .any(|d| d.to_crate == icid)
                }
        };

        // 5a. Live DirtyOverlay trait impls on `step.ty_head`.
        if has_any_trait_impl && let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.self_type_head != step.ty_head
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let Some(ref th) = imp.trait_head else {
                        continue;
                    };
                    #[cfg(test)]
                    probe_counters::OVERLAY_IMPLS_ITER.fetch_add(1, Ordering::Relaxed);
                    let tkey = hash64_str(th);
                    if seen_trait_keys.contains(&tkey) || ts.skipped_trait_keys.contains(&tkey) {
                        continue;
                    }
                    let imp_inline = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.as_slice())
                        .unwrap_or(&[]);
                    if let Some((tname, gid_opt)) = ts.scope_by_hash.get(&tkey)
                        && let Some(td) = gid_opt.or_else(|| {
                            resolve_prelude_trait(self.resolver, tname, &mut ts.prelude_gid_cache)
                        })
                    {
                        let has_shadow_collision =
                            self.has_other_reachable_non_sysroot_trait(from_crate, tname, td);
                        if !has_shadow_collision {
                            if seen_traits.contains(&td) {
                                seen_trait_keys.insert(tkey);
                                continue;
                            }
                            if !self.trait_has_matching_method(
                                td,
                                prefix,
                                allow_fuzzy && acc.raw_items.is_empty(),
                            ) {
                                ts.skipped_trait_keys.insert(tkey);
                                continue;
                            }
                        }
                        let resolved_impl_trait = if has_shadow_collision {
                            imp.trait_path.as_ref().map(|tpath| {
                                let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                                resolve_path_with_cache(
                                    self.resolver,
                                    self.overlay,
                                    &mut self.path_resolve_cache,
                                    of.crate_id,
                                    of.owning_mod,
                                    imp_inline,
                                    None,
                                    &tsegs,
                                    imp.trait_is_global,
                                )
                            })
                        } else {
                            None
                        };
                        let matches_in_scope = resolved_impl_trait
                            .as_ref()
                            .is_none_or(|rt| rt.contains(&td));
                        if !matches_in_scope {
                            if want_unimported
                                && ts.unimported_traits.len() < max_unimported_traits
                                && unimported_inspected < max_unimported_inspect
                                && let Some(&utd) =
                                    resolved_impl_trait.as_ref().and_then(|rt| rt.first())
                                && !seen_traits.contains(&utd)
                                && unimported_seen_defs.insert(utd)
                                && !matches!(
                                    world_ref.crate_name(utd.crate_id),
                                    "core" | "alloc" | "std"
                                )
                            {
                                unimported_inspected += 1;
                                if self.impl_sig_self_matches_adt(
                                    step.ty_def,
                                    of.crate_id,
                                    of.owning_mod,
                                    imp_inline,
                                    &imp.signature,
                                ) && self.is_valid_unimported_trait_impl(
                                    utd,
                                    super::session::BoundScope::new(
                                        of.crate_id,
                                        of.owning_mod,
                                        imp_inline,
                                    ),
                                    &imp.signature,
                                    step,
                                    ctx,
                                ) {
                                    ts.unimported_traits.push((step.step_idx, utd));
                                }
                            }
                            continue;
                        }
                        if seen_traits.contains(&td)
                            || (has_shadow_collision
                                && !self.trait_has_matching_method(
                                    td,
                                    prefix,
                                    allow_fuzzy && acc.raw_items.is_empty(),
                                ))
                        {
                            continue;
                        }
                        if !self.impl_sig_self_matches_adt(
                            step.ty_def,
                            of.crate_id,
                            of.owning_mod,
                            imp_inline,
                            &imp.signature,
                        ) || !self.impl_satisfies_completion_bounds(
                            super::session::BoundCtx::new(
                                super::session::BoundScope::new(
                                    of.crate_id,
                                    of.owning_mod,
                                    imp_inline,
                                ),
                                super::session::BoundScope::new(from_crate, from_mod, inline_path),
                                ctx.param_env,
                            ),
                            &imp.signature,
                            step.unref_step,
                            step.ty_def,
                        ) {
                            continue;
                        }
                        seen_traits.insert(td);
                        if !has_shadow_collision {
                            seen_trait_keys.insert(tkey);
                        }
                        self.collect_trait_methods_fast(
                            td,
                            DotTraitCollectSpec {
                                prefix,
                                allow_fuzzy,
                                allow_snippet,
                                step_idx: step.step_idx,
                                tier: 2,
                                needs_import: false,
                            },
                            acc,
                        );
                    } else if want_unimported
                        && ts.unimported_traits.len() < max_unimported_traits
                        && unimported_inspected < max_unimported_inspect
                        && !ts.unimported_seen_keys.contains(&tkey)
                        && let Some(ref tpath) = imp.trait_path
                    {
                        if self.is_std_only_trait_key(from_crate, tkey) {
                            #[cfg(test)]
                            probe_counters::OVERLAY_UNIMP_STD_SKIPPED
                                .fetch_add(1, Ordering::Relaxed);
                            ts.unimported_seen_keys.insert(tkey);
                            continue;
                        }
                        unimported_inspected += 1;
                        #[cfg(test)]
                        probe_counters::OVERLAY_UNIMP_INSPECTED.fetch_add(1, Ordering::Relaxed);
                        if !self.impl_sig_self_matches_adt(
                            step.ty_def,
                            of.crate_id,
                            of.owning_mod,
                            imp_inline,
                            &imp.signature,
                        ) {
                            continue;
                        }
                        let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                        let resolved_t = resolve_path_with_cache(
                            self.resolver,
                            self.overlay,
                            &mut self.path_resolve_cache,
                            of.crate_id,
                            of.owning_mod,
                            imp_inline,
                            None,
                            &tsegs,
                            imp.trait_is_global,
                        );
                        if let Some(&utd) = resolved_t.first()
                            && !matches!(
                                world_ref.crate_name(utd.crate_id),
                                "core" | "alloc" | "std"
                            )
                            && !seen_traits.contains(&utd)
                            && self.is_valid_unimported_trait_impl(
                                utd,
                                super::session::BoundScope::new(
                                    of.crate_id,
                                    of.owning_mod,
                                    imp_inline,
                                ),
                                &imp.signature,
                                step,
                                ctx,
                            )
                        {
                            ts.unimported_seen_keys.insert(tkey);
                            #[cfg(test)]
                            probe_counters::UNIMPORTED_HITS.fetch_add(1, Ordering::Relaxed);
                            ts.unimported_traits.push((step.step_idx, utd));
                        } else {
                            ts.unimported_seen_keys.insert(tkey);
                        }
                    }
                }
            }
        }

        // 5b. Indexed `world.ridx` trait impls on `step.ty_head`.
        if has_any_trait_impl {
            for fp in self_ty_fps_for_head(step.ty_head).into_iter().flatten() {
                for rec in world_ref.impls_for_self_ty(fp) {
                    if rec.trait_key == 0
                        || seen_trait_keys.contains(&rec.trait_key)
                        || ts.skipped_trait_keys.contains(&rec.trait_key)
                    {
                        continue;
                    }
                    #[cfg(test)]
                    probe_counters::WORLD_IMPLS_ITER.fetch_add(1, Ordering::Relaxed);
                    if !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id()) {
                        continue;
                    }
                    if let Some(td) = step.ty_def
                        && !world_ref.crate_reaches(td.crate_id, rec.crate_idx())
                    {
                        continue;
                    }
                    let Some((tname, gid_opt)) = ts.scope_by_hash.get(&rec.trait_key) else {
                        if want_unimported
                            && !ts.unimported_seen_keys.contains(&rec.trait_key)
                            && self.is_std_only_trait_key(from_crate, rec.trait_key)
                        {
                            #[cfg(test)]
                            probe_counters::WORLD_UNIMP_STD_SKIPPED.fetch_add(1, Ordering::Relaxed);
                            ts.unimported_seen_keys.insert(rec.trait_key);
                            continue;
                        }
                        let allow_rec = want_unimported
                            && ts.unimported_traits.len() < max_unimported_traits
                            && unimported_inspected < max_unimported_inspect
                            && !ts.unimported_seen_keys.contains(&rec.trait_key)
                            && allow_shard_unimp_crate(rec.crate_idx(), acc.raw_items.is_empty());
                        if allow_rec {
                            let icid = rec.crate_idx();
                            let ldef = rec.local_def_id();
                            if let Some(sh) = self.resolver.cache().get_shard(icid) {
                                let view = sh.view();
                                if let Some(idef) = view.defs().get(ldef as usize)
                                    && !self
                                        .overlay
                                        .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                                    && self.is_shard_file_active(icid, idef.file_id)
                                    && unpack_kind(idef.kind_flags) == DefKind::Impl
                                {
                                    unimported_inspected += 1;
                                    #[cfg(test)]
                                    probe_counters::WORLD_UNIMP_INSPECTED
                                        .fetch_add(1, Ordering::Relaxed);
                                    let (icfg, isig) = view.def_sig(idef);
                                    if world_ref.is_cfg_active(icid, icfg) {
                                        let hdr = parse_impl_header(isig);
                                        if !hdr.is_negative
                                            && (hdr.self_type_head.is_empty()
                                                || hdr.self_type_head == step.ty_head
                                                || (matches!(
                                                    hdr.self_type_head.as_str(),
                                                    "slice" | "[slice]"
                                                ) && matches!(
                                                    step.ty_head,
                                                    "slice" | "[slice]"
                                                )))
                                            && let Some(ref tpath) = hdr.trait_path
                                        {
                                            let imod = Resolver::def_owner_mod_fast(&view, ldef);
                                            let mut self_ok = true;
                                            if let Some(td) = step.ty_def
                                                && !hdr.self_type_path.is_empty()
                                            {
                                                let same_def_loc = icid == td.crate_id
                                                    && step.td_file_mod.is_some_and(|(tf, tm)| {
                                                        idef.file_id == tf && imod == tm
                                                    });
                                                if !same_def_loc
                                                    && !self.impl_self_path_matches_adt(
                                                        td,
                                                        icid,
                                                        imod,
                                                        &[],
                                                        &hdr.self_type_path,
                                                        hdr.self_type_is_global,
                                                    )
                                                {
                                                    self_ok = false;
                                                }
                                            }
                                            if self_ok {
                                                let tsegs: Vec<&str> =
                                                    tpath.iter().map(String::as_str).collect();
                                                let resolved_t = resolve_path_with_cache(
                                                    self.resolver,
                                                    self.overlay,
                                                    &mut self.path_resolve_cache,
                                                    icid,
                                                    imod,
                                                    &[],
                                                    None,
                                                    &tsegs,
                                                    hdr.trait_is_global,
                                                );
                                                if let Some(&utd) = resolved_t.first()
                                                    && !matches!(
                                                        world_ref.crate_name(utd.crate_id),
                                                        "core" | "alloc" | "std"
                                                    )
                                                    && !seen_traits.contains(&utd)
                                                    && self.is_valid_unimported_trait_impl(
                                                        utd,
                                                        super::session::BoundScope::new(
                                                            icid,
                                                            imod,
                                                            &[],
                                                        ),
                                                        isig,
                                                        step,
                                                        ctx,
                                                    )
                                                {
                                                    ts.unimported_seen_keys.insert(rec.trait_key);
                                                    #[cfg(test)]
                                                    probe_counters::UNIMPORTED_HITS
                                                        .fetch_add(1, Ordering::Relaxed);
                                                    ts.unimported_traits.push((step.step_idx, utd));
                                                } else {
                                                    ts.unimported_seen_keys.insert(rec.trait_key);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    };
                    let Some(trait_td) = gid_opt.or_else(|| {
                        resolve_prelude_trait(self.resolver, tname, &mut ts.prelude_gid_cache)
                    }) else {
                        ts.skipped_trait_keys.insert(rec.trait_key);
                        continue;
                    };
                    let has_shadow_collision =
                        self.has_other_reachable_non_sysroot_trait(from_crate, tname, trait_td);
                    if !has_shadow_collision {
                        if seen_traits.contains(&trait_td) {
                            seen_trait_keys.insert(rec.trait_key);
                            continue;
                        }
                        if !self.trait_has_matching_method(
                            trait_td,
                            prefix,
                            allow_fuzzy && acc.raw_items.is_empty(),
                        ) {
                            ts.skipped_trait_keys.insert(rec.trait_key);
                            continue;
                        }
                    }
                    let icid = rec.crate_idx();
                    let ldef = rec.local_def_id();
                    if let Some(sh) = self.resolver.cache().get_shard(icid) {
                        let view = sh.view();
                        let Some(idef) = view.defs().get(ldef as usize) else {
                            continue;
                        };
                        if self
                            .overlay
                            .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                            || !self.is_shard_file_active(icid, idef.file_id)
                        {
                            continue;
                        }
                        let (icfg, isig) = view.def_sig(idef);
                        if !world_ref.is_cfg_active(icid, icfg) {
                            continue;
                        }
                        let ikind = unpack_kind(idef.kind_flags);
                        let mut imod_cached: Option<u32> = None;
                        let mut hdr_cached: Option<crate::sig::ParsedImplHeader> = None;
                        if let Some(td) = step.ty_def {
                            if ikind != DefKind::Impl {
                                if icid != td.crate_id || ldef != td.local_def {
                                    continue;
                                }
                            } else {
                                let hdr = parse_impl_header(isig);
                                if hdr.is_negative
                                    || (!hdr.self_type_head.is_empty()
                                        && hdr.self_type_head != step.ty_head)
                                {
                                    continue;
                                }
                                let imod = Resolver::def_owner_mod_fast(&view, ldef);
                                imod_cached = Some(imod);
                                let same_def_loc = icid == td.crate_id
                                    && step
                                        .td_file_mod
                                        .is_some_and(|(tf, tm)| idef.file_id == tf && imod == tm);
                                if !same_def_loc
                                    && !self.impl_self_path_matches_adt(
                                        td,
                                        icid,
                                        imod,
                                        &[],
                                        &hdr.self_type_path,
                                        hdr.self_type_is_global,
                                    )
                                {
                                    continue;
                                }
                                hdr_cached = Some(hdr);
                            }
                        }
                        if has_shadow_collision && ikind == DefKind::Impl {
                            let hdr = hdr_cached.unwrap_or_else(|| parse_impl_header(isig));
                            let imod = imod_cached
                                .unwrap_or_else(|| Resolver::def_owner_mod_fast(&view, ldef));
                            imod_cached = Some(imod);
                            let resolved_t = hdr.trait_path.as_ref().map(|tpath| {
                                let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                                resolve_path_with_cache(
                                    self.resolver,
                                    self.overlay,
                                    &mut self.path_resolve_cache,
                                    icid,
                                    imod,
                                    &[],
                                    None,
                                    &tsegs,
                                    hdr.trait_is_global,
                                )
                            });
                            if resolved_t
                                .as_ref()
                                .is_some_and(|rt| !rt.contains(&trait_td))
                            {
                                let allow_unimp = want_unimported
                                    && ts.unimported_traits.len() < max_unimported_traits
                                    && unimported_inspected < max_unimported_inspect
                                    && allow_shard_unimp_crate(icid, acc.raw_items.is_empty());
                                if allow_unimp
                                    && let Some(&utd) =
                                        resolved_t.as_ref().and_then(|rt| rt.first())
                                    && !seen_traits.contains(&utd)
                                    && unimported_seen_defs.insert(utd)
                                    && !matches!(
                                        world_ref.crate_name(utd.crate_id),
                                        "core" | "alloc" | "std"
                                    )
                                {
                                    unimported_inspected += 1;
                                    if self.is_valid_unimported_trait_impl(
                                        utd,
                                        super::session::BoundScope::new(icid, imod, &[]),
                                        isig,
                                        step,
                                        ctx,
                                    ) {
                                        ts.unimported_traits.push((step.step_idx, utd));
                                    }
                                }
                                continue;
                            }
                            if seen_traits.contains(&trait_td)
                                || !self.trait_has_matching_method(
                                    trait_td,
                                    prefix,
                                    allow_fuzzy && acc.raw_items.is_empty(),
                                )
                            {
                                continue;
                            }
                        } else if has_shadow_collision
                            && (seen_traits.contains(&trait_td)
                                || !self.trait_has_matching_method(
                                    trait_td,
                                    prefix,
                                    allow_fuzzy && acc.raw_items.is_empty(),
                                ))
                        {
                            continue;
                        }
                        if ikind == DefKind::Impl {
                            let imod = imod_cached
                                .unwrap_or_else(|| Resolver::def_owner_mod_fast(&view, ldef));
                            if !self.impl_satisfies_completion_bounds(
                                super::session::BoundCtx::new(
                                    super::session::BoundScope::new(icid, imod, &[]),
                                    super::session::BoundScope::new(
                                        from_crate,
                                        from_mod,
                                        inline_path,
                                    ),
                                    ctx.param_env,
                                ),
                                isig,
                                step.unref_step,
                                step.ty_def,
                            ) {
                                continue;
                            }
                        }
                    }
                    if !has_shadow_collision {
                        seen_trait_keys.insert(rec.trait_key);
                    }
                    if seen_traits.insert(trait_td) {
                        self.collect_trait_methods_fast(
                            trait_td,
                            DotTraitCollectSpec {
                                prefix,
                                allow_fuzzy,
                                allow_snippet,
                                step_idx: step.step_idx,
                                tier: 2,
                                needs_import: false,
                            },
                            acc,
                        );
                        if acc.raw_items.len() >= ctx.raw_cap {
                            acc.truncated = true;
                            break;
                        }
                    }
                }
                if acc.raw_items.len() >= ctx.raw_cap {
                    break;
                }
            }
        }

        // 5b-blanket. In-scope non-sysroot blanket extension traits (`impl<T: Bound> Ext for T`).
        if acc.raw_items.len() < ctx.raw_cap && !ts.scope_by_hash.is_empty() {
            let blanket_candidates: Vec<(u64, GlobalDefId)> = ts
                .scope_by_hash
                .iter()
                .filter_map(|(&tkey, (_, gid_opt))| {
                    let td = (*gid_opt)?;
                    if seen_traits.contains(&td) || ts.skipped_trait_keys.contains(&tkey) {
                        return None;
                    }
                    let cname = self.resolver.world().crate_name(td.crate_id);
                    if matches!(cname, "core" | "alloc" | "std") {
                        return None;
                    }
                    let has_blanket = self
                        .resolver
                        .world()
                        .impls_for_trait(tkey)
                        .first()
                        .is_some_and(|r| r.self_ty_fp == 0);
                    has_blanket.then_some((tkey, td))
                })
                .collect();
            for (tkey, trait_td) in blanket_candidates {
                if seen_traits.contains(&trait_td) || acc.raw_items.len() >= ctx.raw_cap {
                    continue;
                }
                if !self.trait_has_matching_method(
                    trait_td,
                    prefix,
                    allow_fuzzy && acc.raw_items.is_empty(),
                ) {
                    ts.skipped_trait_keys.insert(tkey);
                    continue;
                }
                let blanket_recs: Vec<(u16, u32)> = {
                    let wr = self.resolver.world();
                    wr.impls_for_trait(tkey)
                        .iter()
                        .take_while(|r| r.self_ty_fp == 0)
                        .filter(|r| {
                            wr.is_cfg_active(r.crate_idx(), r.cfg_id())
                                && wr.crate_reaches(r.crate_idx(), from_crate)
                        })
                        .take(8)
                        .map(|r| (r.crate_idx(), r.local_def_id()))
                        .collect()
                };
                let mut matched_blanket = false;
                for (icid, ldef) in blanket_recs {
                    let Some((imod, isig)) = self.resolver.cache().get_shard(icid).and_then(|sh| {
                        let view = sh.view();
                        let idef = view.defs().get(ldef as usize)?;
                        if unpack_kind(idef.kind_flags) != DefKind::Impl {
                            return None;
                        }
                        let imod = Resolver::def_owner_mod_fast(&view, ldef);
                        let (_, sig) = view.def_sig(idef);
                        Some((imod, sig.to_owned()))
                    }) else {
                        continue;
                    };
                    if self.blanket_impl_satisfies_completion_bounds(
                        super::session::BoundCtx::new(
                            super::session::BoundScope::new(icid, imod, &[]),
                            super::session::BoundScope::new(from_crate, from_mod, inline_path),
                            ctx.param_env,
                        ),
                        &isig,
                        step.unref_step,
                        step.ty_def,
                    ) {
                        matched_blanket = true;
                        break;
                    }
                }
                if matched_blanket && seen_traits.insert(trait_td) {
                    self.collect_trait_methods_fast(
                        trait_td,
                        DotTraitCollectSpec {
                            prefix,
                            allow_fuzzy,
                            allow_snippet,
                            step_idx: step.step_idx,
                            tier: 2,
                            needs_import: false,
                        },
                        acc,
                    );
                    if acc.raw_items.len() >= ctx.raw_cap {
                        acc.truncated = true;
                        break;
                    }
                }
            }
        }
    }

    fn collect_std_blanket_dot_members(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        receiver_ty: &TypeExpr,
        ladder: &[TypeExpr],
        in_scope_traits: &Option<Vec<(String, Option<GlobalDefId>)>>,
        acc: &mut DotCompleteAcc,
    ) {
        if !self.has_sysroot_core || acc.raw_items.len() >= ctx.raw_cap {
            return;
        }
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            ..
        } = ctx.scope;
        let prefix = ctx.opts.prefix;
        let allow_snippet = ctx.opts.allow_snippet;
        let param_env = ctx.param_env;

        // 6. Canonical stdlib prelude blanket trait methods.
        let is_unit_or_array = receiver_ty.is_array || receiver_ty.head_name() == Some("()");
        const PRELUDE_BLANKETS: &[(&str, &str, u16)] = &[
            ("clone", "Clone", 2015),
            ("to_owned", "ToOwned", 2015),
            ("to_string", "ToString", 2015),
            ("into", "Into", 2015),
            ("try_into", "TryInto", 2021),
            ("into_iter", "IntoIterator", 2015),
        ];
        let any_blanket_match = PRELUDE_BLANKETS.iter().any(|&(mname, _, _)| {
            !acc.seen_methods.contains(mname)
                && (if prefix.is_empty() {
                    (mname == "clone" && is_unit_or_array)
                        || (mname == "into_iter" && receiver_ty.is_array)
                        || mname == "to_string"
                } else {
                    Self::rank_dot_name(mname, prefix, false).is_some()
                })
        });
        if any_blanket_match
            && !self.resolver.is_no_implicit_prelude(
                from_crate,
                from_mod,
                inline_path,
                self.overlay,
            )
        {
            let edition = self.resolver.crate_edition(from_crate);
            for &(mname, tname, min_ed) in PRELUDE_BLANKETS {
                if edition < min_ed || acc.seen_methods.contains(mname) {
                    continue;
                }
                if prefix.is_empty()
                    && !((mname == "clone" && is_unit_or_array)
                        || (mname == "into_iter" && receiver_ty.is_array)
                        || mname == "to_string")
                {
                    continue;
                }
                let Some(mrank) = Self::rank_dot_name(mname, prefix, false) else {
                    continue;
                };
                let applicable = match mname {
                    "clone" => {
                        is_unit_or_array
                            || ladder.iter().any(|st| {
                                self.check_clone_bound(
                                    st,
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    param_env,
                                    0,
                                ) != super::session::BoundResult::Unsatisfied
                            })
                    }
                    "into_iter" => receiver_ty.is_array,
                    "to_string" => ladder.iter().any(|st| {
                        self.check_display_bound(
                            st,
                            from_crate,
                            from_mod,
                            inline_path,
                            param_env,
                            0,
                        ) == super::session::BoundResult::Satisfied
                    }),
                    "to_owned" => ladder.iter().any(|st| {
                        let h = st.head_name().unwrap_or("");
                        matches!(h, "str" | "Path" | "OsStr" | "CStr")
                            || (st.is_slice() && !st.is_array)
                            || self.check_clone_bound(
                                st,
                                from_crate,
                                from_mod,
                                inline_path,
                                param_env,
                                0,
                            ) != super::session::BoundResult::Unsatisfied
                    }),
                    "into" | "try_into" => {
                        self.check_auto_trait_bound(
                            "Sized",
                            receiver_ty,
                            from_crate,
                            from_mod,
                            inline_path,
                            param_env,
                            0,
                        ) != super::session::BoundResult::Unsatisfied
                    }
                    _ => false,
                };
                if !applicable {
                    continue;
                }
                let Some(trait_gid) = self.resolver.find_std_lang_trait_fast(from_crate, tname)
                else {
                    continue;
                };
                let mut detail_override = None;
                if matches!(mname, "clone" | "to_owned")
                    && receiver_ty.effective_outer_wrapper() == crate::sig::OuterWrapper::SharedRef
                {
                    let inner = super::helpers::unref_ty(receiver_ty);
                    let inner_h = inner.head_name().unwrap_or("");
                    let is_borrowed_dst = mname == "to_owned"
                        && (matches!(inner_h, "str" | "Path" | "OsStr" | "CStr")
                            || (inner.is_slice() && !inner.is_array));
                    if !is_borrowed_dst
                        && self.check_clone_bound(
                            &inner,
                            from_crate,
                            from_mod,
                            inline_path,
                            param_env,
                            0,
                        ) == super::session::BoundResult::Unsatisfied
                    {
                        let rdisp = receiver_ty.display_string();
                        if !rdisp.is_empty() && rdisp != "_" {
                            detail_override = Some(format!("(&self) -> {rdisp}"));
                        }
                    }
                }
                self.emit_std_trait_method_candidate(
                    trait_gid,
                    mname,
                    (mrank, 3, false),
                    allow_snippet,
                    detail_override,
                    acc,
                );
            }
        }

        // 6b. Canonical stdlib non-prelude trait methods (`Any::type_id`, `Debug::fmt`,
        //     `Deref::deref`, `Not::not`).
        let allow_empty_std_extra = prefix.is_empty() && (receiver_ty.is_array || ladder.len() > 1);
        if (prefix.len() >= 2 || allow_empty_std_extra) && acc.raw_items.len() < ctx.raw_cap {
            const STD_EXTRA_TRAITS: &[(&str, &str)] = &[
                ("type_id", "Any"),
                ("fmt", "Debug"),
                ("deref", "Deref"),
                ("not", "Not"),
            ];
            for &(mname, tname) in STD_EXTRA_TRAITS {
                if acc.seen_methods.contains(mname) {
                    continue;
                }
                if prefix.is_empty()
                    && !((mname == "fmt" && receiver_ty.is_array)
                        || (mname == "deref" && ladder.len() > 1))
                {
                    continue;
                }
                let Some(mrank) = Self::rank_dot_name(mname, prefix, false) else {
                    continue;
                };
                let applicable = match mname {
                    "type_id" => {
                        if receiver_ty.ref_depth > 1 {
                            false
                        } else {
                            let self_ty = match receiver_ty.effective_outer_wrapper() {
                                crate::sig::OuterWrapper::SharedRef
                                | crate::sig::OuterWrapper::MutableRef => {
                                    super::helpers::unref_ty(receiver_ty)
                                }
                                _ => receiver_ty.clone(),
                            };
                            self_ty.effective_outer_wrapper() == crate::sig::OuterWrapper::None
                                && self.ty_satisfies_static_for_any(
                                    &self_ty,
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    param_env,
                                    0,
                                )
                        }
                    }
                    "fmt" => {
                        receiver_ty.is_array
                            || ladder.iter().any(|st| {
                                self.check_debug_bound(
                                    st,
                                    from_crate,
                                    from_mod,
                                    inline_path,
                                    param_env,
                                    0,
                                ) == super::session::BoundResult::Satisfied
                            })
                    }
                    "deref" => {
                        matches!(
                            receiver_ty.effective_outer_wrapper(),
                            crate::sig::OuterWrapper::SharedRef
                                | crate::sig::OuterWrapper::MutableRef
                        ) || ladder.len() > 1
                    }
                    "not" => ladder.iter().any(|st| {
                        self.check_not_bound(st, from_crate, from_mod, inline_path, param_env)
                            == super::session::BoundResult::Satisfied
                    }),
                    _ => false,
                };
                if !applicable {
                    continue;
                }
                let Some(trait_gid) = self.resolver.find_std_lang_trait_fast(from_crate, tname)
                else {
                    continue;
                };
                let already_in_scope = if let Some(list) = in_scope_traits.as_deref() {
                    list.iter().any(|(_, g)| *g == Some(trait_gid))
                } else {
                    let mut one_key: FxHashSet<u64> = FxHashSet::default();
                    one_key.insert(hash64_str(tname));
                    self.resolver
                        .collect_in_scope_traits_filtered(
                            from_crate,
                            from_mod,
                            inline_path,
                            self.overlay,
                            Some(&one_key),
                        )
                        .iter()
                        .any(|(_, g)| *g == Some(trait_gid))
                } || (!self.pending_fn_local_uses.is_empty()
                    && self
                        .resolve_pending_fn_local_traits(from_crate, from_mod, inline_path)
                        .iter()
                        .any(|(_, g)| *g == Some(trait_gid)));
                if mname == "not"
                    && allow_snippet
                    && !already_in_scope
                    && self.check_not_bound(
                        receiver_ty,
                        from_crate,
                        from_mod,
                        inline_path,
                        param_env,
                    ) != super::session::BoundResult::Unsatisfied
                {
                    continue;
                }
                let tier = if already_in_scope { 2 } else { 4 };
                self.emit_std_trait_method_candidate(
                    trait_gid,
                    mname,
                    (mrank, tier, !already_in_scope),
                    allow_snippet,
                    None,
                    acc,
                );
            }
        }
    }

    fn collect_chained_iter_dot_members(
        &mut self,
        ctx: DotCompleteCtx<'_>,
        receiver_ty: &TypeExpr,
        ladder: &[TypeExpr],
        in_async_ctx: bool,
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
        acc: &mut DotCompleteAcc,
    ) {
        let prefix = ctx.opts.prefix;
        let allow_snippet = ctx.opts.allow_snippet;
        if !(self.has_sysroot_core
            && acc.raw_items.len() < ctx.raw_cap
            && (acc.raw_items.len() < 12 || receiver_ty.is_array)
            && (prefix.is_empty() || prefix.starts_with("iter") || prefix.starts_with("into_iter")))
        {
            return;
        }
        let mut chain_target: Option<(&'static str, Option<TypeExpr>)> = None;
        if let Some((_, _, _, iter_cand)) = acc
            .raw_items
            .iter()
            .find(|(_, tier, _, c)| *tier == 1 && c.kind == "method" && c.label == "iter")
            && let Some(igid) = iter_cand.def_id
            && let Some(iinfo) = self.resolver.def_info(igid, self.overlay)
            && let Some(ret_ty) = crate::sig::parse_fn_sig(&iinfo.signature).ret_ty
        {
            chain_target = Some(("iter()", Some(ret_ty)));
        } else if receiver_ty.is_array || receiver_ty.is_slice() {
            chain_target = Some(("iter()", None));
        }
        if chain_target.is_none() {
            let into_iter_key = hash64_str("IntoIterator");
            let mut found_into_iter_ty: Option<TypeExpr> = None;
            let extract_into_iter_assoc = |sess: &Tier2Session<'_>, impl_gid: GlobalDefId| {
                for ch in sess.resolver.direct_children_fast(impl_gid, sess.overlay) {
                    if let Some(ci) = sess.resolver.def_info(ch, sess.overlay)
                        && ci.kind == DefKind::TypeAlias
                        && strip_raw_ident(&ci.name) == "IntoIter"
                        && let Some(mut rhs) = crate::sig::parse_type_alias_target(&ci.signature)
                    {
                        rhs.stamp_origin_with(ch.crate_id, ci.owner_mod, &|_| false);
                        return Some(rhs);
                    }
                }
                None
            };
            for step in ladder {
                let Some(head) = step.head_name() else {
                    continue;
                };
                if head.is_empty() || head == "(tuple)" {
                    continue;
                }
                let world_ref = self.resolver.world();
                self.visit_active_impls_for_head(
                    head,
                    None,
                    &[],
                    false,
                    Some("IntoIterator"),
                    None,
                    None,
                    |_| true,
                    |rec| {
                        rec.trait_key == into_iter_key
                            && world_ref
                                .crates()
                                .get(rec.crate_idx() as usize)
                                .is_some_and(|c| c.is_workspace != 0)
                    },
                    |sess, imp_ref| {
                        let igid = match imp_ref {
                            ActiveImplRef::Overlay { of, imp, .. } => {
                                of.global_def_id(imp.overlay_def_idx)
                            }
                            ActiveImplRef::Shard {
                                crate_id,
                                local_def,
                                ..
                            } => GlobalDefId {
                                crate_id,
                                local_def,
                            },
                        };
                        if let Some(rhs) = extract_into_iter_assoc(sess, igid) {
                            found_into_iter_ty = Some(rhs);
                            return false;
                        }
                        true
                    },
                );
                if found_into_iter_ty.is_some() {
                    break;
                }
            }
            if let Some(ii_ty) = found_into_iter_ty {
                chain_target = Some(("into_iter()", Some(ii_ty)));
            }
        }

        let Some((chain_prefix, target_ty_opt)) = chain_target else {
            return;
        };
        let mut chained_methods: Vec<CompletionCandidate> = Vec::new();
        let target_is_iterator = match target_ty_opt.as_ref() {
            None => true,
            Some(ty) => {
                let thead = ty.head_name().unwrap_or("");
                let iter_key = hash64_str("Iterator");
                !thead.is_empty()
                    && (self_ty_fps_for_head(thead)
                        .into_iter()
                        .flatten()
                        .flat_map(|fp| self.resolver.world().impls_for_self_ty(fp))
                        .any(|rec| {
                            rec.trait_key == iter_key
                                && self
                                    .resolver
                                    .world()
                                    .is_cfg_active(rec.crate_idx(), rec.cfg_id())
                        })
                        || self.overlay.is_some_and(|ov| {
                            ov.all_files().any(|of| {
                                of.impls.iter().any(|imp| {
                                    !imp.is_inherent
                                        && imp.self_type_head == thead
                                        && imp.trait_head.as_deref() == Some("Iterator")
                                })
                            })
                        }))
            }
        };
        if target_is_iterator {
            if let Some(iter_trait) = self
                .resolver
                .find_std_lang_trait_fast(ctx.scope.crate_id, "Iterator")
            {
                let mut tmp_acc = DotCompleteAcc::default();
                self.collect_trait_methods_fast(
                    iter_trait,
                    DotTraitCollectSpec {
                        prefix: "",
                        allow_fuzzy: false,
                        allow_snippet,
                        step_idx: 0,
                        tier: 2,
                        needs_import: false,
                    },
                    &mut tmp_acc,
                );
                for (_, _, _, it) in tmp_acc.raw_items {
                    chained_methods.push(it);
                }
            }
        } else if let Some(ref ty) = target_ty_opt {
            let sub_res = self.collect_dot_members_inner(
                ctx.scope,
                ctx.param_env,
                ty,
                in_async_ctx,
                in_scope_traits,
                super::DotCompleteOpts {
                    prefix: "",
                    dot_byte: ctx.opts.dot_byte,
                    allow_snippet,
                    limit: 24,
                    cancel: ctx.opts.cancel,
                },
                super::DotRankContext::default(),
                false,
            );
            for it in sub_res.items {
                if it.kind == "method" && !it.needs_import {
                    chained_methods.push(it);
                }
            }
        }
        let chained_prio = |lbl: &str| -> u8 {
            match lbl {
                "next" | "nth" | "by_ref" | "clone" => 0,
                "map" | "filter" | "collect" | "enumerate" | "fold" | "find" | "any" | "all"
                | "count" | "take" | "skip" | "zip" | "chain" => 1,
                _ => 2,
            }
        };
        rsym_store::sort_unstable_by_cmp(&mut chained_methods, |a, b| {
            chained_prio(&a.label)
                .cmp(&chained_prio(&b.label))
                .then_with(|| a.label.cmp(&b.label))
        });
        let mut added = 0usize;
        for it in chained_methods {
            let lbl = format!("{chain_prefix}.{}", it.label);
            if let Some(mrank) = Self::rank_dot_name(&lbl, prefix, false)
                .or_else(|| Self::rank_dot_name(&it.label, prefix, false))
                && acc.seen_methods.insert(lbl.clone())
            {
                let ins = Some(match it.insert_snippet {
                    Some(s) => format!("{chain_prefix}.{s}"),
                    None => format!("{chain_prefix}.{}", it.label),
                });
                acc.raw_items.push((
                    mrank,
                    3,
                    0,
                    CompletionCandidate {
                        label: lbl,
                        kind: "method".to_owned(),
                        detail: it.detail,
                        label_detail: it.label_detail,
                        insert_snippet: ins,
                        sort_tier: 3,
                        def_id: it.def_id,
                        needs_import: false,
                        text_edit: None,
                    },
                ));
                added += 1;
                if added >= 24 || acc.raw_items.len() >= ctx.raw_cap {
                    break;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_dot_members_inner(
        &mut self,
        scope: super::ModScope<'_>,
        param_env: &FnParamEnv,
        receiver_ty: &TypeExpr,
        in_async_ctx: bool,
        in_scope_traits: &mut Option<Vec<(String, Option<GlobalDefId>)>>,
        opts: super::DotCompleteOpts<'_>,
        rank_ctx: super::DotRankContext<'_>,
        allow_chain: bool,
    ) -> CompletionResult {
        let super::ModScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            enclosing_item,
        } = scope;
        let cap = if opts.limit == 0 { 50 } else { opts.limit };
        let allow_fuzzy = opts.prefix.len() >= 2 && opts.prefix.is_ascii();

        if receiver_ty.is_raw_ptr {
            return Self::collect_raw_ptr_dot_members(
                receiver_ty,
                opts.prefix,
                allow_fuzzy,
                opts.allow_snippet,
            );
        }

        let ladder = self.deref_chain(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            param_env,
            receiver_ty,
        );
        let eff_from_mod = self
            .resolver
            .effective_shard_mod(from_crate, from_mod, inline_path);
        let from_crate_shard = self.resolver.cache().get_shard(from_crate);
        let from_crate_view = from_crate_shard.as_ref().map(|s| s.view());
        let ctx = DotCompleteCtx {
            scope,
            eff_from_mod,
            param_env,
            opts,
            allow_fuzzy,
            raw_cap: cap.saturating_mul(2).max(512),
        };
        let mut acc = DotCompleteAcc::default();

        if in_async_ctx {
            self.collect_async_future_dot_members(
                ctx,
                &ladder,
                in_scope_traits,
                rank_ctx,
                allow_chain,
                &mut acc,
            );
        }

        let mut scanned_unrefs: Vec<(TypeExpr, Option<(u16, u32)>)> =
            Vec::with_capacity(ladder.len().min(6));
        let mut trait_state = DotTraitScanState::default();

        for (step_idx, step_ty) in ladder.iter().enumerate() {
            if opts.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let mut unref_step = step_ty.clone();
            unref_step.is_ref = false;
            unref_step.is_mut_ref = false;
            let unref_key = (unref_step.clone(), unref_step.origin);
            if scanned_unrefs.contains(&unref_key) {
                continue;
            }
            scanned_unrefs.push(unref_key);
            #[cfg(test)]
            probe_counters::DEREF_STEPS.fetch_add(1, Ordering::Relaxed);

            // 1. Principal `dyn Trait` / `impl Trait` methods (highest priority!).
            if unref_step.is_dyn_trait || unref_step.is_impl_trait {
                let trait_defs = self.resolve_type_all_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &unref_step,
                );
                for td in trait_defs {
                    self.collect_trait_methods_fast(
                        td,
                        DotTraitCollectSpec {
                            prefix: opts.prefix,
                            allow_fuzzy,
                            allow_snippet: opts.allow_snippet,
                            step_idx,
                            tier: 0,
                            needs_import: false,
                        },
                        &mut acc,
                    );
                }
            }

            let is_fn_type_param = unref_step.path.len() == 1
                && !unref_step.is_global
                && param_env.is_type_param(&unref_step.path[0]);
            let raw_ty_def = if unref_step.is_slice() || is_fn_type_param {
                None
            } else {
                self.resolve_type_cached(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &unref_step,
                )
                .map(|(raw, _)| raw)
                .or_else(|| self.resolve_type_fallback_fst(from_crate, &unref_step))
            };
            let mut alias_head: Option<String> = None;
            let (ty_def, unref_step) = match raw_ty_def {
                Some(d) => {
                    let (unwrapped_def, expanded_ty, _) =
                        self.expand_type_alias_for_step(d, unref_step);
                    if unwrapped_def != d
                        && let Some(ri) = self.resolver.def_info(d, self.overlay)
                    {
                        let rh = strip_raw_ident(&ri.name);
                        if !rh.is_empty() {
                            alias_head = Some(rh.to_owned());
                        }
                    }
                    (Some(unwrapped_def), expanded_ty)
                }
                None => (None, unref_step),
            };

            // 2. Concrete struct / union / tuple / tuple-struct fields (tier 0).
            let (resolved_ty_head, resolved_td_file_mod) = self.collect_step_fields_for_dot(
                ctx,
                step_idx,
                &unref_step,
                ty_def,
                from_crate_view.as_ref(),
                &mut acc,
            );
            let ty_head =
                resolved_ty_head.unwrap_or_else(|| unref_step.head_name().unwrap_or("").to_owned());
            let step_ctx = DotStepContext {
                step_idx,
                step_ty,
                unref_step: &unref_step,
                raw_ty_def,
                ty_def,
                ty_head: &ty_head,
                alias_head: alias_head.as_deref(),
                td_file_mod: resolved_td_file_mod,
            };

            // 3. Inherent methods on `step_ty` (tier 1, checked in DirtyOverlay + world.ridx).
            self.collect_step_inherent_methods_for_dot(
                ctx,
                step_ctx,
                from_crate_view.as_ref(),
                &mut acc,
            );

            // 4. `ParamEnv` generic trait bounds on `step_ty` (`T` and `T::Inner`).
            self.collect_step_param_bound_methods_for_dot(ctx, step_idx, &unref_step, &mut acc);

            // 5. Implemented traits visibly in scope + receiver-scoped unimported trait discovery.
            self.collect_step_trait_methods_for_dot(
                ctx,
                step_ctx,
                &ladder,
                in_scope_traits,
                &mut trait_state,
                &mut acc,
            );
        }

        // 5c. Emit prefix-triggered unimported non-sysroot trait methods (tier 4, `needs_import: true`).
        if !trait_state.unimported_traits.is_empty() && acc.raw_items.len() < ctx.raw_cap {
            let mut emitted_utraits: FxHashSet<GlobalDefId> = FxHashSet::default();
            for (step_idx, utd) in trait_state.unimported_traits {
                if !emitted_utraits.insert(utd) {
                    continue;
                }
                self.collect_trait_methods_fast(
                    utd,
                    DotTraitCollectSpec {
                        prefix: opts.prefix,
                        allow_fuzzy: false,
                        allow_snippet: opts.allow_snippet,
                        step_idx,
                        tier: 4,
                        needs_import: true,
                    },
                    &mut acc,
                );
                if acc.raw_items.len() >= ctx.raw_cap {
                    acc.truncated = true;
                    break;
                }
            }
        }

        // 6 & 6b. Canonical stdlib prelude & extra trait methods.
        self.collect_std_blanket_dot_members(ctx, receiver_ty, &ladder, in_scope_traits, &mut acc);

        // 6c. 1-hop `iter().<method>()` / `into_iter().<method>()` dot chaining.
        if allow_chain {
            self.collect_chained_iter_dot_members(
                ctx,
                receiver_ty,
                &ladder,
                in_async_ctx,
                in_scope_traits,
                &mut acc,
            );
        }

        if acc.raw_items.is_empty() && !acc.fuzzy_items.is_empty() {
            for (mrank, tier, step_idx, item) in acc.fuzzy_items {
                let already = if item.kind == "field" {
                    acc.seen_fields.contains(&item.label)
                } else {
                    acc.seen_methods.contains(&item.label)
                };
                if !already {
                    acc.raw_items.push((mrank, tier, step_idx, item));
                }
            }
        }
        let has_rank_ctx = rank_ctx.expected_name.is_some()
            || rank_ctx.call_arg_count.is_some()
            || rank_ctx.expected_ty_head.is_some();
        let ctx_rank = |c: &CompletionCandidate| -> (u8, u8, u8) {
            if !has_rank_ctx {
                return (1, 0, 1);
            }
            let name_rank = if rank_ctx.expected_name.is_some_and(|n| n == c.label) {
                0
            } else {
                1
            };
            let arity_rank = if let Some(exp_args) = rank_ctx.call_arg_count
                && c.kind == "method"
                && let Some(det) = c.label_detail.as_deref()
                && let Some(param_cnt) = method_non_self_param_count_from_detail(det)
                && param_cnt != exp_args
            {
                1
            } else {
                0
            };
            let ty_rank = if let Some(exp_ty) = rank_ctx.expected_ty_head
                && let Some(det) = c.label_detail.as_deref()
                && cand_result_type_head(&c.kind, det) == Some(exp_ty)
            {
                0
            } else {
                1
            };
            (name_rank, arity_rank, ty_rank)
        };
        rsym_store::sort_unstable_by_cmp(&mut acc.raw_items, |a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| ctx_rank(&a.3).cmp(&ctx_rank(&b.3)))
                .then_with(|| a.3.label.cmp(&b.3.label))
        });
        let is_incomplete = acc.truncated || acc.raw_items.len() > cap;
        let items: Vec<CompletionCandidate> = acc
            .raw_items
            .into_iter()
            .take(cap)
            .map(|(_, _, _, item)| item)
            .collect();
        CompletionResult {
            items,
            is_incomplete,
        }
    }
}

/// Zero-allocation parser for the non-`self` parameter count in a formatted method `label_detail`
/// such as `"(&self) -> HaystackBuilder"` (returns `Some(0)`) or
/// `"(&self, dest: &Worker<T>) -> Steal<T>"` (returns `Some(1)`).
fn method_non_self_param_count_from_detail(detail: &str) -> Option<usize> {
    let detail = detail.trim_start();
    let detail = detail.strip_prefix("fn").unwrap_or(detail).trim_start();
    let bytes = detail.as_bytes();
    if bytes.first() != Some(&b'(') {
        return None;
    }
    let mut i = 1usize;
    let mut paren = 1i32;
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut curly = 0i32;
    let mut close_idx = None;
    let mut first_part_end: Option<usize> = None;
    let mut parts = 0usize;
    let mut has_non_ws = false;

    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                if paren == 1 && angle == 0 && brack == 0 && curly == 0 {
                    has_non_ws = true;
                }
                paren += 1;
            }
            b')' => {
                paren -= 1;
                if paren == 0 {
                    if has_non_ws {
                        parts += 1;
                        if first_part_end.is_none() {
                            first_part_end = Some(i);
                        }
                    }
                    close_idx = Some(i);
                    break;
                }
            }
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => curly += 1,
            b'}' => curly = (curly - 1).max(0),
            b',' if paren == 1 && angle == 0 && brack == 0 && curly == 0 => {
                if has_non_ws {
                    parts += 1;
                    if first_part_end.is_none() {
                        first_part_end = Some(i);
                    }
                    has_non_ws = false;
                }
            }
            b if !b.is_ascii_whitespace()
                && paren == 1
                && angle == 0
                && brack == 0
                && curly == 0 =>
            {
                has_non_ws = true;
            }
            _ => {}
        }
        i += 1;
    }
    close_idx?;
    if parts == 0 {
        return Some(0);
    }
    let first = detail[1..first_part_end.unwrap_or(1)].trim();
    let is_self = first == "self"
        || first.ends_with(" self")
        || first.ends_with("&self")
        || first.starts_with("self:")
        || first.starts_with("mut self:");
    Some(if is_self {
        parts.saturating_sub(1)
    } else {
        parts
    })
}

/// Extract the simple result type head from a field's or method's already-formatted `label_detail`.
fn cand_result_type_head<'a>(kind: &str, detail: &'a str) -> Option<&'a str> {
    if kind == "field" {
        return super::extract_simple_type_head(detail);
    }
    if kind != "method" {
        return None;
    }
    let detail = detail.trim_start();
    let detail = detail.strip_prefix("fn").unwrap_or(detail).trim_start();
    if !detail.starts_with('(') {
        return None;
    }
    // Find matching `)` for the method's parameter list.
    let close_pos = crate::text_scan::find_matching_delim_byte(
        detail.as_bytes(),
        0,
        b'(',
        b')',
        false,
        false,
        usize::MAX,
    );
    let rest = detail.get(close_pos? + 1..)?.trim_start();
    if let Some(after_arrow) = rest.strip_prefix("->") {
        super::extract_simple_type_head(after_arrow)
    } else if rest.is_empty() {
        Some("()")
    } else {
        None
    }
}
