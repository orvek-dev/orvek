//! File, dirty-overlay, crate, and source-text structural outline builders (`outline_*`).

use super::*;

impl NavEngine {
    pub fn outline_file(&self, file: &Path, pub_only: bool) -> io::Result<Vec<OutlineNode>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.outline_file_with_cache(file, pub_only, &mut loc_cache)
    }

    /// Build hierarchical outline for an indexed file, reusing a caller-owned `EphemeralLineCache`
    /// so open clean buffers avoid re-reading disk or re-building `LineIndex`.
    pub fn outline_file_with_cache(
        &self,
        file: &Path,
        pub_only: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<OutlineNode>> {
        self.outline_file_with_options(file, pub_only, true, loc_cache)
    }

    /// Build hierarchical outline for an indexed file in either `"active"` (`active_only = true`)
    /// or `"all"` (`active_only = false`, reading all file defs directly from the shard with zero re-parse).
    pub fn outline_file_with_options(
        &self,
        file: &Path,
        pub_only: bool,
        active_only: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<OutlineNode>> {
        let (crate_id, file_id, _) = self.locate_file(file)?;
        let shard = self
            .cache
            .get_shard(crate_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "crate shard unavailable"))?;
        if !active_only {
            return Ok(self.build_file_outline_all(&shard.view(), file_id, pub_only, loc_cache));
        }
        let tree = self
            .resolver
            .get_mod_tree(crate_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "module tree unavailable"))?;
        Ok(self.build_file_outline(
            &shard.view(),
            &tree,
            file_id,
            pub_only,
            false,
            &mut FxHashSet::default(),
            loc_cache,
        ))
    }

    /// Build hierarchical outline for a dirty `OverlayFile`, checking parent module `#[cfg]`
    /// activity (including dirty parent buffers in `overlay`) and evaluating each item's `#[cfg]`
    /// against the crate's exact active cfg environment when `active_only = true`.
    pub fn outline_overlay_file_with_overlay(
        &self,
        of: &OverlayFile,
        pub_only: bool,
        active_only: bool,
        overlay: Option<&DirtyOverlay>,
        fallback_cfg: &rsym_cfg::CfgOptions,
    ) -> Vec<OutlineNode> {
        if !active_only {
            return of.to_outline_with_cfg(pub_only, None);
        }
        if !self.is_overlay_file_parent_active(of, overlay, fallback_cfg) {
            return Vec::new();
        }
        of.to_outline_with_predicate(pub_only, |expr| {
            self.is_cfg_expr_active_for_crate(of.crate_id, expr, fallback_cfg)
        })
    }

    /// Build a hierarchical outline directly from all shard defs in `file_id` (ignoring `#[cfg]`
    /// activity) — zero re-parse, zero extra resident memory.
    fn build_file_outline_all(
        &self,
        view: &ShardSliceView<'_>,
        file_id: u16,
        pub_only: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<OutlineNode> {
        let defs = view.defs();
        let file_path = view.file_path(file_id);
        let fn_body_spans = collect_fn_body_spans_in_file(defs, file_id);
        let mut by_parent: FxHashMap<Option<u32>, Vec<u32>> = FxHashMap::default();
        for (idx, def) in defs.iter().enumerate() {
            if def.file_id != file_id {
                continue;
            }
            let kind = unpack_kind(def.kind_flags);
            if matches!(
                kind,
                DefKind::Impl | DefKind::MacroRules | DefKind::MacroDef
            ) && is_inside_fn_body(def.span_start, &fn_body_spans)
            {
                continue;
            }
            let parent_key = if def.parent_def == u32::MAX
                || defs
                    .get(def.parent_def as usize)
                    .is_none_or(|p| p.file_id != file_id)
            {
                None
            } else {
                Some(def.parent_def)
            };
            by_parent.entry(parent_key).or_default().push(idx as u32);
        }

        fn build_raw_node(
            view: &ShardSliceView<'_>,
            file_path: &str,
            by_parent: &FxHashMap<Option<u32>, Vec<u32>>,
            def_idx: u32,
            pub_only: bool,
            loc_cache: &mut EphemeralLineCache,
        ) -> Option<OutlineNode> {
            let defs = view.defs();
            let def = defs.get(def_idx as usize)?;
            let kind = unpack_kind(def.kind_flags);
            let vis = unpack_vis(def.kind_flags);
            let (_, sig_text) = view.def_sig(def);

            let mut children = Vec::new();
            if let Some(child_ids) = by_parent.get(&Some(def_idx)) {
                for &cidx in child_ids {
                    if let Some(cdef) = defs.get(cidx as usize) {
                        let child_pub_only = pub_only
                            && !matches!(kind, DefKind::Enum | DefKind::Trait)
                            && !(kind == DefKind::Impl
                                && (cdef.kind_flags & DEF_FLAG_TRAIT_IMPL_ITEM) != 0);
                        if let Some(cn) = build_raw_node(
                            view,
                            file_path,
                            by_parent,
                            cidx,
                            child_pub_only,
                            loc_cache,
                        ) {
                            children.push(cn);
                        }
                    }
                }
            }

            finalize_shard_outline_node(
                ShardOutlineCtx {
                    view,
                    def,
                    kind,
                    vis,
                    sig_text,
                    file_path,
                    pub_only,
                    reject_empty_name: true,
                },
                children,
                loc_cache,
                &|_| true,
            )
        }

        let mut roots = Vec::new();
        if let Some(top) = by_parent.get(&None) {
            for &idx in top {
                if let Some(node) =
                    build_raw_node(view, file_path, &by_parent, idx, pub_only, loc_cache)
                {
                    roots.push(node);
                }
            }
        }
        roots
    }

    pub fn outline_crate(&self, crate_name: &str, pub_only: bool) -> io::Result<Vec<OutlineNode>> {
        let crate_id = self.world.find_crate_by_name(crate_name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("crate `{crate_name}` not found"),
            )
        })?;
        let shard = self
            .cache
            .get_shard(crate_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "crate shard unavailable"))?;
        let tree = self
            .resolver
            .get_mod_tree(crate_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "module tree unavailable"))?;
        let view = shard.view();
        if view.files().is_empty() {
            return Ok(Vec::new());
        }

        let root_file_id = self
            .world
            .crates()
            .get(crate_id as usize)
            .map(|c| c.root_file_idx)
            .filter(|&fid| (fid as usize) < view.files().len())
            .unwrap_or(0);

        let mut visited_files = FxHashSet::default();
        let mut loc_cache = EphemeralLineCache::default();
        let mut nodes = self.build_file_outline(
            &view,
            &tree,
            root_file_id,
            pub_only,
            true,
            &mut visited_files,
            &mut loc_cache,
        );

        // Attach any remaining active unlinked files (if present) so nothing is silently omitted.
        for fid in 0..view.files().len() {
            let fid16 = fid as u16;
            if !visited_files.contains(&fid16) && tree.is_file_active(fid16) {
                let extra = self.build_file_outline(
                    &view,
                    &tree,
                    fid16,
                    pub_only,
                    true,
                    &mut visited_files,
                    &mut loc_cache,
                );
                nodes.extend(extra);
            }
        }

        Ok(nodes)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_file_outline(
        &self,
        view: &ShardSliceView<'_>,
        tree: &CrateModTree,
        file_id: u16,
        pub_only: bool,
        expand_outline_mods: bool,
        visited_files: &mut FxHashSet<u16>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<OutlineNode> {
        if !visited_files.insert(file_id) || !tree.is_file_active(file_id) {
            return Vec::new();
        }
        let defs = view.defs();
        let owned_fdefs: Vec<u32>;
        let fdefs: &[u32] = if let Some(slice) = tree.file_defs(file_id) {
            slice
        } else {
            let mut v: Vec<u32> = defs
                .iter()
                .enumerate()
                .filter_map(|(i, d)| {
                    (d.file_id == file_id && tree.is_def_active(i as u32)).then_some(i as u32)
                })
                .collect();
            rsym_store::sort_unstable_by_cmp(&mut v, |&a, &b| {
                defs[a as usize]
                    .span_start
                    .cmp(&defs[b as usize].span_start)
            });
            owned_fdefs = v;
            &owned_fdefs
        };
        let file_path = view.file_path(file_id);
        let fn_body_spans = collect_fn_body_spans_in_file(defs, file_id);

        // Collect top-level active defs in this file (parent_def == u32::MAX or parent in another file).
        let mut roots = Vec::new();
        for &def_idx in fdefs {
            let def = &defs[def_idx as usize];
            let is_top = def.parent_def == u32::MAX
                || defs
                    .get(def.parent_def as usize)
                    .is_none_or(|p| p.file_id != file_id);
            if is_top
                && let Some(node) = self.build_outline_node(
                    view,
                    tree,
                    file_id,
                    file_path,
                    def_idx,
                    pub_only,
                    expand_outline_mods,
                    &fn_body_spans,
                    visited_files,
                    loc_cache,
                )
            {
                roots.push(node);
            }
        }
        roots
    }

    #[allow(clippy::too_many_arguments)]
    fn build_outline_node(
        &self,
        view: &ShardSliceView<'_>,
        tree: &CrateModTree,
        file_id: u16,
        file_path: &str,
        def_idx: u32,
        pub_only: bool,
        expand_outline_mods: bool,
        fn_body_spans: &[(u32, u32)],
        visited_files: &mut FxHashSet<u16>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<OutlineNode> {
        let defs = view.defs();
        let def = defs.get(def_idx as usize)?;
        let kind = unpack_kind(def.kind_flags);
        if matches!(
            kind,
            DefKind::Impl | DefKind::MacroRules | DefKind::MacroDef
        ) && is_inside_fn_body(def.span_start, fn_body_spans)
        {
            return None;
        }
        let vis = unpack_vis(def.kind_flags);
        let (_, sig_text) = view.def_sig(def);

        // Build child nodes first so `impl` blocks can decide visibility based on children.
        let mut children = Vec::new();
        if let Some(child_ids) = tree.parent_children(def_idx) {
            for &cidx in child_ids {
                if let Some(cdef) = defs.get(cidx as usize)
                    && cdef.file_id == file_id
                {
                    // Enum variants and trait items inherit their parent's visibility.
                    let child_pub_only = pub_only
                        && !matches!(kind, DefKind::Enum | DefKind::Trait)
                        && !(kind == DefKind::Impl
                            && (cdef.kind_flags & DEF_FLAG_TRAIT_IMPL_ITEM) != 0);
                    if let Some(cn) = self.build_outline_node(
                        view,
                        tree,
                        file_id,
                        file_path,
                        cidx,
                        child_pub_only,
                        expand_outline_mods,
                        fn_body_spans,
                        visited_files,
                        loc_cache,
                    ) {
                        children.push(cn);
                    }
                }
            }
        }

        // Expand out-of-line `mod foo;` into its linked `.rs` file for `outline_crate`.
        if expand_outline_mods
            && kind == DefKind::Module
            && (def.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0
            && let Some(&child_fid) = tree.mod_to_file.get(&def_idx)
        {
            let mod_children = self.build_file_outline(
                view,
                tree,
                child_fid,
                pub_only,
                true,
                visited_files,
                loc_cache,
            );
            children.extend(mod_children);
        }

        let cid = tree.crate_id;
        finalize_shard_outline_node(
            ShardOutlineCtx {
                view,
                def,
                kind,
                vis,
                sig_text,
                file_path,
                pub_only,
                reject_empty_name: false,
            },
            children,
            loc_cache,
            &|expr| self.resolver.is_overlay_cfg_active(cid, expr),
        )
    }

    /// Build a zero-body hierarchical outline directly from an unsaved in-memory Rust buffer
    /// using `OverlayFile::parse` (`ParseMode::SkeletonOnly`, ~0.3 ms, 0 persistent RAM).
    pub fn outline_source(&self, src: &str, pub_only: bool) -> Vec<OutlineNode> {
        outline_source(src, pub_only)
    }
}

/// Build a zero-body hierarchical outline directly from an in-memory Rust source string
/// using `OverlayFile::parse` (`ParseMode::SkeletonOnly`, ~0.3 ms, 0 persistent RAM).
///
/// Completely stateless — does not require an indexed `world.ridx` or `NavEngine`.
pub fn outline_source(src: &str, pub_only: bool) -> Vec<OutlineNode> {
    outline_source_arc(Arc::from(src), pub_only)
}

/// Zero-copy variant of [`outline_source`] when the caller already owns an `Arc<str>`.
pub fn outline_source_arc(src: Arc<str>, pub_only: bool) -> Vec<OutlineNode> {
    outline_source_arc_with_cfg(src, pub_only, None)
}

/// Zero-copy stateless outline from source text, optionally filtering `#[cfg(...)]` items
/// against `active_cfg` so cold outlines match indexed active outlines identically.
pub fn outline_source_arc_with_cfg(
    src: Arc<str>,
    pub_only: bool,
    active_cfg: Option<&rsym_cfg::CfgOptions>,
) -> Vec<OutlineNode> {
    OverlayFile::parse(
        PathBuf::new(),
        0,
        0,
        crate::module_tree::MOD_ROOT,
        String::new(),
        "crate".to_owned(),
        src,
    )
    .to_outline_with_cfg(pub_only, active_cfg)
}

struct ShardOutlineCtx<'a> {
    view: &'a ShardSliceView<'a>,
    def: &'a rsym_store::DefRecord,
    kind: DefKind,
    vis: rsym_store::Visibility,
    sig_text: &'a str,
    file_path: &'a str,
    pub_only: bool,
    reject_empty_name: bool,
}

fn finalize_shard_outline_node(
    ctx: ShardOutlineCtx<'_>,
    mut children: Vec<OutlineNode>,
    loc_cache: &mut EphemeralLineCache,
    is_cfg_active: &dyn Fn(&str) -> bool,
) -> Option<OutlineNode> {
    let ShardOutlineCtx {
        view,
        def,
        kind,
        vis,
        sig_text,
        file_path,
        pub_only,
        reject_empty_name,
    } = ctx;
    if pub_only {
        let keep = match kind {
            DefKind::Impl => {
                // Trait impls are effectively public; inherent impls are kept if they have any pub member.
                let hdr = parse_impl_header(sig_text);
                hdr.trait_head.is_some() || !children.is_empty()
            }
            _ => vis.is_pub_any(),
        };
        if !keep {
            return None;
        }
    }

    let loc = loc_cache.format_location(file_path, def.span_start, def.span_len);
    let raw_name = view.def_name(def);
    let name = if raw_name.is_empty() && kind == DefKind::Impl {
        if !sig_text.is_empty() {
            sig_text.to_owned()
        } else {
            "impl".to_owned()
        }
    } else {
        raw_name.to_owned()
    };
    if reject_empty_name && name.is_empty() {
        return None;
    }
    let span_start = def.span_start;
    let span_end = def.span_start.saturating_add(def.span_len);
    if kind == DefKind::Fn
        && def.span_len > 0
        && let Some((src, line_idx)) = loc_cache.get_or_load(file_path)
    {
        let nested = crate::overlay::extract_nested_fns_in_body(
            src,
            span_start,
            span_end,
            pub_only,
            line_idx,
            is_cfg_active,
        );
        children.extend(nested);
    }
    let (name_start, name_len) = loc_cache
        .get_or_load(file_path)
        .and_then(|(src, _)| find_def_name_span(src, span_start, span_end, kind, raw_name))
        .unwrap_or((span_start, 0));

    Some(OutlineNode {
        name,
        kind: kind.as_str().to_owned(),
        visibility: vis.as_str().to_owned(),
        signature: sig_text.to_owned(),
        line: loc.line,
        end_line: loc.end_line,
        span_start,
        span_end,
        name_start,
        name_len,
        children,
    })
}

/// Cold (pre-index) active outline: filters out items proved inactive on the active target triple
/// while preserving undetermined feature/target-atom items until indexing resolves full Cargo metadata.
pub fn outline_source_arc_cold_active(
    src: Arc<str>,
    pub_only: bool,
    active_cfg: &rsym_cfg::CfgOptions,
) -> Vec<OutlineNode> {
    OverlayFile::parse(
        PathBuf::new(),
        0,
        0,
        crate::module_tree::MOD_ROOT,
        String::new(),
        "crate".to_owned(),
        src,
    )
    .to_outline_with_predicate(pub_only, |expr| active_cfg.eval_str_cold_active(expr))
}
