//! Trait hierarchies, in-scope trait collection, derive target tracing, and associated item lookup.

use rsym_store::{DefKind, Visibility, hash64_str, unpack_kind, unpack_vis};
use rustc_hash::{FxHashMap, FxHashSet};

use super::*;
use crate::module_tree::{MOD_ROOT, ParsedImport};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{
    is_prelude_trait_for_edition, parse_impl_header, parse_trait_header, strip_raw_ident,
};
use crate::types::GlobalDefId;

impl Resolver {
    /// Resolve immediate super-traits declared on `trait_def` (`trait Sub: Super1 + Super2`).
    pub(crate) fn trait_super_traits(
        &self,
        trait_def: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let mut state = ResolveState::default();
        self.trait_super_traits_inner(trait_def, 0, overlay, &mut state)
    }

    /// Resolve immediate super-traits declared on `trait_def` (`trait Sub: Super1 + Super2`).
    fn trait_super_traits_inner(
        &self,
        trait_def: GlobalDefId,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        state: &mut ResolveState,
    ) -> Vec<GlobalDefId> {
        if depth > state.max_depth || state.exhausted() {
            return Vec::new();
        }
        let cycle_key = (
            trait_def.crate_id,
            trait_def.local_def,
            0x50FE_4700_0000_0001,
        );
        if !state.active.insert(cycle_key) {
            state.cycle_hit = true;
            return Vec::new();
        }
        let prev_assoc = state.in_assoc_scan;
        state.in_assoc_scan = true;
        let mut out = Vec::new();
        if let Some(info) = self.def_info(trait_def, overlay)
            && info.kind == DefKind::Trait
            && info.signature.contains(':')
        {
            let inline_path: Vec<String> = if is_overlay_def(trait_def.local_def) {
                overlay
                    .and_then(|ov| ov.get_def(trait_def))
                    .map(|(_, d)| d.inline_mod_path.clone())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let hdr = parse_trait_header(&info.signature);
            let where_self_bounds = hdr
                .generics
                .where_preds
                .iter()
                .filter(|wp| {
                    !wp.bounded_ty.is_global
                        && !wp.bounded_ty.is_ref
                        && !wp.bounded_ty.is_raw_ptr
                        && wp.bounded_ty.path.len() == 1
                        && wp.bounded_ty.path[0] == "Self"
                })
                .flat_map(|wp| wp.bounds.iter());
            for b in hdr.super_bounds.iter().chain(where_self_bounds) {
                if state.exhausted() {
                    break;
                }
                let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                let mut resolved = self.resolve_targets(
                    ResolveScope {
                        crate_id: trait_def.crate_id,
                        mod_id: info.owner_mod,
                        inline_mod_path: &inline_path,
                        enclosing_item: None,
                        overlay,
                    },
                    (&segs, b.is_global),
                    depth + 1,
                    state,
                );
                if resolved.is_empty() && state.depth_hit {
                    // Deep cross-crate super-trait re-export chains (e.g. `termcolor::WriteColor: io::Write`
                    // where Rust 1.100+ `std::io::Write` -> `alloc::io::Write` -> `core::io::write::Write`).
                    resolved = self.resolve_path_targets_with_overlay(
                        ResolveScope {
                            crate_id: trait_def.crate_id,
                            mod_id: info.owner_mod,
                            inline_mod_path: &inline_path,
                            enclosing_item: None,
                            overlay,
                        },
                        (&segs, b.is_global),
                        0,
                    );
                }
                for t in resolved {
                    if let Target::Def(rid) = t
                        && rid != trait_def
                        && self
                            .def_info(rid, overlay)
                            .is_some_and(|d| d.kind == DefKind::Trait)
                    {
                        push_unique(&mut out, rid);
                    }
                }
            }
        }
        state.in_assoc_scan = prev_assoc;
        state.active.remove(&cycle_key);
        out
    }

    /// Look up an associated item (`fn`/`type`/`const`) on `trait_def` or any transitive super-trait.
    pub(crate) fn find_trait_assoc_item(
        &self,
        trait_def: GlobalDefId,
        item_name: &str,
        prefer_methods: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let mut state = ResolveState::default();
        self.find_trait_assoc_item_inner(
            trait_def,
            item_name,
            prefer_methods,
            0,
            overlay,
            &mut state,
        )
    }

    pub(super) fn find_trait_assoc_item_inner(
        &self,
        trait_def: GlobalDefId,
        item_name: &str,
        prefer_methods: bool,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        state: &mut ResolveState,
    ) -> Vec<GlobalDefId> {
        if depth > state.max_depth || state.exhausted() {
            return Vec::new();
        }
        let clean = strip_raw_ident(item_name);
        let cycle_key = (
            trait_def.crate_id,
            trait_def.local_def,
            hash_assoc("trait_assoc", clean),
        );
        if state.is_visited_empty(&cycle_key) {
            return Vec::new();
        }
        if !state.active.insert(cycle_key) {
            state.cycle_hit = true;
            return Vec::new();
        }
        let prev_cycle = state.cycle_hit;
        let prev_depth = state.depth_hit;
        let prev_assoc = state.in_assoc_scan;
        state.cycle_hit = false;
        state.depth_hit = false;
        state.in_assoc_scan = true;
        let mut visited = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(trait_def);
        let mut out = Vec::new();

        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) || visited.len() > 32 || state.exhausted() {
                continue;
            }
            for child in self.find_direct_child_by_name(cur, clean, prefer_methods, overlay) {
                push_unique(&mut out, child);
            }
            if !out.is_empty() {
                state.active.remove(&cycle_key);
                state.cycle_hit |= prev_cycle;
                state.depth_hit |= prev_depth;
                state.in_assoc_scan = prev_assoc;
                return out;
            }
            for sup in self.trait_super_traits_inner(cur, depth + 1, overlay, state) {
                if !visited.contains(&sup) {
                    queue.push_back(sup);
                }
            }
        }
        state.active.remove(&cycle_key);
        if out.is_empty() && !state.cycle_hit && !state.exhausted() {
            state.mark_visited_empty(cycle_key);
        }
        state.cycle_hit |= prev_cycle;
        state.depth_hit |= prev_depth;
        state.in_assoc_scan = prev_assoc;
        out
    }

    /// Given a method/type/const inside `impl Trait for Type`, resolve its declaration in `trait Trait`
    /// (walking super-traits if needed). Powers `textDocument/declaration` and jump-to-trait-method!
    pub fn resolve_trait_item_for_impl_item(
        &self,
        item_def: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<GlobalDefId> {
        let item_info = self.def_info(item_def, overlay)?;
        let parent_id = item_info.parent_def?;
        let parent_info = self.def_info(parent_id, overlay)?;
        if parent_info.kind != DefKind::Impl {
            return None;
        }
        let hdr = parse_impl_header(&parent_info.signature);
        let tr_path = hdr.trait_path?;
        let inline_path: Vec<String> = if is_overlay_def(parent_id.local_def) {
            overlay
                .and_then(|ov| ov.get_def(parent_id))
                .map(|(_, d)| d.inline_mod_path.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let tr_segs: Vec<&str> = tr_path.iter().map(String::as_str).collect();
        let tr_defs = self.resolve_path_with_overlay(
            parent_id.crate_id,
            parent_info.owner_mod,
            &inline_path,
            None,
            &tr_segs,
            hdr.trait_is_global,
            0,
            overlay,
        );
        for td in tr_defs {
            let hits = self.find_trait_assoc_item(
                td,
                &item_info.name,
                item_info.kind == DefKind::Fn,
                overlay,
            );
            if let Some(exact) = hits.iter().copied().find(|&h| {
                self.def_info(h, overlay)
                    .is_some_and(|hi| hi.kind == item_info.kind)
            }) {
                return Some(exact);
            }
            if let Some(first) = hits.into_iter().next() {
                return Some(first);
            }
        }
        // Strictly-sound unique-trait recovery when the trait path couldn't be resolved via
        // module tree (e.g. a workspace crate like `serde_core` whose `pub mod ser;` lives inside
        // an unexpanded `crate_root!()` macro): ONLY succeed if across all reachable crates there
        // is a UNIQUE `DefKind::Trait` named `trait_head` that declares an item with the exact
        // `(item_info.name, item_info.kind)`. Never guesses among multiple candidate traits.
        if let Some(ref tr_head) = hdr.trait_head {
            let world = self.world();
            let clean_head = strip_raw_ident(tr_head);
            let mut matched_item: Option<GlobalDefId> = None;
            let mut match_count = 0usize;
            for (cid, ldef, kind) in world.lookup_exact_symbol(clean_head) {
                if kind != DefKind::Trait {
                    continue;
                }
                if cid != parent_id.crate_id && !world.crate_reaches(cid, parent_id.crate_id) {
                    continue;
                }
                let td = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                let hits = self.find_trait_assoc_item(
                    td,
                    &item_info.name,
                    item_info.kind == DefKind::Fn,
                    overlay,
                );
                if let Some(exact) = hits.into_iter().find(|&h| {
                    self.def_info(h, overlay)
                        .is_some_and(|hi| hi.kind == item_info.kind)
                }) && matched_item != Some(exact)
                {
                    matched_item = Some(exact);
                    match_count += 1;
                    if match_count > 1 {
                        return None;
                    }
                }
            }
            if match_count == 1 {
                return matched_item;
            }
        }
        None
    }

    /// Trace a `#[derive(...)]` path (`Parser`, `clap::Args`, `serde::Serialize`) through active
    /// `use` / `pub use` / `extern crate` re-exports to candidate `(crate_id, derive_macro_name)`
    /// targets whose crate root may define `#[proc_macro_derive(derive_macro_name)]`.
    pub(crate) fn trace_proc_macro_derive_targets(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        fn_local_uses: &[ParsedImport],
    ) -> Vec<(u16, String)> {
        let mut out: Vec<(u16, String)> = Vec::new();
        let mut visited: FxHashSet<(u16, u32, String)> = FxHashSet::default();
        self.trace_derive_targets_inner(scope, path, fn_local_uses, 0, &mut visited, &mut out);
        out
    }

    fn trace_derive_targets_inner(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        fn_local_uses: &[ParsedImport],
        depth: u8,
        visited: &mut FxHashSet<(u16, u32, String)>,
        out: &mut Vec<(u16, String)>,
    ) {
        let ResolveScope {
            crate_id: cur_crate,
            mod_id: cur_mod,
            inline_mod_path: cur_inline,
            overlay,
            ..
        } = scope;
        let (segments, is_global) = path;
        if segments.is_empty() || depth > 6 || out.len() >= 8 {
            return;
        }
        let clean_last = strip_raw_ident(segments[segments.len() - 1]);
        if clean_last.is_empty() {
            return;
        }
        let visit_key = (
            cur_crate,
            cur_mod,
            format!("{}:{}", is_global as u8, segments.join("::")),
        );
        if !visited.insert(visit_key) {
            return;
        }

        // Case 1: Multi-segment or global path (`clap::Args`, `::clap_derive::Parser`, `crate::reexport::Foo`):
        // Resolve the prefix module/crate, then record `(target_crate, clean_last)` AND follow any
        // `pub use` re-exports of `clean_last` inside that target module/crate.
        if segments.len() >= 2 {
            let prefix = &segments[..segments.len() - 1];
            let mut state = ResolveState::default();
            let targets = if prefix.len() == 1 && !is_global {
                let mut ts = Vec::new();
                if let Some(ext_cid) =
                    self.resolve_extern_crate_with_overlay(cur_crate, prefix[0], overlay)
                {
                    push_unique(&mut ts, Target::ModRoot(ext_cid));
                }
                for t in self.resolve_targets(scope, (prefix, false), 0, &mut state) {
                    push_unique(&mut ts, t);
                }
                ts
            } else {
                self.resolve_targets(scope, (prefix, is_global), 0, &mut state)
            };

            for t in targets {
                let (tc, tm) = match t {
                    Target::ModRoot(c) => (c, MOD_ROOT),
                    Target::Def(d) => {
                        if d.local_def == MOD_ROOT {
                            (d.crate_id, MOD_ROOT)
                        } else if self
                            .def_info(d, overlay)
                            .is_some_and(|i| i.kind == DefKind::Module)
                        {
                            (d.crate_id, d.local_def)
                        } else {
                            continue;
                        }
                    }
                };
                if tm == MOD_ROOT {
                    let cand = (tc, clean_last.to_owned());
                    if !out.contains(&cand) {
                        out.push(cand);
                    }
                }
                self.trace_derive_targets_inner(
                    ResolveScope {
                        crate_id: tc,
                        mod_id: tm,
                        inline_mod_path: &[],
                        enclosing_item: None,
                        overlay,
                    },
                    (&[clean_last], false),
                    &[],
                    depth + 1,
                    visited,
                    out,
                );
            }
            return;
        }

        // Case 2: Single-segment name (`Parser`, `Args`, `Serialize`) inside `(cur_crate, cur_mod)`.
        let target_name = clean_last;
        let same_crate = depth == 0;

        let follow_import_segs = |segs: &[&str],
                                  is_global: bool,
                                  is_pub: bool,
                                  is_glob: bool,
                                  is_extern_crate: bool,
                                  local_name: Option<&str>,
                                  visited: &mut FxHashSet<(u16, u32, String)>,
                                  out: &mut Vec<(u16, String)>| {
            if !same_crate && !is_pub {
                return;
            }
            if is_extern_crate {
                return;
            }
            if is_glob {
                let mut next: Vec<&str> = segs.to_vec();
                next.push(target_name);
                self.trace_derive_targets_inner(
                    scope,
                    (&next, is_global),
                    &[],
                    depth + 1,
                    visited,
                    out,
                );
            } else if local_name == Some(target_name) && !segs.is_empty() {
                self.trace_derive_targets_inner(
                    scope,
                    (segs, is_global),
                    &[],
                    depth + 1,
                    visited,
                    out,
                );
            }
        };

        for imp in fn_local_uses {
            let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
            follow_import_segs(
                &segs,
                imp.is_global,
                imp.is_pub,
                imp.is_glob,
                imp.is_extern_crate,
                imp.local_name(),
                visited,
                out,
            );
        }
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(cur_crate, cur_mod) {
                for (imp_idx, imp) in of.imports_with_idx_in_mod(cur_inline) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) {
                        continue;
                    }
                    let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    follow_import_segs(
                        &segs,
                        imp.is_global,
                        imp.is_pub,
                        imp.is_glob,
                        imp.is_extern_crate,
                        imp.local_name(),
                        visited,
                        out,
                    );
                }
            }
        }
        if let Some(tree) = self.get_mod_tree(cur_crate) {
            let shard_mod = self.effective_shard_mod(cur_crate, cur_mod, cur_inline);
            for imp in tree.mod_imports(shard_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(cur_crate, imp.file_id)) {
                    continue;
                }
                let segs = imp.path_refs();
                follow_import_segs(
                    &segs,
                    imp.is_global,
                    imp.is_pub,
                    imp.is_glob,
                    imp.is_extern_crate,
                    imp.local_name(),
                    visited,
                    out,
                );
            }
        }
    }

    /// Look up an associated item (`fn`/`type`/`const`) on `trait_def` or any transitive
    /// super-trait, filtering by `kind_filter` (e.g. type namespace vs value namespace) with
    /// cycle-safe bounded BFS.
    pub(crate) fn find_trait_assoc_item_by_kind(
        &self,
        trait_def: GlobalDefId,
        item_name: &str,
        kind_filter: impl Fn(DefKind) -> bool,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let clean = strip_raw_ident(item_name);
        let mut visited = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(trait_def);
        let mut out = Vec::new();

        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) || visited.len() > 32 {
                continue;
            }
            let mut matched_here = false;
            for child in self.find_direct_child_by_name(cur, clean, false, overlay) {
                if self.def_kind(child, overlay).is_some_and(&kind_filter) {
                    push_unique(&mut out, child);
                    matched_here = true;
                }
            }
            if matched_here {
                continue;
            }
            for sup in self.trait_super_traits(cur, overlay) {
                if !visited.contains(&sup) {
                    queue.push_back(sup);
                }
            }
        }
        out
    }

    /// Collect all traits visibly in scope in `(from_crate, from_mod, inline_mod_path)` for strict
    /// Rust trait method probe.
    pub(crate) fn collect_in_scope_traits(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<(String, Option<GlobalDefId>)> {
        self.collect_in_scope_traits_filtered(from_crate, from_mod, inline_mod_path, overlay, None)
    }

    /// Same as `collect_in_scope_traits`, optionally restricting non-glob imports and prelude
    /// traits to `wanted_trait_keys` (the exact set of `trait_key`s implemented by the current
    /// receiver's autoderef ladder, avoiding `std`/external `CrateModTree` lookups for irrelevant
    /// imports like `use std::io::Write;` when completing on `HiArgs`).
    pub(crate) fn collect_in_scope_traits_filtered(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        overlay: Option<&DirtyOverlay>,
        wanted_trait_keys: Option<&FxHashSet<u64>>,
    ) -> Vec<(String, Option<GlobalDefId>)> {
        let mut out: Vec<(String, Option<GlobalDefId>)> = Vec::new();
        let mut seen_names: FxHashSet<String> = FxHashSet::default();
        let mut seen_ids: FxHashSet<GlobalDefId> = FxHashSet::default();
        let mut visited_mods: FxHashSet<(u16, u32)> = FxHashSet::default();
        if inline_mod_path.is_empty() {
            visited_mods.insert((from_crate, from_mod));
        }

        let mut push_trait = |name: String, id: Option<GlobalDefId>| {
            if let Some(gid) = id {
                if seen_ids.insert(gid) {
                    seen_names.insert(name.clone());
                    out.push((name, Some(gid)));
                }
            } else if seen_names.insert(name.clone()) {
                out.push((name, None));
            }
        };

        let key_wanted = |w: &FxHashSet<u64>, name: &str| -> bool {
            let k = hash64_str(name);
            w.contains(&k)
                || self
                    .world()
                    .impls_for_trait(k)
                    .first()
                    .is_some_and(|r| r.self_ty_fp == 0)
        };

        // 1. Live overlay traits & imports in this module.
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(from_crate, from_mod) {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for d in &of.defs {
                    if d.kind == DefKind::Trait
                        && d.inline_mod_path.as_slice() == inline_mod_path
                        && self.is_overlay_def_cfg_active(of, d)
                        && wanted_trait_keys.is_none_or(|w| key_wanted(w, strip_raw_ident(&d.name)))
                    {
                        push_trait(d.name.clone(), Some(of.global_def_id(d.idx)));
                    }
                }
                for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_mod_path) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) {
                        continue;
                    }
                    self.collect_traits_from_import(
                        ResolveScope {
                            crate_id: from_crate,
                            mod_id: from_mod,
                            inline_mod_path,
                            enclosing_item: None,
                            overlay,
                        },
                        imp,
                        (wanted_trait_keys, 0),
                        &mut visited_mods,
                        &mut push_trait,
                    );
                }
            }
        }

        // 2. Indexed shard traits & imports in `(from_crate, from_mod)`.
        if let Some(shard) = self.cache.get_shard(from_crate)
            && let Some(tree) = self.get_mod_tree(from_crate)
        {
            let view = shard.view();
            let defs = view.defs();
            for (name, indices) in tree.mod_items_iter(from_mod) {
                if wanted_trait_keys.is_some_and(|w| !key_wanted(w, name)) {
                    continue;
                }
                for &didx in indices {
                    if let Some(d) = defs.get(didx as usize)
                        && unpack_kind(d.kind_flags) == DefKind::Trait
                    {
                        if overlay.is_some_and(|ov| {
                            ov.shadows_shard_def(from_crate, d.file_id, DefKind::Trait, false, name)
                        }) {
                            continue;
                        }
                        push_trait(
                            name.to_owned(),
                            Some(GlobalDefId {
                                crate_id: from_crate,
                                local_def: didx,
                            }),
                        );
                    }
                }
            }
            for imp in tree.mod_imports(from_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id)) {
                    continue;
                }
                let segs = imp.path_refs();
                self.collect_traits_from_import_segs(
                    ResolveScope {
                        crate_id: from_crate,
                        mod_id: from_mod,
                        inline_mod_path,
                        enclosing_item: None,
                        overlay,
                    },
                    (
                        &segs,
                        imp.alias,
                        imp.is_global,
                        imp.is_glob,
                        imp.is_extern_crate,
                    ),
                    (wanted_trait_keys, 0),
                    &mut visited_mods,
                    &mut push_trait,
                );
            }
        }

        drop(push_trait);

        // 3. Standard Rust prelude traits for `from_crate`'s edition (recorded lazily by name —
        //    resolved on-demand via FST only when a method probe actually looks up a matching
        //    method, avoiding eager `std`/`core` `CrateModTree` construction on every query!).
        let from_edition = self.crate_edition(from_crate);
        for &pt in &[
            "Iterator",
            "IntoIterator",
            "DoubleEndedIterator",
            "ExactSizeIterator",
            "Future",
            "IntoFuture",
            "Clone",
            "Default",
            "From",
            "Into",
            "TryFrom",
            "TryInto",
            "AsRef",
            "AsMut",
            "ToOwned",
            "ToString",
            "PartialEq",
            "Eq",
            "PartialOrd",
            "Ord",
            "Extend",
            "FromIterator",
        ] {
            if !is_prelude_trait_for_edition(pt, from_edition) {
                continue;
            }
            if wanted_trait_keys.is_some_and(|w| !w.contains(&hash64_str(pt))) {
                continue;
            }
            if seen_names.insert(pt.to_owned()) {
                out.push((pt.to_owned(), None));
            }
        }

        out
    }

    /// Zero-`CrateModTree` lookup of a canonical public sysroot trait imported via a 3-segment
    /// `std`/`core`/`alloc` path (e.g. `use std::ops::Deref;`, `use std::convert::TryFrom;`,
    /// `use std::io::Write;`). Verifies extern-crate identity and absence of local/root shadowing
    /// so shadowed `mod std { ... }` or `no_std` crates always fall through to full resolution.
    fn resolve_canonical_std_trait_import_fast(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        segs: &[&str],
        is_global: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<GlobalDefId> {
        if segs.len() != 3 {
            return None;
        }
        let (root, module, trait_name) = (segs[0], segs[1], segs[2]);
        let search_crates: &[&str] = match (module, trait_name) {
            ("io", "Write" | "Read" | "BufRead" | "Seek") if root == "std" => &["std"],
            ("borrow", "ToOwned") if root != "core" => &["alloc", "std"],
            (
                "ops",
                "Deref" | "DerefMut" | "Index" | "IndexMut" | "Not" | "Drop" | "Add" | "Sub"
                | "Mul" | "Div" | "Rem" | "BitAnd" | "BitOr" | "BitXor" | "Shl" | "Shr"
                | "AddAssign" | "SubAssign" | "MulAssign" | "DivAssign" | "RemAssign"
                | "BitAndAssign" | "BitOrAssign" | "BitXorAssign" | "ShlAssign" | "ShrAssign"
                | "RangeBounds" | "Fn" | "FnMut" | "FnOnce",
            )
            | ("convert", "From" | "Into" | "TryFrom" | "TryInto" | "AsRef" | "AsMut")
            | ("borrow", "Borrow" | "BorrowMut")
            | ("hash", "Hash" | "Hasher" | "BuildHasher")
            | ("fmt", "Debug" | "Display" | "Write")
            | ("str", "FromStr")
            | (
                "iter",
                "Iterator"
                | "IntoIterator"
                | "FromIterator"
                | "Extend"
                | "DoubleEndedIterator"
                | "ExactSizeIterator"
                | "FusedIterator",
            )
            | ("cmp", "Eq" | "PartialEq" | "Ord" | "PartialOrd")
            | ("clone", "Clone")
            | ("default", "Default")
            | ("marker", "Copy" | "Send" | "Sync" | "Sized" | "Unpin")
            | ("future", "Future" | "IntoFuture")
            | ("error", "Error")
            | ("any", "Any") => &["core", "std"],
            _ => return None,
        };
        let world = self.world();
        let root_cid = self.resolve_extern_crate_with_overlay(from_crate, root, overlay)?;
        if world.crate_name(root_cid) != root
            || world
                .crates()
                .get(root_cid as usize)
                .is_none_or(|c| c.shard_kind != rsym_store::SHARD_KIND_SYSROOT)
        {
            return None;
        }
        // When not globally rooted (`::std::...`), verify `root` is not shadowed in the current
        // module or crate root (including glob imports that could re-export a module named `std`).
        if !is_global {
            if let Some(ov) = overlay {
                let mods_to_check: &[u32] = if from_mod == MOD_ROOT {
                    &[MOD_ROOT]
                } else {
                    &[from_mod, MOD_ROOT]
                };
                for &m in mods_to_check {
                    for of in ov.files_in_mod(from_crate, m) {
                        if !self.is_overlay_file_active(of, overlay) {
                            continue;
                        }
                        if of.defs.iter().any(|d| {
                            (m != from_mod || d.inline_mod_path.as_slice() == inline_mod_path)
                                && strip_raw_ident(&d.name) == root
                                && self.is_overlay_def_cfg_active(of, d)
                        }) {
                            return None;
                        }
                        let check_inline: &[String] =
                            if m == from_mod { inline_mod_path } else { &[] };
                        for (imp_idx, imp) in of.imports_with_idx_in_mod(check_inline) {
                            if !self.is_overlay_import_cfg_active(of, imp_idx) {
                                continue;
                            }
                            if imp.is_glob || imp.local_name() == Some(root) {
                                return None;
                            }
                        }
                    }
                }
            }
            if let Some(tree) = self.get_mod_tree(from_crate) {
                let mods_to_check: &[u32] = if from_mod == MOD_ROOT {
                    &[MOD_ROOT]
                } else {
                    &[from_mod, MOD_ROOT]
                };
                for &m in mods_to_check {
                    if tree.mod_has_item(m, root) {
                        return None;
                    }
                    if tree.mod_imports(m).any(|imp| {
                        !overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id))
                            && (imp.is_glob || imp.local_name() == Some(root))
                    }) {
                        return None;
                    }
                }
            }
        }
        for &cname in search_crates {
            let Some(tc) = self.sysroot_crate_id(cname) else {
                continue;
            };
            let Some(shard) = self.cache.get_shard(tc) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            for (cid, local_def, kind) in world.lookup_exact_symbol(trait_name) {
                if cid != tc || kind != DefKind::Trait {
                    continue;
                }
                let Some(def) = defs.get(local_def as usize) else {
                    continue;
                };
                if unpack_vis(def.kind_flags) != Visibility::Pub {
                    continue;
                }
                let (cfg_id, _) = view.def_sig(def);
                if !world.is_cfg_active(cid, cfg_id) {
                    continue;
                }
                if view.file_path(def.file_id).contains(module) {
                    return Some(GlobalDefId {
                        crate_id: cid,
                        local_def,
                    });
                }
            }
        }
        None
    }

    fn collect_traits_from_import(
        &self,
        scope: ResolveScope<'_>,
        imp: &ParsedImport,
        filter: (Option<&FxHashSet<u64>>, u8),
        visited_mods: &mut FxHashSet<(u16, u32)>,
        push_trait: &mut impl FnMut(String, Option<GlobalDefId>),
    ) {
        let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
        self.collect_traits_from_import_segs(
            scope,
            (
                &segs,
                &imp.alias,
                imp.is_global,
                imp.is_glob,
                imp.is_extern_crate,
            ),
            filter,
            visited_mods,
            push_trait,
        );
    }

    fn collect_traits_from_import_segs(
        &self,
        scope: ResolveScope<'_>,
        imp: (&[&str], &str, bool, bool, bool),
        filter: (Option<&FxHashSet<u64>>, u8),
        visited_mods: &mut FxHashSet<(u16, u32)>,
        push_trait: &mut impl FnMut(String, Option<GlobalDefId>),
    ) {
        let ResolveScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline_mod_path,
            overlay,
            ..
        } = scope;
        let (segs, alias, is_global, is_glob, is_extern_crate) = imp;
        let (wanted_trait_keys, glob_depth) = filter;
        if is_extern_crate {
            return;
        }
        if is_glob {
            if glob_depth >= 2 {
                return;
            }
            // Resolve target module of `use foo::*;` and collect its traits & re-exported traits!
            let mut state = ResolveState {
                caller_mod: from_mod,
                caller_inline_path: inline_mod_path.to_vec(),
                ..Default::default()
            };
            let targets = if segs.is_empty() {
                vec![Target::ModRoot(from_crate)]
            } else {
                self.resolve_targets(scope, (segs, is_global), 0, &mut state)
            };
            for t in targets {
                let (tc, tm, target_inline): (u16, u32, &[String]) = match t {
                    Target::ModRoot(c) => (c, MOD_ROOT, &[]),
                    Target::Def(d) if !is_overlay_def(d.local_def) => {
                        (d.crate_id, d.local_def, &[])
                    }
                    Target::Def(d) => {
                        if let Some((of, od)) = overlay.and_then(|ov| ov.get_def(d))
                            && od.kind == DefKind::Module
                        {
                            let mut sub_inline = od.inline_mod_path.clone();
                            sub_inline.push(strip_raw_ident(&od.name).to_owned());
                            for d2 in &of.defs {
                                if d2.kind == DefKind::Trait
                                    && d2.inline_mod_path == sub_inline
                                    && (of.crate_id == from_crate || d2.vis == Visibility::Pub)
                                    && self.is_overlay_def_cfg_active(of, d2)
                                    && wanted_trait_keys.is_none_or(|w| {
                                        w.contains(&hash64_str(strip_raw_ident(&d2.name)))
                                    })
                                {
                                    push_trait(d2.name.clone(), Some(of.global_def_id(d2.idx)));
                                }
                            }
                            for (i2, imp2) in of.imports_with_idx_in_mod(&sub_inline) {
                                if (of.crate_id == from_crate || imp2.is_pub)
                                    && self.is_overlay_import_cfg_active(of, i2)
                                    && (!imp2.is_glob || glob_depth + 1 < 2)
                                {
                                    self.collect_traits_from_import(
                                        ResolveScope {
                                            crate_id: of.crate_id,
                                            mod_id: of.owning_mod,
                                            inline_mod_path: &sub_inline,
                                            enclosing_item: None,
                                            overlay,
                                        },
                                        imp2,
                                        (wanted_trait_keys, glob_depth + 1),
                                        visited_mods,
                                        push_trait,
                                    );
                                }
                            }
                        }
                        continue;
                    }
                };
                if target_inline.is_empty() && !visited_mods.insert((tc, tm)) {
                    continue;
                }
                if let Some(ov) = overlay {
                    for of in ov.files_in_mod(tc, tm) {
                        if !self.is_overlay_file_active(of, overlay) {
                            continue;
                        }
                        for d in &of.defs {
                            if d.kind == DefKind::Trait
                                && d.inline_mod_path.as_slice() == target_inline
                                && (tc == from_crate || d.vis == Visibility::Pub)
                                && self.is_overlay_def_cfg_active(of, d)
                                && wanted_trait_keys.is_none_or(|w| {
                                    w.contains(&hash64_str(strip_raw_ident(&d.name)))
                                })
                            {
                                push_trait(d.name.clone(), Some(of.global_def_id(d.idx)));
                            }
                        }
                        for (i2, imp2) in of.imports_with_idx_in_mod(target_inline) {
                            if (tc == from_crate || imp2.is_pub)
                                && self.is_overlay_import_cfg_active(of, i2)
                                && (!imp2.is_glob || glob_depth + 1 < 2)
                            {
                                self.collect_traits_from_import(
                                    ResolveScope {
                                        crate_id: tc,
                                        mod_id: tm,
                                        inline_mod_path: target_inline,
                                        enclosing_item: None,
                                        overlay,
                                    },
                                    imp2,
                                    (wanted_trait_keys, glob_depth + 1),
                                    visited_mods,
                                    push_trait,
                                );
                            }
                        }
                    }
                }
                if let Some(sh) = self.cache.get_shard(tc)
                    && let Some(tr) = self.get_mod_tree(tc)
                {
                    let vw = sh.view();
                    let ds = vw.defs();
                    for (name, idxs) in tr.mod_items_iter(tm) {
                        if wanted_trait_keys.is_some_and(|w| {
                            let k = hash64_str(name);
                            !w.contains(&k)
                                && !self
                                    .world()
                                    .impls_for_trait(k)
                                    .first()
                                    .is_some_and(|r| r.self_ty_fp == 0)
                        }) {
                            continue;
                        }
                        for &didx in idxs {
                            if let Some(d) = ds.get(didx as usize)
                                && unpack_kind(d.kind_flags) == DefKind::Trait
                                && (tc == from_crate || unpack_vis(d.kind_flags) == Visibility::Pub)
                            {
                                push_trait(
                                    name.to_owned(),
                                    Some(GlobalDefId {
                                        crate_id: tc,
                                        local_def: didx,
                                    }),
                                );
                            }
                        }
                    }
                    // Also collect traits imported/re-exported inside the glob target module
                    // (`#[cfg(test)] mod tests { use super::*; }` inheriting `use Trait;` from
                    // `super`, and `use rayon::prelude::*;` / `use std::io::prelude::*;`
                    // re-exporting `pub use ...::Trait;`).
                    for imp2 in tr.mod_imports(tm) {
                        if overlay.is_some_and(|ov| ov.shadows_shard_import(tc, imp2.file_id)) {
                            continue;
                        }
                        if imp2.is_extern_crate {
                            continue;
                        }
                        if tc != from_crate && !imp2.is_pub {
                            continue;
                        }
                        if imp2.is_glob && glob_depth + 1 >= 2 {
                            continue;
                        }
                        let segs2 = imp2.path_refs();
                        self.collect_traits_from_import_segs(
                            ResolveScope {
                                crate_id: tc,
                                mod_id: tm,
                                inline_mod_path: &[],
                                enclosing_item: None,
                                overlay,
                            },
                            (
                                &segs2,
                                imp2.alias,
                                imp2.is_global,
                                imp2.is_glob,
                                imp2.is_extern_crate,
                            ),
                            (wanted_trait_keys, glob_depth + 1),
                            visited_mods,
                            push_trait,
                        );
                    }
                }
            }
            return;
        }

        // Explicit import (`use path::Trait;` or `use path::Trait as _;` or `use path::Trait as Alias;`)
        // Fast O(1) negative filters before walking `std`/external `CrateModTree`s:
        // 1. For `std`/`core`/`alloc`: skip if `leaf` isn't a `Trait` OR isn't implemented by the receiver.
        // 2. For external crates: skip if `leaf` exists in `world.ridx` purely as non-trait items (struct/enum/fn).
        if let Some(&first) = segs.first()
            && let Some(&leaf) = segs.last()
        {
            let alias_wanted = !alias.is_empty()
                && alias != "_"
                && wanted_trait_keys.is_some_and(|w| w.contains(&hash64_str(alias)));
            if matches!(first, "std" | "core" | "alloc") {
                if (wanted_trait_keys.is_some_and(|w| !w.contains(&hash64_str(leaf)))
                    && !alias_wanted)
                    || !self
                        .world()
                        .lookup_exact_symbol(leaf)
                        .iter()
                        .any(|&(_, _, k)| k == DefKind::Trait)
                {
                    return;
                }
                if let Some(gid) = self.resolve_canonical_std_trait_import_fast(
                    from_crate,
                    from_mod,
                    inline_mod_path,
                    segs,
                    is_global,
                    overlay,
                ) {
                    push_trait(leaf.to_owned(), Some(gid));
                    return;
                }
            } else if !matches!(first, "crate" | "self" | "super") {
                let syms = self.world().lookup_exact_symbol(leaf);
                if !syms.is_empty() && !syms.iter().any(|&(_, _, k)| k == DefKind::Trait) {
                    return;
                }
                let leaf_has_blanket = self
                    .world()
                    .impls_for_trait(hash64_str(leaf))
                    .first()
                    .is_some_and(|r| r.self_ty_fp == 0);
                if wanted_trait_keys.is_some_and(|w| !w.contains(&hash64_str(leaf)))
                    && !alias_wanted
                    && !leaf_has_blanket
                    && syms.iter().any(|&(_, _, k)| k == DefKind::Trait)
                {
                    return;
                }
            }
        }
        let resolved = self.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_mod_path,
            None,
            segs,
            is_global,
            0,
            overlay,
        );
        for rid in resolved {
            if let Some(info) = self.def_info(rid, overlay)
                && info.kind == DefKind::Trait
            {
                push_trait(info.name, Some(rid));
            }
        }
    }

    pub(super) fn resolve_assoc_on_type_inner(
        &self,
        scope: ResolveScope<'_>,
        ty_spec: (Option<GlobalDefId>, &str),
        item_spec: (&str, bool),
        depth: u8,
        state: &mut ResolveState,
    ) -> Vec<GlobalDefId> {
        let ResolveScope {
            mod_id: from_mod,
            overlay,
            ..
        } = scope;
        let (ty_def, ty_name) = ty_spec;
        let (item_name, prefer_methods) = item_spec;
        if depth > state.max_depth || state.exhausted() {
            return Vec::new();
        }
        let concrete_def =
            ty_def.map(|d| self.unwrap_type_alias_inner(d, depth + 1, overlay, state));
        let clean_item = strip_raw_ident(item_name);

        // If the receiver/qualifier is directly a Trait (e.g. `dyn MyTrait` or `MyTrait::foo`),
        // look directly inside the trait AND its transitive super-traits!
        if let Some(tdef) = concrete_def
            && self
                .def_info(tdef, overlay)
                .is_some_and(|d| d.kind == DefKind::Trait)
        {
            let trait_hits = self.find_trait_assoc_item_inner(
                tdef,
                clean_item,
                prefer_methods,
                depth + 1,
                overlay,
                state,
            );
            if !trait_hits.is_empty() {
                return trait_hits;
            }
        }

        // Determine the type's canonical head name.
        let effective_ty_name: String = if let Some(cdef) = concrete_def
            && let Some(info) = self.def_info(cdef, overlay)
        {
            strip_raw_ident(&info.name).to_owned()
        } else {
            strip_raw_ident(ty_name).to_owned()
        };

        if effective_ty_name.is_empty() {
            return Vec::new();
        }

        let cycle_key = (
            u16::MAX,
            from_mod,
            hash_assoc(&effective_ty_name, clean_item),
        );
        if !state.active.insert(cycle_key) {
            state.cycle_hit = true;
            return Vec::new();
        }

        let prev_assoc = state.in_assoc_scan;
        state.in_assoc_scan = true;
        let mut res = self.resolve_assoc_on_type_body(
            scope,
            (concrete_def, &effective_ty_name),
            (clean_item, prefer_methods),
            depth,
            state,
        );
        // Rust allows inherent impls directly on type aliases (e.g. Rust 1.99+
        // `pub type AtomicBool = Atomic<bool>; impl AtomicBool { pub const fn new(...) }`).
        // If looking up under the unwrapped target name found nothing, retry under the alias name!
        if res.is_empty()
            && let Some(raw_def) = ty_def
            && concrete_def != Some(raw_def)
            && let Some(raw_info) = self.def_info(raw_def, overlay)
        {
            let raw_name = strip_raw_ident(&raw_info.name);
            if !raw_name.is_empty() && raw_name != effective_ty_name {
                res = self.resolve_assoc_on_type_body(
                    scope,
                    (Some(raw_def), raw_name),
                    (clean_item, prefer_methods),
                    depth,
                    state,
                );
            }
        }
        state.in_assoc_scan = prev_assoc;
        state.active.remove(&cycle_key);
        res
    }

    pub(super) fn resolve_assoc_on_type_body(
        &self,
        scope: ResolveScope<'_>,
        ty_spec: (Option<GlobalDefId>, &str),
        item_spec: (&str, bool),
        depth: u8,
        state: &mut ResolveState,
    ) -> Vec<GlobalDefId> {
        let ResolveScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline_mod_path,
            overlay,
            ..
        } = scope;
        let (concrete_def, effective_ty_name) = ty_spec;
        let (clean_item, prefer_methods) = item_spec;
        let mut inherent_hits: Vec<GlobalDefId> = Vec::new();
        let mut in_scope_trait_hits: Vec<GlobalDefId> = Vec::new();
        let mut other_trait_hits: Vec<GlobalDefId> = Vec::new();

        // Collect trait names visibly in scope in `(from_crate, from_mod, inline_mod_path)` for tie-breaking.
        let traits_in_scope =
            self.collect_in_scope_names(from_crate, from_mod, inline_mod_path, overlay);

        // Deferred candidate traits for Pass 3 (default trait methods when impl didn't override `clean_item`).
        let mut default_trait_candidates: Vec<DefaultTraitCandidate> = Vec::new();

        // Pass 1+2 (Overlay): Check live `DirtyOverlay` impls FIRST so unsaved newly typed methods resolve immediately!
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.self_type_head != effective_ty_name
                        || !self.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    if imp.is_inherent
                        && let Some(cdef) = concrete_def
                        && of.crate_id != cdef.crate_id
                    {
                        continue;
                    }
                    let mut matched_here = false;
                    for &cidx in &imp.children {
                        if let Some(cdef) = of.defs.get(cidx as usize)
                            && strip_raw_ident(&cdef.name) == clean_item
                            && (!prefer_methods || cdef.kind == DefKind::Fn)
                            && self.is_overlay_def_cfg_active(of, cdef)
                        {
                            matched_here = true;
                            let id = of.global_def_id(cidx);
                            if imp.is_inherent {
                                push_unique(&mut inherent_hits, id);
                            } else {
                                let from_edition = self.crate_edition(from_crate);
                                let in_scope = imp.trait_head.as_deref().is_some_and(|th| {
                                    is_prelude_trait_for_edition(th, from_edition)
                                        || traits_in_scope.contains(th)
                                        || of.crate_id == from_crate
                                });
                                if in_scope {
                                    push_unique(&mut in_scope_trait_hits, id);
                                } else {
                                    push_unique(&mut other_trait_hits, id);
                                }
                            }
                        }
                    }
                    if !matched_here
                        && !imp.is_inherent
                        && let Some(ref tr_path) = imp.trait_path
                    {
                        let imp_inline = of
                            .defs
                            .get(imp.overlay_def_idx as usize)
                            .map(|d| d.inline_mod_path.clone())
                            .unwrap_or_default();
                        let from_edition = self.crate_edition(from_crate);
                        let in_scope = imp.trait_head.as_deref().is_some_and(|th| {
                            is_prelude_trait_for_edition(th, from_edition)
                                || traits_in_scope.contains(th)
                                || of.crate_id == from_crate
                        });
                        default_trait_candidates.push(DefaultTraitCandidate {
                            impl_crate: of.crate_id,
                            impl_mod: of.owning_mod,
                            inline_mod_path: imp_inline,
                            trait_path: tr_path.clone(),
                            trait_is_global: imp.trait_is_global,
                            in_scope,
                        });
                    }
                }
            }
            if !inherent_hits.is_empty() {
                return inherent_hits;
            }
        }

        let world = self.world();
        let impl_recs = if effective_ty_name == "slice" {
            let mut v = world.impls_for_self_ty(hash64_str("[slice]"));
            v.extend(world.impls_for_self_ty(hash64_str("slice")));
            v
        } else {
            world.impls_for_self_ty(hash64_str(effective_ty_name))
        };

        // Zero-copy 1-microsecond FST lookup of every active symbol named `clean_item` (plus `r#`
        // raw-ident form). Because `world.ridx`'s FST indexes every active non-Impl def, a child
        // `cidx` of `impl_def_idx` named `clean_item` MUST appear here with `parent_def == impl_def_idx`!
        // This eliminates ALL `CrateModTree::build` calls from Pass 1 and Pass 2!
        let mut syms_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        for (cid, local_def, kind) in world.lookup_exact_symbol(clean_item) {
            if prefer_methods && kind != DefKind::Fn {
                continue;
            }
            syms_by_crate.entry(cid).or_default().push(local_def);
        }
        let raw_name = format!("r#{clean_item}");
        for (cid, local_def, kind) in world.lookup_exact_symbol(&raw_name) {
            if prefer_methods && kind != DefKind::Fn {
                continue;
            }
            syms_by_crate.entry(cid).or_default().push(local_def);
        }

        // Pass 1 (Shards — Inherent ONLY, 100% zero-copy, ZERO `CrateModTree` builds!):
        let sys_ids_for_incoherent = self.sysroot_crate_ids();
        let target_is_sysroot =
            concrete_def.is_some_and(|cdef| sys_ids_for_incoherent.contains(&Some(cdef.crate_id)));
        for rec in &impl_recs {
            if rec.trait_key != 0 {
                continue;
            }
            let impl_crate = rec.crate_idx();
            let Some(cand_cidxs) = syms_by_crate.get(&impl_crate) else {
                continue;
            };
            if let Some(cdef) = concrete_def
                && !world.crate_reaches(cdef.crate_id, impl_crate)
            {
                continue;
            }
            if !world.is_cfg_active(impl_crate, rec.cfg_id()) {
                continue;
            }
            let cross_sysroot_incoherent = concrete_def.is_some_and(|cdef| {
                impl_crate != cdef.crate_id
                    && target_is_sysroot
                    && sys_ids_for_incoherent.contains(&Some(impl_crate))
            });
            if let Some(cdef) = concrete_def
                && impl_crate != cdef.crate_id
                && !cross_sysroot_incoherent
            {
                continue;
            }
            let Some(shard) = self.cache.get_shard(impl_crate) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let impl_def_idx = rec.local_def_id();
            let Some(impl_def) = defs.get(impl_def_idx as usize) else {
                continue;
            };
            if unpack_kind(impl_def.kind_flags) != DefKind::Impl {
                continue;
            }
            if let Some(ov) = overlay
                && (ov.is_file_dirty(impl_crate, impl_def.file_id)
                    || !self.is_shard_file_active_with_overlay(
                        impl_crate,
                        impl_def.file_id,
                        overlay,
                    ))
            {
                continue;
            }
            let (_, impl_sig) = view.def_sig(impl_def);
            let hdr = parse_impl_header(impl_sig);
            if !hdr.self_type_head.is_empty() && hdr.self_type_head != effective_ty_name {
                continue;
            }
            // Verify cross-sysroot `#[rustc_allow_incoherent_impl]` targets `cdef` specifically
            // (e.g. `alloc::io::error::impl Error` -> `core::io::error::Error`, NOT `core::fmt::Error`).
            if cross_sysroot_incoherent
                && let Some(cdef) = concrete_def
                && !hdr.self_type_path.is_empty()
            {
                let imod = Self::def_owner_mod_fast(&view, impl_def_idx);
                let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                let resolved_self = self.resolve_targets(
                    ResolveScope {
                        crate_id: impl_crate,
                        mod_id: imod,
                        inline_mod_path: &[],
                        enclosing_item: None,
                        overlay,
                    },
                    (&segs, hdr.self_type_is_global),
                    depth + 1,
                    state,
                );
                if !resolved_self.is_empty()
                    && !resolved_self.iter().any(|t| match *t {
                        Target::Def(d) => {
                            d == cdef
                                || self.unwrap_type_alias_inner(d, depth + 1, overlay, state)
                                    == cdef
                        }
                        Target::ModRoot(_) => false,
                    })
                {
                    continue;
                }
            }
            for &cidx in cand_cidxs {
                if let Some(cdef) = defs.get(cidx as usize)
                    && cdef.parent_def == impl_def_idx
                {
                    push_unique(
                        &mut inherent_hits,
                        GlobalDefId {
                            crate_id: impl_crate,
                            local_def: cidx,
                        },
                    );
                }
            }
        }

        // Inherent items ALWAYS shadow trait items in Rust — return immediately!
        if !inherent_hits.is_empty() {
            if inherent_hits.len() > 1
                && let Some(cdef) = concrete_def
                && !is_overlay_def(cdef.local_def)
                && let Some(shard) = self.cache.get_shard(cdef.crate_id)
            {
                let view = shard.view();
                let defs = view.defs();
                if let Some(cdef_rec) = defs.get(cdef.local_def as usize) {
                    let cdef_file = cdef_rec.file_id;
                    let cdef_mod = Self::def_owner_mod_fast(&view, cdef.local_def);
                    let cdef_fp = view.file_path(cdef_file);
                    let cdef_in_sys = cdef_fp.contains("/sys/") || cdef_fp.contains("\\sys\\");

                    // Identify modules in the same crate that declare a *different* type with the
                    // same name (e.g. `std::sys::time::Instant` vs `std::time::Instant`): an
                    // unqualified `impl Instant` inside such a module unambiguously belongs to
                    // that local type, never to `cdef`.
                    let mut other_same_name_locs: FxHashSet<(u16, u32)> = FxHashSet::default();
                    for (cid, ldef, kind) in world.lookup_exact_symbol(effective_ty_name) {
                        if cid == cdef.crate_id
                            && ldef != cdef.local_def
                            && matches!(
                                kind,
                                DefKind::Struct
                                    | DefKind::Enum
                                    | DefKind::Union
                                    | DefKind::TypeAlias
                            )
                            && let Some(orec) = defs.get(ldef as usize)
                        {
                            let omod = Self::def_owner_mod_fast(&view, ldef);
                            other_same_name_locs.insert((orec.file_id, omod));
                        }
                    }

                    if !other_same_name_locs.is_empty() {
                        let filtered: Vec<GlobalDefId> = inherent_hits
                            .iter()
                            .copied()
                            .filter(|h| {
                                if h.crate_id != cdef.crate_id || is_overlay_def(h.local_def) {
                                    return true;
                                }
                                let Some(hrec) = defs.get(h.local_def as usize) else {
                                    return true;
                                };
                                let Some(irec) = defs.get(hrec.parent_def as usize) else {
                                    return true;
                                };
                                let imod = Self::def_owner_mod_fast(&view, hrec.parent_def);
                                if irec.file_id == cdef_file && imod == cdef_mod {
                                    return true;
                                }
                                if other_same_name_locs.contains(&(irec.file_id, imod)) {
                                    let (_, isig) = view.def_sig(irec);
                                    let hdr = parse_impl_header(isig);
                                    if hdr.self_type_path.len() == 1 && !hdr.self_type_is_global {
                                        return false;
                                    }
                                }
                                true
                            })
                            .collect();
                        if !filtered.is_empty() {
                            inherent_hits = filtered;
                        }
                    }

                    if inherent_hits.len() > 1 && !cdef_in_sys {
                        let non_sys: Vec<GlobalDefId> = inherent_hits
                            .iter()
                            .copied()
                            .filter(|h| {
                                if h.crate_id != cdef.crate_id || is_overlay_def(h.local_def) {
                                    return true;
                                }
                                let Some(hrec) = defs.get(h.local_def as usize) else {
                                    return true;
                                };
                                let fp = view.file_path(hrec.file_id);
                                !fp.contains("/sys/") && !fp.contains("\\sys\\")
                            })
                            .collect();
                        if !non_sys.is_empty() {
                            inherent_hits = non_sys;
                        }
                    }
                }
            }
            return inherent_hits;
        }

        // Pass 2 (Shards — Trait impl direct overrides, 100% zero-copy, ZERO `CrateModTree` builds!):
        // First scan ONLY crates that actually contain `clean_item`!
        let mut matched_impl_defs: FxHashSet<(u16, u32)> = FxHashSet::default();
        for rec in &impl_recs {
            if rec.trait_key == 0 {
                continue;
            }
            let impl_crate = rec.crate_idx();
            let Some(cand_cidxs) = syms_by_crate.get(&impl_crate) else {
                continue;
            };
            if let Some(cdef) = concrete_def
                && !world.crate_reaches(cdef.crate_id, impl_crate)
            {
                continue;
            }
            if !world.is_cfg_active(impl_crate, rec.cfg_id()) {
                continue;
            }
            let Some(shard) = self.cache.get_shard(impl_crate) else {
                continue;
            };
            let view = shard.view();
            let defs = view.defs();
            let impl_def_idx = rec.local_def_id();
            let Some(impl_def) = defs.get(impl_def_idx as usize) else {
                continue;
            };
            if unpack_kind(impl_def.kind_flags) != DefKind::Impl {
                continue;
            }
            if let Some(ov) = overlay
                && (ov.is_file_dirty(impl_crate, impl_def.file_id)
                    || !self.is_shard_file_active_with_overlay(
                        impl_crate,
                        impl_def.file_id,
                        overlay,
                    ))
            {
                continue;
            }
            let (_, impl_sig) = view.def_sig(impl_def);
            let hdr = parse_impl_header(impl_sig);
            if !hdr.self_type_head.is_empty() && hdr.self_type_head != effective_ty_name {
                continue;
            }
            let from_edition = self.crate_edition(from_crate);
            let in_scope = hdr.trait_head.as_deref().is_some_and(|th| {
                is_prelude_trait_for_edition(th, from_edition)
                    || traits_in_scope.contains(th)
                    || impl_crate == from_crate
            });
            for &cidx in cand_cidxs {
                if let Some(cdef) = defs.get(cidx as usize)
                    && cdef.parent_def == impl_def_idx
                {
                    matched_impl_defs.insert((impl_crate, impl_def_idx));
                    let id = GlobalDefId {
                        crate_id: impl_crate,
                        local_def: cidx,
                    };
                    if in_scope {
                        push_unique(&mut in_scope_trait_hits, id);
                    } else {
                        push_unique(&mut other_trait_hits, id);
                    }
                }
            }
        }

        if !in_scope_trait_hits.is_empty() {
            return in_scope_trait_hits;
        }

        // Pass 3 (Default trait items): ONLY collect shard trait-impl candidates when Pass 1 & 2
        // produced no in-scope hit AND `clean_item` exists somewhere in the world or overlay!
        if overlay.is_some() || !syms_by_crate.is_empty() {
            let mut oos_collect_budget = 24usize;
            for rec in &impl_recs {
                if rec.trait_key == 0 {
                    continue;
                }
                let impl_crate = rec.crate_idx();
                let impl_def_idx = rec.local_def_id();
                if let Some(cdef) = concrete_def
                    && !world.crate_reaches(cdef.crate_id, impl_crate)
                {
                    continue;
                }
                if matched_impl_defs.contains(&(impl_crate, impl_def_idx))
                    || !world.is_cfg_active(impl_crate, rec.cfg_id())
                {
                    continue;
                }
                let Some(shard) = self.cache.get_shard(impl_crate) else {
                    continue;
                };
                let view = shard.view();
                let Some(impl_def) = view.defs().get(impl_def_idx as usize) else {
                    continue;
                };
                let def_kind = unpack_kind(impl_def.kind_flags);
                if def_kind != DefKind::Impl {
                    // Synthesized `#[derive(...)]` impl records point directly to the ADT def
                    // (`Struct` / `Enum` / `Union`) with `rec.trait_key = hash64_str(trait_name)`.
                    if matches!(def_kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                        && concrete_def.is_none_or(|cdef| {
                            cdef.crate_id == impl_crate && cdef.local_def == impl_def_idx
                        })
                    {
                        let from_edition = self.crate_edition(from_crate);
                        const BUILTIN_DERIVES: &[(&str, Option<&[&str]>)] = &[
                            ("Default", None),
                            ("Clone", None),
                            ("Copy", None),
                            ("PartialEq", None),
                            ("Eq", None),
                            ("PartialOrd", None),
                            ("Ord", None),
                            ("Debug", Some(&["core", "fmt", "Debug"])),
                            ("Hash", Some(&["core", "hash", "Hash"])),
                        ];
                        let mut matched_derive: Option<(Vec<String>, bool)> = None;
                        for &(bn, qual) in BUILTIN_DERIVES {
                            if hash64_str(bn) == rec.trait_key {
                                let in_sc = is_prelude_trait_for_edition(bn, from_edition)
                                    || traits_in_scope.contains(bn);
                                let tp = if in_sc {
                                    vec![bn.to_owned()]
                                } else if let Some(q) = qual {
                                    q.iter().map(|s| (*s).to_owned()).collect()
                                } else {
                                    vec![bn.to_owned()]
                                };
                                matched_derive = Some((tp, in_sc));
                                break;
                            }
                        }
                        if matched_derive.is_none() {
                            for tname in &traits_in_scope {
                                if hash64_str(tname) == rec.trait_key {
                                    matched_derive = Some((vec![tname.clone()], true));
                                    break;
                                }
                            }
                        }
                        if let Some((tr_path, in_scope)) = matched_derive {
                            if !in_scope {
                                if oos_collect_budget == 0 {
                                    continue;
                                }
                                oos_collect_budget -= 1;
                            }
                            default_trait_candidates.push(DefaultTraitCandidate {
                                impl_crate: from_crate,
                                impl_mod: from_mod,
                                inline_mod_path: inline_mod_path.to_vec(),
                                trait_path: tr_path,
                                trait_is_global: false,
                                in_scope,
                            });
                        }
                    }
                    continue;
                }
                if let Some(ov) = overlay
                    && (ov.is_file_dirty(impl_crate, impl_def.file_id)
                        || !self.is_shard_file_active_with_overlay(
                            impl_crate,
                            impl_def.file_id,
                            overlay,
                        ))
                {
                    continue;
                }
                let (_, impl_sig) = view.def_sig(impl_def);
                let hdr = parse_impl_header(impl_sig);
                if !hdr.self_type_head.is_empty() && hdr.self_type_head != effective_ty_name {
                    continue;
                }
                let Some(tr_path) = hdr.trait_path else {
                    continue;
                };
                let from_edition = self.crate_edition(from_crate);
                let in_scope = hdr.trait_head.as_deref().is_some_and(|th| {
                    is_prelude_trait_for_edition(th, from_edition)
                        || traits_in_scope.contains(th)
                        || impl_crate == from_crate
                });
                if !in_scope {
                    if oos_collect_budget == 0 {
                        continue;
                    }
                    oos_collect_budget -= 1;
                }
                let impl_mod = Self::def_owner_mod_fast(&view, impl_def_idx);
                default_trait_candidates.push(DefaultTraitCandidate {
                    impl_crate,
                    impl_mod,
                    inline_mod_path: Vec::new(),
                    trait_path: tr_path,
                    trait_is_global: hdr.trait_is_global,
                    in_scope,
                });
            }
        }

        // Pass 3: Check default trait items (and super-traits) ONLY when no inherent/in-scope override matched,
        // and only when `clean_item` could plausibly exist in the world or overlay.
        if !default_trait_candidates.is_empty()
            && (overlay.is_some() || !world.lookup_exact_symbol(clean_item).is_empty())
        {
            // Check in-scope traits BEFORE out-of-scope traits; deduplicate trait paths per module.
            let mut checked_traits: FxHashSet<(u16, u32, String)> = FxHashSet::default();
            for want_in_scope in [true, false] {
                if !in_scope_trait_hits.is_empty() {
                    break;
                }
                if !want_in_scope && !other_trait_hits.is_empty() {
                    break;
                }
                let mut out_of_scope_budget = 24usize;
                for cand in &default_trait_candidates {
                    if cand.in_scope != want_in_scope {
                        continue;
                    }
                    let dedup_key = (cand.impl_crate, cand.impl_mod, cand.trait_path.join("::"));
                    if !checked_traits.insert(dedup_key) {
                        continue;
                    }
                    if !want_in_scope {
                        if out_of_scope_budget == 0 {
                            break;
                        }
                        out_of_scope_budget -= 1;
                    }
                    let tr_segs: Vec<&str> = cand.trait_path.iter().map(String::as_str).collect();
                    let tr_targets = self.resolve_targets(
                        ResolveScope {
                            crate_id: cand.impl_crate,
                            mod_id: cand.impl_mod,
                            inline_mod_path: &cand.inline_mod_path,
                            enclosing_item: None,
                            overlay,
                        },
                        (&tr_segs, cand.trait_is_global),
                        depth + 1,
                        state,
                    );
                    for t in tr_targets {
                        let Target::Def(td) = t else { continue };
                        for id in self.find_trait_assoc_item_inner(
                            td,
                            clean_item,
                            prefer_methods,
                            depth + 1,
                            overlay,
                            state,
                        ) {
                            if cand.in_scope {
                                push_unique(&mut in_scope_trait_hits, id);
                            } else {
                                push_unique(&mut other_trait_hits, id);
                            }
                        }
                    }
                }
            }
        }

        if !in_scope_trait_hits.is_empty() {
            return in_scope_trait_hits;
        }
        if !other_trait_hits.is_empty() {
            return other_trait_hits;
        }

        // Pass 3.5 (In-scope blanket traits): e.g. `TestDB::with_files(...)` where
        // `use test_fixture::WithFixture;` and `impl<DB: ...> WithFixture for DB {}`.
        // Guarded by an O(1) check that `clean_item` exists in the workspace/overlay AND that
        // the in-scope trait has an actual bare-type-param blanket impl (`for T`, excluding
        // `&T`/`&mut T`/`*const T`/`[T]`/`(T,)`).
        if concrete_def.is_some() && (!syms_by_crate.is_empty() || overlay.is_some()) {
            let mut blanket_trait_keys: FxHashSet<u64> = FxHashSet::default();
            let mut has_blanket_supertrait = false;
            if overlay.is_none() {
                for (&scid, defs) in &syms_by_crate {
                    if scid != from_crate && !world.crate_reaches(scid, from_crate) {
                        continue;
                    }
                    let Some(sshard) = self.cache.get_shard(scid) else {
                        continue;
                    };
                    let sview = sshard.view();
                    let sdefs = sview.defs();
                    for &didx in defs {
                        if let Some(d) = sdefs.get(didx as usize)
                            && d.parent_def != u32::MAX
                            && let Some(pd) = sdefs.get(d.parent_def as usize)
                            && unpack_kind(pd.kind_flags) == DefKind::Trait
                        {
                            let tname = strip_raw_ident(sview.def_name(pd));
                            if !matches!(tname, "From" | "Into" | "TryFrom" | "TryInto") {
                                let tkey = hash64_str(tname);
                                if self.trait_has_bare_blanket_impl(tname, None) {
                                    blanket_trait_keys.insert(tkey);
                                } else if self.trait_is_supertrait_of_bare_blanket(tkey) {
                                    has_blanket_supertrait = true;
                                }
                            }
                        }
                    }
                }
            }
            if overlay.is_some() || !blanket_trait_keys.is_empty() || has_blanket_supertrait {
                let in_scope_traits = if overlay.is_some() {
                    self.collect_in_scope_traits(from_crate, from_mod, inline_mod_path, overlay)
                } else {
                    // `key_wanted` inside `collect_in_scope_traits_filtered` also accepts any
                    // in-scope blanket trait (`self_ty_fp == 0`), so `trait Sub: Super {}` with
                    // `impl<T> Sub for T {}` still resolves `MyType::super_assoc()`!
                    self.collect_in_scope_traits_filtered(
                        from_crate,
                        from_mod,
                        inline_mod_path,
                        overlay,
                        Some(&blanket_trait_keys),
                    )
                };
                for (tname, tgid_opt) in in_scope_traits {
                    let Some(tgid) = tgid_opt else { continue };
                    if matches!(tname.as_str(), "From" | "Into" | "TryFrom" | "TryInto") {
                        continue;
                    }
                    if !self.trait_has_bare_blanket_impl(&tname, overlay) {
                        continue;
                    }
                    for id in self.find_trait_assoc_item_inner(
                        tgid,
                        clean_item,
                        prefer_methods,
                        depth + 1,
                        overlay,
                        state,
                    ) {
                        push_unique(&mut in_scope_trait_hits, id);
                    }
                }
                if !in_scope_trait_hits.is_empty() {
                    return in_scope_trait_hits;
                }
            }
        }

        // Pass 4 (Universal blanket prelude conversion traits): in Rust `core::convert`,
        // every sized type implements `From<Self>`, `Into<Self>`, `TryFrom<Self>`, `TryInto<Self>`.
        // Only resolve to the canonical sysroot trait (never shadowing custom user traits).
        if let Some(blanket_trait) = match clean_item {
            "from" => Some("From"),
            "into" => Some("Into"),
            "try_from" => Some("TryFrom"),
            "try_into" => Some("TryInto"),
            _ => None,
        } {
            let from_edition = self.crate_edition(from_crate);
            if is_prelude_trait_for_edition(blanket_trait, from_edition)
                || traits_in_scope.contains(blanket_trait)
            {
                let sys_ids = self.sysroot_crate_ids();
                let tr_targets =
                    self.resolve_targets(scope, (&[blanket_trait], false), depth + 1, state);
                for t in tr_targets {
                    let Target::Def(td) = t else { continue };
                    if !sys_ids.contains(&Some(td.crate_id)) {
                        continue;
                    }
                    for id in self.find_trait_assoc_item_inner(
                        td,
                        clean_item,
                        prefer_methods,
                        depth + 1,
                        overlay,
                        state,
                    ) {
                        push_unique(&mut in_scope_trait_hits, id);
                    }
                }
            }
        }

        in_scope_trait_hits
    }

    /// Returns `true` when `trait_name` has an active blanket impl with a bare type-parameter
    /// `Self` (`impl<T: ...> Trait for T`, excluding `&T`/`&mut T`/`*const T`/`[T]`/`(T,)`).
    fn trait_is_supertrait_of_bare_blanket(&self, trait_name_hash: u64) -> bool {
        let keys = self.blanket_supertrait_keys.get_or_init(|| {
            let mut out = FxHashSet::default();
            let world = self.world();
            let is_bare_ident = |s: &str| {
                !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            };
            let mut seen_blanket_traits: FxHashSet<String> = FxHashSet::default();
            for rec in world.impls_for_self_ty(0) {
                if rec.trait_key == 0 || !world.is_cfg_active(rec.crate_idx(), rec.cfg_id()) {
                    continue;
                }
                let cid = rec.crate_idx();
                let Some(shard) = self.cache.get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let Some(def) = view.defs().get(rec.local_def_id() as usize) else {
                    continue;
                };
                let (_, sig) = view.def_sig(def);
                let hdr = parse_impl_header(sig);
                let Some(ref th) = hdr.trait_head else {
                    continue;
                };
                if matches!(th.as_str(), "From" | "Into" | "TryFrom" | "TryInto")
                    || !is_bare_ident(&hdr.self_type_display)
                    || seen_blanket_traits.contains(th)
                {
                    continue;
                }
                let fimpl = crate::sig::parse_full_impl(sig);
                if fimpl
                    .generics
                    .type_params
                    .iter()
                    .any(|gp| gp.name == hdr.self_type_display)
                {
                    seen_blanket_traits.insert(th.clone());
                }
            }
            // BFS up to depth 3 over declared supertraits of each bare-blanket trait.
            let mut queue: Vec<(String, u8)> =
                seen_blanket_traits.into_iter().map(|t| (t, 0u8)).collect();
            let mut expanded: FxHashSet<String> = FxHashSet::default();
            while let Some((tname, depth)) = queue.pop() {
                if depth >= 3 || !expanded.insert(tname.clone()) {
                    continue;
                }
                for (tcid, tldef, tkind) in world.lookup_exact_symbol(&tname) {
                    if tkind != DefKind::Trait {
                        continue;
                    }
                    let Some(tsh) = self.cache.get_shard(tcid) else {
                        continue;
                    };
                    let tview = tsh.view();
                    let Some(tdef) = tview.defs().get(tldef as usize) else {
                        continue;
                    };
                    let (_, tsig) = tview.def_sig(tdef);
                    let thdr = crate::sig::parse_trait_header(tsig);
                    for sb in thdr.super_bounds {
                        if let Some(sh) = sb.head_name()
                            && !matches!(sh, "Sized" | "Send" | "Sync" | "Unpin" | "Copy" | "Clone")
                        {
                            out.insert(hash64_str(sh));
                            queue.push((sh.to_owned(), depth + 1));
                        }
                    }
                }
            }
            out
        });
        keys.contains(&trait_name_hash)
    }

    fn trait_has_bare_blanket_impl(
        &self,
        trait_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let is_bare_ident =
            |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for imp in &of.impls {
                    if !imp.is_inherent
                        && imp.trait_head.as_deref() == Some(trait_name)
                        && self.is_overlay_impl_cfg_active(of, imp)
                        && let Some(d) = of.defs.get(imp.overlay_def_idx as usize)
                    {
                        let fimpl = crate::sig::parse_full_impl(&d.signature);
                        let hdr = parse_impl_header(&d.signature);
                        if is_bare_ident(&hdr.self_type_display)
                            && fimpl
                                .generics
                                .type_params
                                .iter()
                                .any(|gp| gp.name == hdr.self_type_display)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        let world = self.world();
        for rec in world.impls_for_trait(hash64_str(trait_name)) {
            if rec.self_ty_fp != 0 {
                break;
            }
            let cid = rec.crate_idx();
            let ldef = rec.local_def_id();
            let Some(shard) = self.cache.get_shard(cid) else {
                continue;
            };
            let view = shard.view();
            let Some(def) = view.defs().get(ldef as usize) else {
                continue;
            };
            if unpack_kind(def.kind_flags) != DefKind::Impl {
                continue;
            }
            if let Some(ov) = overlay
                && ov.is_file_dirty(cid, def.file_id)
            {
                continue;
            }
            let (_, sig) = view.def_sig(def);
            let hdr = parse_impl_header(sig);
            if is_bare_ident(&hdr.self_type_display) {
                return true;
            }
        }
        false
    }
}
