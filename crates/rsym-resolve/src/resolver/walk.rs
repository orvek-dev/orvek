//! Multi-segment path walk engine: modules, defs, imports, globs, preludes, and scope enumeration.

use rsym_store::{DefKind, Visibility, unpack_kind, unpack_vis};
use rustc_hash::FxHashSet;

use super::*;
use crate::module_tree::{MOD_ROOT, ParsedImport};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::strip_raw_ident;
use crate::types::GlobalDefId;

impl Resolver {
    pub(super) fn resolve_targets(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        depth: u8,
        state: &mut ResolveState,
    ) -> Vec<Target> {
        let ResolveScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline_mod_path,
            ..
        } = scope;
        let (segments, is_global) = path;
        if segments.is_empty() || state.exhausted() || state.depth_exceeded(depth) {
            return Vec::new();
        }

        // Cycle detection + negative memoization for diamond glob DAGs.
        let key = (from_crate, from_mod, hash_segments(segments, is_global));
        if inline_mod_path.is_empty() && state.is_visited_empty(&key) {
            return Vec::new();
        }
        if !state.active.insert(key) {
            state.cycle_hit = true;
            return Vec::new();
        }
        state.steps += 1;
        let prev_cycle = state.cycle_hit;
        let prev_depth = state.depth_hit;
        state.cycle_hit = false;
        state.depth_hit = false;

        let res = self.resolve_targets_inner(scope, path, depth, state);

        state.active.remove(&key);
        if res.is_empty() && inline_mod_path.is_empty() && !state.cycle_hit && !state.exhausted() {
            state.mark_visited_empty(key);
        }
        state.cycle_hit |= prev_cycle;
        state.depth_hit |= prev_depth;
        res
    }

    fn resolve_targets_inner(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        depth: u8,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let ResolveScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline_mod_path,
            overlay,
            ..
        } = scope;
        let (segments, is_global) = path;
        let seg0 = strip_raw_ident(segments[0]);
        let rest = &segments[1..];
        let world = self.world();

        // 1. Leading `::foo::...` -> extern crate (Cargo dep, crate-root `extern crate` alias, or self crate).
        if is_global {
            let Some(tc) = self.resolve_extern_crate_with_overlay(from_crate, seg0, overlay) else {
                return Vec::new();
            };
            return self.walk_from_target(
                Target::ModRoot(tc),
                rest,
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            );
        }

        // 2. `crate::...`
        if seg0 == "crate" {
            return self.walk_from_target(
                Target::ModRoot(from_crate),
                rest,
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            );
        }

        // 3. `self::...`
        if seg0 == "self" {
            if !inline_mod_path.is_empty()
                && let Some(ov) = overlay
                && !rest.is_empty()
            {
                let mut res = Vec::new();
                let next = strip_raw_ident(rest[0]);
                for of in ov.files_in_mod(from_crate, from_mod) {
                    for d in of.find_item_in_mod(inline_mod_path, next) {
                        if !self.is_overlay_def_cfg_active(of, d) {
                            continue;
                        }
                        let start = Target::Def(of.global_def_id(d.idx));
                        for t in self.walk_from_target(
                            start,
                            &rest[1..],
                            from_crate,
                            depth + 1,
                            overlay,
                            active_stack,
                        ) {
                            push_unique(&mut res, t);
                        }
                    }
                }
                if !res.is_empty() {
                    return res;
                }
            }
            let start = if from_mod == MOD_ROOT {
                Target::ModRoot(from_crate)
            } else {
                Target::Def(GlobalDefId {
                    crate_id: from_crate,
                    local_def: from_mod,
                })
            };
            return self.walk_from_target(
                start,
                rest,
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            );
        }

        // 4. `super::...` (supports chained `super::super::...`, including overlay inline mods!)
        if seg0 == "super" {
            let Some(tree) = self.get_mod_tree(from_crate) else {
                return Vec::new();
            };
            let mut cur_inline = inline_mod_path.to_vec();
            let mut cur_mod = from_mod;
            let mut idx = 0usize;
            while idx < segments.len() && strip_raw_ident(segments[idx]) == "super" {
                if !cur_inline.is_empty() {
                    cur_inline.pop();
                } else {
                    if cur_mod == MOD_ROOT {
                        return Vec::new();
                    }
                    cur_mod = tree.mod_parent.get(&cur_mod).copied().unwrap_or(MOD_ROOT);
                }
                idx += 1;
            }
            if !cur_inline.is_empty() {
                if let Some(ov) = overlay {
                    let parent_inline = &cur_inline[..cur_inline.len() - 1];
                    let mod_name = cur_inline[cur_inline.len() - 1].as_str();
                    let mut res = Vec::new();
                    for of in ov.files_in_mod(from_crate, cur_mod) {
                        for d in of.find_item_in_mod(parent_inline, mod_name) {
                            if d.kind != DefKind::Module || !self.is_overlay_def_cfg_active(of, d) {
                                continue;
                            }
                            let start = Target::Def(of.global_def_id(d.idx));
                            for t in self.walk_from_target(
                                start,
                                &segments[idx..],
                                from_crate,
                                depth + 1,
                                overlay,
                                active_stack,
                            ) {
                                push_unique(&mut res, t);
                            }
                        }
                    }
                    if !res.is_empty() {
                        return res;
                    }
                }
                let start = if cur_mod == MOD_ROOT {
                    Target::ModRoot(from_crate)
                } else {
                    Target::Def(GlobalDefId {
                        crate_id: from_crate,
                        local_def: cur_mod,
                    })
                };
                let mut full_segs: Vec<&str> = cur_inline.iter().map(String::as_str).collect();
                full_segs.extend_from_slice(&segments[idx..]);
                return self.walk_from_target(
                    start,
                    &full_segs,
                    from_crate,
                    depth + 1,
                    overlay,
                    active_stack,
                );
            }
            let start = if cur_mod == MOD_ROOT {
                Target::ModRoot(from_crate)
            } else {
                Target::Def(GlobalDefId {
                    crate_id: from_crate,
                    local_def: cur_mod,
                })
            };
            return self.walk_from_target(
                start,
                &segments[idx..],
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            );
        }

        // 5. `Self` / `Self::...`
        if seg0 == "Self" {
            return self.resolve_self_path(scope, rest, depth + 1, active_stack);
        }

        // 6. Relative path starting with `seg0`:
        let Some(tree) = self.get_mod_tree(from_crate) else {
            return Vec::new();
        };

        let mut results: Vec<Target> = Vec::new();

        // 6.0 Live DirtyOverlay items & explicit imports in `(from_crate, from_mod, inline_mod_path)` FIRST!
        if let Some(ov) = overlay {
            let files = ov.files_in_mod(from_crate, from_mod);
            for of in files {
                for d in of.find_item_in_mod(inline_mod_path, seg0) {
                    if !self.is_overlay_def_cfg_active(of, d) {
                        continue;
                    }
                    let start = Target::Def(of.global_def_id(d.idx));
                    for t in self.walk_from_target(
                        start,
                        rest,
                        from_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
            }
            for of in files {
                for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_mod_path) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx)
                        || imp.is_glob
                        || imp.local_name() != Some(seg0)
                    {
                        continue;
                    }
                    for t in
                        self.follow_import(scope, imp, rest, (from_crate, depth + 1), active_stack)
                    {
                        push_unique(&mut results, t);
                    }
                }
            }
            if !results.is_empty() {
                return results;
            }
            for of in files {
                for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_mod_path) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) || !imp.is_glob {
                        continue;
                    }
                    for t in self.follow_glob_import(
                        scope,
                        imp,
                        (seg0, rest),
                        (from_crate, depth + 1),
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
            }
            if !results.is_empty() {
                return results;
            }
        }

        // 6a–6c. Shard-backed direct items and imports for the EXACT module (never leak the
        // enclosing file's `from_mod` items/imports into a nested inline module!).
        if let Some(shard_mod) = self.exact_shard_mod(from_crate, from_mod, inline_mod_path) {
            // 6a. Direct item declared in `shard_mod`.
            let from_shard_opt = self.cache.get_shard(from_crate);
            let from_defs = from_shard_opt.as_ref().map(|s| s.view().defs());
            let mut direct_type_ns = false;
            let mut direct_val_ns = false;
            let mut direct_macro_ns = false;
            if let Some(defs) = tree.mod_item_defs(shard_mod, seg0) {
                for &def_idx in defs {
                    if let Some(sdefs) = from_defs
                        && let Some(def) = sdefs.get(def_idx as usize)
                    {
                        let dkind = unpack_kind(def.kind_flags);
                        if dkind == DefKind::Fn && (def.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0 {
                            continue;
                        }
                        if let Some(ov) = overlay {
                            let is_outline =
                                (def.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                            if ov.shadows_shard_def(
                                from_crate,
                                def.file_id,
                                dkind,
                                is_outline,
                                seg0,
                            ) {
                                continue;
                            }
                        }
                        match dkind {
                            DefKind::Module
                            | DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::Trait
                            | DefKind::TypeAlias => direct_type_ns = true,
                            DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant => {
                                direct_val_ns = true;
                            }
                            DefKind::MacroRules | DefKind::MacroDef => direct_macro_ns = true,
                            _ => {}
                        }
                    }
                    let start = Target::Def(GlobalDefId {
                        crate_id: from_crate,
                        local_def: def_idx,
                    });
                    for t in self.walk_from_target(
                        start,
                        rest,
                        from_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
            }

            // 6b. Explicit `use` / `extern crate` imports in `shard_mod`.
            // By Rust E0255, an explicit `use` cannot re-bind a namespace already occupied by an
            // active direct item in the same module. When `!rest.is_empty()`, `seg0` must be a
            // type/module-ns prefix, so a direct type/module item strictly shadows any leaked import.
            if rest.is_empty() || !direct_type_ns {
                for imp in tree.mod_imports(shard_mod) {
                    if overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id)) {
                        continue;
                    }
                    if imp.is_glob || imp.local_name() != Some(seg0) {
                        continue;
                    }
                    let imp_segs = imp.path_refs();
                    for t in self.follow_import_segs(
                        ResolveScope {
                            crate_id: from_crate,
                            mod_id: shard_mod,
                            inline_mod_path: &[],
                            enclosing_item: None,
                            overlay,
                        },
                        (&imp_segs, imp.is_global, imp.is_extern_crate),
                        rest,
                        (from_crate, depth + 1),
                        active_stack,
                    ) {
                        if rest.is_empty()
                            && self.target_conflicts_direct_ns(
                                t,
                                direct_type_ns,
                                direct_val_ns,
                                direct_macro_ns,
                                overlay,
                            )
                        {
                            continue;
                        }
                        push_unique(&mut results, t);
                    }
                }
            }

            if !results.is_empty() {
                return results;
            }

            // 6c. Glob `use ...::*;` imports in `shard_mod`.
            for imp in tree.mod_imports(shard_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id)) {
                    continue;
                }
                if !imp.is_glob {
                    continue;
                }
                let imp_segs = imp.path_refs();
                for t in self.follow_glob_import_segs(
                    ResolveScope {
                        crate_id: from_crate,
                        mod_id: shard_mod,
                        inline_mod_path: &[],
                        enclosing_item: None,
                        overlay,
                    },
                    (&imp_segs, imp.is_global),
                    (seg0, rest),
                    (from_crate, depth + 1),
                    active_stack,
                ) {
                    push_unique(&mut results, t);
                }
            }
        }

        if !results.is_empty() {
            return results;
        }

        // 6d. Extern crate dependency via Cargo crate graph, crate-root `extern crate` alias, or own crate name.
        if let Some(tc) = self.resolve_extern_crate_with_overlay(from_crate, seg0, overlay) {
            for t in self.walk_from_target(
                Target::ModRoot(tc),
                rest,
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            ) {
                push_unique(&mut results, t);
            }
        }

        if !results.is_empty() {
            return results;
        }

        // 6e. Rust 2021/2024 std/core/alloc prelude (disabled under `#![no_implicit_prelude]`).
        if !self.is_no_implicit_prelude(from_crate, from_mod, inline_mod_path, overlay) {
            for t in
                self.resolve_std_prelude(from_crate, seg0, rest, depth + 1, overlay, active_stack)
            {
                push_unique(&mut results, t);
            }
        }

        if !results.is_empty() {
            return results;
        }

        // 6f. Rust 2015 implicit crate-root fallback when in a submodule.
        if from_mod != MOD_ROOT
            && world
                .crates()
                .get(from_crate as usize)
                .is_some_and(|c| c.edition == 2015)
        {
            for t in self.step_module(
                (from_crate, MOD_ROOT),
                (seg0, rest),
                (from_crate, depth + 1),
                overlay,
                active_stack,
            ) {
                push_unique(&mut results, t);
            }
        }

        results
    }

    fn resolve_self_path(
        &self,
        scope: ResolveScope<'_>,
        rest: &[&str],
        depth: u8,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let ResolveScope {
            crate_id: from_crate,
            enclosing_item,
            overlay,
            ..
        } = scope;
        let Some(enc_def) = enclosing_item else {
            return Vec::new();
        };
        let enc_gid = GlobalDefId {
            crate_id: from_crate,
            local_def: enc_def,
        };
        let Some(info) = self.def_info(enc_gid, overlay) else {
            return Vec::new();
        };

        let mut results = Vec::new();
        match info.kind {
            DefKind::Trait => {
                let start = Target::Def(enc_gid);
                return self.walk_from_target(
                    start,
                    rest,
                    from_crate,
                    depth + 1,
                    overlay,
                    active_stack,
                );
            }
            DefKind::Impl => {
                // Fast path for `Self::item` directly inside the current `impl` block.
                if rest.len() == 1 {
                    let target_name = strip_raw_ident(rest[0]);
                    for child in self.def_children(enc_gid, overlay) {
                        if let Some(ci) = self.def_info(child, overlay)
                            && strip_raw_ident(&ci.name) == target_name
                        {
                            push_unique(&mut results, Target::Def(child));
                        }
                    }
                }

                // Resolve `impl`'s self type so `Self`, `Self::Variant`, and items from other
                // `impl` blocks on the same type all resolve accurately.
                let hdr = parse_impl_header(&info.signature);
                if !hdr.self_type_path.is_empty() {
                    let segs: Vec<&str> = hdr.self_type_path.iter().map(String::as_str).collect();
                    let self_targets = self.resolve_targets(
                        ResolveScope {
                            enclosing_item: None,
                            ..scope
                        },
                        (&segs, hdr.self_type_is_global),
                        depth + 1,
                        active_stack,
                    );
                    for st in self_targets {
                        for t in self.walk_from_target(
                            st,
                            rest,
                            from_crate,
                            depth + 1,
                            overlay,
                            active_stack,
                        ) {
                            push_unique(&mut results, t);
                        }
                    }
                }
            }
            _ => {}
        }
        results
    }

    fn walk_from_target(
        &self,
        cur: Target,
        remaining: &[&str],
        requester_crate: u16,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        if remaining.is_empty() {
            return vec![cur];
        }
        let entering_ext = match cur {
            Target::ModRoot(c) => c != requester_crate,
            Target::Def(d) => d.crate_id != requester_crate,
        };
        let prev_xre = active_stack.in_cross_crate_reexport;
        if entering_ext {
            active_stack.in_cross_crate_reexport = true;
        }
        if active_stack.exhausted() || active_stack.depth_exceeded(depth) {
            active_stack.in_cross_crate_reexport = prev_xre;
            return Vec::new();
        }
        let next = strip_raw_ident(remaining[0]);
        let tail = &remaining[1..];

        let res = match cur {
            Target::ModRoot(crate_id) => self.step_module(
                (crate_id, MOD_ROOT),
                (next, tail),
                (requester_crate, depth + 1),
                overlay,
                active_stack,
            ),
            Target::Def(def_id) => self.step_def(
                def_id,
                (next, tail),
                (requester_crate, depth + 1),
                overlay,
                active_stack,
            ),
        };
        active_stack.in_cross_crate_reexport = prev_xre;
        res
    }

    pub(super) fn step_module(
        &self,
        loc: (u16, u32),
        seg: (&str, &[&str]),
        req: (u16, u8),
        overlay: Option<&DirtyOverlay>,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let (crate_id, mod_id) = loc;
        let (next_seg, tail) = seg;
        let (requester_crate, depth) = req;
        let same_crate = crate_id == requester_crate;
        let prev_xre = active_stack.in_cross_crate_reexport;
        if !same_crate {
            active_stack.in_cross_crate_reexport = true;
        }
        if active_stack.exhausted() || active_stack.depth_exceeded(depth) {
            active_stack.in_cross_crate_reexport = prev_xre;
            return Vec::new();
        }
        let step_key = (
            crate_id,
            mod_id,
            hash_step_module(next_seg, tail, same_crate),
        );
        if active_stack.is_visited_empty(&step_key) {
            active_stack.in_cross_crate_reexport = prev_xre;
            return Vec::new();
        }
        if !active_stack.active.insert(step_key) {
            active_stack.cycle_hit = true;
            active_stack.in_cross_crate_reexport = prev_xre;
            return Vec::new();
        }
        active_stack.steps += 1;
        let prev_cycle = active_stack.cycle_hit;
        let prev_depth = active_stack.depth_hit;
        active_stack.cycle_hit = false;
        active_stack.depth_hit = false;

        let res = self.step_module_body(loc, seg, req, overlay, active_stack);

        active_stack.active.remove(&step_key);
        if res.is_empty() && !active_stack.cycle_hit && !active_stack.exhausted() {
            active_stack.mark_visited_empty(step_key);
        }
        active_stack.cycle_hit |= prev_cycle;
        active_stack.depth_hit |= prev_depth;
        active_stack.in_cross_crate_reexport = prev_xre;
        res
    }

    fn step_module_body(
        &self,
        loc: (u16, u32),
        seg: (&str, &[&str]),
        req: (u16, u8),
        overlay: Option<&DirtyOverlay>,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let (crate_id, mod_id) = loc;
        let (next_seg, tail) = seg;
        let (requester_crate, depth) = req;
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return Vec::new();
        };
        let Some(tree) = self.get_mod_tree(crate_id) else {
            return Vec::new();
        };
        let view = shard.view();
        let defs = view.defs();
        let same_crate = crate_id == requester_crate;

        let mut results: Vec<Target> = Vec::new();

        // 0. Check live `DirtyOverlay` files belonging to `(crate_id, mod_id)` FIRST!
        if let Some(ov) = overlay {
            let files = ov.files_in_mod(crate_id, mod_id);
            for of in files {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for d in of.find_item_in_mod(&[], next_seg) {
                    if !self.is_overlay_def_cfg_active(of, d) {
                        continue;
                    }
                    if matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef) {
                        if !same_crate && !self.is_overlay_def_exported_macro(of, d) {
                            continue;
                        }
                    } else if !same_crate && d.vis != Visibility::Pub {
                        continue;
                    }
                    let t = Target::Def(of.global_def_id(d.idx));
                    for res in self.walk_from_target(
                        t,
                        tail,
                        requester_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, res);
                    }
                }
                for (imp_idx, imp) in of.imports_with_idx_in_mod(&[]) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx)
                        || imp.is_glob
                        || imp.local_name() != Some(next_seg)
                    {
                        continue;
                    }
                    if !same_crate && !imp.is_pub {
                        continue;
                    }
                    for res in self.follow_import(
                        ResolveScope {
                            crate_id,
                            mod_id,
                            inline_mod_path: &[],
                            enclosing_item: None,
                            overlay,
                        },
                        imp,
                        tail,
                        (requester_crate, depth + 1),
                        active_stack,
                    ) {
                        push_unique(&mut results, res);
                    }
                }
            }
            // Hoist nested `#[macro_export] macro_rules!` from any dirty file in `crate_id`
            // into `MOD_ROOT` (matching `module_tree.rs` shard hoisting!).
            if mod_id == MOD_ROOT {
                for of in ov.all_files() {
                    if of.crate_id != crate_id || !self.is_overlay_file_active(of, overlay) {
                        continue;
                    }
                    for d in of.find_hoisted_macro_exports(next_seg) {
                        if !self.is_overlay_def_exported_macro(of, d) {
                            continue;
                        }
                        let t = Target::Def(of.global_def_id(d.idx));
                        for res in self.walk_from_target(
                            t,
                            tail,
                            requester_crate,
                            depth + 1,
                            overlay,
                            active_stack,
                        ) {
                            push_unique(&mut results, res);
                        }
                    }
                }
            }
            if !results.is_empty() {
                return results;
            }
            for of in files {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for (imp_idx, imp) in of.imports_with_idx_in_mod(&[]) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) || !imp.is_glob {
                        continue;
                    }
                    if !same_crate && !imp.is_pub {
                        continue;
                    }
                    for res in self.follow_glob_import(
                        ResolveScope {
                            crate_id,
                            mod_id,
                            inline_mod_path: &[],
                            enclosing_item: None,
                            overlay,
                        },
                        imp,
                        (next_seg, tail),
                        (requester_crate, depth + 1),
                        active_stack,
                    ) {
                        push_unique(&mut results, res);
                    }
                }
            }
            if !results.is_empty() {
                return results;
            }
        }

        // 1. Direct items in `(crate_id, mod_id)`.
        let mut direct_type_ns = false;
        let mut direct_val_ns = false;
        let mut direct_macro_ns = false;
        if let Some(def_indices) = tree.mod_item_defs(mod_id, next_seg) {
            for &def_idx in def_indices {
                let Some(def) = defs.get(def_idx as usize) else {
                    continue;
                };
                let dkind = unpack_kind(def.kind_flags);
                // A Rust module-level free function can never declare a `self` receiver parameter;
                // skip any trait/impl method that landed directly under a module via macro expansion
                // so same-named imported free functions (`use read::read; read(self, buf)`) resolve.
                if dkind == DefKind::Fn && (def.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0 {
                    continue;
                }
                if !tail.is_empty()
                    && matches!(
                        dkind,
                        DefKind::Fn
                            | DefKind::Const
                            | DefKind::Static
                            | DefKind::Field
                            | DefKind::Impl
                            | DefKind::MacroRules
                            | DefKind::MacroDef
                            | DefKind::Variant
                    )
                {
                    continue;
                }
                if let Some(ov) = overlay {
                    let is_outline = (def.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                    if ov.shadows_shard_def(crate_id, def.file_id, dkind, is_outline, next_seg) {
                        continue;
                    }
                }
                if !same_crate && unpack_vis(def.kind_flags) != Visibility::Pub {
                    continue;
                }
                match dkind {
                    DefKind::Module
                    | DefKind::Struct
                    | DefKind::Enum
                    | DefKind::Union
                    | DefKind::Trait
                    | DefKind::TypeAlias => direct_type_ns = true,
                    DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant => {
                        direct_val_ns = true;
                    }
                    DefKind::MacroRules | DefKind::MacroDef => direct_macro_ns = true,
                    _ => {}
                }
                let t = Target::Def(GlobalDefId {
                    crate_id,
                    local_def: def_idx,
                });
                for res in self.walk_from_target(
                    t,
                    tail,
                    requester_crate,
                    depth + 1,
                    overlay,
                    active_stack,
                ) {
                    push_unique(&mut results, res);
                }
                if !tail.is_empty()
                    && !results.is_empty()
                    && def_indices.len() > 2
                    && dkind == DefKind::Module
                {
                    break;
                }
            }
        }

        // 2. Explicit `use` / `pub use` re-exports in `(crate_id, mod_id)`.
        if tail.is_empty() || !direct_type_ns {
            for imp in tree.mod_imports(mod_id) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id)) {
                    continue;
                }
                if imp.is_glob || imp.local_name() != Some(next_seg) {
                    continue;
                }
                if !same_crate && !imp.is_pub {
                    continue;
                }
                let imp_segs = imp.path_refs();
                for res in self.follow_import_segs(
                    ResolveScope {
                        crate_id,
                        mod_id,
                        inline_mod_path: &[],
                        enclosing_item: None,
                        overlay,
                    },
                    (&imp_segs, imp.is_global, imp.is_extern_crate),
                    tail,
                    (requester_crate, depth + 1),
                    active_stack,
                ) {
                    if tail.is_empty()
                        && self.target_conflicts_direct_ns(
                            res,
                            direct_type_ns,
                            direct_val_ns,
                            direct_macro_ns,
                            overlay,
                        )
                    {
                        continue;
                    }
                    push_unique(&mut results, res);
                }
            }
        }

        if !results.is_empty() {
            return results;
        }

        // 3. Glob `pub use ...::*;` (and private globs when same crate) in `(crate_id, mod_id)`.
        for imp in tree.mod_imports(mod_id) {
            if overlay.is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id)) {
                continue;
            }
            if !imp.is_glob {
                continue;
            }
            if !same_crate && !imp.is_pub {
                continue;
            }
            let imp_segs = imp.path_refs();
            for res in self.follow_glob_import_segs(
                ResolveScope {
                    crate_id,
                    mod_id,
                    inline_mod_path: &[],
                    enclosing_item: None,
                    overlay,
                },
                (&imp_segs, imp.is_global),
                (next_seg, tail),
                (requester_crate, depth + 1),
                active_stack,
            ) {
                push_unique(&mut results, res);
            }
            if !results.is_empty() {
                break;
            }
        }

        results
    }

    /// Return `true` iff an imported `target` occupies a Rust namespace already bound by an active
    /// direct item declaration in the same module (preventing leaked/duplicate E0255 imports).
    fn target_conflicts_direct_ns(
        &self,
        target: Target,
        direct_type_ns: bool,
        direct_val_ns: bool,
        direct_macro_ns: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        match target {
            Target::ModRoot(_) => direct_type_ns,
            Target::Def(gid) => match self.def_kind(gid, overlay) {
                Some(
                    DefKind::Module
                    | DefKind::Struct
                    | DefKind::Enum
                    | DefKind::Union
                    | DefKind::Trait
                    | DefKind::TypeAlias,
                ) => direct_type_ns,
                Some(DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant) => {
                    direct_val_ns
                }
                Some(DefKind::MacroRules | DefKind::MacroDef) => direct_macro_ns,
                _ => false,
            },
        }
    }

    fn step_def(
        &self,
        cur: GlobalDefId,
        seg: (&str, &[&str]),
        req: (u16, u8),
        overlay: Option<&DirtyOverlay>,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let (next_seg, tail) = seg;
        let (requester_crate, depth) = req;
        if active_stack.exhausted() || active_stack.depth_exceeded(depth) {
            return Vec::new();
        }
        // Extract unified metadata for overlay vs shard defs (only `DefKind::Module` differs).
        let (kind, def_name, sig_owned, alias_crate, alias_mod, alias_inline_path, variant_hits): (
            DefKind,
            String,
            Option<String>,
            u16,
            u32,
            Vec<String>,
            Vec<Target>,
        ) = if is_overlay_def(cur.local_def) {
            let Some(ov) = overlay else {
                return Vec::new();
            };
            let Some((of, odef)) = ov.get_def(cur) else {
                return Vec::new();
            };
            let same_crate = of.crate_id == requester_crate;
            if odef.kind == DefKind::Module {
                let mut sub_path = odef.inline_mod_path.clone();
                sub_path.push(odef.name.clone());
                let mut results = Vec::new();
                for child in of.find_item_in_mod(&sub_path, next_seg) {
                    if !self.is_overlay_cfg_active(of.crate_id, of.def_cfg_expr(child.idx)) {
                        continue;
                    }
                    if matches!(child.kind, DefKind::MacroRules | DefKind::MacroDef) {
                        if !same_crate && !self.is_overlay_def_exported_macro(of, child) {
                            continue;
                        }
                    } else if !same_crate && child.vis != Visibility::Pub {
                        continue;
                    }
                    for t in self.walk_from_target(
                        Target::Def(of.global_def_id(child.idx)),
                        tail,
                        requester_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
                for (imp_idx, imp) in of.imports_with_idx_in_mod(&sub_path) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx)
                        || imp.is_glob
                        || imp.local_name() != Some(next_seg)
                    {
                        continue;
                    }
                    if !same_crate && !imp.is_pub {
                        continue;
                    }
                    for t in self.follow_import(
                        ResolveScope {
                            crate_id: of.crate_id,
                            mod_id: of.owning_mod,
                            inline_mod_path: &sub_path,
                            enclosing_item: None,
                            overlay,
                        },
                        imp,
                        tail,
                        (requester_crate, depth + 1),
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
                if results.is_empty() {
                    for (imp_idx, imp) in of.imports_with_idx_in_mod(&sub_path) {
                        if !self.is_overlay_import_cfg_active(of, imp_idx) || !imp.is_glob {
                            continue;
                        }
                        if !same_crate && !imp.is_pub {
                            continue;
                        }
                        for t in self.follow_glob_import(
                            ResolveScope {
                                crate_id: of.crate_id,
                                mod_id: of.owning_mod,
                                inline_mod_path: &sub_path,
                                enclosing_item: None,
                                overlay,
                            },
                            imp,
                            (next_seg, tail),
                            (requester_crate, depth + 1),
                            active_stack,
                        ) {
                            push_unique(&mut results, t);
                        }
                    }
                }
                // Bridge out-of-line `mod foo;` (and inline mods that also host out-of-line
                // submodules in the indexed shard) from the dirty `OverlayFile` into the shard's
                // `CrateModTree` module so `use foo::*;`, `super::...`, and `crate::...::foo::...`
                // continue resolving cleanly while `mod.rs` / `lib.rs` is edited in `DirtyOverlay`!
                if (odef.is_outline_mod || results.is_empty())
                    && let Some(tree) = self.get_mod_tree(of.crate_id)
                    && let Some(shard) = self.cache.get_shard(of.crate_id)
                {
                    let view = shard.view();
                    let defs = view.defs();
                    let mut cur_mod = of.owning_mod;
                    let mut found_mod = true;
                    for seg in &sub_path {
                        let clean_seg = strip_raw_ident(seg);
                        let next_mod = tree.mod_item_defs(cur_mod, clean_seg).and_then(|idxs| {
                            idxs.iter().copied().find(|&idx| {
                                defs.get(idx as usize)
                                    .is_some_and(|d| unpack_kind(d.kind_flags) == DefKind::Module)
                            })
                        });
                        if let Some(nm) = next_mod {
                            cur_mod = nm;
                        } else {
                            found_mod = false;
                            break;
                        }
                    }
                    if found_mod {
                        for t in self.step_module(
                            (of.crate_id, cur_mod),
                            (next_seg, tail),
                            (requester_crate, depth + 1),
                            overlay,
                            active_stack,
                        ) {
                            push_unique(&mut results, t);
                        }
                    }
                }
                return results;
            }
            let mut variant_hits = Vec::new();
            if odef.kind == DefKind::Enum && tail.is_empty() {
                for c in of.children_of(odef.idx) {
                    if c.kind == DefKind::Variant
                        && strip_raw_ident(&c.name) == next_seg
                        && self.is_overlay_def_cfg_active(of, c)
                    {
                        push_unique(&mut variant_hits, Target::Def(of.global_def_id(c.idx)));
                    }
                }
            }
            let sig_owned = (odef.kind == DefKind::TypeAlias).then(|| odef.signature.clone());
            (
                odef.kind,
                odef.name.clone(),
                sig_owned,
                of.crate_id,
                of.owning_mod,
                odef.inline_mod_path.clone(),
                variant_hits,
            )
        } else {
            let Some(shard) = self.cache.get_shard(cur.crate_id) else {
                return Vec::new();
            };
            let view = shard.view();
            let defs = view.defs();
            let Some(def) = defs.get(cur.local_def as usize) else {
                return Vec::new();
            };
            let kind = unpack_kind(def.kind_flags);
            if kind == DefKind::Module {
                return self.step_module(
                    (cur.crate_id, cur.local_def),
                    (next_seg, tail),
                    (requester_crate, depth),
                    overlay,
                    active_stack,
                );
            }
            let mut variant_hits = Vec::new();
            let mut alias_mod = MOD_ROOT;
            let mut sig_owned = None;
            if kind == DefKind::TypeAlias {
                let Some(tree) = self.get_mod_tree(cur.crate_id) else {
                    return Vec::new();
                };
                alias_mod = tree.def_owning_mod(&view, cur.local_def);
                sig_owned = Some(view.def_sig(def).1.to_owned());
            } else if kind == DefKind::Enum
                && tail.is_empty()
                && let Some(tree) = self.get_mod_tree(cur.crate_id)
                && let Some(children) = tree.parent_children(cur.local_def)
            {
                for &cidx in children {
                    if let Some(cdef) = defs.get(cidx as usize)
                        && unpack_kind(cdef.kind_flags) == DefKind::Variant
                        && strip_raw_ident(view.def_name(cdef)) == next_seg
                    {
                        push_unique(
                            &mut variant_hits,
                            Target::Def(GlobalDefId {
                                crate_id: cur.crate_id,
                                local_def: cidx,
                            }),
                        );
                    }
                }
            }
            (
                kind,
                strip_raw_ident(view.def_name(def)).to_owned(),
                sig_owned,
                cur.crate_id,
                alias_mod,
                Vec::new(),
                variant_hits,
            )
        };

        match kind {
            DefKind::TypeAlias => {
                let Some(ref sig) = sig_owned else {
                    return Vec::new();
                };
                let Some(target_ty) = parse_type_alias_target(sig) else {
                    return Vec::new();
                };
                let segs: Vec<&str> = target_ty.path.iter().map(String::as_str).collect();
                let resolved = self.resolve_targets(
                    ResolveScope {
                        crate_id: alias_crate,
                        mod_id: alias_mod,
                        inline_mod_path: &alias_inline_path,
                        enclosing_item: None,
                        overlay,
                    },
                    (&segs, target_ty.is_global),
                    depth + 1,
                    active_stack,
                );
                let mut results = Vec::new();
                let mut next_path = Vec::with_capacity(1 + tail.len());
                next_path.push(next_seg);
                next_path.extend_from_slice(tail);
                for rt in resolved {
                    if rt == Target::Def(cur) {
                        continue;
                    }
                    for t in self.walk_from_target(
                        rt,
                        &next_path,
                        requester_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
                // Rust allows inherent impls directly on a type alias (`pub type AtomicBool =
                // Atomic<bool>; impl AtomicBool { pub const fn new(...) }`). If walking the
                // underlying target found nothing, probe inherent/trait assoc items on the alias!
                if results.is_empty() {
                    let caller_mod = active_stack.caller_mod;
                    let caller_inline = active_stack.caller_inline_path.clone();
                    let assoc = self.resolve_assoc_on_type_body(
                        ResolveScope {
                            crate_id: requester_crate,
                            mod_id: caller_mod,
                            inline_mod_path: &caller_inline,
                            enclosing_item: None,
                            overlay,
                        },
                        (Some(cur), &def_name),
                        (next_seg, false),
                        depth + 1,
                        active_stack,
                    );
                    if tail.is_empty() {
                        return assoc.into_iter().map(Target::Def).collect();
                    }
                    for aid in assoc {
                        for t in self.walk_from_target(
                            Target::Def(aid),
                            tail,
                            requester_crate,
                            depth + 1,
                            overlay,
                            active_stack,
                        ) {
                            push_unique(&mut results, t);
                        }
                    }
                }
                results
            }
            DefKind::Enum | DefKind::Struct | DefKind::Union => {
                if !variant_hits.is_empty() {
                    return variant_hits;
                }
                let caller_mod = active_stack.caller_mod;
                let caller_inline = active_stack.caller_inline_path.clone();
                let assoc = self.resolve_assoc_on_type_inner(
                    ResolveScope {
                        crate_id: requester_crate,
                        mod_id: caller_mod,
                        inline_mod_path: &caller_inline,
                        enclosing_item: None,
                        overlay,
                    },
                    (Some(cur), &def_name),
                    (next_seg, false),
                    depth + 1,
                    active_stack,
                );
                if tail.is_empty() {
                    return assoc.into_iter().map(Target::Def).collect();
                }
                let mut results = Vec::new();
                for aid in assoc {
                    for t in self.walk_from_target(
                        Target::Def(aid),
                        tail,
                        requester_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
                results
            }
            DefKind::Trait => {
                let mut results = Vec::new();
                for hit in self.find_trait_assoc_item_inner(
                    cur,
                    next_seg,
                    false,
                    depth + 1,
                    overlay,
                    active_stack,
                ) {
                    for t in self.walk_from_target(
                        Target::Def(hit),
                        tail,
                        requester_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
                results
            }
            _ => Vec::new(),
        }
    }

    fn follow_import(
        &self,
        scope: ResolveScope<'_>,
        imp: &ParsedImport,
        tail: &[&str],
        req: (u16, u8),
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let imp_segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
        self.follow_import_segs(
            scope,
            (&imp_segs, imp.is_global, imp.is_extern_crate),
            tail,
            req,
            active_stack,
        )
    }

    fn follow_import_segs(
        &self,
        scope: ResolveScope<'_>,
        imp: (&[&str], bool, bool),
        tail: &[&str],
        req: (u16, u8),
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let ResolveScope {
            crate_id: import_crate,
            overlay,
            ..
        } = scope;
        let (imp_segs, is_global, is_extern_crate) = imp;
        let (requester_crate, depth) = req;
        if active_stack.exhausted() || active_stack.depth_exceeded(depth) {
            return Vec::new();
        }
        if is_extern_crate {
            let Some(&ext_name) = imp_segs.first() else {
                return Vec::new();
            };
            let tc = if ext_name == "self" {
                import_crate
            } else if let Some(c) = self.world().resolve_extern_crate(import_crate, ext_name) {
                c
            } else {
                return Vec::new();
            };
            return self.walk_from_target(
                Target::ModRoot(tc),
                tail,
                requester_crate,
                depth + 1,
                overlay,
                active_stack,
            );
        }

        let resolved = self.resolve_targets(
            ResolveScope {
                enclosing_item: None,
                ..scope
            },
            (imp_segs, is_global),
            depth,
            active_stack,
        );
        let mut results = Vec::new();
        for rt in resolved {
            for t in
                self.walk_from_target(rt, tail, requester_crate, depth + 1, overlay, active_stack)
            {
                push_unique(&mut results, t);
            }
        }
        results
    }

    fn follow_glob_import(
        &self,
        scope: ResolveScope<'_>,
        imp: &ParsedImport,
        seg: (&str, &[&str]),
        req: (u16, u8),
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let imp_segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
        self.follow_glob_import_segs(scope, (&imp_segs, imp.is_global), seg, req, active_stack)
    }

    fn follow_glob_import_segs(
        &self,
        scope: ResolveScope<'_>,
        imp: (&[&str], bool),
        seg: (&str, &[&str]),
        req: (u16, u8),
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let ResolveScope {
            crate_id: import_crate,
            mod_id: import_mod,
            inline_mod_path,
            overlay,
            ..
        } = scope;
        let (imp_segs, is_global) = imp;
        let (next_seg, tail) = seg;
        let (requester_crate, depth) = req;
        if active_stack.glob_depth >= MAX_GLOB_DEPTH
            || active_stack.exhausted()
            || active_stack.depth_exceeded(depth)
        {
            return Vec::new();
        }
        active_stack.glob_depth += 1;
        let glob_targets = if imp_segs.is_empty() {
            vec![Target::ModRoot(import_crate)]
        } else {
            self.resolve_targets(
                ResolveScope {
                    enclosing_item: None,
                    ..scope
                },
                (imp_segs, is_global),
                depth + 1,
                active_stack,
            )
        };

        let mut results = Vec::new();

        for gt in glob_targets {
            // Avoid self-glob recursion `mod a { use self::*; }` without blocking `use super::*;`
            // inside an inline module of a `DirtyOverlay` file (where `inline_mod_path` is
            // non-empty and `super` legitimately resolves to `import_mod` / `MOD_ROOT`).
            if inline_mod_path.is_empty()
                && (gt
                    == Target::Def(GlobalDefId {
                        crate_id: import_crate,
                        local_def: import_mod,
                    })
                    || (import_mod == MOD_ROOT && gt == Target::ModRoot(import_crate)))
            {
                continue;
            }
            // In Rust, `use Path::*;` ONLY imports items from a module OR variants from an enum
            // (never struct/union/trait associated items!). When an external crate traverses a
            // `pub use stage::*;` re-export, enforce external visibility inside the glob target
            // so private `use` bindings inside `stage` NEVER leak across crates!
            let step_req = if requester_crate != import_crate {
                requester_crate
            } else {
                import_crate
            };
            let stepped: Vec<Target> = match gt {
                Target::ModRoot(tc) => self.step_module(
                    (tc, MOD_ROOT),
                    (strip_raw_ident(next_seg), tail),
                    (step_req, depth + 1),
                    overlay,
                    active_stack,
                ),
                Target::Def(did) => {
                    let concrete =
                        self.unwrap_type_alias_inner(did, depth + 1, overlay, active_stack);
                    match self.def_info(concrete, overlay).map(|i| i.kind) {
                        Some(DefKind::Module) => self.step_def(
                            concrete,
                            (strip_raw_ident(next_seg), tail),
                            (step_req, depth + 1),
                            overlay,
                            active_stack,
                        ),
                        Some(DefKind::Enum) => {
                            let clean_next = strip_raw_ident(next_seg);
                            let mut var_hits = Vec::new();
                            for child in self.def_children(concrete, overlay) {
                                if let Some(ci) = self.def_info(child, overlay)
                                    && ci.kind == DefKind::Variant
                                    && strip_raw_ident(&ci.name) == clean_next
                                {
                                    for t in self.walk_from_target(
                                        Target::Def(child),
                                        tail,
                                        import_crate,
                                        depth + 1,
                                        overlay,
                                        active_stack,
                                    ) {
                                        push_unique(&mut var_hits, t);
                                    }
                                }
                            }
                            var_hits
                        }
                        _ => Vec::new(),
                    }
                }
            };
            for t in stepped {
                if requester_crate != import_crate
                    && let Target::Def(did) = t
                    && !self.is_def_public(did, overlay)
                {
                    continue;
                }
                push_unique(&mut results, t);
            }
        }
        active_stack.glob_depth -= 1;
        results
    }

    fn is_def_public(&self, id: GlobalDefId, overlay: Option<&DirtyOverlay>) -> bool {
        if is_overlay_def(id.local_def) {
            return overlay
                .and_then(|ov| ov.get_def(id))
                .is_none_or(|(_, d)| d.kind == DefKind::Variant || d.vis == Visibility::Pub);
        }
        let Some(shard) = self.cache.get_shard(id.crate_id) else {
            return true;
        };
        let view = shard.view();
        let Some(def) = view.defs().get(id.local_def as usize) else {
            return false;
        };
        let kind = unpack_kind(def.kind_flags);
        if kind == DefKind::Variant {
            return true;
        }
        unpack_vis(def.kind_flags) == Visibility::Pub
    }

    /// Resolve edition-aware standard Rust prelude items in `std`, `core`, or `alloc`.
    fn resolve_std_prelude(
        &self,
        from_crate: u16,
        seg0: &str,
        rest: &[&str],
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        active_stack: &mut ResolveState,
    ) -> Vec<Target> {
        let edition = self.crate_edition(from_crate);
        let Some(candidates) = std_prelude_paths_for_edition(seg0, edition) else {
            return Vec::new();
        };
        let world = self.world();

        // Fast zero-`CrateModTree` FST lookup for canonical prelude items in `core`/`alloc`/`std`!
        // Avoids constructing `core`/`alloc`/`std` `CrateModTree`s and expanding stdlib glob trees.
        let mut results = Vec::new();
        if let Some(expected_kind) = std_prelude_expected_kind(seg0) {
            for &(crate_name, rel_path) in candidates {
                let Some(tc) = self
                    .sysroot_crate_id(crate_name)
                    .or_else(|| world.resolve_extern_crate(from_crate, crate_name))
                else {
                    continue;
                };
                let mod_hint = rel_path.first().copied().unwrap_or("");
                if let Some(gid) =
                    self.lookup_sysroot_symbol_fast(tc, seg0, expected_kind, mod_hint)
                {
                    for t in self.walk_from_target(
                        Target::Def(gid),
                        rest,
                        from_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                    if !results.is_empty() {
                        return results;
                    }
                }
            }
        }

        for &(crate_name, rel_path) in candidates {
            let Some(tc) = self
                .sysroot_crate_id(crate_name)
                .or_else(|| world.resolve_extern_crate(from_crate, crate_name))
            else {
                continue;
            };
            let mut full: Vec<&str> = Vec::with_capacity(rel_path.len() + rest.len());
            full.extend_from_slice(rel_path);
            full.extend_from_slice(rest);

            for t in self.walk_from_target(
                Target::ModRoot(tc),
                &full,
                from_crate,
                depth + 1,
                overlay,
                active_stack,
            ) {
                push_unique(&mut results, t);
            }
            if !results.is_empty() {
                return results;
            }
        }

        for crate_name in ["core", "alloc", "std"] {
            let Some(tc) = self
                .sysroot_crate_id(crate_name)
                .or_else(|| world.resolve_extern_crate(from_crate, crate_name))
            else {
                continue;
            };
            for (cid, local_def, _kind) in world.lookup_exact_symbol(seg0) {
                if cid != tc {
                    continue;
                }
                if let Some(shard) = self.cache.get_shard(cid)
                    && let Some(def) = shard.view().defs().get(local_def as usize)
                {
                    let (cfg_id, _) = shard.view().def_sig(def);
                    if !world.is_cfg_active(cid, cfg_id) {
                        continue;
                    }
                    let start = Target::Def(GlobalDefId {
                        crate_id: cid,
                        local_def,
                    });
                    for t in self.walk_from_target(
                        start,
                        rest,
                        from_crate,
                        depth + 1,
                        overlay,
                        active_stack,
                    ) {
                        push_unique(&mut results, t);
                    }
                }
            }
            if !results.is_empty() {
                return results;
            }
        }

        results
    }

    /// Collect names visibly declared or imported in `(crate_id, mod_id, inline_mod_path)` for trait-in-scope ranking.
    pub(crate) fn collect_in_scope_names(
        &self,
        crate_id: u16,
        mod_id: u32,
        inline_mod_path: &[String],
        overlay: Option<&DirtyOverlay>,
    ) -> FxHashSet<String> {
        let mut names = FxHashSet::default();
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(crate_id, mod_id) {
                for d in &of.defs {
                    if d.inline_mod_path.as_slice() == inline_mod_path && !d.name.is_empty() {
                        names.insert(d.name.clone());
                    }
                }
                for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_mod_path) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) {
                        continue;
                    }
                    if let Some(local) = imp.local_name() {
                        names.insert(local.to_owned());
                    } else if imp.alias == "_"
                        && let Some(last) = imp.path.last()
                    {
                        names.insert(last.clone());
                    }
                }
            }
        }
        let Some(tree) = self.get_mod_tree(crate_id) else {
            return names;
        };
        for (k, _) in tree.mod_items_iter(mod_id) {
            names.insert(k.to_owned());
        }
        for imp in tree.mod_imports(mod_id) {
            if let Some(local) = imp.local_name() {
                names.insert(local.to_owned());
            } else if imp.alias == "_"
                && let Some(last) = imp.path_last()
            {
                names.insert(last.to_owned());
            }
        }
        names
    }
}
