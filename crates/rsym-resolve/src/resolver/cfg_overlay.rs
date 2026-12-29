//! Overlay/shard `#[cfg]` activity checks, exported macro lookup, and FST fallback.

use rsym_store::{DefKind, FILE_FLAG_UNATTACHED, Visibility, unpack_kind};

use super::*;
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, OverlayDef, OverlayFile, OverlayImpl};
use crate::sig::strip_raw_ident;
use crate::types::GlobalDefId;

impl Resolver {
    /// Evaluate an `OverlayDef` `#[cfg(...)]` or `#[cfg_attr(COND, ...)]` condition in `crate_id`.
    pub(crate) fn is_overlay_cfg_active(&self, crate_id: u16, expr: &str) -> bool {
        self.is_overlay_cfg_active_with_fallback(crate_id, expr, None)
    }

    pub(crate) fn is_overlay_cfg_active_with_fallback(
        &self,
        crate_id: u16,
        expr: &str,
        fallback_cfg: Option<&rsym_cfg::CfgOptions>,
    ) -> bool {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return true;
        }
        if let Some(c) = rsym_cfg::eval_cfg_str_const(trimmed) {
            return c;
        }
        if let Some(active) = self.eval_world_cfg(crate_id, trimmed) {
            return active;
        }
        if let Some(shard) = self.cache.get_shard(crate_id) {
            let view = shard.view();
            for cid in 1..view.cfgs().len() {
                let cid16 = cid as u16;
                let shard_expr = view.cfg_expr(cid16);
                if shard_expr == trimmed || rsym_cfg::cfg_strs_equivalent(shard_expr, trimmed) {
                    return self.world().is_cfg_active(crate_id, cid16);
                }
            }
        }
        match fallback_cfg {
            Some(cfg) => cfg.eval_str(trimmed),
            None => rsym_cfg::CfgOptions::host_fallback().eval_str(trimmed),
        }
    }

    /// Walk the shard/overlay parent-module chain (`mod ext;` -> `lib.rs`) for `(crate_id, start_file_id)`
    /// without building a full `CrateModTree`. Reuses shard `parent_mod_def` links and checks any
    /// unsaved parent buffers in `overlay` so inherited `#[cfg(...)]` attributes on parent `mod foo;`
    /// declarations filter submodule items and impls accurately.
    fn is_file_parent_mod_chain_active(
        &self,
        crate_id: u16,
        start_file_id: u16,
        overlay: Option<&DirtyOverlay>,
        fallback_cfg: Option<&rsym_cfg::CfgOptions>,
    ) -> bool {
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return true;
        };
        let view = shard.view();
        let files = view.files();
        let defs = view.defs();
        let mut cur_file_id = start_file_id;
        for _ in 0..32 {
            let Some(fentry) = files.get(cur_file_id as usize) else {
                return true;
            };
            if (fentry.file_flags & FILE_FLAG_UNATTACHED) != 0 {
                return false;
            }
            let parent_mod = fentry.parent_mod_def;
            if parent_mod == u32::MAX {
                return true;
            }
            let Some(pmod_def) = defs.get(parent_mod as usize) else {
                return true;
            };
            let p_file_id = pmod_def.file_id;
            if let Some(ov) = overlay
                && let Some(parent_of) = ov.get(crate_id, p_file_id)
            {
                if !parent_of.file_cfg_expr.is_empty()
                    && !self.is_overlay_cfg_active_with_fallback(
                        crate_id,
                        &parent_of.file_cfg_expr,
                        fallback_cfg,
                    )
                {
                    return false;
                }
                let mod_name = strip_raw_ident(view.def_name(pmod_def));
                let mut expected_inline: Vec<String> = Vec::new();
                if pmod_def.parent_def != u32::MAX {
                    let mut anc = pmod_def.parent_def;
                    for _ in 0..16 {
                        if anc == u32::MAX {
                            break;
                        }
                        let Some(ad) = defs.get(anc as usize) else {
                            break;
                        };
                        if ad.file_id != p_file_id {
                            break;
                        }
                        if unpack_kind(ad.kind_flags) == DefKind::Module {
                            expected_inline.push(strip_raw_ident(view.def_name(ad)).to_owned());
                        }
                        anc = ad.parent_def;
                    }
                    expected_inline.reverse();
                }
                let mut found_any = false;
                let mut any_active = false;
                for od in &parent_of.defs {
                    if od.kind == DefKind::Module
                        && od.is_outline_mod
                        && strip_raw_ident(&od.name) == mod_name
                        && od.inline_mod_path == expected_inline
                    {
                        found_any = true;
                        let mut chain_ok = true;
                        let mut cur_idx = Some(od.idx);
                        for _ in 0..16 {
                            let Some(idx) = cur_idx else { break };
                            let Some(d) = parent_of.defs.get(idx as usize) else {
                                break;
                            };
                            let d_cfg = parent_of.def_cfg_expr(d.idx);
                            if !d_cfg.is_empty()
                                && !self.is_overlay_cfg_active_with_fallback(
                                    crate_id,
                                    d_cfg,
                                    fallback_cfg,
                                )
                            {
                                chain_ok = false;
                                break;
                            }
                            cur_idx = d.parent_overlay;
                        }
                        if chain_ok {
                            any_active = true;
                            break;
                        }
                    }
                }
                if !found_any || !any_active {
                    return false;
                }
                cur_file_id = p_file_id;
                continue;
            }
            if let Some(ov) = overlay
                && ov.is_file_dirty(crate_id, p_file_id)
            {
                let mod_name = strip_raw_ident(view.def_name(pmod_def));
                if ov.shadows_shard_def(crate_id, p_file_id, DefKind::Module, true, mod_name) {
                    return false;
                }
            }
            // Clean parent file on disk: verify its file `#![cfg(...)]` and `pmod_def` + inline
            // parent chain directly on `shard.view()`, then keep walking up in case a grandparent
            // file is dirty in `overlay`.
            if let Some(pf) = files.get(p_file_id as usize) {
                let p_file_cfg_id = ((pf.file_flags >> 16) & 0xFFFF) as u16;
                if !self.world().is_cfg_active(crate_id, p_file_cfg_id) {
                    return false;
                }
            }
            let mut anc_idx = parent_mod;
            for _ in 0..16 {
                let Some(ad) = defs.get(anc_idx as usize) else {
                    break;
                };
                let (cfg_id, _) = view.def_sig(ad);
                if !self.world().is_cfg_active(crate_id, cfg_id) {
                    return false;
                }
                if ad.parent_def == u32::MAX {
                    break;
                }
                let Some(pad) = defs.get(ad.parent_def as usize) else {
                    break;
                };
                if pad.file_id != p_file_id {
                    break;
                }
                anc_idx = ad.parent_def;
            }
            cur_file_id = p_file_id;
        }
        true
    }

    /// Check whether an unsaved `OverlayFile` is active under both its own `#![cfg(...)]` and its
    /// owning parent-module `#[cfg(...)]` chain (O(1) for crate-root files).
    pub(crate) fn is_overlay_file_active(
        &self,
        of: &OverlayFile,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        self.is_overlay_file_active_with_fallback(of, overlay, None)
    }

    pub(crate) fn is_overlay_file_active_with_fallback(
        &self,
        of: &OverlayFile,
        overlay: Option<&DirtyOverlay>,
        fallback_cfg: Option<&rsym_cfg::CfgOptions>,
    ) -> bool {
        if !self.is_overlay_cfg_active_with_fallback(of.crate_id, &of.file_cfg_expr, fallback_cfg) {
            return false;
        }
        if of.file_id == 0 {
            return true;
        }
        self.is_file_parent_mod_chain_active(of.crate_id, of.file_id, overlay, fallback_cfg)
    }

    /// Check whether a clean indexed shard file remains active when `overlay` contains dirty
    /// parent module buffers in `crate_id` (O(1) no-op when `overlay` has no dirty files in `crate_id`).
    pub(crate) fn is_shard_file_active_with_overlay(
        &self,
        crate_id: u16,
        file_id: u16,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(ov) = overlay else {
            return true;
        };
        if !ov.all_files().any(|of| of.crate_id == crate_id) {
            return true;
        }
        self.is_file_parent_mod_chain_active(crate_id, file_id, overlay, None)
    }

    /// Evaluate whether `d` in an unsaved `OverlayFile` is cfg-active, including `#![cfg(...)]`
    /// on the file and any enclosing `#[cfg(...)]` `mod`/`impl`/`struct`/`enum`/`trait` parents.
    pub(crate) fn is_overlay_def_cfg_active(&self, of: &OverlayFile, d: &OverlayDef) -> bool {
        if !self.is_overlay_cfg_active(of.crate_id, &of.file_cfg_expr) {
            return false;
        }
        if !self.is_overlay_cfg_active(of.crate_id, of.def_cfg_expr(d.idx)) {
            return false;
        }
        let mut parent = d.parent_overlay;
        while let Some(pidx) = parent {
            let Some(pdef) = of.defs.get(pidx as usize) else {
                break;
            };
            if !self.is_overlay_cfg_active(of.crate_id, of.def_cfg_expr(pdef.idx)) {
                return false;
            }
            parent = pdef.parent_overlay;
        }
        true
    }

    /// Evaluate whether an `OverlayImpl` (explicit `impl` or `#[derive]` on a type) is cfg-active.
    pub(crate) fn is_overlay_impl_cfg_active(&self, of: &OverlayFile, imp: &OverlayImpl) -> bool {
        if !self.is_overlay_cfg_active(of.crate_id, &of.file_cfg_expr) {
            return false;
        }
        if let Some(idef) = of.defs.get(imp.overlay_def_idx as usize) {
            return self.is_overlay_def_cfg_active(of, idef);
        }
        true
    }

    /// Evaluate whether `of.imports[imp_idx]` is cfg-active (respecting both `#![cfg(...)]` on
    /// the file and any `#[cfg(...)]` directly attached to the `use`/`extern crate` statement).
    pub(crate) fn is_overlay_import_cfg_active(&self, of: &OverlayFile, imp_idx: usize) -> bool {
        if !self.is_overlay_cfg_active(of.crate_id, &of.file_cfg_expr) {
            return false;
        }
        if let Some(expr) = of.import_cfg(imp_idx) {
            return self.is_overlay_cfg_active(of.crate_id, expr);
        }
        true
    }

    /// Return `true` iff `#![no_implicit_prelude]` applies in `(crate_id, mod_id, inline_path)`.
    pub(crate) fn is_no_implicit_prelude(
        &self,
        crate_id: u16,
        mod_id: u32,
        inline_path: &[String],
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(ov) = overlay else {
            return false;
        };
        if ov
            .files_in_mod(crate_id, mod_id)
            .iter()
            .any(|of| of.is_no_implicit_prelude(inline_path))
        {
            return true;
        }
        if mod_id != MOD_ROOT
            && ov
                .files_in_mod(crate_id, MOD_ROOT)
                .iter()
                .any(|of| of.file_no_implicit_prelude)
        {
            return true;
        }
        false
    }

    pub(crate) fn is_overlay_def_exported_macro(
        &self,
        of: &OverlayFile,
        d: &crate::overlay::OverlayDef,
    ) -> bool {
        matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef)
            && d.vis == Visibility::Pub
            && self.is_overlay_cfg_active(of.crate_id, of.def_cfg_expr(d.idx))
            && self.is_overlay_cfg_active(of.crate_id, of.def_macro_export_cfg(d.idx))
    }

    /// Resolve ONLY genuinely exported macros (`#[macro_export] macro_rules!`, `pub macro`, and
    /// unrestricted `pub use` / `pub use *` macro re-export chains) at `ext_cid`'s crate root.
    /// Used by `#[macro_use] extern crate dep;` and sysroot prelude macro lookup so private `use`
    /// and `pub(crate) use` imports inside `ext_cid` can NEVER leak across crates!
    pub fn resolve_extern_crate_exported_macro(
        &self,
        requester_crate: u16,
        ext_cid: u16,
        name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let clean = strip_raw_ident(name);
        if clean.is_empty() {
            return Vec::new();
        }
        // Always enforce external visibility (`same_crate == false`) even if queried for self.
        let eff_requester = if requester_crate == ext_cid {
            u16::MAX
        } else {
            requester_crate
        };
        let mut active_stack = ResolveState::default();
        let targets = self.step_module(
            (ext_cid, MOD_ROOT),
            (clean, &[]),
            (eff_requester, 0),
            overlay,
            &mut active_stack,
        );
        let mut out: Vec<GlobalDefId> = Vec::new();
        for t in targets {
            if let Target::Def(gid) = t
                && let Some(info) = self.def_info(gid, overlay)
                && matches!(info.kind, DefKind::MacroRules | DefKind::MacroDef)
            {
                push_unique(&mut out, gid);
            }
        }
        out
    }

    /// Fallback FST lookup used ONLY when semantic path/type resolution produces no results.
    /// Strictly prefers: same crate -> workspace crates -> external deps -> sysroot,
    /// merging live `DirtyOverlay` definitions alongside unshadowed shard defs before truncation.
    pub fn fallback_fst_lookup(
        &self,
        from_crate: u16,
        ident: &str,
        kind_hint: FstKindHint,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let clean = strip_raw_ident(ident);
        if clean.is_empty() {
            return Vec::new();
        }
        let world = self.world();
        let crates = world.crates();

        let classify_kind_penalty = |kind: DefKind| -> u8 {
            match kind_hint {
                FstKindHint::Any => 0,
                FstKindHint::Method => {
                    if kind == DefKind::Fn {
                        0
                    } else {
                        2
                    }
                }
                FstKindHint::Field => {
                    if kind == DefKind::Field {
                        0
                    } else {
                        2
                    }
                }
                FstKindHint::Type => {
                    if kind.is_type_ns() {
                        0
                    } else {
                        2
                    }
                }
                FstKindHint::Macro => {
                    if matches!(kind, DefKind::MacroRules | DefKind::MacroDef) {
                        0
                    } else {
                        2
                    }
                }
            }
        };
        let classify_tier = |crate_id: u16| -> Option<u8> {
            let c = crates.get(crate_id as usize)?;
            Some(if crate_id == from_crate {
                0
            } else if c.is_workspace != 0 && world.crate_reaches(crate_id, from_crate) {
                1
            } else if c.shard_kind == SHARD_KIND_EXTERNAL
                && world.crate_reaches(crate_id, from_crate)
            {
                2
            } else if c.shard_kind == rsym_store::SHARD_KIND_SYSROOT {
                3
            } else if c.is_workspace != 0 {
                4
            } else {
                5
            })
        };

        // Pre-filter strict kind hints and rank by crate reachability BEFORE opening any shard
        // so global FST fallbacks never mmap dozens of unrelated external crates!
        // Tuple: (tier, kind_penalty, is_shard, crate_id, local_def, kind)
        let raw = world.lookup_exact_symbol(clean);
        let mut pre_scored: Vec<(u8, u8, u8, u16, u32, DefKind)> =
            Vec::with_capacity(raw.len() + 4);

        // 1. Merge live `DirtyOverlay` definitions so unsaved edits never drop valid defs from fallback.
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                let Some(tier) = classify_tier(of.crate_id) else {
                    continue;
                };
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for d in &of.defs {
                    if strip_raw_ident(&d.name) != clean || !self.is_overlay_def_cfg_active(of, d) {
                        continue;
                    }
                    let kind_penalty = classify_kind_penalty(d.kind);
                    if matches!(
                        kind_hint,
                        FstKindHint::Method | FstKindHint::Field | FstKindHint::Macro
                    ) && kind_penalty >= 2
                    {
                        continue;
                    }
                    if kind_hint == FstKindHint::Method && !d.has_self_param {
                        continue;
                    }
                    let gid = of.global_def_id(d.idx);
                    pre_scored.push((tier, kind_penalty, 0, gid.crate_id, gid.local_def, d.kind));
                }
            }
        }

        // 2. Indexed `world.ridx` shard candidates.
        for (crate_id, local_def, kind) in raw {
            let kind_penalty = classify_kind_penalty(kind);
            if matches!(
                kind_hint,
                FstKindHint::Method | FstKindHint::Field | FstKindHint::Macro
            ) && kind_penalty >= 2
            {
                continue;
            }
            let Some(tier) = classify_tier(crate_id) else {
                continue;
            };
            pre_scored.push((tier, kind_penalty, 1, crate_id, local_def, kind));
        }

        if pre_scored.is_empty() {
            return Vec::new();
        }

        rsym_store::sort_unstable_by_cmp(&mut pre_scored, |a, b| {
            (a.0, a.1, a.2, a.3, a.4).cmp(&(b.0, b.1, b.2, b.3, b.4))
        });

        let mut out: Vec<GlobalDefId> = Vec::new();
        let mut best_tier_seen: Option<u8> = None;
        for (tier, _, is_shard, crate_id, local_def, kind) in pre_scored {
            if out.len() >= 16 {
                break;
            }
            // Avoid opening unreachable external shards (tier 5) once reachable hits already exist.
            if tier >= 5 && best_tier_seen.is_some_and(|bt| bt <= 3) {
                break;
            }
            if is_shard == 0 {
                best_tier_seen = Some(best_tier_seen.map_or(tier, |bt| bt.min(tier)));
                push_unique(
                    &mut out,
                    GlobalDefId {
                        crate_id,
                        local_def,
                    },
                );
                continue;
            }
            let Some(shard) = self.cache.get_shard(crate_id) else {
                continue;
            };
            let view = shard.view();
            let Some(def) = view.defs().get(local_def as usize) else {
                continue;
            };
            if kind_hint == FstKindHint::Method && (def.kind_flags & DEF_FLAG_HAS_SELF_PARAM) == 0 {
                continue;
            }
            let (cfg_id, _) = view.def_sig(def);
            if !world.is_cfg_active(crate_id, cfg_id) {
                continue;
            }
            if let Some(ov) = overlay {
                let is_outline = (def.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                if ov.shadows_shard_def(crate_id, def.file_id, kind, is_outline, clean) {
                    continue;
                }
            }
            best_tier_seen = Some(best_tier_seen.map_or(tier, |bt| bt.min(tier)));
            push_unique(
                &mut out,
                GlobalDefId {
                    crate_id,
                    local_def,
                },
            );
        }
        out
    }

    // ------------------------------------------------------------------------
    // Core Recursive Path Resolution Engine
    // ------------------------------------------------------------------------
}
