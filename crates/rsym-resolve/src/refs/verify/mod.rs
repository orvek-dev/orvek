//! Semantic Stage 2 candidate verification (receiver type, UFCS, qualifiers, associated paths, aliases).

mod paths;

use std::fs;
use std::sync::Arc;

use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::{DefKind, FILE_FLAG_INCLUDED, Visibility, hash64_str};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::{EphemeralLineCache, NavEngine};
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, OverlayFile, is_overlay_def};
use crate::sig::{
    TypeExpr, parse_field_type, parse_fn_sig, parse_full_impl, parse_impl_header,
    parse_type_alias_params_and_target, parse_type_alias_target, parse_type_expr, strip_raw_ident,
};
use crate::tier2;
use crate::types::GlobalDefId;

use super::ReceiverVerify;
use super::scan::{
    DotChainSeg, QualifierBefore, RefMeta, dot_receiver_is_self,
    extract_assoc_binding_trait_before, extract_dot_receiver_chain,
    extract_head_path_from_type_str, extract_macro_record_path_before,
    extract_param_trait_bound_paths_from_sig, extract_param_trait_bounds_from_sig,
    find_enclosing_fn_header_in_src, find_enclosing_impl_or_trait_header_in_src,
    find_local_binding_decl_in_body, is_rust_primitive_type, macro_tt_is_non_evaluating,
    prev_non_trivia_ends_with, private_ws_file_visible, src_explicitly_imports_from_std,
};

pub(super) type InScopeTraitsCache =
    FxHashMap<(u16, u32, Vec<String>), Option<tier2::InScopeTraitsList>>;

#[derive(Clone, Copy)]
pub(in crate::refs) struct VerifySite<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub src: &'a str,
    pub byte_off: u32,
    pub overlay: Option<&'a DirtyOverlay>,
}

#[derive(Clone, Copy)]
pub(in crate::refs) struct VerifyScope<'a> {
    pub crate_id: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub overlay: Option<&'a DirtyOverlay>,
}

#[derive(Clone, Copy)]
pub(in crate::refs) struct VerifyTarget<'a> {
    pub meta: &'a RefMeta,
    pub target_id: GlobalDefId,
}

#[derive(Clone, Copy)]
pub(in crate::refs) struct MacroTtVerifyReq<'s, 'o> {
    pub crate_id: u16,
    pub file_id: u16,
    pub slice_src: &'s str,
    pub rel_byte_off: usize,
    pub full_src: Option<&'s str>,
    pub abs_byte_off: u32,
    pub fn_body_start: Option<u32>,
    pub ctx: &'s str,
    pub meta: &'s RefMeta,
    pub target_id: Option<GlobalDefId>,
    pub overlay: Option<&'o DirtyOverlay>,
}

#[derive(Clone, Copy)]
pub(in crate::refs) struct FastDotMemberReq<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub body_str: &'a str,
    pub body_start: u32,
    pub m_byte_off: u32,
    pub file_src: Option<&'a str>,
    pub target_owner: GlobalDefId,
    pub can_fast_accept: bool,
    pub overlay: Option<&'a DirtyOverlay>,
}

impl NavEngine {
    /// Verify a Stage 2 `method_call` or `field` candidate against Tier 2 receiver inference!
    /// Explicitly distinguishes `Matched`, `Mismatched`, and `Unresolved` so reverse refs NEVER
    /// attach unresolved (`pending.measure()`) or ambiguous (E0034) sites as confirmed hits.
    pub(super) fn verify_stage2_hit_receiver(
        &self,
        t2: &tier2::FnInferResult,
        byte_off: u32,
        ctx: &str,
        meta: &RefMeta,
        target_id: Option<GlobalDefId>,
        overlay: Option<&DirtyOverlay>,
    ) -> ReceiverVerify {
        if t2.uncertain_norm_offsets.contains(&byte_off) {
            return ReceiverVerify::Unresolved;
        }
        if ctx == "method_call" {
            let Some((recv_ty, hit_opt)) = t2.method_calls.get(&byte_off) else {
                return ReceiverVerify::Unresolved;
            };
            if let Some(hit) = hit_opt
                && let Some(tid) = target_id
            {
                if hit.ambiguous_defs.len() >= 2 || !hit.certainty.is_strict() {
                    return ReceiverVerify::Unresolved;
                }
                if self.def_matches_target(hit.method_def, tid, overlay) {
                    return ReceiverVerify::Matched;
                }
                // Trait method match:
                // - If target is `trait T { fn m }`, match BOTH `T::m` (dyn/generic) AND any `impl T for X { fn m }`.
                // - If target is concrete `impl T for Cat { fn m }`, ONLY match calls proved to
                //   dispatch to `Cat::m` — NEVER claim unresolved `dyn T` / generic `T::m` calls!
                if meta.is_trait_method && meta.target_is_trait_decl {
                    if let Some(t_tr) = meta.target_trait_def
                        && hit
                            .trait_def
                            .is_some_and(|ht| self.def_matches_target(ht, t_tr, overlay))
                    {
                        return ReceiverVerify::Matched;
                    }
                    if let Some(mapped) = self
                        .resolver
                        .resolve_trait_item_for_impl_item(hit.method_def, overlay)
                        && self.def_matches_target(mapped, tid, overlay)
                    {
                        return ReceiverVerify::Matched;
                    }
                }
                // Resolved cleanly to a DIFFERENT method (e.g. `OtherType::len` != `MyType::len`)!
                return ReceiverVerify::Mismatched;
            }
            return self.verify_unprobed_receiver(recv_ty, true, meta, target_id, overlay);
        }

        if ctx == "field" {
            let Some((recv_ty, field_def_opt)) = t2.field_accesses.get(&byte_off) else {
                return ReceiverVerify::Unresolved;
            };
            if let (Some(fdef), Some(tid)) = (field_def_opt, target_id) {
                if self.def_matches_target(*fdef, tid, overlay) {
                    return ReceiverVerify::Matched;
                }
                return ReceiverVerify::Mismatched;
            }
            return self.verify_unprobed_receiver(recv_ty, false, meta, target_id, overlay);
        }

        ReceiverVerify::Matched
    }

    /// Fallback semantic verification when a receiver's concrete type was inferred but no direct
    /// method/field `GlobalDefId` probe hit was recorded: distinguishes known different types
    /// (`Mismatched`), unresolved generics/projections (`Unresolved`), and origin-verified matches.
    fn verify_unprobed_receiver(
        &self,
        recv_ty: &TypeExpr,
        is_method: bool,
        meta: &RefMeta,
        target_id: Option<GlobalDefId>,
        overlay: Option<&DirtyOverlay>,
    ) -> ReceiverVerify {
        let peeled = recv_ty.peel_smart_ptr();
        let rhead_opt = peeled.head_name();
        let is_unnormalized_assoc = !peeled.is_global
            && peeled.path.len() >= 2
            && peeled.path[0]
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_uppercase);
        if rhead_opt.is_none_or(|h| h.is_empty() || h == "_") || is_unnormalized_assoc {
            return ReceiverVerify::Unresolved;
        }
        let rhead = rhead_opt.unwrap();
        let is_single_upper_generic =
            rhead.len() == 1 && rhead.chars().all(|c| c.is_ascii_uppercase());
        if rhead == "Self" || is_single_upper_generic || (!is_method && meta.qual.is_empty()) {
            return ReceiverVerify::Unresolved;
        }
        if (is_method && meta.is_inherent_assoc && rhead != meta.qual)
            || (!is_method && rhead != meta.qual)
        {
            return ReceiverVerify::Mismatched;
        }
        let check_origin = !is_method
            || ((meta.is_inherent_assoc || (meta.is_trait_method && !meta.target_is_trait_decl))
                && !meta.qual.is_empty()
                && rhead == meta.qual);
        if !check_origin {
            return ReceiverVerify::Unresolved;
        }
        match self.verify_receiver_origin_against_target(peeled, meta, target_id, overlay) {
            ReceiverVerify::Mismatched => ReceiverVerify::Mismatched,
            ReceiverVerify::Matched => ReceiverVerify::Matched,
            ReceiverVerify::Unresolved => {
                if target_id.is_some() {
                    ReceiverVerify::Unresolved
                } else {
                    ReceiverVerify::Matched
                }
            }
        }
    }

    /// Check whether a concrete receiver `TypeExpr` resolves to the target owner type
    /// (`Matched`), resolves to a different concrete type (`Mismatched`, e.g. `b::State` vs
    /// `a::State`), or lacks positive origin provenance (`Unresolved`, e.g. local `struct State`
    /// or multi-letter generic param `State`).
    fn verify_receiver_origin_against_target(
        &self,
        peeled: &TypeExpr,
        meta: &RefMeta,
        target_id: Option<GlobalDefId>,
        overlay: Option<&DirtyOverlay>,
    ) -> ReceiverVerify {
        let Some((rcid, rmod)) = peeled.origin else {
            return ReceiverVerify::Unresolved;
        };
        let target_owner = meta
            .target_self_type_def
            .or(meta.target_parent_def)
            .or_else(|| {
                target_id
                    .and_then(|tid| self.resolver.def_info(tid, overlay))
                    .and_then(|ti| ti.parent_def)
            });
        let Some(owner_gid) = target_owner else {
            return ReceiverVerify::Unresolved;
        };
        let owner_unwrapped = self
            .resolver
            .unwrap_type_alias_with_overlay(owner_gid, 0, overlay);
        let resolved =
            self.resolver
                .resolve_type_expr_with_overlay(rcid, rmod, &[], None, peeled, 0, overlay);
        if resolved.is_empty() {
            return ReceiverVerify::Unresolved;
        }
        if resolved.iter().any(|&d| {
            let u = self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
            self.def_matches_target(d, owner_gid, overlay)
                || self.def_matches_target(u, owner_unwrapped, overlay)
        }) {
            ReceiverVerify::Matched
        } else {
            ReceiverVerify::Mismatched
        }
    }

    pub(super) fn overlay_file_visible_to_target(&self, of: &OverlayFile, meta: &RefMeta) -> bool {
        let Some(def_crate) = meta.def_crate else {
            return true;
        };
        match meta.vis {
            Visibility::Private | Visibility::PubSelf => {
                if of.crate_id != def_crate {
                    return false;
                }
                if let Some(def_ws_fid) = meta.def_ws_file {
                    let of_str = of.path.to_string_lossy();
                    let of_ws_fid = self
                        .world
                        .ws_files()
                        .iter()
                        .position(|wf| {
                            wf.crate_id == of.crate_id
                                && (self.world.str_at(wf.path_off) == of_str.as_ref()
                                    || fs::canonicalize(self.world.str_at(wf.path_off))
                                        .map(rsym_store::strip_windows_verbatim)
                                        .ok()
                                        == fs::canonicalize(&of.path)
                                            .map(rsym_store::strip_windows_verbatim)
                                            .ok())
                        })
                        .map(|i| i as u32);
                    if let Some(tfid) = of_ws_fid {
                        return self.private_ws_file_visible_to_target(def_crate, def_ws_fid, tfid);
                    }
                }
                true
            }
            Visibility::PubCrate | Visibility::PubSuper | Visibility::PubIn => {
                of.crate_id == def_crate
            }
            Visibility::Pub => self.world.crate_reaches(def_crate, of.crate_id),
        }
    }

    /// Visibility check for `Visibility::Private | Visibility::PubSelf` items that also accounts
    /// for `include!("foo.rs")` files (`FILE_FLAG_INCLUDED`): a private item defined inside an
    /// included file belongs to the including module (e.g. crate root `lib.rs`) and is visible to
    /// the including file and all of its child modules.
    pub(super) fn private_ws_file_visible_to_target(
        &self,
        def_crate: u16,
        def_ws_fid: u32,
        target_ws_fid: u32,
    ) -> bool {
        if private_ws_file_visible(&self.world, def_ws_fid, target_ws_fid) {
            return true;
        }
        let ws_files = self.world.ws_files();
        let Some(df) = ws_files.get(def_ws_fid as usize) else {
            return true;
        };
        let Some(tf) = ws_files.get(target_ws_fid as usize) else {
            return false;
        };
        if df.crate_id != def_crate || tf.crate_id != def_crate {
            return false;
        }
        let Some(shard) = self.cache.get_shard(def_crate) else {
            return false;
        };
        let view = shard.view();
        let def_path = self.world.str_at(df.path_off);
        if let Some(df_entry) = view
            .files()
            .iter()
            .find(|f| view.str_at(f.path_off) == def_path)
            && (df_entry.file_flags & FILE_FLAG_INCLUDED) != 0
        {
            if df_entry.parent_mod_def == u32::MAX {
                return true;
            }
            if let Some(tree) = self.resolver.get_mod_tree(def_crate)
                && let Some(&inc_lfid) = tree.mod_to_file.get(&df_entry.parent_mod_def)
            {
                let inc_path = view.file_path(inc_lfid);
                if let Some(inc_ws_fid) = ws_files
                    .iter()
                    .position(|wf| {
                        wf.crate_id == def_crate && self.world.str_at(wf.path_off) == inc_path
                    })
                    .map(|i| i as u32)
                {
                    return private_ws_file_visible(&self.world, inc_ws_fid, target_ws_fid);
                }
            }
        }
        false
    }

    pub(super) fn local_file_id_for_path(&self, crate_id: u16, file_path: &str) -> Option<u16> {
        let shard = self.cache.get_shard(crate_id)?;
        let view = shard.view();
        view.files()
            .iter()
            .position(|f| view.str_at(f.path_off) == file_path)
            .map(|i| i as u16)
    }

    /// Strict owner-identity match between two `GlobalDefId`s, bridging a live `DirtyOverlay`
    /// definition and its corresponding indexed shard definition ONLY when:
    /// - exactly one side is an overlay def (two distinct overlay defs or two distinct shard defs
    ///   are strictly separate definitions),
    /// - `(crate_id, kind, name)` match,
    /// - canonical owning module paths (`crate::a` vs `crate::b`) match,
    /// - source file provenance matches, and
    /// - the full non-module parent container chain (including impl self-type / trait identity
    ///   provenance) matches.
    pub(super) fn def_matches_target(
        &self,
        candidate: GlobalDefId,
        target: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        self.def_matches_target_inner(candidate, target, overlay, 0)
    }

    fn def_matches_target_inner(
        &self,
        candidate: GlobalDefId,
        target: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        depth: u8,
    ) -> bool {
        if candidate == target {
            return true;
        }
        if depth >= 4 || candidate.crate_id != target.crate_id {
            return false;
        }
        let cand_is_ov = is_overlay_def(candidate.local_def);
        let targ_is_ov = is_overlay_def(target.local_def);
        if !(cand_is_ov ^ targ_is_ov) {
            return false;
        }
        let (ov_id, sh_id) = if cand_is_ov {
            (candidate, target)
        } else {
            (target, candidate)
        };
        let (Some(ci), Some(ti)) = (
            self.resolver.def_info(candidate, overlay),
            self.resolver.def_info(target, overlay),
        ) else {
            return false;
        };
        if ci.kind != ti.kind || strip_raw_ident(&ci.name) != strip_raw_ident(&ti.name) {
            return false;
        }
        let (Some(cmod), Some(tmod)) = (
            self.resolver.def_module_path(candidate, overlay),
            self.resolver.def_module_path(target, overlay),
        ) else {
            return false;
        };
        if cmod != tmod {
            return false;
        }
        if !self
            .resolver
            .def_file_provenance_matches(ov_id, sh_id, overlay)
        {
            return false;
        }
        let collect_containers = |mut cur: Option<GlobalDefId>| {
            let mut out = Vec::new();
            let mut hops = 0u8;
            while let Some(pid) = cur
                && hops < 16
            {
                let Some(pinfo) = self.resolver.def_info(pid, overlay) else {
                    break;
                };
                if pinfo.kind == DefKind::Module {
                    break;
                }
                let next = pinfo.parent_def;
                out.push((pid, pinfo));
                cur = next;
                hops += 1;
            }
            out
        };
        let c_chain = collect_containers(ci.parent_def);
        let t_chain = collect_containers(ti.parent_def);
        if c_chain.len() != t_chain.len() {
            return false;
        }
        for ((cp_gid, cp_info), (tp_gid, tp_info)) in c_chain.iter().zip(t_chain.iter()) {
            if cp_info.kind != tp_info.kind
                || strip_raw_ident(&cp_info.name) != strip_raw_ident(&tp_info.name)
            {
                return false;
            }
            if cp_info.kind == DefKind::Impl
                && !self.impl_container_provenance_matches(
                    *cp_gid,
                    cp_info,
                    *tp_gid,
                    tp_info,
                    overlay,
                    depth + 1,
                )
            {
                return false;
            }
        }
        true
    }

    fn impl_container_provenance_matches(
        &self,
        cp_gid: GlobalDefId,
        cp_info: &crate::resolver::DefSummary,
        tp_gid: GlobalDefId,
        tp_info: &crate::resolver::DefSummary,
        overlay: Option<&DirtyOverlay>,
        depth: u8,
    ) -> bool {
        let ch = parse_impl_header(&cp_info.signature);
        let th = parse_impl_header(&tp_info.signature);
        if ch.trait_head.as_deref().map(strip_raw_ident)
            != th.trait_head.as_deref().map(strip_raw_ident)
            || strip_raw_ident(&ch.self_type_head) != strip_raw_ident(&th.self_type_head)
        {
            return false;
        }
        let cp_full = parse_full_impl(&cp_info.signature);
        let tp_full = parse_full_impl(&tp_info.signature);
        let inline_for = |gid: GlobalDefId| -> Vec<String> {
            if is_overlay_def(gid.local_def) {
                overlay
                    .and_then(|ov| ov.get_def(gid))
                    .map(|(_, od)| od.inline_mod_path.clone())
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        };
        let c_inline = inline_for(cp_gid);
        let t_inline = inline_for(tp_gid);
        if let (Some(cs), Some(ts)) = (&cp_full.self_ty, &tp_full.self_ty) {
            // Wrapper shape (`&Foo` vs `&mut Foo` vs `[Foo]` vs `(A, B)`) and generic args
            // (`impl Boxed<u32>` vs `impl Boxed<String>`) must match!
            if cs.is_ref != ts.is_ref
                || cs.is_mut_ref != ts.is_mut_ref
                || cs.is_raw_ptr != ts.is_raw_ptr
                || cs.is_slice() != ts.is_slice()
                || cs.is_array != ts.is_array
                || cs.is_tuple() != ts.is_tuple()
                || cs.args.len() != ts.args.len()
                || cs
                    .args
                    .iter()
                    .zip(ts.args.iter())
                    .any(|(ca, ta)| ca.display_string() != ta.display_string())
            {
                return false;
            }
            let c_res = self.resolver.resolve_type_expr_with_overlay(
                cp_gid.crate_id,
                cp_info.owner_mod,
                &c_inline,
                None,
                cs,
                0,
                overlay,
            );
            let t_res = self.resolver.resolve_type_expr_with_overlay(
                tp_gid.crate_id,
                tp_info.owner_mod,
                &t_inline,
                None,
                ts,
                0,
                overlay,
            );
            if !c_res.is_empty() && !t_res.is_empty() {
                let self_overlap = c_res.iter().any(|&cd| {
                    let cu = self.resolver.unwrap_type_alias_with_overlay(cd, 0, overlay);
                    t_res.iter().any(|&td| {
                        let tu = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        self.def_matches_target_inner(cd, td, overlay, depth)
                            || self.def_matches_target_inner(cu, tu, overlay, depth)
                    })
                });
                if !self_overlap {
                    return false;
                }
            } else if cs.display_string() != ts.display_string() {
                return false;
            }
        }
        if let (Some(ct), Some(tt)) = (&cp_full.trait_ty, &tp_full.trait_ty) {
            if ct.args.len() != tt.args.len()
                || ct
                    .args
                    .iter()
                    .zip(tt.args.iter())
                    .any(|(ca, ta)| ca.display_string() != ta.display_string())
            {
                return false;
            }
            let c_res = self.resolver.resolve_type_expr_with_overlay(
                cp_gid.crate_id,
                cp_info.owner_mod,
                &c_inline,
                None,
                ct,
                0,
                overlay,
            );
            let t_res = self.resolver.resolve_type_expr_with_overlay(
                tp_gid.crate_id,
                tp_info.owner_mod,
                &t_inline,
                None,
                tt,
                0,
                overlay,
            );
            if !c_res.is_empty() && !t_res.is_empty() {
                let tr_overlap = c_res.iter().any(|&cd| {
                    t_res
                        .iter()
                        .any(|&td| self.def_matches_target_inner(cd, td, overlay, depth))
                });
                if !tr_overlap {
                    return false;
                }
            } else if ct.display_string() != tt.display_string() {
                return false;
            }
        }
        true
    }

    pub(super) fn trait_def_matches(
        &self,
        candidate: GlobalDefId,
        meta: &RefMeta,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if let Some(target_tr) = meta.target_trait_def {
            if self.def_matches_target(candidate, target_tr, overlay) {
                return true;
            }
            // Walk transitive supertraits via canonical `GlobalDefId` resolution
            // (`resolver/traits_assoc.rs::trait_super_traits`), never matching unrelated
            // cross-crate traits that merely share a short name!
            if self
                .resolver
                .def_info(candidate, overlay)
                .is_some_and(|i| i.kind == DefKind::Trait)
            {
                let mut visited: FxHashSet<GlobalDefId> = FxHashSet::default();
                let mut queue = std::collections::VecDeque::new();
                visited.insert(candidate);
                queue.push_back(candidate);
                while let Some(cur) = queue.pop_front() {
                    for sup in self.resolver.trait_super_traits(cur, overlay) {
                        if self.def_matches_target(sup, target_tr, overlay) {
                            return true;
                        }
                        if visited.len() < 32 && visited.insert(sup) {
                            queue.push_back(sup);
                        }
                    }
                }
            }
            return false;
        }
        self.resolver
            .def_info(candidate, overlay)
            .is_some_and(|i| i.kind == DefKind::Trait && strip_raw_ident(&i.name) == meta.qual)
    }

    pub(super) fn self_type_def_matches(
        &self,
        concrete: GlobalDefId,
        target_ty_opt: Option<GlobalDefId>,
        expected_qual: &str,
        target_crate: u16,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if let Some(target_ty) = target_ty_opt {
            return self.def_matches_target(concrete, target_ty, overlay);
        }
        concrete.crate_id == target_crate
            && self.resolver.def_info(concrete, overlay).is_some_and(|i| {
                !matches!(i.kind, DefKind::Module) && strip_raw_ident(&i.name) == expected_qual
            })
    }

    /// For a return-`Self` trait static call like `..Default::default()` inside a `RECORD_EXPR`
    /// (`MyStruct { a: 1, ..Default::default() }`) or `let x: MyStruct = Default::default();`,
    /// verify whether the syntactically expected target type matches `meta.target_self_type_def`.
    fn verify_ufcs_expected_ret_matches_self_type(
        &self,
        site: VerifySite<'_>,
        target: VerifyTarget<'_>,
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let VerifyTarget { meta, target_id } = target;
        let tree = self
            .resolver
            .build_syntax_tree_for_offset(crate_id, file_id, src, byte_off, overlay);
        let Some(tok_id) = tree.find_token_at(byte_off) else {
            return false;
        };
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let Some(&call_node) = ancestors
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)
        else {
            return false;
        };
        // Unwrap transparent postfix/grouping expressions (`Decode::decode(v)?`, `(foo())`, `f().await`).
        let mut expr_node = call_node;
        let mut unwrapped_try = false;
        loop {
            let p = tree.nodes[expr_node as usize].parent;
            if p == u32::MAX {
                break;
            }
            match tree.nodes[p as usize].kind {
                SyntaxKind::TRY_EXPR => {
                    unwrapped_try = true;
                    expr_node = p;
                }
                SyntaxKind::PAREN_EXPR | SyntaxKind::AWAIT_EXPR => {
                    expr_node = p;
                }
                _ => break,
            }
        }
        let call_parent = tree.nodes[expr_node as usize].parent;
        if call_parent == u32::MAX {
            return false;
        }
        let expected_ty_opt: Option<TypeExpr> = match tree.nodes[call_parent as usize].kind {
            // `MyStruct { field: val, ..Default::default() }`: `CALL_EXPR` is a direct child of
            // `RECORD_EXPR_FIELD_LIST` (struct update base expression), whose parent is `RECORD_EXPR`.
            SyntaxKind::RECORD_EXPR_FIELD_LIST => {
                let rec = tree.nodes[call_parent as usize].parent;
                (rec != u32::MAX && tree.nodes[rec as usize].kind == SyntaxKind::RECORD_EXPR)
                    .then(|| tree.find_child(rec, SyntaxKind::PATH))
                    .flatten()
                    .and_then(|pn| parse_type_expr(tree.node_text(src, pn)))
            }
            // `let x: MyStruct = Default::default();` or `let vec: Vec<T> = Decode::decode(v)?;`
            SyntaxKind::LET_STMT => {
                // Any type child inside `LET_STMT` (after `:`, before `=`).
                tree.nodes[call_parent as usize]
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
                            parse_type_expr(tree.node_text(src, cn))
                        }
                        _ => None,
                    })
            }
            // `return FromAnyRef::from_any_ref(&any);` -> enclosing `FN`'s `RET_TYPE`
            SyntaxKind::RETURN_EXPR => {
                let mut cur = tree.nodes[call_parent as usize].parent;
                let mut fn_nid = None;
                while cur != u32::MAX {
                    match tree.nodes[cur as usize].kind {
                        SyntaxKind::FN => {
                            fn_nid = Some(cur);
                            break;
                        }
                        SyntaxKind::CLOSURE_EXPR => break,
                        _ => cur = tree.nodes[cur as usize].parent,
                    }
                }
                fn_nid
                    .and_then(|f| tree.find_child(f, SyntaxKind::RET_TYPE))
                    .and_then(|rt| {
                        let raw = tree.node_text(src, rt).trim();
                        parse_type_expr(raw.strip_prefix("->").unwrap_or(raw).trim())
                    })
            }
            // Tail expression of a function body (`fn from_any(...) -> Result<Self, E> { FromAnyRef::from_any_ref(&any) }`)
            SyntaxKind::STMT_LIST => {
                let is_tail = tree.nodes[call_parent as usize]
                    .children
                    .iter()
                    .rev()
                    .find_map(|ch| match *ch {
                        crate::syntax_tree::Child::Node(cn) => Some(cn),
                        _ => None,
                    })
                    == Some(expr_node);
                if is_tail {
                    let blk = tree.nodes[call_parent as usize].parent;
                    let fn_nid = (blk != u32::MAX
                        && tree.nodes[blk as usize].kind == SyntaxKind::BLOCK_EXPR)
                        .then(|| tree.nodes[blk as usize].parent)
                        .filter(|&f| {
                            f != u32::MAX && tree.nodes[f as usize].kind == SyntaxKind::FN
                        });
                    fn_nid
                        .and_then(|f| tree.find_child(f, SyntaxKind::RET_TYPE))
                        .and_then(|rt| {
                            let raw = tree.node_text(src, rt).trim();
                            parse_type_expr(raw.strip_prefix("->").unwrap_or(raw).trim())
                        })
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some(mut expected_ty) = expected_ty_opt else {
            return false;
        };
        // If the target trait method returns a wrapper around `Self` (e.g. `Result<Self, Error>`
        // or `Option<Self>`) and the call was NOT unwrapped with `?`, peel the matching wrapper
        // from `expected_ty` (e.g. `fn from_any -> Result<Self, DecodeError>` -> `Self`).
        if !unwrapped_try
            && let Some(ti) = self.resolver.def_info(target_id, overlay)
            && let Some(ret_ty) = parse_fn_sig(&ti.signature).ret_ty
            && let Some(ret_head) = ret_ty.head_name()
            && matches!(
                ret_head,
                "Result" | "Option" | "Poll" | "Box" | "Arc" | "Rc"
            )
            && ret_ty
                .args
                .first()
                .and_then(|a| a.head_name())
                .is_some_and(|ah| ah == "Self")
            && expected_ty.head_name() == Some(ret_head)
            && let Some(inner) = expected_ty.args.first().cloned()
        {
            expected_ty = inner;
        }
        if expected_ty.path.len() == 1 && !expected_ty.is_global && expected_ty.path[0] == "Self" {
            return self.qualifier_matches_self_type(
                VerifySite {
                    crate_id,
                    file_id,
                    src,
                    byte_off,
                    overlay,
                },
                (&["Self"], false),
                (
                    meta.target_self_type_def,
                    &meta.target_self_qual,
                    target_id.crate_id,
                ),
            );
        }
        if expected_ty.path.is_empty() {
            return false;
        }
        let seg_refs: Vec<&str> = expected_ty.path.iter().map(String::as_str).collect();
        let (from_mod, inline_path, enclosing_item) = self
            .scope_context_at(crate_id, file_id, byte_off, overlay)
            .unwrap_or((MOD_ROOT, Vec::new(), None));
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &seg_refs,
            expected_ty.is_global,
            0,
            overlay,
        );
        if resolved.is_empty() {
            return meta.target_self_type_def.is_none()
                && !meta.target_self_qual.is_empty()
                && expected_ty
                    .head_name()
                    .is_some_and(|h| strip_raw_ident(h) == meta.target_self_qual);
        }
        resolved.into_iter().any(|td| {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            self.self_type_def_matches(
                concrete,
                meta.target_self_type_def,
                &meta.target_self_qual,
                target_id.crate_id,
                overlay,
            )
        })
    }

    /// For a UFCS call `Trait::method(arg0, arg1, ...)` against a concrete `impl Trait for SelfTy`,
    /// infer the `arg_idx`-th argument's type ephemerally and verify it matches `meta.target_self_qual`.
    pub(super) fn verify_ufcs_arg_matches_self_type(
        &self,
        site: VerifySite<'_>,
        arg_idx: usize,
        target: VerifyTarget<'_>,
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let VerifyTarget { meta, target_id } = target;
        let tree = self
            .resolver
            .build_syntax_tree_for_offset(crate_id, file_id, src, byte_off, overlay);
        let Some(tok_id) = tree.find_token_at(byte_off) else {
            return false;
        };
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let Some(&call_node) = ancestors
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)
        else {
            return false;
        };
        let Some(arg_list) = tree.find_child(call_node, SyntaxKind::ARG_LIST) else {
            return false;
        };
        let Some(target_arg) = tree
            .child_nodes(arg_list)
            .filter(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR)
            .nth(arg_idx)
        else {
            return false;
        };
        let probe_node = if tree.nodes[target_arg as usize].kind == SyntaxKind::REF_EXPR {
            tree.first_non_attr_child(target_arg).unwrap_or(target_arg)
        } else {
            target_arg
        };
        // For `a.args` (`FIELD_EXPR`) or `a.foo()` (`METHOD_CALL_EXPR`), probing `byte_start`
        // lands on receiver `a` rather than the field/method result; probe the trailing `NAME_REF`!
        let arg_probe_off = match tree.nodes[probe_node as usize].kind {
            SyntaxKind::FIELD_EXPR | SyntaxKind::METHOD_CALL_EXPR => tree
                .find_child(probe_node, SyntaxKind::NAME_REF)
                .map(|nr| tree.nodes[nr as usize].byte_start)
                .unwrap_or(tree.nodes[probe_node as usize].byte_start),
            _ => tree.nodes[probe_node as usize].byte_start,
        };
        if arg_probe_off == u32::MAX {
            return false;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return false;
        };
        let Some(t2) = tier2::analyze_fn_in_tree(
            &tree,
            &self.resolver,
            overlay,
            tier2::Tier2Scope {
                crate_id,
                from_mod,
                inline_path: &inline_path,
                enclosing_item,
                src,
            },
            arg_probe_off,
        ) else {
            return false;
        };
        let arg_ty = t2
            .cursor_expr_ty
            .or_else(|| t2.cursor_local.map(|(_, ty, _, _)| ty));
        let Some(arg_ty) = arg_ty else {
            return false;
        };
        let peeled = arg_ty.peel_smart_ptr();
        if peeled.is_dyn_trait || peeled.is_impl_trait {
            return false;
        }
        let Some(rhead) = peeled.head_name() else {
            return false;
        };
        if rhead == "_" || rhead.is_empty() {
            return false;
        }
        if !meta.target_self_qual.is_empty() && rhead == meta.target_self_qual {
            return true;
        }
        let resolved = self.resolver.resolve_type_expr_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            peeled,
            0,
            overlay,
        );
        resolved.into_iter().any(|td| {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            self.self_type_def_matches(
                concrete,
                meta.target_self_type_def,
                &meta.target_self_qual,
                target_id.crate_id,
                overlay,
            )
        })
    }

    /// For a concrete 1-arg static trait impl method whose enclosing trait takes a concrete type
    /// argument (e.g. `impl From<&'static str> for StyledStr { fn from(s: &'static str) -> Self }`),
    /// conservatively reject calls `StyledStr::from(arg)` whose argument provably has a different
    /// concrete head type (e.g. `String` or `Cow`). Returns `true` whenever unresolved or generic.
    fn verify_static_trait_impl_arg0_compat(
        &self,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_off: u32,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(info) = self.resolver.def_info(target_id, overlay) else {
            return true;
        };
        if info.kind != DefKind::Fn || info.has_self_param {
            return true;
        }
        let Some(pid) = info.parent_def else {
            return true;
        };
        let Some(pinfo) = self.resolver.def_info(pid, overlay) else {
            return true;
        };
        let full_impl = parse_full_impl(&pinfo.signature);
        let Some(ref trait_ty) = full_impl.trait_ty else {
            return true;
        };
        if trait_ty.args.is_empty() {
            return true;
        }
        let fn_sig = parse_fn_sig(&info.signature);
        if fn_sig.params.len() != 1 {
            return true;
        }
        let expected_ty = &fn_sig.params[0].1;
        let Some(exp_head) = expected_ty.head_name() else {
            return true;
        };
        // Skip generic type parameters (e.g. `impl<T> From<T> for Foo` or `impl<T: Into<...>>`).
        let is_impl_tparam = full_impl
            .generics
            .type_params
            .iter()
            .any(|tp| strip_raw_ident(&tp.name) == exp_head)
            || fn_sig
                .generics
                .type_params
                .iter()
                .any(|tp| strip_raw_ident(&tp.name) == exp_head);
        if exp_head.is_empty()
            || exp_head == "_"
            || exp_head == "Self"
            || is_impl_tparam
            || (exp_head.len() == 1 && exp_head.chars().all(|c| c.is_ascii_uppercase()))
        {
            return true;
        }
        // Only disambiguate when the call site actually has an argument list `(arg)`.
        let tree = self
            .resolver
            .build_syntax_tree_for_offset(crate_id, file_id, src, byte_off, overlay);
        let Some(tok_id) = tree.find_token_at(byte_off) else {
            return true;
        };
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let Some(&call_node) = ancestors
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::CALL_EXPR)
        else {
            return true;
        };
        let Some(arg_list) = tree.find_child(call_node, SyntaxKind::ARG_LIST) else {
            return true;
        };
        let Some(first_arg) = tree
            .child_nodes(arg_list)
            .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR)
        else {
            return true;
        };
        let arg_node = &tree.nodes[first_arg as usize];
        if arg_node.kind == SyntaxKind::LITERAL {
            let txt = tree.node_text(src, first_arg).trim();
            if txt.starts_with('"') || txt.starts_with("r\"") || txt.starts_with("r#") {
                return exp_head == "str";
            }
            return true;
        }
        let probe_node = if arg_node.kind == SyntaxKind::REF_EXPR {
            tree.first_non_attr_child(first_arg).unwrap_or(first_arg)
        } else {
            first_arg
        };
        let arg_probe_off = match tree.nodes[probe_node as usize].kind {
            SyntaxKind::FIELD_EXPR | SyntaxKind::METHOD_CALL_EXPR => tree
                .find_child(probe_node, SyntaxKind::NAME_REF)
                .map(|nr| tree.nodes[nr as usize].byte_start)
                .unwrap_or(tree.nodes[probe_node as usize].byte_start),
            _ => tree.nodes[probe_node as usize].byte_start,
        };
        if arg_probe_off == u32::MAX {
            return true;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return true;
        };
        let Some(t2) = tier2::analyze_fn_in_tree(
            &tree,
            &self.resolver,
            overlay,
            tier2::Tier2Scope {
                crate_id,
                from_mod,
                inline_path: &inline_path,
                enclosing_item,
                src,
            },
            arg_probe_off,
        ) else {
            return true;
        };
        let Some(arg_ty) = t2
            .cursor_expr_ty
            .or_else(|| t2.cursor_local.map(|(_, ty, _, _)| ty))
        else {
            return true;
        };
        if arg_ty.is_dyn_trait || arg_ty.is_impl_trait {
            return true;
        }
        let Some(act_head) = arg_ty.head_name() else {
            return true;
        };
        if act_head.is_empty()
            || act_head == "_"
            || act_head == "Self"
            || (act_head.len() == 1 && act_head.chars().all(|c| c.is_ascii_uppercase()))
        {
            return true;
        }
        if act_head == exp_head {
            return true;
        }
        // Only reject when both sides are known concrete types (primitive or non-alias ADT)
        // that cannot be deref-coerced into each other when the target expects `&'static str`
        // vs `String` / `Cow` (note `&String` can deref to `&str` in general, EXCEPT `From<&'static str>`
        // takes a literal/borrowed `&str`, whereas `StyledStr::from(s: String)` moves `String`!).
        // Check if `arg_node` is a `REF_EXPR` (`&s` where `s: String` could coerce to `&str`!).
        if arg_node.kind == SyntaxKind::REF_EXPR && exp_head == "str" && act_head == "String" {
            return true;
        }
        let is_concrete_std_or_adt = |h: &str| -> bool {
            is_rust_primitive_type(h)
                || matches!(
                    h,
                    "String"
                        | "Cow"
                        | "OsStr"
                        | "OsString"
                        | "Path"
                        | "PathBuf"
                        | "Vec"
                        | "StyledStr"
                )
        };
        !(is_concrete_std_or_adt(exp_head) && is_concrete_std_or_adt(act_head))
    }

    /// Returns `true` when `segs` provably refers to an external/stdlib crate (or is shadowed by
    /// explicit active imports all pointing to unrelated external/stdlib crates) that cannot reach
    /// `target_crate`. Prevents `std::task::Context`, `thread::spawn`, `std::ffi::OsStr`,
    /// `std::collections::HashMap`, `futures_io::AsyncWrite`, etc. from matching workspace symbols
    /// when `resolve_path_with_overlay` returns empty.
    pub(super) fn path_is_provably_other_crate(
        &self,
        scope: VerifyScope<'_>,
        segs: &[&str],
        is_global: bool,
        target_crate: u16,
    ) -> bool {
        let VerifyScope {
            crate_id,
            from_mod,
            inline_path,
            overlay,
            ..
        } = scope;
        let Some(&raw_first) = segs.first() else {
            return false;
        };
        let first = strip_raw_ident(raw_first);
        let target_is_std = matches!(
            self.world.crate_name(target_crate),
            "std" | "core" | "alloc"
        );
        let root_is_other_crate = |root: &str| -> bool {
            if matches!(root, "std" | "core" | "alloc") {
                return !target_is_std;
            }
            if matches!(root, "crate" | "self" | "super") {
                return crate_id != target_crate
                    && !self.world.crate_reaches(target_crate, crate_id);
            }
            if let Some(ext) = self
                .resolver
                .resolve_extern_crate_with_overlay(crate_id, root, overlay)
            {
                return ext != target_crate && !self.world.crate_reaches(target_crate, ext);
            }
            false
        };

        if matches!(first, "std" | "core" | "alloc") && !target_is_std {
            return true;
        }
        if (segs.len() >= 2 || is_global) && root_is_other_crate(first) {
            return true;
        }
        if is_global || matches!(first, "crate" | "self" | "super" | "Self") {
            return false;
        }

        // Check active explicit non-glob imports in `(crate_id, from_mod, inline_path)` that bind `first`.
        let mut saw_explicit = false;
        let mut any_could_match = false;
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(crate_id, from_mod) {
                for imp in of.imports_in_mod(inline_path) {
                    if imp.is_glob || imp.local_name() != Some(first) {
                        continue;
                    }
                    saw_explicit = true;
                    let root = imp.path.first().map(|s| strip_raw_ident(s)).unwrap_or("");
                    if !root_is_other_crate(root) {
                        any_could_match = true;
                    }
                }
            }
        }
        if let Some(tree) = self.resolver.get_mod_tree(crate_id) {
            for imp in tree.mod_imports(from_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id)) {
                    continue;
                }
                if imp.is_glob || imp.local_name() != Some(first) {
                    continue;
                }
                saw_explicit = true;
                let root = imp.path_first().map(strip_raw_ident).unwrap_or("");
                if !root_is_other_crate(root) {
                    any_could_match = true;
                }
            }
        }
        saw_explicit && !any_could_match
    }

    /// Check whether a concrete `Struct`/`Enum`/`Union` shadows a trait item of the same name
    /// (e.g. `AnyDelimiterCodecError::Io` or `Resettable::Value` where `Io`/`Value` is an enum
    /// variant on that type, never a trait associated type/method).
    pub(super) fn concrete_type_shadows_trait_item(
        &self,
        concrete: GlobalDefId,
        meta: &RefMeta,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(cinfo) = self.resolver.def_info(concrete, overlay) else {
            return false;
        };
        if cinfo.kind == DefKind::Enum {
            for child in self.resolver.direct_children_fast(concrete, overlay) {
                if let Some(ci) = self.resolver.def_info(child, overlay)
                    && ci.kind == DefKind::Variant
                    && strip_raw_ident(&ci.name) == meta.ident
                {
                    return true;
                }
            }
        }
        false
    }

    /// Check whether a trait bound `bound_name` (or its immediate supertraits) can provide `meta.qual`.
    pub(super) fn bound_head_can_provide_trait(
        &self,
        scope: VerifyScope<'_>,
        bound_name: &str,
        meta: &RefMeta,
        depth: u8,
    ) -> bool {
        let VerifyScope {
            crate_id,
            from_mod,
            inline_path,
            overlay,
            ..
        } = scope;
        if bound_name == meta.qual {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            None,
            &[bound_name],
            false,
            0,
            overlay,
        );
        for td in resolved {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            if self.trait_def_matches(concrete, meta, overlay) {
                return true;
            }
            if let Some(tinfo) = self.resolver.def_info(concrete, overlay)
                && tinfo.kind == DefKind::Trait
            {
                // Check supertrait list between `:` and `{` / `where` in `trait Sub: Super1 + Super2`.
                let sig = tinfo
                    .signature
                    .split_once('{')
                    .map_or(tinfo.signature.as_str(), |(h, _)| h);
                let sig = sig.split_once("where").map_or(sig, |(h, _)| h);
                if let Some((_, super_part)) = sig.split_once(':') {
                    for part in super_part.split('+') {
                        if let Some((segs, _)) = extract_head_path_from_type_str(part)
                            && let Some(&last) = segs.last()
                            && last != bound_name
                            && self.bound_head_can_provide_trait(
                                VerifyScope {
                                    crate_id: concrete.crate_id,
                                    from_mod: tinfo.owner_mod,
                                    inline_path: &[],
                                    enclosing_item: None,
                                    overlay,
                                },
                                last,
                                meta,
                                depth - 1,
                            )
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Returns `true` when `param_name` has explicit non-marker trait bounds on the enclosing
    /// function/impl/trait (e.g. `D: Deserializer<'de>`, `S: Serializer`) and NONE of those bounds
    /// match `meta.qual` or a subtrait of `meta.qual` (e.g. rejects `D::Error` for `SerializeSeq::Error`).
    pub(super) fn generic_param_bounds_contradict_trait(
        &self,
        site: VerifySite<'_>,
        scope: VerifyScope<'_>,
        param_name: &str,
        meta: &RefMeta,
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let VerifyScope {
            from_mod,
            inline_path,
            enclosing_item,
            ..
        } = scope;
        let mut all_bounds: Vec<String> = Vec::new();
        let mut found_fn_sig = false;
        if let Some(shard) = self.cache.get_shard(crate_id)
            && let Some(tree) = self.resolver.get_mod_tree(crate_id)
        {
            let view = shard.view();
            if let Some(fn_def) = tree.enclosing_fn_for_offset(&view, file_id, byte_off)
                && let Some(rec) = view.defs().get(fn_def as usize)
            {
                let (_, sig) = view.def_sig(rec);
                all_bounds.extend(extract_param_trait_bounds_from_sig(sig, param_name));
                found_fn_sig = true;
            }
        }
        if !found_fn_sig
            && let Some(fn_hdr) = find_enclosing_fn_header_in_src(src, byte_off as usize)
        {
            all_bounds.extend(extract_param_trait_bounds_from_sig(fn_hdr, param_name));
        }
        if let Some(enc) = enclosing_item
            && let Some(einfo) = self.resolver.def_info(
                GlobalDefId {
                    crate_id,
                    local_def: enc,
                },
                overlay,
            )
        {
            all_bounds.extend(extract_param_trait_bounds_from_sig(
                &einfo.signature,
                param_name,
            ));
        }
        // Filter out ubiquitous auto/marker/std traits that don't identify the associated item's trait.
        let semantic_bounds: Vec<&str> = all_bounds
            .iter()
            .map(String::as_str)
            .filter(|b| {
                !matches!(
                    *b,
                    "Sized"
                        | "Send"
                        | "Sync"
                        | "Unpin"
                        | "Copy"
                        | "Clone"
                        | "Debug"
                        | "Display"
                        | "PartialEq"
                        | "Eq"
                        | "PartialOrd"
                        | "Ord"
                        | "Hash"
                        | "Default"
                )
            })
            .collect();
        if semantic_bounds.is_empty() {
            return false;
        }
        !semantic_bounds.iter().any(|&b| {
            self.bound_head_can_provide_trait(
                VerifyScope {
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item: None,
                    overlay,
                },
                b,
                meta,
                2,
            )
        })
    }

    pub(super) fn verify_stage2_assoc_binding_hit(
        &self,
        loc: (u16, &str, u32),
        target: VerifyTarget<'_>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> bool {
        let (crate_id, file_path, byte_off) = loc;
        let Some(fsrc) = loc_cache.get_or_load(file_path).map(|(s, _)| Arc::clone(s)) else {
            return true;
        };
        let Some(lfid) = self.local_file_id_for_path(crate_id, file_path) else {
            return true;
        };
        self.verify_stage2_assoc_binding_in_src(
            VerifySite {
                crate_id,
                file_id: lfid,
                src: &fsrc,
                byte_off,
                overlay,
            },
            target,
        )
    }

    /// Verify an associated item binding inside generic args (`M: Matcher<Error = E>`):
    /// accepts iff the enclosing trait path before `<` matches `meta.target_trait_def` / `meta.qual`.
    pub(super) fn verify_stage2_assoc_binding_in_src(
        &self,
        site: VerifySite<'_>,
        target: VerifyTarget<'_>,
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let VerifyTarget { meta, target_id } = target;
        let Some((trait_segs, is_global)) =
            extract_assoc_binding_trait_before(src, byte_off as usize)
        else {
            return false;
        };
        self.qualifier_matches_trait(
            (crate_id, file_id, byte_off),
            (&trait_segs, is_global),
            (meta, target_id.crate_id),
            overlay,
        )
    }

    /// Verify a `.method(...)`, `.field`, or record-literal field inside an unexpanded `MACRO_CALL`
    /// `TOKEN_TREE` (e.g. `debug_assert!(!self.config.passthru)`, `tri!(self.map.next())`,
    /// `assert_eq!(Opt::Fetch { repo: ... })`). Returns `Matched` or `Mismatched` only when
    /// statically proved, and `Unresolved` otherwise so Stage 2 honestly records `"macro_unexpanded"`.
    pub(super) fn verify_macro_tt_dot_or_record_hit<'a>(
        &'a self,
        req: MacroTtVerifyReq<'_, 'a>,
        local_ty_cache: &mut FxHashMap<String, Option<TypeExpr>>,
        shared_t2_session: Option<&mut Option<tier2::Tier2Session<'a>>>,
        shared_in_scope: Option<&mut InScopeTraitsCache>,
    ) -> ReceiverVerify {
        let MacroTtVerifyReq {
            crate_id,
            file_id,
            slice_src,
            rel_byte_off,
            full_src,
            abs_byte_off,
            fn_body_start,
            ctx,
            meta,
            target_id,
            overlay,
        } = req;
        let Some(tid) = target_id else {
            return ReceiverVerify::Unresolved;
        };
        if macro_tt_is_non_evaluating(slice_src, rel_byte_off) {
            return ReceiverVerify::Unresolved;
        }
        if dot_receiver_is_self(slice_src, rel_byte_off) {
            let enc_hdr = self
                .scope_context_at(crate_id, file_id, abs_byte_off, overlay)
                .and_then(|(_, _, enc)| enc)
                .and_then(|enc_def| {
                    self.resolver.def_info(
                        GlobalDefId {
                            crate_id,
                            local_def: enc_def,
                        },
                        overlay,
                    )
                })
                .and_then(|einfo| {
                    if einfo.kind == DefKind::Impl {
                        Some(parse_impl_header(&einfo.signature))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    full_src
                        .and_then(|fs| {
                            find_enclosing_impl_or_trait_header_in_src(fs, abs_byte_off as usize)
                        })
                        .and_then(|(is_impl, hdr_str)| is_impl.then(|| parse_impl_header(hdr_str)))
                });
            if let Some(hdr) = enc_hdr
                && !hdr.self_type_head.is_empty()
            {
                if meta.kind == DefKind::Field || meta.is_inherent_assoc {
                    if hdr.self_type_head == meta.qual {
                        return ReceiverVerify::Matched;
                    }
                    if let Some((from_mod, inline_path, enc)) =
                        self.scope_context_at(crate_id, file_id, abs_byte_off, overlay)
                    {
                        let resolved = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enc,
                            &[hdr.self_type_head.as_str()],
                            false,
                            0,
                            overlay,
                        );
                        if !resolved.is_empty() {
                            let target_ty = if meta.kind == DefKind::Field {
                                meta.target_parent_def
                            } else {
                                meta.target_self_type_def
                            };
                            if resolved.into_iter().any(|td| {
                                let c =
                                    self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                                self.self_type_def_matches(
                                    c,
                                    target_ty,
                                    &meta.qual,
                                    tid.crate_id,
                                    overlay,
                                )
                            }) {
                                return ReceiverVerify::Matched;
                            }
                            return ReceiverVerify::Mismatched;
                        }
                    }
                    return ReceiverVerify::Mismatched;
                }
                if meta.is_trait_method
                    && let Some(ref th) = hdr.trait_head
                {
                    let trait_matches = if let Some(ref tpath) = hdr.trait_path {
                        let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                        self.qualifier_matches_trait(
                            (crate_id, file_id, abs_byte_off),
                            (&segs, hdr.trait_is_global),
                            (meta, tid.crate_id),
                            overlay,
                        )
                    } else {
                        th == &meta.qual
                    };
                    if trait_matches {
                        if meta.target_is_trait_decl
                            || meta.target_self_qual.is_empty()
                            || hdr.self_type_head == meta.target_self_qual
                        {
                            return ReceiverVerify::Matched;
                        }
                        return ReceiverVerify::Mismatched;
                    }
                }
            }
            return ReceiverVerify::Unresolved;
        }

        // General dot-receiver chain verification inside evaluating expression macros:
        // - `self.field1.field2.method()` / `self.world().crate_name(..)`
        // - `local_var(.field|.method())*.target` inside function bodies (never at item level).
        // For trait-declaration methods (`target_is_trait_decl`), only trait-object (`&dyn Trait`)
        // and trait-bounded generic (`T: Trait`) receivers are matched — concrete ADTs stay
        // `Unresolved` so concrete trait-impl calls never pollute trait-decl references.
        if matches!(ctx, "method_call" | "field")
            && let Some(chain) = extract_dot_receiver_chain(slice_src, rel_byte_off)
            && !chain.is_empty()
        {
            let (from_mod, inline_path, _) = self
                .scope_context_at(crate_id, file_id, abs_byte_off, overlay)
                .unwrap_or((MOD_ROOT, Vec::new(), None));
            let start_ty_opt: Option<TypeExpr> = if chain[0].name == "self" {
                self.enclosing_impl_self_type_expr(
                    crate_id,
                    file_id,
                    full_src.unwrap_or(slice_src),
                    abs_byte_off,
                    overlay,
                )
            } else if let Some(body_start) = fn_body_start {
                let var = chain[0].name;
                if let Some(cached) = local_ty_cache.get(var) {
                    cached.clone()
                } else {
                    let inferred = full_src.and_then(|fs| {
                        let var_clean = strip_raw_ident(var);
                        // 1. Check local `let` / `for` / pattern binding inside this fn body.
                        if let Some(decl_rel) =
                            find_local_binding_decl_in_body(slice_src, rel_byte_off, var)
                        {
                            // Zero-Tier-2 fast-path for explicitly typed `let var: Type = ...`.
                            let after_ident = slice_src
                                .get(decl_rel + var.len()..)
                                .unwrap_or("")
                                .trim_start();
                            if let Some(after_colon) = after_ident
                                .strip_prefix(':')
                                .filter(|s| !s.starts_with(':'))
                                && let Some(end_ty) = after_colon.find(['=', ';', '\n'])
                                && let Some(ty) = parse_type_expr(after_colon[..end_ty].trim())
                            {
                                return Some(ty);
                            }
                            // Zero-Tier-2 fast-path for `let [mut] var = [path::]Type::ctor(...)`
                            // (e.g. `let mut codec = BytesCodec::new();`, `let matcher = RegexMatcher::new(...);`):
                            // avoids running Tier 2 inside test functions while resolving concrete
                            // constructor locals cleanly for macro-TT verification!
                            if let Some(after_eq) = after_ident
                                .strip_prefix('=')
                                .filter(|s| !s.starts_with('='))
                            {
                                let rhs = after_eq.trim_start();
                                let rhs = rhs
                                    .strip_prefix("&mut ")
                                    .or_else(|| rhs.strip_prefix('&'))
                                    .unwrap_or(rhs)
                                    .trim_start();
                                if let Some(lp) = rhs.find('(') {
                                    // Soundness guard: only apply the zero-Tier-2 constructor
                                    // fast-path when the initializer terminates cleanly right
                                    // after the call's matching `)` (no `.method()`, `?`, or `[...]`),
                                    // so `let b = Foo::new(x).into_bar();` or `Foo::new(x)?;`
                                    // always falls through to Tier 2!
                                    let after_call_is_semi = {
                                        let bytes = rhs.as_bytes();
                                        let mut depth = 0i32;
                                        let mut close_pos = None;
                                        let mut in_str = false;
                                        let mut esc = false;
                                        for (bi, &b) in bytes.iter().enumerate().skip(lp) {
                                            if in_str {
                                                if esc {
                                                    esc = false;
                                                } else if b == b'\\' {
                                                    esc = true;
                                                } else if b == b'"' {
                                                    in_str = false;
                                                }
                                                continue;
                                            }
                                            match b {
                                                b'"' => in_str = true,
                                                b'(' => depth += 1,
                                                b')' => {
                                                    depth -= 1;
                                                    if depth == 0 {
                                                        close_pos = Some(bi);
                                                        break;
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                        close_pos.is_some_and(|cp| {
                                            rhs[cp + 1..].trim_start().starts_with(';')
                                        })
                                    };
                                    let head = rhs[..lp].trim();
                                    let head_no_turbo =
                                        head.find("::<").map(|i| &head[..i]).unwrap_or(head);
                                    if after_call_is_semi
                                        && let Some(c2) = head_no_turbo.rfind("::")
                                    {
                                        let owner_str = head_no_turbo[..c2].trim();
                                        let method_str = head_no_turbo[c2 + 2..].trim();
                                        let last_seg =
                                            owner_str.rsplit("::").next().unwrap_or(owner_str);
                                        let is_deref_wrapper = matches!(
                                            last_seg,
                                            "Arc"
                                                | "Box"
                                                | "Rc"
                                                | "Pin"
                                                | "Cow"
                                                | "ManuallyDrop"
                                                | "Mutex"
                                                | "RwLock"
                                                | "RefCell"
                                                | "Cell"
                                                | "NonNull"
                                                | "Weak"
                                                | "LazyLock"
                                                | "OnceLock"
                                        );
                                        let is_std_ctor = matches!(
                                            method_str,
                                            "new" | "default" | "with_capacity" | "from"
                                        );
                                        if last_seg
                                            .as_bytes()
                                            .first()
                                            .is_some_and(u8::is_ascii_uppercase)
                                            && !(is_deref_wrapper && !owner_str.contains('<'))
                                            && (is_std_ctor || method_str.starts_with("new_"))
                                            && let Some(ty) = parse_type_expr(owner_str)
                                        {
                                            // For non-standard `new_*` constructors, verify via
                                            // the resolved method signature that it actually
                                            // returns `Self` or `last_seg` (never assume
                                            // `Factory::new_widget()` returns `Factory`!).
                                            let ret_confirmed = if is_std_ctor {
                                                true
                                            } else {
                                                let mut full_segs: Vec<&str> =
                                                    ty.path.iter().map(String::as_str).collect();
                                                full_segs.push(method_str);
                                                let m_defs =
                                                    self.resolver.resolve_path_with_overlay(
                                                        crate_id,
                                                        from_mod,
                                                        &inline_path,
                                                        None,
                                                        &full_segs,
                                                        ty.is_global,
                                                        0,
                                                        overlay,
                                                    );
                                                !m_defs.is_empty()
                                                    && m_defs.iter().all(|&md| {
                                                        self.resolver
                                                            .def_info(md, overlay)
                                                            .filter(|mi| mi.kind == DefKind::Fn)
                                                            .and_then(|mi| {
                                                                parse_fn_sig(&mi.signature).ret_ty
                                                            })
                                                            .and_then(|rt| {
                                                                rt.head_name().map(str::to_owned)
                                                            })
                                                            .is_some_and(|rh| {
                                                                rh == "Self" || rh == last_seg
                                                            })
                                                    })
                                            };
                                            if ret_confirmed {
                                                return Some(ty);
                                            }
                                        }
                                    }
                                }
                            }
                            // Unannotated local binding: infer once using shared Tier 2 session.
                            // For trait-declaration methods (`target_is_trait_decl`), only run
                            // Tier 2 when the binding is a `for` loop, indexed dot-chain
                            // (`d.columns()[0].name()`), or the enclosing scope has generics / `dyn`.
                            let should_run_t2 = if meta.is_trait_method && meta.target_is_trait_decl
                            {
                                let decl_prefix = slice_src
                                    .get(decl_rel.saturating_sub(16)..decl_rel)
                                    .unwrap_or("");
                                decl_prefix.contains("for")
                                    || decl_prefix.contains(',')
                                    || decl_prefix.contains("Some(")
                                    || decl_prefix.contains("Ok(")
                                    || chain.iter().any(|seg| seg.indexed)
                                    || slice_src.contains("dyn ")
                                    || find_enclosing_fn_header_in_src(fs, body_start as usize)
                                        .is_some_and(|h| h.contains('<') || h.contains("dyn "))
                                    || find_enclosing_impl_or_trait_header_in_src(
                                        fs,
                                        abs_byte_off as usize,
                                    )
                                    .is_some_and(|(_, h)| h.contains('<'))
                            } else {
                                true
                            };
                            let decl_abs = body_start.saturating_add(decl_rel as u32);
                            if should_run_t2
                                && let Some((fmod, finline, fenc)) =
                                    self.scope_context_at(crate_id, file_id, decl_abs, overlay)
                            {
                                let scope = tier2::Tier2Scope {
                                    crate_id,
                                    from_mod: fmod,
                                    inline_path: &finline,
                                    enclosing_item: fenc,
                                    src: fs,
                                };
                                let t2_opt = match (shared_t2_session, shared_in_scope) {
                                    (Some(sess_opt), Some(in_scope_map)) => {
                                        let sess = sess_opt.get_or_insert_with(|| {
                                            tier2::Tier2Session::new(&self.resolver, overlay)
                                        });
                                        let scope_slot = in_scope_map
                                            .entry((crate_id, fmod, finline.clone()))
                                            .or_insert(None);
                                        tier2::analyze_fn_for_targets_with_session(
                                            sess,
                                            scope_slot,
                                            file_id,
                                            scope,
                                            decl_abs,
                                            (decl_abs, decl_abs),
                                        )
                                    }
                                    _ => {
                                        let mut sess =
                                            tier2::Tier2Session::new(&self.resolver, overlay);
                                        let mut scope_slot = None;
                                        tier2::analyze_fn_for_targets_with_session(
                                            &mut sess,
                                            &mut scope_slot,
                                            file_id,
                                            scope,
                                            decl_abs,
                                            (decl_abs, decl_abs),
                                        )
                                    }
                                };
                                if let Some(ty) =
                                    t2_opt.and_then(|t2| t2.cursor_local.map(|(_, ty, _, _)| ty))
                                    && ty
                                        .peel_smart_ptr()
                                        .head_name()
                                        .is_some_and(|h| !h.is_empty() && h != "_")
                                {
                                    return Some(ty);
                                }
                            }
                            // Macro-wrapped initializer fallback (`let mut state = tri!(serializer.serialize_struct(...));`):
                            // unwrap `<mac>!(<recv>.<method>(...))` and project through the receiver's
                            // trait bound (`S: Serializer`) -> return `Result<Self::Assoc, _>` ->
                            // `type Assoc: TargetTrait` bound (`impl TargetTrait`).
                            if meta.is_trait_method
                                && meta.target_is_trait_decl
                                && let Some(ty) = self.infer_macro_wrapped_trait_assoc_init(
                                    VerifySite {
                                        crate_id,
                                        file_id,
                                        src: fs,
                                        byte_off: abs_byte_off,
                                        overlay,
                                    },
                                    body_start,
                                    after_ident,
                                )
                            {
                                return Some(ty);
                            }
                        }
                        // 2. Zero-Tier-2 fast-path for enclosing typed closure parameter
                        // (`|..., [mut] var: Type, ...| { ... }`) inside the same body.
                        if let Some(ty) = find_enclosing_typed_closure_param_ty(
                            slice_src,
                            rel_byte_off,
                            var_clean,
                        ) {
                            return Some(ty);
                        }
                        // 3. Zero-Tier-2 fast-path for enclosing function parameter `var: Type`
                        // anchored directly at `body_start` (works even for 500-line test fns!).
                        let fn_hdr = find_enclosing_fn_header_in_src(fs, body_start as usize)?;
                        let parsed_fn = parse_fn_sig(fn_hdr);
                        parsed_fn
                            .params
                            .into_iter()
                            .find(|(pname, _)| strip_raw_ident(pname) == var_clean)
                            .map(|(_, ty)| ty)
                    });
                    local_ty_cache.insert(var.to_owned(), inferred.clone());
                    inferred
                }
            } else if !chain[0].is_call {
                // Item-level closure-taking DSL/test macros (e.g. `rgtest!(name, |dir: Dir, mut cmd: TestCommand| { dir.create_bytes(...); })`)
                // OR item-level `const` / `static` receivers (`MY_CONST.method()`).
                let var_clean = strip_raw_ident(chain[0].name);
                if let Some(ty) =
                    find_enclosing_typed_closure_param_ty(slice_src, rel_byte_off, var_clean)
                {
                    Some(ty)
                } else {
                    let (_, _, enc) = self
                        .scope_context_at(crate_id, file_id, abs_byte_off, overlay)
                        .unwrap_or((MOD_ROOT, Vec::new(), None));
                    self.resolver
                        .resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enc,
                            &[chain[0].name],
                            false,
                            0,
                            overlay,
                        )
                        .into_iter()
                        .find_map(|gid| {
                            let info = self.resolver.def_info(gid, overlay)?;
                            if matches!(info.kind, DefKind::Const | DefKind::Static)
                                && let Some((_, after_colon)) = info.signature.split_once(':')
                            {
                                let ty_raw =
                                    after_colon.split('=').next().unwrap_or(after_colon).trim();
                                return parse_type_expr(ty_raw);
                            }
                            None
                        })
                }
            } else {
                None
            };

            if let Some(mut cur_ty) = start_ty_opt {
                let mut cur_crate = crate_id;
                let mut cur_mod = from_mod;
                let mut cur_inline = inline_path;
                let mut proj_ok = true;
                if chain[0].indexed {
                    if let Some(elem) = peel_indexed_elem_type(&cur_ty) {
                        cur_ty = elem;
                    } else {
                        proj_ok = false;
                    }
                }
                for &seg in &chain[1..] {
                    if !proj_ok {
                        break;
                    }
                    if let Some((next_ty, next_crate, next_mod)) = self.project_member_on_type_expr(
                        &cur_ty,
                        cur_crate,
                        cur_mod,
                        &cur_inline,
                        seg,
                        overlay,
                    ) {
                        cur_ty = next_ty;
                        cur_crate = next_crate;
                        cur_mod = next_mod;
                        cur_inline.clear();
                        if seg.indexed {
                            if let Some(elem) = peel_indexed_elem_type(&cur_ty) {
                                cur_ty = elem;
                            } else {
                                proj_ok = false;
                                break;
                            }
                        }
                    } else {
                        proj_ok = false;
                        break;
                    }
                }
                if proj_ok {
                    let verdict = self.verify_projected_receiver_type_against_meta(
                        &cur_ty,
                        VerifyScope {
                            crate_id: cur_crate,
                            from_mod: cur_mod,
                            inline_path: &cur_inline,
                            enclosing_item: None,
                            overlay,
                        },
                        (crate_id, file_id, full_src, abs_byte_off, fn_body_start),
                        VerifyTarget {
                            meta,
                            target_id: tid,
                        },
                    );
                    if verdict != ReceiverVerify::Unresolved {
                        return verdict;
                    }
                }
            }
        }

        // Record-literal field inside macro (`assert_eq!(Opt::Fetch { repo: "origin" })`).
        if ctx == "field"
            && !slice_src
                .get(..rel_byte_off)
                .is_some_and(|pre| prev_non_trivia_ends_with(pre, "."))
            && let Some((ps, pe)) = extract_macro_record_path_before(slice_src, rel_byte_off)
            && let Some(raw_path) = slice_src
                .get(ps as usize..pe as usize)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            && let Some((segs, is_global)) = extract_head_path_from_type_str(raw_path)
        {
            if segs.len() == 1 && !is_global && segs[0] == "Self" {
                return if self.qualifier_matches_self_type(
                    VerifySite {
                        crate_id,
                        file_id,
                        src: full_src.unwrap_or(slice_src),
                        byte_off: abs_byte_off,
                        overlay,
                    },
                    (&segs, false),
                    (meta.target_parent_def, &meta.qual, tid.crate_id),
                ) {
                    ReceiverVerify::Matched
                } else {
                    ReceiverVerify::Mismatched
                };
            }
            if let Some((from_mod, inline_path, enc)) =
                self.scope_context_at(crate_id, file_id, abs_byte_off, overlay)
            {
                let resolved = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    &inline_path,
                    enc,
                    &segs,
                    is_global,
                    0,
                    overlay,
                );
                if !resolved.is_empty() {
                    for td in resolved {
                        let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        if let Some(parent_def) = meta.target_parent_def {
                            if self.def_matches_target(concrete, parent_def, overlay) {
                                return ReceiverVerify::Matched;
                            }
                        } else if meta.def_crate.is_none_or(|dc| concrete.crate_id == dc)
                            && self
                                .resolver
                                .def_info(concrete, overlay)
                                .is_some_and(|i| strip_raw_ident(&i.name) == meta.qual)
                        {
                            return ReceiverVerify::Matched;
                        }
                    }
                    return ReceiverVerify::Mismatched;
                }
                if segs.last() == Some(&meta.qual.as_str())
                    && !self.path_is_provably_other_crate(
                        VerifyScope {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item: None,
                            overlay,
                        },
                        &segs,
                        is_global,
                        tid.crate_id,
                    )
                {
                    return ReceiverVerify::Matched;
                }
            }
        }

        ReceiverVerify::Unresolved
    }

    /// 3-valued companion to [`Self::qualifier_matches_self_type`] distinguishing a proven
    /// mismatch (resolved to a different concrete type or provably foreign crate) from an
    /// unresolvable local alias (e.g. `type A = S; A::make()`).
    pub(super) fn qualifier_matches_self_type_verdict(
        &self,
        site: VerifySite<'_>,
        path: (&[&str], bool),
        expected: (Option<GlobalDefId>, &str, u16),
    ) -> ReceiverVerify {
        if self.qualifier_matches_self_type(site, path, expected) {
            return ReceiverVerify::Matched;
        }
        let VerifySite {
            crate_id,
            file_id,
            byte_off,
            overlay,
            ..
        } = site;
        let (segs, is_global) = path;
        let (_, _, target_crate) = expected;
        if segs.len() == 1 && !is_global && segs[0] == "Self" {
            // Check whether enclosing impl self type is unresolvable (e.g. local alias or
            // opaque/unexpanded alias chain) before classifying as a proven mismatch.
            if let Some((from_mod, inline_path, Some(enc_def))) =
                self.scope_context_at(crate_id, file_id, byte_off, overlay)
                && let Some(einfo) = self.resolver.def_info(
                    GlobalDefId {
                        crate_id,
                        local_def: enc_def,
                    },
                    overlay,
                )
                && einfo.kind == DefKind::Impl
            {
                let hdr = parse_impl_header(&einfo.signature);
                if let Some((impl_segs, impl_global)) =
                    extract_head_path_from_type_str(&hdr.self_type_display)
                {
                    let res = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        None,
                        &impl_segs,
                        impl_global,
                        0,
                        overlay,
                    );
                    if res.is_empty() {
                        return ReceiverVerify::Unresolved;
                    }
                    let mut saw_unexpanded_alias = false;
                    for td in res {
                        let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        if self.self_type_def_matches(
                            concrete, expected.0, expected.1, expected.2, overlay,
                        ) {
                            return ReceiverVerify::Matched;
                        }
                        if self.resolver.def_kind(concrete, overlay) == Some(DefKind::TypeAlias) {
                            saw_unexpanded_alias = true;
                        }
                    }
                    return if saw_unexpanded_alias {
                        ReceiverVerify::Unresolved
                    } else {
                        ReceiverVerify::Mismatched
                    };
                }
            }
            return ReceiverVerify::Unresolved;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return ReceiverVerify::Unresolved;
        };
        let resolved_types = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            segs,
            is_global,
            0,
            overlay,
        );
        if resolved_types.is_empty() {
            if self.path_is_provably_other_crate(
                VerifyScope {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                segs,
                is_global,
                target_crate,
            ) {
                return ReceiverVerify::Mismatched;
            }
            return ReceiverVerify::Unresolved;
        }
        for td in resolved_types {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            if self.resolver.def_kind(concrete, overlay) == Some(DefKind::TypeAlias) {
                return ReceiverVerify::Unresolved;
            }
        }
        ReceiverVerify::Mismatched
    }

    pub(super) fn qualifier_matches_self_type(
        &self,
        site: VerifySite<'_>,
        path: (&[&str], bool),
        expected: (Option<GlobalDefId>, &str, u16),
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let (segs, is_global) = path;
        let (target_ty_opt, expected_qual, target_crate) = expected;
        if segs.len() == 1 && !is_global && segs[0] == "Self" {
            // Verify enclosing impl's self type matches `expected_qual` (unwrapping type aliases
            // like `type A = S; impl A { Self::make() }`, and falling back to lexical header scan
            // for inactive `#[cfg]` / macro-wrapped impl blocks like `named_pipe.rs`).
            if let Some((from_mod, inline_path, Some(enc_def))) =
                self.scope_context_at(crate_id, file_id, byte_off, overlay)
                && let Some(einfo) = self.resolver.def_info(
                    GlobalDefId {
                        crate_id,
                        local_def: enc_def,
                    },
                    overlay,
                )
                && einfo.kind == DefKind::Impl
            {
                let hdr = parse_impl_header(&einfo.signature);
                if hdr.self_type_head.is_empty() || hdr.self_type_head == expected_qual {
                    return true;
                }
                if let Some((impl_segs, impl_global)) =
                    extract_head_path_from_type_str(&hdr.self_type_display)
                {
                    let res = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        None,
                        &impl_segs,
                        impl_global,
                        0,
                        overlay,
                    );
                    for td in res {
                        let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        if self.self_type_def_matches(
                            concrete,
                            target_ty_opt,
                            expected_qual,
                            target_crate,
                            overlay,
                        ) {
                            return true;
                        }
                    }
                }
                return false;
            }
            if let Some((is_impl, hdr_str)) =
                find_enclosing_impl_or_trait_header_in_src(src, byte_off as usize)
            {
                if is_impl {
                    let hdr = parse_impl_header(hdr_str);
                    if !hdr.self_type_head.is_empty() && !expected_qual.is_empty() {
                        return hdr.self_type_head == expected_qual;
                    }
                } else {
                    return false;
                }
            }
            return false;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return segs.last() == Some(&expected_qual);
        };
        let resolved_types = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            segs,
            is_global,
            0,
            overlay,
        );
        if resolved_types.is_empty() {
            if segs.len() == 1 && !is_global {
                let alias_name = strip_raw_ident(segs[0]);
                for (orig_path, orig_global) in
                    paths::find_local_use_aliases_in_src(src, alias_name)
                {
                    let orig_refs: Vec<&str> = orig_path.iter().map(String::as_str).collect();
                    let alias_res = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        &orig_refs,
                        orig_global,
                        0,
                        overlay,
                    );
                    for td in alias_res {
                        let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        if self.self_type_def_matches(
                            concrete,
                            target_ty_opt,
                            expected_qual,
                            target_crate,
                            overlay,
                        ) {
                            return true;
                        }
                    }
                }
            }
            if segs.last() != Some(&expected_qual) {
                return false;
            }
            if self.path_is_provably_other_crate(
                VerifyScope {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                segs,
                is_global,
                target_crate,
            ) {
                return false;
            }
            let target_is_std = matches!(
                self.world.crate_name(target_crate),
                "std" | "core" | "alloc"
            );
            if let Some(&first) = segs.first()
                && src_explicitly_imports_from_std(src, strip_raw_ident(first), target_is_std)
            {
                return false;
            }
            return true;
        }
        for td in resolved_types {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            if self.self_type_def_matches(
                concrete,
                target_ty_opt,
                expected_qual,
                target_crate,
                overlay,
            ) {
                return true;
            }
            // Handle generic type-alias chains like `type Itself<T> = T; type Baz = Itself<crate::Foo>;`
            // where single-step `unwrap_type_alias_with_overlay` stops at the generic alias `Itself`.
            if self.resolver.def_kind(td, overlay) == Some(DefKind::TypeAlias) {
                let ty_expr =
                    TypeExpr::from_path(segs.iter().map(|s| (*s).to_owned()).collect(), is_global);
                let adts = self.normalize_type_expr_to_adts(
                    VerifyScope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        overlay,
                    },
                    &ty_expr,
                    0,
                );
                if adts.into_iter().any(|c| {
                    self.self_type_def_matches(
                        c,
                        target_ty_opt,
                        expected_qual,
                        target_crate,
                        overlay,
                    )
                }) {
                    return true;
                }
            }
        }
        false
    }

    /// Resolve enclosing `impl`'s self `TypeExpr` at `byte_off` (shard/overlay first, lexical fallback).
    fn enclosing_impl_self_type_expr(
        &self,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_off: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<TypeExpr> {
        if let Some((_, _, Some(enc_def))) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
            && let Some(einfo) = self.resolver.def_info(
                GlobalDefId {
                    crate_id,
                    local_def: enc_def,
                },
                overlay,
            )
            && einfo.kind == DefKind::Impl
            && let Some(sty) = parse_full_impl(&einfo.signature).self_ty
        {
            return Some(sty);
        }
        find_enclosing_impl_or_trait_header_in_src(src, byte_off as usize)
            .and_then(|(is_impl, hdr)| is_impl.then(|| parse_full_impl(hdr).self_ty)?)
    }

    /// Project a struct/union field (`.field`) or zero-arg inherent method (`.method()`)
    /// across a `TypeExpr` (peeling refs & smart pointers).
    fn project_member_on_type_expr(
        &self,
        ty: &TypeExpr,
        cur_crate: u16,
        cur_mod: u32,
        inline_path: &[String],
        seg: DotChainSeg<'_>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<(TypeExpr, u16, u32)> {
        let peeled = ty.peel_smart_ptr();
        let (eff_crate, eff_mod, eff_inline): (u16, u32, &[String]) = match peeled.origin {
            Some((oc, om)) => (oc, om, &[]),
            None => (cur_crate, cur_mod, inline_path),
        };
        let adts = self.normalize_type_expr_to_adts(
            VerifyScope {
                crate_id: eff_crate,
                from_mod: eff_mod,
                inline_path: eff_inline,
                enclosing_item: None,
                overlay,
            },
            peeled,
            0,
        );
        for adt in adts {
            let Some(ainfo) = self.resolver.def_info(adt, overlay) else {
                continue;
            };
            if !seg.is_call {
                if !matches!(ainfo.kind, DefKind::Struct | DefKind::Union) {
                    continue;
                }
                if let Some(fdef) =
                    self.find_child_def_by_name(adt, DefKind::Field, seg.name, overlay)
                    && let Some(finfo) = self.resolver.def_info(fdef, overlay)
                    && let Some(mut fty) = parse_field_type(&finfo.signature)
                {
                    fty.origin.get_or_insert((adt.crate_id, ainfo.owner_mod));
                    return Some((fty, adt.crate_id, ainfo.owner_mod));
                }
                continue;
            }
            // Zero-arg inherent method call `.method()`: look up inherent impls on `adt`.
            let adt_head = strip_raw_ident(&ainfo.name);
            if adt_head.is_empty() {
                continue;
            }
            let mut cand_impls: Vec<GlobalDefId> = Vec::new();
            if let Some(ov) = overlay {
                for of in ov.all_files() {
                    if of.crate_id != adt.crate_id {
                        continue;
                    }
                    for imp in &of.impls {
                        if imp.is_inherent && strip_raw_ident(&imp.self_type_head) == adt_head {
                            cand_impls.push(of.global_def_id(imp.overlay_def_idx));
                        }
                    }
                }
            }
            for rec in self.world.impls_for_self_ty(hash64_str(adt_head)) {
                if rec.trait_key != 0 {
                    continue;
                }
                let cid = rec.crate_idx();
                if cid == adt.crate_id && self.world.is_cfg_active(cid, rec.cfg_id()) {
                    cand_impls.push(GlobalDefId {
                        crate_id: cid,
                        local_def: rec.local_def_id(),
                    });
                }
            }
            for imp_gid in cand_impls {
                if let Some(mdef) =
                    self.find_child_def_by_name(imp_gid, DefKind::Fn, seg.name, overlay)
                    && let Some(minfo) = self.resolver.def_info(mdef, overlay)
                    && let Some(mut rty) = parse_fn_sig(&minfo.signature).ret_ty
                {
                    // If the return type refers to an impl generic parameter (`impl<R> BufReader<R>`
                    // -> `Pin<&mut R>`) and `peeled` supplies concrete/renamed args (`BufReader<T>`),
                    // substitute the impl's type params into `rty` so downstream bound checks see `T`.
                    if !peeled.args.is_empty()
                        && let Some(iinfo) = self.resolver.def_info(imp_gid, overlay)
                        && let Some(ref iself) = parse_full_impl(&iinfo.signature).self_ty
                        && iself.args.len() == peeled.args.len()
                    {
                        let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                        for (pat_arg, actual_arg) in iself.args.iter().zip(peeled.args.iter()) {
                            if pat_arg.path.len() == 1 && pat_arg.args.is_empty() {
                                subst.insert(
                                    strip_raw_ident(&pat_arg.path[0]).to_owned(),
                                    actual_arg.clone(),
                                );
                            }
                        }
                        if !subst.is_empty() {
                            rty = rty.substitute_params(&subst);
                        }
                    }
                    rty.origin
                        .get_or_insert((imp_gid.crate_id, minfo.owner_mod));
                    return Some((rty, imp_gid.crate_id, minfo.owner_mod));
                }
            }
            // Transparent `Pin::as_mut()` / `Pin::as_ref()` pass-through when the receiver ADT
            // has no shadowing inherent `as_mut` method (e.g. `self.as_mut().get_pin_mut()`).
            if seg.name == "as_mut" {
                return Some((ty.clone(), cur_crate, cur_mod));
            }
        }
        None
    }

    /// Verify a concretely-projected receiver `TypeExpr` inside a macro TT against `meta`.
    fn verify_projected_receiver_type_against_meta(
        &self,
        recv_ty: &TypeExpr,
        scope: VerifyScope<'_>,
        site_loc: (u16, u16, Option<&str>, u32, Option<u32>),
        target: VerifyTarget<'_>,
    ) -> ReceiverVerify {
        let VerifyScope {
            crate_id: cur_crate,
            from_mod: cur_mod,
            inline_path,
            overlay,
            ..
        } = scope;
        let (site_crate, site_file, full_src, abs_byte_off, fn_body_start) = site_loc;
        let VerifyTarget {
            meta,
            target_id: tid,
        } = target;
        let peeled = recv_ty.peel_smart_ptr();
        let rhead = peeled.head_name().unwrap_or("");
        if rhead.is_empty() || rhead == "_" {
            return ReceiverVerify::Unresolved;
        }
        // Trait object (`&dyn Flag`) or `impl Trait` receiver inside an evaluating macro TT:
        // provably dispatches to the trait method declaration when the trait matches `meta`.
        if meta.is_trait_method
            && meta.target_is_trait_decl
            && (peeled.is_dyn_trait || peeled.is_impl_trait)
        {
            let segs: Vec<&str> = peeled.path.iter().map(String::as_str).collect();
            if !segs.is_empty() {
                if let Some((oc, om)) = peeled.origin {
                    let origin_defs = self.resolver.resolve_path_with_overlay(
                        oc,
                        om,
                        &[],
                        None,
                        &segs,
                        peeled.is_global,
                        0,
                        overlay,
                    );
                    if origin_defs.into_iter().any(|d| {
                        let c = self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
                        self.trait_def_matches(c, meta, overlay)
                    }) {
                        return ReceiverVerify::Matched;
                    }
                }
                if self.qualifier_matches_trait(
                    (site_crate, site_file, abs_byte_off),
                    (&segs, peeled.is_global),
                    (meta, tid.crate_id),
                    overlay,
                ) {
                    return ReceiverVerify::Matched;
                }
            }
            return ReceiverVerify::Unresolved;
        }
        let (eff_crate, eff_mod, eff_inline): (u16, u32, &[String]) = match peeled.origin {
            Some((oc, om)) => (oc, om, &[]),
            None => (cur_crate, cur_mod, inline_path),
        };
        let adts = self.normalize_type_expr_to_adts(
            VerifyScope {
                crate_id: eff_crate,
                from_mod: eff_mod,
                inline_path: eff_inline,
                enclosing_item: None,
                overlay,
            },
            peeled,
            0,
        );
        if meta.kind == DefKind::Field || meta.is_inherent_assoc {
            let target_ty = if meta.kind == DefKind::Field {
                meta.target_parent_def
            } else {
                meta.target_self_type_def
            };
            if !adts.is_empty() {
                let matched = adts.iter().any(|&c| {
                    self.self_type_def_matches(c, target_ty, &meta.qual, tid.crate_id, overlay)
                });
                return if matched {
                    ReceiverVerify::Matched
                } else {
                    ReceiverVerify::Mismatched
                };
            }
            if !meta.qual.is_empty() && rhead == meta.qual {
                return ReceiverVerify::Matched;
            }
            if rhead.len() > 1 && rhead != "Self" {
                return ReceiverVerify::Mismatched;
            }
            return ReceiverVerify::Unresolved;
        }
        if meta.is_trait_method {
            if !meta.target_is_trait_decl {
                if !adts.is_empty() {
                    let matched = adts.iter().any(|&c| {
                        self.self_type_def_matches(
                            c,
                            meta.target_self_type_def,
                            &meta.target_self_qual,
                            tid.crate_id,
                            overlay,
                        )
                    });
                    return if matched {
                        ReceiverVerify::Matched
                    } else {
                        ReceiverVerify::Mismatched
                    };
                }
                if !meta.target_self_qual.is_empty() && rhead == meta.target_self_qual {
                    return ReceiverVerify::Matched;
                }
            } else if !adts.is_empty() {
                // Concrete ADT receiver (`codec.decode(buf)`, `matcher.find_at(...)`) inside an
                // evaluating macro TT when searching for references to `trait T { fn m }`:
                // consistent with non-macro `verify_method_call_hit`, match ONLY when the ADT
                // has NO shadowing inherent method named `meta.name` AND actually implements
                // `meta.target_trait_def` (zero false positives on unrelated structs!).
                let world = self.resolver.world();
                let mut matched_impl = false;
                let mut shadowed_inherent = false;
                for &adt in &adts {
                    let Some(adt_info) = self.resolver.def_info(adt, overlay) else {
                        continue;
                    };
                    let adt_fp = hash64_str(&adt_info.name);
                    // Check for a shadowing inherent method with the same name on `adt`.
                    let has_inherent = world.impls_for_self_ty(adt_fp).iter().any(|rec| {
                        if rec.trait_key != 0 {
                            return false;
                        }
                        let icid = rec.crate_idx();
                        if !world.is_cfg_active(icid, rec.cfg_id()) {
                            return false;
                        }
                        let impl_gid = GlobalDefId {
                            crate_id: icid,
                            local_def: rec.local_def_id(),
                        };
                        let Some(iinfo) = self.resolver.def_info(impl_gid, overlay) else {
                            return false;
                        };
                        let hdr = parse_impl_header(&iinfo.signature);
                        if hdr.self_type_head != adt_info.name {
                            return false;
                        }
                        self.resolver
                            .direct_children_fast(impl_gid, overlay)
                            .into_iter()
                            .any(|ch| {
                                self.resolver.def_info(ch, overlay).is_some_and(|ci| {
                                    ci.kind == DefKind::Fn && ci.name == meta.ident
                                })
                            })
                    });
                    if has_inherent {
                        shadowed_inherent = true;
                        continue;
                    }
                    // Check for an active `impl TargetTrait for Adt` matching `meta.target_trait_def`.
                    let tkey = hash64_str(&meta.qual);
                    let has_trait_impl = world.impls_for_trait(tkey).iter().any(|rec| {
                        if rec.self_ty_fp != adt_fp {
                            return false;
                        }
                        let icid = rec.crate_idx();
                        if !world.is_cfg_active(icid, rec.cfg_id()) {
                            return false;
                        }
                        let impl_gid = GlobalDefId {
                            crate_id: icid,
                            local_def: rec.local_def_id(),
                        };
                        let Some(iinfo) = self.resolver.def_info(impl_gid, overlay) else {
                            return false;
                        };
                        let hdr = parse_impl_header(&iinfo.signature);
                        if hdr.self_type_head != adt_info.name {
                            return false;
                        }
                        let Some(ref tpath) = hdr.trait_path else {
                            return false;
                        };
                        let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                        let tdefs = self.resolver.resolve_path_with_overlay(
                            icid,
                            iinfo.owner_mod,
                            &[],
                            None,
                            &tsegs,
                            hdr.trait_is_global,
                            0,
                            overlay,
                        );
                        tdefs.into_iter().any(|td| {
                            let c = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                            self.trait_def_matches(c, meta, overlay)
                        })
                    });
                    if has_trait_impl {
                        matched_impl = true;
                        break;
                    }
                }
                if matched_impl {
                    return ReceiverVerify::Matched;
                }
                if shadowed_inherent {
                    return ReceiverVerify::Mismatched;
                }
            } else if adts.is_empty()
                && peeled.path.len() == 1
                && !peeled.is_global
                && peeled.args.is_empty()
                && let Some(fs) = full_src
            {
                // Generic type parameter (`T: Serialize`, `TK: DeserializeSeed`, `P: TypedValueParser`,
                // `R: AsyncRead`) inside an evaluating macro TT: check trait bounds on `rhead` in
                // enclosing `fn` and `impl`/`trait` headers. Concrete ADTs (`!adts.is_empty()`) are
                // intentionally excluded so concrete impl calls never match the trait declaration.
                let param_name = strip_raw_ident(rhead);
                let mut bound_paths: Vec<(Vec<String>, bool)> = Vec::new();
                if let Some(hdr) = find_enclosing_fn_header_in_src(
                    fs,
                    fn_body_start.unwrap_or(abs_byte_off) as usize,
                ) {
                    bound_paths.extend(extract_param_trait_bound_paths_from_sig(hdr, param_name));
                }
                if let Some((_, _, Some(enc_def))) =
                    self.scope_context_at(site_crate, site_file, abs_byte_off, overlay)
                    && let Some(einfo) = self.resolver.def_info(
                        GlobalDefId {
                            crate_id: site_crate,
                            local_def: enc_def,
                        },
                        overlay,
                    )
                    && matches!(einfo.kind, DefKind::Impl | DefKind::Trait)
                {
                    bound_paths.extend(extract_param_trait_bound_paths_from_sig(
                        &einfo.signature,
                        param_name,
                    ));
                } else if let Some((_, hdr)) =
                    find_enclosing_impl_or_trait_header_in_src(fs, abs_byte_off as usize)
                {
                    bound_paths.extend(extract_param_trait_bound_paths_from_sig(hdr, param_name));
                }
                for (bpath, bglobal) in bound_paths {
                    let bsegs: Vec<&str> = bpath.iter().map(String::as_str).collect();
                    if !bsegs.is_empty()
                        && self.qualifier_matches_trait(
                            (site_crate, site_file, abs_byte_off),
                            (&bsegs, bglobal),
                            (meta, tid.crate_id),
                            overlay,
                        )
                    {
                        return ReceiverVerify::Matched;
                    }
                }
            } else if adts.is_empty()
                && peeled.path.len() == 2
                && !peeled.is_global
                && let Some(fs) = full_src
            {
                // Associated type projection `S::SerializeStruct` / `Self::SerializeStruct` on a
                // bounded generic parameter or enclosing trait impl: check the trait's associated
                // type declaration bounds (`type SerializeStruct: SerializeStruct`).
                let base_param = strip_raw_ident(&peeled.path[0]);
                let assoc_name = strip_raw_ident(&peeled.path[1]);
                let mut bound_paths: Vec<(Vec<String>, bool)> = Vec::new();
                if let Some(hdr) = find_enclosing_fn_header_in_src(
                    fs,
                    fn_body_start.unwrap_or(abs_byte_off) as usize,
                ) {
                    bound_paths.extend(extract_param_trait_bound_paths_from_sig(hdr, base_param));
                }
                if let Some((_, _, Some(enc_def))) =
                    self.scope_context_at(site_crate, site_file, abs_byte_off, overlay)
                    && let Some(einfo) = self.resolver.def_info(
                        GlobalDefId {
                            crate_id: site_crate,
                            local_def: enc_def,
                        },
                        overlay,
                    )
                {
                    if matches!(einfo.kind, DefKind::Impl | DefKind::Trait) {
                        bound_paths.extend(extract_param_trait_bound_paths_from_sig(
                            &einfo.signature,
                            base_param,
                        ));
                    }
                    if base_param == "Self" && einfo.kind == DefKind::Impl {
                        let ihdr = parse_impl_header(&einfo.signature);
                        if let Some(tp) = ihdr.trait_path {
                            bound_paths.push((tp, ihdr.trait_is_global));
                        }
                    }
                }
                if let Some((from_mod, inline_p, enc)) =
                    self.scope_context_at(site_crate, site_file, abs_byte_off, overlay)
                {
                    // Walk bounded trait bounds AND their supertraits (e.g. `DB: DatabaseExt`,
                    // `trait DatabaseExt: Database`, `trait Database { type Column: Column; }`)
                    // up to depth 4 to locate `type <assoc_name>: <Bound>`.
                    let mut queue: std::collections::VecDeque<(GlobalDefId, u8)> =
                        std::collections::VecDeque::new();
                    let mut visited_traits: FxHashSet<GlobalDefId> = FxHashSet::default();
                    for (bpath, bglobal) in bound_paths {
                        let bsegs: Vec<&str> = bpath.iter().map(String::as_str).collect();
                        for tr_gid in self.resolver.resolve_path_with_overlay(
                            site_crate, from_mod, &inline_p, enc, &bsegs, bglobal, 0, overlay,
                        ) {
                            let tr_c = self
                                .resolver
                                .unwrap_type_alias_with_overlay(tr_gid, 0, overlay);
                            if self.resolver.def_kind(tr_c, overlay) == Some(DefKind::Trait)
                                && visited_traits.insert(tr_c)
                            {
                                queue.push_back((tr_c, 0));
                            }
                        }
                    }
                    while let Some((tr_c, depth)) = queue.pop_front() {
                        if let Some(a_gid) = self.find_child_def_by_name(
                            tr_c,
                            DefKind::TypeAlias,
                            assoc_name,
                            overlay,
                        ) && let Some(a_info) = self.resolver.def_info(a_gid, overlay)
                        {
                            for sb in crate::sig::parse_assoc_type_bounds(&a_info.signature) {
                                if !sb.trait_path.is_empty() {
                                    let bt_segs: Vec<&str> =
                                        sb.trait_path.iter().map(String::as_str).collect();
                                    let resolved = self.resolver.resolve_path_with_overlay(
                                        tr_c.crate_id,
                                        a_info.owner_mod,
                                        &[],
                                        None,
                                        &bt_segs,
                                        sb.is_global,
                                        0,
                                        overlay,
                                    );
                                    if resolved.into_iter().any(|d| {
                                        let c = self
                                            .resolver
                                            .unwrap_type_alias_with_overlay(d, 0, overlay);
                                        self.trait_def_matches(c, meta, overlay)
                                    }) {
                                        return ReceiverVerify::Matched;
                                    }
                                }
                            }
                        }
                        if depth < 4
                            && let Some(tinfo) = self.resolver.def_info(tr_c, overlay)
                        {
                            let thdr = crate::sig::parse_trait_header(&tinfo.signature);
                            let (tc, tm) =
                                self.resolver
                                    .origin_scope_for_def(tr_c, tinfo.owner_mod, overlay);
                            for sb in &thdr.super_bounds {
                                let ssegs: Vec<&str> =
                                    sb.trait_path.iter().map(String::as_str).collect();
                                if ssegs.is_empty() {
                                    continue;
                                }
                                for s_gid in self.resolver.resolve_path_with_overlay(
                                    tc,
                                    tm,
                                    &[],
                                    None,
                                    &ssegs,
                                    sb.is_global,
                                    0,
                                    overlay,
                                ) {
                                    let s_c = self
                                        .resolver
                                        .unwrap_type_alias_with_overlay(s_gid, 0, overlay);
                                    if self.resolver.def_kind(s_c, overlay) == Some(DefKind::Trait)
                                        && visited_traits.insert(s_c)
                                    {
                                        queue.push_back((s_c, depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ReceiverVerify::Unresolved
    }

    fn impl_matches_trait_gid(
        &self,
        imp_gid: GlobalDefId,
        imp_info: &crate::resolver::DefSummary,
        target_trait: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let hdr = parse_impl_header(&imp_info.signature);
        if let Some(ref tpath) = hdr.trait_path {
            let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
            let resolved = self.resolver.resolve_path_with_overlay(
                imp_gid.crate_id,
                imp_info.owner_mod,
                &[],
                None,
                &segs,
                hdr.trait_is_global,
                0,
                overlay,
            );
            if !resolved.is_empty() {
                return resolved.iter().any(|&d| {
                    let c = self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
                    self.def_matches_target(c, target_trait, overlay)
                });
            }
        }
        self.resolver
            .def_info(target_trait, overlay)
            .is_some_and(|ti| hdr.trait_head.as_deref() == Some(strip_raw_ident(&ti.name)))
    }

    /// Find a direct child def (`DefKind::Field`, `DefKind::TypeAlias`, `DefKind::Fn`, `DefKind::Const`)
    /// inside container `parent_gid` (checking live `DirtyOverlay` and indexed shard).
    pub(super) fn find_child_def_by_name(
        &self,
        parent_gid: GlobalDefId,
        kind: DefKind,
        name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<GlobalDefId> {
        let target_name = strip_raw_ident(name);
        if is_overlay_def(parent_gid.local_def) {
            let ov = overlay?;
            for of in ov.all_files() {
                if of.crate_id != parent_gid.crate_id {
                    continue;
                }
                for od in &of.defs {
                    if od.kind == kind
                        && od
                            .parent_overlay
                            .is_some_and(|p| of.global_def_id(p) == parent_gid)
                        && strip_raw_ident(&od.name) == target_name
                    {
                        return Some(of.global_def_id(od.idx));
                    }
                }
            }
            return None;
        }
        let shard = self.cache.get_shard(parent_gid.crate_id)?;
        let view = shard.view();
        let defs = view.defs();
        for child in self.resolver.direct_children_fast(parent_gid, overlay) {
            if child.crate_id != parent_gid.crate_id {
                continue;
            }
            if let Some(d) = defs.get(child.local_def as usize)
                && rsym_store::unpack_kind(d.kind_flags) == kind
                && strip_raw_ident(view.str_at(d.name_off)) == target_name
            {
                let (cfg_id, _) = view.def_sig(d);
                if self.world.is_cfg_active(parent_gid.crate_id, cfg_id) {
                    return Some(child);
                }
            }
        }
        None
    }

    /// Recursively normalize a `TypeExpr` through generic type aliases (`type IgnoreFirst<A, B> = B;`,
    /// `type Itself<T> = T; type Baz = Itself<crate::Foo>;`) to concrete ADT `GlobalDefId`s.
    fn normalize_type_expr_to_adts(
        &self,
        scope: VerifyScope<'_>,
        ty: &TypeExpr,
        depth: u8,
    ) -> Vec<GlobalDefId> {
        let VerifyScope {
            crate_id: cur_crate,
            from_mod: cur_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        if depth > 6 {
            return Vec::new();
        }
        let peeled = ty.peel_smart_ptr();
        if peeled.path.is_empty()
            || peeled.path[0] == "(tuple)"
            || peeled.path[0] == "()"
            || (peeled.path.len() == 1 && is_rust_primitive_type(&peeled.path[0]))
        {
            return Vec::new();
        }
        let (eff_crate, eff_mod, eff_inline, eff_enc): (u16, u32, &[String], Option<u32>) =
            match peeled.origin {
                Some((oc, om)) => (oc, om, &[], None),
                None => (cur_crate, cur_mod, inline_path, enclosing_item),
            };
        let segs: Vec<&str> = peeled.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            eff_crate,
            eff_mod,
            eff_inline,
            eff_enc,
            &segs,
            peeled.is_global,
            0,
            overlay,
        );
        let mut out = Vec::new();
        for td in resolved {
            let Some(info) = self.resolver.def_info(td, overlay) else {
                continue;
            };
            match info.kind {
                DefKind::Struct | DefKind::Enum | DefKind::Union => {
                    if !out.contains(&td) {
                        out.push(td);
                    }
                }
                DefKind::TypeAlias => {
                    if let Some((params, rhs)) = parse_type_alias_params_and_target(&info.signature)
                    {
                        let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                        for (pi, gp) in params.iter().enumerate() {
                            if let Some(arg) = peeled.args.get(pi) {
                                let mut stamped = arg.clone();
                                stamped.origin.get_or_insert((eff_crate, eff_mod));
                                subst.insert(gp.name.clone(), stamped);
                            } else if let Some(ref def_ty) = gp.default {
                                let mut stamped = def_ty.clone();
                                stamped.origin.get_or_insert((td.crate_id, info.owner_mod));
                                subst.insert(gp.name.clone(), stamped);
                            }
                        }
                        let mut inst_rhs = rhs.substitute_params(&subst);
                        if inst_rhs.origin.is_none() {
                            inst_rhs.origin = Some((td.crate_id, info.owner_mod));
                        }
                        for sub in self.normalize_type_expr_to_adts(
                            VerifyScope {
                                crate_id: td.crate_id,
                                from_mod: info.owner_mod,
                                inline_path: &[],
                                enclosing_item: None,
                                overlay,
                            },
                            &inst_rhs,
                            depth + 1,
                        ) {
                            if !out.contains(&sub) {
                                out.push(sub);
                            }
                        }
                    } else {
                        let c = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                        if c != td && !out.contains(&c) {
                            out.push(c);
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Structurally unify an impl self-type pattern (e.g. `(A, B)`, `Other`, `Foo`) against a
    /// concrete `TypeExpr` (e.g. `((), Foo)`, `super::b::Other`), recording generic param bindings.
    fn unify_impl_self_pattern(
        &self,
        pair: (&TypeExpr, &TypeExpr),
        pat_scope: (u16, u32, &FxHashSet<String>),
        conc_scope: VerifyScope<'_>,
        subst: &mut FxHashMap<String, TypeExpr>,
    ) -> bool {
        let (pat, concrete) = pair;
        let (pat_crate, pat_mod, pat_params) = pat_scope;
        let VerifyScope {
            crate_id: conc_crate,
            from_mod: conc_mod,
            overlay,
            ..
        } = conc_scope;
        if pat.path.len() == 1
            && !pat.is_global
            && pat.args.is_empty()
            && pat_params.contains(&pat.path[0])
        {
            let mut stamped = concrete.clone();
            stamped.origin.get_or_insert((conc_crate, conc_mod));
            if let Some(prev) = subst.get(&pat.path[0]) {
                return prev == &stamped;
            }
            subst.insert(pat.path[0].clone(), stamped);
            return true;
        }
        // Unit / tuple structural matching: `(A, B)` vs `((), Foo)`
        if pat.path.len() == 1 && pat.path[0] == "()" {
            return concrete.path.len() == 1 && concrete.path[0] == "()";
        }
        if pat.path.len() == 1 && pat.path[0] == "(tuple)" {
            if concrete.path.len() != 1
                || concrete.path[0] != "(tuple)"
                || pat.args.len() != concrete.args.len()
            {
                return false;
            }
            return pat
                .args
                .iter()
                .zip(&concrete.args)
                .all(|(p, c)| self.unify_impl_self_pattern((p, c), pat_scope, conc_scope, subst));
        }
        // Named ADT / primitive matching
        let pat_adts = self.normalize_type_expr_to_adts(
            VerifyScope {
                crate_id: pat_crate,
                from_mod: pat_mod,
                inline_path: &[],
                enclosing_item: None,
                overlay,
            },
            pat,
            0,
        );
        let conc_adts = self.normalize_type_expr_to_adts(conc_scope, concrete, 0);
        let head_ok = if !pat_adts.is_empty() && !conc_adts.is_empty() {
            pat_adts.iter().any(|&pa| {
                conc_adts
                    .iter()
                    .any(|&ca| self.def_matches_target(ca, pa, overlay))
            })
        } else {
            pat.head_name() == concrete.head_name()
        };
        if !head_ok || pat.args.len() != concrete.args.len() {
            return false;
        }
        pat.args
            .iter()
            .zip(&concrete.args)
            .all(|(p, c)| self.unify_impl_self_pattern((p, c), pat_scope, conc_scope, subst))
    }

    /// Resolve a UFCS qualifier expression — either `<TypeAlias<Foo, Self>>::new()` or an
    /// associated-type projection `<SelfTy as Trait>::Assoc::new()` — to concrete ADTs and check
    /// whether it matches `meta`'s target self type!
    fn resolve_ufcs_qualifier_to_self_type(
        &self,
        site: VerifySite<'_>,
        qual: &QualifierBefore<'_>,
        meta: &RefMeta,
        target_crate: u16,
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let Some(raw_self) = qual.ufcs_self_raw else {
            return false;
        };
        let Some(mut cur_ty) = parse_type_expr(raw_self) else {
            return false;
        };
        if let Some(enc_self) =
            self.enclosing_impl_self_type_expr(crate_id, file_id, src, byte_off, overlay)
        {
            cur_ty = cur_ty.substitute_self(&enc_self);
        }
        let (mut cur_crate, mut cur_mod, mut cur_inline, mut cur_enc) = self
            .scope_context_at(crate_id, file_id, byte_off, overlay)
            .map(|(m, ip, enc)| (crate_id, m, ip, enc))
            .unwrap_or((crate_id, MOD_ROOT, Vec::new(), None));

        // Direct UFCS `<IgnoreFirst<Foo, Self>>::new()` (no `::Assoc` projection tail).
        if qual.ufcs_proj_tail.is_empty() {
            let adts = self.normalize_type_expr_to_adts(
                VerifyScope {
                    crate_id: cur_crate,
                    from_mod: cur_mod,
                    inline_path: &cur_inline,
                    enclosing_item: cur_enc,
                    overlay,
                },
                &cur_ty,
                0,
            );
            return adts.into_iter().any(|c| {
                self.self_type_def_matches(
                    c,
                    meta.target_self_type_def,
                    &meta.qual,
                    target_crate,
                    overlay,
                )
            });
        }

        // Associated-type projection `<SelfTy as Trait>::Assoc::new()`!
        let Some((ref trait_segs, trait_is_global)) = qual.ufcs_trait else {
            return false;
        };
        let Some(&trait_head) = trait_segs.last() else {
            return false;
        };
        let resolved_traits = self.resolver.resolve_path_with_overlay(
            cur_crate,
            cur_mod,
            &cur_inline,
            cur_enc,
            trait_segs,
            trait_is_global,
            0,
            overlay,
        );
        let trait_gids: Vec<GlobalDefId> = resolved_traits
            .into_iter()
            .map(|d| self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay))
            .filter(|&d| self.resolver.def_kind(d, overlay) == Some(DefKind::Trait))
            .collect();

        // Collect candidate impls for `trait_head` from both live DirtyOverlay and `world.ridx`.
        let mut cand_impls: Vec<GlobalDefId> = Vec::new();
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                for imp in &of.impls {
                    if !imp.is_inherent
                        && imp.trait_head.as_deref() == Some(strip_raw_ident(trait_head))
                    {
                        cand_impls.push(of.global_def_id(imp.overlay_def_idx));
                    }
                }
            }
        }
        let tr_key = hash64_str(strip_raw_ident(trait_head));
        for &rec in self.world.impls_for_trait(tr_key) {
            let cid = rec.crate_idx();
            if self.world.is_cfg_active(cid, rec.cfg_id()) {
                cand_impls.push(GlobalDefId {
                    crate_id: cid,
                    local_def: rec.local_def_id(),
                });
            }
        }

        // Project the first associated type through a matching trait impl.
        let assoc_name = qual.ufcs_proj_tail[0];
        let mut projected: Vec<(TypeExpr, u16, u32)> = Vec::new();
        for imp_gid in cand_impls {
            let Some(iinfo) = self.resolver.def_info(imp_gid, overlay) else {
                continue;
            };
            if !trait_gids.is_empty()
                && !trait_gids
                    .iter()
                    .any(|&tg| self.impl_matches_trait_gid(imp_gid, &iinfo, tg, overlay))
            {
                continue;
            }
            let parsed = parse_full_impl(&iinfo.signature);
            let Some(ref pat_self) = parsed.self_ty else {
                continue;
            };
            let pat_params: FxHashSet<String> = parsed
                .generics
                .type_params
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
            if !self.unify_impl_self_pattern(
                (pat_self, &cur_ty),
                (imp_gid.crate_id, iinfo.owner_mod, &pat_params),
                VerifyScope {
                    crate_id: cur_crate,
                    from_mod: cur_mod,
                    inline_path: &cur_inline,
                    enclosing_item: cur_enc,
                    overlay,
                },
                &mut subst,
            ) {
                continue;
            }
            let Some(assoc_def) =
                self.find_child_def_by_name(imp_gid, DefKind::TypeAlias, assoc_name, overlay)
            else {
                continue;
            };
            let Some(ainfo) = self.resolver.def_info(assoc_def, overlay) else {
                continue;
            };
            let Some(rhs) = parse_type_alias_target(&ainfo.signature) else {
                continue;
            };
            let mut self_stamped = cur_ty.clone();
            self_stamped.origin.get_or_insert((cur_crate, cur_mod));
            subst.insert("Self".to_owned(), self_stamped);
            let mut inst = rhs.substitute_params(&subst);
            if inst.origin.is_none() {
                inst.origin = Some((imp_gid.crate_id, iinfo.owner_mod));
            }
            projected.push((inst, imp_gid.crate_id, iinfo.owner_mod));
        }

        // Check if any projected type normalizes to `meta`'s target self type.
        for (pty, pcrate, pmod) in projected {
            cur_crate = pcrate;
            cur_mod = pmod;
            cur_inline.clear();
            cur_enc = None;
            let adts = self.normalize_type_expr_to_adts(
                VerifyScope {
                    crate_id: cur_crate,
                    from_mod: cur_mod,
                    inline_path: &cur_inline,
                    enclosing_item: cur_enc,
                    overlay,
                },
                &pty,
                0,
            );
            if adts.into_iter().any(|c| {
                self.self_type_def_matches(
                    c,
                    meta.target_self_type_def,
                    &meta.qual,
                    target_crate,
                    overlay,
                )
            }) {
                return true;
            }
        }
        false
    }

    pub(super) fn qualifier_matches_trait(
        &self,
        loc: (u16, u16, u32),
        path: (&[&str], bool),
        expected: (&RefMeta, u16),
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let (crate_id, file_id, byte_off) = loc;
        let (segs, is_global) = path;
        let (meta, target_crate) = expected;
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return segs.last() == Some(&meta.qual.as_str());
        };
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            segs,
            is_global,
            0,
            overlay,
        );
        if resolved.is_empty() {
            if segs.last() != Some(&meta.qual.as_str()) {
                return false;
            }
            if self.path_is_provably_other_crate(
                VerifyScope {
                    crate_id,
                    from_mod,
                    inline_path: &inline_path,
                    enclosing_item: None,
                    overlay,
                },
                segs,
                is_global,
                target_crate,
            ) {
                return false;
            }
            return true;
        }
        for td in resolved {
            let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
            if self.trait_def_matches(concrete, meta, overlay) {
                return true;
            }
        }
        false
    }
}

/// Peel `[T]` / `&[T]` / `[T; N]` / `Vec<T>` / `VecDeque<T>` / `SmallVec<[T; N]>` to element type `T`
/// for indexed segments in macro dot-receiver chains (`d.columns()[0].name()`).
fn peel_indexed_elem_type(ty: &TypeExpr) -> Option<TypeExpr> {
    let peeled = ty.peel_smart_ptr();
    if peeled.is_array && !peeled.args.is_empty() {
        return Some(peeled.args[0].clone());
    }
    if let Some(head) = peeled.head_name()
        && !peeled.args.is_empty()
    {
        if matches!(head, "slice" | "Vec" | "VecDeque") {
            return Some(peeled.args[0].clone());
        }
        if head == "SmallVec" && peeled.args[0].is_array && !peeled.args[0].args.is_empty() {
            return Some(peeled.args[0].args[0].clone());
        }
    }
    None
}

/// Scan backwards from `rel_byte_off` in `src` (bounded to 4 KiB) for an enclosing typed closure
/// header `|..., [mut] var: Type, ...| { ... }` whose `{ ... }` body strictly encloses
/// `rel_byte_off`, and return `parse_type_expr(Type)`.
fn find_enclosing_typed_closure_param_ty(
    src: &str,
    rel_byte_off: usize,
    var_clean: &str,
) -> Option<TypeExpr> {
    let end = rel_byte_off.min(src.len());
    let lo = src.floor_char_boundary(end.saturating_sub(4096));
    let prefix = src.get(lo..end)?;
    let bytes = prefix.as_bytes();
    let mut brace_depth = 0i32;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b'}' => brace_depth += 1,
            b'{' => {
                if brace_depth > 0 {
                    brace_depth -= 1;
                    continue;
                }
                // Found an enclosing `{`! Check if immediately preceded by `|...|` (optional `-> Ret`).
                let before_brace = prefix[..i].trim_end();
                let pipe_close = before_brace.rfind('|')?;
                // Ensure nothing complex (like `;` or `{` or `}`) sits between closing `|` and `{`.
                let between = &before_brace[pipe_close + 1..];
                if between.contains([';', '{', '}']) {
                    continue;
                }
                // Reject `||` empty param list.
                if pipe_close > 0 && before_brace.as_bytes()[pipe_close - 1] == b'|' {
                    continue;
                }
                let Some(pipe_open) = before_brace[..pipe_close].rfind('|') else {
                    continue;
                };
                if pipe_open > 0 && before_brace.as_bytes()[pipe_open - 1] == b'|' {
                    continue;
                }
                let params_src = &before_brace[pipe_open + 1..pipe_close];
                if params_src.contains([';', '{', '}']) {
                    continue;
                }
                let parsed = parse_fn_sig(&format!("fn _({params_src})"));
                if let Some((_, ty)) = parsed
                    .params
                    .into_iter()
                    .find(|(pname, _)| strip_raw_ident(pname) == var_clean)
                {
                    return Some(ty);
                }
            }
            _ => {}
        }
    }
    None
}

type ConcreteFieldTyEntry = Option<(TypeExpr, u16, u32)>;

/// Ephemeral per-query cache for the 100%-sound zero-Tier-2 concrete receiver check fast-path
/// in Stage 2 `find_refs` (dropped as soon as `find_refs` finishes -> 0 retained RAM).
#[derive(Default)]
pub(in crate::refs) struct FastConcreteRejectCache {
    deref_cache: FxHashMap<GlobalDefId, bool>,
    impl_self_cache: FxHashMap<(u16, u32), Option<GlobalDefId>>,
    field_ty_cache: FxHashMap<(GlobalDefId, String), ConcreteFieldTyEntry>,
    /// Single-entry cache for the currently scanned function body (`O(1)` memory across workspace).
    last_body: Option<((u16, u16, u32), FnBodyLexSummary)>,
}

/// 100%-sound zero-Tier-2 verdict for a non-macro dot-member (`method_call` / dot `field`) hit
/// against a concrete non-sysroot ADT (`target_owner`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::refs) enum FastDotCheck {
    /// Receiver is mathematically proven to be bare/`&`/`&mut` `target_owner` (and `can_fast_accept`).
    Matched,
    /// Receiver is mathematically proven to be a concrete type whose Autoderef chain cannot reach `target_owner`.
    Mismatched,
    /// Uncertain / generic / unannotated / `Deref` wrapper / call receiver -> run full Tier 2.
    Unknown,
}

#[derive(Clone, Debug)]
enum FastLocalTy {
    /// Explicit type annotation from `let [mut] x: Ty = ...;`.
    Parsed(TypeExpr),
    /// Unambiguous std container constructor `let [mut] x = TyPath::ctor(...);` terminating at `;`.
    StdCtor { path: Vec<String>, is_global: bool },
    /// Unambiguous prelude `vec![...];` terminating at `;`.
    StdVecMacro,
}

#[derive(Clone, Debug)]
struct LocalBindingSpan {
    scope_start: u32,
    scope_end: u32,
    concrete_ty: Option<FastLocalTy>,
}

struct FnBodyLexSummary {
    /// Byte offset (relative to `body_str`) of the first real `fn` or `impl` keyword token.
    first_fn_or_impl: u32,
    /// Byte offset of the first real inner item / `use` keyword token.
    first_type_or_use: u32,
    /// Conservative local binding spans keyed by stripped identifier name.
    bindings: FxHashMap<String, Vec<LocalBindingSpan>>,
}

/// Pure-output / assertion / logging macros that NEVER introduce local bindings in the enclosing
/// scope; all other macro calls conservatively mark every contained identifier as potentially bound
/// (handling `tokio::pin!(x)`, `pin_mut!(x)`, custom binding macros, etc. with 0 silent misses).
fn is_non_binding_std_macro(name: &str) -> bool {
    crate::std_tables::std_format_macro_fmt_arg_index(name).is_some()
        || matches!(
            name,
            "vec"
                | "dbg"
                | "matches"
                | "concat"
                | "stringify"
                | "include_str"
                | "include_bytes"
                | "env"
                | "option_env"
                | "cfg"
                | "line"
                | "column"
                | "file"
                | "module_path"
                | "compile_error"
                | "trace"
                | "debug"
                | "info"
                | "warn"
                | "error"
        )
}

fn is_std_non_deref_container_name(name: &str) -> bool {
    matches!(
        name,
        "Vec"
            | "String"
            | "PathBuf"
            | "OsString"
            | "CString"
            | "HashMap"
            | "BTreeMap"
            | "HashSet"
            | "BTreeSet"
            | "VecDeque"
    )
}

impl FnBodyLexSummary {
    fn parse(body_str: &str) -> Self {
        let body_len = body_str.len() as u32;
        let lexed = LexedStr::new(Edition::Edition2021, body_str);
        // Collect non-trivia tokens once so comments and string literals are completely ignored.
        let mut toks: Vec<(SyntaxKind, u32, u32)> = Vec::with_capacity(lexed.len() / 2 + 4);
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if k.is_trivia() || k == SyntaxKind::EOF {
                continue;
            }
            let r = lexed.text_range(i);
            toks.push((k, r.start as u32, r.end as u32));
        }
        // Precompute matching closing byte offset for each `{` token.
        let mut close_brace_off: Vec<u32> = vec![body_len; toks.len()];
        let mut open_curly_stack: Vec<usize> = Vec::new();
        for (idx, &(k, _s, e)) in toks.iter().enumerate() {
            match k {
                SyntaxKind::L_CURLY => open_curly_stack.push(idx),
                SyntaxKind::R_CURLY => {
                    if let Some(open_idx) = open_curly_stack.pop() {
                        close_brace_off[open_idx] = e;
                    }
                }
                _ => {}
            }
        }

        let mut summary = Self {
            first_fn_or_impl: u32::MAX,
            first_type_or_use: u32::MAX,
            bindings: FxHashMap::default(),
        };

        let mut push_binding =
            |ident: &str, scope_start: u32, scope_end: u32, ty: Option<FastLocalTy>| {
                let clean = strip_raw_ident(ident);
                if clean.is_empty() || clean == "_" {
                    return;
                }
                summary
                    .bindings
                    .entry(clean.to_owned())
                    .or_default()
                    .push(LocalBindingSpan {
                        scope_start,
                        scope_end,
                        concrete_ty: ty,
                    });
            };

        let mut block_end_stack: Vec<u32> = vec![body_len];
        let mut arm_pat_start_stack: Vec<usize> = vec![0];
        let mut delim_depth_stack: Vec<u32> = vec![0];

        let mut i = 0usize;
        while i < toks.len() {
            let (k, s, _e) = toks[i];
            let cur_scope_end = *block_end_stack.last().unwrap_or(&body_len);
            match k {
                SyntaxKind::L_CURLY => {
                    block_end_stack.push(close_brace_off[i]);
                    arm_pat_start_stack.push(i + 1);
                    delim_depth_stack.push(0);
                }
                SyntaxKind::R_CURLY => {
                    if block_end_stack.len() > 1 {
                        block_end_stack.pop();
                        arm_pat_start_stack.pop();
                        delim_depth_stack.pop();
                    }
                    if let Some(top) = arm_pat_start_stack.last_mut() {
                        *top = i + 1;
                    }
                }
                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => {
                    if let Some(d) = delim_depth_stack.last_mut() {
                        *d = d.saturating_add(1);
                    }
                }
                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK => {
                    if let Some(d) = delim_depth_stack.last_mut() {
                        *d = d.saturating_sub(1);
                    }
                }
                SyntaxKind::SEMICOLON => {
                    if delim_depth_stack.last().copied().unwrap_or(0) == 0
                        && let Some(top) = arm_pat_start_stack.last_mut()
                    {
                        *top = i + 1;
                    }
                }
                SyntaxKind::COMMA => {
                    if delim_depth_stack.last().copied().unwrap_or(0) == 0
                        && let Some(top) = arm_pat_start_stack.last_mut()
                    {
                        *top = i + 1;
                    }
                }
                SyntaxKind::FAT_ARROW => {
                    // Record every identifier in the match-arm pattern before `=>` as shadowed
                    // for the remainder of the enclosing match block.
                    let pat_start = arm_pat_start_stack.last().copied().unwrap_or(0);
                    for &(pk, ps, pe) in &toks[pat_start..i] {
                        if pk == SyntaxKind::IDENT {
                            push_binding(
                                &body_str[ps as usize..pe as usize],
                                ps,
                                cur_scope_end,
                                None,
                            );
                        }
                    }
                    if let Some(top) = arm_pat_start_stack.last_mut() {
                        *top = i + 1;
                    }
                }
                SyntaxKind::FN_KW | SyntaxKind::IMPL_KW => {
                    summary.first_fn_or_impl = summary.first_fn_or_impl.min(s);
                    summary.first_type_or_use = summary.first_type_or_use.min(s);
                }
                SyntaxKind::STRUCT_KW
                | SyntaxKind::ENUM_KW
                | SyntaxKind::UNION_KW
                | SyntaxKind::TYPE_KW
                | SyntaxKind::TRAIT_KW
                | SyntaxKind::MOD_KW => {
                    summary.first_type_or_use = summary.first_type_or_use.min(s);
                }
                SyntaxKind::USE_KW => {
                    summary.first_type_or_use = summary.first_type_or_use.min(s);
                    let mut j = i + 1;
                    while j < toks.len() && toks[j].0 != SyntaxKind::SEMICOLON {
                        if toks[j].0 == SyntaxKind::IDENT {
                            push_binding(
                                &body_str[toks[j].1 as usize..toks[j].2 as usize],
                                s,
                                cur_scope_end,
                                None,
                            );
                        }
                        j += 1;
                    }
                }
                SyntaxKind::CONST_KW | SyntaxKind::STATIC_KW => {
                    let mut j = i + 1;
                    if j < toks.len() && toks[j].0 == SyntaxKind::MUT_KW {
                        j += 1;
                    }
                    if j < toks.len() && toks[j].0 == SyntaxKind::IDENT {
                        push_binding(
                            &body_str[toks[j].1 as usize..toks[j].2 as usize],
                            s,
                            cur_scope_end,
                            None,
                        );
                    }
                }
                SyntaxKind::FOR_KW => {
                    let mut j = i + 1;
                    let mut depth = 0i32;
                    while j < toks.len() {
                        match toks[j].0 {
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                depth += 1;
                            }
                            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                depth -= 1;
                            }
                            SyntaxKind::IN_KW if depth <= 0 => break,
                            SyntaxKind::IDENT => {
                                push_binding(
                                    &body_str[toks[j].1 as usize..toks[j].2 as usize],
                                    s,
                                    cur_scope_end,
                                    None,
                                );
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                }
                SyntaxKind::PIPE => {
                    // Closure parameter list `|...|` (exclude bitwise OR after value expressions).
                    let prev_k = i.checked_sub(1).map(|p| toks[p].0);
                    let can_start_closure = !matches!(
                        prev_k,
                        Some(
                            SyntaxKind::IDENT
                                | SyntaxKind::INT_NUMBER
                                | SyntaxKind::FLOAT_NUMBER
                                | SyntaxKind::CHAR
                                | SyntaxKind::STRING
                                | SyntaxKind::BYTE_STRING
                                | SyntaxKind::TRUE_KW
                                | SyntaxKind::FALSE_KW
                                | SyntaxKind::SELF_KW
                                | SyntaxKind::R_PAREN
                                | SyntaxKind::R_BRACK
                                | SyntaxKind::QUESTION
                        )
                    );
                    if can_start_closure {
                        let mut j = i + 1;
                        let mut depth = 0i32;
                        let mut closed = false;
                        while j < toks.len() {
                            match toks[j].0 {
                                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_ANGLE => {
                                    depth += 1
                                }
                                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_ANGLE => {
                                    depth = (depth - 1).max(0)
                                }
                                SyntaxKind::PIPE if depth == 0 => {
                                    closed = true;
                                    break;
                                }
                                SyntaxKind::SEMICOLON
                                | SyntaxKind::L_CURLY
                                | SyntaxKind::R_CURLY
                                    if depth == 0 =>
                                {
                                    break;
                                }
                                _ => {}
                            }
                            j += 1;
                        }
                        if closed {
                            for &(pk, ps, pe) in &toks[i + 1..j] {
                                if pk == SyntaxKind::IDENT {
                                    push_binding(
                                        &body_str[ps as usize..pe as usize],
                                        s,
                                        cur_scope_end,
                                        None,
                                    );
                                }
                            }
                        }
                    }
                }
                SyntaxKind::IDENT
                    if i + 2 < toks.len()
                        && toks[i + 1].0 == SyntaxKind::BANG
                        && matches!(
                            toks[i + 2].0,
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY
                        ) =>
                {
                    let mac_name = strip_raw_ident(&body_str[s as usize..toks[i].2 as usize]);
                    if mac_name == "macro_rules" {
                        summary.first_type_or_use = summary.first_type_or_use.min(s);
                    }
                    if !is_non_binding_std_macro(mac_name) {
                        let mut j = i + 2;
                        let mut depth = 0i32;
                        while j < toks.len() {
                            match toks[j].0 {
                                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                    depth += 1
                                }
                                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                    depth -= 1;
                                    if depth <= 0 {
                                        break;
                                    }
                                }
                                SyntaxKind::IDENT => {
                                    push_binding(
                                        &body_str[toks[j].1 as usize..toks[j].2 as usize],
                                        s,
                                        cur_scope_end,
                                        None,
                                    );
                                }
                                _ => {}
                            }
                            j += 1;
                        }
                    }
                }
                SyntaxKind::LET_KW => {
                    let prev_k = i.checked_sub(1).map(|p| toks[p].0);
                    let is_cond_let = matches!(
                        prev_k,
                        Some(SyntaxKind::IF_KW | SyntaxKind::WHILE_KW | SyntaxKind::AMP2)
                    );
                    // Locate end of pattern (`:`, `=`, or `;` at depth 0).
                    let pat_start = i + 1;
                    let mut pat_end = pat_start;
                    let mut depth = 0i32;
                    while pat_end < toks.len() {
                        match toks[pat_end].0 {
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                depth += 1
                            }
                            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                if depth == 0 {
                                    break;
                                }
                                depth -= 1;
                            }
                            SyntaxKind::COLON | SyntaxKind::EQ | SyntaxKind::SEMICOLON
                                if depth == 0 =>
                            {
                                break;
                            }
                            _ => {}
                        }
                        pat_end += 1;
                    }
                    let pat_toks = &toks[pat_start..pat_end];
                    let simple_ident: Option<&str> = if !is_cond_let {
                        match pat_toks {
                            [(SyntaxKind::IDENT, ps, pe)] => {
                                Some(&body_str[*ps as usize..*pe as usize])
                            }
                            [(SyntaxKind::MUT_KW, _, _), (SyntaxKind::IDENT, ps, pe)] => {
                                Some(&body_str[*ps as usize..*pe as usize])
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };

                    // Find terminating `;` of this statement at depth 0 (only when simple_ident).
                    let mut resolved_fast: Option<(FastLocalTy, u32)> = None;
                    if let Some(_ident) = simple_ident
                        && pat_end < toks.len()
                    {
                        // Helper: find terminating `;` from `from_idx` at `{} () []` depth 0.
                        let find_stmt_semi = |from_idx: usize| -> Option<usize> {
                            let mut j = from_idx;
                            let mut d = 0i32;
                            while j < toks.len() {
                                match toks[j].0 {
                                    SyntaxKind::L_PAREN
                                    | SyntaxKind::L_BRACK
                                    | SyntaxKind::L_CURLY => d += 1,
                                    SyntaxKind::R_PAREN
                                    | SyntaxKind::R_BRACK
                                    | SyntaxKind::R_CURLY => {
                                        if d == 0 {
                                            return None;
                                        }
                                        d -= 1;
                                    }
                                    SyntaxKind::SEMICOLON if d == 0 => return Some(j),
                                    _ => {}
                                }
                                j += 1;
                            }
                            None
                        };
                        if toks[pat_end].0 == SyntaxKind::COLON {
                            // `let [mut] x: Ty = ...;`
                            let ty_start_idx = pat_end + 1;
                            let mut ty_end_idx = ty_start_idx;
                            let mut td = 0i32;
                            while ty_end_idx < toks.len() {
                                match toks[ty_end_idx].0 {
                                    SyntaxKind::L_ANGLE
                                    | SyntaxKind::L_PAREN
                                    | SyntaxKind::L_BRACK => td += 1,
                                    SyntaxKind::R_ANGLE
                                    | SyntaxKind::R_PAREN
                                    | SyntaxKind::R_BRACK => td = (td - 1).max(0),
                                    SyntaxKind::EQ | SyntaxKind::SEMICOLON if td == 0 => break,
                                    _ => {}
                                }
                                ty_end_idx += 1;
                            }
                            if ty_start_idx < ty_end_idx
                                && let Some(semi_idx) = find_stmt_semi(ty_end_idx)
                            {
                                let ty_slice = &body_str[toks[ty_start_idx].1 as usize
                                    ..toks[ty_end_idx - 1].2 as usize];
                                if let Some(ty) = parse_type_expr(ty_slice.trim()) {
                                    resolved_fast =
                                        Some((FastLocalTy::Parsed(ty), toks[semi_idx].2));
                                }
                            }
                        } else if toks[pat_end].0 == SyntaxKind::EQ
                            && let Some(semi_idx) = find_stmt_semi(pat_end + 1)
                        {
                            // `let [mut] x = <unambiguous std container ctor / vec!>;`
                            let rhs = &toks[pat_end + 1..semi_idx];
                            if let Some(fty) = parse_unambiguous_std_ctor_rhs(body_str, rhs) {
                                resolved_fast = Some((fty, toks[semi_idx].2));
                            }
                        }
                    }

                    if let (Some(ident), Some((fty, semi_end))) = (simple_ident, resolved_fast) {
                        // Conservative `None` inside its own RHS (`let x: Vec<u8> = make(x.iter());`),
                        // then concrete type strictly AFTER the terminating `;` until block close `}`.
                        push_binding(ident, s, semi_end, None);
                        if semi_end < cur_scope_end {
                            push_binding(ident, semi_end, cur_scope_end, Some(fty));
                        }
                    } else {
                        for &(pk, ps, pe) in pat_toks {
                            if pk == SyntaxKind::IDENT {
                                push_binding(
                                    &body_str[ps as usize..pe as usize],
                                    s,
                                    cur_scope_end,
                                    None,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
        summary
    }

    /// Look up the innermost active binding of `var` at relative byte offset `rel`.
    /// Returns:
    /// - `Some(Some(&FastLocalTy))`: provably bound to concrete local type (not shadowed).
    /// - `Some(None)`: shadowed / bound by an unknown local binding -> MUST bail out to Tier 2.
    /// - `None`: no local binding in scope at `rel` -> safe to check enclosing `fn` parameters.
    fn lookup_active_binding(&self, var: &str, rel: u32) -> Option<Option<&FastLocalTy>> {
        let spans = self.bindings.get(var)?;
        let mut best: Option<&LocalBindingSpan> = None;
        for sp in spans {
            if sp.scope_start <= rel && rel < sp.scope_end {
                match best {
                    None => best = Some(sp),
                    Some(prev)
                        if sp.scope_start > prev.scope_start
                            || (sp.scope_start == prev.scope_start && sp.concrete_ty.is_none()) =>
                    {
                        best = Some(sp);
                    }
                    _ => {}
                }
            }
        }
        best.map(|sp| sp.concrete_ty.as_ref())
    }
}

/// Recognize an unambiguous, self-contained std container initializer RHS terminating cleanly
/// right before `;` (zero chained `.foo()`, `?`, or `[i]` suffix):
/// - `vec![...]` / `vec!(...)` / `vec!{...}`
/// - `[::] Path::To::Container [::<...>] :: (new|with_capacity|default|with_capacity_and_hasher|from)(...)`
fn parse_unambiguous_std_ctor_rhs(
    body_str: &str,
    rhs: &[(SyntaxKind, u32, u32)],
) -> Option<FastLocalTy> {
    if rhs.len() < 4 {
        return None;
    }
    // 1. `vec![...]` / `vec!(...)` / `vec!{...}` where closing delimiter is the final token of RHS.
    if rhs[0].0 == SyntaxKind::IDENT
        && &body_str[rhs[0].1 as usize..rhs[0].2 as usize] == "vec"
        && rhs[1].0 == SyntaxKind::BANG
        && matches!(
            rhs[2].0,
            SyntaxKind::L_BRACK | SyntaxKind::L_PAREN | SyntaxKind::L_CURLY
        )
    {
        let mut d = 0i32;
        for (idx, &(k, _, _)) in rhs[2..].iter().enumerate() {
            match k {
                SyntaxKind::L_BRACK | SyntaxKind::L_PAREN | SyntaxKind::L_CURLY => d += 1,
                SyntaxKind::R_BRACK | SyntaxKind::R_PAREN | SyntaxKind::R_CURLY => {
                    d -= 1;
                    if d == 0 {
                        return (2 + idx + 1 == rhs.len()).then_some(FastLocalTy::StdVecMacro);
                    }
                }
                _ => {}
            }
        }
        return None;
    }
    // 2. `[::] seg (:: seg)* [::<...>] :: ctor ( ... )` ending right at `)`.
    if rhs.last()?.0 != SyntaxKind::R_PAREN {
        return None;
    }
    // Find matching `(` for the trailing `)`.
    let mut paren_depth = 0i32;
    let mut open_paren = None;
    for idx in (0..rhs.len()).rev() {
        match rhs[idx].0 {
            SyntaxKind::R_PAREN => paren_depth += 1,
            SyntaxKind::L_PAREN => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    open_paren = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let open_paren = open_paren?;
    if open_paren < 3 || rhs[open_paren - 1].0 != SyntaxKind::IDENT {
        return None;
    }
    let ctor_name =
        strip_raw_ident(&body_str[rhs[open_paren - 1].1 as usize..rhs[open_paren - 1].2 as usize]);
    if !matches!(
        ctor_name,
        "new" | "with_capacity" | "default" | "with_capacity_and_hasher" | "from"
    ) {
        return None;
    }
    if rhs[open_paren - 2].0 != SyntaxKind::COLON2 {
        return None;
    }
    let prefix_toks = &rhs[..open_paren - 2];
    if prefix_toks.is_empty() {
        return None;
    }
    let mut idx = 0usize;
    let is_global = if prefix_toks[0].0 == SyntaxKind::COLON2 {
        idx = 1;
        true
    } else {
        false
    };
    let mut path: Vec<String> = Vec::new();
    while idx < prefix_toks.len() {
        if prefix_toks[idx].0 != SyntaxKind::IDENT {
            return None;
        }
        path.push(
            strip_raw_ident(&body_str[prefix_toks[idx].1 as usize..prefix_toks[idx].2 as usize])
                .to_owned(),
        );
        idx += 1;
        if idx >= prefix_toks.len() {
            break;
        }
        if prefix_toks[idx].0 != SyntaxKind::COLON2 {
            return None;
        }
        idx += 1;
        if idx < prefix_toks.len() && prefix_toks[idx].0 == SyntaxKind::L_ANGLE {
            // Skip turbofish `::<...>` at the end of the type path.
            let mut ad = 0i32;
            while idx < prefix_toks.len() {
                match prefix_toks[idx].0 {
                    SyntaxKind::L_ANGLE => ad += 1,
                    SyntaxKind::R_ANGLE => {
                        ad -= 1;
                        if ad == 0 {
                            idx += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                idx += 1;
            }
            if ad != 0 || idx != prefix_toks.len() {
                return None;
            }
            break;
        }
    }
    if path.is_empty() {
        return None;
    }
    Some(FastLocalTy::StdCtor { path, is_global })
}

impl NavEngine {
    /// Returns `true` iff `def_gid` (a concrete `Struct`/`Enum`/`Union`) might implement
    /// `Deref` or `DerefMut` anywhere in `world` or `overlay`. Conservative (over-approximates
    /// by short type name so it is O(log N) with zero shard loads and never falsely claims no Deref).
    fn def_might_have_deref_impl(
        &self,
        def_gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        cache: &mut FastConcreteRejectCache,
    ) -> bool {
        if let Some(&cached) = cache.deref_cache.get(&def_gid) {
            return cached;
        }
        let res = (|| {
            let Some(info) = self.resolver.def_info(def_gid, overlay) else {
                return true;
            };
            if !matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                return true;
            }
            let head = strip_raw_ident(&info.name);
            if head.is_empty() {
                return true;
            }
            let deref_k = hash64_str("Deref");
            let deref_mut_k = hash64_str("DerefMut");
            if self
                .world
                .impls_for_self_ty(hash64_str(head))
                .iter()
                .any(|r| r.trait_key == deref_k || r.trait_key == deref_mut_k)
            {
                return true;
            }
            if let Some(ov) = overlay {
                for of in ov.all_files() {
                    if of.impls.iter().any(|imp| {
                        !imp.is_inherent
                            && imp.self_type_head == head
                            && matches!(imp.trait_head.as_deref(), Some("Deref" | "DerefMut"))
                    }) {
                        return true;
                    }
                }
            }
            false
        })();
        cache.deref_cache.insert(def_gid, res);
        res
    }

    /// Resolve the concrete `Struct`/`Enum`/`Union` `Self` type of an enclosing `DefKind::Impl`,
    /// returning `None` if generic/unresolved/alias-to-trait/ambiguous.
    fn resolve_impl_concrete_self_def(
        &self,
        crate_id: u16,
        impl_lid: u32,
        overlay: Option<&DirtyOverlay>,
        cache: &mut FastConcreteRejectCache,
    ) -> Option<GlobalDefId> {
        let key = (crate_id, impl_lid);
        if let Some(&cached) = cache.impl_self_cache.get(&key) {
            return cached;
        }
        let res = (|| {
            let imp_gid = GlobalDefId {
                crate_id,
                local_def: impl_lid,
            };
            let info = self.resolver.def_info(imp_gid, overlay)?;
            if info.kind != DefKind::Impl {
                return None;
            }
            let parsed = crate::sig::parse_full_impl(&info.signature);
            let sty = parsed.self_ty?;
            let mut unref = sty;
            unref.is_ref = false;
            unref.is_mut_ref = false;
            if unref.is_dyn_trait
                || unref.is_impl_trait
                || unref.is_raw_ptr
                || unref.path.is_empty()
            {
                return None;
            }
            let segs: Vec<&str> = unref.path.iter().map(String::as_str).collect();
            let resolved = self.resolver.resolve_path_with_overlay(
                crate_id,
                info.owner_mod,
                &[],
                None,
                &segs,
                unref.is_global,
                0,
                overlay,
            );
            if resolved.len() != 1 {
                return None;
            }
            let u = self
                .resolver
                .unwrap_type_alias_with_overlay(resolved[0], 0, overlay);
            let ui = self.resolver.def_info(u, overlay)?;
            matches!(ui.kind, DefKind::Struct | DefKind::Enum | DefKind::Union).then_some(u)
        })();
        cache.impl_self_cache.insert(key, res);
        res
    }

    /// Look up the declared `(TypeExpr, owner_crate, owner_mod)` of direct struct/union field
    /// `field_name` on concrete ADT `owner_def`.
    fn lookup_concrete_field_type(
        &self,
        owner_def: GlobalDefId,
        field_name: &str,
        overlay: Option<&DirtyOverlay>,
        cache: &mut FastConcreteRejectCache,
    ) -> Option<(TypeExpr, u16, u32)> {
        let key = (owner_def, field_name.to_owned());
        if let Some(cached) = cache.field_ty_cache.get(&key) {
            return cached.clone();
        }
        let res = (|| {
            let f_gid =
                self.find_child_def_by_name(owner_def, DefKind::Field, field_name, overlay)?;
            let f_info = self.resolver.def_info(f_gid, overlay)?;
            let (_, ty_raw) = f_info.signature.split_once(':')?;
            let ty = parse_type_expr(ty_raw.trim())?;
            let (oc, om) = self
                .resolver
                .origin_scope_for_def(owner_def, f_info.owner_mod, overlay);
            Some((ty, oc, om))
        })();
        cache.field_ty_cache.insert(key, res.clone());
        res
    }

    /// 100%-sound check: returns `true` ONLY when `ty` (interpreted in `(scope_crate, scope_mod,
    /// scope_inline)`) is provably a concrete type whose Autoderef chain CANNOT reach
    /// non-sysroot concrete ADT `target_owner`. Returns `false` on any ambiguity, generic param,
    /// unknown alias, or possible `Deref` impl.
    fn type_provably_cannot_reach_owner(
        &self,
        ty: &TypeExpr,
        scope: VerifyScope<'_>,
        target_owner: GlobalDefId,
        cache: &mut FastConcreteRejectCache,
        depth: u8,
    ) -> bool {
        let VerifyScope {
            crate_id: scope_crate,
            from_mod: scope_mod,
            inline_path: scope_inline,
            overlay,
            ..
        } = scope;
        if depth > 2 {
            return false;
        }
        let mut unref = ty.clone();
        unref.is_ref = false;
        unref.is_mut_ref = false;
        if unref.is_dyn_trait || unref.is_impl_trait || unref.is_raw_ptr {
            return false;
        }
        if unref.is_array
            || unref.is_slice()
            || unref.is_tuple()
            || unref.is_fn_ptr()
            || unref.is_closure()
        {
            return true;
        }
        if unref.path.is_empty() {
            return false;
        }
        // Single-letter uppercase unqualified names (`T`, `K`, `V`, `E`) are almost always generic
        // type parameters; never resolve them as module-level ADTs without a full `ParamEnv`.
        if unref.path.len() == 1
            && !unref.is_global
            && unref.path[0].len() == 1
            && unref.path[0].as_bytes()[0].is_ascii_uppercase()
        {
            return false;
        }
        if unref.path.len() == 1
            && !unref.is_global
            && crate::std_tables::is_stable_prim(unref.path[0].as_str())
        {
            return true;
        }
        let segs: Vec<&str> = unref.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            scope_crate,
            scope_mod,
            scope_inline,
            None,
            &segs,
            unref.is_global,
            0,
            overlay,
        );
        if resolved.len() != 1 {
            return false;
        }
        let u = self
            .resolver
            .unwrap_type_alias_with_overlay(resolved[0], 0, overlay);
        if u == target_owner {
            return false;
        }
        let Some(ui) = self.resolver.def_info(u, overlay) else {
            return false;
        };
        if !matches!(ui.kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
            return false;
        }
        let u_name = strip_raw_ident(&ui.name);
        if matches!(self.world.crate_name(u.crate_id), "core" | "alloc" | "std") {
            // Known std types whose Deref (if any) only targets `[T]`/`str`/`Path`/`OsStr`/`CStr`,
            // never a non-sysroot concrete workspace ADT.
            if is_std_non_deref_container_name(u_name)
                || matches!(
                    u_name,
                    "Option"
                        | "Result"
                        | "Range"
                        | "RangeInclusive"
                        | "Duration"
                        | "Instant"
                        | "SystemTime"
                        | "AtomicBool"
                        | "AtomicUsize"
                        | "AtomicU32"
                        | "AtomicU64"
                        | "AtomicI32"
                        | "AtomicI64"
                        | "PhantomData"
                )
            {
                return true;
            }
            if matches!(u_name, "Box" | "Arc" | "Rc" | "Pin") && unref.args.len() == 1 {
                return self.type_provably_cannot_reach_owner(
                    &unref.args[0],
                    scope,
                    target_owner,
                    cache,
                    depth + 1,
                );
            }
        }
        !self.def_might_have_deref_impl(u, overlay, cache)
    }

    /// Resolve `ty` uniquely (unwrapping `&`/`&mut` and type aliases) to a concrete non-Deref ADT
    /// `GlobalDefId`. Returns `None` on generics, primitives, aliases to traits, or possible `Deref`.
    fn resolve_concrete_non_deref_adt(
        &self,
        ty: &TypeExpr,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        overlay: Option<&DirtyOverlay>,
        cache: &mut FastConcreteRejectCache,
    ) -> Option<GlobalDefId> {
        let mut unref = ty.clone();
        unref.is_ref = false;
        unref.is_mut_ref = false;
        if unref.is_dyn_trait
            || unref.is_impl_trait
            || unref.is_raw_ptr
            || unref.is_array
            || unref.is_slice()
            || unref.is_tuple()
            || unref.is_fn_ptr()
            || unref.is_closure()
            || unref.path.is_empty()
        {
            return None;
        }
        if unref.path.len() == 1
            && !unref.is_global
            && unref.path[0].len() == 1
            && unref.path[0].as_bytes()[0].is_ascii_uppercase()
        {
            return None;
        }
        let segs: Vec<&str> = unref.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            scope_crate,
            scope_mod,
            scope_inline,
            None,
            &segs,
            unref.is_global,
            0,
            overlay,
        );
        if resolved.len() != 1 {
            return None;
        }
        let u = self
            .resolver
            .unwrap_type_alias_with_overlay(resolved[0], 0, overlay);
        if self.def_might_have_deref_impl(u, overlay, cache) {
            return None;
        }
        Some(u)
    }

    /// Peel one indexing operation (`x[i]`) ONLY for built-in slices/arrays and resolved std/smallvec
    /// contiguous containers (`Vec<T>`, `VecDeque<T>`, `SmallVec<[T; N]>`).
    fn peel_concrete_index_elem(
        &self,
        ty: &TypeExpr,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        overlay: Option<&DirtyOverlay>,
    ) -> Option<TypeExpr> {
        let mut unref = ty.clone();
        unref.is_ref = false;
        unref.is_mut_ref = false;
        if unref.is_dyn_trait || unref.is_impl_trait || unref.is_raw_ptr {
            return None;
        }
        if (unref.is_slice() || unref.is_array) && !unref.args.is_empty() {
            return Some(unref.args[0].clone());
        }
        if unref.path.is_empty() || unref.args.len() != 1 {
            return None;
        }
        let segs: Vec<&str> = unref.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            scope_crate,
            scope_mod,
            scope_inline,
            None,
            &segs,
            unref.is_global,
            0,
            overlay,
        );
        if resolved.len() != 1 {
            return None;
        }
        let u = self
            .resolver
            .unwrap_type_alias_with_overlay(resolved[0], 0, overlay);
        let ui = self.resolver.def_info(u, overlay)?;
        let uname = strip_raw_ident(&ui.name);
        let cname = self.world.crate_name(u.crate_id);
        if matches!(cname, "core" | "alloc" | "std") && matches!(uname, "Vec" | "VecDeque") {
            return Some(unref.args[0].clone());
        }
        if cname == "smallvec"
            && uname == "SmallVec"
            && unref.args[0].is_array
            && !unref.args[0].args.is_empty()
        {
            return Some(unref.args[0].args[0].clone());
        }
        None
    }

    /// Classify resolved receiver `(ty, scope_crate, scope_mod, scope_inline)` into `FastDotCheck`.
    /// Returns `Matched` ONLY when `can_fast_accept && !last_indexed` and bare/`&`/`&mut` `ty`
    /// resolves uniquely to `target_owner`; returns `Mismatched` ONLY when `ty` provably cannot
    /// reach `target_owner` via Autoderef; otherwise `Unknown` (fall through to Tier 2).
    fn classify_fast_dot_type(
        &self,
        ty: &TypeExpr,
        scope: VerifyScope<'_>,
        target_owner: GlobalDefId,
        flags: (bool, bool),
        cache: &mut FastConcreteRejectCache,
    ) -> FastDotCheck {
        let VerifyScope {
            crate_id: scope_crate,
            from_mod: scope_mod,
            inline_path: scope_inline,
            overlay,
            ..
        } = scope;
        let (can_fast_accept, last_indexed) = flags;
        if can_fast_accept && !last_indexed {
            let mut unref = ty.clone();
            unref.is_ref = false;
            unref.is_mut_ref = false;
            if !unref.is_dyn_trait
                && !unref.is_impl_trait
                && !unref.is_raw_ptr
                && !unref.is_array
                && !unref.is_slice()
                && !unref.is_tuple()
                && !unref.is_fn_ptr()
                && !unref.is_closure()
                && !unref.path.is_empty()
                && !(unref.path.len() == 1
                    && !unref.is_global
                    && unref.path[0].len() == 1
                    && unref.path[0].as_bytes()[0].is_ascii_uppercase())
            {
                let segs: Vec<&str> = unref.path.iter().map(String::as_str).collect();
                let resolved = self.resolver.resolve_path_with_overlay(
                    scope_crate,
                    scope_mod,
                    scope_inline,
                    None,
                    &segs,
                    unref.is_global,
                    0,
                    overlay,
                );
                if resolved.len() == 1
                    && self
                        .resolver
                        .unwrap_type_alias_with_overlay(resolved[0], 0, overlay)
                        == target_owner
                {
                    return FastDotCheck::Matched;
                }
            }
        }
        if self.type_provably_cannot_reach_owner(ty, scope, target_owner, cache, 0) {
            FastDotCheck::Mismatched
        } else {
            FastDotCheck::Unknown
        }
    }

    /// 100%-sound zero-Tier-2 fast-classification for non-macro dot-member (`method_call` / dot `field`)
    /// candidates when searching `find_refs` on a concrete non-sysroot ADT's field or inherent method.
    ///
    /// Returns `Matched` ONLY when `can_fast_accept` and receiver is mathematically proven to be
    /// bare/`&`/`&mut` `target_owner`; `Mismatched` ONLY when receiver is mathematically proven
    /// unable to reach `target_owner` via Autoderef; `Unknown` otherwise so full Tier 2 runs unchanged.
    pub(in crate::refs) fn try_fast_check_dot_member(
        &self,
        req: FastDotMemberReq<'_>,
        cache: &mut FastConcreteRejectCache,
    ) -> FastDotCheck {
        let FastDotMemberReq {
            crate_id,
            file_id,
            body_str,
            body_start,
            m_byte_off,
            file_src,
            target_owner,
            can_fast_accept,
            overlay,
        } = req;
        let rel = m_byte_off.saturating_sub(body_start) as usize;
        if rel == 0 || rel > body_str.len() {
            return FastDotCheck::Unknown;
        }
        let rel_u32 = rel as u32;
        let Some(chain) = crate::refs::scan::extract_dot_receiver_chain(body_str, rel) else {
            return FastDotCheck::Unknown;
        };
        if chain.is_empty() || chain.len() > 3 || chain.iter().any(|s| s.is_call) {
            return FastDotCheck::Unknown;
        }
        let last_indexed = chain.last().is_some_and(|s| s.indexed);
        let body_key = (crate_id, file_id, body_start);
        if cache.last_body.as_ref().is_none_or(|(k, _)| *k != body_key) {
            cache.last_body = Some((body_key, FnBodyLexSummary::parse(body_str)));
        }
        let Some((_, summary)) = cache.last_body.as_ref() else {
            return FastDotCheck::Unknown;
        };
        // Never attempt fast classification if an actual nested `fn` or `impl` keyword token precedes
        // the call (comments & string literals are completely ignored by `LexedStr`).
        if rel_u32 >= summary.first_fn_or_impl {
            return FastDotCheck::Unknown;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, m_byte_off, overlay)
        else {
            return FastDotCheck::Unknown;
        };

        let base_clean = strip_raw_ident(chain[0].name);
        let (mut cur_ty, mut cur_crate, mut cur_mod, mut cur_inline, start_idx): (
            TypeExpr,
            u16,
            u32,
            Vec<String>,
            usize,
        ) = if base_clean == "self" {
            if chain[0].indexed {
                return FastDotCheck::Unknown;
            }
            let Some(imp_lid) = enclosing_item else {
                return FastDotCheck::Unknown;
            };
            // Guard against arbitrary `self:` receivers (`self: Pin<&mut Self>`, `self: Box<Self>`,
            // `self: CustomSmartPtr<Self>`): verify the enclosing `fn` header uses standard `self`.
            let Some(fs) = file_src else {
                return FastDotCheck::Unknown;
            };
            let Some(fn_hdr) = find_enclosing_fn_header_in_src(fs, body_start as usize) else {
                return FastDotCheck::Unknown;
            };
            if fn_hdr.contains("self:") || fn_hdr.contains("self :") {
                return FastDotCheck::Unknown;
            }
            let Some(self_def) =
                self.resolve_impl_concrete_self_def(crate_id, imp_lid, overlay, cache)
            else {
                return FastDotCheck::Unknown;
            };
            if chain.len() == 1 {
                if self_def == target_owner {
                    return if can_fast_accept {
                        FastDotCheck::Matched
                    } else {
                        FastDotCheck::Unknown
                    };
                }
                return if self.def_might_have_deref_impl(self_def, overlay, cache) {
                    FastDotCheck::Unknown
                } else {
                    FastDotCheck::Mismatched
                };
            }
            if self.def_might_have_deref_impl(self_def, overlay, cache) {
                return FastDotCheck::Unknown;
            }
            let fld_name = strip_raw_ident(chain[1].name);
            let Some((mut fty, fc, fm)) =
                self.lookup_concrete_field_type(self_def, fld_name, overlay, cache)
            else {
                return FastDotCheck::Unknown;
            };
            if chain[1].indexed {
                let Some(elem) = self.peel_concrete_index_elem(&fty, fc, fm, &[], overlay) else {
                    return FastDotCheck::Unknown;
                };
                fty = elem;
            }
            (fty, fc, fm, Vec::new(), 2)
        } else {
            // Local/param types depend on module/prelude type resolution; bail out if an inner
            // `use` / `struct` / `type` / `macro_rules!` precedes the call.
            if rel_u32 >= summary.first_type_or_use {
                return FastDotCheck::Unknown;
            }
            match summary.lookup_active_binding(base_clean, rel_u32) {
                Some(Some(FastLocalTy::StdVecMacro)) => {
                    // Only valid for bare `v.member` when `vec` is NOT shadowed by a non-sysroot macro.
                    if chain.len() != 1 || chain[0].indexed {
                        return FastDotCheck::Unknown;
                    }
                    let vec_defs = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        None,
                        &["vec"],
                        false,
                        0,
                        overlay,
                    );
                    return if !vec_defs.iter().any(|&d| {
                        !matches!(self.world.crate_name(d.crate_id), "core" | "alloc" | "std")
                    }) {
                        FastDotCheck::Mismatched
                    } else {
                        FastDotCheck::Unknown
                    };
                }
                Some(Some(FastLocalTy::StdCtor { path, is_global })) => {
                    if chain.len() != 1 || chain[0].indexed {
                        return FastDotCheck::Unknown;
                    }
                    let segs: Vec<&str> = path.iter().map(String::as_str).collect();
                    let resolved = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        &inline_path,
                        None,
                        &segs,
                        *is_global,
                        0,
                        overlay,
                    );
                    if resolved.len() != 1 {
                        return FastDotCheck::Unknown;
                    }
                    let u = self
                        .resolver
                        .unwrap_type_alias_with_overlay(resolved[0], 0, overlay);
                    if u == target_owner {
                        return FastDotCheck::Unknown;
                    }
                    let Some(ui) = self.resolver.def_info(u, overlay) else {
                        return FastDotCheck::Unknown;
                    };
                    return if matches!(self.world.crate_name(u.crate_id), "core" | "alloc" | "std")
                        && is_std_non_deref_container_name(strip_raw_ident(&ui.name))
                    {
                        FastDotCheck::Mismatched
                    } else {
                        FastDotCheck::Unknown
                    };
                }
                Some(Some(FastLocalTy::Parsed(ty))) => {
                    (ty.clone(), crate_id, from_mod, inline_path, 1)
                }
                Some(None) => return FastDotCheck::Unknown,
                None => {
                    // No local binding in scope at `rel` -> check enclosing `fn` parameter list.
                    let Some(fs) = file_src else {
                        return FastDotCheck::Unknown;
                    };
                    let Some(fn_hdr) = find_enclosing_fn_header_in_src(fs, body_start as usize)
                    else {
                        return FastDotCheck::Unknown;
                    };
                    let parsed_fn = parse_fn_sig(fn_hdr);
                    let Some((_, ty)) = parsed_fn
                        .params
                        .into_iter()
                        .find(|(pname, _)| strip_raw_ident(pname) == base_clean)
                    else {
                        return FastDotCheck::Unknown;
                    };
                    (ty, crate_id, from_mod, inline_path, 1)
                }
            }
        };

        if start_idx == 1 && chain[0].indexed {
            let Some(elem) =
                self.peel_concrete_index_elem(&cur_ty, cur_crate, cur_mod, &cur_inline, overlay)
            else {
                return FastDotCheck::Unknown;
            };
            cur_ty = elem;
        }
        for seg in &chain[start_idx..] {
            let Some(adt_def) = self.resolve_concrete_non_deref_adt(
                &cur_ty,
                cur_crate,
                cur_mod,
                &cur_inline,
                overlay,
                cache,
            ) else {
                return FastDotCheck::Unknown;
            };
            let fld_name = strip_raw_ident(seg.name);
            let Some((next_ty, nc, nm)) =
                self.lookup_concrete_field_type(adt_def, fld_name, overlay, cache)
            else {
                return FastDotCheck::Unknown;
            };
            cur_ty = next_ty;
            cur_crate = nc;
            cur_mod = nm;
            cur_inline.clear();
            if seg.indexed {
                let Some(elem) =
                    self.peel_concrete_index_elem(&cur_ty, cur_crate, cur_mod, &[], overlay)
                else {
                    return FastDotCheck::Unknown;
                };
                cur_ty = elem;
            }
        }
        self.classify_fast_dot_type(
            &cur_ty,
            VerifyScope {
                crate_id: cur_crate,
                from_mod: cur_mod,
                inline_path: &cur_inline,
                enclosing_item: None,
                overlay,
            },
            target_owner,
            (can_fast_accept, last_indexed),
            cache,
        )
    }
}
