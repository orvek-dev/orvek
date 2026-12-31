//! Stage 2 associated-path, record-field, path-collision, and import/module verification.

use std::sync::Arc;

use rsym_parser::SyntaxKind;
use rsym_store::DefKind;

use crate::cursor::{CursorTarget, analyze_cursor_in_tree};
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::resolve_local_in_tree;
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{
    TypeExpr, parse_fn_sig, parse_full_impl, parse_impl_header, parse_type_expr, strip_raw_ident,
};
use crate::syntax_tree::SyntaxTree;
use crate::types::GlobalDefId;

use super::super::scan::{
    AliasBinding, RefMeta, ScannedRef, body_defines_local_item, body_has_conflicting_enum_glob,
    extract_head_path_from_type_str, extract_param_trait_bound_paths_from_sig,
    extract_qualifier_before, extract_src_import_paths_for_ident, find_enclosing_fn_header_in_src,
    find_enclosing_impl_or_trait_header_in_src, find_whole_ident_in_slice, is_common_std_name,
    is_likely_type_or_param, is_rust_primitive_type, is_shadowed_by_generic_param,
    prev_non_trivia_ends_with, span_starts_with_macro_call, src_explicitly_imports_from_std,
    src_may_glob_or_import_enum_variant,
};

use super::super::ReceiverVerify;
use super::{VerifyScope, VerifySite, VerifyTarget};

impl NavEngine {
    /// 3-valued companion to [`Self::verify_stage2_assoc_path_hit`] so unresolvable local
    /// aliases (e.g. `type A = S; A::make()`) produce `Unresolved` instead of a proven mismatch.
    pub(in crate::refs) fn verify_stage2_assoc_path_hit_verdict(
        &self,
        loc: (u16, &str, u32),
        target: VerifyTarget<'_>,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> ReceiverVerify {
        let (crate_id, file_path, byte_off) = loc;
        let Some(fsrc) = loc_cache.get_or_load(file_path).map(|(s, _)| Arc::clone(s)) else {
            return ReceiverVerify::Unresolved;
        };
        let Some(lfid) = self.local_file_id_for_path(crate_id, file_path) else {
            return ReceiverVerify::Unresolved;
        };
        let site = VerifySite {
            crate_id,
            file_id: lfid,
            src: &fsrc,
            byte_off,
            overlay,
        };
        if self.verify_stage2_assoc_path_in_src(site, target) {
            return ReceiverVerify::Matched;
        }
        // Distinguish proven mismatch from unresolvable local alias (`type A = S; A::make()`).
        let VerifyTarget { meta, target_id } = target;
        if meta.is_inherent_assoc
            && let Some(qual) = extract_qualifier_before(&fsrc, byte_off as usize)
            && qual.ufcs_trait.is_none()
            && qual.ufcs_proj_tail.is_empty()
            && let Some((segs, is_global)) = qual.path.as_ref()
        {
            return self.qualifier_matches_self_type_verdict(
                site,
                (segs, *is_global),
                (meta.target_self_type_def, &meta.qual, target_id.crate_id),
            );
        }
        ReceiverVerify::Mismatched
    }

    pub(in crate::refs) fn verify_stage2_assoc_path_hit(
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
        self.verify_stage2_assoc_path_in_src(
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

    /// Verify that a `ctx == "path"` reference to an inherent associated fn/method or
    /// trait method has a valid type/trait qualifier (including UFCS `<Type>::m` and
    /// `<Type as Trait>::m`) and does NOT belong to an unrelated module (`free_mod::m`) or type.
    pub(in crate::refs) fn verify_stage2_assoc_path_in_src(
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
        let Some(qual) = extract_qualifier_before(src, byte_off as usize) else {
            return false;
        };

        if meta.is_inherent_assoc {
            // Associated-type projection `<SelfTy as Trait>::Assoc::method` or generic UFCS
            // `<TypeAlias<Foo, Self>>::method`: normalize projection/alias to concrete ADT!
            if !qual.ufcs_proj_tail.is_empty() {
                return self.resolve_ufcs_qualifier_to_self_type(
                    site,
                    &qual,
                    meta,
                    target_id.crate_id,
                );
            }
            // Direct `<Type as Trait>::method` invokes a trait method, never an inherent associated fn!
            if qual.ufcs_trait.is_some() {
                return false;
            }
            if let Some((segs, is_global)) = qual.path.as_ref()
                && self.qualifier_matches_self_type(
                    site,
                    (segs, *is_global),
                    (meta.target_self_type_def, &meta.qual, target_id.crate_id),
                )
            {
                return true;
            }
            if qual.ufcs_self_raw.is_some() {
                if self.resolve_ufcs_qualifier_to_self_type(site, &qual, meta, target_id.crate_id) {
                    return true;
                }
                return qual.path.is_none() && meta.target_self_type_def.is_none();
            }
            return false;
        }

        if meta.is_trait_method {
            // UFCS `<SelfTy as Trait>::method`
            if let Some((trait_segs, trait_is_global)) = qual.ufcs_trait {
                if !self.qualifier_matches_trait(
                    (crate_id, file_id, byte_off),
                    (&trait_segs, trait_is_global),
                    (meta, target_id.crate_id),
                    overlay,
                ) {
                    return false;
                }
                if !meta.target_is_trait_decl
                    && let Some((self_segs, self_is_global)) = qual.path
                {
                    if self_segs.len() == 1 && !self_is_global && self_segs[0] == "Self" {
                        return self.qualifier_matches_self_type(
                            site,
                            (&self_segs, false),
                            (
                                meta.target_self_type_def,
                                &meta.target_self_qual,
                                target_id.crate_id,
                            ),
                        );
                    }
                    if let Some((from_mod, inline_path, enclosing_item)) =
                        self.scope_context_at(crate_id, file_id, byte_off, overlay)
                    {
                        let resolved = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            &self_segs,
                            self_is_global,
                            0,
                            overlay,
                        );
                        if !resolved.is_empty() {
                            return resolved.into_iter().any(|td| {
                                let concrete =
                                    self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                                self.self_type_def_matches(
                                    concrete,
                                    meta.target_self_type_def,
                                    &meta.target_self_qual,
                                    target_id.crate_id,
                                    overlay,
                                )
                            });
                        }
                        // Unresolved local concrete type (e.g. `<ArgChoice as ValueEnum>::value_variants()`
                        // inside a `#[test]` body): reject when its name disagrees with the concrete impl
                        // self type (`ColorChoice`) and is not a generic type parameter in scope.
                        if !meta.target_self_qual.is_empty()
                            && let Some(&last_seg) = self_segs.last()
                        {
                            let seg_clean = strip_raw_ident(last_seg);
                            let is_generic_param =
                                find_enclosing_fn_header_in_src(src, byte_off as usize)
                                    .is_some_and(|hdr| {
                                        parse_fn_sig(hdr)
                                            .generics
                                            .type_params
                                            .iter()
                                            .any(|p| strip_raw_ident(&p.name) == seg_clean)
                                    })
                                    || find_enclosing_impl_or_trait_header_in_src(
                                        src,
                                        byte_off as usize,
                                    )
                                    .is_some_and(
                                        |(is_impl, hdr)| {
                                            is_impl
                                                && parse_full_impl(hdr)
                                                    .generics
                                                    .type_params
                                                    .iter()
                                                    .any(|p| strip_raw_ident(&p.name) == seg_clean)
                                        },
                                    );
                            if seg_clean != meta.target_self_qual && !is_generic_param {
                                return false;
                            }
                        }
                    }
                } else if !meta.target_is_trait_decl
                    && qual.path.is_none()
                    && let Some(raw_self) = qual.ufcs_self_raw
                    && !meta.target_self_qual.is_empty()
                {
                    // Non-path UFCS self type (e.g. `<&[u8] as Decode<MySql>>::decode` vs
                    // `impl Decode<Postgres> for Vec<T>`): compare parsed self-type head
                    // against `meta.target_self_qual` (allowing generic params in scope).
                    let raw_head =
                        parse_type_expr(raw_self).and_then(|te| te.head_name().map(str::to_owned));
                    let matches_head = raw_head
                        .as_deref()
                        .is_some_and(|rh| strip_raw_ident(rh) == meta.target_self_qual);
                    if !matches_head {
                        let is_generic_param = raw_head.as_deref().is_some_and(|rh| {
                            let seg_clean = strip_raw_ident(rh);
                            find_enclosing_fn_header_in_src(src, byte_off as usize).is_some_and(
                                |hdr| {
                                    parse_fn_sig(hdr)
                                        .generics
                                        .type_params
                                        .iter()
                                        .any(|p| strip_raw_ident(&p.name) == seg_clean)
                                },
                            ) || find_enclosing_impl_or_trait_header_in_src(src, byte_off as usize)
                                .is_some_and(|(is_impl, hdr)| {
                                    is_impl
                                        && parse_full_impl(hdr)
                                            .generics
                                            .type_params
                                            .iter()
                                            .any(|p| strip_raw_ident(&p.name) == seg_clean)
                                })
                        });
                        if !is_generic_param {
                            return false;
                        }
                    }
                }
                return true;
            }

            // Non-`as` path `Qual::method` or `<Qual>::method`
            let Some((segs, is_global)) = qual.path else {
                if !meta.target_is_trait_decl
                    && let Some(raw_self) = qual.ufcs_self_raw
                    && !meta.target_self_qual.is_empty()
                {
                    let norm_raw: String =
                        raw_self.chars().filter(|c| !c.is_whitespace()).collect();
                    let norm_exp: String = meta
                        .target_self_qual
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    return norm_raw == norm_exp;
                }
                return meta.target_is_trait_decl || meta.target_self_type_def.is_none();
            };

            if segs.len() == 1 && !is_global && segs[0] == "Self" {
                let mut enc_info = self
                    .scope_context_at(crate_id, file_id, byte_off, overlay)
                    .and_then(|(_, _, enc)| enc)
                    .and_then(|enc_def| {
                        self.resolver
                            .def_info(
                                GlobalDefId {
                                    crate_id,
                                    local_def: enc_def,
                                },
                                overlay,
                            )
                            .map(|info| (enc_def, info))
                    });
                // When multiple `impl` blocks are expanded from the same pass-through macro
                // (e.g. `cfg_server! { impl Unpin for Server {} impl Dispatch for Server { ... } }`),
                // all of them share the macro's byte span so `scope_context_at` may pick a sibling
                // impl. Fall back to scanning the actual enclosing `impl ... {` header in `src`.
                if let Some((enc_def, ref einfo)) = enc_info
                    && einfo.kind == DefKind::Impl
                {
                    let gid = GlobalDefId {
                        crate_id,
                        local_def: enc_def,
                    };
                    let span_start = if is_overlay_def(enc_def) {
                        overlay
                            .and_then(|ov| ov.get_def(gid))
                            .map(|(_, od)| od.span_start)
                    } else {
                        self.cache.get_shard(crate_id).and_then(|sh| {
                            sh.view().defs().get(enc_def as usize).map(|d| d.span_start)
                        })
                    };
                    if let Some(bs) = span_start {
                        let s = (bs as usize).min(src.len());
                        let e = src.ceil_char_boundary(s.saturating_add(256).min(src.len()));
                        if src.get(s..e).is_some_and(span_starts_with_macro_call) {
                            enc_info = None;
                        }
                    }
                }
                if let Some((enc_def, einfo)) = enc_info {
                    if einfo.kind == DefKind::Trait {
                        if !meta.target_is_trait_decl {
                            return false;
                        }
                        return self.trait_def_matches(
                            GlobalDefId {
                                crate_id,
                                local_def: enc_def,
                            },
                            meta,
                            overlay,
                        );
                    }
                    if einfo.kind == DefKind::Impl {
                        let hdr = parse_impl_header(&einfo.signature);
                        if let Some(ref th) = hdr.trait_head {
                            let trait_matches = if let Some(ref tpath) = hdr.trait_path {
                                let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                                self.qualifier_matches_trait(
                                    (crate_id, file_id, byte_off),
                                    (&tsegs, hdr.trait_is_global),
                                    (meta, target_id.crate_id),
                                    overlay,
                                )
                            } else {
                                th == &meta.qual
                            };
                            if !trait_matches {
                                // Inside `impl OtherTrait for TargetSelfTy`, `Self::fn_name()` can
                                // still call an in-scope trait method on `TargetSelfTy` (e.g.
                                // `Self::value_variants()` inside `impl FromStr for ColorChoice`).
                                if !meta.target_is_trait_decl
                                    && meta.kind == DefKind::Fn
                                    && !meta.target_self_qual.is_empty()
                                    && hdr.self_type_head == meta.target_self_qual
                                {
                                    return true;
                                }
                                return false;
                            }
                            if !meta.target_is_trait_decl {
                                // When targeting a specific concrete `impl Trait<Args> for SelfTy` item,
                                // `Self::m` inside a DIFFERENT `impl Trait<OtherArgs> for SelfTy` block
                                // (e.g. `impl IrPrint<AliasTerm> for ArenaInterner` vs
                                // `impl IrPrint<AliasTy> for ArenaInterner`) refers to that enclosing
                                // impl's own method, not this target's impl!
                                if let Some(t_parent) = self
                                    .resolver
                                    .def_info(target_id, overlay)
                                    .and_then(|ti| ti.parent_def)
                                {
                                    let enc_gid = GlobalDefId {
                                        crate_id,
                                        local_def: enc_def,
                                    };
                                    if enc_gid != t_parent {
                                        let same_overlay_impl = self
                                            .def_matches_target(enc_gid, t_parent, overlay)
                                            && self
                                                .resolver
                                                .def_info(t_parent, overlay)
                                                .is_some_and(|tp| tp.signature == einfo.signature);
                                        if !same_overlay_impl {
                                            return false;
                                        }
                                    }
                                }
                                return hdr.self_type_head.is_empty()
                                    || meta.target_self_qual.is_empty()
                                    || hdr.self_type_head == meta.target_self_qual;
                            }
                            return true;
                        }
                        // Inherent `impl SelfTy`: never matches another concrete impl, and
                        // reject when `SelfTy` defines a shadowing enum variant (e.g. `Resettable::Value`).
                        if !meta.target_is_trait_decl {
                            return hdr.self_type_head.is_empty()
                                || meta.target_self_qual.is_empty()
                                || hdr.self_type_head == meta.target_self_qual;
                        }
                        if !hdr.self_type_head.is_empty()
                            && let Some((from_mod, inline_path, enc)) =
                                self.scope_context_at(crate_id, file_id, byte_off, overlay)
                        {
                            let self_defs = self.resolver.resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                &inline_path,
                                enc,
                                &[hdr.self_type_head.as_str()],
                                false,
                                0,
                                overlay,
                            );
                            if !self_defs.is_empty()
                                && self_defs.iter().all(|&td| {
                                    let c = self
                                        .resolver
                                        .unwrap_type_alias_with_overlay(td, 0, overlay);
                                    self.concrete_type_shadows_trait_item(c, meta, overlay)
                                })
                            {
                                return false;
                            }
                        }
                        return true;
                    }
                } else if let Some((is_impl, hdr_str)) =
                    find_enclosing_impl_or_trait_header_in_src(src, byte_off as usize)
                {
                    if is_impl {
                        let hdr = parse_impl_header(hdr_str);
                        if let Some(ref th) = hdr.trait_head {
                            let trait_matches = if let Some(ref tpath) = hdr.trait_path {
                                let tsegs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                                self.qualifier_matches_trait(
                                    (crate_id, file_id, byte_off),
                                    (&tsegs, hdr.trait_is_global),
                                    (meta, target_id.crate_id),
                                    overlay,
                                )
                            } else {
                                th == &meta.qual
                            };
                            if !trait_matches {
                                if !meta.target_is_trait_decl
                                    && meta.kind == DefKind::Fn
                                    && !meta.target_self_qual.is_empty()
                                    && hdr.self_type_head == meta.target_self_qual
                                {
                                    return true;
                                }
                                return false;
                            }
                        }
                        if !meta.target_is_trait_decl
                            && !hdr.self_type_head.is_empty()
                            && !meta.target_self_qual.is_empty()
                        {
                            return hdr.self_type_head == meta.target_self_qual;
                        }
                        return true;
                    }
                    // `trait Foo`: check trait name matches `meta.qual`.
                    return find_whole_ident_in_slice(hdr_str, &meta.qual).is_some();
                }
                return false;
            }

            let Some((from_mod, inline_path, enclosing_item)) =
                self.scope_context_at(crate_id, file_id, byte_off, overlay)
            else {
                return segs.last() == Some(&meta.qual.as_str())
                    || (meta.target_is_trait_decl
                        && segs.last().is_some_and(|s| is_likely_type_or_param(s)));
            };
            let resolved = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &segs,
                is_global,
                0,
                overlay,
            );
            if resolved.is_empty() {
                if self.path_is_provably_other_crate(
                    VerifyScope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item: None,
                        overlay,
                    },
                    &segs,
                    is_global,
                    target_id.crate_id,
                ) {
                    return false;
                }
                if !meta.target_is_trait_decl {
                    return !meta.target_self_qual.is_empty()
                        && segs.last() == Some(&meta.target_self_qual.as_str());
                }
                let Some(&last) = segs.last() else {
                    return false;
                };
                if !is_likely_type_or_param(last) {
                    return false;
                }
                if meta.kind == DefKind::TypeAlias && is_rust_primitive_type(last) {
                    return false;
                }
                if meta.kind == DefKind::TypeAlias
                    && segs.len() == 1
                    && !is_global
                    && body_defines_local_item(src, last, DefKind::Enum)
                {
                    return false;
                }
                if segs.len() == 1
                    && !is_global
                    && self.generic_param_bounds_contradict_trait(
                        site,
                        VerifyScope {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        last,
                        meta,
                    )
                {
                    return false;
                }
                return true;
            }
            for td in resolved {
                let concrete = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                let Some(info) = self.resolver.def_info(concrete, overlay) else {
                    continue;
                };
                match info.kind {
                    DefKind::Module => continue,
                    DefKind::Trait => {
                        if self.trait_def_matches(concrete, meta, overlay) {
                            if meta.target_is_trait_decl {
                                return true;
                            }
                            // Concrete `impl Trait for ConcreteTy { fn m }` must only match
                            // UFCS `Trait::m(...)` when the `Self`-typed argument statically
                            // resolves to `ConcreteTy` (never claiming `Measure::measure(&point, 1)`
                            // on `Scene::measure`, while recovering `Relate::relate(rel, a.args, b.args)`!).
                            let self_arg_idx = if meta.has_self {
                                Some(0usize)
                            } else {
                                self.resolver.def_info(target_id, overlay).and_then(|ti| {
                                    let sig = parse_fn_sig(&ti.signature);
                                    sig.params.iter().position(|(_, pty)| {
                                        pty.peel_smart_ptr().head_name() == Some("Self")
                                    })
                                })
                            };
                            if let Some(arg_idx) = self_arg_idx {
                                if self.verify_ufcs_arg_matches_self_type(site, arg_idx, target) {
                                    return true;
                                }
                            } else if self.verify_ufcs_expected_ret_matches_self_type(site, target)
                            {
                                return true;
                            }
                        }
                    }
                    DefKind::Struct | DefKind::Enum | DefKind::Union => {
                        if meta.target_is_trait_decl {
                            if self.concrete_type_shadows_trait_item(concrete, meta, overlay) {
                                continue;
                            }
                            return true;
                        }
                        if self.self_type_def_matches(
                            concrete,
                            meta.target_self_type_def,
                            &meta.target_self_qual,
                            target_id.crate_id,
                            overlay,
                        ) {
                            if !meta.has_self
                                && !self.verify_static_trait_impl_arg0_compat(
                                    crate_id, file_id, src, byte_off, target_id, overlay,
                                )
                            {
                                continue;
                            }
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            return false;
        }

        true
    }

    pub(in crate::refs) fn verify_stage2_record_field_hit(
        &self,
        loc: (u16, &str, u32),
        rp: (u32, u32),
        meta: &RefMeta,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> ReceiverVerify {
        let (crate_id, file_path, byte_off) = loc;
        let Some(fsrc) = loc_cache.get_or_load(file_path).map(|(s, _)| Arc::clone(s)) else {
            return ReceiverVerify::Unresolved;
        };
        let Some(lfid) = self.local_file_id_for_path(crate_id, file_path) else {
            return ReceiverVerify::Unresolved;
        };
        self.verify_stage2_record_field_in_src(
            VerifySite {
                crate_id,
                file_id: lfid,
                src: &fsrc,
                byte_off,
                overlay,
            },
            rp,
            meta,
        )
    }

    /// O-2: Verify that the enclosing `RECORD_PAT` or `RECORD_EXPR` path matches `meta.qual` /
    /// `meta.target_parent_def`, returning a 3-valued verdict so unresolvable local aliases
    /// (e.g. `type A = S; A { f: 1 }`) report `Unresolved` instead of a proven mismatch.
    pub(in crate::refs) fn verify_stage2_record_field_in_src(
        &self,
        site: VerifySite<'_>,
        rp: (u32, u32),
        meta: &RefMeta,
    ) -> ReceiverVerify {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let (rp_start, rp_end) = rp;
        if meta.qual.is_empty() && meta.target_parent_def.is_none() {
            return ReceiverVerify::Matched;
        }
        let Some(raw_path) = src
            .get(rp_start as usize..rp_end as usize)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return ReceiverVerify::Unresolved;
        };
        let Some((segs, is_global)) = extract_head_path_from_type_str(raw_path) else {
            return ReceiverVerify::Unresolved;
        };
        if segs.len() == 1 && !is_global && segs[0] == "Self" {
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
                if hdr.self_type_head.is_empty() || hdr.self_type_head == meta.qual {
                    return ReceiverVerify::Matched;
                }
                // Resolve `impl AliasForS` through type aliases before declaring a mismatch!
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
                    for td in res {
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
                return ReceiverVerify::Unresolved;
            }
            return ReceiverVerify::Unresolved;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return if segs.last() == Some(&meta.qual.as_str()) {
                ReceiverVerify::Matched
            } else {
                ReceiverVerify::Unresolved
            };
        };
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &segs,
            is_global,
            0,
            overlay,
        );
        if resolved.is_empty() {
            return if segs.last() == Some(&meta.qual.as_str()) {
                ReceiverVerify::Matched
            } else {
                ReceiverVerify::Unresolved
            };
        }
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
        ReceiverVerify::Mismatched
    }

    /// Zero-parse Stage 2 disambiguation for non-alias colliding-name hits.
    /// Uses O(1) reverse qualifier extraction + mmap shard `resolve_path_with_overlay` with
    /// ZERO `SyntaxTree` parsing and ZERO full-file loads on `pread` function bodies!
    /// Returns `Some(true)` to accept, `Some(false)` to reject, or `None` when a lazy
    /// `SyntaxTree` is genuinely required (aliases, nested `use a::{b, C}`, or unqualified
    /// value-namespace hits inside a function body that might be shadowed by a local).
    pub(in crate::refs) fn verify_stage2_collision_fast(
        &self,
        site: VerifySite<'_>,
        rel_byte_off: usize,
        m: &ScannedRef,
        target: VerifyTarget<'_>,
        in_fn_body: bool,
    ) -> Option<bool> {
        let VerifySite {
            crate_id,
            file_id,
            src: slice_src,
            byte_off: abs_byte_off,
            overlay,
        } = site;
        let VerifyTarget { meta, target_id } = target;
        if m.is_alias
            || m.in_nested_use
            || (matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) && m.ctx == "path")
        {
            return None;
        }
        if m.ctx == "macro"
            && slice_src
                .get(..rel_byte_off)
                .is_some_and(|pre| prev_non_trivia_ends_with(pre, "."))
        {
            return Some(false);
        }
        let (segs, is_global): (Vec<&str>, bool) =
            if let Some(qual) = extract_qualifier_before(slice_src, rel_byte_off) {
                // UFCS `<T as Trait>::Item` is always an associated item, never a top-level def.
                if qual.ufcs_trait.is_some() {
                    return Some(false);
                }
                let (mut qsegs, qglobal) = qual.path?;
                qsegs.push(meta.ident.as_str());
                (qsegs, qglobal)
            } else {
                let is_glob = slice_src
                    .get(..rel_byte_off)
                    .is_some_and(|pre| prev_non_trivia_ends_with(pre, "::"));
                (vec![meta.ident.as_str()], is_glob)
            };
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, abs_byte_off, overlay)
        else {
            return Some(!m.is_ident_pat);
        };
        let direct = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &segs,
            is_global,
            0,
            overlay,
        );
        if !direct.is_empty() {
            if !direct
                .iter()
                .any(|&d| self.def_matches_target(d, target_id, overlay))
            {
                return Some(false);
            }
            if m.is_ident_pat {
                return Some(true);
            }
            if segs.len() >= 2 || is_global {
                return Some(true);
            }
            if in_fn_body && meta.kind.is_value_ns() && m.ctx != "type" {
                return None;
            }
            if meta.kind.is_type_ns() && meta.ident.len() <= 2 {
                return None;
            }
            return Some(true);
        }
        if self.path_resolves_to_target_with_aliases(
            VerifyScope {
                crate_id,
                from_mod,
                inline_path: &inline_path,
                enclosing_item,
                overlay,
            },
            (&segs, is_global),
            target_id,
            &meta.aliases,
            4,
        ) {
            return Some(true);
        }
        // Bare `IDENT_PAT` (`match x { A => ... }`) must resolve to `target_id` in scope
        // (or via a lexically enclosing function-local `use Enum::*;` / `use Enum::Variant;`);
        // defer to AST-scoped verification when `slice_src` may have a function-local import.
        if m.is_ident_pat {
            if in_fn_body
                && meta.kind == DefKind::Variant
                && !body_has_conflicting_enum_glob(slice_src, &meta.qual)
                && body_imports_enum_variant(
                    slice_src,
                    &meta.qual,
                    &meta.ident,
                    self.enclosing_impl_matches_type(crate_id, enclosing_item, &meta.qual, overlay),
                )
            {
                return None;
            }
            return Some(false);
        }
        // Bare built-in attributes (`#[test]`, `#[main]`) never match an unimported
        // `#[proc_macro_attribute]` such as `tokio_macros::test`.
        if meta.is_proc_macro_attr && m.ctx == "attr" && segs.len() == 1 && !is_global {
            return Some(false);
        }
        if self.path_is_provably_other_crate(
            VerifyScope {
                crate_id,
                from_mod,
                inline_path: &inline_path,
                enclosing_item: None,
                overlay,
            },
            &segs,
            is_global,
            target_id.crate_id,
        ) {
            return Some(false);
        }
        let target_is_std = matches!(
            self.world.crate_name(target_id.crate_id),
            "std" | "core" | "alloc"
        );
        if let Some(&first) = segs.first()
            && !is_global
            && src_explicitly_imports_from_std(slice_src, strip_raw_ident(first), target_is_std)
        {
            return Some(false);
        }
        if !in_fn_body
            && !target_is_std
            && segs.len() == 1
            && !is_global
            && is_rust_std_prelude_name(strip_raw_ident(segs[0]))
        {
            let same_defining_mod = crate_id == target_id.crate_id
                && self
                    .resolver
                    .def_info(target_id, overlay)
                    .is_some_and(|ti| ti.owner_mod == from_mod);
            if !same_defining_mod
                && !src_has_explicit_or_glob_import_for(slice_src, strip_raw_ident(segs[0]))
            {
                return Some(false);
            }
        }
        if m.in_trait_position && !matches!(meta.kind, DefKind::Trait | DefKind::TypeAlias) {
            return Some(false);
        }
        if meta.kind == DefKind::Variant && segs.len() >= 2 {
            let prev = strip_raw_ident(segs[segs.len() - 2]);
            if prev != meta.qual && prev != "Self" {
                if in_fn_body && body_may_alias_enum(slice_src, prev, &meta.qual) {
                    return None;
                }
                return Some(false);
            }
        }
        // If `in_fn_body` is true and `first` is a common std/module name (`OsStr`, `HashMap`,
        // `thread`) or a qualified prefix (`segs.len() >= 2`, e.g. `thread::spawn`, `task::spawn`,
        // `stream::once`, `loom::thread::spawn`) whose `use` may live in an inactive-`#[cfg]`
        // enclosing module rather than `body_str`, defer to `verify_stage2_path_hit_in_tree`
        // which inspects full `file_src`.
        if in_fn_body
            && !is_global
            && let Some(&first) = segs.first()
            && (segs.len() >= 2 || is_common_std_name(strip_raw_ident(first)))
        {
            return None;
        }
        if meta.kind == DefKind::Variant {
            if segs.len() >= 2 {
                let prev = strip_raw_ident(segs[segs.len() - 2]);
                if prev != meta.qual && prev != "Self" {
                    return Some(false);
                }
            } else {
                if in_fn_body {
                    if body_has_conflicting_enum_glob(slice_src, &meta.qual) {
                        return Some(false);
                    }
                    // Defer unqualified unresolved variants inside fn bodies to full-file check
                    // so we verify `use ...::Enum::*` / `Enum::Variant` exists in file scope.
                    return None;
                }
                if !src_may_glob_or_import_enum_variant(slice_src, &meta.qual, &meta.ident) {
                    return Some(false);
                }
            }
        } else if segs.len() >= 2 {
            // Top-level non-variant items are never accessed through `Self::Item` or generic `T::Item`.
            let prev = strip_raw_ident(segs[segs.len() - 2]);
            let first = strip_raw_ident(segs[0]);
            if prev == "Self"
                || (!is_global && first == "Self")
                || (segs.len() == 2
                    && prev.len() == 1
                    && prev.chars().all(|c| c.is_ascii_uppercase()))
            {
                return Some(false);
            }
            let prefix = &segs[..segs.len() - 1];
            let pref_defs = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                prefix,
                is_global,
                0,
                overlay,
            );
            if !pref_defs.is_empty() {
                if pref_defs.iter().all(|&d| {
                    self.resolver.def_info(d, overlay).is_some_and(|i| {
                        matches!(
                            i.kind,
                            DefKind::Enum
                                | DefKind::Struct
                                | DefKind::Union
                                | DefKind::Trait
                                | DefKind::TypeAlias
                        )
                    })
                }) {
                    return Some(false);
                }
                if pref_defs.iter().all(|&d| {
                    self.resolver
                        .def_info(d, overlay)
                        .is_some_and(|i| i.kind == DefKind::Module)
                }) && !pref_defs.iter().any(|&pm| {
                    self.module_can_contain_or_reexport_target(pm, target_id, &meta.ident, overlay)
                }) {
                    return Some(false);
                }
            } else if !is_global
                && (is_likely_type_or_param(first) || is_likely_type_or_param(prev))
            {
                // Multi-letter generic type parameter projections (`Inner::Service`, `Outer::Service`,
                // `L1::Service`, `Req::Error`) cannot be disambiguated without inspecting the
                // enclosing `SyntaxTree`'s `GENERIC_PARAM_LIST`; defer to `verify_stage2_path_hit_in_tree`.
                return None;
            }
        } else if in_fn_body
            && !is_global
            && body_defines_local_item(slice_src, &meta.ident, meta.kind)
        {
            return Some(false);
        }
        // Inside a function body, an unresolved bare value-namespace identifier (like `split` in
        // `Self { inner: split }` or `state` for a unit struct `pub struct state;`) must check
        // local variable shadowing in `SyntaxTree`!
        if in_fn_body && segs.len() == 1 && !is_global && meta.kind.is_value_ns() && m.ctx != "type"
        {
            return None;
        }
        Some(true)
    }

    /// Verify that a candidate alias OR colliding-name path/type/import/macro token at `byte_off`
    /// genuinely resolves to `target_id` and is NOT a same-name struct/trait/variant/fn in another
    /// namespace, another definition (`DefName`), or shadowed by a local/generic parameter.
    pub(in crate::refs) fn verify_stage2_path_hit_in_tree(
        &self,
        tree: &SyntaxTree,
        site: VerifySite<'_>,
        target: VerifyTarget<'_>,
        flags: (bool, bool),
    ) -> bool {
        let VerifySite {
            crate_id,
            file_id,
            src,
            byte_off,
            overlay,
        } = site;
        let VerifyTarget { meta, target_id } = target;
        let (in_fn_body, is_alias) = flags;
        let fallback_tree;
        let eff_tree = if tree.find_token_at(byte_off).is_some() {
            tree
        } else {
            // Item-level `const`/`static` initializer skipped by `max_bodies = 0`: parse just this span.
            fallback_tree = SyntaxTree::build_for_offset(src, byte_off);
            &fallback_tree
        };
        let Some(tok_id) = eff_tree.find_token_at(byte_off) else {
            return !is_alias;
        };
        let tok = eff_tree.tokens[tok_id as usize];
        let tok_name = eff_tree.tok_text(src, tok_id);
        let analysis = analyze_cursor_in_tree(eff_tree, src, byte_off);
        let is_cursor_path = matches!(analysis.target, Some(CursorTarget::Path { .. }));

        let mut is_bare_unit_pat = false;
        let (segments, is_global): (Vec<String>, bool) = match analysis.target {
            Some(CursorTarget::UsePath {
                segments,
                is_global,
            })
            | Some(CursorTarget::MacroCall {
                segments,
                is_global,
            }) => (segments, is_global),
            Some(CursorTarget::Path {
                segments,
                is_global,
            }) => {
                if segments.len() == 1 && !is_global {
                    if in_fn_body && resolve_local_in_tree(eff_tree, src, byte_off).is_some() {
                        return false;
                    }
                    if is_shadowed_by_generic_param(eff_tree, src, tok_id, &segments[0], meta.kind)
                    {
                        return false;
                    }
                }
                (segments, is_global)
            }
            Some(
                CursorTarget::DefName { .. }
                | CursorTarget::MethodCall { .. }
                | CursorTarget::FieldAccess { .. }
                | CursorTarget::RecordField { .. },
            ) => return false,
            None => {
                // Bare unit enum variant or const pattern inside `match` / `if let` / `while let`
                // (e.g. `use self::ChunkedState::*; match *self { Extension => ..., EndLf => ... }`):
                // parser emits `IDENT_PAT { NAME { IDENT } }`, so `analyze_cursor_in_tree` returns `None`.
                let tok_ancs = eff_tree.ancestors(tok.parent);
                is_bare_unit_pat = matches!(meta.kind, DefKind::Variant | DefKind::Const)
                    && tok_ancs
                        .first()
                        .is_some_and(|&a| eff_tree.nodes[a as usize].kind == SyntaxKind::NAME)
                    && tok_ancs.get(1).is_some_and(|&a| {
                        eff_tree.nodes[a as usize].kind == SyntaxKind::IDENT_PAT
                            && !eff_tree.nodes[a as usize].children.iter().any(|ch| {
                                matches!(
                                    *ch,
                                    crate::syntax_tree::Child::Tok(kt)
                                        if matches!(
                                            eff_tree.tokens[kt as usize].kind,
                                            SyntaxKind::MUT_KW | SyntaxKind::REF_KW
                                        )
                                )
                            })
                    })
                    && tok_ancs.get(2).is_some_and(|&a| {
                        !matches!(
                            eff_tree.nodes[a as usize].kind,
                            SyntaxKind::LET_STMT | SyntaxKind::PARAM
                        )
                    });
                if is_bare_unit_pat {
                    (vec![tok_name.to_owned()], false)
                } else {
                    // Tokens inside macro `TOKEN_TREE`s (e.g. `assert_eq!(run_c(1), 2)`, `matches!(t, Thread::Vcpu)`):
                    let in_token_tree = tok_ancs
                        .iter()
                        .any(|&a| eff_tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE);
                    if !in_token_tree {
                        return false;
                    }
                    if src
                        .get(..byte_off as usize)
                        .is_some_and(|pre| prev_non_trivia_ends_with(pre, "."))
                    {
                        return false;
                    }
                    if let Some(qual) = extract_qualifier_before(src, byte_off as usize) {
                        if let Some((qsegs, qglobal)) = qual.path {
                            let mut full: Vec<String> =
                                qsegs.into_iter().map(str::to_owned).collect();
                            full.push(tok_name.to_owned());
                            (full, qglobal)
                        } else {
                            return false;
                        }
                    } else {
                        if in_fn_body && resolve_local_in_tree(eff_tree, src, byte_off).is_some() {
                            return false;
                        }
                        if is_shadowed_by_generic_param(eff_tree, src, tok_id, tok_name, meta.kind)
                        {
                            return false;
                        }
                        (vec![tok_name.to_owned()], false)
                    }
                }
            }
        };

        if segments.is_empty() {
            return false;
        }
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)
        else {
            return !is_alias;
        };
        let seg_refs: Vec<&str> = segments.iter().map(String::as_str).collect();

        // `use super::*;` / `super::foo` / `use self::foo;` inside inline or file modules.
        if meta.kind == DefKind::Module
            && !is_global
            && (seg_refs == ["super"] || seg_refs == ["self"])
        {
            let mods = self.resolve_container_modules(
                crate_id,
                from_mod,
                &inline_path,
                &seg_refs,
                false,
                overlay,
            );
            return mods
                .into_iter()
                .any(|(mc, mm)| mc == target_id.crate_id && mm == target_id.local_def);
        }

        let is_broken_macro_path =
            matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) && is_cursor_path;
        // Direct path resolution first: when `resolve_path_with_overlay` returns non-empty targets,
        // we know with certainty whether this site refers to `target_id` or a colliding symbol!
        let direct = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &seg_refs,
            is_global,
            0,
            overlay,
        );
        if is_broken_macro_path {
            // Broken-code macro call without `!` (`m1()`): accept ONLY if it resolves to
            // `target_id` and NO non-macro value/type item shares this path in scope!
            if direct.is_empty() {
                return false;
            }
            let has_non_macro = direct.iter().any(|&d| {
                self.resolver
                    .def_kind(d, overlay)
                    .is_some_and(|k| !matches!(k, DefKind::MacroRules | DefKind::MacroDef))
            });
            if has_non_macro {
                return false;
            }
            return direct
                .iter()
                .any(|&d| self.def_matches_target(d, target_id, overlay));
        }
        if !direct.is_empty() {
            return direct
                .iter()
                .any(|&d| self.def_matches_target(d, target_id, overlay));
        }
        if self.path_resolves_to_target_with_aliases(
            VerifyScope {
                crate_id,
                from_mod,
                inline_path: &inline_path,
                enclosing_item,
                overlay,
            },
            (&seg_refs, is_global),
            target_id,
            &meta.aliases,
            4,
        ) {
            return true;
        }
        if is_alias {
            if in_fn_body
                && !is_global
                && self.enclosing_blocks_alias_resolves_to_target(
                    (eff_tree, src, tok.parent),
                    VerifyScope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        overlay,
                    },
                    &seg_refs,
                    target_id,
                )
            {
                return true;
            }
            return false;
        }
        // Bare `IDENT_PAT` (`match x { A => ... }`) that did not resolve in module scope is only
        // a variant reference when a lexically enclosing block explicitly imports `Enum::*` /
        // `Enum::Variant` (never comments or sibling blocks!).
        if is_bare_unit_pat {
            if meta.kind == DefKind::Variant && in_fn_body {
                let self_ok =
                    self.enclosing_impl_matches_type(crate_id, enclosing_item, &meta.qual, overlay);
                return self.enclosing_blocks_import_enum_variant(
                    (eff_tree, src, tok.parent),
                    VerifyScope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        overlay,
                    },
                    (&meta.qual, &meta.ident),
                    target_id,
                    self_ok,
                );
            }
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
            &seg_refs,
            is_global,
            target_id.crate_id,
        ) {
            return false;
        }
        let target_is_std = matches!(
            self.world.crate_name(target_id.crate_id),
            "std" | "core" | "alloc"
        );
        if let Some(&first) = seg_refs.first()
            && !is_global
            && src_explicitly_imports_from_std(src, strip_raw_ident(first), target_is_std)
        {
            return false;
        }
        // Unresolved unqualified Rust stdlib prelude names (`Result`, `Option`, `Box`, `Vec`,
        // `String`, `From`, `Into`, ...) in `--no-std` or unindexed test targets resolve to the
        // implicit Rust prelude — never a workspace type shadowing the prelude name unless the
        // file explicitly imports it (or uses a glob) or sits in the target's defining module.
        if !target_is_std
            && seg_refs.len() == 1
            && !is_global
            && is_rust_std_prelude_name(strip_raw_ident(seg_refs[0]))
        {
            let same_defining_mod = crate_id == target_id.crate_id
                && self
                    .resolver
                    .def_info(target_id, overlay)
                    .is_some_and(|ti| ti.owner_mod == from_mod);
            if !same_defining_mod
                && !src_has_explicit_or_glob_import_for(src, strip_raw_ident(seg_refs[0]))
            {
                return false;
            }
        }
        // For unresolved qualified paths (`thread::spawn`, `loom::thread::spawn`, `task::spawn`,
        // `stream::once`), inspect non-comment `use ...;` statements in `src` (covering inactive
        // `#[cfg(test)]` / `#[cfg(loom)]` blocks whose imports aren't in `CrateModTree.mod_imports`).
        if seg_refs.len() >= 2
            && !is_global
            && self.qualified_path_contradicts_src_imports(
                crate_id,
                src,
                &seg_refs,
                target_id,
                &meta.ident,
                overlay,
            )
        {
            return false;
        }

        // Unresolved non-alias collision site: reject provable syntactic/namespace contradictions,
        // keep conservatively otherwise so we never silently drop genuine references.
        let mut in_trait_position = false;
        for &anc in &eff_tree.ancestors(tok.parent) {
            match eff_tree.nodes[anc as usize].kind {
                SyntaxKind::DYN_TRAIT_TYPE | SyntaxKind::TYPE_BOUND => {
                    in_trait_position = true;
                    break;
                }
                SyntaxKind::GENERIC_ARG_LIST
                | SyntaxKind::PARAM_LIST
                | SyntaxKind::BLOCK_EXPR
                | SyntaxKind::ARG_LIST => break,
                _ => {}
            }
        }
        if in_trait_position && !matches!(meta.kind, DefKind::Trait | DefKind::TypeAlias) {
            return false;
        }
        if meta.kind == DefKind::Variant {
            if seg_refs.len() >= 2 {
                let prev = strip_raw_ident(seg_refs[seg_refs.len() - 2]);
                if prev != meta.qual && prev != "Self" {
                    if in_fn_body
                        && self.enclosing_blocks_alias_enum_variant(
                            (eff_tree, src, tok.parent),
                            VerifyScope {
                                crate_id,
                                from_mod,
                                inline_path: &inline_path,
                                enclosing_item,
                                overlay,
                            },
                            (prev, &meta.ident),
                            target_id,
                        )
                    {
                        return true;
                    }
                    return false;
                }
            } else {
                if in_fn_body
                    && let Some(&enc_fn) = eff_tree
                        .ancestors(tok.parent)
                        .iter()
                        .find(|&&a| eff_tree.nodes[a as usize].kind == SyntaxKind::FN)
                {
                    let fn_node = &eff_tree.nodes[enc_fn as usize];
                    if body_defines_local_item(
                        eff_tree.node_text(src, enc_fn),
                        &meta.ident,
                        DefKind::Struct,
                    ) {
                        return false;
                    }
                    let self_ok = self.enclosing_impl_matches_type(
                        crate_id,
                        enclosing_item,
                        &meta.qual,
                        overlay,
                    );
                    let in_encl_block = self.enclosing_blocks_import_enum_variant(
                        (eff_tree, src, tok.parent),
                        VerifyScope {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            overlay,
                        },
                        (&meta.qual, &meta.ident),
                        target_id,
                        self_ok,
                    );
                    if !in_encl_block {
                        let fs = (fn_node.byte_start as usize).min(src.len());
                        let fe = (fn_node.byte_end as usize).min(src.len());
                        let imported_outside_fn = src_may_glob_or_import_enum_variant(
                            &src[..fs],
                            &meta.qual,
                            &meta.ident,
                        ) || src_may_glob_or_import_enum_variant(
                            &src[fe..],
                            &meta.qual,
                            &meta.ident,
                        );
                        if !imported_outside_fn {
                            return false;
                        }
                    }
                } else if !src_may_glob_or_import_enum_variant(src, &meta.qual, &meta.ident) {
                    return false;
                }
            }
        } else if seg_refs.len() >= 2 {
            let prev = strip_raw_ident(seg_refs[seg_refs.len() - 2]);
            let first = strip_raw_ident(seg_refs[0]);
            if prev == "Self"
                || (!is_global && first == "Self")
                || (seg_refs.len() == 2
                    && prev.len() == 1
                    && prev.chars().all(|c| c.is_ascii_uppercase()))
                || (!is_global
                    && is_shadowed_by_generic_param(eff_tree, src, tok_id, first, DefKind::Struct))
            {
                return false;
            }
            let prefix = &seg_refs[..seg_refs.len() - 1];
            let pref_defs = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                prefix,
                is_global,
                0,
                overlay,
            );
            if !pref_defs.is_empty() {
                if pref_defs.iter().all(|&d| {
                    self.resolver.def_info(d, overlay).is_some_and(|i| {
                        matches!(
                            i.kind,
                            DefKind::Enum
                                | DefKind::Struct
                                | DefKind::Union
                                | DefKind::Trait
                                | DefKind::TypeAlias
                        )
                    })
                }) {
                    return false;
                }
                if pref_defs.iter().all(|&d| {
                    self.resolver
                        .def_info(d, overlay)
                        .is_some_and(|i| i.kind == DefKind::Module)
                }) && !pref_defs.iter().any(|&pm| {
                    self.module_can_contain_or_reexport_target(pm, target_id, &meta.ident, overlay)
                }) {
                    return false;
                }
            }
        }
        true
    }

    /// Check whether a resolved module `mod_def` could plausibly own or re-export `target_id`
    /// under `ident` (eliminates false positives like `thread::spawn` -> `tokio::loom::thread`
    /// which only re-exports `std::thread::*`, `tokio_test::task::spawn`, and `futures::stream::once`).
    pub(in crate::refs) fn module_can_contain_or_reexport_target(
        &self,
        mod_def: GlobalDefId,
        target_id: GlobalDefId,
        ident: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if mod_def.crate_id != target_id.crate_id
            && !self
                .world
                .crate_reaches(target_id.crate_id, mod_def.crate_id)
        {
            return false;
        }
        if mod_def.crate_id == target_id.crate_id
            && let Some(tinfo) = self.resolver.def_info(target_id, overlay)
            && tinfo.owner_mod == mod_def.local_def
        {
            return true;
        }
        let target_is_std = matches!(
            self.world.crate_name(target_id.crate_id),
            "std" | "core" | "alloc"
        );
        let root_can_reach = |root: &str| -> bool {
            if matches!(root, "std" | "core" | "alloc") {
                return target_is_std;
            }
            if matches!(root, "crate" | "self" | "super") {
                return mod_def.crate_id == target_id.crate_id
                    || self
                        .world
                        .crate_reaches(target_id.crate_id, mod_def.crate_id);
            }
            if let Some(ext) =
                self.resolver
                    .resolve_extern_crate_with_overlay(mod_def.crate_id, root, overlay)
            {
                return ext == target_id.crate_id
                    || self.world.crate_reaches(target_id.crate_id, ext);
            }
            true
        };
        let mut saw_any_import = false;
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(mod_def.crate_id, mod_def.local_def) {
                for imp in of.imports_in_mod(&[]) {
                    saw_any_import = true;
                    let root = imp.path.first().map(|s| strip_raw_ident(s)).unwrap_or("");
                    if !root_can_reach(root) {
                        continue;
                    }
                    if imp.is_glob || imp.local_name() == Some(ident) {
                        return true;
                    }
                }
            }
        }
        if let Some(tree) = self.resolver.get_mod_tree(mod_def.crate_id) {
            for imp in tree.mod_imports(mod_def.local_def) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(mod_def.crate_id, imp.file_id))
                {
                    continue;
                }
                saw_any_import = true;
                let root = imp.path_first().map(strip_raw_ident).unwrap_or("");
                if !root_can_reach(root) {
                    continue;
                }
                if imp.is_glob || imp.local_name() == Some(ident) {
                    return true;
                }
            }
        }
        // If `mod_def` is an active module whose imports we inspected (or has zero imports in a
        // different crate/module from `target_id`), it cannot provide `target_id`.
        if saw_any_import {
            return false;
        }
        // Even with zero imports, `mod_def` could only own `target_id` if it IS `target_id`'s
        // owner_mod (checked above); a completely empty/non-reexporting module cannot contain it.
        false
    }

    /// Check whether an unresolved qualified path `segs` (len >= 2, e.g. `thread::spawn`,
    /// `loom::thread::spawn`, `task::spawn`, `stream::once`) contradicts the file's actual
    /// `use` statements or external crate roots (covering `#[cfg(test)]` / `#[cfg(loom)]` blocks).
    pub(in crate::refs) fn qualified_path_contradicts_src_imports(
        &self,
        crate_id: u16,
        src: &str,
        segs: &[&str],
        target_id: GlobalDefId,
        ident: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(&raw_first) = segs.first() else {
            return false;
        };
        let first = strip_raw_ident(raw_first);
        if matches!(first, "crate" | "self" | "super" | "Self") {
            return false;
        }
        let target_crate_name = self.world.crate_name(target_id.crate_id);
        let target_is_std = matches!(target_crate_name, "std" | "core" | "alloc");

        // Resolve a full module path `mod_segs` (e.g. `["crate", "loom", "thread"]`,
        // `["tokio_test", "task"]`, `["futures", "stream"]`, `["loom", "thread"]`) and return
        // `true` iff it is PROVABLY unrelated to `target_id`.
        let mod_path_is_provably_unrelated = |mod_segs: &[String]| -> bool {
            let Some(root) = mod_segs.first().map(String::as_str) else {
                return false;
            };
            if matches!(root, "std" | "core" | "alloc") {
                return !target_is_std;
            }
            if matches!(root, "crate" | "self" | "super") {
                // E.g. `use crate::loom::thread;` -> check `tokio::loom::thread` or `tokio::loom`.
                if crate_id != target_id.crate_id
                    && !self.world.crate_reaches(target_id.crate_id, crate_id)
                {
                    return true;
                }
                let srefs: Vec<&str> = mod_segs.iter().map(String::as_str).collect();
                let resolved = self.resolver.resolve_path_with_overlay(
                    crate_id,
                    MOD_ROOT,
                    &[],
                    None,
                    &srefs,
                    false,
                    0,
                    overlay,
                );
                if !resolved.is_empty() {
                    return resolved.iter().all(|&d| {
                        self.resolver
                            .def_info(d, overlay)
                            .is_some_and(|i| i.kind == DefKind::Module)
                            && !self
                                .module_can_contain_or_reexport_target(d, target_id, ident, overlay)
                    });
                }
                // Check parent module `crate::loom` (when `crate::loom::thread` is behind `#[cfg(loom)]`).
                if srefs.len() >= 2 {
                    let parent_res = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        MOD_ROOT,
                        &[],
                        None,
                        &srefs[..srefs.len() - 1],
                        false,
                        0,
                        overlay,
                    );
                    if !parent_res.is_empty()
                        && parent_res.iter().all(|&d| {
                            self.resolver
                                .def_info(d, overlay)
                                .is_some_and(|i| i.kind == DefKind::Module)
                        })
                        && let Some(tinfo) = self.resolver.def_info(target_id, overlay)
                        && let Some(tree) = self.resolver.get_mod_tree(crate_id)
                    {
                        let any_can_contain = parent_res.iter().any(|&pm| {
                            (pm.crate_id == target_id.crate_id
                                && super::super::scan::mod_is_same_or_descendant(
                                    &tree,
                                    tinfo.owner_mod,
                                    pm.local_def,
                                ))
                                || self.module_can_contain_or_reexport_target(
                                    pm, target_id, ident, overlay,
                                )
                        });
                        if !any_can_contain {
                            return true;
                        }
                    }
                }
                return false;
            }
            // External or workspace crate root (e.g. `tokio_test`, `futures`, `loom`).
            if root == target_crate_name {
                return false;
            }
            // Locate crate by name in `world.crates()` (covers dev-dependencies like `tokio_test`
            // and `futures` even inside inactive `#[cfg(test)]` blocks!).
            let matched_crate = self
                .resolver
                .resolve_extern_crate_with_overlay(crate_id, root, overlay)
                .or_else(|| {
                    self.world
                        .crates()
                        .iter()
                        .find(|c| self.world.str_at(c.name_off) == root)
                        .map(|c| c.crate_id)
                });
            if let Some(ext_cid) = matched_crate {
                if ext_cid != target_id.crate_id
                    && !self.world.crate_reaches(target_id.crate_id, ext_cid)
                {
                    return true;
                }
                if mod_segs.len() >= 2 {
                    let sub_refs: Vec<&str> = mod_segs[1..].iter().map(String::as_str).collect();
                    let sub_defs = self.resolver.resolve_path_with_overlay(
                        ext_cid,
                        MOD_ROOT,
                        &[],
                        None,
                        &sub_refs,
                        false,
                        0,
                        overlay,
                    );
                    if !sub_defs.is_empty()
                        && sub_defs.iter().all(|&d| {
                            self.resolver
                                .def_info(d, overlay)
                                .is_some_and(|i| i.kind == DefKind::Module)
                                && !self.module_can_contain_or_reexport_target(
                                    d, target_id, ident, overlay,
                                )
                        })
                    {
                        return true;
                    }
                }
                return false;
            }
            // `root` is an external crate not even present in `world.crates()` (e.g. `loom` under
            // `#[cfg(loom)]`): if it appears in a `use root::...;` statement, it is a distinct
            // external crate (never a workspace crate re-exporting `target_id`).
            true
        };

        let (explicit, globs) = extract_src_import_paths_for_ident(src, first);
        if !explicit.is_empty() {
            return explicit.iter().all(|imp| {
                // Append any middle segments between `first` and `ident` (e.g. `loom::thread::spawn`
                // where `first == "loom"` and `imp == ["loom"]` -> `["loom", "thread"]`).
                let mut full = imp.clone();
                for &mid in &segs[1..segs.len() - 1] {
                    full.push(strip_raw_ident(mid).to_owned());
                }
                mod_path_is_provably_unrelated(&full)
            });
        }
        // Check `use tokio_test::*; task::spawn(...)` when `src` glob-imports a known crate
        // containing `first` as a module that does NOT own/re-export `target_id`!
        if !globs.is_empty() {
            let mut matched_unrelated_glob = false;
            for g in &globs {
                let mut cand = g.clone();
                for &seg in &segs[..segs.len() - 1] {
                    cand.push(strip_raw_ident(seg).to_owned());
                }
                let Some(root) = cand.first().map(String::as_str) else {
                    continue;
                };
                if root == target_crate_name || matches!(root, "crate" | "self" | "super") {
                    return false;
                }
                let ext_cid = self
                    .resolver
                    .resolve_extern_crate_with_overlay(crate_id, root, overlay)
                    .or_else(|| {
                        self.world
                            .crates()
                            .iter()
                            .find(|c| self.world.str_at(c.name_off) == root)
                            .map(|c| c.crate_id)
                    });
                if let Some(ec) = ext_cid {
                    let sub_refs: Vec<&str> = cand[1..].iter().map(String::as_str).collect();
                    let sub_defs = self.resolver.resolve_path_with_overlay(
                        ec,
                        MOD_ROOT,
                        &[],
                        None,
                        &sub_refs,
                        false,
                        0,
                        overlay,
                    );
                    if !sub_defs.is_empty()
                        && sub_defs.iter().all(|&d| {
                            self.resolver
                                .def_info(d, overlay)
                                .is_some_and(|i| i.kind == DefKind::Module)
                                && !self.module_can_contain_or_reexport_target(
                                    d, target_id, ident, overlay,
                                )
                        })
                    {
                        matched_unrelated_glob = true;
                    }
                }
            }
            if matched_unrelated_glob {
                return true;
            }
        }
        // Direct external-crate path without a `use` (e.g. `loom::thread::spawn(...)` where `loom`
        // is not `target_crate_name` and `segs.len() >= 3`).
        if segs.len() >= 3 {
            let prefix_vec: Vec<String> = segs[..segs.len() - 1]
                .iter()
                .map(|s| strip_raw_ident(s).to_owned())
                .collect();
            if mod_path_is_provably_unrelated(&prefix_vec) {
                return true;
            }
        }
        false
    }

    /// Resolve a container module path prefix (e.g. `crate::chain2`, `super`, `other_crate`)
    /// to `(crate_id, mod_id)` targets without exceeding `Resolver`'s recursive import depth limit.
    pub(in crate::refs) fn resolve_container_modules(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        prefix: &[&str],
        is_global: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<(u16, u32)> {
        let mut out: Vec<(u16, u32)> = Vec::new();
        if prefix.is_empty() {
            return out;
        }
        if !is_global && prefix.len() == 1 {
            let p0 = strip_raw_ident(prefix[0]);
            if p0 == "crate" {
                out.push((from_crate, MOD_ROOT));
                return out;
            }
            if p0 == "self" {
                if inline_path.is_empty() {
                    out.push((from_crate, from_mod));
                    return out;
                }
                let segs: Vec<&str> = inline_path.iter().map(String::as_str).collect();
                let defs = self.resolver.resolve_path_with_overlay(
                    from_crate,
                    from_mod,
                    &[],
                    None,
                    &segs,
                    false,
                    0,
                    overlay,
                );
                for d in defs {
                    if self
                        .resolver
                        .def_info(d, overlay)
                        .is_some_and(|i| i.kind == DefKind::Module)
                    {
                        let pair = (d.crate_id, d.local_def);
                        if !out.contains(&pair) {
                            out.push(pair);
                        }
                    }
                }
                return out;
            }
            if p0 == "super" && inline_path.is_empty() {
                if from_mod != MOD_ROOT
                    && let Some(tree) = self.resolver.get_mod_tree(from_crate)
                {
                    let parent = tree.mod_parent.get(&from_mod).copied().unwrap_or(MOD_ROOT);
                    out.push((from_crate, parent));
                }
                return out;
            }
        }
        if prefix.len() == 1
            && let Some(ext_crate) = self.resolver.resolve_extern_crate_with_overlay(
                from_crate,
                strip_raw_ident(prefix[0]),
                overlay,
            )
        {
            out.push((ext_crate, MOD_ROOT));
        }
        let defs = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            None,
            prefix,
            is_global,
            0,
            overlay,
        );
        for d in defs {
            if self
                .resolver
                .def_info(d, overlay)
                .is_some_and(|i| i.kind == DefKind::Module)
            {
                let pair = (d.crate_id, d.local_def);
                if !out.contains(&pair) {
                    out.push(pair);
                }
            }
        }
        out
    }

    /// Resolve `segs` against `target_id`, stepping cleanly across multi-hop `pub use` alias chains
    /// (up to `hop_budget`) even when `Resolver`'s single-query recursion depth (`16`) is exceeded.
    pub(in crate::refs) fn path_resolves_to_target_with_aliases(
        &self,
        scope: VerifyScope<'_>,
        path: (&[&str], bool),
        target_id: GlobalDefId,
        known_aliases: &[AliasBinding],
        hop_budget: u8,
    ) -> bool {
        let VerifyScope {
            crate_id: from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        let (segs, is_global) = path;
        if segs.is_empty() {
            return false;
        }
        let resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            segs,
            is_global,
            0,
            overlay,
        );
        if !resolved.is_empty() {
            return resolved
                .iter()
                .any(|&d| self.def_matches_target(d, target_id, overlay));
        }
        if known_aliases.is_empty() || hop_budget == 0 {
            return false;
        }

        if segs.len() >= 2 {
            let last = strip_raw_ident(segs[segs.len() - 1]);
            let prefix = &segs[..segs.len() - 1];
            let mods = self.resolve_container_modules(
                from_crate,
                from_mod,
                inline_path,
                prefix,
                is_global,
                overlay,
            );
            for (mc, mm) in mods {
                let same_crate = mc == from_crate;
                if known_aliases.iter().any(|ab| {
                    ab.crate_id == mc
                        && ab.owner_mod == mm
                        && ab.name == last
                        && (same_crate || ab.is_pub)
                }) {
                    return true;
                }
                let child_scope = VerifyScope {
                    crate_id: mc,
                    from_mod: mm,
                    inline_path: &[],
                    enclosing_item: None,
                    overlay,
                };
                if let Some(ov) = overlay {
                    for of in ov.files_in_mod(mc, mm) {
                        for imp in of.imports_in_mod(&[]) {
                            if imp.is_glob || imp.local_name() != Some(last) {
                                continue;
                            }
                            if !same_crate && !imp.is_pub {
                                continue;
                            }
                            let imp_segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                            if self.path_resolves_to_target_with_aliases(
                                child_scope,
                                (&imp_segs, imp.is_global),
                                target_id,
                                known_aliases,
                                hop_budget - 1,
                            ) {
                                return true;
                            }
                        }
                    }
                }
                if let Some(tree) = self.resolver.get_mod_tree(mc) {
                    for imp in tree.mod_imports(mm) {
                        if overlay.is_some_and(|ov| ov.shadows_shard_import(mc, imp.file_id)) {
                            continue;
                        }
                        if imp.is_glob || imp.local_name() != Some(last) {
                            continue;
                        }
                        if !same_crate && !imp.is_pub {
                            continue;
                        }
                        let imp_segs = imp.path_refs();
                        if self.path_resolves_to_target_with_aliases(
                            child_scope,
                            (&imp_segs, imp.is_global),
                            target_id,
                            known_aliases,
                            hop_budget - 1,
                        ) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        // Single-segment unqualified name `segs[0]` in `(from_crate, from_mod, inline_path)`.
        if is_global {
            return false;
        }
        let name = strip_raw_ident(segs[0]);
        if known_aliases
            .iter()
            .any(|ab| ab.crate_id == from_crate && ab.owner_mod == from_mod && ab.name == name)
        {
            return true;
        }
        let ov_scope = VerifyScope {
            enclosing_item: None,
            ..scope
        };
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(from_crate, from_mod) {
                for imp in of.imports_in_mod(inline_path) {
                    if !imp.is_glob && imp.local_name() == Some(name) {
                        let imp_segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        if self.path_resolves_to_target_with_aliases(
                            ov_scope,
                            (&imp_segs, imp.is_global),
                            target_id,
                            known_aliases,
                            hop_budget - 1,
                        ) {
                            return true;
                        }
                    } else if imp.is_glob {
                        let mut glob_segs: Vec<&str> =
                            imp.path.iter().map(String::as_str).collect();
                        glob_segs.push(name);
                        if self.path_resolves_to_target_with_aliases(
                            ov_scope,
                            (&glob_segs, imp.is_global),
                            target_id,
                            known_aliases,
                            hop_budget - 1,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        let mod_scope = VerifyScope {
            inline_path: &[],
            enclosing_item: None,
            ..scope
        };
        if let Some(tree) = self.resolver.get_mod_tree(from_crate) {
            for imp in tree.mod_imports(from_mod) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id)) {
                    continue;
                }
                if !imp.is_glob && imp.local_name() == Some(name) {
                    let imp_segs = imp.path_refs();
                    if self.path_resolves_to_target_with_aliases(
                        mod_scope,
                        (&imp_segs, imp.is_global),
                        target_id,
                        known_aliases,
                        hop_budget - 1,
                    ) {
                        return true;
                    }
                } else if imp.is_glob {
                    let mut glob_segs = imp.path_refs();
                    glob_segs.push(name);
                    if self.path_resolves_to_target_with_aliases(
                        mod_scope,
                        (&glob_segs, imp.is_global),
                        target_id,
                        known_aliases,
                        hop_budget - 1,
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(in crate::refs) fn lookup_enclosing_fn_name(
        &self,
        crate_id: u16,
        file_path: &str,
        body_start: u32,
    ) -> String {
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return String::new();
        };
        let Some(tree) = self.resolver.get_mod_tree(crate_id) else {
            return String::new();
        };
        let view = shard.view();
        let Some(local_fid) = view
            .files()
            .iter()
            .position(|f| view.str_at(f.path_off) == file_path)
            .map(|i| i as u16)
        else {
            return String::new();
        };
        if let Some(fn_def) = tree.enclosing_fn_for_offset(&view, local_fid, body_start)
            && let Some(rec) = view.defs().get(fn_def as usize)
        {
            return view.def_name(rec).to_owned();
        }
        String::new()
    }

    pub(in crate::refs) fn enclosing_fn_sig_params_contain(
        &self,
        crate_id: u16,
        local_fid: u16,
        body_start: u32,
        name: &str,
    ) -> bool {
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return false;
        };
        let Some(tree) = self.resolver.get_mod_tree(crate_id) else {
            return false;
        };
        let view = shard.view();
        let Some(fn_def) = tree.enclosing_fn_for_offset(&view, local_fid, body_start) else {
            return false;
        };
        let Some(rec) = view.defs().get(fn_def as usize) else {
            return false;
        };
        let (_, sig) = view.def_sig(rec);
        sig.split_once('(')
            .is_some_and(|(_, rest)| rest.contains(name))
    }

    /// Infer an `impl BoundTrait` type for a macro-wrapped local initializer such as
    /// `let mut state = tri!(serializer.serialize_struct("Range", 2));` or
    /// `let mut state = tri!(self.delegate.serialize_struct(name, len));`:
    /// resolves the receiver's trait bound (`S: Serializer`), looks up `fn serialize_struct`
    /// returning `Result<Self::SerializeStruct, _>`, and extracts the trait bound on
    /// `type SerializeStruct: SerializeStruct` inside that trait.
    pub(super) fn infer_macro_wrapped_trait_assoc_init(
        &self,
        site: VerifySite<'_>,
        body_start: u32,
        after_ident: &str,
    ) -> Option<TypeExpr> {
        let VerifySite {
            crate_id,
            file_id,
            src: full_src,
            byte_off: abs_byte_off,
            overlay,
        } = site;
        let rhs = after_ident.strip_prefix('=')?.trim_start();
        let stmt_end = rhs.find(';').unwrap_or(rhs.len());
        let init = rhs[..stmt_end].trim();
        // Match `<macro_name>!(<inner>)` (e.g. `tri!(serializer.serialize_struct(...))`).
        let bang = init.find('!')?;
        let mac_prefix = init[..bang].trim();
        if mac_prefix.is_empty()
            || !mac_prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        {
            return None;
        }
        let after_bang = init[bang + 1..].trim_start();
        let open = after_bang.as_bytes().first().copied()?;
        let close = match open {
            b'(' => b')',
            b'[' => b']',
            b'{' => b'}',
            _ => return None,
        };
        let mut depth = 0i32;
        let mut close_pos = None;
        for (i, &b) in after_bang.as_bytes().iter().enumerate() {
            if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(i);
                    break;
                }
            }
        }
        let inner = after_bang[1..close_pos?].trim();
        // Extract trailing `.method_name(...)` at depth 0 of `inner`.
        let mut paren_d = 0i32;
        let mut open_call = None;
        for (i, &b) in inner.as_bytes().iter().enumerate().rev() {
            match b {
                b')' => paren_d += 1,
                b'(' => {
                    paren_d -= 1;
                    if paren_d == 0 {
                        open_call = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let before_args = inner[..open_call?].trim_end();
        let dot = before_args.rfind('.')?;
        let method_name = strip_raw_ident(before_args[dot + 1..].trim());
        let recv_expr = before_args[..dot].trim();
        if method_name.is_empty() || recv_expr.is_empty() {
            return None;
        }

        // Determine receiver's type parameter name (either direct fn param `serializer: S`
        // or `self.field` whose field type in enclosing struct is generic param `S`).
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, abs_byte_off, overlay)?;
        let recv_ty_opt: Option<TypeExpr> = if let Some(field_raw) = recv_expr.strip_prefix("self.")
        {
            let field_name = strip_raw_ident(field_raw.trim());
            let self_ty = self.enclosing_impl_self_type_expr(
                crate_id,
                file_id,
                full_src,
                abs_byte_off,
                overlay,
            )?;
            self.project_member_on_type_expr(
                &self_ty,
                crate_id,
                from_mod,
                &inline_path,
                crate::refs::scan::DotChainSeg {
                    name: field_name,
                    is_call: false,
                    indexed: false,
                },
                overlay,
            )
            .map(|(ty, _, _)| ty)
        } else {
            let fn_hdr = find_enclosing_fn_header_in_src(full_src, body_start as usize)?;
            let parsed_fn = parse_fn_sig(fn_hdr);
            let recv_clean = strip_raw_ident(recv_expr);
            parsed_fn
                .params
                .into_iter()
                .find(|(pname, _)| strip_raw_ident(pname) == recv_clean)
                .map(|(_, ty)| ty)
        };
        let recv_ty = recv_ty_opt?;
        let recv_param = strip_raw_ident(recv_ty.peel_smart_ptr().head_name()?);
        if recv_param.is_empty() || recv_param == "_" {
            return None;
        }

        // Gather trait bounds on `recv_param` from enclosing fn & impl/trait headers.
        let mut bound_paths: Vec<(Vec<String>, bool)> = Vec::new();
        if let Some(hdr) = find_enclosing_fn_header_in_src(full_src, body_start as usize) {
            bound_paths.extend(extract_param_trait_bound_paths_from_sig(hdr, recv_param));
        }
        if let Some(enc_def) = enclosing_item
            && let Some(einfo) = self.resolver.def_info(
                GlobalDefId {
                    crate_id,
                    local_def: enc_def,
                },
                overlay,
            )
            && matches!(einfo.kind, DefKind::Impl | DefKind::Trait)
        {
            bound_paths.extend(extract_param_trait_bound_paths_from_sig(
                &einfo.signature,
                recv_param,
            ));
        } else if let Some((_, hdr)) =
            find_enclosing_impl_or_trait_header_in_src(full_src, abs_byte_off as usize)
        {
            bound_paths.extend(extract_param_trait_bound_paths_from_sig(hdr, recv_param));
        }

        for (bpath, bglobal) in bound_paths {
            let bsegs: Vec<&str> = bpath.iter().map(String::as_str).collect();
            for tr_gid in self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &bsegs,
                bglobal,
                0,
                overlay,
            ) {
                let tr_concrete = self
                    .resolver
                    .unwrap_type_alias_with_overlay(tr_gid, 0, overlay);
                if self.resolver.def_kind(tr_concrete, overlay) != Some(DefKind::Trait) {
                    continue;
                }
                let Some(m_gid) =
                    self.find_child_def_by_name(tr_concrete, DefKind::Fn, method_name, overlay)
                else {
                    continue;
                };
                let Some(m_info) = self.resolver.def_info(m_gid, overlay) else {
                    continue;
                };
                let msig = parse_fn_sig(&m_info.signature);
                let Some(ret_ty) = msig.ret_ty else {
                    continue;
                };
                // Unwrap `Result<T, E>` / `Option<T>` (from `tri!(...)`).
                let inner_ret = if matches!(ret_ty.head_name(), Some("Result" | "Option"))
                    && let Some(first_arg) = ret_ty.args.first()
                {
                    first_arg
                } else {
                    &ret_ty
                };
                // Match `Self::AssocType` and inspect its bounds on `tr_concrete` (`type Assoc: Trait`).
                if inner_ret.path.len() == 2 && inner_ret.path[0] == "Self" {
                    let assoc_name = strip_raw_ident(&inner_ret.path[1]);
                    let Some(a_gid) = self.find_child_def_by_name(
                        tr_concrete,
                        DefKind::TypeAlias,
                        assoc_name,
                        overlay,
                    ) else {
                        continue;
                    };
                    let Some(a_info) = self.resolver.def_info(a_gid, overlay) else {
                        continue;
                    };
                    if let Some(first_bound) =
                        crate::sig::parse_assoc_type_bounds(&a_info.signature)
                            .into_iter()
                            .find(|b| !b.trait_path.is_empty())
                    {
                        let mut bound_ty =
                            TypeExpr::from_path(first_bound.trait_path, first_bound.is_global);
                        bound_ty.args = first_bound.args;
                        bound_ty.assoc_bindings = first_bound.assoc_bindings;
                        bound_ty.is_impl_trait = true;
                        bound_ty.origin = Some((tr_concrete.crate_id, a_info.owner_mod));
                        return Some(bound_ty);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn is_rust_std_prelude_name(ident: &str) -> bool {
    crate::std_tables::is_std_prelude_name(ident, true)
}

/// Checks whether non-comment `use ...;` statements in `src` contain either a glob (`::*`)
/// or an explicit mention of `ident` (excluding `std::`/`core::`/`alloc::` imports).
pub(super) fn src_has_explicit_or_glob_import_for(src: &str, ident: &str) -> bool {
    let mut in_use = false;
    let mut use_buf = String::new();
    for raw_line in src.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if !in_use {
            let after_vis = line
                .strip_prefix("pub(crate)")
                .or_else(|| line.strip_prefix("pub(super)"))
                .or_else(|| line.strip_prefix("pub"))
                .unwrap_or(line)
                .trim_start();
            if after_vis.starts_with("use ") {
                in_use = true;
                use_buf.clear();
                use_buf.push_str(after_vis);
            }
        } else {
            use_buf.push(' ');
            use_buf.push_str(line);
        }
        if in_use && line.contains(';') {
            in_use = false;
            let body = use_buf
                .trim_start_matches("use ")
                .trim_start()
                .trim_start_matches("::");
            let is_std_use = body.starts_with("std::")
                || body.starts_with("core::")
                || body.starts_with("alloc::");
            if !is_std_use
                && (body.contains("::*") || find_whole_ident_in_slice(body, ident).is_some())
            {
                return true;
            }
            use_buf.clear();
        }
    }
    false
}

impl NavEngine {
    fn enclosing_impl_matches_type(
        &self,
        crate_id: u16,
        enclosing_item: Option<u32>,
        target_head: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if target_head.is_empty() {
            return false;
        }
        let Some(local_def) = enclosing_item else {
            return false;
        };
        let mut cur = Some(GlobalDefId {
            crate_id,
            local_def,
        });
        for _ in 0..3 {
            let Some(gid) = cur else {
                break;
            };
            let Some(info) = self.resolver.def_info(gid, overlay) else {
                break;
            };
            if info.kind == DefKind::Impl {
                return parse_impl_header(&info.signature).self_type_head == target_head;
            }
            cur = info.parent_def;
        }
        false
    }
    /// Verify via AST `USE` statements strictly in lexically enclosing blocks of `start_node`
    /// whether a bare unit variant pattern (`A`) is imported from `target_id`'s enum (`Enum::*`,
    /// `Enum::A`, or `Self::*` inside `impl Enum`). Never matches comments or sibling blocks!
    /// Resolve a function-local `use <path> as <Alias>;` import in an enclosing block
    /// (`STMT_LIST` / `BLOCK_EXPR`) when verifying `is_alias` references inside a function body
    /// (e.g. `use TryCurrentErrorKind as E; match self.kind { E::NoContext => ... }`).
    fn enclosing_blocks_alias_resolves_to_target(
        &self,
        ast: (&SyntaxTree, &str, u32),
        scope: VerifyScope<'_>,
        seg_refs: &[&str],
        target_id: GlobalDefId,
    ) -> bool {
        let (tree, src, start_node) = ast;
        let Some(&alias_head) = seg_refs.first() else {
            return false;
        };
        let VerifyScope {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        for &anc in &tree.ancestors(start_node) {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::FN {
                break;
            }
            if !matches!(ak, SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR) {
                continue;
            }
            for ch in tree.child_nodes(anc) {
                if tree.nodes[ch as usize].kind != SyntaxKind::USE {
                    continue;
                }
                let use_txt = tree.node_text(src, ch);
                if !use_txt.contains(" as ") {
                    continue;
                }
                for imp in crate::overlay::parse_use_statement_text(use_txt, false) {
                    if imp.is_glob
                        || imp.path.is_empty()
                        || imp.alias.is_empty()
                        || imp.alias == "_"
                    {
                        continue;
                    }
                    if strip_raw_ident(&imp.alias) != strip_raw_ident(alias_head) {
                        continue;
                    }
                    let mut rewritten: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    rewritten.extend_from_slice(&seg_refs[1..]);
                    let resolved = self.resolver.resolve_path_with_overlay(
                        crate_id,
                        from_mod,
                        inline_path,
                        enclosing_item,
                        &rewritten,
                        imp.is_global,
                        0,
                        overlay,
                    );
                    if resolved
                        .iter()
                        .any(|&d| self.def_matches_target(d, target_id, overlay))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn enclosing_blocks_import_enum_variant(
        &self,
        ast: (&SyntaxTree, &str, u32),
        scope: VerifyScope<'_>,
        names: (&str, &str),
        target_id: GlobalDefId,
        self_matches_enum: bool,
    ) -> bool {
        let (tree, src, start_node) = ast;
        let VerifyScope {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        let (enum_qual, variant_name) = names;
        let mut matched = false;
        for &anc in &tree.ancestors(start_node) {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::FN {
                break;
            }
            if !matches!(ak, SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR) {
                continue;
            }
            for ch in tree.child_nodes(anc) {
                if tree.nodes[ch as usize].kind != SyntaxKind::USE {
                    continue;
                }
                let use_txt = tree.node_text(src, ch);
                if body_has_conflicting_enum_glob(use_txt, enum_qual) {
                    return false;
                }
                if !body_imports_enum_variant(use_txt, enum_qual, variant_name, self_matches_enum) {
                    continue;
                }
                // If the `use` has an explicit path prefix (e.g. `use crate::foo::MyEnum::*;`),
                // verify it does NOT provably resolve to a different enum!
                if let Some(after_use) = use_txt.trim().strip_prefix("use")
                    && let Some(stmt) = after_use.trim().strip_suffix(';')
                {
                    let base = stmt
                        .strip_suffix("::*")
                        .or_else(|| stmt.split_once("::{").map(|(p, _)| p))
                        .or_else(|| stmt.rsplit_once("::").map(|(p, _)| p))
                        .map(str::trim);
                    if let Some(base_path) = base
                        && !base_path.is_empty()
                    {
                        let is_g = base_path.starts_with("::");
                        let mut segs: Vec<&str> = base_path
                            .trim_start_matches("::")
                            .split("::")
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .collect();
                        if segs != ["Self"] {
                            segs.push(variant_name);
                            let res = self.resolver.resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &segs,
                                is_g,
                                0,
                                overlay,
                            );
                            if !res.is_empty()
                                && !res
                                    .iter()
                                    .any(|&d| self.def_matches_target(d, target_id, overlay))
                            {
                                continue;
                            }
                        }
                    }
                }
                matched = true;
            }
        }
        matched
    }

    /// Resolve a function-local enum alias (`use crate::error::Kind as ErrorKind;` or
    /// `type ErrorKind = crate::error::Kind;`) in lexically enclosing blocks and verify whether
    /// `<orig_enum>::<variant_name>` resolves to `target_id`.
    fn enclosing_blocks_alias_enum_variant(
        &self,
        ast: (&SyntaxTree, &str, u32),
        scope: VerifyScope<'_>,
        names: (&str, &str),
        target_id: GlobalDefId,
    ) -> bool {
        let (tree, src, start_node) = ast;
        let VerifyScope {
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            overlay,
        } = scope;
        let (alias_name, variant_name) = names;
        for &anc in &tree.ancestors(start_node) {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::FN {
                break;
            }
            if !matches!(ak, SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR) {
                continue;
            }
            for ch in tree.child_nodes(anc) {
                let ck = tree.nodes[ch as usize].kind;
                if ck == SyntaxKind::USE {
                    let txt = tree.node_text(src, ch);
                    for (orig_path, is_g) in extract_use_alias_targets(txt, alias_name) {
                        let mut segs: Vec<&str> = orig_path.iter().map(String::as_str).collect();
                        segs.push(variant_name);
                        let res = self.resolver.resolve_path_with_overlay(
                            crate_id,
                            from_mod,
                            inline_path,
                            enclosing_item,
                            &segs,
                            is_g,
                            0,
                            overlay,
                        );
                        if res
                            .iter()
                            .any(|&d| self.def_matches_target(d, target_id, overlay))
                        {
                            return true;
                        }
                    }
                } else if ck == SyntaxKind::TYPE_ALIAS {
                    let txt = tree.node_text(src, ch);
                    if let Some((lhs, rhs)) = txt.split_once('=') {
                        let lhs_name = lhs
                            .trim()
                            .strip_prefix("type ")
                            .map(|s| {
                                strip_raw_ident(
                                    s.trim().split(['<', ' ', ':']).next().unwrap_or(""),
                                )
                            })
                            .unwrap_or("");
                        if lhs_name == alias_name
                            && let Some((mut segs, is_g)) =
                                extract_head_path_from_type_str(rhs.trim_end_matches(';').trim())
                        {
                            segs.push(variant_name);
                            let res = self.resolver.resolve_path_with_overlay(
                                crate_id,
                                from_mod,
                                inline_path,
                                enclosing_item,
                                &segs,
                                is_g,
                                0,
                                overlay,
                            );
                            if res
                                .iter()
                                .any(|&d| self.def_matches_target(d, target_id, overlay))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

/// Fast pre-filter: returns `true` iff `body_str` may define a function-local import or type alias
/// mapping `alias_name` to `enum_qual` (e.g. `use crate::error::Kind as ErrorKind;`).
fn body_may_alias_enum(body_str: &str, alias_name: &str, enum_qual: &str) -> bool {
    if alias_name.is_empty() || enum_qual.is_empty() || !body_str.contains(alias_name) {
        return false;
    }
    if !body_str.contains(enum_qual) {
        return false;
    }
    (body_str.contains("use ") && body_str.contains(" as ")) || body_str.contains("type ")
}

/// Extract `(path_segments, is_global)` for any non-comment `use ... as <alias_name>;` inside `src`
/// (supports both simple `use a::b::Kind as ErrorKind;` and braced `use a::b::{Kind as ErrorKind, ...};`).
pub(super) fn find_local_use_aliases_in_src(
    src: &str,
    alias_name: &str,
) -> Vec<(Vec<String>, bool)> {
    let mut out = Vec::new();
    if alias_name.is_empty() || !src.contains(alias_name) || !src.contains("use") {
        return out;
    }
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find("use") {
        let idx = pos + rel;
        pos = idx + 3;
        if idx > 0 {
            let pb = bytes[idx - 1];
            if pb.is_ascii_alphanumeric() || pb == b'_' || pb >= 0x80 {
                continue;
            }
        }
        if !bytes.get(idx + 3).is_some_and(u8::is_ascii_whitespace) {
            continue;
        }
        let line_start = src[..idx].rfind('\n').map_or(0, |n| n + 1);
        let before = src[line_start..idx].trim_start();
        if before.starts_with("//") || before.starts_with('*') {
            continue;
        }
        let rest = &src[idx..];
        let Some(semi) = rest.find(';') else {
            break;
        };
        out.extend(extract_use_alias_targets(&rest[..=semi], alias_name));
        pos = idx + semi + 1;
    }
    out
}

/// Extract `(path_segments, is_global)` for any `use ... as <alias_name>;` inside `use_txt`
/// (supports both simple `use a::b::Kind as ErrorKind;` and braced `use a::b::{Kind as ErrorKind, ...};`).
fn extract_use_alias_targets(use_txt: &str, alias_name: &str) -> Vec<(Vec<String>, bool)> {
    let mut out = Vec::new();
    let trimmed = use_txt.trim();
    let Some(after_use) = trimmed
        .strip_prefix("use")
        .filter(|r| r.starts_with(char::is_whitespace))
    else {
        return out;
    };
    let stmt = after_use.trim().trim_end_matches(';').trim();
    let is_g = stmt.starts_with("::");
    let body = stmt.trim_start_matches("::").trim();
    if let Some((prefix, brace_rest)) = body.split_once("::{")
        && let Some(inner) = brace_rest.strip_suffix('}')
    {
        let base: Vec<String> = prefix
            .split("::")
            .map(|s| strip_raw_ident(s.trim()).to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        for item in inner.split(',') {
            let it = item.trim();
            if let Some((lhs, rhs)) = it.split_once(" as ")
                && strip_raw_ident(rhs.trim()) == alias_name
            {
                let mut segs = base.clone();
                for s in lhs.trim().split("::") {
                    let c = strip_raw_ident(s.trim());
                    if !c.is_empty() && c != "self" {
                        segs.push(c.to_owned());
                    }
                }
                if !segs.is_empty() {
                    out.push((segs, is_g));
                }
            }
        }
    } else if let Some((lhs, rhs)) = body.split_once(" as ")
        && strip_raw_ident(rhs.trim()) == alias_name
    {
        let segs: Vec<String> = lhs
            .trim()
            .split("::")
            .map(|s| strip_raw_ident(s.trim()).to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if !segs.is_empty() {
            out.push((segs, is_g));
        }
    }
    out
}

/// Checks whether a function body contains a non-comment function-local `use ...;` statement
/// importing `enum_qual::*`, `enum_qual::variant_name`, or `enum_qual::{..., variant_name, ...}`
/// (or the equivalent `Self::...` form when inside `impl enum_qual`).
fn body_imports_enum_variant(
    body_str: &str,
    enum_qual: &str,
    variant_name: &str,
    self_matches_enum: bool,
) -> bool {
    if enum_qual.is_empty() || variant_name.is_empty() || !body_str.contains("use ") {
        return false;
    }
    let matches_head = |seg: &str| {
        let s = strip_raw_ident(seg.trim());
        s == enum_qual || (self_matches_enum && s == "Self")
    };
    let mut pos = 0usize;
    while let Some(rel) = body_str[pos..].find("use ") {
        let idx = pos + rel;
        let line_start = body_str[..idx].rfind('\n').map_or(0, |n| n + 1);
        let before_line = body_str[line_start..idx].trim_start();
        let in_comment = before_line.starts_with("//") || before_line.starts_with('*');
        let before_ok = !in_comment
            && (idx == 0
                || !body_str[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(rsym_parser::is_ident_continue));
        let after = &body_str[idx + 4..];
        let Some(semi) = after.find(';') else {
            break;
        };
        if before_ok {
            let stmt = after[..semi].trim();
            if let Some(before_star) = stmt.strip_suffix("::*") {
                if let Some(last_seg) = before_star.rsplit("::").next()
                    && matches_head(last_seg)
                {
                    return true;
                }
            } else if let Some((prefix, brace_rest)) = stmt.split_once("::{") {
                if let Some(last_seg) = prefix.rsplit("::").next()
                    && matches_head(last_seg)
                    && let Some(inner) = brace_rest.strip_suffix('}')
                {
                    for item in inner.split(',') {
                        let it = item.trim();
                        if it == "*" || strip_raw_ident(it) == variant_name {
                            return true;
                        }
                    }
                }
            } else if let Some((prefix, tail)) = stmt.rsplit_once("::")
                && strip_raw_ident(tail.trim()) == variant_name
                && let Some(last_seg) = prefix.rsplit("::").next()
                && matches_head(last_seg)
            {
                return true;
            }
        }
        pos = idx + 4 + semi + 1;
    }
    false
}
