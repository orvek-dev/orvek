//! Auto-trait, `'static`, Not/Step, primitive shadowing, and std special-trait helpers.

use super::*;

impl<'r> Tier2Session<'r> {
    /// Conservative `'static` check for `core::any::Any::type_id`: returns `true` when `ty`
    /// contains no borrowed references, no unbounded generic type params without `'static`, and
    /// no ADT definitions carrying lifetime parameters (e.g. `struct Borrowed<'a>(&'a str)`).
    pub(in crate::tier2) fn ty_satisfies_static_for_any(
        &mut self,
        ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        if crate::tier2::helpers::contains_wildcard(ty)
            || ty.is_closure()
            || ty.is_impl_trait
            || ty.is_dyn_trait
        {
            return false;
        }
        match ty.effective_outer_wrapper() {
            OuterWrapper::SharedRef | OuterWrapper::MutableRef => return false,
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => {
                let inner = crate::tier2::helpers::unref_ty(ty);
                return self.ty_satisfies_static_for_any(
                    &inner,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                );
            }
            OuterWrapper::None => {}
        }
        if self
            .resolve_builtin_primitive_in_scope(eff_crate, eff_mod, eff_inline, ty)
            .is_some()
        {
            return true;
        }
        if ty.is_slice() || ty.is_tuple() {
            return ty.args.iter().all(|a| {
                self.ty_satisfies_static_for_any(
                    a,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                )
            });
        }
        if ty.is_fn_ptr() {
            return true;
        }
        if !ty.is_global && ty.path.len() == 1 {
            let h = ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return false;
            }
            if param_env.type_params.contains_key(h) {
                return param_env.bounds_by_param.get(h).is_some_and(|bs| {
                    bs.iter().any(|b| {
                        b.trait_path.last().map(String::as_str) == Some("'static")
                            || b.trait_path.last().map(String::as_str) == Some("Any")
                    })
                });
            }
        }
        let expanded = self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, ty.clone());
        if expanded.effective_outer_wrapper() != OuterWrapper::None {
            return self.ty_satisfies_static_for_any(
                &expanded,
                eff_crate,
                eff_mod,
                eff_inline,
                param_env,
                depth + 1,
            );
        }
        if self
            .resolve_builtin_primitive_in_scope(eff_crate, eff_mod, eff_inline, &expanded)
            .is_some()
        {
            return true;
        }
        if expanded.is_slice() || expanded.is_tuple() {
            return expanded.args.iter().all(|a| {
                self.ty_satisfies_static_for_any(
                    a,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                )
            });
        }
        let Some((adt_gid, norm)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &expanded)
        else {
            return false;
        };
        if let Some(info) = self.resolver.def_info(adt_gid, self.overlay) {
            let sig = info.signature.as_str();
            // Reject ADTs whose own generic header declares a lifetime parameter (e.g.
            // `struct Borrowed<'a>`, `struct MutexGuard<'a, T>`) since `TypeExpr` omits lifetimes.
            if let Some(lt) = sig.find('<') {
                let rest = &sig[lt + 1..];
                let mut depth_a = 1i32;
                let mut header_end = rest.len();
                for (i, b) in rest.bytes().enumerate() {
                    match b {
                        b'<' => depth_a += 1,
                        b'>' => {
                            depth_a -= 1;
                            if depth_a == 0 {
                                header_end = i;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if rest[..header_end].contains('\'') {
                    return false;
                }
            }
        }
        norm.args.iter().all(|a| {
            self.ty_satisfies_static_for_any(
                a,
                eff_crate,
                eff_mod,
                eff_inline,
                param_env,
                depth + 1,
            )
        })
    }

    pub(in crate::tier2) fn check_not_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
    ) -> BoundResult {
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        let outer = actual_ty.effective_outer_wrapper();
        match outer {
            OuterWrapper::ConstPtr | OuterWrapper::MutablePtr => return BoundResult::Unsatisfied,
            OuterWrapper::MutableRef => {
                if let Some(head) = actual_ty.head_name()
                    && matches!(
                        head,
                        "bool"
                            | "char"
                            | "str"
                            | "()"
                            | "u8"
                            | "u16"
                            | "u32"
                            | "u64"
                            | "u128"
                            | "usize"
                            | "i8"
                            | "i16"
                            | "i32"
                            | "i64"
                            | "i128"
                            | "isize"
                            | "f16"
                            | "f32"
                            | "f64"
                            | "f128"
                    )
                {
                    return BoundResult::Unsatisfied;
                }
            }
            OuterWrapper::SharedRef | OuterWrapper::None => {}
        }
        if actual_ty.is_tuple()
            || actual_ty.is_slice()
            || actual_ty.is_fn_ptr()
            || actual_ty.is_dyn_trait
        {
            return BoundResult::Unsatisfied;
        }
        let outer_refs = actual_ty.ref_depth.max(u8::from(matches!(
            outer,
            OuterWrapper::SharedRef | OuterWrapper::MutableRef
        )));
        let unref = crate::tier2::helpers::unref_ty(actual_ty);
        let expanded = self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, unref);
        let exp_outer = expanded.effective_outer_wrapper();
        let exp_refs = expanded.ref_depth.max(u8::from(matches!(
            exp_outer,
            OuterWrapper::SharedRef | OuterWrapper::MutableRef
        )));
        let total_refs = outer_refs.saturating_add(exp_refs);
        let eff_outer = if outer != OuterWrapper::None {
            outer
        } else {
            exp_outer
        };
        if matches!(eff_outer, OuterWrapper::ConstPtr | OuterWrapper::MutablePtr)
            || expanded.is_tuple()
            || expanded.is_slice()
            || expanded.is_fn_ptr()
            || expanded.is_dyn_trait
        {
            return BoundResult::Unsatisfied;
        }
        let base = crate::tier2::helpers::unref_ty(&expanded);
        if let Some(prim) =
            self.resolve_builtin_primitive_in_scope(eff_crate, eff_mod, eff_inline, &base)
        {
            if matches!(
                prim,
                "bool"
                    | "!"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "u128"
                    | "usize"
                    | "i8"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "i128"
                    | "isize"
            ) {
                return if eff_outer == OuterWrapper::MutableRef || total_refs > 1 {
                    BoundResult::Unsatisfied
                } else {
                    BoundResult::Satisfied
                };
            }
            return BoundResult::Unsatisfied;
        }
        if let Some(head) = base.head_name() {
            if matches!(head, "_" | "Self") {
                return BoundResult::Unknown;
            }
            if !base.is_global && base.path.len() == 1 && param_env.type_params.contains_key(head) {
                return BoundResult::Unknown;
            }
        }
        let Some((adt_gid, norm_base)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &base)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        let cname = self.resolver.world().crate_name(adt_gid.crate_id);
        if matches!(cname, "core" | "alloc" | "std") {
            if is_known_std_non_not_adt(&adt_head) {
                return BoundResult::Unsatisfied;
            }
            return BoundResult::Unknown;
        }
        // User-defined ADT (including custom `struct String;` accessed via `use ... as Renamed`):
        // canonicalize the head to `adt_head` (identity already verified as `adt_gid`) and check
        // canonical `core::ops::Not` impls while ignoring user-defined same-name `trait Not`.
        let mut match_ty = norm_base;
        match_ty.path = vec![adt_head.clone()];
        match_ty.is_global = false;
        match eff_outer {
            OuterWrapper::SharedRef => {
                match_ty.is_ref = true;
                match_ty.is_mut_ref = false;
                match_ty.outer_wrapper = OuterWrapper::SharedRef;
            }
            OuterWrapper::MutableRef => {
                match_ty.is_ref = true;
                match_ty.is_mut_ref = true;
                match_ty.outer_wrapper = OuterWrapper::MutableRef;
            }
            _ => {}
        }
        let impls = self.collect_adt_trait_impls_and_derives(
            adt_gid,
            &adt_head,
            adt_info.owner_mod,
            StdSpecialTrait::Not,
            "Not",
            None,
        );
        if !impls.explicit_sigs.is_empty() {
            for (_, _, _, psig) in &impls.explicit_sigs {
                let parsed = parse_full_impl(psig);
                let Some(ref iself) = parsed.self_ty else {
                    continue;
                };
                let pset: FxHashSet<String> = parsed
                    .generics
                    .type_params
                    .iter()
                    .map(|p| p.name.clone())
                    .collect();
                let mut isubst = FxHashMap::default();
                if iself.effective_outer_wrapper() == eff_outer
                    && unify_type_pattern(iself, &match_ty, &pset, &mut isubst)
                {
                    return BoundResult::Satisfied;
                }
            }
        }
        if matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) && self.is_local_adt_without_hidden_trait_impl(adt_gid, &adt_head, "Not")
        {
            return BoundResult::Unsatisfied;
        }
        BoundResult::Unknown
    }

    pub(super) fn check_step_bound(
        &mut self,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
    ) -> BoundResult {
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        let classify_step_prim = |ty: &TypeExpr, check_param: bool| -> Option<BoundResult> {
            if ty.effective_outer_wrapper() != OuterWrapper::None
                || ty.is_tuple()
                || ty.is_slice()
                || ty.is_fn_ptr()
                || ty.is_dyn_trait
            {
                return Some(BoundResult::Unsatisfied);
            }
            if !ty.is_global && ty.path.len() == 1 {
                let h = ty.path[0].as_str();
                if check_param && (h == "_" || h == "Self" || param_env.type_params.contains_key(h))
                {
                    return Some(BoundResult::Unknown);
                }
                if crate::std_tables::is_int_prim(h) || h == "char" {
                    return Some(BoundResult::Satisfied);
                }
                if matches!(h, "bool" | "str" | "()") || crate::std_tables::is_float_prim_ext(h) {
                    return Some(BoundResult::Unsatisfied);
                }
            }
            None
        };
        if let Some(res) = classify_step_prim(actual_ty, true) {
            return res;
        }
        let expanded =
            self.expand_type_alias_in_scope(eff_crate, eff_mod, eff_inline, actual_ty.clone());
        if let Some(res) = classify_step_prim(&expanded, false) {
            return res;
        }
        if let Some((adt_gid, _)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, &expanded)
            && let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay)
        {
            let cname = self.resolver.world().crate_name(adt_gid.crate_id);
            let head = strip_raw_ident(&adt_info.name);
            if matches!(cname, "core" | "alloc" | "std") {
                if matches!(head, "Ipv4Addr" | "Ipv6Addr") {
                    return BoundResult::Satisfied;
                }
                if is_known_non_display_sysroot_adt(cname, head) || head == "String" {
                    return BoundResult::Unsatisfied;
                }
            }
        }
        BoundResult::Unknown
    }

    /// Check whether `(crate_id, mod_id, inline_path)` has an explicit import alias
    /// (`use ... as <alias_name>;`) and return its target `(path, is_global)`.
    /// Zero `CrateModTree` builds on sysroot crates; O(imports in single module).
    pub(super) fn find_local_import_alias_target(
        &self,
        crate_id: u16,
        mod_id: u32,
        inline_path: &[String],
        alias_name: &str,
    ) -> Option<(Vec<String>, bool)> {
        if let Some(ov) = self.overlay {
            for of in ov.files_in_mod(crate_id, mod_id) {
                for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_path) {
                    if self.resolver.is_overlay_import_cfg_active(of, imp_idx)
                        && !imp.is_glob
                        && !imp.alias.is_empty()
                        && imp.alias == alias_name
                    {
                        return Some((imp.path.clone(), imp.is_global));
                    }
                }
            }
        }
        if let Some(shard_mod) = self.resolver.exact_shard_mod(crate_id, mod_id, inline_path)
            && let Some(mt) = self.resolver.get_mod_tree(crate_id)
        {
            for imp in mt.mod_imports(shard_mod) {
                if self
                    .overlay
                    .is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id))
                {
                    continue;
                }
                if !imp.is_glob && !imp.alias.is_empty() && imp.alias == alias_name {
                    return Some((imp.path_strings(), imp.is_global));
                }
            }
        }
        None
    }

    /// Returns `true` if `name` is shadowed by a direct item or import in `(crate_id, mod_id, inline_path)`.
    pub(super) fn is_name_locally_shadowed(
        &self,
        crate_id: u16,
        mod_id: u32,
        inline_path: &[String],
        name: &str,
    ) -> bool {
        if let Some(ov) = self.overlay {
            for of in ov.files_in_mod(crate_id, mod_id) {
                if !of.find_item_in_mod(inline_path, name).is_empty() {
                    return true;
                }
                if of
                    .imports_with_idx_in_mod(inline_path)
                    .any(|(imp_idx, imp)| {
                        self.resolver.is_overlay_import_cfg_active(of, imp_idx)
                            && !imp.is_glob
                            && imp.local_name() == Some(name)
                    })
                {
                    return true;
                }
            }
        }
        if let Some(shard_mod) = self.resolver.exact_shard_mod(crate_id, mod_id, inline_path)
            && let Some(mt) = self.resolver.get_mod_tree(crate_id)
        {
            if mt.mod_has_item(shard_mod, name) {
                return true;
            }
            if mt.mod_imports(shard_mod).any(|imp| {
                !self
                    .overlay
                    .is_some_and(|ov| ov.shadows_shard_import(crate_id, imp.file_id))
                    && !imp.is_glob
                    && imp.local_name() == Some(name)
            }) {
                return true;
            }
        }
        false
    }

    /// Verify whether a syntactic trait path in `(scope_crate, scope_mod, scope_inline)` refers to
    /// a canonical standard library special trait (`core::marker::{Send, Sync, Unpin, Sized, Copy,
    /// Freeze}` or `core::panic::{UnwindSafe, RefUnwindSafe}`).
    ///
    /// - Fast-paths sysroot crates (`core`/`alloc`/`std`) in O(1) without building `CrateModTree`.
    /// - Fast-skips non-special trait names unless an explicit local `use ... as Alias;` exists.
    /// - Resolves in the declaring scope (including live `DirtyOverlay` and inline modules) so
    ///   user-defined `trait Send {}` / `trait Sync {}` / `trait Copy {}` are NEVER confused with
    ///   standard library traits, while aliases like `use std::marker::Send as ThreadSafe;` ARE
    ///   accurately recognized.
    pub(in crate::tier2) fn resolve_std_special_trait_in_scope(
        &mut self,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        trait_path: &[String],
        is_global: bool,
    ) -> Option<StdSpecialTrait> {
        let head = trait_path.last().map(String::as_str)?;
        let world_ref = self.resolver.world();
        if matches!(world_ref.crate_name(scope_crate), "core" | "alloc" | "std") {
            return classify_std_special_trait_name(head);
        }

        // Only pay resolution cost when:
        // 1. `head` is a recognized standard trait name, OR
        // 2. a single-segment name is a local import alias (`use std::marker::Send as ThreadSafe;`), OR
        // 3. `trait_path` is a non-sysroot qualified path (`rg_alias::ThreadSafe`) that may re-export
        //    a std special trait (skipping paths whose leaf is already a concrete non-sysroot trait
        //    like `grep::matcher::Matcher` or paths rooted in `std`/`core`/`alloc` with non-special leaf).
        let mut owned_path: Option<(Vec<String>, bool)> = None;
        let head_special = classify_std_special_trait_name(head);
        if head_special.is_none() {
            if trait_path.len() == 1 && !is_global {
                owned_path =
                    self.find_local_import_alias_target(scope_crate, scope_mod, scope_inline, head);
                owned_path.as_ref()?;
            } else if matches!(trait_path[0].as_str(), "std" | "core" | "alloc") {
                return None;
            } else {
                // Qualified alias like `rg_alias::ThreadSafe` has no `DefKind::Trait` named
                // `ThreadSafe` in the FST; real traits like `regex_automata::...::PoolFn` do.
                let has_concrete_non_sys_trait =
                    world_ref
                        .lookup_exact_symbol(head)
                        .iter()
                        .any(|&(cid, _, k)| {
                            k == DefKind::Trait
                                && !matches!(world_ref.crate_name(cid), "core" | "alloc" | "std")
                        });
                if has_concrete_non_sys_trait {
                    return None;
                }
            }
        }

        let (eff_path, eff_global): (&[String], bool) = match owned_path.as_ref() {
            Some((p, g)) => (p.as_slice(), *g),
            None => (trait_path, is_global),
        };
        let segs: Vec<&str> = eff_path.iter().map(String::as_str).collect();
        if segs.is_empty() {
            return None;
        }

        // Zero-`CrateModTree` O(1) fast path for bare std-prelude special trait names
        // (`Send`, `Sync`, `Unpin`, `Sized`, `Copy`, `AsRef`, `IntoIterator`): if NO non-sysroot
        // crate defines a colliding `trait <head>` in `world.ridx` and `overlay` has no dirty
        // file in `scope_crate`, `<head>` CANNOT be shadowed by a custom user trait, so we avoid
        // constructing multi-hundred-KiB `CrateModTree`s for external deps like `regex-automata`!
        if !eff_global
            && segs.len() == 1
            && let Some(special) = head_special
            && matches!(
                special,
                StdSpecialTrait::Auto(
                    "Send"
                        | "Sync"
                        | "Unpin"
                        | "Sized"
                        | "Destruct"
                        | "MetaSized"
                        | "PointeeSized"
                        | "UnwindSafe"
                        | "RefUnwindSafe"
                ) | StdSpecialTrait::Copy
                    | StdSpecialTrait::Clone
                    | StdSpecialTrait::AsRef
                    | StdSpecialTrait::IntoIterator
                    | StdSpecialTrait::Iterator
            )
            && !self
                .overlay
                .is_some_and(|ov| ov.all_files().any(|of| of.crate_id == scope_crate))
        {
            let has_non_sys_collision =
                world_ref
                    .lookup_exact_symbol(segs[0])
                    .iter()
                    .any(|&(cid, _, k)| {
                        k == DefKind::Trait
                            && !matches!(world_ref.crate_name(cid), "core" | "alloc" | "std")
                    });
            if !has_non_sys_collision {
                return Some(special);
            }
        }

        // Zero-`CrateModTree(std/core)` fast path for canonical explicit paths like
        // `std::marker::Send`, `core::marker::Copy`, `std::panic::UnwindSafe`.
        if let Some(direct) = classify_explicit_sysroot_trait_path(&segs)
            && (eff_global
                || !self.is_name_locally_shadowed(scope_crate, scope_mod, scope_inline, segs[0]))
        {
            return Some(direct);
        }

        let resolved = resolve_path_with_cache(
            self.resolver,
            self.overlay,
            &mut self.path_resolve_cache,
            scope_crate,
            scope_mod,
            scope_inline,
            None,
            &segs,
            eff_global,
        );
        if !resolved.is_empty() {
            for gid in resolved {
                if !matches!(
                    self.resolver.world().crate_name(gid.crate_id),
                    "core" | "std"
                ) {
                    continue;
                }
                if let Some(info) = self.resolver.def_info(gid, self.overlay)
                    && info.kind == DefKind::Trait
                    && let Some(st) = classify_std_special_trait_name(strip_raw_ident(&info.name))
                {
                    return Some(st);
                }
            }
            // Resolved strictly to non-sysroot trait(s) (e.g. user-defined `trait Send {}`)!
            return None;
        }

        // Unresolved fallback: ONLY recognize bare prelude special names when no sysroot crate is
        // indexed (`--no-std` mode) and no local shadowing trait was found above.
        let has_sysroot = self
            .resolver
            .sysroot_crate_ids()
            .iter()
            .any(|x| x.is_some());
        if !has_sysroot && !eff_global && segs.len() == 1 {
            return match segs[0] {
                "Send" => Some(StdSpecialTrait::Auto("Send")),
                "Sync" => Some(StdSpecialTrait::Auto("Sync")),
                "Unpin" => Some(StdSpecialTrait::Auto("Unpin")),
                "Sized" => Some(StdSpecialTrait::Auto("Sized")),
                "Destruct" => Some(StdSpecialTrait::Auto("Destruct")),
                "MetaSized" => Some(StdSpecialTrait::Auto("MetaSized")),
                "PointeeSized" => Some(StdSpecialTrait::Auto("PointeeSized")),
                "Copy" => Some(StdSpecialTrait::Copy),
                "Clone" => Some(StdSpecialTrait::Clone),
                "IntoIterator" => Some(StdSpecialTrait::IntoIterator),
                "Iterator" => Some(StdSpecialTrait::Iterator),
                "AsRef" => Some(StdSpecialTrait::AsRef),
                _ => None,
            };
        }
        None
    }

    /// Conservative three-state auto-trait bound checker (`Send`, `Sync`, `Unpin`, `Sized`,
    /// `UnwindSafe`, `RefUnwindSafe`, `Freeze`).
    ///
    /// Reuses existing indexed negative/positive impl metadata (`world.impls_for_self_ty`) and
    /// ADT field definitions without any hardcoded type-name lists or full-crate scans.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::tier2) fn check_auto_trait_bound(
        &mut self,
        trait_name: &'static str,
        actual_ty: &TypeExpr,
        eff_crate: u16,
        eff_mod: u32,
        eff_inline: &[String],
        param_env: &FnParamEnv,
        depth: u8,
    ) -> BoundResult {
        if depth > 5 {
            return BoundResult::Unknown;
        }
        if crate::tier2::helpers::contains_wildcard(actual_ty)
            || actual_ty.is_closure()
            || actual_ty.is_fn_ptr()
            || actual_ty.is_impl_trait
        {
            return BoundResult::Unknown;
        }
        if matches!(trait_name, "Destruct" | "MetaSized" | "PointeeSized") {
            return BoundResult::Satisfied;
        }
        if trait_name == "Sized" {
            if actual_ty.effective_outer_wrapper() != OuterWrapper::None || actual_ty.is_array {
                return BoundResult::Satisfied;
            }
            if actual_ty.is_slice()
                || actual_ty.is_dyn_trait
                || actual_ty.head_name() == Some("str")
            {
                return BoundResult::Unsatisfied;
            }
            return BoundResult::Unknown;
        }
        if actual_ty.is_dyn_trait {
            return BoundResult::Unknown;
        }
        // Raw pointers (`*const T`, `*mut T`) are explicitly `!Send` and `!Sync`, but `Unpin`.
        if actual_ty.is_raw_ptr {
            return match trait_name {
                "Send" | "Sync" => BoundResult::Unsatisfied,
                "Unpin" => BoundResult::Satisfied,
                _ => BoundResult::Unknown,
            };
        }
        // References: `&T: Send <=> T: Sync`, `&mut T: Send <=> T: Send`, `&T`/`&mut T: Sync <=> T: Sync`,
        // and all references are `Unpin`.
        if actual_ty.is_ref {
            if trait_name == "Unpin" {
                return BoundResult::Satisfied;
            }
            let inner_trait = match (trait_name, actual_ty.is_mut_ref) {
                ("Send", false) => "Sync",
                ("Send", true) => "Send",
                ("Sync", _) => "Sync",
                _ => return BoundResult::Unknown,
            };
            let mut inner = actual_ty.clone();
            inner.is_ref = false;
            inner.is_mut_ref = false;
            return self.check_auto_trait_bound(
                inner_trait,
                &inner,
                eff_crate,
                eff_mod,
                eff_inline,
                param_env,
                depth + 1,
            );
        }
        if actual_ty.is_tuple() || actual_ty.is_slice() {
            let mut all_sat = true;
            for elem in &actual_ty.args {
                match self.check_auto_trait_bound(
                    trait_name,
                    elem,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    param_env,
                    depth + 1,
                ) {
                    BoundResult::Unsatisfied => return BoundResult::Unsatisfied,
                    BoundResult::Unknown => all_sat = false,
                    BoundResult::Satisfied => {}
                }
            }
            return if all_sat {
                BoundResult::Satisfied
            } else {
                BoundResult::Unknown
            };
        }
        if !actual_ty.is_global && actual_ty.path.len() == 1 {
            let h = actual_ty.path[0].as_str();
            if h == "_" || h == "Self" {
                return BoundResult::Unknown;
            }
            if param_env.type_params.contains_key(h) {
                if param_env
                    .bounds_by_param
                    .get(h)
                    .is_some_and(|bs| bs.iter().any(|b| b.head_name() == Some(trait_name)))
                {
                    return BoundResult::Satisfied;
                }
                return BoundResult::Unknown;
            }
            if primitive_world_ty(h).is_some() || h == "()" || h == "!" {
                return BoundResult::Satisfied;
            }
        }

        // Resolve ADT identity (fast zero-`CrateModTree` sysroot lookup + alias expansion).
        let Some((adt_gid, expanded)) =
            self.resolve_adt_for_bound(eff_crate, eff_mod, eff_inline, actual_ty)
        else {
            return BoundResult::Unknown;
        };
        let Some(adt_info) = self.resolver.def_info(adt_gid, self.overlay) else {
            return BoundResult::Unknown;
        };
        if !matches!(
            adt_info.kind,
            DefKind::Struct | DefKind::Enum | DefKind::Union
        ) {
            return BoundResult::Unknown;
        }
        let adt_head = strip_raw_ident(&adt_info.name).to_owned();
        if adt_head.is_empty() {
            return BoundResult::Unknown;
        }

        // Inspect explicit negative/positive auto-trait impls on `adt_gid` via O(log N) index.
        let trait_hash = hash64_str(trait_name);
        let mut explicit_neg = false;
        let mut explicit_pos_sigs: Vec<(u16, u32, Vec<String>, String)> = Vec::new();
        let world_ref = self.resolver.world();

        // Check overlay impls first (verifying the impl's trait identity so a user-defined
        // `impl Send for Rc<u32> {}` never overrides `core::marker::Send`!).
        let mut ov_candidates: Vec<OverlayTraitImplCand> = Vec::new();
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.self_type_head != adt_head
                        || imp.trait_head.as_deref() != Some(trait_name)
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let imp_inline = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    ov_candidates.push(OverlayTraitImplCand {
                        crate_id: of.crate_id,
                        owning_mod: of.owning_mod,
                        inline_path: imp_inline,
                        trait_path: imp.trait_path.clone(),
                        trait_is_global: imp.trait_is_global,
                        signature: imp.signature.clone(),
                        is_derived: false,
                    });
                }
            }
        }
        for cand in ov_candidates {
            if let Some(ref tpath) = cand.trait_path
                && self.resolve_std_special_trait_in_scope(
                    cand.crate_id,
                    cand.owning_mod,
                    &cand.inline_path,
                    tpath,
                    cand.trait_is_global,
                ) != Some(StdSpecialTrait::Auto(trait_name))
            {
                continue;
            }
            let hdr = parse_impl_header(&cand.signature);
            if hdr.is_negative {
                explicit_neg = true;
                break;
            }
            explicit_pos_sigs.push((
                cand.crate_id,
                cand.owning_mod,
                cand.inline_path,
                cand.signature,
            ));
        }

        // Check indexed shard impls for `(adt_head, trait_hash)`.
        if !explicit_neg {
            let cached_neg = self
                .auto_trait_adt_cache
                .get(&(adt_gid, trait_hash))
                .copied();
            if cached_neg == Some(Some(false)) {
                return BoundResult::Unsatisfied;
            }
            let adt_is_sys = matches!(
                world_ref.crate_name(adt_gid.crate_id),
                "core" | "alloc" | "std"
            );
            let adt_is_fundamental = matches!(adt_head.as_str(), "Box" | "Pin");
            for fp in self_ty_fps_for_head(&adt_head).into_iter().flatten() {
                for rec in world_ref.impls_for_self_ty(fp) {
                    if rec.trait_key != trait_hash
                        || !world_ref.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                    {
                        continue;
                    }
                    let icid = rec.crate_idx();
                    if !adt_is_fundamental {
                        let allowed = if adt_is_sys {
                            matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                        } else {
                            icid == adt_gid.crate_id
                        };
                        if !allowed {
                            continue;
                        }
                    } else if !world_ref.crate_reaches(adt_gid.crate_id, icid) {
                        continue;
                    }
                    let Some(sh) = self.resolver.cache().get_shard(icid) else {
                        continue;
                    };
                    let view = sh.view();
                    let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                        continue;
                    };
                    if unpack_kind(idef.kind_flags) != DefKind::Impl {
                        continue;
                    }
                    if self
                        .overlay
                        .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                    {
                        continue;
                    }
                    let (icfg, isig) = view.def_sig(idef);
                    if !world_ref.is_cfg_active(icid, icfg) {
                        continue;
                    }
                    let hdr = parse_impl_header(isig);
                    if !hdr.self_type_head.is_empty() && hdr.self_type_head != adt_head {
                        continue;
                    }
                    let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                    // Verify trait identity for non-sysroot impls so custom `trait Send {}` impls
                    // never masquerade as `core::marker::Send`.
                    if !matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                        && let Some(ref tpath) = hdr.trait_path
                        && self.resolve_std_special_trait_in_scope(
                            icid,
                            imod,
                            &[],
                            tpath,
                            hdr.trait_is_global,
                        ) != Some(StdSpecialTrait::Auto(trait_name))
                    {
                        continue;
                    }
                    // Verify target ADT identity when impl is in a different crate or module.
                    if (icid != adt_gid.crate_id || imod != adt_info.owner_mod)
                        && !hdr.self_type_path.is_empty()
                    {
                        let segs: Vec<&str> =
                            hdr.self_type_path.iter().map(String::as_str).collect();
                        let resolved_self = resolve_path_with_cache(
                            self.resolver,
                            self.overlay,
                            &mut self.path_resolve_cache,
                            icid,
                            imod,
                            &[],
                            None,
                            &segs,
                            hdr.self_type_is_global,
                        );
                        if !resolved_self.is_empty()
                            && !resolved_self.iter().any(|&d| {
                                d == adt_gid
                                    || self.resolver.unwrap_type_alias_with_overlay(
                                        d,
                                        0,
                                        self.overlay,
                                    ) == adt_gid
                            })
                        {
                            continue;
                        }
                    }
                    if hdr.is_negative {
                        explicit_neg = true;
                        break;
                    }
                    explicit_pos_sigs.push((icid, imod, Vec::new(), isig.to_owned()));
                }
                if explicit_neg {
                    break;
                }
            }
            if explicit_neg {
                self.auto_trait_adt_cache
                    .insert((adt_gid, trait_hash), Some(false));
                return BoundResult::Unsatisfied;
            }
        }
        if explicit_neg {
            return BoundResult::Unsatisfied;
        }

        // If `adt_gid` has explicit positive impl(s) (e.g. `unsafe impl<T: Send> Send for Mutex<T>`),
        // check their auto-trait bounds on `expanded.args` instead of inspecting raw internal fields!
        if !explicit_pos_sigs.is_empty() {
            let match_ty = with_canonical_head(&expanded, &adt_head);
            let mut any_satisfied_or_unknown = false;
            for (icid, imod, imp_inline, psig) in &explicit_pos_sigs {
                let parsed = parse_full_impl(psig);
                let Some(ref iself) = parsed.self_ty else {
                    any_satisfied_or_unknown = true;
                    break;
                };
                let pset: FxHashSet<String> = parsed
                    .generics
                    .type_params
                    .iter()
                    .map(|p| p.name.clone())
                    .collect();
                let mut subst = FxHashMap::default();
                if !unify_type_pattern(iself, &match_ty, &pset, &mut subst) {
                    continue;
                }
                let mut this_unsat = false;
                for gp in &parsed.generics.type_params {
                    let Some(arg_ty) = subst.get(&gp.name) else {
                        continue;
                    };
                    for b in &gp.bounds {
                        if let Some(StdSpecialTrait::Auto(bh)) = self
                            .resolve_std_special_trait_in_scope(
                                *icid,
                                *imod,
                                imp_inline,
                                &b.trait_path,
                                b.is_global,
                            )
                            && self.check_auto_trait_bound(
                                bh,
                                arg_ty,
                                eff_crate,
                                eff_mod,
                                eff_inline,
                                param_env,
                                depth + 1,
                            ) == BoundResult::Unsatisfied
                        {
                            this_unsat = true;
                            break;
                        }
                    }
                    if this_unsat {
                        break;
                    }
                }
                if !this_unsat {
                    for wp in &parsed.generics.where_preds {
                        let arg_ty = wp.bounded_ty.substitute_params(&subst);
                        for b in &wp.bounds {
                            if let Some(StdSpecialTrait::Auto(bh)) = self
                                .resolve_std_special_trait_in_scope(
                                    *icid,
                                    *imod,
                                    imp_inline,
                                    &b.trait_path,
                                    b.is_global,
                                )
                                && self.check_auto_trait_bound(
                                    bh,
                                    &arg_ty,
                                    eff_crate,
                                    eff_mod,
                                    eff_inline,
                                    param_env,
                                    depth + 1,
                                ) == BoundResult::Unsatisfied
                            {
                                this_unsat = true;
                                break;
                            }
                        }
                        if this_unsat {
                            break;
                        }
                    }
                }
                if !this_unsat {
                    any_satisfied_or_unknown = true;
                    break;
                }
            }
            return if any_satisfied_or_unknown {
                BoundResult::Satisfied
            } else {
                BoundResult::Unsatisfied
            };
        }

        // No explicit positive/negative impl on `adt_gid`: perform bounded structural field check
        // (e.g. `RefCell<T>` -> `UnsafeCell<T>: !Sync`, `struct Wrap(Rc<u32>)` -> `Rc<u32>: !Send`).
        if depth >= 3 {
            return BoundResult::Unknown;
        }
        let (adt_inline, field_tys) =
            self.collect_adt_substituted_field_tys(adt_gid, &adt_info, &expanded.args, 12);
        if field_tys.is_empty() {
            return BoundResult::Unknown;
        }
        self.check_all_bound_args(&field_tys, |this, fty| {
            this.check_auto_trait_bound(
                trait_name,
                fty,
                adt_gid.crate_id,
                adt_info.owner_mod,
                &adt_inline,
                param_env,
                depth + 1,
            )
        })
    }

    /// Fast O(1) negative check: returns `true` only when some non-sysroot crate or `DirtyOverlay`
    /// declares/imports a symbol matching a shadowable Rust primitive name (e.g. `struct u8;`).
    #[inline]
    pub(in crate::tier2) fn has_primitive_shadow_candidate(&self, name: &str) -> bool {
        if matches!(
            name,
            "_" | "Self"
                | "()"
                | "!"
                | "(tuple)"
                | "slice"
                | "(closure)"
                | "(async closure)"
                | "(fn)"
        ) {
            return false;
        }
        let world = self.resolver.world();
        if world
            .lookup_exact_symbol(name)
            .iter()
            .any(|&(cid, ldef, k)| {
                if matches!(world.crate_name(cid), "core" | "alloc" | "std") {
                    return false;
                }
                if matches!(
                    k,
                    DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Trait
                ) {
                    return true;
                }
                if k == DefKind::TypeAlias {
                    // Ignore transparent re-export aliases like `syn::export::str = std::primitive::str`
                    // and `pub type bool = core::primitive::bool` so every workspace depending on `syn`
                    // stays on the O(1) primitive fast path!
                    let is_prim_reexport = self
                        .resolver
                        .def_info(
                            GlobalDefId {
                                crate_id: cid,
                                local_def: ldef,
                            },
                            self.overlay,
                        )
                        .is_some_and(|info| {
                            crate::sig::parse_type_alias_target(&info.signature).is_some_and(
                                |rhs| {
                                    rhs.head_name() == Some(name)
                                        && (rhs.path.len() == 1
                                            || rhs.path.iter().any(|s| s == "primitive"))
                                },
                            )
                        });
                    return !is_prim_reexport;
                }
                false
            })
        {
            return true;
        }
        self.overlay.is_some_and(|ov| {
            ov.all_files().any(|of| {
                of.defs.iter().any(|d| {
                    matches!(
                        d.kind,
                        DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::TypeAlias
                            | DefKind::Trait
                    ) && strip_raw_ident(&d.name) == name
                }) || of
                    .imports
                    .iter()
                    .any(|(_, imp)| !imp.is_glob && imp.local_name() == Some(name))
            })
        })
    }

    #[inline]
    pub(super) fn has_local_module_shadow(&self, scope_crate: u16, root_seg: &str) -> bool {
        let world = self.resolver.world();
        if world
            .lookup_exact_symbol(root_seg)
            .iter()
            .any(|&(cid, _, k)| cid == scope_crate && k == DefKind::Module)
        {
            return true;
        }
        self.overlay.is_some_and(|ov| {
            ov.all_files().any(|of| {
                of.crate_id == scope_crate
                    && (of
                        .defs
                        .iter()
                        .any(|d| d.kind == DefKind::Module && strip_raw_ident(&d.name) == root_seg)
                        || of
                            .imports
                            .iter()
                            .any(|(_, imp)| !imp.is_glob && imp.local_name() == Some(root_seg)))
            })
        })
    }

    /// Scope-aware canonical primitive identity resolver. Recognizes bare primitives (`u8`, `str`,
    /// `bool`, `()`) AND explicit sysroot primitive paths (`std::primitive::u8`,
    /// `core::primitive::u8`, `::core::primitive::u8`), while respecting user shadowing such as
    /// `struct u8;` or `mod std { pub mod primitive { pub struct u8; } }`.
    pub(in crate::tier2) fn resolve_builtin_primitive_in_scope(
        &mut self,
        scope_crate: u16,
        scope_mod: u32,
        scope_inline: &[String],
        t: &TypeExpr,
    ) -> Option<&'static str> {
        if t.effective_outer_wrapper() != OuterWrapper::None
            || t.is_slice()
            || t.is_tuple()
            || t.is_fn_ptr()
            || t.is_closure()
            || t.is_dyn_trait
            || t.is_impl_trait
        {
            return None;
        }
        let (eff_crate, eff_mod, eff_inline_owned) = if let Some((oc, raw_om)) = t.origin {
            let (dc, dm, di) = Resolver::decode_origin_scope(oc, raw_om, self.overlay);
            (dc, dm, Some(di.to_vec()))
        } else {
            (scope_crate, scope_mod, None)
        };
        let eff_inline = eff_inline_owned.as_deref().unwrap_or(scope_inline);

        if t.path.len() == 1 && !t.is_global {
            if let Some(prim) = canonical_primitive_static(&t.path[0]) {
                if prim == "()" || prim == "!" {
                    return Some(prim);
                }
                if !self.has_primitive_shadow_candidate(prim) {
                    return Some(prim);
                }
                let segs = [prim];
                let resolved = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    None,
                    &segs,
                    false,
                );
                let is_shadowed = resolved.iter().any(|&gid| {
                    self.resolver.def_info(gid, self.overlay).is_some_and(|di| {
                        matches!(
                            di.kind,
                            DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::TypeAlias
                                | DefKind::Trait
                        )
                    })
                });
                return if is_shadowed { None } else { Some(prim) };
            }
            // Imported primitive alias (`use std::primitive::u16 as Word;`): only inspect
            // imports when `t` has no generic args and does not resolve to any indexed/overlay def.
            if t.args.is_empty() {
                let segs = [t.path[0].as_str()];
                let resolved = resolve_path_with_cache(
                    self.resolver,
                    self.overlay,
                    &mut self.path_resolve_cache,
                    eff_crate,
                    eff_mod,
                    eff_inline,
                    None,
                    &segs,
                    false,
                );
                if resolved.is_empty() {
                    return self.resolver.resolve_primitive_path(
                        eff_crate,
                        eff_mod,
                        eff_inline,
                        &segs,
                        false,
                        &[],
                        self.overlay,
                    );
                }
            }
            return None;
        }

        if t.path.len() == 3
            && matches!(t.path[0].as_str(), "std" | "core")
            && t.path[1] == "primitive"
        {
            let prim = canonical_primitive_static(&t.path[2])?;
            if prim == "()" || prim == "!" {
                return None;
            }
            if t.is_global {
                return Some(prim);
            }
            let root = t.path[0].as_str();
            if !self.has_local_module_shadow(eff_crate, root) {
                return Some(prim);
            }
            let segs = [root];
            let resolved = resolve_path_with_cache(
                self.resolver,
                self.overlay,
                &mut self.path_resolve_cache,
                eff_crate,
                eff_mod,
                eff_inline,
                None,
                &segs,
                false,
            );
            let root_shadowed = resolved.iter().any(|&gid| {
                gid.crate_id == eff_crate
                    && !matches!(
                        self.resolver.world().crate_name(gid.crate_id),
                        "core" | "alloc" | "std"
                    )
                    && self
                        .resolver
                        .def_info(gid, self.overlay)
                        .is_some_and(|di| di.kind == DefKind::Module)
            });
            return if root_shadowed { None } else { Some(prim) };
        }

        // Qualified module alias to sysroot primitive module (`use std::primitive as pr;` + `pr::u16`,
        // or `use std as s;` + `s::primitive::u16`): guard on trailing primitive name so ordinary
        // multi-segment ADTs pay zero overhead.
        if t.path.len() >= 2
            && t.args.is_empty()
            && t.path
                .last()
                .and_then(|s| canonical_primitive_static(s))
                .is_some_and(|p| p != "()" && p != "!")
        {
            let segs: Vec<&str> = t.path.iter().map(String::as_str).collect();
            return self.resolver.resolve_primitive_path(
                eff_crate,
                eff_mod,
                eff_inline,
                &segs,
                t.is_global,
                &[],
                self.overlay,
            );
        }
        None
    }

    /// Targeted lookup for orphan-rule-legal local `impl AsRef<LocalTarget> for <prim|tuple>`
    /// (e.g. `impl AsRef<Mark> for u8` or `impl AsRef<Mark> for (u8, u8)`). Only touches overlay
    /// impls and `world.impls_for_self_ty(hash64_str(self_head))` for non-sysroot crates — never
    /// scans all impls!
    pub(super) fn check_explicit_local_as_ref_for_non_adt(
        &mut self,
        self_head: &str,
        actual_ty: &TypeExpr,
        target_ty: &TypeExpr,
        ctx: BoundCtx<'_>,
    ) -> BoundResult {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: impl_inline,
        } = ctx.impl_scope;
        let BoundScope {
            crate_id: eff_crate,
            mod_id: eff_mod,
            inline: eff_inline,
        } = ctx.query_scope;
        let param_env = ctx.param_env;
        let mut cands: Vec<(u16, u32, Vec<String>, String)> = Vec::new();
        let alt_head = if self_head == "(tuple)" && actual_ty.head_name() == Some("()") {
            Some("()")
        } else if self_head == "[slice]" {
            Some("slice")
        } else {
            None
        };
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    if imp.is_inherent
                        || imp.trait_head.as_deref() != Some("AsRef")
                        || (imp.self_type_head != self_head
                            && alt_head.is_none_or(|ah| imp.self_type_head != ah))
                        || !self.resolver.is_overlay_impl_cfg_active(of, imp)
                    {
                        continue;
                    }
                    let imp_inline = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    cands.push((
                        of.crate_id,
                        of.owning_mod,
                        imp_inline,
                        imp.signature.clone(),
                    ));
                }
            }
        }
        let world_ref = self.resolver.world();
        let as_ref_hash = hash64_str("AsRef");
        for head in std::iter::once(self_head).chain(alt_head) {
            for fp in self_ty_fps_for_head(head).into_iter().flatten() {
                for rec in world_ref.impls_for_self_ty(fp) {
                    if rec.trait_key != as_ref_hash {
                        continue;
                    }
                    let icid = rec.crate_idx();
                    if matches!(world_ref.crate_name(icid), "core" | "alloc" | "std")
                        || !world_ref.is_cfg_active(icid, rec.cfg_id())
                        || !world_ref.crate_reaches(icid, eff_crate)
                    {
                        continue;
                    }
                    let Some(sh) = self.resolver.cache().get_shard(icid) else {
                        continue;
                    };
                    let view = sh.view();
                    let Some(idef) = view.defs().get(rec.local_def_id() as usize) else {
                        continue;
                    };
                    if self
                        .overlay
                        .is_some_and(|ov| ov.is_file_dirty(icid, idef.file_id))
                        || !self.is_shard_file_active(icid, idef.file_id)
                        || unpack_kind(idef.kind_flags) != DefKind::Impl
                    {
                        continue;
                    }
                    let (icfg, isig) = view.def_sig(idef);
                    if !world_ref.is_cfg_active(icid, icfg) {
                        continue;
                    }
                    let imod = Resolver::def_owner_mod_fast(&view, rec.local_def_id());
                    cands.push((icid, imod, Vec::new(), isig.to_owned()));
                }
            }
        }

        for (icid, imod, imp_inline, psig) in cands {
            let parsed = parse_full_impl(&psig);
            if parsed.is_negative {
                continue;
            }
            let Some(ref tty) = parsed.trait_ty else {
                continue;
            };
            if self.resolve_std_special_trait_in_scope(
                icid,
                imod,
                &imp_inline,
                &tty.path,
                tty.is_global,
            ) != Some(StdSpecialTrait::AsRef)
            {
                continue;
            }
            let Some(ref iself) = parsed.self_ty else {
                continue;
            };
            let pset: FxHashSet<String> = parsed
                .generics
                .type_params
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let mut isubst = FxHashMap::default();
            let self_ok = if pset.is_empty() {
                self.compare_scoped_types(
                    iself,
                    actual_ty,
                    ScopedTypeCmp::new(
                        BoundScope::new(icid, imod, &imp_inline),
                        BoundScope::new(eff_crate, eff_mod, eff_inline),
                        param_env,
                    ),
                    0,
                ) == BoundResult::Satisfied
            } else {
                unify_type_pattern(iself, actual_ty, &pset, &mut isubst)
            };
            if !self_ok {
                continue;
            }
            let Some(impl_target_raw) = tty.args.first() else {
                return BoundResult::Unknown;
            };
            let impl_target = impl_target_raw.substitute_params(&isubst);
            if self.compare_scoped_types(
                &impl_target,
                target_ty,
                ScopedTypeCmp::new(
                    BoundScope::new(icid, imod, &imp_inline),
                    BoundScope::new(impl_crate, impl_mod, impl_inline),
                    param_env,
                ),
                0,
            ) == BoundResult::Satisfied
            {
                return BoundResult::Satisfied;
            }
        }
        BoundResult::Unsatisfied
    }
}

/// Rust language primitives and synthetic placeholders that can NEVER be a `DefKind::TypeAlias`
/// or user-defined path item in `resolve_type_cached`.
#[inline]
pub(super) fn is_non_alias_builtin_head(head: &str) -> bool {
    matches!(
        head,
        "_" | "Self"
            | "()"
            | "!"
            | "(tuple)"
            | "slice"
            | "(closure)"
            | "(async closure)"
            | "(fn)"
            | "bool"
            | "char"
            | "str"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
    )
}

/// Rust compiler auto traits that never require explicit per-struct `impl` blocks in source code.
#[inline]
pub(in crate::tier2) fn is_auto_trait_name(name: &str) -> bool {
    matches!(
        name,
        "Sized"
            | "MetaSized"
            | "PointeeSized"
            | "Destruct"
            | "Send"
            | "Sync"
            | "Unpin"
            | "UnwindSafe"
            | "RefUnwindSafe"
            | "Freeze"
    )
}

#[inline]
pub(super) fn is_known_non_copy_sysroot_adt(crate_name: &str, adt_head: &str) -> bool {
    match crate_name {
        "alloc" | "std" => matches!(
            adt_head,
            "String"
                | "Vec"
                | "Box"
                | "Rc"
                | "Arc"
                | "Weak"
                | "VecDeque"
                | "BTreeMap"
                | "BTreeSet"
                | "BinaryHeap"
                | "LinkedList"
                | "CString"
                | "OsString"
                | "PathBuf"
                | "HashMap"
                | "HashSet"
                | "File"
                | "BufReader"
                | "BufWriter"
                | "Mutex"
                | "RwLock"
                | "Condvar"
                | "Barrier"
                | "Once"
                | "OnceLock"
                | "JoinHandle"
                | "Command"
                | "Child"
                | "TcpStream"
                | "TcpListener"
                | "UdpSocket"
                | "Sender"
                | "Receiver"
                | "SyncSender"
        ),
        "core" => {
            matches!(
                adt_head,
                "UnsafeCell" | "Cell" | "RefCell" | "OnceCell" | "SyncUnsafeCell"
            ) || crate::std_tables::is_atomic_type_name(adt_head)
        }
        _ => false,
    }
}

#[inline]
pub(super) fn is_known_non_display_sysroot_adt(crate_name: &str, adt_head: &str) -> bool {
    match crate_name {
        "alloc" | "std" => matches!(
            adt_head,
            "Vec"
                | "VecDeque"
                | "LinkedList"
                | "BinaryHeap"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
                | "Path"
                | "PathBuf"
                | "OsStr"
                | "OsString"
                | "CStr"
                | "CString"
                | "File"
                | "Metadata"
                | "FileType"
                | "Mutex"
                | "RwLock"
                | "Condvar"
                | "Barrier"
                | "Once"
                | "OnceLock"
                | "JoinHandle"
                | "Command"
                | "Child"
                | "ExitStatus"
                | "TcpStream"
                | "TcpListener"
                | "UdpSocket"
                | "BufReader"
                | "BufWriter"
                | "Sender"
                | "Receiver"
                | "SyncSender"
                | "Instant"
                | "SystemTime"
                | "Duration"
        ),
        "core" => {
            matches!(
                adt_head,
                "Option"
                    | "Result"
                    | "Duration"
                    | "Range"
                    | "RangeInclusive"
                    | "RangeFrom"
                    | "RangeTo"
                    | "RangeToInclusive"
                    | "RangeFull"
                    | "Cell"
                    | "RefCell"
                    | "OnceCell"
                    | "UnsafeCell"
                    | "SyncUnsafeCell"
                    | "PhantomData"
                    | "Layout"
                    | "TypeId"
                    | "Ordering"
                    | "CStr"
            ) || crate::std_tables::is_atomic_type_name(adt_head)
        }
        _ => false,
    }
}

/// Inspect outer attributes directly preceding `span_start` on a local ADT.
/// Returns `true` only if every attached outer attribute is known to NOT synthesize `target_trait`
/// (rejecting custom proc-macro attributes and unknown custom derive macros).
pub(super) fn adt_leading_attrs_are_trait_benign(
    src: &str,
    span_start: usize,
    target_trait: &str,
) -> bool {
    let end = src.floor_char_boundary(span_start.min(src.len()));
    let floor = src.ceil_char_boundary(end.saturating_sub(2048)).min(end);
    let prefix = &src[floor..end];
    // Walk backward across contiguous comments/whitespace and `#[...]` outer attributes.
    let bytes = prefix.as_bytes();
    let mut pos = bytes.len();
    loop {
        // Skip trailing whitespace and `// ...` lines.
        let before_ws = pos;
        while pos > 0 && bytes[pos - 1].is_ascii_whitespace() {
            pos -= 1;
        }
        // Check if the line we landed on ends with a line comment (`//` or `///`).
        let line_start = prefix[..pos].rfind('\n').map_or(0, |i| i + 1);
        let trimmed_line = prefix[line_start..pos].trim_start();
        if trimmed_line.starts_with("//") {
            pos = line_start;
            continue;
        }
        if pos >= 2 && bytes[pos - 2] == b'*' && bytes[pos - 1] == b'/' {
            // Skip block comment backward.
            if let Some(open) = prefix[..pos - 2].rfind("/*") {
                pos = open;
                continue;
            }
            return false;
        }
        if pos == 0 || bytes[pos - 1] != b']' {
            let _ = before_ws;
            break;
        }
        // Match balanced `[` back to `#[` (rejecting `#![` inner attrs or malformed syntax).
        let mut depth = 0i32;
        let mut i = pos;
        let mut open_brack = None;
        while i > 0 {
            i -= 1;
            match bytes[i] {
                b']' => depth += 1,
                b'[' => {
                    depth -= 1;
                    if depth == 0 {
                        open_brack = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(ob) = open_brack else {
            return false;
        };
        if ob == 0 || bytes[ob - 1] != b'#' {
            break;
        }
        if ob >= 2 && bytes[ob - 1] == b'!' {
            break;
        }
        let attr_body = prefix[ob + 1..pos - 1].trim();
        let attr_head = attr_body
            .split(['(', '='])
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches("::");
        if attr_head == "derive" {
            let Some(inner) = attr_body
                .find('(')
                .and_then(|lp| attr_body.rfind(')').map(|rp| &attr_body[lp + 1..rp]))
            else {
                return false;
            };
            for item in inner.split(',') {
                let name = item.trim().rsplit("::").next().unwrap_or("").trim();
                if name.is_empty() {
                    continue;
                }
                if name == target_trait
                    || !matches!(
                        name,
                        "Debug"
                            | "Clone"
                            | "Copy"
                            | "PartialEq"
                            | "Eq"
                            | "PartialOrd"
                            | "Ord"
                            | "Hash"
                            | "Default"
                    )
                {
                    return false;
                }
            }
        } else if !matches!(
            attr_head,
            "doc"
                | "allow"
                | "warn"
                | "deny"
                | "forbid"
                | "expect"
                | "cfg"
                | "repr"
                | "must_use"
                | "deprecated"
                | "non_exhaustive"
                | "automatically_derived"
        ) {
            return false;
        }
        pos = ob - 1;
    }
    true
}

/// Conservative check whether `src` contains a non-standard macro invocation whose body mentions
/// `ident` (which could expand to `impl Copy for <ident>`).
pub(super) fn file_has_suspicious_macro_for_ident(src: &str, ident: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'!' && i > 0 {
            // Skip `!=`, `#![`, `!expr` (must be preceded by an ident char).
            let prev = bytes[i - 1];
            let next = bytes.get(i + 1).copied();
            if (prev.is_ascii_alphanumeric() || prev == b'_') && next != Some(b'=') {
                // Extract macro name before `!`.
                let mut ns = i;
                while ns > 0 && (bytes[ns - 1].is_ascii_alphanumeric() || bytes[ns - 1] == b'_') {
                    ns -= 1;
                }
                let mname = &src[ns..i];
                // Skip whitespace to opening delimiter `(`, `{`, or `[`.
                let mut k = i + 1;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && matches!(bytes[k], b'(' | b'{' | b'[') {
                    let (open, close) = match bytes[k] {
                        b'(' => (b'(', b')'),
                        b'{' => (b'{', b'}'),
                        _ => (b'[', b']'),
                    };
                    let mut depth = 1i32;
                    let body_start = k + 1;
                    k += 1;
                    while k < bytes.len() && depth > 0 {
                        if bytes[k] == open {
                            depth += 1;
                        } else if bytes[k] == close {
                            depth -= 1;
                        }
                        k += 1;
                    }
                    let is_benign_macro = crate::std_tables::std_format_macro_fmt_arg_index(mname)
                        .is_some()
                        || matches!(
                            mname,
                            "vec"
                                | "dbg"
                                | "matches"
                                | "cfg"
                                | "include"
                                | "include_str"
                                | "include_bytes"
                                | "concat"
                                | "stringify"
                                | "env"
                                | "option_env"
                                | "err_message"
                                | "message"
                                | "log"
                                | "trace"
                                | "debug"
                                | "info"
                                | "warn"
                                | "error"
                        );
                    if !is_benign_macro
                        && let Some(body) = src.get(body_start..k.saturating_sub(1))
                        && contains_ident_word(body, ident)
                    {
                        return true;
                    }
                    i = k;
                    continue;
                }
            }
        }
        i += 1;
    }
    false
}

pub(super) fn contains_ident_word(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() || haystack.len() < ident.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let hb = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(ident) {
        let pos = start + rel;
        let end = pos + ident.len();
        let left_ok = pos == 0 || !is_id(hb[pos - 1]);
        let right_ok = end >= hb.len() || !is_id(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

#[inline]
pub(super) fn classify_std_special_trait_name(name: &str) -> Option<StdSpecialTrait> {
    match name {
        "Send" => Some(StdSpecialTrait::Auto("Send")),
        "Sync" => Some(StdSpecialTrait::Auto("Sync")),
        "Unpin" => Some(StdSpecialTrait::Auto("Unpin")),
        "Sized" => Some(StdSpecialTrait::Auto("Sized")),
        "Destruct" => Some(StdSpecialTrait::Auto("Destruct")),
        "MetaSized" => Some(StdSpecialTrait::Auto("MetaSized")),
        "PointeeSized" => Some(StdSpecialTrait::Auto("PointeeSized")),
        "UnwindSafe" => Some(StdSpecialTrait::Auto("UnwindSafe")),
        "RefUnwindSafe" => Some(StdSpecialTrait::Auto("RefUnwindSafe")),
        "Freeze" => Some(StdSpecialTrait::Auto("Freeze")),
        "Copy" => Some(StdSpecialTrait::Copy),
        "Clone" => Some(StdSpecialTrait::Clone),
        "Display" => Some(StdSpecialTrait::Display),
        "Debug" => Some(StdSpecialTrait::Debug),
        "AsRef" => Some(StdSpecialTrait::AsRef),
        "IntoIterator" => Some(StdSpecialTrait::IntoIterator),
        "Iterator" => Some(StdSpecialTrait::Iterator),
        "Step" => Some(StdSpecialTrait::Step),
        "Not" => Some(StdSpecialTrait::Not),
        _ => None,
    }
}

#[inline]
pub(super) fn canonical_primitive_static(name: &str) -> Option<&'static str> {
    match name {
        "()" => Some("()"),
        "!" => Some("!"),
        _ => crate::std_tables::canonical_named_prim(name),
    }
}

#[inline]
pub(super) fn wrap_ref_ty(inner: &TypeExpr, mutable: bool) -> TypeExpr {
    let mut out = inner.clone();
    out.push_outer_wrapper(if mutable {
        OuterWrapper::MutableRef
    } else {
        OuterWrapper::SharedRef
    });
    out
}

#[inline]
pub(super) fn classify_explicit_sysroot_trait_path(segs: &[&str]) -> Option<StdSpecialTrait> {
    if segs.len() != 3 || !matches!(segs[0], "core" | "std") {
        return None;
    }
    match (segs[1], segs[2]) {
        ("marker", "Send") => Some(StdSpecialTrait::Auto("Send")),
        ("marker", "Sync") => Some(StdSpecialTrait::Auto("Sync")),
        ("marker", "Unpin") => Some(StdSpecialTrait::Auto("Unpin")),
        ("marker", "Sized") => Some(StdSpecialTrait::Auto("Sized")),
        ("marker", "Destruct") => Some(StdSpecialTrait::Auto("Destruct")),
        ("marker", "MetaSized") => Some(StdSpecialTrait::Auto("MetaSized")),
        ("marker", "PointeeSized") => Some(StdSpecialTrait::Auto("PointeeSized")),
        ("marker", "Freeze") => Some(StdSpecialTrait::Auto("Freeze")),
        ("marker", "Copy") => Some(StdSpecialTrait::Copy),
        ("clone", "Clone") => Some(StdSpecialTrait::Clone),
        ("panic", "UnwindSafe") => Some(StdSpecialTrait::Auto("UnwindSafe")),
        ("panic", "RefUnwindSafe") => Some(StdSpecialTrait::Auto("RefUnwindSafe")),
        ("fmt", "Display") => Some(StdSpecialTrait::Display),
        ("fmt", "Debug") => Some(StdSpecialTrait::Debug),
        ("convert", "AsRef") => Some(StdSpecialTrait::AsRef),
        ("iter", "IntoIterator") => Some(StdSpecialTrait::IntoIterator),
        ("iter", "Iterator") => Some(StdSpecialTrait::Iterator),
        ("iter", "Step") => Some(StdSpecialTrait::Step),
        ("ops", "Not") => Some(StdSpecialTrait::Not),
        _ => None,
    }
}

#[inline]
pub(super) fn with_canonical_head<'a>(
    ty: &'a TypeExpr,
    canonical_head: &str,
) -> std::borrow::Cow<'a, TypeExpr> {
    if ty.path.last().map(String::as_str) == Some(canonical_head) {
        std::borrow::Cow::Borrowed(ty)
    } else {
        let mut c = ty.clone();
        c.path = vec![canonical_head.to_owned()];
        std::borrow::Cow::Owned(c)
    }
}

#[inline]
pub(super) fn is_callable_trait_name(name: &str) -> bool {
    matches!(
        name,
        "Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce"
    )
}

/// Built-in Rust primitive trait implementations (often generated via `core` macros like
/// `impl_hash_int!` / `eq_impl!` that may not materialize as explicit `impl` defs in shards),
/// plus shared-reference `Clone`/`Copy` (`impl<T: ?Sized> Clone/Copy for &T`) and primitive `Display`.
pub(in crate::tier2) fn primitive_satisfies_std_trait(wty: &WorldTy, trait_name: &str) -> bool {
    match wty {
        WorldTy::Bool | WorldTy::Char | WorldTy::Int(_) | WorldTy::Uint(_) => matches!(
            trait_name,
            "Eq" | "PartialEq"
                | "Ord"
                | "PartialOrd"
                | "Hash"
                | "Clone"
                | "Copy"
                | "Debug"
                | "Display"
                | "ToString"
                | "Default"
                | "Step"
        ),
        WorldTy::Float(_) => matches!(
            trait_name,
            "PartialEq"
                | "PartialOrd"
                | "Clone"
                | "Copy"
                | "Debug"
                | "Display"
                | "ToString"
                | "Default"
        ),
        WorldTy::Str => matches!(
            trait_name,
            "Eq" | "PartialEq" | "Ord" | "PartialOrd" | "Hash" | "Debug" | "Display" | "ToString"
        ),
        WorldTy::RawPtr(..) => matches!(
            trait_name,
            "Copy" | "Clone" | "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Hash" | "Debug"
        ),
        WorldTy::Ref(_, inner, mutbl) => {
            if *mutbl == Mutability::Not && matches!(trait_name, "Clone" | "Copy") {
                return true;
            }
            if matches!(
                trait_name,
                "Eq" | "PartialEq"
                    | "Ord"
                    | "PartialOrd"
                    | "Hash"
                    | "Debug"
                    | "Display"
                    | "ToString"
            ) {
                return primitive_satisfies_std_trait(inner, trait_name);
            }
            false
        }
        WorldTy::Tuple(elems) if elems.len() <= 12 => {
            matches!(
                trait_name,
                "Eq" | "PartialEq"
                    | "Ord"
                    | "PartialOrd"
                    | "Hash"
                    | "Clone"
                    | "Copy"
                    | "Debug"
                    | "Default"
            ) && elems
                .iter()
                .all(|e| primitive_satisfies_std_trait(e, trait_name))
        }
        WorldTy::Slice(elem) => {
            matches!(
                trait_name,
                "Eq" | "PartialEq" | "Ord" | "PartialOrd" | "Hash" | "Debug"
            ) && primitive_satisfies_std_trait(elem, trait_name)
        }
        _ => false,
    }
}

impl<'r> Tier2Session<'r> {
    /// Sound element-wise structural satisfaction for Rust's macro-generated stdlib tuple
    /// (`tuple_impls!`, arity <= 12) and slice (`[T]`) impls (`PartialEq`, `Eq`, `PartialOrd`,
    /// `Ord`, `Hash`, `Clone`, `Copy`, `Debug`, `Default`) when elements include concrete ADTs
    /// (e.g. `(String, u16): PartialEq + Ord`, `(u16, u32, String, u64): Eq + Hash`).
    pub(in crate::tier2) fn structural_ty_satisfies_std_trait(
        &mut self,
        clauses: &[WorldClause],
        wty: &WorldTy,
        tid: TyDefId,
        trait_name: &str,
        depth: u8,
    ) -> bool {
        if depth >= 4 {
            return false;
        }
        match wty {
            WorldTy::Tuple(elems)
                if elems.len() <= 12
                    && matches!(
                        trait_name,
                        "Eq" | "PartialEq"
                            | "Ord"
                            | "PartialOrd"
                            | "Hash"
                            | "Clone"
                            | "Copy"
                            | "Debug"
                            | "Default"
                    ) =>
            {
                elems.iter().all(|e| {
                    primitive_satisfies_std_trait(e, trait_name)
                        || self.structural_ty_satisfies_std_trait(
                            clauses,
                            e,
                            tid,
                            trait_name,
                            depth + 1,
                        )
                        || matches!(
                            self.prove_trait_goal_checked(clauses, e, tid, &[]),
                            SolverOutcome::Done(true)
                        )
                })
            }
            WorldTy::Slice(elem)
                if matches!(
                    trait_name,
                    "Eq" | "PartialEq" | "Ord" | "PartialOrd" | "Hash" | "Debug"
                ) =>
            {
                primitive_satisfies_std_trait(elem, trait_name)
                    || self.structural_ty_satisfies_std_trait(
                        clauses,
                        elem,
                        tid,
                        trait_name,
                        depth + 1,
                    )
                    || matches!(
                        self.prove_trait_goal_checked(clauses, elem, tid, &[]),
                        SolverOutcome::Done(true)
                    )
            }
            WorldTy::Ref(_, inner, mutbl) => {
                if *mutbl == Mutability::Not && matches!(trait_name, "Clone" | "Copy") {
                    return true;
                }
                if matches!(
                    trait_name,
                    "Eq" | "PartialEq" | "Ord" | "PartialOrd" | "Hash" | "Debug" | "Display"
                ) {
                    return self.structural_ty_satisfies_std_trait(
                        clauses,
                        inner,
                        tid,
                        trait_name,
                        depth + 1,
                    );
                }
                false
            }
            _ => false,
        }
    }
}

/// Inspect the real arms of a same-crate `macro_rules!` definition and classify simple,
/// unambiguous return shapes (constant enum-variant macros like `T![...]` -> `SyntaxKind`,
/// or unit assertion/statement macros like `assert_eq_printed!` -> `()`).
pub(super) fn classify_macro_rules_shape(
    macro_src: &str,
    crate_id: u16,
    owner_mod: u32,
) -> Option<SameCrateMacroShape> {
    let open = macro_src.find('{')?;
    let close = macro_src.rfind('}')?;
    if close <= open + 1 {
        return None;
    }
    let body = &macro_src[open + 1..close];
    let bytes = body.as_bytes();
    let mut i = 0usize;
    let mut arms: Vec<&str> = Vec::new();
    while i + 1 < bytes.len() && arms.len() < 12 {
        if bytes[i] == b'=' && bytes[i + 1] == b'>' {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'{' | b'(' | b'[') {
                let open_b = bytes[i];
                let close_b = match open_b {
                    b'{' => b'}',
                    b'(' => b')',
                    _ => b']',
                };
                let start = i + 1;
                let mut depth = 1i32;
                i += 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == open_b {
                        depth += 1;
                    } else if bytes[i] == close_b {
                        depth -= 1;
                    }
                    i += 1;
                }
                if depth == 0 && i > start {
                    arms.push(body[start..i - 1].trim());
                }
                continue;
            }
        }
        i += 1;
    }
    if arms.is_empty() {
        return None;
    }

    // Pattern A: Every inspected arm expands to `$crate::Type::Variant` (or `Type::Variant`)
    // sharing the same enum `Type` name!
    let mut common_ty: Option<String> = None;
    let mut all_fixed_variant = true;
    for arm in &arms {
        let compact: String = arm.chars().filter(|c| !c.is_whitespace()).collect();
        let trimmed = compact.strip_prefix("$crate::").unwrap_or(&compact);
        let segs: Vec<&str> = trimmed.split("::").collect();
        if segs.len() >= 2
            && segs.iter().all(|s| {
                !s.is_empty()
                    && !s.starts_with('$')
                    && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            })
        {
            let ty_seg = segs[segs.len() - 2];
            if ty_seg
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_uppercase())
            {
                match &common_ty {
                    None => common_ty = Some(ty_seg.to_owned()),
                    Some(prev) if prev == ty_seg => {}
                    Some(_) => {
                        all_fixed_variant = false;
                        break;
                    }
                }
                continue;
            }
        }
        all_fixed_variant = false;
        break;
    }
    if all_fixed_variant && let Some(tname) = common_ty {
        let mut ty = TypeExpr::simple(tname);
        ty.origin = Some((crate_id, owner_mod));
        return Some(SameCrateMacroShape::FixedType(ty));
    }

    // Pattern B: Every inspected arm is a unit statement / assertion block ending with `;`
    // (or `assert!`/`assert_eq!`/`assert_ne!`/`panic!`).
    let all_unit = arms.iter().all(|arm| {
        arm.is_empty()
            || arm.ends_with(';')
            || arm.starts_with("assert_eq!")
            || arm.starts_with("assert_ne!")
            || arm.starts_with("assert!")
            || arm.starts_with("panic!")
    });
    if all_unit {
        return Some(SameCrateMacroShape::Unit);
    }

    None
}
