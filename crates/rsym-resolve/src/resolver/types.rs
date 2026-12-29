//! Type expression resolution, type alias unwrapping, field lookup, and primitive types.

use rsym_store::{DefKind, Visibility, hash64_str, unpack_kind, unpack_vis};

use super::*;
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{parse_type_alias_target, strip_raw_ident};
use crate::types::GlobalDefId;

impl Resolver {
    /// Resolve a parsed `TypeExpr` with live `DirtyOverlay` support.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_type_expr_with_overlay(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        if ty.path.is_empty() || depth > MAX_RESOLVE_DEPTH {
            return Vec::new();
        }
        let segs: Vec<&str> = ty.path.iter().map(String::as_str).collect();
        if let Some((orig_crate, raw_orig_mod)) = ty.origin {
            let (orig_crate, orig_mod, orig_inline) =
                Self::decode_origin_scope(orig_crate, raw_orig_mod, overlay);
            if (orig_crate, orig_mod) != (from_crate, from_mod) || orig_inline != inline_mod_path {
                // Fast zero-`CrateModTree` lookup: if `ty` is a single-segment concrete type defined
                // directly in `(orig_crate, orig_mod)` (outside any overlay inline module), resolve
                // via FST + `def_owner_mod_fast` without constructing `CrateModTree`s!
                if orig_inline.is_empty()
                    && !ty.is_global
                    && segs.len() == 1
                    && let Some(fast_hits) =
                        self.lookup_direct_type_in_mod_fast(orig_crate, orig_mod, segs[0], overlay)
                {
                    return fast_hits;
                }
                let orig_is_sysroot = matches!(
                    self.world().crate_name(orig_crate),
                    "core" | "alloc" | "std"
                );
                if !orig_is_sysroot {
                    let orig_hits = self.resolve_path_with_overlay(
                        orig_crate,
                        orig_mod,
                        orig_inline,
                        None,
                        &segs,
                        ty.is_global,
                        depth,
                        overlay,
                    );
                    if !orig_hits.is_empty() {
                        return orig_hits;
                    }
                } else {
                    // Zero-`CrateModTree` fast path for multi-segment or re-exported sysroot types
                    // (e.g. `io::Result<Metadata>` returned from `std::path::Path::metadata()`).
                    if let Some(sys_hits) =
                        self.lookup_sysroot_type_in_origin_fast(orig_crate, &segs)
                    {
                        return sys_hits;
                    }
                    // Next check `from_crate` (which uses the zero-`CrateModTree` prelude fast path)
                    // before ever paying for `CrateModTree(std)`.
                    let from_hits = self.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_mod_path,
                        enclosing_item,
                        &segs,
                        ty.is_global,
                        depth,
                        overlay,
                    );
                    if !from_hits.is_empty() {
                        return from_hits;
                    }
                    let orig_hits = self.resolve_path_with_overlay(
                        orig_crate,
                        orig_mod,
                        orig_inline,
                        None,
                        &segs,
                        ty.is_global,
                        depth,
                        overlay,
                    );
                    if !orig_hits.is_empty() {
                        return orig_hits;
                    }
                    return Vec::new();
                }
            }
        }
        self.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_mod_path,
            enclosing_item,
            &segs,
            ty.is_global,
            depth,
            overlay,
        )
    }

    /// Zero-`CrateModTree` O(1) lookup for qualified or re-exported public sysroot types
    /// (e.g. `io::Result`, `fs::Metadata`, `sync::Mutex`, `Option`, `Vec`) without ever
    /// constructing `CrateModTree(std)` / `CrateModTree(core)` / `CrateModTree(alloc)`.
    pub(crate) fn lookup_sysroot_type_in_origin_fast(
        &self,
        orig_crate: u16,
        segs: &[&str],
    ) -> Option<Vec<GlobalDefId>> {
        let last = *segs.last()?;
        let mod_hint = if segs.len() >= 2 {
            Some(segs[segs.len() - 2])
        } else {
            None
        };
        let world = self.world();

        // Bare Rust standard prelude types (`Result`, `Option`, `Vec`, `String`, `Box`) inside
        // sysroot modules (e.g. `std::sync::poison::LockResult = Result<T, PoisonError<T>>`) MUST
        // resolve directly to their canonical `core`/`alloc` enum/struct definition — NEVER to an
        // unrelated submodule type alias such as `std::thread::Result`!
        if mod_hint.is_none()
            && let Some((canon_crate, canon_kind)) = match last {
                "Result" | "Option" => Some(("core", DefKind::Enum)),
                "Vec" | "String" | "Box" => Some(("alloc", DefKind::Struct)),
                _ => None,
            }
        {
            let mut canon_hits: Vec<GlobalDefId> = Vec::new();
            for (cid, ldef, kind) in world.lookup_exact_symbol(last) {
                if kind != canon_kind || world.crate_name(cid) != canon_crate {
                    continue;
                }
                let Some(sh) = self.cache.get_shard(cid) else {
                    continue;
                };
                let view = sh.view();
                let Some(rec) = view.defs().get(ldef as usize) else {
                    continue;
                };
                if unpack_vis(rec.kind_flags) != Visibility::Pub {
                    continue;
                }
                let (cfg_id, _) = view.def_sig(rec);
                if !world.is_cfg_active(cid, cfg_id) {
                    continue;
                }
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                };
                if !canon_hits.contains(&gid) {
                    canon_hits.push(gid);
                }
            }
            if canon_hits.len() == 1 {
                return Some(canon_hits);
            }
        }

        let mut preferred: Vec<GlobalDefId> = Vec::new();
        let mut secondary: Vec<GlobalDefId> = Vec::new();
        for (cid, ldef, kind) in world.lookup_exact_symbol(last) {
            if !matches!(
                kind,
                DefKind::Struct
                    | DefKind::Enum
                    | DefKind::Union
                    | DefKind::TypeAlias
                    | DefKind::Trait
            ) {
                continue;
            }
            let cname = world.crate_name(cid);
            if cid != orig_crate && !matches!(cname, "core" | "alloc" | "std") {
                continue;
            }
            let Some(sh) = self.cache.get_shard(cid) else {
                continue;
            };
            let view = sh.view();
            let Some(rec) = view.defs().get(ldef as usize) else {
                continue;
            };
            if unpack_vis(rec.kind_flags) != Visibility::Pub {
                continue;
            }
            let (cfg_id, _) = view.def_sig(rec);
            if !world.is_cfg_active(cid, cfg_id) {
                continue;
            }
            let fp = view.file_path(rec.file_id);
            if fp.contains("/sys/") || fp.contains("\\sys\\") {
                continue;
            }
            let gid = GlobalDefId {
                crate_id: cid,
                local_def: ldef,
            };
            if let Some(mh) = mod_hint {
                let owner_mod = Self::def_owner_mod_fast(&view, ldef);
                let owner_matches = owner_mod != MOD_ROOT
                    && view
                        .defs()
                        .get(owner_mod as usize)
                        .is_some_and(|m| strip_raw_ident(view.def_name(m)) == mh);
                let path_matches = fp.contains(&format!("/{mh}/"))
                    || fp.contains(&format!("/{mh}.rs"))
                    || fp.contains(&format!("\\{mh}\\"))
                    || fp.contains(&format!("\\{mh}.rs"));
                if owner_matches || path_matches {
                    if cid == orig_crate {
                        if !preferred.contains(&gid) {
                            preferred.push(gid);
                        }
                    } else if !secondary.contains(&gid) {
                        secondary.push(gid);
                    }
                }
            } else if cid == orig_crate {
                if !preferred.contains(&gid) {
                    preferred.push(gid);
                }
            } else if !secondary.contains(&gid) {
                secondary.push(gid);
            }
        }
        if mod_hint.is_some() {
            if preferred.len() == 1 {
                return Some(preferred);
            }
            if preferred.is_empty() && secondary.len() == 1 {
                return Some(secondary);
            }
            return None;
        }
        // For unprefixed single-segment names, only fast-return when there is a single
        // unambiguous non-`/sys/` sysroot definition (or all candidates agree in `orig_crate`
        // with no competing `core`/`alloc`/`std` definition to avoid submodule aliases hijacking
        // types imported from `core`/`alloc`).
        if preferred.len() == 1 && secondary.is_empty() {
            return Some(preferred);
        }
        if preferred.is_empty() && secondary.len() == 1 {
            return Some(secondary);
        }
        None
    }

    /// Zero-`CrateModTree` O(1) lookup for a type (`Struct`, `Enum`, `Union`, `TypeAlias`, `Trait`)
    /// directly declared in `(crate_id, owner_mod)`.
    pub(crate) fn lookup_direct_type_in_mod_fast(
        &self,
        crate_id: u16,
        owner_mod: u32,
        name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<Vec<GlobalDefId>> {
        let mut hits: Vec<GlobalDefId> = Vec::new();
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(crate_id, owner_mod) {
                if !self.is_overlay_file_active(of, overlay) {
                    continue;
                }
                for d in &of.defs {
                    if !d.inline_mod_path.is_empty()
                        || d.parent_overlay.is_some()
                        || !matches!(
                            d.kind,
                            DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::TypeAlias
                                | DefKind::Trait
                        )
                        || strip_raw_ident(&d.name) != name
                        || !self.is_overlay_def_cfg_active(of, d)
                    {
                        continue;
                    }
                    let gid = of.global_def_id(d.idx);
                    if !hits.contains(&gid) {
                        hits.push(gid);
                    }
                }
            }
        }
        let world = self.world();
        let mut shard_opt = None;
        for (cid, ldef, kind) in world.lookup_exact_symbol(name) {
            if cid != crate_id
                || !matches!(
                    kind,
                    DefKind::Struct
                        | DefKind::Enum
                        | DefKind::Union
                        | DefKind::TypeAlias
                        | DefKind::Trait
                )
            {
                continue;
            }
            let sh = match shard_opt.as_ref() {
                Some(s) => s,
                None => {
                    shard_opt = self.cache.get_shard(crate_id);
                    match shard_opt.as_ref() {
                        Some(s) => s,
                        None => break,
                    }
                }
            };
            let view = sh.view();
            let Some(rec) = view.defs().get(ldef as usize) else {
                continue;
            };
            if overlay.is_some_and(|ov| ov.is_file_dirty(crate_id, rec.file_id)) {
                continue;
            }
            let (cfg_id, _) = view.def_sig(rec);
            if !world.is_cfg_active(crate_id, cfg_id) {
                continue;
            }
            if Self::def_owner_mod_fast(&view, ldef) == owner_mod {
                let gid = GlobalDefId {
                    crate_id,
                    local_def: ldef,
                };
                if !hits.contains(&gid) {
                    hits.push(gid);
                }
            }
        }
        (!hits.is_empty()).then_some(hits)
    }

    /// Unwrap a chain of `TypeAlias` definitions down to the concrete underlying type definition.
    pub fn unwrap_type_alias_with_overlay(
        &self,
        def_id: GlobalDefId,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
    ) -> GlobalDefId {
        let mut state = ResolveState::default();
        self.unwrap_type_alias_inner(def_id, depth, overlay, &mut state)
    }

    pub(super) fn unwrap_type_alias_inner(
        &self,
        def_id: GlobalDefId,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        state: &mut ResolveState,
    ) -> GlobalDefId {
        if depth > state.max_depth || state.exhausted() {
            return def_id;
        }
        let cycle_key = (def_id.crate_id, def_id.local_def, 0xA11A_5000_0000_0001);
        if !state.active.insert(cycle_key) {
            state.cycle_hit = true;
            return def_id;
        }
        let out = self.unwrap_type_alias_body(def_id, depth, overlay, state);
        state.active.remove(&cycle_key);
        out
    }

    fn unwrap_type_alias_body(
        &self,
        def_id: GlobalDefId,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
        state: &mut ResolveState,
    ) -> GlobalDefId {
        if is_overlay_def(def_id.local_def) {
            if let Some(ov) = overlay
                && let Some((of, odef)) = ov.get_def(def_id)
                && odef.kind == DefKind::TypeAlias
                && let Some(target_ty) = parse_type_alias_target(&odef.signature)
            {
                let segs: Vec<&str> = target_ty.path.iter().map(String::as_str).collect();
                let resolved = self.resolve_targets(
                    ResolveScope {
                        crate_id: of.crate_id,
                        mod_id: of.owning_mod,
                        inline_mod_path: &odef.inline_mod_path,
                        enclosing_item: None,
                        overlay,
                    },
                    (&segs, target_ty.is_global),
                    depth + 1,
                    state,
                );
                if let Some(first) = resolved.into_iter().find_map(|t| match t {
                    Target::Def(d) => Some(d),
                    _ => None,
                }) && first != def_id
                {
                    return self.unwrap_type_alias_inner(first, depth + 1, overlay, state);
                }
            }
            return def_id;
        }
        let Some(shard) = self.cache.get_shard(def_id.crate_id) else {
            return def_id;
        };
        let view = shard.view();
        let Some(def) = view.defs().get(def_id.local_def as usize) else {
            return def_id;
        };
        if unpack_kind(def.kind_flags) != DefKind::TypeAlias {
            return def_id;
        }
        let (_, sig) = view.def_sig(def);
        let Some(target_ty) = parse_type_alias_target(sig) else {
            return def_id;
        };
        let alias_mod = Self::def_owner_mod_fast(&view, def_id.local_def);
        let segs: Vec<&str> = target_ty.path.iter().map(String::as_str).collect();
        let resolved = self.resolve_targets(
            ResolveScope {
                crate_id: def_id.crate_id,
                mod_id: alias_mod,
                inline_mod_path: &[],
                enclosing_item: None,
                overlay,
            },
            (&segs, target_ty.is_global),
            depth + 1,
            state,
        );
        if let Some(first) = resolved.into_iter().find_map(|t| match t {
            Target::Def(d) => Some(d),
            _ => None,
        }) && first != def_id
        {
            return self.unwrap_type_alias_inner(first, depth + 1, overlay, state);
        }
        def_id
    }

    /// Resolve a struct/union field `field_name` on `ty_def`, consulting live `DirtyOverlay`.
    pub fn resolve_field_with_overlay(
        &self,
        ty_def: GlobalDefId,
        field_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let concrete = self.unwrap_type_alias_with_overlay(ty_def, 0, overlay);
        let target = strip_raw_ident(field_name);
        let mut out = Vec::new();

        if is_overlay_def(concrete.local_def) {
            if let Some(ov) = overlay
                && let Some((of, odef)) = ov.get_def(concrete)
            {
                for c in of.children_of(odef.idx) {
                    if c.kind == DefKind::Field && strip_raw_ident(&c.name) == target {
                        out.push(of.global_def_id(c.idx));
                    }
                }
            }
            return out;
        }

        // Also check if this shard struct's file is currently dirty (or shadowed via deleted include) in `DirtyOverlay`!
        if let Some(ov) = overlay
            && let Some(shard) = self.cache.get_shard(concrete.crate_id)
            && let Some(d) = shard.view().defs().get(concrete.local_def as usize)
        {
            if let Some(of) = ov.get(concrete.crate_id, d.file_id) {
                let sname = strip_raw_ident(shard.view().def_name(d));
                if let Some(od) = of.defs.iter().find(|x| {
                    matches!(x.kind, DefKind::Struct | DefKind::Union)
                        && strip_raw_ident(&x.name) == sname
                }) {
                    for c in of.children_of(od.idx) {
                        if c.kind == DefKind::Field && strip_raw_ident(&c.name) == target {
                            push_unique(&mut out, of.global_def_id(c.idx));
                        }
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            } else if ov.is_file_dirty(concrete.crate_id, d.file_id) {
                return Vec::new();
            }
        }

        let Some(shard) = self.cache.get_shard(concrete.crate_id) else {
            return Vec::new();
        };
        let Some(tree) = self.get_mod_tree(concrete.crate_id) else {
            return Vec::new();
        };
        let view = shard.view();
        let defs = view.defs();

        if let Some(children) = tree.parent_children(concrete.local_def) {
            for &child_idx in children {
                if let Some(cdef) = defs.get(child_idx as usize)
                    && unpack_kind(cdef.kind_flags) == DefKind::Field
                    && strip_raw_ident(view.def_name(cdef)) == target
                {
                    out.push(GlobalDefId {
                        crate_id: concrete.crate_id,
                        local_def: child_idx,
                    });
                }
            }
        }
        out
    }

    /// Canonical name for Rust primitive types that can live under `core::primitive::*` or carry
    /// inherent associated items (e.g. `u8::MAX`, `str::len`, `bool::then`).
    pub(crate) fn canonical_primitive_type(name: &str) -> Option<&'static str> {
        crate::std_tables::canonical_named_prim(strip_raw_ident(name))
    }

    /// Resolve a scoped path (`u8`, `core::primitive::u8`, `::std::primitive::u16`, imported
    /// `Word` via `use std::primitive::u16 as Word;`, or `pr::u16` via `use std::primitive as pr;`)
    /// to its canonical Rust primitive identity while strictly honoring local shadowing
    /// (`struct u16;`, `mod std { pub mod primitive { ... } }`, inactive `#[cfg]` imports).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_primitive_path(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        segs: &[&str],
        is_global: bool,
        fn_local_uses: &[crate::module_tree::ParsedImport],
        overlay: Option<&DirtyOverlay>,
    ) -> Option<&'static str> {
        self.resolve_primitive_path_inner(
            ResolveScope {
                crate_id: from_crate,
                mod_id: from_mod,
                inline_mod_path,
                enclosing_item: None,
                overlay,
            },
            (segs, is_global),
            fn_local_uses,
            0,
        )
    }

    pub(super) fn resolve_primitive_path_inner(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        fn_local_uses: &[crate::module_tree::ParsedImport],
        depth: u8,
    ) -> Option<&'static str> {
        let ResolveScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline_mod_path,
            overlay,
            ..
        } = scope;
        let (segs, is_global) = path;
        if segs.is_empty() || depth > 4 {
            return None;
        }
        let seg0 = strip_raw_ident(segs[0]);

        // Helper: find active explicit `use` imports in current scope whose local name == `seg0`.
        let collect_explicit_imports_for =
            |target_name: &str| -> Vec<crate::module_tree::ParsedImport> {
                let mut imps = Vec::new();
                for imp in fn_local_uses {
                    if !imp.is_glob
                        && !imp.is_extern_crate
                        && imp.alias != "_"
                        && !imp.path.is_empty()
                        && imp.local_name() == Some(target_name)
                    {
                        imps.push(imp.clone());
                    }
                }
                if let Some(ov) = overlay {
                    for of in ov.files_in_mod(from_crate, from_mod) {
                        for (imp_idx, imp) in of.imports_with_idx_in_mod(inline_mod_path) {
                            if !self.is_overlay_import_cfg_active(of, imp_idx) {
                                continue;
                            }
                            if !imp.is_glob
                                && !imp.is_extern_crate
                                && imp.alias != "_"
                                && !imp.path.is_empty()
                                && imp.local_name() == Some(target_name)
                            {
                                imps.push(imp.clone());
                            }
                        }
                    }
                }
                if let Some(tree) = self.get_mod_tree(from_crate) {
                    let mut shard_mod = Some(from_mod);
                    for mseg in inline_mod_path {
                        shard_mod = shard_mod.and_then(|cm| {
                            let cands = tree.mod_item_defs(cm, mseg.as_str())?;
                            let shard = self.cache.get_shard(from_crate)?;
                            let defs = shard.view().defs();
                            cands.iter().copied().find(|&d| {
                                defs.get(d as usize)
                                    .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                            })
                        });
                    }
                    if let Some(sm) = shard_mod {
                        for imp in tree.mod_imports(sm) {
                            if overlay
                                .is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id))
                            {
                                continue;
                            }
                            if !imp.is_glob
                                && !imp.is_extern_crate
                                && imp.alias != "_"
                                && !imp.path_is_empty()
                                && imp.local_name() == Some(target_name)
                            {
                                imps.push(imp.to_parsed());
                            }
                        }
                    }
                }
                imps
            };

        // 1. Single-segment path: bare primitive (`u8`) or imported alias (`use std::primitive::u16 as Word;`).
        if segs.len() == 1 && !is_global {
            let resolved = self.resolve_path_with_overlay(
                from_crate,
                from_mod,
                inline_mod_path,
                None,
                &[seg0],
                false,
                0,
                overlay,
            );
            let shadowed_by_def = resolved.iter().any(|&gid| {
                self.def_info(gid, overlay).is_some_and(|di| {
                    matches!(
                        di.kind,
                        DefKind::Struct
                            | DefKind::Enum
                            | DefKind::Union
                            | DefKind::TypeAlias
                            | DefKind::Trait
                            | DefKind::Module
                    )
                })
            });
            if shadowed_by_def {
                return None;
            }
            let matching_imps = collect_explicit_imports_for(seg0);
            if !matching_imps.is_empty() {
                for imp in &matching_imps {
                    let next: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    if let Some(prim) = self.resolve_primitive_path_inner(
                        scope,
                        (&next, imp.is_global),
                        fn_local_uses,
                        depth + 1,
                    ) {
                        return Some(prim);
                    }
                }
                // An active explicit `use ... as <seg0>;` shadows bare primitive `<seg0>` even if
                // it does not point to a primitive.
                return None;
            }
            return Self::canonical_primitive_type(seg0);
        }

        // 2. Multi-segment path: `core::primitive::u8`, `::std::primitive::u16`, `pr::u16`, etc.
        let prim = Self::canonical_primitive_type(segs[segs.len() - 1])?;
        let prefix = &segs[..segs.len() - 1];

        // 2a. When sysroot `core` (or `std`) is indexed, verify the prefix resolves to the true
        //     sysroot `core::primitive` module (rejecting `mod std { pub mod primitive { ... } }`
        //     or unrelated crates).
        let sys_ids = self.sysroot_crate_ids();
        let has_sysroot = sys_ids.iter().any(|x| x.is_some());
        if has_sysroot {
            let mut prefix_defs = self.resolve_path_with_overlay(
                from_crate,
                from_mod,
                inline_mod_path,
                None,
                prefix,
                is_global,
                0,
                overlay,
            );
            if prefix_defs.is_empty() && !is_global && !fn_local_uses.is_empty() {
                for imp in fn_local_uses {
                    if !imp.is_glob
                        && !imp.is_extern_crate
                        && imp.alias != "_"
                        && !imp.path.is_empty()
                        && imp.local_name() == Some(seg0)
                    {
                        let mut full: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        full.extend_from_slice(&prefix[1..]);
                        for d in self.resolve_path_with_overlay(
                            from_crate,
                            from_mod,
                            inline_mod_path,
                            None,
                            &full,
                            imp.is_global,
                            0,
                            overlay,
                        ) {
                            push_unique(&mut prefix_defs, d);
                        }
                    }
                }
            }
            if !prefix_defs.is_empty() {
                let is_sysroot_primitive_mod = prefix_defs.iter().any(|&gid| {
                    sys_ids.contains(&Some(gid.crate_id))
                        && self
                            .def_info(gid, overlay)
                            .is_some_and(|di| di.kind == DefKind::Module && di.name == "primitive")
                });
                let has_non_sysroot_shadow = prefix_defs
                    .iter()
                    .any(|&gid| !sys_ids.contains(&Some(gid.crate_id)));
                return if is_sysroot_primitive_mod && !has_non_sysroot_shadow {
                    Some(prim)
                } else {
                    None
                };
            }
        }

        // 2b. Fallback for `--no-std` worlds (no sysroot crates indexed): verify `(core|std)::primitive`
        //     identity directly without shadowing, and follow explicit module aliases (`use std::primitive as pr;`).
        if prefix.len() == 2 && matches!(prefix[0], "core" | "std") && prefix[1] == "primitive" {
            if is_global {
                if let Some(ext_cid) =
                    self.resolve_extern_crate_with_overlay(from_crate, prefix[0], overlay)
                    && !matches!(self.world().crate_name(ext_cid), "core" | "std")
                {
                    return None;
                }
                return Some(prim);
            }
            let root_defs = self.resolve_path_with_overlay(
                from_crate,
                from_mod,
                inline_mod_path,
                None,
                &[prefix[0]],
                false,
                0,
                overlay,
            );
            let root_shadowed = root_defs.iter().any(|&gid| {
                !matches!(
                    self.world().crate_name(gid.crate_id),
                    "core" | "alloc" | "std"
                )
            });
            if root_shadowed {
                return None;
            }
            return Some(prim);
        }

        if !is_global {
            let matching_imps = collect_explicit_imports_for(seg0);
            for imp in &matching_imps {
                let mut next: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                next.extend_from_slice(&segs[1..]);
                if let Some(p) = self.resolve_primitive_path_inner(
                    scope,
                    (&next, imp.is_global),
                    fn_local_uses,
                    depth + 1,
                ) {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Resolve an inherent associated item (e.g. `MAX`, `BITS`, `from_be_bytes`) on a Rust
    /// primitive type (`u8`, `i32`, `f64`, `bool`, `char`, `str`, ...) strictly within sysroot
    /// inherent `impl <prim>` blocks (never matching other integer/float types).
    pub(crate) fn resolve_primitive_assoc_item(
        &self,
        prim_name: &str,
        item_name: &str,
        kind_filter: impl Fn(DefKind) -> bool,
    ) -> Vec<GlobalDefId> {
        let clean_item = strip_raw_ident(item_name);
        let sys_ids = self.sysroot_crate_ids();
        let world = self.world();
        let impl_recs = world.impls_for_self_ty(hash64_str(prim_name));
        if impl_recs.is_empty() {
            return Vec::new();
        }
        let mut syms_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        let raw_name = format!("r#{clean_item}");
        for lookup in [clean_item, raw_name.as_str()] {
            for (cid, ldef, kind) in world.lookup_exact_symbol(lookup) {
                if sys_ids.contains(&Some(cid)) && kind_filter(kind) {
                    syms_by_crate.entry(cid).or_default().push(ldef);
                }
            }
        }
        if syms_by_crate.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for rec in &impl_recs {
            if rec.trait_key != 0 {
                continue;
            }
            let impl_crate = rec.crate_idx();
            let Some(cand_cidxs) = syms_by_crate.get(&impl_crate) else {
                continue;
            };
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
            let (_, impl_sig) = view.def_sig(impl_def);
            let hdr = parse_impl_header(impl_sig);
            if hdr.self_type_head != prim_name
                || hdr.self_type_path.len() != 1
                || hdr.self_type_path[0] != prim_name
            {
                continue;
            }
            for &cidx in cand_cidxs {
                if let Some(cdef) = defs.get(cidx as usize)
                    && cdef.parent_def == impl_def_idx
                {
                    let (cfg_id, _) = view.def_sig(cdef);
                    if world.is_cfg_active(impl_crate, cfg_id) {
                        push_unique(
                            &mut out,
                            GlobalDefId {
                                crate_id: impl_crate,
                                local_def: cidx,
                            },
                        );
                    }
                }
            }
        }
        out
    }
}
