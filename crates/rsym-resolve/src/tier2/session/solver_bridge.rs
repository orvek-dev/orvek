//! SolverWorld lowering, ADT/trait interning, impl loading, and trait/projection proving.

use ra_ap_rustc_type_ir::inherent::IntoKind;

use super::*;

impl<'r> Tier2Session<'r> {
    /// Resolve or synthesize a well-known lang trait (`Deref`, `Future`, `IntoFuture`, `Iterator`, `IntoIterator`, `Index`).
    pub(in crate::tier2) fn get_or_create_lang_trait(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        name: &str,
        assoc_name: Option<&str>,
    ) -> TyDefId {
        if let Some(&cached) = self.lang_traits_cache.get(name) {
            if let Some(an) = assoc_name {
                self.ensure_trait_assoc(cached, an);
            }
            return cached;
        }
        // Fast zero-`CrateModTree` sysroot lookup first (`core`/`std`)!
        if let Some(tid) = self.resolver.find_std_lang_trait_fast(from_crate, name) {
            let ty_tid = self.intern_trait(tid);
            self.lang_traits_cache.insert(name.to_owned(), ty_tid);
            if let Some(an) = assoc_name {
                self.ensure_trait_assoc(ty_tid, an);
            }
            return ty_tid;
        }
        // Fallback: resolve in current crate (for `--no-std` / synthetic test crates defining `trait Deref`, etc.).
        let real_paths: &[&[&str]] = match name {
            "Deref" => &[
                &["core", "ops", "Deref"],
                &["std", "ops", "Deref"],
                &["Deref"],
            ],
            "Future" => &[
                &["core", "future", "Future"],
                &["std", "future", "Future"],
                &["Future"],
            ],
            "IntoFuture" => &[
                &["core", "future", "IntoFuture"],
                &["std", "future", "IntoFuture"],
                &["IntoFuture"],
            ],
            "Iterator" => &[
                &["core", "iter", "Iterator"],
                &["std", "iter", "Iterator"],
                &["Iterator"],
            ],
            "IntoIterator" => &[
                &["core", "iter", "IntoIterator"],
                &["std", "iter", "IntoIterator"],
                &["IntoIterator"],
            ],
            "Index" => &[
                &["core", "ops", "Index"],
                &["std", "ops", "Index"],
                &["Index"],
            ],
            _ => &[],
        };
        for segs in real_paths {
            let defs = self.resolve_path_cached(from_crate, from_mod, &[], None, segs, false);
            if let Some(tid) = defs.into_iter().find(|&d| {
                self.resolver
                    .def_info(d, self.overlay)
                    .is_some_and(|i| i.kind == DefKind::Trait)
            }) {
                let ty_tid = self.intern_trait(tid);
                self.lang_traits_cache.insert(name.to_owned(), ty_tid);
                if let Some(an) = assoc_name {
                    self.ensure_trait_assoc(ty_tid, an);
                }
                return ty_tid;
            }
        }
        // Fallback: synthesize canonical lang trait (works cleanly for `--no-std` workspaces!).
        if let Some(&existing) = self.synth_traits.get(name) {
            self.lang_traits_cache.insert(name.to_owned(), existing);
            if let Some(an) = assoc_name {
                self.ensure_trait_assoc(existing, an);
            }
            return existing;
        }
        let extra = if name == "Index" {
            vec![GenericParamDesc {
                index: 1,
                name: "Idx".to_owned(),
                kind: GenericParamKind::Type,
            }]
        } else {
            vec![]
        };
        let lang_item = match name {
            "Future" => Some(SolverTraitLangItem::Future),
            "Sized" => Some(SolverTraitLangItem::Sized),
            _ => None,
        };
        let tid = self.world.add_trait(name, extra, false, lang_item);
        self.synth_traits.insert(name.to_owned(), tid);
        self.lang_traits_cache.insert(name.to_owned(), tid);
        if let Some(an) = assoc_name {
            self.ensure_trait_assoc(tid, an);
        }
        tid
    }

    pub(in crate::tier2) fn ensure_trait_assoc(
        &mut self,
        trait_id: TyDefId,
        assoc_name: &str,
    ) -> TyDefId {
        let key = (trait_id, assoc_name.to_owned());
        if let Some(&aid) = self.assoc_map.get(&key) {
            return aid;
        }
        let proj_li = if assoc_name == "Output"
            && self.world.trait_rec(trait_id).lang_item == Some(SolverTraitLangItem::Future)
        {
            Some(SolverProjectionLangItem::FutureOutput)
        } else {
            None
        };
        let aid =
            self.world
                .add_trait_assoc_ty(trait_id, assoc_name, vec![], vec![], vec![], proj_li);
        self.assoc_map.insert(key, aid);
        aid
    }

    /// Materialize builtin trait-object impls (`impl Trait for dyn Trait` plus all transitive
    /// super-traits `impl SuperTrait for dyn Trait`) so `rustc_next_trait_solver` proves bounds
    /// like `Box<dyn Io>: Read` (where `trait Io: Read + Write + Unpin`) and `Rewind<Box<dyn Io>>: Read`.
    pub(super) fn materialize_dyn_trait_object_impls(
        &mut self,
        adt_id: TyDefId,
        trait_gid: GlobalDefId,
    ) {
        if !self.materialized_dyn_adts.insert(trait_gid) {
            return;
        }
        let traits_to_impl = self.collect_super_traits_bfs(&[trait_gid], true, 16);
        let adt_gen_len = self.world.adt(adt_id).generics.len();
        for tgid in traits_to_impl {
            let tid = self.intern_trait(tgid);
            let impl_generics: Vec<GenericParamDesc> = (0..adt_gen_len)
                .map(|i| GenericParamDesc {
                    index: i as u32,
                    name: format!("__DynT{i}"),
                    kind: GenericParamKind::Type,
                })
                .collect();
            let adt_args: Vec<WorldArg> = impl_generics
                .iter()
                .map(|gp| {
                    WorldArg::Ty(WorldTy::Param {
                        index: gp.index,
                        name: gp.name.clone(),
                    })
                })
                .collect();
            let self_wty = WorldTy::Adt(adt_id, adt_args);
            let expected_trait_args = self.world.trait_rec(tid).generics.len();
            let mut trait_args = Vec::with_capacity(expected_trait_args.max(1));
            trait_args.push(WorldArg::Ty(self_wty));
            pad_args_to_len(&mut trait_args, expected_trait_args);
            let _ = self.world.add_impl(
                tid,
                impl_generics,
                WorldTraitRef {
                    trait_id: tid,
                    args: trait_args,
                },
                Vec::new(),
                ImplPolarity::Positive,
            );
        }
    }

    pub(in crate::tier2) fn intern_adt(&mut self, def_id: GlobalDefId) -> TyDefId {
        let concrete = self.unwrap_type_alias_cached(def_id);
        if let Some(&id) = self.adt_map.get(&concrete) {
            return id;
        }
        let (name, generics, def_info_defaults) =
            if let Some(info) = self.resolver.def_info(concrete, self.overlay) {
                let (pg, _) = parse_adt_generics_and_tuple_fields(&info.signature);
                let g: Vec<GenericParamDesc> = pg
                    .type_params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| GenericParamDesc {
                        index: i as u32,
                        name: p.name.clone(),
                        kind: GenericParamKind::Type,
                    })
                    .collect();
                let has_any_default = pg.type_params.iter().any(|p| p.default.is_some());
                let defs = if has_any_default {
                    let param_names: Vec<String> =
                        pg.type_params.iter().map(|p| p.name.clone()).collect();
                    let defaults: Vec<Option<TypeExpr>> =
                        pg.type_params.iter().map(|p| p.default.clone()).collect();
                    Some(AdtDefaultsEntry {
                        crate_id: concrete.crate_id,
                        owner_mod: info.owner_mod,
                        param_names,
                        defaults,
                    })
                } else {
                    None
                };
                (info.name, g, defs)
            } else {
                ("UnknownAdt".to_owned(), Vec::new(), None)
            };
        let id = self.world.add_adt(name, generics, Vec::new(), None);
        self.adt_map.insert(concrete, id);
        self.adt_rev.insert(id, concrete);
        if let Some(d) = def_info_defaults {
            self.adt_defaults.insert(concrete, d);
        }
        id
    }

    pub(in crate::tier2) fn intern_synth_adt(&mut self, name: &str, arity: usize) -> TyDefId {
        if let Some(&id) = self.synth_adts.get(name) {
            return id;
        }
        let generics: Vec<GenericParamDesc> = (0..arity)
            .map(|i| GenericParamDesc {
                index: i as u32,
                name: format!("T{i}"),
                kind: GenericParamKind::Type,
            })
            .collect();
        let id = self.world.add_adt(name, generics, Vec::new(), None);
        self.synth_adts.insert(name.to_owned(), id);
        id
    }

    pub(in crate::tier2) fn intern_trait(&mut self, def_id: GlobalDefId) -> TyDefId {
        if let Some(&id) = self.trait_map.get(&def_id) {
            return id;
        }
        let Some(info) = self.resolver.def_info(def_id, self.overlay) else {
            return self.intern_synth_trait("UnknownTrait", 0);
        };
        let hdr = parse_trait_header(&info.signature);
        let extra_generics: Vec<GenericParamDesc> = hdr
            .generics
            .type_params
            .iter()
            .enumerate()
            .map(|(i, p)| GenericParamDesc {
                index: (i + 1) as u32,
                name: p.name.clone(),
                kind: GenericParamKind::Type,
            })
            .collect();
        let assoc_children: Vec<String> = self
            .resolver
            .direct_children_fast(def_id, self.overlay)
            .into_iter()
            .filter_map(|child| {
                let ci = self.resolver.def_info(child, self.overlay)?;
                (ci.kind == DefKind::TypeAlias).then_some(ci.name)
            })
            .collect();
        let is_sysroot_trait = self
            .resolver
            .world()
            .crates()
            .get(def_id.crate_id as usize)
            .is_some_and(|c| c.shard_kind == SHARD_KIND_SYSROOT)
            && matches!(
                self.resolver.world().crate_name(def_id.crate_id),
                "core" | "std" | "alloc"
            );
        let is_sysroot_or_nostd = is_sysroot_trait || !self.has_sysroot_core;
        let lang_item = if is_sysroot_or_nostd {
            match info.name.as_str() {
                "Sized" if assoc_children.is_empty() => Some(SolverTraitLangItem::Sized),
                "Future" => Some(SolverTraitLangItem::Future),
                "Copy" if assoc_children.is_empty() => Some(SolverTraitLangItem::Copy),
                "Clone" if assoc_children.is_empty() => Some(SolverTraitLangItem::Clone),
                _ => None,
            }
        } else {
            None
        };
        let tid = self
            .world
            .add_trait(info.name.clone(), extra_generics, false, lang_item);
        // Insert BEFORE lowering super-traits to guarantee termination on cycles!
        self.trait_map.insert(def_id, tid);
        self.trait_rev.insert(tid, def_id);

        // Register trait associated types.
        for assoc_name in &assoc_children {
            self.ensure_trait_assoc(tid, assoc_name);
        }
        // Standard associated types for well-known traits even if shard skipped them.
        match info.name.as_str() {
            "Deref" => {
                self.ensure_trait_assoc(tid, "Target");
            }
            "Future" | "IntoFuture" | "Index" | "FnOnce" => {
                self.ensure_trait_assoc(tid, "Output");
            }
            "Iterator" | "IntoIterator" => {
                self.ensure_trait_assoc(tid, "Item");
            }
            _ => {}
        }

        // Lower super-trait predicates (`trait Sub<A>: Super<A>` -> `Self: Super<A>`).
        let mut param_map = FxHashMap::default();
        param_map.insert("Self".to_owned(), 0u32);
        for (i, p) in hdr.generics.type_params.iter().enumerate() {
            param_map.insert(p.name.clone(), (i + 1) as u32);
        }
        let inline_path: Vec<String> = if is_overlay_def(def_id.local_def) {
            self.overlay
                .and_then(|ov| ov.get_def(def_id))
                .map(|(_, d)| d.inline_mod_path.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let self_param = WorldTy::Param {
            index: 0,
            name: "Self".to_owned(),
        };
        let mut super_clauses = Vec::new();
        for sb in &hdr.super_bounds {
            self.lower_bound_into_clauses(
                BoundScope {
                    crate_id: def_id.crate_id,
                    mod_id: info.owner_mod,
                    inline: &inline_path,
                },
                &self_param,
                sb,
                &param_map,
                &mut super_clauses,
            );
        }
        if !super_clauses.is_empty() {
            self.world.set_trait_super_predicates(tid, super_clauses);
        }

        tid
    }

    pub(in crate::tier2) fn intern_synth_trait(
        &mut self,
        name: &str,
        extra_arity: usize,
    ) -> TyDefId {
        if let Some(&id) = self.synth_traits.get(name) {
            return id;
        }
        let extra: Vec<GenericParamDesc> = (0..extra_arity)
            .map(|i| GenericParamDesc {
                index: (i + 1) as u32,
                name: format!("A{i}"),
                kind: GenericParamKind::Type,
            })
            .collect();
        let tid = self.world.add_trait(name, extra, false, None);
        self.synth_traits.insert(name.to_owned(), tid);
        match name {
            "Deref" => {
                self.ensure_trait_assoc(tid, "Target");
            }
            "Future" | "IntoFuture" | "Index" | "FnOnce" => {
                self.ensure_trait_assoc(tid, "Output");
            }
            "Iterator" | "IntoIterator" => {
                self.ensure_trait_assoc(tid, "Item");
            }
            _ => {}
        }
        tid
    }

    pub(in crate::tier2) fn resolve_trait_ty_id(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        trait_path: &[String],
        is_global: bool,
        extra_arity: usize,
    ) -> TyDefId {
        let segs: Vec<&str> = trait_path.iter().map(String::as_str).collect();
        // Zero-`CrateModTree` O(1) fast path for canonical sysroot trait bounds inside sysroot
        // impls (e.g. `impl<K, V, S, A> HashMap<K, V, S, A> where K: Eq + Hash, S: BuildHasher, A: Allocator`).
        if !is_global
            && segs.len() == 1
            && inline_path.is_empty()
            && matches!(
                self.resolver.world().crate_name(from_crate),
                "core" | "alloc" | "std"
            )
            && matches!(
                segs[0],
                "Eq" | "PartialEq"
                    | "Ord"
                    | "PartialOrd"
                    | "Hash"
                    | "Clone"
                    | "Copy"
                    | "Debug"
                    | "Display"
                    | "Default"
                    | "Sized"
                    | "Send"
                    | "Sync"
                    | "Unpin"
                    | "Deref"
                    | "DerefMut"
                    | "Iterator"
                    | "IntoIterator"
                    | "ExactSizeIterator"
                    | "DoubleEndedIterator"
                    | "FusedIterator"
                    | "Future"
                    | "IntoFuture"
                    | "Index"
                    | "IndexMut"
                    | "AsRef"
                    | "AsMut"
                    | "Borrow"
                    | "BorrowMut"
                    | "From"
                    | "Into"
                    | "TryFrom"
                    | "TryInto"
                    | "ToOwned"
                    | "BuildHasher"
                    | "Hasher"
                    | "Allocator"
                    | "AllocatorNightly"
                    | "Step"
                    | "Error"
            )
            && let Some(tid) = self.resolver.find_std_lang_trait_fast(from_crate, segs[0])
        {
            return self.intern_trait(tid);
        }
        let defs =
            self.resolve_path_cached(from_crate, from_mod, inline_path, None, &segs, is_global);
        if let Some(tid) = defs.into_iter().find(|&d| {
            self.resolver
                .def_info(d, self.overlay)
                .is_some_and(|i| i.kind == DefKind::Trait)
        }) {
            return self.intern_trait(tid);
        }
        let head = trait_path
            .last()
            .map(String::as_str)
            .unwrap_or("UnknownTrait");
        // For canonical lang traits (e.g. `impl Deref for Foo` when `--no-std`!), reuse the lang trait!
        if matches!(
            head,
            "Deref" | "Future" | "IntoFuture" | "Iterator" | "IntoIterator" | "Index" | "Sized"
        ) {
            let assoc = match head {
                "Deref" => Some("Target"),
                "Future" | "IntoFuture" | "Index" => Some("Output"),
                "Iterator" | "IntoIterator" => Some("Item"),
                _ => None,
            };
            return self.get_or_create_lang_trait(from_crate, from_mod, head, assoc);
        }
        self.intern_synth_trait(head, extra_arity)
    }

    pub(in crate::tier2) fn lower_bound_into_clauses(
        &mut self,
        scope: BoundScope<'_>,
        bounded_ty: &WorldTy,
        bound: &ParsedTraitBound,
        param_map: &FxHashMap<String, u32>,
        out: &mut Vec<WorldClause>,
    ) {
        let BoundScope {
            crate_id: from_crate,
            mod_id: from_mod,
            inline: inline_path,
        } = scope;
        let tid = self.resolve_trait_ty_id(
            from_crate,
            from_mod,
            inline_path,
            &bound.trait_path,
            bound.is_global,
            bound.args.len(),
        );
        let expected_len = self.world.trait_rec(tid).generics.len();
        let mut args = Vec::with_capacity(expected_len);
        args.push(WorldArg::Ty(bounded_ty.clone()));
        for a in &bound.args {
            args.push(WorldArg::Ty(self.lower_type_expr(
                from_crate,
                from_mod,
                inline_path,
                None,
                a,
                param_map,
            )));
        }
        pad_args_to_len(&mut args, expected_len);
        out.push(WorldClause::Trait {
            trait_ref: WorldTraitRef {
                trait_id: tid,
                args: args.clone(),
            },
            polarity: PredicatePolarity::Positive,
        });
        for (assoc_name, rhs_ty) in &bound.assoc_bindings {
            if self.world.trait_forbids_assoc_types(tid) {
                continue;
            }
            let assoc_id = self.ensure_trait_assoc(tid, assoc_name);
            let mut proj_args = args.clone();
            let proj_len = self.world.assoc_ty(assoc_id).generics.len();
            pad_args_to_len(&mut proj_args, proj_len);
            let term =
                self.lower_type_expr(from_crate, from_mod, inline_path, None, rhs_ty, param_map);
            out.push(WorldClause::Projection {
                assoc_def_id: assoc_id,
                args: proj_args,
                term,
            });
        }
    }

    pub(in crate::tier2) fn lower_type_expr(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
        param_map: &FxHashMap<String, u32>,
    ) -> WorldTy {
        self.lower_type_expr_with_param_bounds(
            (from_crate, from_mod, inline_path, enclosing_item),
            ty,
            param_map,
            &[],
        )
    }

    pub(in crate::tier2) fn lower_type_expr_with_param_bounds(
        &mut self,
        scope: (u16, u32, &[String], Option<u32>),
        ty: &TypeExpr,
        param_map: &FxHashMap<String, u32>,
        param_trait_bounds: &[(u32, WorldTraitRef)],
    ) -> WorldTy {
        const MAX_LOWER_DEPTH: u8 = 24;
        if self.lower_depth >= MAX_LOWER_DEPTH {
            return WorldTy::Tuple(Vec::new());
        }
        self.lower_depth += 1;
        let base = self.lower_type_expr_unreffed_with_param_bounds(
            scope,
            ty,
            param_map,
            param_trait_bounds,
        );
        self.lower_depth -= 1;
        let mut bits = ty.effective_wrapper_layers();
        if bits != 0 {
            let mut layers = [crate::sig::OuterWrapper::None; 5];
            let mut n = 0usize;
            while bits != 0 && n < 5 {
                let w = crate::sig::OuterWrapper::from_bits(bits);
                if w != crate::sig::OuterWrapper::None {
                    layers[n] = w;
                    n += 1;
                }
                bits >>= 3;
            }
            let mut out = base;
            for &w in layers[..n].iter().rev() {
                out = match w {
                    crate::sig::OuterWrapper::SharedRef => {
                        WorldTy::Ref(WorldRegion::Erased, Box::new(out), Mutability::Not)
                    }
                    crate::sig::OuterWrapper::MutableRef => {
                        WorldTy::Ref(WorldRegion::Erased, Box::new(out), Mutability::Mut)
                    }
                    crate::sig::OuterWrapper::ConstPtr => {
                        WorldTy::RawPtr(Box::new(out), Mutability::Not)
                    }
                    crate::sig::OuterWrapper::MutablePtr => {
                        WorldTy::RawPtr(Box::new(out), Mutability::Mut)
                    }
                    crate::sig::OuterWrapper::None => out,
                };
            }
            out
        } else if ty.is_ref {
            let mutbl = if ty.is_mut_ref {
                Mutability::Mut
            } else {
                Mutability::Not
            };
            WorldTy::Ref(WorldRegion::Erased, Box::new(base), mutbl)
        } else {
            base
        }
    }

    fn lower_type_expr_unreffed_with_param_bounds(
        &mut self,
        scope: (u16, u32, &[String], Option<u32>),
        ty: &TypeExpr,
        param_map: &FxHashMap<String, u32>,
        param_trait_bounds: &[(u32, WorldTraitRef)],
    ) -> WorldTy {
        let (from_crate, from_mod, inline_path, enclosing_item) = scope;
        if ty.is_tuple() {
            let elems = ty
                .args
                .iter()
                .map(|a| {
                    self.lower_type_expr_with_param_bounds(scope, a, param_map, param_trait_bounds)
                })
                .collect();
            return WorldTy::Tuple(elems);
        }
        if ty.is_slice() {
            let inner = ty
                .args
                .first()
                .map(|a| {
                    self.lower_type_expr_with_param_bounds(scope, a, param_map, param_trait_bounds)
                })
                .unwrap_or(WorldTy::Tuple(vec![]));
            // Distinguish fixed-size arrays `[T; N]` from dynamically-sized slices `[T]` so
            // `impl<T, I, const N: usize> Index<I> for [T; N] where [T]: Index<I>` never
            // collides or self-cycles with `[T]` in `rustc_next_trait_solver`!
            if ty.is_array {
                let arr_adt = self.intern_synth_adt("__RsymArray", 1);
                return WorldTy::Adt(arr_adt, vec![WorldArg::Ty(inner)]);
            }
            return WorldTy::Slice(Box::new(inner));
        }
        if ty.is_closure() || ty.is_fn_ptr() {
            return WorldTy::Tuple(vec![]);
        }
        let mut skip_resolve = false;
        if !ty.is_global
            && let Some(first) = ty.path.first().map(String::as_str)
        {
            if first == "_" {
                return WorldTy::Tuple(vec![]);
            }
            if ty.path.len() == 1 {
                if let Some(&idx) = param_map.get(first) {
                    return WorldTy::Param {
                        index: idx,
                        name: first.to_owned(),
                    };
                }
                if let Some(prim) = primitive_world_ty(first) {
                    return prim;
                }
            } else if param_map.contains_key(first) || first == "Self" {
                // Associated projection on a type param (e.g. `M::Captures`, `I::Item`, `I::Output`,
                // `S::Response` inside `impl<M: Matcher> Matcher for &M { type Captures = M::Captures; }`):
                // lower to a genuine `WorldTy::Projection` whenever `P`'s trait bounds declare `Assoc`!
                if ty.path.len() == 2
                    && !param_trait_bounds.is_empty()
                    && let Some(&pidx) = param_map.get(first)
                {
                    let assoc = ty.path[1].as_str();
                    for (bpidx, tref) in param_trait_bounds {
                        if *bpidx != pidx || self.world.trait_forbids_assoc_types(tref.trait_id) {
                            continue;
                        }
                        let has_assoc = self
                            .assoc_map
                            .contains_key(&(tref.trait_id, assoc.to_owned()))
                            || self.trait_rev.get(&tref.trait_id).is_some_and(|&gd| {
                                !self
                                    .resolver
                                    .find_trait_assoc_item_by_kind(
                                        gd,
                                        assoc,
                                        |k| k == DefKind::TypeAlias,
                                        self.overlay,
                                    )
                                    .is_empty()
                            });
                        if has_assoc {
                            let assoc_id = self.ensure_trait_assoc(tref.trait_id, assoc);
                            let mut proj_args = tref.args.clone();
                            let proj_len = self.world.assoc_ty(assoc_id).generics.len();
                            pad_args_to_len(&mut proj_args, proj_len);
                            return WorldTy::Projection {
                                assoc_def_id: assoc_id,
                                args: proj_args,
                            };
                        }
                    }
                }
                // Associated projection on a type param or `Self` (e.g. `T::Item`, `Self::Output`) —
                // never a module path; avoid wasteful glob-import resolution!
                skip_resolve = true;
            }
        }
        // Try resolving ADT in `Resolver` + `DirtyOverlay` (memoized per query!), falling back to
        // unique reachable FST ADT lookup for unimported dependency return types (e.g. `Buffer`).
        // Expand `DefKind::TypeAlias` (`raw != unwrapped`, e.g. Rust 1.100+ `AtomicUsize = Atomic<usize>`
        // or `io::Result<T> = Result<T, io::Error>`) so specialized alias arguments are lowered
        // accurately instead of being padded with `()`!
        let mut pushed_alias: Option<GlobalDefId> = None;
        let (resolved_concrete, expanded_ty_owned): (Option<GlobalDefId>, Option<TypeExpr>) =
            if skip_resolve {
                (None, None)
            } else if let Some((raw, unwrapped)) =
                self.resolve_type_cached(from_crate, from_mod, inline_path, enclosing_item, ty)
            {
                if raw != unwrapped && !self.active_lower_aliases.contains(&raw) {
                    let (exp_def, exp_ty, _) = self.expand_type_alias_for_step(raw, ty.clone());
                    self.active_lower_aliases.push(raw);
                    pushed_alias = Some(raw);
                    if exp_ty.is_ref
                        || exp_ty.is_raw_ptr
                        || exp_ty.is_slice()
                        || exp_ty.is_tuple()
                        || exp_ty.is_fn_ptr()
                        || exp_ty.is_closure()
                        || (exp_ty.path.len() == 1
                            && !exp_ty.is_global
                            && primitive_world_ty(&exp_ty.path[0]).is_some())
                    {
                        let out = self.lower_type_expr_with_param_bounds(
                            scope,
                            &exp_ty,
                            param_map,
                            param_trait_bounds,
                        );
                        self.active_lower_aliases.pop();
                        return out;
                    }
                    (Some(exp_def), Some(exp_ty))
                } else {
                    (Some(unwrapped), None)
                }
            } else if !ty.is_global
                && ty.path.len() == 1
                && ty.path[0] == "Global"
                && ty.args.is_empty()
                && let Some(global_gid) = self.resolver.find_std_alloc_global_fast(from_crate)
            {
                (Some(global_gid), None)
            } else if let Some(raw) = self.resolve_type_fallback_fst(from_crate, ty) {
                let unwrapped = self
                    .resolver
                    .unwrap_type_alias_with_overlay(raw, 0, self.overlay);
                if raw != unwrapped && !self.active_lower_aliases.contains(&raw) {
                    let (exp_def, exp_ty, _) = self.expand_type_alias_for_step(raw, ty.clone());
                    self.active_lower_aliases.push(raw);
                    pushed_alias = Some(raw);
                    (Some(exp_def), Some(exp_ty))
                } else {
                    (Some(unwrapped), None)
                }
            } else {
                (None, None)
            };
        let ty = expanded_ty_owned.as_ref().unwrap_or(ty);
        let res = self.lower_resolved_type_expr_body(
            scope,
            ty,
            resolved_concrete,
            param_map,
            param_trait_bounds,
        );
        if pushed_alias.is_some() {
            self.active_lower_aliases.pop();
        }
        res
    }

    fn lower_resolved_type_expr_body(
        &mut self,
        scope: (u16, u32, &[String], Option<u32>),
        ty: &TypeExpr,
        resolved_concrete: Option<GlobalDefId>,
        param_map: &FxHashMap<String, u32>,
        param_trait_bounds: &[(u32, WorldTraitRef)],
    ) -> WorldTy {
        let (from_crate, from_mod, inline_path, enclosing_item) = scope;
        if let Some(concrete) = resolved_concrete
            && let Some(info) = self.resolver.def_info(concrete, self.overlay)
            && (ty.is_impl_trait || (ty.is_dyn_trait && !ty.assoc_bindings.is_empty()))
            && info.kind == DefKind::Trait
        {
            let lowered_extra: Vec<WorldTy> = ty
                .args
                .iter()
                .map(|a| {
                    self.lower_type_expr_with_param_bounds(scope, a, param_map, param_trait_bounds)
                })
                .collect();
            let lowered_assocs: Vec<(String, WorldTy)> = ty
                .assoc_bindings
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        self.lower_type_expr_with_param_bounds(
                            scope,
                            v,
                            param_map,
                            param_trait_bounds,
                        ),
                    )
                })
                .collect();
            let mut used_params: Vec<(u32, String)> = Vec::new();
            for ea in &lowered_extra {
                collect_world_ty_params(ea, &mut used_params);
            }
            for (_, awty) in &lowered_assocs {
                collect_world_ty_params(awty, &mut used_params);
            }
            rsym_store::sort_unstable_by_cmp(&mut used_params, |a, b| a.0.cmp(&b.0));
            used_params.dedup_by_key(|(idx, _)| *idx);

            if used_params.len() <= 16 {
                let unref_opaque = crate::tier2::helpers::unref_ty(ty);
                let mut key = format!(
                    "__RsymOpaque_{}_{}_{}_{}_{}",
                    concrete.crate_id,
                    concrete.local_def,
                    from_crate,
                    from_mod,
                    unref_opaque.display_string()
                );
                if !used_params.is_empty() {
                    key.push('#');
                    for (i, (_, pname)) in used_params.iter().enumerate() {
                        if i > 0 {
                            key.push(',');
                        }
                        key.push_str(pname);
                    }
                }
                let adt_id = self.intern_synth_adt(&key, used_params.len());
                if let std::collections::hash_map::Entry::Vacant(e) = self.opaque_rev.entry(adt_id)
                {
                    let param_names: Vec<String> =
                        used_params.iter().map(|(_, n)| n.clone()).collect();
                    e.insert((unref_opaque, param_names));
                    let mut remap: FxHashMap<u32, u32> = FxHashMap::default();
                    let mut impl_generics: Vec<GenericParamDesc> =
                        Vec::with_capacity(used_params.len());
                    let mut synth_self_args: Vec<WorldArg> = Vec::with_capacity(used_params.len());
                    for (new_idx, (orig_idx, pname)) in used_params.iter().enumerate() {
                        remap.insert(*orig_idx, new_idx as u32);
                        impl_generics.push(GenericParamDesc {
                            index: new_idx as u32,
                            name: pname.clone(),
                            kind: GenericParamKind::Type,
                        });
                        synth_self_args.push(WorldArg::Ty(WorldTy::Param {
                            index: new_idx as u32,
                            name: pname.clone(),
                        }));
                    }
                    let self_wty = WorldTy::Adt(adt_id, synth_self_args);
                    let tid = self.intern_trait(concrete);
                    let expected_trait_args = self.world.trait_rec(tid).generics.len();
                    let mut trait_args = Vec::with_capacity(expected_trait_args.max(1));
                    trait_args.push(WorldArg::Ty(self_wty.clone()));
                    for ea in lowered_extra {
                        trait_args.push(WorldArg::Ty(if remap.is_empty() {
                            ea
                        } else {
                            remap_world_ty_params(&ea, &remap)
                        }));
                    }
                    pad_args_to_len(&mut trait_args, expected_trait_args);
                    let impl_id = self.world.add_impl(
                        tid,
                        impl_generics.clone(),
                        WorldTraitRef {
                            trait_id: tid,
                            args: trait_args,
                        },
                        Vec::new(),
                        ImplPolarity::Positive,
                    );
                    for (aname, awty) in lowered_assocs {
                        let assoc_id = self.ensure_trait_assoc(tid, &aname);
                        let remapped_awty = if remap.is_empty() {
                            awty
                        } else {
                            remap_world_ty_params(&awty, &remap)
                        };
                        self.world.add_impl_assoc_ty(
                            impl_id,
                            assoc_id,
                            &aname,
                            Vec::new(),
                            remapped_awty,
                        );
                    }
                    // Also materialize transitive super-traits (`impl<P...> SuperTrait for SynthOpaque<P...>`).
                    for sup_gid in self.collect_super_traits_bfs(&[concrete], false, 16) {
                        let stid = self.intern_trait(sup_gid);
                        let sexpected = self.world.trait_rec(stid).generics.len();
                        let mut sargs = Vec::with_capacity(sexpected.max(1));
                        sargs.push(WorldArg::Ty(self_wty.clone()));
                        pad_args_to_len(&mut sargs, sexpected);
                        self.world.add_impl(
                            stid,
                            impl_generics.clone(),
                            WorldTraitRef {
                                trait_id: stid,
                                args: sargs,
                            },
                            Vec::new(),
                            ImplPolarity::Positive,
                        );
                    }
                }
                let use_args: Vec<WorldArg> = used_params
                    .into_iter()
                    .map(|(index, name)| WorldArg::Ty(WorldTy::Param { index, name }))
                    .collect();
                return WorldTy::Adt(adt_id, use_args);
            }
        }
        if let Some(concrete) = resolved_concrete
            && let Some(info) = self.resolver.def_info(concrete, self.overlay)
            && (matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                || (ty.is_dyn_trait && info.kind == DefKind::Trait))
        {
            let adt_id = self.intern_adt(concrete);
            if ty.is_dyn_trait && info.kind == DefKind::Trait {
                self.materialize_dyn_trait_object_impls(adt_id, concrete);
            }
            let expected = self.world.adt(adt_id).generics.len();
            let mut args: Vec<WorldArg> = ty
                .args
                .iter()
                .map(|a| {
                    WorldArg::Ty(self.lower_type_expr_with_param_bounds(
                        scope,
                        a,
                        param_map,
                        param_trait_bounds,
                    ))
                })
                .collect();
            // Fill omitted trailing ADT generic arguments from the ADT's declared defaults
            // (e.g. `Vec<T>` -> `Vec<T, Global>`, `Arc<dyn Trait>` -> `Arc<dyn Trait, Global>`).
            if args.len() < expected
                && let Some(entry) = self.adt_defaults.get(&concrete).cloned()
            {
                let empty_pm = FxHashMap::default();
                let mut prev_subst = FxHashMap::default();
                for (pn, pa) in entry.param_names.iter().zip(ty.args.iter()) {
                    prev_subst.insert(pn.clone(), pa.clone());
                }
                for def_opt in entry
                    .defaults
                    .iter()
                    .skip(args.len())
                    .take(expected - args.len())
                {
                    if let Some(def_ty) = def_opt {
                        let resolved_def = if prev_subst.is_empty() {
                            def_ty.clone()
                        } else {
                            def_ty.substitute_params(&prev_subst)
                        };
                        args.push(WorldArg::Ty(self.lower_type_expr(
                            entry.crate_id,
                            entry.owner_mod,
                            &[],
                            None,
                            &resolved_def,
                            &empty_pm,
                        )));
                    } else {
                        args.push(WorldArg::Ty(WorldTy::Tuple(Vec::new())));
                    }
                }
            }
            pad_args_to_len(&mut args, expected);
            return WorldTy::Adt(adt_id, args);
        }
        // Fallback: synthetic ADT (e.g. `Vec`, `Option`, `Result`, `Box` when `--no-std`).
        let head = ty.head_name().unwrap_or("_");
        if let Some(prim) = primitive_world_ty(head) {
            return prim;
        }
        let adt_id = self.intern_synth_adt(head, ty.args.len());
        let expected = self.world.adt(adt_id).generics.len();
        let mut args: Vec<WorldArg> = ty
            .args
            .iter()
            .map(|a| {
                WorldArg::Ty(self.lower_type_expr(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    a,
                    param_map,
                ))
            })
            .collect();
        pad_args_to_len(&mut args, expected);
        WorldTy::Adt(adt_id, args)
    }

    /// Lazily materialize impls of `trait_id` (named `trait_name`) relevant to `target_heads`
    /// (plus all blanket impls `self_ty_fp == 0` and all `DirtyOverlay` impls) into `MockWorld`.
    pub(in crate::tier2) fn ensure_impls_loaded(
        &mut self,
        trait_id: TyDefId,
        trait_name: &str,
        target_heads: &[String],
        depth: u8,
    ) {
        if depth > MAX_LOAD_TRAIT_DEPTH || trait_name.is_empty() {
            return;
        }
        let canon_trait_name = self.world.trait_rec(trait_id).name.clone();
        let eff_trait_name = if !canon_trait_name.is_empty() {
            canon_trait_name.as_str()
        } else {
            trait_name
        };
        let mut heads_to_load: Vec<String> = Vec::new();
        if self.loaded_trait_heads.insert((trait_id, String::new())) {
            heads_to_load.push(String::new()); // blanket impls!
        }
        for h in target_heads {
            if !h.is_empty() && self.loaded_trait_heads.insert((trait_id, h.clone())) {
                heads_to_load.push(h.clone());
            }
        }
        if heads_to_load.is_empty() {
            return;
        }

        let want_blanket = heads_to_load.iter().any(String::is_empty);
        let mut head_fps: FxHashSet<u64> = FxHashSet::default();
        for h in heads_to_load.iter().filter(|h| !h.is_empty()) {
            // Materialize built-in primitive std trait impls (e.g. `impl Eq for u8`, `impl Hash for u8`)
            // which `core` generates via macros that may not appear as explicit `impl` defs in shards,
            // so `Vec<u8>: Eq + Hash` proves cleanly in `rustc_next_trait_solver`!
            if let Some(prim_wty) = primitive_world_ty(h)
                && primitive_satisfies_std_trait(&prim_wty, eff_trait_name)
            {
                let expected_trait_args = self.world.trait_rec(trait_id).generics.len();
                let mut trait_args = Vec::with_capacity(expected_trait_args);
                trait_args.push(WorldArg::Ty(prim_wty.clone()));
                if expected_trait_args >= 2 && matches!(eff_trait_name, "PartialEq" | "PartialOrd")
                {
                    trait_args.push(WorldArg::Ty(prim_wty));
                }
                pad_args_to_len(&mut trait_args, expected_trait_args);
                let _ = self.world.add_impl(
                    trait_id,
                    Vec::new(),
                    WorldTraitRef {
                        trait_id,
                        args: trait_args,
                    },
                    Vec::new(),
                    ImplPolarity::Positive,
                );
            }
            for fp in self_ty_fps_for_head(h).into_iter().flatten() {
                head_fps.insert(fp);
            }
        }

        // Collect impl candidates from `DirtyOverlay` first.
        struct PendingOverlayImpl {
            crate_id: u16,
            owner_mod: u32,
            inline_path: Vec<String>,
            gid: GlobalDefId,
            sig: String,
            assoc_sigs: Vec<(String, String)>,
        }
        let mut pending_overlay_impls: Vec<PendingOverlayImpl> = Vec::new();
        if let Some(ov) = self.overlay {
            for of in ov.all_files() {
                if !self.is_overlay_file_active(of) {
                    continue;
                }
                for imp in &of.impls {
                    let th_match = imp.trait_head.as_deref() == Some(eff_trait_name)
                        || imp.trait_head.as_deref() == Some(trait_name);
                    if !th_match || !self.resolver.is_overlay_impl_cfg_active(of, imp) {
                        continue;
                    }
                    let is_blanket = imp.self_type_head.is_empty()
                        || (imp.self_type_head.len() == 1
                            && imp.self_type_head.chars().all(|c| c.is_ascii_uppercase()));
                    let matches = (want_blanket && is_blanket)
                        || heads_to_load
                            .iter()
                            .any(|h| !h.is_empty() && h == &imp.self_type_head);
                    if !matches {
                        continue;
                    }
                    let gid = of.global_def_id(imp.overlay_def_idx);
                    if self.loaded_impl_defs.contains(&(trait_id, gid)) {
                        continue;
                    }
                    let inline_p = of
                        .defs
                        .get(imp.overlay_def_idx as usize)
                        .map(|d| d.inline_mod_path.clone())
                        .unwrap_or_default();
                    let mut assoc_sigs = Vec::new();
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::TypeAlias
                        {
                            assoc_sigs.push((cd.name.clone(), cd.signature.clone()));
                        }
                    }
                    pending_overlay_impls.push(PendingOverlayImpl {
                        crate_id: of.crate_id,
                        owner_mod: of.owning_mod,
                        inline_path: inline_p,
                        gid,
                        sig: imp.signature.clone(),
                        assoc_sigs,
                    });
                }
            }
        }

        let mut loaded_count = 0usize;
        for item in pending_overlay_impls {
            if loaded_count >= MAX_IMPLS_PER_TRAIT {
                break;
            }
            self.materialize_impl_record(
                trait_id,
                BoundScope {
                    crate_id: item.crate_id,
                    mod_id: item.owner_mod,
                    inline: &item.inline_path,
                },
                (item.gid, &item.sig, &item.assoc_sigs),
                target_heads,
                depth,
            );
            loaded_count += 1;
        }

        // Collect impl candidates from `world.ridx` (`impls_for_trait`).
        struct PendingShardImpl {
            crate_id: u16,
            owner_mod: u32,
            gid: GlobalDefId,
            kind: DefKind,
            sig: String,
            assoc_sigs: Vec<(String, String)>,
        }
        let world_ref = self.resolver.world();
        let recs_canon = world_ref.impls_for_trait(hash64_str(eff_trait_name));
        let recs_alias = if trait_name != eff_trait_name {
            world_ref.impls_for_trait(hash64_str(trait_name))
        } else {
            &[]
        };
        let trait_crate_id = self.trait_rev.get(&trait_id).map(|g| g.crate_id);
        // Zero-`CrateModTree` FST index of associated type aliases for this trait (`crate -> Vec<local_def>`).
        let mut assoc_aliases_by_crate: FxHashMap<u16, Vec<u32>> = FxHashMap::default();
        for &(tid, ref aname) in self.assoc_map.keys() {
            if tid != trait_id {
                continue;
            }
            for (cid, ldef, kind) in world_ref.lookup_exact_symbol(aname) {
                if kind == DefKind::TypeAlias {
                    assoc_aliases_by_crate.entry(cid).or_default().push(ldef);
                }
            }
        }
        let mut pending_shard: Vec<PendingShardImpl> = Vec::new();

        // Two-pass ordering: concrete `head_fps` impls FIRST, then orphan-rule-valid blanket
        // (`self_ty_fp == 0`) impls SECOND (capped to avoid loading unrelated external crates!).
        const MAX_BLANKET_IMPLS_PER_TRAIT: usize = 16;
        let mut blanket_loaded = 0usize;

        for is_blanket_pass in [false, true] {
            if is_blanket_pass && !want_blanket {
                continue;
            }
            for &rec in recs_canon.iter().chain(recs_alias.iter()) {
                if pending_shard.len() >= MAX_IMPLS_PER_TRAIT {
                    break;
                }
                if is_blanket_pass {
                    if rec.self_ty_fp != 0 || blanket_loaded >= MAX_BLANKET_IMPLS_PER_TRAIT {
                        continue;
                    }
                } else if rec.self_ty_fp == 0 || !head_fps.contains(&rec.self_ty_fp) {
                    continue;
                }
                let cid = rec.crate_idx();
                if !world_ref.is_cfg_active(cid, rec.cfg_id()) {
                    continue;
                }
                // Rust orphan rule: a blanket `impl<T> Trait for T / &T / ...` can only reside in
                // the trait's defining crate or a workspace crate (or core/alloc/std for synthetic
                // std lang traits). Never thrash unrelated external dependency crates!
                if is_blanket_pass {
                    let is_ws = world_ref
                        .crates()
                        .get(cid as usize)
                        .is_some_and(|c| c.is_workspace != 0);
                    let is_sysroot_cid =
                        matches!(world_ref.crate_name(cid), "core" | "alloc" | "std");
                    // Keep blanket impls strictly orphan-valid (workspace, trait's own crate, or
                    // synthetic sysroot lang trait with `trait_crate_id == None`). Concrete impls
                    // (`is_blanket_pass == false`) already load across `core`/`alloc`/`std`, while
                    // restricting cross-sysroot blankets avoids cyclic `normalization_nested_goals`
                    // panics in `rustc_next_trait_solver`!
                    let orphan_ok = is_ws
                        || trait_crate_id == Some(cid)
                        || (trait_crate_id.is_none() && is_sysroot_cid);
                    if !orphan_ok {
                        continue;
                    }
                }
                let local_def = rec.local_def_id();
                let gid = GlobalDefId {
                    crate_id: cid,
                    local_def,
                };
                if self.loaded_impl_defs.contains(&(trait_id, gid)) {
                    continue;
                }
                let Some(shard) = self.resolver.cache().get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let defs = view.defs();
                let Some(def) = defs.get(local_def as usize) else {
                    continue;
                };
                let kind = unpack_kind(def.kind_flags);
                let (def_cfg_id, sig) = view.def_sig(def);
                if !world_ref.is_cfg_active(cid, def_cfg_id) {
                    continue;
                }

                if kind == DefKind::Impl {
                    let hdr = parse_impl_header(sig);
                    if hdr.trait_head.as_deref() != Some(eff_trait_name)
                        && hdr.trait_head.as_deref() != Some(trait_name)
                    {
                        continue;
                    }
                    let owner_mod = Resolver::def_owner_mod_fast(&view, local_def);
                    // Verify trait identity when `trait_id` corresponds to a concrete `GlobalDefId`
                    // so same-name traits in unrelated modules/crates do not cross-contaminate impls!
                    if let Some(&tg) = self.trait_rev.get(&trait_id) {
                        if !world_ref.crate_reaches(tg.crate_id, cid) {
                            continue;
                        }
                        if let Some(ref tpath) = hdr.trait_path {
                            let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                            let resolved = resolve_path_with_cache(
                                self.resolver,
                                self.overlay,
                                &mut self.path_resolve_cache,
                                cid,
                                owner_mod,
                                &[],
                                None,
                                &segs,
                                hdr.trait_is_global,
                            );
                            if !resolved.is_empty() && !resolved.contains(&tg) {
                                continue;
                            }
                        }
                    }
                    let mut assoc_sigs = Vec::new();
                    if let Some(cands) = assoc_aliases_by_crate.get(&cid) {
                        for &cidx in cands {
                            if let Some(cd) = defs.get(cidx as usize)
                                && cd.parent_def == local_def
                                && unpack_kind(cd.kind_flags) == DefKind::TypeAlias
                            {
                                let (ccfg, csig) = view.def_sig(cd);
                                if world_ref.is_cfg_active(cid, ccfg) {
                                    assoc_sigs.push((
                                        strip_raw_ident(view.def_name(cd)).to_owned(),
                                        csig.to_owned(),
                                    ));
                                }
                            }
                        }
                    }
                    if is_blanket_pass {
                        blanket_loaded += 1;
                    }
                    pending_shard.push(PendingShardImpl {
                        crate_id: cid,
                        owner_mod,
                        gid,
                        kind,
                        sig: sig.to_owned(),
                        assoc_sigs,
                    });
                } else if matches!(kind, DefKind::Struct | DefKind::Enum | DefKind::Union) {
                    // Synthesized `#[derive(Trait)]` impl — zero `CrateModTree` needed!
                    pending_shard.push(PendingShardImpl {
                        crate_id: cid,
                        owner_mod: MOD_ROOT,
                        gid,
                        kind,
                        sig: sig.to_owned(),
                        assoc_sigs: Vec::new(),
                    });
                }
            }
        }

        // Also discover concrete impls written via a local trait import alias (e.g.
        // `use std::error::Error as StdError; impl StdError for Error` or `use std::fmt::Write as FmtWrite;`).
        // Fast O(1) FST filter skips all canonical trait names (`Debug`, `Display`, `Clone`, ...).
        if pending_shard.len() < MAX_IMPLS_PER_TRAIT
            && let Some(&tg) = self.trait_rev.get(&trait_id)
        {
            let canonical_tkey = hash64_str(eff_trait_name);
            for &fp in &head_fps {
                if pending_shard.len() >= MAX_IMPLS_PER_TRAIT {
                    break;
                }
                for rec in world_ref.impls_for_self_ty(fp) {
                    if pending_shard.len() >= MAX_IMPLS_PER_TRAIT {
                        break;
                    }
                    if rec.trait_key == 0 || rec.trait_key == canonical_tkey {
                        continue;
                    }
                    let cid = rec.crate_idx();
                    if !world_ref.is_cfg_active(cid, rec.cfg_id())
                        || !world_ref.crate_reaches(tg.crate_id, cid)
                    {
                        continue;
                    }
                    let local_def = rec.local_def_id();
                    let gid = GlobalDefId {
                        crate_id: cid,
                        local_def,
                    };
                    if self.loaded_impl_defs.contains(&(trait_id, gid))
                        || pending_shard.iter().any(|p| p.gid == gid)
                    {
                        continue;
                    }
                    let Some(shard) = self.resolver.cache().get_shard(cid) else {
                        continue;
                    };
                    let view = shard.view();
                    let defs = view.defs();
                    let Some(def) = defs.get(local_def as usize) else {
                        continue;
                    };
                    if unpack_kind(def.kind_flags) != DefKind::Impl {
                        continue;
                    }
                    let (def_cfg_id, sig) = view.def_sig(def);
                    if !world_ref.is_cfg_active(cid, def_cfg_id) {
                        continue;
                    }
                    let hdr = parse_impl_header(sig);
                    let Some(ref thead) = hdr.trait_head else {
                        continue;
                    };
                    if thead == eff_trait_name || thead == trait_name {
                        continue;
                    }
                    // Skip canonical trait names (which already live under their own `trait_key`).
                    if world_ref
                        .lookup_exact_symbol(thead)
                        .iter()
                        .any(|&(_, _, k)| k == DefKind::Trait)
                    {
                        continue;
                    }
                    let Some(ref tpath) = hdr.trait_path else {
                        continue;
                    };
                    let owner_mod = Resolver::def_owner_mod_fast(&view, local_def);
                    let segs: Vec<&str> = tpath.iter().map(String::as_str).collect();
                    let resolved = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        cid,
                        owner_mod,
                        &[],
                        None,
                        &segs,
                        hdr.trait_is_global,
                    );
                    if !resolved.contains(&tg) {
                        continue;
                    }
                    let mut assoc_sigs = Vec::new();
                    if let Some(cands) = assoc_aliases_by_crate.get(&cid) {
                        for &cidx in cands {
                            if let Some(cd) = defs.get(cidx as usize)
                                && cd.parent_def == local_def
                                && unpack_kind(cd.kind_flags) == DefKind::TypeAlias
                            {
                                let (ccfg, csig) = view.def_sig(cd);
                                if world_ref.is_cfg_active(cid, ccfg) {
                                    assoc_sigs.push((
                                        strip_raw_ident(view.def_name(cd)).to_owned(),
                                        csig.to_owned(),
                                    ));
                                }
                            }
                        }
                    }
                    pending_shard.push(PendingShardImpl {
                        crate_id: cid,
                        owner_mod,
                        gid,
                        kind: DefKind::Impl,
                        sig: sig.to_owned(),
                        assoc_sigs,
                    });
                }
            }
        }

        for item in pending_shard {
            if loaded_count >= MAX_IMPLS_PER_TRAIT {
                break;
            }
            if item.kind == DefKind::Impl {
                self.materialize_impl_record(
                    trait_id,
                    BoundScope {
                        crate_id: item.crate_id,
                        mod_id: item.owner_mod,
                        inline: &[],
                    },
                    (item.gid, &item.sig, &item.assoc_sigs),
                    target_heads,
                    depth,
                );
            } else {
                self.materialize_derived_impl(trait_id, item.gid);
            }
            loaded_count += 1;
        }

        // Propagate cached blanket-impl (`""`) and already-loaded generic-wrapper (`h`) dependency
        // traits (`ToString -> Display`, `AsyncWriteExt -> AsyncWrite`, `Blocking<T: Write>`,
        // `Range<A: Step>`) for newly requested `target_heads` at depth 0 ONLY (bounded memory)!
        let new_heads: Vec<String> = heads_to_load
            .into_iter()
            .filter(|h| !h.is_empty())
            .collect();
        if depth == 0 && !new_heads.is_empty() {
            let mut dep_list: Vec<(TyDefId, String)> = Vec::new();
            if let Some(deps) = self.trait_dep_traits.get(&(trait_id, String::new())) {
                dep_list.extend(deps.iter().cloned());
            }
            for h in target_heads {
                if !h.is_empty()
                    && let Some(deps) = self.trait_dep_traits.get(&(trait_id, h.clone()))
                {
                    for d in deps {
                        if !dep_list.iter().any(|(t, _)| *t == d.0) {
                            dep_list.push(d.clone());
                        }
                    }
                }
            }
            // Also propagate direct super-traits of `trait_id` (e.g. `Copy: Clone`, `Eq: PartialEq`,
            // `Ord: PartialOrd + Eq`) so `rustc_next_trait_solver` can satisfy super-predicates
            // on newly loaded heads (e.g. `impl<T: Copy> Cell<T>` for `#[derive(Copy, Clone)]`).
            if let Some(&tg) = self.trait_rev.get(&trait_id) {
                for sup_gid in self.super_traits_cached(tg) {
                    if let Some(sinfo) = self.resolver.def_info(sup_gid, self.overlay) {
                        let stid = self.intern_trait(sup_gid);
                        if stid != trait_id && !dep_list.iter().any(|(t, _)| *t == stid) {
                            dep_list.push((stid, sinfo.name));
                        }
                    }
                }
            }
            for (dep_tid, dep_name) in dep_list {
                if dep_tid != trait_id {
                    self.ensure_impls_loaded(dep_tid, &dep_name, &new_heads, 1);
                }
            }
        }
    }

    pub(in crate::tier2) fn materialize_impl_record(
        &mut self,
        trait_id: TyDefId,
        scope: BoundScope<'_>,
        rec: (GlobalDefId, &str, &[(String, String)]),
        target_heads: &[String],
        depth: u8,
    ) {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: inline_path,
        } = scope;
        let (gid, sig, assoc_sigs) = rec;
        if !self.loaded_impl_defs.insert((trait_id, gid)) {
            return;
        }
        let parsed: ParsedFullImpl = parse_full_impl(sig);
        let Some(ref self_ty_expr) = parsed.self_ty else {
            return;
        };

        let mut param_map: FxHashMap<String, u32> = FxHashMap::default();
        let mut impl_generics: Vec<GenericParamDesc> = Vec::new();
        for (i, gp) in parsed.generics.type_params.iter().enumerate() {
            param_map.insert(gp.name.clone(), i as u32);
            impl_generics.push(GenericParamDesc {
                index: i as u32,
                name: gp.name.clone(),
                kind: GenericParamKind::Type,
            });
        }

        let self_wty = self.lower_type_expr(
            impl_crate,
            impl_mod,
            inline_path,
            None,
            self_ty_expr,
            &param_map,
        );
        let blanket_self_param_idx = match &self_wty {
            WorldTy::Param { index, .. } => Some(*index),
            _ => None,
        };
        let impl_is_callable_trait = is_callable_trait_name(&self.world.trait_rec(trait_id).name);
        let expected_trait_args = self.world.trait_rec(trait_id).generics.len();
        let mut trait_args = Vec::with_capacity(expected_trait_args);
        trait_args.push(WorldArg::Ty(self_wty));
        if let Some(ref tr_ty) = parsed.trait_ty {
            for a in &tr_ty.args {
                trait_args.push(WorldArg::Ty(self.lower_type_expr(
                    impl_crate,
                    impl_mod,
                    inline_path,
                    None,
                    a,
                    &param_map,
                )));
            }
        }
        pad_args_to_len(&mut trait_args, expected_trait_args);

        // Lower `impl<T: Bound>` and `where ...` bounds into `WorldClause`s AND recursively load
        // those dependency traits for `target_heads` so chained blanket impls prove cleanly!
        let mut predicates = Vec::new();
        let mut dep_traits: Vec<(TyDefId, String)> = Vec::new();

        for (i, gp) in parsed.generics.type_params.iter().enumerate() {
            let p_ty = WorldTy::Param {
                index: i as u32,
                name: gp.name.clone(),
            };
            let keep_callable_bound =
                impl_is_callable_trait || blanket_self_param_idx == Some(i as u32);
            for b in &gp.bounds {
                if b.head_name().is_some_and(|h| {
                    is_auto_trait_name(h) || (!keep_callable_bound && is_callable_trait_name(h))
                }) {
                    continue;
                }
                let before = predicates.len();
                self.lower_bound_into_clauses(scope, &p_ty, b, &param_map, &mut predicates);
                if let Some(h) = b.head_name() {
                    for clause in &predicates[before..] {
                        if let WorldClause::Trait { trait_ref, .. } = clause {
                            dep_traits.push((trait_ref.trait_id, h.to_owned()));
                        }
                    }
                }
            }
        }
        for wp in &parsed.generics.where_preds {
            let b_ty = self.lower_type_expr(
                impl_crate,
                impl_mod,
                inline_path,
                None,
                &wp.bounded_ty,
                &param_map,
            );
            let keep_callable_bound = impl_is_callable_trait
                || matches!(
                    (&b_ty, blanket_self_param_idx),
                    (WorldTy::Param { index, .. }, Some(bi)) if *index == bi
                );
            for b in &wp.bounds {
                if b.head_name().is_some_and(|h| {
                    is_auto_trait_name(h) || (!keep_callable_bound && is_callable_trait_name(h))
                }) {
                    continue;
                }
                let before = predicates.len();
                self.lower_bound_into_clauses(scope, &b_ty, b, &param_map, &mut predicates);
                if let Some(h) = b.head_name() {
                    for clause in &predicates[before..] {
                        if let WorldClause::Trait { trait_ref, .. } = clause {
                            dep_traits.push((trait_ref.trait_id, h.to_owned()));
                        }
                    }
                }
            }
        }

        // Capture per-param trait clauses BEFORE moving `predicates` into `add_impl` so forwarding
        // associated types (`type Captures = M::Captures;`, `type Output = I::Output;`,
        // `type Item = I::Item;`) lower into real `WorldTy::Projection` instead of fake synth ADTs!
        let param_trait_bounds: Vec<(u32, WorldTraitRef)> = if !assoc_sigs.is_empty() {
            predicates
                .iter()
                .filter_map(|cl| match cl {
                    WorldClause::Trait { trait_ref, .. } => match trait_ref.args.first() {
                        Some(WorldArg::Ty(WorldTy::Param { index, .. })) => {
                            Some((*index, trait_ref.clone()))
                        }
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };

        let impl_ty_id = self.world.add_impl(
            trait_id,
            impl_generics,
            WorldTraitRef {
                trait_id,
                args: trait_args,
            },
            predicates,
            if parsed.is_negative {
                ImplPolarity::Negative
            } else {
                ImplPolarity::Positive
            },
        );

        // Register associated types on the impl (`type Target = ...;`, `type Output = ...;`, `type Item = ...;`)!
        if !self.world.trait_forbids_assoc_types(trait_id) {
            for (aname, asig) in assoc_sigs {
                if let Some(rhs_ty_expr) = parse_type_alias_target(asig) {
                    let is_param_assoc_proj = !rhs_ty_expr.is_global
                        && rhs_ty_expr.path.len() == 2
                        && (param_map.contains_key(&rhs_ty_expr.path[0])
                            || rhs_ty_expr.path[0] == "Self");
                    let rhs_wty = self.lower_type_expr_with_param_bounds(
                        (impl_crate, impl_mod, inline_path, None),
                        &rhs_ty_expr,
                        &param_map,
                        &param_trait_bounds,
                    );
                    // Never register a fake concrete synthetic ADT (e.g. `Adt("Captures")`) for
                    // an unresolvable `P::Assoc` projection — leaving it unnormalized preserves
                    // `Self::Assoc` instead of poisoning downstream method resolution!
                    if is_param_assoc_proj && !matches!(rhs_wty, WorldTy::Projection { .. }) {
                        continue;
                    }
                    let trait_assoc_id = self.ensure_trait_assoc(trait_id, aname);
                    self.world.add_impl_assoc_ty(
                        impl_ty_id,
                        trait_assoc_id,
                        aname,
                        vec![],
                        rhs_wty,
                    );
                }
            }
        }

        // Record single-hop blanket-impl (`""`) and generic-wrapper (`self_head`) base traits
        // (`ToString -> Display`, `AsyncWriteExt -> AsyncWrite`, `Blocking<T: Write>`,
        // `Range<A: Step>`) while excluding ubiquitous marker/conversion hub traits so
        // `MockWorld` memory stays tightly bounded (<= 15 MiB)!
        let is_blanket_impl = self_ty_expr.path.len() == 1
            && !self_ty_expr.is_global
            && param_map.contains_key(&self_ty_expr.path[0]);
        let dep_head_key: Option<String> = if is_blanket_impl {
            Some(String::new())
        } else if !param_map.is_empty() {
            self_ty_expr
                .head_name()
                .filter(|h| !h.is_empty() && !param_map.contains_key(*h))
                .map(str::to_owned)
        } else {
            None
        };
        if let Some(head_key) = dep_head_key
            && !dep_traits.is_empty()
        {
            let entry = self
                .trait_dep_traits
                .entry((trait_id, head_key))
                .or_default();
            for (dtid, dname) in &dep_traits {
                if entry.len() >= 4 {
                    break;
                }
                let is_hub_trait = matches!(
                    dname.as_str(),
                    "Sized"
                        | "Send"
                        | "Sync"
                        | "Unpin"
                        | "RefUnwindSafe"
                        | "UnwindSafe"
                        | "Freeze"
                        | "Copy"
                        | "Debug"
                        | "PartialEq"
                        | "Eq"
                        | "PartialOrd"
                        | "Ord"
                        | "Hash"
                        | "Default"
                        | "From"
                        | "Into"
                        | "TryFrom"
                        | "TryInto"
                        | "AsRef"
                        | "AsMut"
                        | "Borrow"
                        | "BorrowMut"
                        | "Deref"
                        | "DerefMut"
                        | "Drop"
                        | "Fn"
                        | "FnMut"
                        | "FnOnce"
                );
                if !is_hub_trait && *dtid != trait_id && !entry.iter().any(|(t, _)| *t == *dtid) {
                    entry.push((*dtid, dname.clone()));
                }
            }
        }

        for (dep_tid, dep_name) in dep_traits {
            if dep_tid != trait_id {
                self.ensure_impls_loaded(dep_tid, &dep_name, target_heads, depth + 1);
            }
        }
    }

    pub(in crate::tier2) fn materialize_derived_impl(
        &mut self,
        trait_id: TyDefId,
        adt_gid: GlobalDefId,
    ) {
        if !self.loaded_impl_defs.insert((trait_id, adt_gid)) {
            return;
        }
        let adt_id = self.intern_adt(adt_gid);
        let adt_generics = self.world.adt(adt_id).generics.clone();
        let adt_args: Vec<WorldArg> = adt_generics
            .iter()
            .map(|g| {
                WorldArg::Ty(WorldTy::Param {
                    index: g.index,
                    name: g.name.clone(),
                })
            })
            .collect();
        let self_wty = WorldTy::Adt(adt_id, adt_args);
        let expected_trait_args = self.world.trait_rec(trait_id).generics.len();
        let mut trait_args = vec![WorldArg::Ty(self_wty)];
        pad_args_to_len(&mut trait_args, expected_trait_args);
        let mut preds = Vec::new();
        for g in &adt_generics {
            let mut p_args = vec![WorldArg::Ty(WorldTy::Param {
                index: g.index,
                name: g.name.clone(),
            })];
            pad_args_to_len(&mut p_args, expected_trait_args);
            preds.push(WorldClause::Trait {
                trait_ref: WorldTraitRef {
                    trait_id,
                    args: p_args,
                },
                polarity: PredicatePolarity::Positive,
            });
        }
        let _ = self.world.add_impl(
            trait_id,
            adt_generics,
            WorldTraitRef {
                trait_id,
                args: trait_args,
            },
            preds,
            ImplPolarity::Positive,
        );
    }

    /// Collect all type heads mentioned in `ty` PLUS any omitted ADT default generic type heads
    /// (e.g. `Arc<dyn Vcpu>` implicitly references `alloc::alloc::Global` via `A = Global`), so
    /// `ensure_impls_loaded` loads trait impls for defaulted types too.
    pub(in crate::tier2) fn collect_type_heads_with_defaults(
        &mut self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        ty: &TypeExpr,
        out: &mut Vec<String>,
    ) {
        collect_type_heads(ty, out);
        // Check outer ADT (and 1 level of nested args) for omitted generic defaults.
        let mut work: Vec<&TypeExpr> = vec![ty];
        let mut idx = 0;
        while idx < work.len() && idx < 16 {
            let cur = work[idx];
            idx += 1;
            for a in &cur.args {
                work.push(a);
            }
            if cur.is_tuple() || cur.is_slice() || cur.is_closure() || cur.is_fn_ptr() {
                continue;
            }
            if !cur.is_global
                && cur.path.len() == 1
                && (cur.path[0] == "_"
                    || cur.path[0] == "Self"
                    || primitive_world_ty(&cur.path[0]).is_some())
            {
                continue;
            }
            let resolved = self
                .resolve_type_cached(from_crate, from_mod, inline_path, enclosing_item, cur)
                .map(|(_, unwrapped)| unwrapped);
            if let Some(concrete) = resolved
                && let Some(info) = self.resolver.def_info(concrete, self.overlay)
                && matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
            {
                // Always include the resolved definition's canonical name so re-export aliases
                // (`pub use RichFormatter as DefaultFormatter;`, `use std::fs::File as StdFile;`)
                // load trait impls indexed under the real struct/enum name (`RichFormatter`, `File`)!
                if !info.name.is_empty() && !out.iter().any(|x| x == &info.name) {
                    out.push(info.name.clone());
                }
                self.intern_adt(concrete);
                if let Some(entry) = self.adt_defaults.get(&concrete).cloned() {
                    for dty in entry.defaults.iter().skip(cur.args.len()).flatten() {
                        collect_type_heads(dty, out);
                        if let Some((_, d_unwrapped)) = self.resolve_type_cached(
                            entry.crate_id,
                            entry.owner_mod,
                            &[],
                            None,
                            dty,
                        ) && let Some(dinfo) = self.resolver.def_info(d_unwrapped, self.overlay)
                            && !dinfo.name.is_empty()
                            && !out.iter().any(|x| x == &dinfo.name)
                        {
                            out.push(dinfo.name);
                        }
                    }
                }
            }
        }
    }

    /// Prove `self_ty: Trait<?0, ?1, ...>` using fresh existential inference variables for any
    /// trailing trait generic parameters (e.g. `Arc<dyn Vcpu>: AsRef<?0>`).
    /// Returns `Some(Certainty::Yes)` when uniquely proved, `Some(Certainty::Maybe(_))` when
    /// multiple impls match unconstrained existential params, or `None` on `NoSolution`.
    pub(crate) fn prove_trait_goal_existential(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
    ) -> Option<Certainty> {
        let expected_len = self.world.trait_rec(trait_id).generics.len();
        if expected_len <= 1 {
            return self
                .prove_trait_goal(param_env_clauses, self_ty, trait_id, &[])
                .then_some(Certainty::Yes);
        }
        match self.run_in_arena(|cx| {
            let clauses: Vec<_> = param_env_clauses
                .iter()
                .map(|c| cx.lower_clause(c))
                .collect();
            let param_env = ParamEnv::new(cx, &clauses);
            let solver = SolverContext::new(cx);
            let mut gargs: Vec<GenericArg<'_>> = Vec::with_capacity(expected_len);
            gargs.push(cx.lower_ty(self_ty).into());
            for _ in 1..expected_len {
                gargs.push(solver.0.next_ty_infer().into());
            }
            let args = cx.mk_args(&gargs);
            let tr = TraitRef::new_from_args(cx, trait_id, args);
            solver.prove_trait(param_env, tr).ok()
        }) {
            SolverOutcome::Done(res) => res,
            #[cfg(not(test))]
            SolverOutcome::Panicked => None,
        }
    }

    /// Prove `Adt<args...>: Trait` (or `&Adt` / `&mut Adt`) when one or more generic arguments of
    /// `base_wty` are genuinely unbound inference placeholders (e.g. `let mut buf = Vec::with_capacity(64);`
    /// or `let mut buf = Vec::new();` where `T` / `_` is NOT a rigid generic param of the caller).
    /// Returns `Some(resolved_slot_tys)` ONLY on `Ok(Certainty::Yes)` (unique concrete impl match),
    /// where `resolved_slot_tys` lists `(arg_idx, TypeExpr)` unified by `rustc_next_trait_solver`
    /// so `find_matching_trait_impl_override` resolves straight to the concrete impl override
    /// (e.g. `impl MySqlBufMutExt for Vec<u8>::put_uint_lenenc`, `impl Write for Vec<u8>::write_all`).
    pub(crate) fn prove_trait_goal_with_infer_adt_args(
        &self,
        param_env_clauses: &[WorldClause],
        base_wty: &WorldTy,
        trait_id: TyDefId,
        unbound_arg_mask: &[bool],
        param_names: &[String],
    ) -> Option<Vec<(usize, TypeExpr)>> {
        let WorldTy::Adt(adt_def_id, base_args) = base_wty else {
            return None;
        };
        if !unbound_arg_mask.iter().any(|&b| b) {
            return None;
        }
        let expected_len = self.world.trait_rec(trait_id).generics.len().max(1);
        match self.run_in_arena(|cx| {
            let clauses: Vec<_> = param_env_clauses
                .iter()
                .map(|c| cx.lower_clause(c))
                .collect();
            let param_env = ParamEnv::new(cx, &clauses);
            let adt_def = cx.world().adt_def(*adt_def_id);
            let erased_r = cx.lower_region(&WorldRegion::Erased);
            for wrap in [None, Some(Mutability::Not), Some(Mutability::Mut)] {
                let solver = SolverContext::new(cx);
                let mut infer_slots: Vec<(usize, rsym_ty::types::Ty<'_>)> = Vec::new();
                let adt_args: Vec<GenericArg<'_>> = base_args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        if unbound_arg_mask.get(i).copied().unwrap_or(false) {
                            let iv = solver.0.next_ty_infer();
                            infer_slots.push((i, iv));
                            iv.into()
                        } else {
                            cx.lower_arg(a)
                        }
                    })
                    .collect();
                let mut self_ty = <rsym_ty::types::Ty<'_> as ra_ap_rustc_type_ir::inherent::Ty<
                    _,
                >>::new_adt(cx, adt_def, cx.mk_args(&adt_args));
                if let Some(m) = wrap {
                    self_ty =
                        <rsym_ty::types::Ty<'_> as ra_ap_rustc_type_ir::inherent::Ty<_>>::new_ref(
                            cx, erased_r, self_ty, m,
                        );
                }
                let mut gargs: Vec<GenericArg<'_>> = Vec::with_capacity(expected_len);
                gargs.push(self_ty.into());
                for _ in 1..expected_len {
                    gargs.push(solver.0.next_ty_infer().into());
                }
                let tr = TraitRef::new_from_args(cx, trait_id, cx.mk_args(&gargs));
                if matches!(solver.prove_trait(param_env, tr), Ok(Certainty::Yes)) {
                    let mut lifted_slots: Vec<(usize, TypeExpr)> = Vec::new();
                    for (slot_idx, iv) in infer_slots {
                        let resolved_iv = solver.0.resolve_vars_if_possible(iv);
                        if let Some(te) = lift_solver_ty(cx, resolved_iv, param_names) {
                            lifted_slots.push((slot_idx, te));
                        }
                    }
                    return Some(lifted_slots);
                }
            }
            None
        }) {
            SolverOutcome::Done(res) => res,
            #[cfg(not(test))]
            SolverOutcome::Panicked => None,
        }
    }

    /// Prove `self_ty: Trait<extra_args...>` using the real `ra-ap-rustc_next_trait_solver`
    /// inside an ephemeral `QueryArena` (drops to 0 bytes immediately on return).
    pub(crate) fn prove_trait_goal(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
        extra_args: &[WorldArg],
    ) -> bool {
        match self.prove_trait_goal_checked(param_env_clauses, self_ty, trait_id, extra_args) {
            SolverOutcome::Done(proved) => proved,
            #[cfg(not(test))]
            SolverOutcome::Panicked => false,
        }
    }

    pub(crate) fn prove_trait_goal_checked(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
        extra_args: &[WorldArg],
    ) -> SolverOutcome<bool> {
        let expected_len = self.world.trait_rec(trait_id).generics.len();
        let mut args = Vec::with_capacity(expected_len);
        args.push(WorldArg::Ty(self_ty.clone()));
        args.extend_from_slice(extra_args);
        pad_args_to_len(&mut args, expected_len);
        let trait_ref = WorldTraitRef { trait_id, args };

        self.run_in_arena(|cx| {
            let clauses: Vec<_> = param_env_clauses
                .iter()
                .map(|c| cx.lower_clause(c))
                .collect();
            let param_env = ParamEnv::new(cx, &clauses);
            let tr = cx.lower_trait_ref(&trait_ref);
            let solver = SolverContext::new(cx);
            matches!(solver.prove_trait(param_env, tr), Ok(Certainty::Yes))
        })
    }

    /// Normalize `<self_ty as Trait<extra_args...>>::assoc_name` using `ra-ap-rustc_next_trait_solver`
    /// inside an ephemeral `QueryArena` and lift the normalized result back to `TypeExpr`.
    pub(crate) fn normalize_assoc_ty(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
        assoc_name: &str,
        extra_args: &[WorldArg],
        param_names: &[String],
    ) -> Option<TypeExpr> {
        self.normalize_assoc_ty_full(
            param_env_clauses,
            self_ty,
            trait_id,
            assoc_name,
            extra_args,
            param_names,
        )
        .map(|(te, _)| te)
    }

    /// Normalize `<self_ty as Trait<extra_args...>>::assoc_name`, returning BOTH the human `TypeExpr`
    /// and the exact `DefId`-preserving `WorldTy` (for chaining multi-hop `Deref` without losing
    /// non-imported intermediate ADT identities!).
    /// Preserves solver certainty in `self.had_uncertain_norm` when deep normalization is `Maybe`.
    pub(crate) fn normalize_assoc_ty_full(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
        assoc_name: &str,
        extra_args: &[WorldArg],
        param_names: &[String],
    ) -> Option<(TypeExpr, Option<WorldTy>)> {
        let res = self.normalize_assoc_ty_with_certainty(
            param_env_clauses,
            self_ty,
            trait_id,
            assoc_name,
            extra_args,
            param_names,
        )?;
        Some((res.ty, res.world_ty))
    }

    /// Normalize `<self_ty as Trait<extra_args...>>::assoc_name`, explicitly preserving
    /// `Certainty::Maybe` from `deeply_normalize_ty` instead of silently discarding it.
    pub(crate) fn normalize_assoc_ty_with_certainty(
        &self,
        param_env_clauses: &[WorldClause],
        self_ty: &WorldTy,
        trait_id: TyDefId,
        assoc_name: &str,
        extra_args: &[WorldArg],
        param_names: &[String],
    ) -> Option<NormalizedAssocTy> {
        if self.world.trait_forbids_assoc_types(trait_id) {
            return None;
        }
        let &assoc_id = self.assoc_map.get(&(trait_id, assoc_name.to_owned()))?;
        let expected_len = self.world.assoc_ty(assoc_id).generics.len();
        let mut args = Vec::with_capacity(expected_len);
        args.push(WorldArg::Ty(self_ty.clone()));
        args.extend_from_slice(extra_args);
        pad_args_to_len(&mut args, expected_len);

        match self.run_in_arena(|cx| {
            let clauses: Vec<_> = param_env_clauses
                .iter()
                .map(|c| cx.lower_clause(c))
                .collect();
            let param_env = ParamEnv::new(cx, &clauses);
            let lowered_args = cx.lower_args(&args);
            let alias = AliasTy::new_from_args(
                cx,
                AliasTyKind::Projection { def_id: assoc_id },
                lowered_args,
            );
            let solver = SolverContext::new(cx);
            let (norm, cert) = solver.normalize_alias_one_step(param_env, alias).ok()?;
            let one_step_cert = match cert {
                Certainty::Yes => NormCertainty::Yes,
                Certainty::Maybe(_) => {
                    // Only accept a `Maybe` one-step result when the outer structure resolved
                    // (not bare `?infer`) AND ambiguity came from an inner unresolved inference
                    // variable (e.g. `Wrap<?1t>` from an ambiguous nested projection), NEVER from
                    // an unproved outer `where`-clause on a concrete `Foo`.
                    if !matches!(norm.kind(), ra_ap_rustc_type_ir::TyKind::Infer(_))
                        && ty_contains_infer(norm)
                    {
                        NormCertainty::Maybe
                    } else {
                        return None;
                    }
                }
            };
            let (deep, deep_cert) = match solver.deeply_normalize_ty(param_env, norm) {
                Ok((t, Certainty::Yes)) => (t, NormCertainty::Yes),
                Ok((t, Certainty::Maybe(_))) => (t, NormCertainty::Maybe),
                Err(_) => (norm, NormCertainty::Maybe),
            };
            let certainty =
                if one_step_cert == NormCertainty::Yes && deep_cert == NormCertainty::Yes {
                    NormCertainty::Yes
                } else {
                    NormCertainty::Maybe
                };
            let te = lift_solver_ty(cx, deep, param_names)?;
            let wty = lift_solver_to_world_ty(deep, param_names);
            Some((te, wty, certainty))
        }) {
            SolverOutcome::Done(Some((mut te, wty, certainty))) => {
                if let Some(ref w) = wty {
                    self.stamp_lifted_adt_origins(&mut te, w);
                }
                if certainty == NormCertainty::Maybe {
                    self.had_uncertain_norm.set(true);
                }
                Some(NormalizedAssocTy {
                    ty: te,
                    world_ty: wty,
                    certainty,
                })
            }
            SolverOutcome::Done(None) => None,
            #[cfg(not(test))]
            SolverOutcome::Panicked => None,
        }
    }

    pub(super) fn stamp_lifted_adt_origins(&self, te: &mut TypeExpr, wty: &WorldTy) {
        match wty {
            WorldTy::Adt(def_id, args) => {
                if let Some((orig_te, param_names)) = self.opaque_rev.get(def_id) {
                    let mut restored = if param_names.is_empty() || args.is_empty() {
                        orig_te.clone()
                    } else {
                        let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                        let mut ty_idx = 0usize;
                        for arg in args {
                            if let WorldArg::Ty(inner) = arg {
                                if let (Some(pname), Some(t_arg)) =
                                    (param_names.get(ty_idx), te.args.get_mut(ty_idx))
                                {
                                    self.stamp_lifted_adt_origins(t_arg, inner);
                                    subst.insert(pname.clone(), t_arg.clone());
                                }
                                ty_idx += 1;
                            }
                        }
                        if subst.is_empty() {
                            orig_te.clone()
                        } else {
                            orig_te.substitute_params(&subst)
                        }
                    };
                    restored.prepend_wrappers_from(te);
                    *te = restored;
                    return;
                }
                if te.head_name() == Some("__RsymArray") {
                    te.is_array = true;
                    te.path = vec!["[slice]".to_owned()];
                }
                if let Some(&gid) = self.adt_rev.get(def_id)
                    && let Some(info) = self.resolver.def_info(gid, self.overlay)
                {
                    if te.origin.is_none() {
                        te.origin = Some((gid.crate_id, info.owner_mod));
                    }
                    if info.kind == DefKind::Trait {
                        te.is_dyn_trait = true;
                        let canon = strip_raw_ident(&info.name);
                        if !canon.is_empty() && te.path.last().map(String::as_str) != Some(canon) {
                            te.path = vec![canon.to_owned()];
                            te.is_global = false;
                        }
                    }
                }
                let mut arg_idx = 0usize;
                for arg in args {
                    if let WorldArg::Ty(inner) = arg {
                        if let Some(t_arg) = te.args.get_mut(arg_idx) {
                            self.stamp_lifted_adt_origins(t_arg, inner);
                        }
                        arg_idx += 1;
                    }
                }
            }
            WorldTy::Ref(_, inner, _) | WorldTy::RawPtr(inner, _) => {
                self.stamp_lifted_adt_origins(te, inner);
            }
            WorldTy::Slice(inner) => {
                if let Some(t_arg) = te.args.first_mut() {
                    self.stamp_lifted_adt_origins(t_arg, inner);
                }
            }
            WorldTy::Tuple(elems) => {
                for (t_arg, w_arg) in te.args.iter_mut().zip(elems.iter()) {
                    self.stamp_lifted_adt_origins(t_arg, w_arg);
                }
            }
            _ => {}
        }
    }

    /// Verify whether a candidate `impl` (including blanket `impl<T: Bound> Trait for T` and
    /// `where`-bounded impls) applies to `concrete_ty` using `rustc_next_trait_solver`!
    pub(crate) fn prove_impl_applies_to_type(
        &mut self,
        impl_scope: BoundScope<'_>,
        impl_sig: &str,
        concrete_ty: &TypeExpr,
        query_loc: (u16, u32),
        param_env: &FnParamEnv,
    ) -> Option<FxHashMap<String, TypeExpr>> {
        self.prove_impl_applies_to_type_with_placeholders(
            impl_scope,
            impl_sig,
            concrete_ty,
            (query_loc.0, query_loc.1, None),
            param_env,
            &[],
        )
    }

    pub(crate) fn prove_impl_applies_to_type_with_placeholders(
        &mut self,
        impl_scope: BoundScope<'_>,
        impl_sig: &str,
        concrete_ty: &TypeExpr,
        query_loc: (u16, u32, Option<(u16, u32)>),
        param_env: &FnParamEnv,
        unresolved_placeholders: &[String],
    ) -> Option<FxHashMap<String, TypeExpr>> {
        let BoundScope {
            crate_id: impl_crate,
            mod_id: impl_mod,
            inline: inline_path,
        } = impl_scope;
        let (query_crate, query_mod, alias_origin) = query_loc;
        let parsed = parse_full_impl(impl_sig);
        let impl_self_ty = parsed.self_ty.as_ref()?;
        let mut impl_param_set: FxHashSet<String> = parsed
            .generics
            .type_params
            .iter()
            .map(|p| p.name.clone())
            .collect();
        let const_params = crate::tier2::helpers::extract_const_generic_param_names(impl_sig);
        for cp in &const_params {
            impl_param_set.insert(cp.clone());
        }
        // Align const-generic impl self types (`impl<'a, T, const N: usize> Foo<'a, N, T>`) with
        // `concrete_ty` when `sig.rs` omitted const generic params from `concrete_ty.args`!
        let filtered_impl_self_ty;
        let eff_impl_self_ty =
            if !const_params.is_empty() && impl_self_ty.args.len() > concrete_ty.args.len() {
                let mut copy = impl_self_ty.clone();
                copy.args.retain(|a| {
                    !(a.path.len() == 1
                        && !a.is_global
                        && const_params.iter().any(|cp| cp == &a.path[0]))
                });
                if copy.args.len() == concrete_ty.args.len() {
                    filtered_impl_self_ty = copy;
                    &filtered_impl_self_ty
                } else {
                    impl_self_ty
                }
            } else {
                impl_self_ty
            };

        // If `eff_impl_self_ty` has more generic arguments than `concrete_ty` (e.g. `impl<T, A: Allocator> Vec<T, A>`
        // matched against `Vec<DiskConfig>`), pad `concrete_ty` from the ADT's declared generic defaults
        // (`Global`, `RandomState`, etc.) and remember each defaulted param's defining `(crate, mod)` so
        // `Global` resolves cleanly in `alloc` even when user code did not import `Global`.
        let mut padded_concrete;
        let mut default_param_origins: FxHashMap<String, (u16, u32)> = FxHashMap::default();
        let eff_concrete = if eff_impl_self_ty.args.len() > concrete_ty.args.len()
            && !concrete_ty.is_tuple()
            && !concrete_ty.is_slice()
        {
            padded_concrete = concrete_ty.clone();
            if let Some((_, adt_gid)) =
                self.resolve_type_cached(impl_crate, impl_mod, inline_path, None, eff_impl_self_ty)
            {
                self.intern_adt(adt_gid);
                if let Some(entry) = self.adt_defaults.get(&adt_gid).cloned() {
                    let orig_len = padded_concrete.args.len();
                    for (idx, def_opt) in entry
                        .defaults
                        .iter()
                        .enumerate()
                        .skip(orig_len)
                        .take(eff_impl_self_ty.args.len().saturating_sub(orig_len))
                    {
                        if let Some(def_ty) = def_opt {
                            padded_concrete.args.push(def_ty.clone());
                            if let Some(pat_arg) = eff_impl_self_ty.args.get(idx)
                                && pat_arg.path.len() == 1
                                && impl_param_set.contains(&pat_arg.path[0])
                            {
                                default_param_origins.insert(
                                    pat_arg.path[0].clone(),
                                    (entry.crate_id, entry.owner_mod),
                                );
                            }
                        }
                    }
                }
            }
            &padded_concrete
        } else {
            concrete_ty
        };

        let mut subst: FxHashMap<String, TypeExpr> = FxHashMap::default();
        if !unify_type_pattern(eff_impl_self_ty, eff_concrete, &impl_param_set, &mut subst) {
            return None;
        }

        // Identify generic impl parameters NOT constrained by `eff_impl_self_ty` (e.g. `B` in
        // `impl<B: HttpBody, E> Service<Request<B>> for Route<E>`): they are existential trait-arg
        // parameters determined later at the call site, so their bounds cannot be rejected against
        // receiver `Self` alone.
        let unbound_impl_params: Vec<&str> = parsed
            .generics
            .type_params
            .iter()
            .filter(|gp| !subst.contains_key(&gp.name))
            .map(|gp| gp.name.as_str())
            .collect();

        // Collect all generic bounds + `where` clauses from the `impl` and prove EACH ONE!
        let mut all_checks: Vec<(TypeExpr, u16, u32, Vec<ParsedTraitBound>)> = Vec::new();
        for gp in &parsed.generics.type_params {
            if !gp.bounds.is_empty() {
                let Some(actual) = subst.get(&gp.name).cloned() else {
                    continue;
                };
                let (lc, lm) = default_param_origins
                    .get(&gp.name)
                    .copied()
                    .unwrap_or((query_crate, query_mod));
                all_checks.push((actual, lc, lm, gp.bounds.clone()));
            }
        }
        for wp in &parsed.generics.where_preds {
            let actual = wp.bounded_ty.substitute_params(&subst);
            if unbound_impl_params
                .iter()
                .any(|u| crate::tier2::infer::type_expr_mentions_param(&actual, u))
            {
                continue;
            }
            let (lc, lm) = if wp.bounded_ty.path.len() == 1 {
                default_param_origins
                    .get(&wp.bounded_ty.path[0])
                    .copied()
                    .unwrap_or((query_crate, query_mod))
            } else {
                (query_crate, query_mod)
            };
            all_checks.push((actual, lc, lm, wp.bounds.clone()));
        }

        for (actual_ty, lower_crate, lower_mod, bounds) in all_checks {
            // Defer trait-bound rejection on unresolved local inference placeholders or partial
            // wildcard types (e.g. `?K`, `Vec<_>`, `Vec<__RsymVecElem>`, `HashMap<_, Vec<_>>`)!
            if crate::tier2::helpers::contains_wildcard(&actual_ty)
                || crate::tier2::infer::type_expr_mentions_param(
                    &actual_ty,
                    crate::tier2::infer::VEC_MACRO_ELEM_PLACEHOLDER,
                )
                || unresolved_placeholders
                    .iter()
                    .any(|u| crate::tier2::infer::type_expr_mentions_param(&actual_ty, u))
            {
                continue;
            }
            // Prefer explicit `actual_ty.origin` FIRST (e.g. `FxBuildHasher` stamped with
            // `(rustc_hash, MOD_ROOT)` during `FxHashSet<T>` alias expansion), then fall back
            // to caller / alias / impl scope when resolving concrete types for bound checks!
            let (eff_crate, eff_mod) = if let Some((oc, om)) = actual_ty.origin {
                (oc, om)
            } else if (lower_crate, lower_mod) == (query_crate, query_mod)
                && (query_crate != impl_crate || query_mod != impl_mod || alias_origin.is_some())
                && !actual_ty.path.is_empty()
                && !actual_ty.is_tuple()
                && !actual_ty.is_slice()
                && actual_ty.head_name().is_some_and(|h| {
                    !param_env.type_params.contains_key(h) && !crate::std_tables::is_named_prim(h)
                })
            {
                let found_in_query = self
                    .resolve_type_cached(query_crate, query_mod, &[], None, &actual_ty)
                    .is_some();
                if found_in_query {
                    (lower_crate, lower_mod)
                } else if let Some((ac, am)) = alias_origin
                    && self
                        .resolve_type_all_cached(ac, am, &[], None, &actual_ty)
                        .into_iter()
                        .any(|d| {
                            self.resolver
                                .def_info(d, self.overlay)
                                .is_some_and(|i| i.kind != DefKind::Trait)
                        })
                {
                    (ac, am)
                } else {
                    (impl_crate, impl_mod)
                }
            } else {
                (lower_crate, lower_mod)
            };
            // Expand concrete `DefKind::TypeAlias` actuals (e.g. `FxHashSet<String>` ->
            // `HashSet<String, BuildHasherDefault<FxHasher>>`) BEFORE collecting heads & proving
            // trait bounds (`V: Default`, `K: Eq + Hash`, etc.) so `Entry::or_default()` and
            // generic `where`-clause checks load the underlying type's impls! Never expand a
            // caller `ParamEnv` generic type parameter (e.g. `W`, `Bs`, `T`) via FST alias lookup!
            let is_caller_param = actual_ty.path.len() == 1
                && !actual_ty.is_global
                && param_env.is_type_param(&actual_ty.path[0]);
            let actual_ty = if is_caller_param {
                actual_ty
            } else {
                self.expand_type_alias_in_scope(eff_crate, eff_mod, &[], actual_ty)
            };
            let mut heads = Vec::new();
            self.collect_type_heads_with_defaults(
                eff_crate,
                eff_mod,
                &[],
                None,
                &actual_ty,
                &mut heads,
            );
            for b in bounds {
                let Some(bhead) = b.head_name() else {
                    continue;
                };
                if let Some(StdSpecialTrait::Auto(canonical_auto)) = self
                    .resolve_std_special_trait_in_scope(
                        impl_crate,
                        impl_mod,
                        inline_path,
                        &b.trait_path,
                        b.is_global,
                    )
                {
                    if self.check_auto_trait_bound(
                        canonical_auto,
                        &actual_ty,
                        eff_crate,
                        eff_mod,
                        &[],
                        param_env,
                        0,
                    ) == BoundResult::Unsatisfied
                    {
                        return None;
                    }
                    continue;
                }
                if is_callable_trait_name(bhead) {
                    // Expand type alias (e.g. `type PatternSetPoolFn = Box<dyn Fn() -> PatternSet + ...>`)
                    // and peel smart-pointer wrappers (`Box<dyn Fn(...)>`) to check callable bounds!
                    let expanded = if is_caller_param {
                        actual_ty.clone()
                    } else {
                        self.expand_type_alias_in_scope(eff_crate, eff_mod, &[], actual_ty.clone())
                    };
                    let peeled = expanded.peel_smart_ptr();
                    if peeled.is_callable_sig() {
                        if let (Some(out_pat), Some(actual_out)) =
                            (b.fn_output.as_ref(), peeled.callable_output())
                        {
                            unify_type_pattern(out_pat, actual_out, &impl_param_set, &mut subst);
                        }
                        continue;
                    }
                    // Also accept generic type params whose `ParamEnv` carries an `Fn*` bound.
                    if peeled.path.len() == 1
                        && param_env
                            .bounds_by_param
                            .get(&peeled.path[0])
                            .is_some_and(|pbs| {
                                pbs.iter()
                                    .any(|pb| pb.head_name().is_some_and(is_callable_trait_name))
                            })
                    {
                        continue;
                    }
                }
                // Direct `dyn Trait<Args>` / `impl Trait<Args>` bound satisfaction (including
                // supertraits, e.g. `impl<S: Service<Request> + ?Sized, Request> Service<Request> for Box<S>`
                // applied to `Box<dyn CloneService<T, ...>>` where `trait CloneService<R>: Service<R>`):
                // verify trait identity (or supertrait chain) and unify `b.args` into `subst`!
                if (actual_ty.is_dyn_trait || actual_ty.is_impl_trait)
                    && b.assoc_bindings.is_empty()
                {
                    let a_segs: Vec<&str> = actual_ty.path.iter().map(String::as_str).collect();
                    let a_defs = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        eff_crate,
                        eff_mod,
                        &[],
                        None,
                        &a_segs,
                        actual_ty.is_global,
                    );
                    let b_segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
                    let b_defs = resolve_path_with_cache(
                        self.resolver,
                        self.overlay,
                        &mut self.path_resolve_cache,
                        impl_crate,
                        impl_mod,
                        inline_path,
                        None,
                        &b_segs,
                        b.is_global,
                    );
                    let same_head = actual_ty
                        .head_name()
                        .is_some_and(|h| strip_raw_ident(h) == strip_raw_ident(bhead));
                    let direct_match = same_head
                        && (a_defs.is_empty()
                            || b_defs.is_empty()
                            || a_defs.iter().any(|d| b_defs.contains(d)));
                    if direct_match {
                        let mut args_ok = true;
                        for (b_arg, a_arg) in b.args.iter().zip(actual_ty.args.iter()) {
                            if !unify_type_pattern(b_arg, a_arg, &impl_param_set, &mut subst) {
                                args_ok = false;
                                break;
                            }
                        }
                        if args_ok {
                            continue;
                        }
                    } else if !a_defs.is_empty() && !b_defs.is_empty() {
                        // Walk supertraits of `dyn SubTrait<Args>` (BFS up to depth 4) while
                        // substituting generic parameters down to the matching supertrait!
                        let mut queue: std::collections::VecDeque<(
                            GlobalDefId,
                            Vec<TypeExpr>,
                            u8,
                        )> = std::collections::VecDeque::new();
                        let mut seen_st: FxHashSet<GlobalDefId> = FxHashSet::default();
                        for &ad in &a_defs {
                            if self.resolver.def_kind(ad, self.overlay) == Some(DefKind::Trait)
                                && seen_st.insert(ad)
                            {
                                queue.push_back((ad, actual_ty.args.clone(), 0));
                            }
                        }
                        let mut super_matched = false;
                        while let Some((cur_td, cur_args, d)) = queue.pop_front() {
                            if d >= 4 {
                                continue;
                            }
                            let Some(tinfo) = self.resolver.def_info(cur_td, self.overlay) else {
                                continue;
                            };
                            let thdr = crate::sig::parse_trait_header(&tinfo.signature);
                            let mut tsubst: FxHashMap<String, TypeExpr> = FxHashMap::default();
                            for (tp, arg) in thdr.generics.type_params.iter().zip(cur_args.iter()) {
                                tsubst.insert(tp.name.clone(), arg.clone());
                            }
                            let (tc, tm) = self.resolver.origin_scope_for_def(
                                cur_td,
                                tinfo.owner_mod,
                                self.overlay,
                            );
                            for sb in &thdr.super_bounds {
                                let sb_segs: Vec<&str> =
                                    sb.trait_path.iter().map(String::as_str).collect();
                                let sb_defs = resolve_path_with_cache(
                                    self.resolver,
                                    self.overlay,
                                    &mut self.path_resolve_cache,
                                    tc,
                                    tm,
                                    &[],
                                    None,
                                    &sb_segs,
                                    sb.is_global,
                                );
                                let sb_args: Vec<TypeExpr> = sb
                                    .args
                                    .iter()
                                    .map(|a| a.substitute_params(&tsubst))
                                    .collect();
                                if sb_defs.iter().any(|sd| b_defs.contains(sd)) {
                                    let mut args_ok = true;
                                    for (b_arg, a_arg) in b.args.iter().zip(sb_args.iter()) {
                                        if !unify_type_pattern(
                                            b_arg,
                                            a_arg,
                                            &impl_param_set,
                                            &mut subst,
                                        ) {
                                            args_ok = false;
                                            break;
                                        }
                                    }
                                    if args_ok {
                                        super_matched = true;
                                        break;
                                    }
                                }
                                for sd in sb_defs {
                                    if self.resolver.def_kind(sd, self.overlay)
                                        == Some(DefKind::Trait)
                                        && seen_st.insert(sd)
                                    {
                                        queue.push_back((sd, sb_args.clone(), d + 1));
                                    }
                                }
                            }
                            if super_matched {
                                break;
                            }
                        }
                        if super_matched {
                            continue;
                        }
                    }
                }
                let tid = self.resolve_trait_ty_id(
                    impl_crate,
                    impl_mod,
                    inline_path,
                    &b.trait_path,
                    b.is_global,
                    b.args.len(),
                );
                self.ensure_impls_loaded(tid, bhead, &heads, 0);
                let wty = self.lower_type_expr(
                    eff_crate,
                    eff_mod,
                    &[],
                    None,
                    &actual_ty,
                    &param_env.type_params,
                );
                if b.args.is_empty()
                    && b.assoc_bindings.is_empty()
                    && primitive_satisfies_std_trait(&wty, bhead)
                {
                    continue;
                }
                // Structural tuple (`(T0, ..., Tn)`, n <= 12) and slice (`[T]`) satisfaction for
                // macro-generated stdlib traits (`tuple_impls!` in `core`: `PartialEq`, `Eq`,
                // `PartialOrd`, `Ord`, `Hash`, `Clone`, `Copy`, `Debug`, `Default`).
                if b.args.is_empty()
                    && b.assoc_bindings.is_empty()
                    && self.structural_ty_satisfies_std_trait(
                        &param_env.world_clauses,
                        &wty,
                        tid,
                        bhead,
                        0,
                    )
                {
                    continue;
                }
                // Fast ephemeral memo for concrete 0-type-arg ADT trait goals (e.g. `Global: Allocator`,
                // `DbInterner<'db>: Trait`) when no param-env clauses override the proof.
                let cache_key = if b.args.is_empty()
                    && b.assoc_bindings.is_empty()
                    && param_env.world_clauses.is_empty()
                {
                    if let WorldTy::Adt(adt_id, ref wargs) = wty
                        && wargs
                            .iter()
                            .all(|a| matches!(a, WorldArg::Region(WorldRegion::Erased)))
                    {
                        Some((tid, adt_id))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ck) = cache_key
                    && let Some(&cached) = self.concrete_trait_goal_cache.get(&ck)
                {
                    if !cached {
                        return None;
                    }
                    continue;
                }
                let extra: Vec<WorldArg> = b
                    .args
                    .iter()
                    .map(|a| {
                        let sa = a.substitute_params(&subst);
                        WorldArg::Ty(self.lower_type_expr(
                            query_crate,
                            query_mod,
                            &[],
                            None,
                            &sa,
                            &param_env.type_params,
                        ))
                    })
                    .collect();
                let outcome =
                    self.prove_trait_goal_checked(&param_env.world_clauses, &wty, tid, &extra);
                let ok = match outcome {
                    SolverOutcome::Done(ok) => {
                        if let Some(ck) = cache_key {
                            self.concrete_trait_goal_cache.insert(ck, ok);
                        }
                        ok
                    }
                    #[cfg(not(test))]
                    SolverOutcome::Panicked => false,
                };
                if !ok {
                    // In `--no-std` environments (no sysroot indexed), synthetic/mock crates may
                    // declare a bare `pub trait Send {}` stub without writing explicit impls for
                    // every struct. Fall back to the conservative auto-trait checker only then.
                    if self
                        .resolver
                        .sysroot_crate_ids()
                        .iter()
                        .all(|x| x.is_none())
                        && let Some(StdSpecialTrait::Auto(auto_name)) =
                            classify_std_special_trait_name(bhead)
                        && self.check_auto_trait_bound(
                            auto_name,
                            &actual_ty,
                            eff_crate,
                            eff_mod,
                            &[],
                            param_env,
                            0,
                        ) != BoundResult::Unsatisfied
                    {
                        continue;
                    }
                    return None;
                }
                // Also check associated-type equality constraints (e.g. `T: Source<Item = Foo>`)!
                for (assoc_name, expected_assoc) in &b.assoc_bindings {
                    self.ensure_trait_assoc(tid, assoc_name);
                    let expected_sub = expected_assoc.substitute_params(&subst);
                    let actual_norm = self.normalize_assoc_ty_with_certainty(
                        &param_env.world_clauses,
                        &wty,
                        tid,
                        assoc_name,
                        &extra,
                        &param_env.param_names,
                    )?;
                    if actual_norm.certainty == NormCertainty::Maybe
                        && crate::tier2::helpers::contains_wildcard(&actual_norm.ty)
                    {
                        return None;
                    }
                    if !unify_type_pattern(
                        &expected_sub,
                        &actual_norm.ty,
                        &impl_param_set,
                        &mut subst,
                    ) {
                        return None;
                    }
                }
            }
        }

        Some(subst)
    }
}

fn collect_world_ty_params(ty: &WorldTy, out: &mut Vec<(u32, String)>) {
    match ty {
        WorldTy::Param { index, name } => out.push((*index, name.clone())),
        WorldTy::Adt(_, args)
        | WorldTy::Opaque { args, .. }
        | WorldTy::Projection { args, .. }
        | WorldTy::FnDef(_, args) => {
            for a in args {
                if let WorldArg::Ty(inner) = a {
                    collect_world_ty_params(inner, out);
                }
            }
        }
        WorldTy::Ref(_, inner, _) | WorldTy::RawPtr(inner, _) | WorldTy::Slice(inner) => {
            collect_world_ty_params(inner, out);
        }
        WorldTy::Tuple(elems) => {
            for e in elems {
                collect_world_ty_params(e, out);
            }
        }
        WorldTy::Bool
        | WorldTy::Char
        | WorldTy::Str
        | WorldTy::Never
        | WorldTy::Int(_)
        | WorldTy::Uint(_)
        | WorldTy::Float(_) => {}
    }
}

fn remap_world_ty_params(ty: &WorldTy, remap: &FxHashMap<u32, u32>) -> WorldTy {
    let map_args = |args: &[WorldArg]| -> Vec<WorldArg> {
        args.iter()
            .map(|a| match a {
                WorldArg::Ty(inner) => WorldArg::Ty(remap_world_ty_params(inner, remap)),
                WorldArg::Region(r) => WorldArg::Region(r.clone()),
            })
            .collect()
    };
    match ty {
        WorldTy::Param { index, name } => WorldTy::Param {
            index: remap.get(index).copied().unwrap_or(*index),
            name: name.clone(),
        },
        WorldTy::Adt(def, args) => WorldTy::Adt(*def, map_args(args)),
        WorldTy::Opaque { def_id, args } => WorldTy::Opaque {
            def_id: *def_id,
            args: map_args(args),
        },
        WorldTy::Projection { assoc_def_id, args } => WorldTy::Projection {
            assoc_def_id: *assoc_def_id,
            args: map_args(args),
        },
        WorldTy::FnDef(def, args) => WorldTy::FnDef(*def, map_args(args)),
        WorldTy::Ref(r, inner, m) => {
            WorldTy::Ref(r.clone(), Box::new(remap_world_ty_params(inner, remap)), *m)
        }
        WorldTy::RawPtr(inner, m) => {
            WorldTy::RawPtr(Box::new(remap_world_ty_params(inner, remap)), *m)
        }
        WorldTy::Slice(inner) => WorldTy::Slice(Box::new(remap_world_ty_params(inner, remap))),
        WorldTy::Tuple(elems) => WorldTy::Tuple(
            elems
                .iter()
                .map(|e| remap_world_ty_params(e, remap))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn ty_contains_infer(ty: rsym_ty::types::Ty<'_>) -> bool {
    use ra_ap_rustc_type_ir::{GenericArgKind, TyKind};
    match ty.kind() {
        TyKind::Infer(_) => true,
        TyKind::Adt(_, args) => args.0.iter().any(|a| match a.kind() {
            GenericArgKind::Type(inner) => ty_contains_infer(inner),
            _ => false,
        }),
        TyKind::Alias(alias) => alias.args.0.iter().any(|a| match a.kind() {
            GenericArgKind::Type(inner) => ty_contains_infer(inner),
            _ => false,
        }),
        TyKind::Ref(_, inner, _)
        | TyKind::RawPtr(inner, _)
        | TyKind::Slice(inner)
        | TyKind::Array(inner, _) => ty_contains_infer(inner),
        TyKind::Tuple(elems) => elems.0.iter().any(|&e| ty_contains_infer(e)),
        _ => false,
    }
}

#[cfg(test)]
mod certainty_tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use rsym_index::{IndexOptions, index_workspace};

    use crate::NavEngine;

    static CTR: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn deep_normalization_preserves_certainty_maybe_instead_of_dropping_it() {
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rsym-cert-maybe-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"cert_test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(ws.join("src/lib.rs"), "pub struct Dummy;\n").unwrap();
        let world_path = dir.join("world.ridx");
        index_workspace(&IndexOptions {
            manifest_path: ws.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: dir.join("shards"),
            include_std: false,
            threads: 1,
            ..Default::default()
        })
        .unwrap();
        let eng = NavEngine::open(&world_path).unwrap();
        let mut session = Tier2Session::new(&eng.resolver, None);

        // Construct a minimal SolverWorld where:
        // - `Outer::Out` for `S` normalizes in one step with `Certainty::Yes` to `Wrap<<Amb as Inner>::Val>`
        // - `<Amb as Inner>::Val` has TWO overlapping impls so `deeply_normalize_ty` yields `Certainty::Maybe`!
        let adt_s = session.world.add_adt("S", vec![], vec![], None);
        let adt_amb = session.world.add_adt("Amb", vec![], vec![], None);
        let adt_wrap = session.world.add_adt(
            "Wrap",
            vec![GenericParamDesc {
                index: 0,
                name: "T".to_owned(),
                kind: GenericParamKind::Type,
            }],
            vec![],
            None,
        );
        let adt_ok = session.world.add_adt("ConcreteOk", vec![], vec![], None);

        let tr_inner = session.world.add_trait("Inner", vec![], false, None);
        let assoc_val =
            session
                .world
                .add_trait_assoc_ty(tr_inner, "Val", vec![], vec![], vec![], None);
        session
            .assoc_map
            .insert((tr_inner, "Val".to_owned()), assoc_val);

        let tr_outer = session.world.add_trait("Outer", vec![], false, None);
        let assoc_out =
            session
                .world
                .add_trait_assoc_ty(tr_outer, "Out", vec![], vec![], vec![], None);
        session
            .assoc_map
            .insert((tr_outer, "Out".to_owned()), assoc_out);

        // Two overlapping `Inner` impls for `Amb` -> ambiguous (`Certainty::Maybe`)!
        let w_amb = WorldTy::Adt(adt_amb, vec![]);
        let imp_i1 = session.world.add_impl(
            tr_inner,
            vec![],
            WorldTraitRef {
                trait_id: tr_inner,
                args: vec![WorldArg::Ty(w_amb.clone())],
            },
            vec![],
            ImplPolarity::Positive,
        );
        session
            .world
            .add_impl_assoc_ty(imp_i1, assoc_val, "Val", vec![], WorldTy::Bool);
        let imp_i2 = session.world.add_impl(
            tr_inner,
            vec![],
            WorldTraitRef {
                trait_id: tr_inner,
                args: vec![WorldArg::Ty(w_amb.clone())],
            },
            vec![],
            ImplPolarity::Positive,
        );
        session
            .world
            .add_impl_assoc_ty(imp_i2, assoc_val, "Val", vec![], WorldTy::Char);

        // `impl Outer for S { type Out = Wrap<<Amb as Inner>::Val>; }`
        let w_s = WorldTy::Adt(adt_s, vec![]);
        let nested_proj = WorldTy::Projection {
            assoc_def_id: assoc_val,
            args: vec![WorldArg::Ty(w_amb)],
        };
        let imp_o1 = session.world.add_impl(
            tr_outer,
            vec![],
            WorldTraitRef {
                trait_id: tr_outer,
                args: vec![WorldArg::Ty(w_s.clone())],
            },
            vec![],
            ImplPolarity::Positive,
        );
        session.world.add_impl_assoc_ty(
            imp_o1,
            assoc_out,
            "Out",
            vec![],
            WorldTy::Adt(adt_wrap, vec![WorldArg::Ty(nested_proj)]),
        );

        // Fully concrete `impl Outer for ConcreteOk { type Out = ConcreteOk; }` -> `Certainty::Yes`.
        let w_ok = WorldTy::Adt(adt_ok, vec![]);
        let imp_o2 = session.world.add_impl(
            tr_outer,
            vec![],
            WorldTraitRef {
                trait_id: tr_outer,
                args: vec![WorldArg::Ty(w_ok.clone())],
            },
            vec![],
            ImplPolarity::Positive,
        );
        session
            .world
            .add_impl_assoc_ty(imp_o2, assoc_out, "Out", vec![], w_ok.clone());

        // 1. Fully concrete normalization preserves `NormCertainty::Yes`.
        let res_yes = session
            .normalize_assoc_ty_with_certainty(&[], &w_ok, tr_outer, "Out", &[], &[])
            .expect("concrete Outer::Out must normalize");
        assert_eq!(res_yes.certainty, NormCertainty::Yes);
        assert_eq!(res_yes.ty.head_name(), Some("ConcreteOk"));
        assert!(!session.had_uncertain_norm());

        // 2. Ambiguous nested projection returns partial `Wrap<_>` for display/ranking AND
        //    preserves `NormCertainty::Maybe` (setting `had_uncertain_norm` for refs/rename)!
        let res_maybe = session
            .normalize_assoc_ty_with_certainty(&[], &w_s, tr_outer, "Out", &[], &[])
            .expect("Outer::Out with ambiguous nested projection must return partial Wrap");
        assert_eq!(
            res_maybe.certainty,
            NormCertainty::Maybe,
            "deep normalization Certainty::Maybe must be preserved, not dropped!"
        );
        assert_eq!(res_maybe.ty.head_name(), Some("Wrap"));
        assert!(session.had_uncertain_norm());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_vs_warm_method_probe_cache_preserves_uncertain_certainty() {
        use std::fs;

        let dir =
            std::env::temp_dir().join(format!("rsym_cold_warm_probe_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"cw_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        let src = r#"
pub trait Deref {
    type Target;
}
pub trait Inner {
    type Val;
}
pub struct Amb;
pub struct Wrap<T>(pub T);
impl<T> Wrap<T> {
    pub fn ping(&self) -> u32 { 1 }
}
pub struct Holder;
impl Deref for Holder {
    type Target = Wrap<Amb>;
}
pub fn two_calls(h: Holder) -> u32 {
    let a = h.ping();
    let b = h.ping();
    a + b
}
pub fn second_fn_call(h: Holder) -> u32 {
    h.ping()
}
"#;
        let lib_rs = dir.join("src/lib.rs");
        fs::write(&lib_rs, src).unwrap();
        let world_path = dir.join("world.ridx");
        rsym_index::index_workspace(&rsym_index::IndexOptions {
            manifest_path: dir.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: dir.join("shards"),
            include_std: false,
            threads: 1,
            ..Default::default()
        })
        .unwrap();

        let eng = NavEngine::open(&world_path).unwrap();
        let mut session = Tier2Session::new(&eng.resolver, None);
        // Wire `impl Deref for Holder { type Target = Wrap<<Amb as Inner>::Val>; }` with two
        // overlapping `impl Inner for Amb` in `session.world` so `Deref::Target` yields a genuine
        // `NormCertainty::Maybe` deep normalization!
        let resolve_gid = |name: &str| {
            eng.resolver.resolve_path_with_overlay(
                0,
                crate::module_tree::MOD_ROOT,
                &[],
                None,
                &[name],
                false,
                0,
                None,
            )[0]
        };
        let adt_holder = session.intern_adt(resolve_gid("Holder"));
        let adt_amb = session.intern_adt(resolve_gid("Amb"));
        let adt_wrap = session.intern_adt(resolve_gid("Wrap"));
        let tr_deref = session.get_or_create_lang_trait(
            0,
            crate::module_tree::MOD_ROOT,
            "Deref",
            Some("Target"),
        );
        let assoc_target = session.ensure_trait_assoc(tr_deref, "Target");
        let tr_inner = session.intern_trait(resolve_gid("Inner"));
        let assoc_val = session.ensure_trait_assoc(tr_inner, "Val");

        let w_amb = WorldTy::Adt(adt_amb, vec![]);
        for out_wty in [WorldTy::Bool, WorldTy::Char] {
            let imp = session.world.add_impl(
                tr_inner,
                vec![],
                WorldTraitRef {
                    trait_id: tr_inner,
                    args: vec![WorldArg::Ty(w_amb.clone())],
                },
                vec![],
                ImplPolarity::Positive,
            );
            session
                .world
                .add_impl_assoc_ty(imp, assoc_val, "Val", vec![], out_wty);
        }
        let nested_proj = WorldTy::Projection {
            assoc_def_id: assoc_val,
            args: vec![WorldArg::Ty(w_amb)],
        };
        let imp_deref = session.world.add_impl(
            tr_deref,
            vec![],
            WorldTraitRef {
                trait_id: tr_deref,
                args: vec![WorldArg::Ty(WorldTy::Adt(adt_holder, vec![]))],
            },
            vec![],
            ImplPolarity::Positive,
        );
        session.world.add_impl_assoc_ty(
            imp_deref,
            assoc_target,
            "Target",
            vec![],
            WorldTy::Adt(adt_wrap, vec![WorldArg::Ty(nested_proj)]),
        );
        session
            .loaded_trait_heads
            .insert((tr_deref, "Holder".to_owned()));
        session
            .loaded_trait_heads
            .insert((tr_inner, "Amb".to_owned()));

        let mut in_scope = None;
        let off1 = (src.find("let a = h.ping()").unwrap() + "let a = h.".len()) as u32;
        let off2 = (src.find("let b = h.ping()").unwrap() + "let b = h.".len()) as u32;
        let off3 = (src.find("    h.ping()").unwrap() + "    h.".len()) as u32;
        let tree = crate::syntax_tree::SyntaxTree::build_for_range(src, off1, off3, 2);
        let scope = crate::tier2::Tier2Scope {
            crate_id: 0,
            from_mod: crate::module_tree::MOD_ROOT,
            inline_path: &[],
            enclosing_item: None,
            src,
        };
        // 1. Intra-function cold (off1) vs warm `method_probe_cache` (off2):
        let res = crate::tier2::analyze_fn_in_tree_with_session_opts(
            &tree,
            &mut session,
            &mut in_scope,
            scope,
            off1,
            (off1, off2),
            true,
            None,
        )
        .expect("analyze two_calls");

        let hit1 = res
            .method_calls
            .get(&off1)
            .and_then(|(_, h)| h.as_ref())
            .expect("cold hit1 must resolve Wrap::ping");
        let hit2 = res
            .method_calls
            .get(&off2)
            .and_then(|(_, h)| h.as_ref())
            .expect("warm hit2 must resolve Wrap::ping");
        assert_eq!(hit1.method_def, hit2.method_def);
        assert_eq!(
            hit1.certainty,
            crate::tier2::InferCertainty::Uncertain,
            "cold hit1 must preserve InferCertainty::Uncertain"
        );
        assert_eq!(
            hit2.certainty,
            crate::tier2::InferCertainty::Uncertain,
            "warm cached hit2 MUST preserve InferCertainty::Uncertain (not drop it!)"
        );
        assert!(
            res.uncertain_norm_offsets.contains(&off1),
            "cold off1 must be recorded in uncertain_norm_offsets"
        );
        assert!(
            res.uncertain_norm_offsets.contains(&off2),
            "warm cached off2 MUST be recorded in uncertain_norm_offsets"
        );

        // 2. Cross-function warm `deref_chain_cache` (off3 in `second_fn_call`):
        let res2 = crate::tier2::analyze_fn_in_tree_with_session_opts(
            &tree,
            &mut session,
            &mut in_scope,
            scope,
            off3,
            (off3, off3),
            true,
            None,
        )
        .expect("analyze second_fn_call");
        let hit3 = res2
            .method_calls
            .get(&off3)
            .and_then(|(_, h)| h.as_ref())
            .expect("cross-fn warm deref hit3 must resolve Wrap::ping");
        assert_eq!(
            hit3.certainty,
            crate::tier2::InferCertainty::Uncertain,
            "cross-fn warm deref_chain_cache hit MUST preserve InferCertainty::Uncertain"
        );
        assert!(
            res2.uncertain_norm_offsets.contains(&off3),
            "cross-fn warm deref_chain_cache off3 MUST be recorded in uncertain_norm_offsets"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
