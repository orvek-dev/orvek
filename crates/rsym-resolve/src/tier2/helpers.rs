//! Internal helpers for Tier 2: `FnParamEnv` construction, solver type lifting,
//! structural pattern unification, and built-in std smart-pointer/iterator descriptors.

use std::collections::VecDeque;

use ra_ap_rustc_ast_ir::{FloatTy, IntTy, Mutability, UintTy};
use ra_ap_rustc_type_ir::inherent::IntoKind;
use ra_ap_rustc_type_ir::{PredicatePolarity, TyKind};
use rsym_parser::SyntaxKind;
use rsym_store::DefKind;
use rsym_ty::ArenaInterner;
use rsym_ty::types::Ty;
use rsym_ty::world::{WorldArg, WorldClause, WorldRegion, WorldTraitRef, WorldTy};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::sig::{
    TypeExpr, parse_adt_generics_and_tuple_fields, parse_fn_sig, parse_full_impl,
    parse_trait_header,
};
use crate::syntax_tree::SyntaxTree;

use super::FnParamEnv;
use super::session::Tier2Session;

// ============================================================================
// Internal Helpers: ParamEnv Construction, Unification, Lifting, Std Descriptors
// ============================================================================

pub(super) fn build_fn_param_env(
    tree: &SyntaxTree,
    fn_node: u32,
    session: &mut Tier2Session<'_>,
    scope: super::Tier2Scope<'_>,
) -> FnParamEnv {
    let crate_id = scope.crate_id;
    let from_mod = scope.from_mod;
    let inline_path = scope.inline_path;
    let src = scope.src;
    let mut env = FnParamEnv::default();

    // 1. Collect generics & bounds from enclosing `impl` or `trait` directly from the skeleton AST!
    let enc_hdr_owned: Option<(DefKind, String, Option<String>)> =
        tree.enclosing_impl_or_trait_node(fn_node).and_then(|enc| {
            let ek = match tree.nodes[enc as usize].kind {
                SyntaxKind::IMPL => Some(DefKind::Impl),
                SyntaxKind::TRAIT => Some(DefKind::Trait),
                _ => None,
            };
            let trait_name = (ek == Some(DefKind::Trait))
                .then(|| {
                    tree.find_child(enc, SyntaxKind::NAME)
                        .and_then(|n| tree.first_ident_tok(n))
                        .map(|t| crate::sig::strip_raw_ident(tree.tok_text(src, t)).to_owned())
                })
                .flatten();
            ek.map(|k| (k, extract_item_header_text(tree, src, enc), trait_name))
        });

    if let Some((enc_kind, hdr_text, enc_trait_name)) = enc_hdr_owned {
        collect_assoc_bounds_from_header(&hdr_text, &mut env);
        if enc_kind == DefKind::Impl {
            let parsed = parse_full_impl(&hdr_text);
            env.self_ty = parsed.self_ty;
            if let Some(ref tty) = parsed.trait_ty
                && let Some(thead) = tty.path.last()
            {
                let segs: Vec<&str> = tty.path.iter().map(String::as_str).collect();
                let tdef = session
                    .resolve_path_cached(
                        crate_id,
                        from_mod,
                        inline_path,
                        None,
                        &segs,
                        tty.is_global,
                    )
                    .into_iter()
                    .find(|&d| {
                        session.resolver.def_kind(d, session.overlay) == Some(DefKind::Trait)
                    });
                env.enclosing_impl_trait = Some((thead.clone(), tdef));
            }
            add_parsed_generics_to_env(
                &parsed.generics,
                &mut env,
                session,
                crate_id,
                from_mod,
                inline_path,
            );
        } else if enc_kind == DefKind::Trait {
            let parsed = parse_trait_header(&hdr_text);
            env.self_ty = Some(TypeExpr::simple("Self"));
            let self_idx = env.add_param("Self");
            let self_wty = WorldTy::Param {
                index: self_idx,
                name: "Self".to_owned(),
            };
            // Inside a trait's default method, `Self` always implements the enclosing trait itself
            // (so `self.other_trait_method(...)` resolves cleanly without falling through)!
            if let Some(tname) = enc_trait_name
                && !tname.is_empty()
            {
                let tdef = session
                    .resolve_path_cached(
                        crate_id,
                        from_mod,
                        inline_path,
                        None,
                        &[tname.as_str()],
                        false,
                    )
                    .into_iter()
                    .find(|&d| {
                        session.resolver.def_kind(d, session.overlay) == Some(DefKind::Trait)
                    });
                env.enclosing_impl_trait = Some((tname.clone(), tdef));
                let self_trait_bound = crate::sig::ParsedTraitBound {
                    trait_path: vec![tname],
                    is_global: false,
                    args: parsed
                        .generics
                        .type_params
                        .iter()
                        .map(|gp| TypeExpr::simple(&gp.name))
                        .collect(),
                    assoc_bindings: Vec::new(),
                    fn_inputs: None,
                    fn_output: None,
                };
                env.bounds_by_param
                    .entry("Self".to_owned())
                    .or_default()
                    .push(self_trait_bound.clone());
                session.lower_bound_into_clauses(
                    crate::tier2::session::BoundScope {
                        crate_id,
                        mod_id: from_mod,
                        inline: inline_path,
                    },
                    &self_wty,
                    &self_trait_bound,
                    &env.type_params,
                    &mut env.world_clauses,
                );
            }
            for sb in &parsed.super_bounds {
                env.bounds_by_param
                    .entry("Self".to_owned())
                    .or_default()
                    .push(sb.clone());
                session.lower_bound_into_clauses(
                    crate::tier2::session::BoundScope {
                        crate_id,
                        mod_id: from_mod,
                        inline: inline_path,
                    },
                    &self_wty,
                    sb,
                    &env.type_params,
                    &mut env.world_clauses,
                );
            }
            add_parsed_generics_to_env(
                &parsed.generics,
                &mut env,
                session,
                crate_id,
                from_mod,
                inline_path,
            );
        }
    }

    // 2. Collect generics & `where` bounds from the `fn` itself!
    let fn_hdr = extract_fn_header_text(tree, src, fn_node);
    collect_assoc_bounds_from_header(&fn_hdr, &mut env);
    let fsig = parse_fn_sig(&fn_hdr);
    add_parsed_generics_to_env(
        &fsig.generics,
        &mut env,
        session,
        crate_id,
        from_mod,
        inline_path,
    );

    // 2b. Record `(param, assoc_type) -> trait_name` and materialize trait associated-type
    //     bounds (`trait Body { type Data: Buf; }` -> `Bs::Data: Buf`) for non-marker bounded
    //     generic params (even when `Bs::Data` only appears on a struct field rather than the
    //     fn/impl header). `resolve_path_cached` is already warm from step 1/2 above.
    for (pname, bounds) in &env.bounds_by_param {
        for b in bounds {
            if b.trait_path.is_empty() {
                continue;
            }
            let tname = b.trait_path.last().map(String::as_str).unwrap_or("");
            if matches!(
                tname,
                "Sized"
                    | "MetaSized"
                    | "PointeeSized"
                    | "Destruct"
                    | "Send"
                    | "Sync"
                    | "Unpin"
                    | "Copy"
                    | "Clone"
                    | "Debug"
                    | "Display"
                    | "Eq"
                    | "PartialEq"
                    | "Ord"
                    | "PartialOrd"
                    | "Hash"
                    | "Default"
                    | "Drop"
            ) {
                continue;
            }
            let segs: Vec<&str> = b.trait_path.iter().map(String::as_str).collect();
            let tdefs = session.resolve_path_cached(
                crate_id,
                from_mod,
                inline_path,
                scope.enclosing_item,
                &segs,
                b.is_global,
            );
            for td in tdefs {
                let (td_scope, assocs) = if let Some(cached) =
                    session.trait_assoc_bounds_cache.get(&td)
                {
                    cached.clone()
                } else {
                    if session.resolver.def_kind(td, session.overlay) != Some(DefKind::Trait) {
                        continue;
                    }
                    let scope_pair = session
                        .resolver
                        .def_info(td, session.overlay)
                        .map(|ti| {
                            session
                                .resolver
                                .origin_scope_for_def(td, ti.owner_mod, session.overlay)
                        })
                        .unwrap_or((td.crate_id, crate::module_tree::MOD_ROOT));
                    let mut items = Vec::new();
                    for child in session.resolver.direct_children_fast(td, session.overlay) {
                        if let Some(ci) = session.resolver.def_info(child, session.overlay)
                            && ci.kind == DefKind::TypeAlias
                            && !ci.name.is_empty()
                        {
                            let assoc_bounds = crate::sig::parse_assoc_type_bounds(&ci.signature);
                            items.push((ci.name, assoc_bounds));
                        }
                    }
                    let entry = (scope_pair, items);
                    session.trait_assoc_bounds_cache.insert(td, entry.clone());
                    entry
                };
                for (assoc_name, assoc_bounds) in assocs {
                    if !assoc_bounds.is_empty() {
                        let assoc_ty =
                            TypeExpr::from_path(vec![pname.clone(), assoc_name.clone()], false);
                        let assoc_wty = session.lower_type_expr(
                            crate_id,
                            from_mod,
                            inline_path,
                            None,
                            &assoc_ty,
                            &env.type_params,
                        );
                        for ab in &assoc_bounds {
                            session.lower_bound_into_clauses(
                                crate::tier2::session::BoundScope {
                                    crate_id: td_scope.0,
                                    mod_id: td_scope.1,
                                    inline: &[],
                                },
                                &assoc_wty,
                                ab,
                                &env.type_params,
                                &mut env.world_clauses,
                            );
                        }
                        env.extra_preds.push((assoc_ty, assoc_bounds));
                    }
                    env.fn_assoc_trait
                        .entry((pname.clone(), assoc_name))
                        .or_insert_with(|| tname.to_owned());
                }
            }
        }
    }

    // 3. Also synthesize `T: Sized` for every type param so `rustc_next_trait_solver` accepts
    //    default-Sized bounds cleanly!
    for (name, &idx) in &env.type_params {
        env.world_clauses.push(WorldClause::Trait {
            trait_ref: WorldTraitRef {
                trait_id: session.sized_trait,
                args: vec![WorldArg::Ty(WorldTy::Param {
                    index: idx,
                    name: name.clone(),
                })],
            },
            polarity: PredicatePolarity::Positive,
        });
    }

    env
}

pub(super) fn add_parsed_generics_to_env(
    generics: &crate::sig::ParsedGenerics,
    env: &mut FnParamEnv,
    session: &mut Tier2Session<'_>,
    crate_id: u16,
    from_mod: u32,
    inline_path: &[String],
) {
    for gp in &generics.type_params {
        env.add_param(&gp.name);
    }
    for gp in &generics.type_params {
        if gp.bounds.is_empty() {
            continue;
        }
        let idx = env.type_params[&gp.name];
        let p_wty = WorldTy::Param {
            index: idx,
            name: gp.name.clone(),
        };
        for b in &gp.bounds {
            env.bounds_by_param
                .entry(gp.name.clone())
                .or_default()
                .push(b.clone());
            session.lower_bound_into_clauses(
                crate::tier2::session::BoundScope {
                    crate_id,
                    mod_id: from_mod,
                    inline: inline_path,
                },
                &p_wty,
                b,
                &env.type_params,
                &mut env.world_clauses,
            );
        }
    }
    for wp in &generics.where_preds {
        if wp.bounded_ty.path.len() == 1 && env.is_type_param(&wp.bounded_ty.path[0]) {
            let pname = wp.bounded_ty.path[0].clone();
            let idx = env.type_params[&pname];
            let p_wty = WorldTy::Param {
                index: idx,
                name: pname.clone(),
            };
            for b in &wp.bounds {
                env.bounds_by_param
                    .entry(pname.clone())
                    .or_default()
                    .push(b.clone());
                session.lower_bound_into_clauses(
                    crate::tier2::session::BoundScope {
                        crate_id,
                        mod_id: from_mod,
                        inline: inline_path,
                    },
                    &p_wty,
                    b,
                    &env.type_params,
                    &mut env.world_clauses,
                );
            }
        } else {
            env.extra_preds
                .push((wp.bounded_ty.clone(), wp.bounds.clone()));
            let b_wty = session.lower_type_expr(
                crate_id,
                from_mod,
                inline_path,
                None,
                &wp.bounded_ty,
                &env.type_params,
            );
            for b in &wp.bounds {
                session.lower_bound_into_clauses(
                    crate::tier2::session::BoundScope {
                        crate_id,
                        mod_id: from_mod,
                        inline: inline_path,
                    },
                    &b_wty,
                    b,
                    &env.type_params,
                    &mut env.world_clauses,
                );
            }
        }
    }
}

pub(super) fn inline_mod_path_for_node(
    tree: &SyntaxTree,
    src: &str,
    start_node: u32,
) -> Vec<String> {
    let mut mods = Vec::new();
    let mut cur = tree.nodes[start_node as usize].parent;
    while cur != u32::MAX && (cur as usize) < tree.nodes.len() {
        if tree.nodes[cur as usize].kind == SyntaxKind::MODULE
            && let Some(name_node) = tree.find_child(cur, SyntaxKind::NAME)
            && let Some(tid) = tree.first_ident_tok(name_node)
        {
            mods.push(tree.tok_text(src, tid).to_owned());
        }
        cur = tree.nodes[cur as usize].parent;
    }
    mods.reverse();
    mods
}

pub(super) fn extract_fn_header_text(tree: &SyntaxTree, src: &str, fn_node: u32) -> String {
    let start = first_non_attr_header_start(tree, fn_node);
    let end = tree
        .find_child(fn_node, SyntaxKind::BLOCK_EXPR)
        .map(|b| tree.nodes[b as usize].byte_start)
        .unwrap_or(tree.nodes[fn_node as usize].byte_end);
    if start == u32::MAX || start >= end {
        return String::new();
    }
    src[(start as usize).min(src.len())..(end as usize).min(src.len())].to_owned()
}

pub(super) fn extract_item_header_text(tree: &SyntaxTree, src: &str, item_node: u32) -> String {
    let start = first_non_attr_header_start(tree, item_node);
    let end = tree
        .find_child(item_node, SyntaxKind::ASSOC_ITEM_LIST)
        .map(|b| tree.nodes[b as usize].byte_start)
        .unwrap_or(tree.nodes[item_node as usize].byte_end);
    if start == u32::MAX || start >= end {
        return String::new();
    }
    src[(start as usize).min(src.len())..(end as usize).min(src.len())].to_owned()
}

/// Skip leading `ATTR` nodes (`#[...]`) and doc/regular comments on an `IMPL`, `TRAIT`, or `FN`
/// node so `parse_full_impl`, `parse_trait_header`, and `parse_fn_sig` always start at the item's
/// actual keyword (`unsafe`/`default`/`pub`/`const`/`async`/`impl`/`trait`/`fn`), never at
/// `OUTER_DOC_COMMENT` (`/// ...`) or `#` attributes.
fn first_non_attr_header_start(tree: &SyntaxTree, item_node: u32) -> u32 {
    for &ch in &tree.nodes[item_node as usize].children {
        match ch {
            crate::syntax_tree::Child::Node(cid) => {
                if matches!(
                    tree.nodes[cid as usize].kind,
                    SyntaxKind::ATTR | SyntaxKind::DOC_COMMENT
                ) {
                    continue;
                }
                let s = tree.nodes[cid as usize].byte_start;
                if s != u32::MAX {
                    return s;
                }
            }
            crate::syntax_tree::Child::Tok(tid) => {
                let tk = tree.tokens[tid as usize].kind;
                if matches!(
                    tk,
                    SyntaxKind::COMMENT
                        | SyntaxKind::OUTER_DOC_COMMENT
                        | SyntaxKind::INNER_DOC_COMMENT
                        | SyntaxKind::WHITESPACE
                ) {
                    continue;
                }
                return tree.tokens[tid as usize].byte_start;
            }
        }
    }
    tree.nodes[item_node as usize].byte_start
}

pub(super) fn extract_tuple_fields_from_sig(sig: &str) -> Vec<TypeExpr> {
    // Works for both `struct Foo<T>(pub T, i32)` and enum variant `MyVariant(T, String)`.
    let (_, fields) = parse_adt_generics_and_tuple_fields(sig);
    if !fields.is_empty() {
        return fields;
    }
    // Fallback for bare variant signatures like `Tuple(User, i32)` (no `struct`/`enum` keyword):
    let synthetic = format!("struct {sig}");
    parse_adt_generics_and_tuple_fields(&synthetic).1
}

/// Lift a normalized `rsym_ty::Ty<'a>` back into a clean arena-free `TypeExpr`.
pub(super) fn lift_solver_ty<'a>(
    cx: ArenaInterner<'a>,
    ty: Ty<'a>,
    param_names: &[String],
) -> Option<TypeExpr> {
    match ty.kind() {
        TyKind::Bool => Some(TypeExpr::simple("bool")),
        TyKind::Char => Some(TypeExpr::simple("char")),
        TyKind::Str => Some(TypeExpr::simple("str")),
        TyKind::Never => Some(TypeExpr::simple("!")),
        TyKind::Int(i) => Some(TypeExpr::simple(int_ty_name(i))),
        TyKind::Uint(u) => Some(TypeExpr::simple(uint_ty_name(u))),
        TyKind::Float(f) => Some(TypeExpr::simple(float_ty_name(f))),
        TyKind::Ref(_, inner, mutbl) => {
            let mut t = lift_solver_ty(cx, inner, param_names)?;
            t.push_outer_wrapper(if mutbl == Mutability::Mut {
                crate::sig::OuterWrapper::MutableRef
            } else {
                crate::sig::OuterWrapper::SharedRef
            });
            Some(t)
        }
        TyKind::RawPtr(inner, mutbl) => {
            let mut t = lift_solver_ty(cx, inner, param_names)?;
            t.push_outer_wrapper(if mutbl == Mutability::Mut {
                crate::sig::OuterWrapper::MutablePtr
            } else {
                crate::sig::OuterWrapper::ConstPtr
            });
            Some(t)
        }
        TyKind::Slice(inner) => {
            let elem = lift_solver_ty(cx, inner, param_names)?;
            Some(TypeExpr::slice(elem, false))
        }
        TyKind::Tuple(tys) => {
            let mut elems = Vec::with_capacity(tys.0.len());
            for &et in tys.0 {
                elems.push(lift_solver_ty(cx, et, param_names)?);
            }
            Some(TypeExpr::tuple(elems))
        }
        TyKind::Param(p) => {
            let name = param_names
                .get(p.index as usize)
                .cloned()
                .unwrap_or_else(|| p.name.0.to_owned());
            Some(TypeExpr::simple(name))
        }
        TyKind::Adt(adt, args) => {
            let rec = cx.world().adt(adt.def_id);
            let mut te = TypeExpr::simple(rec.name.clone());
            for arg in args.0 {
                if let ra_ap_rustc_type_ir::GenericArgKind::Type(at) = arg.kind()
                    && let Some(lifted) = lift_solver_ty(cx, at, param_names)
                {
                    te.args.push(lifted);
                }
            }
            Some(te)
        }
        TyKind::Infer(_) | TyKind::Error(_) | TyKind::Alias(..) | TyKind::Placeholder(_) => None,
        _ => None,
    }
}

/// Lift a normalized `rsym_ty::Ty<'a>` back into an arena-free `WorldTy` preserving exact `DefId`s
/// across multi-hop associated-type projections (e.g. `Outer -> Middle -> Customer` when intermediate
/// `Middle` is not imported in the caller's module!).
pub(super) fn lift_solver_to_world_ty<'a>(ty: Ty<'a>, param_names: &[String]) -> Option<WorldTy> {
    match ty.kind() {
        TyKind::Bool => Some(WorldTy::Bool),
        TyKind::Char => Some(WorldTy::Char),
        TyKind::Str => Some(WorldTy::Str),
        TyKind::Never => Some(WorldTy::Never),
        TyKind::Int(i) => Some(WorldTy::Int(i)),
        TyKind::Uint(u) => Some(WorldTy::Uint(u)),
        TyKind::Float(f) => Some(WorldTy::Float(f)),
        TyKind::Ref(_, inner, mutbl) => Some(WorldTy::Ref(
            WorldRegion::Erased,
            Box::new(lift_solver_to_world_ty(inner, param_names)?),
            mutbl,
        )),
        TyKind::RawPtr(inner, mutbl) => Some(WorldTy::RawPtr(
            Box::new(lift_solver_to_world_ty(inner, param_names)?),
            mutbl,
        )),
        TyKind::Slice(inner) => Some(WorldTy::Slice(Box::new(lift_solver_to_world_ty(
            inner,
            param_names,
        )?))),
        TyKind::Tuple(tys) => {
            let mut elems = Vec::with_capacity(tys.0.len());
            for &et in tys.0 {
                elems.push(lift_solver_to_world_ty(et, param_names)?);
            }
            Some(WorldTy::Tuple(elems))
        }
        TyKind::Param(p) => {
            let name = param_names
                .get(p.index as usize)
                .cloned()
                .unwrap_or_else(|| p.name.0.to_owned());
            Some(WorldTy::Param {
                index: p.index,
                name,
            })
        }
        TyKind::Adt(adt, args) => {
            let mut wargs = Vec::with_capacity(args.0.len());
            for arg in args.0 {
                if let ra_ap_rustc_type_ir::GenericArgKind::Type(at) = arg.kind() {
                    wargs.push(WorldArg::Ty(lift_solver_to_world_ty(at, param_names)?));
                }
            }
            Some(WorldTy::Adt(adt.def_id, wargs))
        }
        _ => None,
    }
}

pub(super) fn pad_args_to_len(args: &mut Vec<WorldArg>, target_len: usize) {
    if args.len() > target_len {
        args.truncate(target_len);
    }
    while args.len() < target_len {
        args.push(WorldArg::Ty(WorldTy::Tuple(Vec::new())));
    }
}

pub(super) fn primitive_world_ty(name: &str) -> Option<WorldTy> {
    Some(match name {
        "bool" => WorldTy::Bool,
        "char" => WorldTy::Char,
        "str" => WorldTy::Str,
        "!" => WorldTy::Never,
        "()" => WorldTy::Tuple(Vec::new()),
        "i8" => WorldTy::Int(IntTy::I8),
        "i16" => WorldTy::Int(IntTy::I16),
        "i32" => WorldTy::Int(IntTy::I32),
        "i64" => WorldTy::Int(IntTy::I64),
        "i128" => WorldTy::Int(IntTy::I128),
        "isize" => WorldTy::Int(IntTy::Isize),
        "u8" => WorldTy::Uint(UintTy::U8),
        "u16" => WorldTy::Uint(UintTy::U16),
        "u32" => WorldTy::Uint(UintTy::U32),
        "u64" => WorldTy::Uint(UintTy::U64),
        "u128" => WorldTy::Uint(UintTy::U128),
        "usize" => WorldTy::Uint(UintTy::Usize),
        "f16" => WorldTy::Float(FloatTy::F16),
        "f32" => WorldTy::Float(FloatTy::F32),
        "f64" => WorldTy::Float(FloatTy::F64),
        "f128" => WorldTy::Float(FloatTy::F128),
        _ => return None,
    })
}

pub(super) fn int_ty_name(i: IntTy) -> &'static str {
    match i {
        IntTy::Isize => "isize",
        IntTy::I8 => "i8",
        IntTy::I16 => "i16",
        IntTy::I32 => "i32",
        IntTy::I64 => "i64",
        IntTy::I128 => "i128",
    }
}

pub(super) fn uint_ty_name(u: UintTy) -> &'static str {
    match u {
        UintTy::Usize => "usize",
        UintTy::U8 => "u8",
        UintTy::U16 => "u16",
        UintTy::U32 => "u32",
        UintTy::U64 => "u64",
        UintTy::U128 => "u128",
    }
}

pub(super) fn float_ty_name(f: FloatTy) -> &'static str {
    match f {
        FloatTy::F16 => "f16",
        FloatTy::F32 => "f32",
        FloatTy::F64 => "f64",
        FloatTy::F128 => "f128",
    }
}

pub(super) fn unref_ty(ty: &TypeExpr) -> TypeExpr {
    let mut out = ty.clone();
    out.is_ref = false;
    out.is_mut_ref = false;
    out.is_raw_ptr = false;
    out.outer_wrapper = crate::sig::OuterWrapper::None;
    out.wrapper_layers = 0;
    out.ref_depth = 0;
    out
}

/// Canonical `self_ty_fp` lookup keys for a type head name.
/// `rsym-index` indexes slice impls (`impl<T> [T]`) under `"[slice]"`, whereas `TypeExpr::slice`
/// uses `"slice"`; checking both keeps 100% compatibility with existing `.ridx` v4 CAS shards.
#[inline]
pub(super) fn self_ty_fps_for_head(head: &str) -> [Option<u64>; 2] {
    if head == "slice" || head == "[slice]" {
        [
            Some(rsym_store::hash64_str("[slice]")),
            Some(rsym_store::hash64_str("slice")),
        ]
    } else if head == "()" || head == "(tuple)" {
        [
            Some(rsym_store::hash64_str("(tuple)")),
            Some(rsym_store::hash64_str("()")),
        ]
    } else if head.is_empty() {
        [None, None]
    } else {
        [Some(rsym_store::hash64_str(head)), None]
    }
}

pub(super) fn collect_type_heads(ty: &TypeExpr, out: &mut Vec<String>) {
    let mut queue = VecDeque::new();
    queue.push_back(ty);
    while let Some(cur) = queue.pop_front() {
        if let Some(h) = cur.head_name()
            && !h.is_empty()
            && h != "(tuple)"
            && h != "_"
            && !out.iter().any(|x| x == h)
        {
            out.push(h.to_owned());
        }
        for a in &cur.args {
            queue.push_back(a);
        }
    }
}

/// Structural type pattern unification: matches `pattern` (containing generic params in `param_set`)
/// against concrete `actual`, populating `subst`.
pub(super) fn unify_type_pattern(
    pattern: &TypeExpr,
    actual: &TypeExpr,
    param_set: &FxHashSet<String>,
    subst: &mut FxHashMap<String, TypeExpr>,
) -> bool {
    // Reject `&T` / `&mut T` patterns when `actual` is not a reference (or `&mut` mismatch)!
    if pattern.is_ref {
        if !actual.is_ref {
            return false;
        }
        if pattern.is_mut_ref && !actual.is_mut_ref {
            return false;
        }
    }

    if pattern.path.len() == 1 && !pattern.is_global && param_set.contains(&pattern.path[0]) {
        let mut bound = actual.clone();
        if pattern.is_ref && bound.is_ref {
            bound.is_ref = false;
            bound.is_mut_ref = false;
        }
        if let Some(prev) = subst.get(&pattern.path[0]).cloned() {
            if contains_wildcard(&prev) && !contains_wildcard(&bound) {
                let refined = fill_wildcards(&prev, &bound);
                subst.insert(pattern.path[0].clone(), refined);
                return true;
            }
            if contains_wildcard(&bound) {
                return true;
            }
            return type_exprs_compatible(&prev, &bound);
        }
        subst.insert(pattern.path[0].clone(), bound);
        return true;
    }

    // Associated type projection on a generic parameter (`DB::Arguments<'q>`, `I::Item`, `P::Target`):
    // unifies with concrete associated types (e.g. `PgArguments`) or matching projections; the
    // impl's trait/where bounds enforce actual trait satisfaction.
    if pattern.path.len() >= 2 && !pattern.is_global && param_set.contains(&pattern.path[0]) {
        return true;
    }

    if actual.path.iter().any(|s| s == "_") && !actual.is_tuple() && !actual.is_slice() {
        return true;
    }

    if pattern.is_tuple() {
        if !actual.is_tuple() || pattern.args.len() != actual.args.len() {
            return false;
        }
        return pattern
            .args
            .iter()
            .zip(actual.args.iter())
            .all(|(p, a)| unify_type_pattern(p, a, param_set, subst));
    }

    if pattern.is_slice() {
        if !actual.is_slice() {
            // Rust deref-to-slice coercions for `&[T]` / `&mut [T]` parameters:
            // `&Vec<A>` / `&mut Vec<A>` -> `&[T]` / `&mut [T]`, and `&Box<[A]>` / `&Arc<[A]>` /
            // `&Rc<[A]>` / `&Cow<'_, [A]>` -> `&[T]` (and `&mut Box<[A]>` -> `&mut [T]`).
            // Reject raw pointers (`*const`/`*mut`) and mixed-mutability nested refs (`&mut &Vec<A>`
            // cannot coerce to `&mut [T]`).
            let ref_layers_ok = |a: &TypeExpr, need_mut: bool| -> bool {
                if a.is_raw_ptr {
                    return false;
                }
                let mut bits = a.effective_wrapper_layers();
                if bits == 0 {
                    return false;
                }
                while bits != 0 {
                    let w = crate::sig::OuterWrapper::from_bits(bits);
                    let ok = if need_mut {
                        matches!(w, crate::sig::OuterWrapper::MutableRef)
                    } else {
                        matches!(
                            w,
                            crate::sig::OuterWrapper::SharedRef
                                | crate::sig::OuterWrapper::MutableRef
                        )
                    };
                    if !ok {
                        return false;
                    }
                    bits >>= 3;
                }
                true
            };
            if !pattern.is_array
                && pattern.is_ref
                && ref_layers_ok(actual, pattern.is_mut_ref)
                && let Some(p_elem) = pattern.args.first()
            {
                let deref_elem: Option<&TypeExpr> = match actual.head_name() {
                    Some("Vec") => actual.args.first(),
                    Some("Box") => actual
                        .args
                        .first()
                        .filter(|a| a.is_slice())
                        .and_then(|a| a.args.first()),
                    Some("Arc" | "Rc" | "Cow") if !pattern.is_mut_ref => actual
                        .args
                        .first()
                        .filter(|a| a.is_slice())
                        .and_then(|a| a.args.first()),
                    _ => None,
                };
                if let Some(a_elem) = deref_elem {
                    return unify_type_pattern(p_elem, a_elem, param_set, subst);
                }
            }
            return false;
        }
        // Allow Rust array-to-slice unsizing coercion (`&[T]` matches `&[T; N]`),
        // while keeping fixed-size `[T; N]` patterns strict against unsized `[T]`.
        if pattern.is_array && !actual.is_array {
            return false;
        }
        if !pattern.is_array && actual.is_array && !pattern.is_ref {
            return false;
        }
        if pattern.is_array
            && let (Some(pl), Some(al)) = (pattern.array_len, actual.array_len)
            && pl != al
        {
            return false;
        }
        if let (Some(p), Some(a)) = (pattern.args.first(), actual.args.first()) {
            return unify_type_pattern(p, a, param_set, subst);
        }
        return true;
    }

    if pattern.head_name() != actual.head_name() {
        return false;
    }

    for (p, a) in pattern.args.iter().zip(actual.args.iter()) {
        if !unify_type_pattern(p, a, param_set, subst) {
            return false;
        }
    }
    true
}

pub(super) fn type_exprs_compatible(a: &TypeExpr, b: &TypeExpr) -> bool {
    if a.head_name() == Some("_") || b.head_name() == Some("_") {
        return true;
    }
    if a.head_name() != b.head_name() || a.is_ref != b.is_ref {
        return false;
    }
    if a.args.is_empty() || b.args.is_empty() {
        return true;
    }
    a.args.len() == b.args.len()
        && a.args
            .iter()
            .zip(b.args.iter())
            .all(|(x, y)| type_exprs_compatible(x, y))
}

pub(super) fn builtin_deref_step(ty: &TypeExpr) -> Option<TypeExpr> {
    let head = ty.head_name()?;
    match head {
        "Box" | "Arc" | "Rc" | "Pin" | "Ref" | "RefMut" | "Cow" | "ManuallyDrop" | "NonNull"
        | "SyncWrapper" => ty.args.first().cloned(),
        // `std::sync::*Guard<T>` has 1 type arg (`T`), while `lock_api::*Guard<R, T>` (`parking_lot`)
        // has 2 type args (`RawMutex/RawRwLock`, `T`) — `.last()` selects `T` for both!
        "MutexGuard" | "RwLockReadGuard" | "RwLockWriteGuard" => ty.args.last().cloned(),
        "Vec" => ty.args.first().cloned().map(|e| TypeExpr::slice(e, false)),
        "String" => Some(TypeExpr::simple("str")),
        "PathBuf" => Some(TypeExpr::from_path(
            vec!["std".to_owned(), "path".to_owned(), "Path".to_owned()],
            false,
        )),
        "OsString" => Some(TypeExpr::from_path(
            vec!["std".to_owned(), "ffi".to_owned(), "OsStr".to_owned()],
            false,
        )),
        "CString" => Some(TypeExpr::from_path(
            vec!["core".to_owned(), "ffi".to_owned(), "CStr".to_owned()],
            false,
        )),
        _ => None,
    }
}

pub(super) fn container_iter_item(ty: &TypeExpr, as_ref: bool, as_mut: bool) -> Option<TypeExpr> {
    let apply_ref = |mut t: TypeExpr| -> TypeExpr {
        if as_ref {
            t.push_outer_wrapper(if as_mut {
                crate::sig::OuterWrapper::MutableRef
            } else {
                crate::sig::OuterWrapper::SharedRef
            });
        }
        t
    };
    if ty.is_slice() {
        return ty.args.first().cloned().map(apply_ref);
    }
    match ty.head_name()? {
        "Vec" | "VecDeque" | "LinkedList" | "BinaryHeap" | "HashSet" | "BTreeSet" | "FxHashSet"
        | "IndexSet" | "Option" | "Result" | "SmallVec" => ty.args.first().cloned().map(apply_ref),
        "HashMap" | "BTreeMap" | "FxHashMap" | "IndexMap" => {
            let k = ty.args.first()?.clone();
            let v = ty.args.get(1)?.clone();
            let mut kr = k;
            let mut vr = v;
            if as_ref {
                kr.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                vr.push_outer_wrapper(if as_mut {
                    crate::sig::OuterWrapper::MutableRef
                } else {
                    crate::sig::OuterWrapper::SharedRef
                });
            }
            Some(TypeExpr::tuple(vec![kr, vr]))
        }
        "Range" | "RangeInclusive" | "RangeFrom" => ty.args.first().cloned(),
        _ => None,
    }
}

pub(super) fn builtin_to_owned_type(ty: &TypeExpr) -> Option<TypeExpr> {
    let unref = unref_ty(ty);
    if unref.is_slice() && !unref.is_array {
        let elem = unref.args.first()?.clone();
        let mut v = TypeExpr::simple("Vec");
        v.args = vec![elem];
        return Some(v);
    }
    match unref.head_name()? {
        "str" => Some(TypeExpr::simple("String")),
        "Path" => Some(TypeExpr::simple("PathBuf")),
        "OsStr" => Some(TypeExpr::simple("OsString")),
        "CStr" => Some(TypeExpr::simple("CString")),
        _ => None,
    }
}

pub(super) fn builtin_iter_adapter_item(ty: &TypeExpr) -> Option<TypeExpr> {
    let ref_str = || {
        let mut s = TypeExpr::simple("str");
        s.is_ref = true;
        s
    };
    match ty.head_name()? {
        "IntoIter" | "IntoKeys" | "Drain" | "Range" | "RangeInclusive" | "RangeFrom" | "Repeat"
        | "Once" | "Empty" => ty.args.first().cloned(),
        "Take" | "Skip" | "Rev" | "Peekable" | "Fuse" | "Cycle" | "StepBy" | "Inspect" => {
            ty.args.first().and_then(|inner| {
                inner
                    .assoc_bindings
                    .iter()
                    .find(|(k, _)| k == "Item")
                    .map(|(_, v)| v.clone())
                    .or_else(|| builtin_iter_adapter_item(inner))
            })
        }
        "Cloned" | "Copied" => ty.args.first().and_then(|inner| {
            inner
                .assoc_bindings
                .iter()
                .find(|(k, _)| k == "Item")
                .map(|(_, v)| v.peel_one_wrapper())
                .or_else(|| builtin_iter_adapter_item(inner).map(|v| v.peel_one_wrapper()))
        }),
        "Enumerate" => ty.args.first().and_then(|inner| {
            let item = inner
                .assoc_bindings
                .iter()
                .find(|(k, _)| k == "Item")
                .map(|(_, v)| v.clone())
                .or_else(|| builtin_iter_adapter_item(inner))?;
            Some(TypeExpr::tuple(vec![TypeExpr::simple("usize"), item]))
        }),
        "MergeBy" => ty.args.first().and_then(|inner| {
            inner
                .assoc_bindings
                .iter()
                .find(|(k, _)| k == "Item")
                .map(|(_, v)| v.clone())
                .or_else(|| builtin_iter_adapter_item(inner))
        }),
        "IntoValues" => ty.args.get(1).or_else(|| ty.args.first()).cloned(),
        "Keys" => ty.args.first().cloned().map(|mut k| {
            k.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
            k
        }),
        "Iter" => {
            if ty.args.len() == 2 && !matches!(ty.args[1].head_name(), Some("Global" | "A")) {
                let mut k = ty.args[0].clone();
                let mut v = ty.args[1].clone();
                k.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                v.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                Some(TypeExpr::tuple(vec![k, v]))
            } else {
                ty.args.first().cloned().map(|mut k| {
                    k.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                    k
                })
            }
        }
        "IterMut" => {
            if ty.args.len() == 2 && !matches!(ty.args[1].head_name(), Some("Global" | "A")) {
                let mut k = ty.args[0].clone();
                let mut v = ty.args[1].clone();
                k.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                v.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                Some(TypeExpr::tuple(vec![k, v]))
            } else {
                ty.args.first().cloned().map(|mut k| {
                    k.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                    k
                })
            }
        }
        "Values" => ty
            .args
            .get(1)
            .or_else(|| ty.args.first())
            .cloned()
            .map(|mut v| {
                v.push_outer_wrapper(crate::sig::OuterWrapper::SharedRef);
                v
            }),
        "ValuesMut" => ty
            .args
            .get(1)
            .or_else(|| ty.args.first())
            .cloned()
            .map(|mut v| {
                v.push_outer_wrapper(crate::sig::OuterWrapper::MutableRef);
                v
            }),
        "Bytes" => Some(TypeExpr::simple("u8")),
        "Chars" => Some(TypeExpr::simple("char")),
        "CharIndices" => Some(TypeExpr::tuple(vec![
            TypeExpr::simple("usize"),
            TypeExpr::simple("char"),
        ])),
        "Lines"
        | "SplitWhitespace"
        | "SplitAsciiWhitespace"
        | "SplitTerminator"
        | "RSplitTerminator"
        | "SplitInclusive"
        | "Matches"
        | "RMatches" => Some(ref_str()),
        "MatchIndices" | "RMatchIndices" => {
            Some(TypeExpr::tuple(vec![TypeExpr::simple("usize"), ref_str()]))
        }
        "Chunks" | "ChunksExact" | "RChunks" | "RChunksExact" | "Windows" => {
            ty.args.first().cloned().map(|e| TypeExpr::slice(e, true))
        }
        "ChunksMut" | "ChunksExactMut" | "RChunksMut" | "RChunksExactMut" => {
            ty.args.first().cloned().map(|e| {
                let mut s = TypeExpr::slice(e, true);
                s.is_mut_ref = true;
                s
            })
        }
        _ => None,
    }
}

pub(super) fn wrap_impl_future(output: TypeExpr) -> TypeExpr {
    TypeExpr {
        path: vec!["Future".to_owned()],
        is_global: false,
        args: Vec::new(),
        is_ref: false,
        is_mut_ref: false,
        is_raw_ptr: false,
        outer_wrapper: crate::sig::OuterWrapper::None,
        wrapper_layers: 0,
        ref_depth: 0,
        is_array: false,
        array_len: None,
        is_impl_trait: true,
        is_dyn_trait: false,
        assoc_bindings: vec![("Output".to_owned(), output)],
        origin: None,
    }
}

pub(super) fn wrap_impl_iterator(item: TypeExpr) -> TypeExpr {
    TypeExpr {
        path: vec!["Iterator".to_owned()],
        is_global: false,
        args: Vec::new(),
        is_ref: false,
        is_mut_ref: false,
        is_raw_ptr: false,
        outer_wrapper: crate::sig::OuterWrapper::None,
        wrapper_layers: 0,
        ref_depth: 0,
        is_array: false,
        array_len: None,
        is_impl_trait: true,
        is_dyn_trait: false,
        assoc_bindings: vec![("Item".to_owned(), item)],
        origin: None,
    }
}

pub(super) fn extract_future_output_binding(ty: &TypeExpr) -> Option<TypeExpr> {
    if matches!(ty.head_name(), Some("Future" | "IntoFuture")) {
        ty.assoc_bindings
            .iter()
            .find(|(k, _)| k == "Output")
            .map(|(_, v)| v.clone())
    } else {
        None
    }
}

pub(super) fn contains_wildcard(ty: &TypeExpr) -> bool {
    if ty.path.iter().any(|s| s == "_") {
        return true;
    }
    ty.args.iter().any(contains_wildcard)
}

pub(super) fn fill_wildcards(pattern: &TypeExpr, inferred: &TypeExpr) -> TypeExpr {
    if pattern.path.iter().any(|s| s == "_") {
        return inferred.clone();
    }
    let mut out = pattern.clone();
    for (i, a) in out.args.iter_mut().enumerate() {
        if contains_wildcard(a)
            && let Some(inf_a) = inferred.args.get(i)
        {
            *a = fill_wildcards(a, inf_a);
        }
    }
    out
}

pub(super) fn instantiate_collect_target(target: &TypeExpr, item_ty: &TypeExpr) -> TypeExpr {
    if target.is_tuple() && target.args.len() == 2 && item_ty.is_tuple() && item_ty.args.len() == 2
    {
        return TypeExpr::tuple(vec![
            instantiate_collect_target(&target.args[0], &item_ty.args[0]),
            instantiate_collect_target(&target.args[1], &item_ty.args[1]),
        ]);
    }
    let head = target.head_name().unwrap_or("");
    match head {
        "Vec" | "HashSet" | "BTreeSet" | "FxHashSet" | "VecDeque" | "LinkedList" | "BinaryHeap"
        | "IndexSet" => {
            let mut out = target.clone();
            if out.args.is_empty() || contains_wildcard(&out.args[0]) {
                out.args = vec![item_ty.clone()];
            }
            out
        }
        "Box" | "Arc" | "Rc" | "Cow" => {
            let mut out = target.clone();
            let needs_slice_elem = out.args.is_empty()
                || out.args[0].head_name() == Some("_")
                || (out.args[0].is_slice() && contains_wildcard(&out.args[0]));
            if needs_slice_elem && item_ty.head_name() != Some("_") {
                out.args = vec![TypeExpr::slice(item_ty.clone(), false)];
            }
            out
        }
        "HashMap" | "BTreeMap" | "FxHashMap" | "IndexMap" => {
            let mut out = target.clone();
            if item_ty.is_tuple() && item_ty.args.len() >= 2 {
                let k = out
                    .args
                    .first()
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .unwrap_or_else(|| item_ty.args[0].clone());
                let v = out
                    .args
                    .get(1)
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .unwrap_or_else(|| item_ty.args[1].clone());
                out.args = vec![k, v];
            }
            out
        }
        "Result" => {
            let mut out = target.clone();
            if item_ty.head_name() == Some("Result") && !item_ty.args.is_empty() {
                let ok_item = &item_ty.args[0];
                let err_item = item_ty
                    .args
                    .get(1)
                    .cloned()
                    .unwrap_or_else(|| TypeExpr::simple("_"));
                let ok_target = out
                    .args
                    .first()
                    .map(|t| instantiate_collect_target(t, ok_item))
                    .unwrap_or_else(|| ok_item.clone());
                let err_target = out
                    .args
                    .get(1)
                    .filter(|a| !contains_wildcard(a))
                    .cloned()
                    .unwrap_or(err_item);
                out.args = vec![ok_target, err_target];
            }
            out
        }
        "Option" => {
            let mut out = target.clone();
            if item_ty.head_name() == Some("Option") && !item_ty.args.is_empty() {
                let some_item = &item_ty.args[0];
                let some_target = out
                    .args
                    .first()
                    .map(|t| instantiate_collect_target(t, some_item))
                    .unwrap_or_else(|| some_item.clone());
                out.args = vec![some_target];
            }
            out
        }
        "String" => TypeExpr::simple("String"),
        _ => target.clone(),
    }
}

pub(super) fn type_mentions_param(ty: &TypeExpr, params: &FxHashMap<String, u32>) -> bool {
    if params.is_empty() {
        return false;
    }
    if ty.path.len() == 1 && !ty.is_global && params.contains_key(&ty.path[0]) {
        return true;
    }
    ty.args.iter().any(|a| type_mentions_param(a, params))
        || ty
            .assoc_bindings
            .iter()
            .any(|(_, v)| type_mentions_param(v, params))
}

/// True iff `head` is a standard `core::iter` adapter struct that rust-analyzer shortens to
/// `impl Iterator<Item = ...>` in top-level inlay/chaining hints.
pub(super) fn is_std_iter_adapter_head(head: &str) -> bool {
    matches!(
        head,
        "Repeat"
            | "Once"
            | "Empty"
            | "Take"
            | "Skip"
            | "Rev"
            | "Peekable"
            | "Fuse"
            | "Cycle"
            | "StepBy"
            | "Cloned"
            | "Copied"
            | "Inspect"
            | "Enumerate"
            | "Map"
            | "Filter"
            | "FilterMap"
            | "FlatMap"
            | "Flatten"
            | "Zip"
            | "Chain"
            | "Scan"
            | "TakeWhile"
            | "SkipWhile"
            | "MapWhile"
    )
}

/// Extract const generic parameter names (`const N: usize` -> `"N"`) declared in an `impl`,
/// `struct`, `enum`, `trait`, or `fn` header so const-generic impls & turbofish align with
/// `sig.rs`'s type-parameter list.
pub(super) fn extract_const_generic_param_names(sig: &str) -> Vec<String> {
    let mut out = Vec::new();
    if !sig.contains("const ") {
        return out;
    }
    let Some(open) = sig.find('<') else {
        return out;
    };
    let bytes = sig.as_bytes();
    let mut depth = 0i32;
    let mut close = None;
    for (i, &b) in bytes.iter().enumerate().skip(open) {
        match b {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end) = close else {
        return out;
    };
    for part in split_top_level_delim(&sig[open + 1..end], b',') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("const ") {
            let name = rest
                .trim_start()
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            if !name.is_empty() && !out.iter().any(|x| x == name) {
                out.push(name.to_owned());
            }
        }
    }
    out
}

/// Parse inline associated-type bounds (`G: T<Assoc: T2 + 'static>`, `it: impl T<Assoc: T2>`,
/// `G: T<Assoc = ()>`) and `where` associated-type predicates (`where <G as T>::Assoc: T2`,
/// `where L::Item: ToString`, `where T::Assoc: Baz<<T::Assoc as Bar>::Target> + Bar`) directly
/// from an item header string into `env`.
pub(super) fn collect_assoc_bounds_from_header(hdr: &str, env: &mut FnParamEnv) {
    if hdr.is_empty() {
        return;
    }
    // 1. Scan generic parameter list `<...>` (for `G: T<Assoc: T2 + 'static>` and `G: T<Assoc = ()>`).
    if let Some(open) = find_header_generics_angle(hdr)
        && let Some(close) = find_matching_angle(hdr, open)
    {
        for part in split_top_level_delim(&hdr[open + 1..close], b',') {
            let p = part.trim();
            if p.is_empty() || p.starts_with('\'') || p.starts_with("const ") {
                continue;
            }
            if let Some((lhs, rhs)) = split_first_single_colon(p) {
                let owner = lhs.trim();
                if is_simple_ident_str(owner) {
                    extract_inline_assoc_bounds(owner, rhs.trim(), env);
                }
            }
        }
    }

    // 2. Scan function parameter list `(...)` (for `it: impl T<Assoc: T2>`).
    if let Some(open_p) = find_fn_param_list_paren(hdr)
        && let Some(close_p) = find_matching_byte(hdr, open_p, b'(', b')')
    {
        for part in split_top_level_delim(&hdr[open_p + 1..close_p], b',') {
            let p = part.trim();
            if let Some((lhs, rhs)) = split_first_single_colon(p) {
                let rhs_t = rhs.trim();
                if rhs_t.contains("impl ") && rhs_t.contains('<') {
                    let owner = lhs.trim().trim_start_matches("mut ").trim();
                    let key_owner = if is_simple_ident_str(owner) {
                        owner
                    } else {
                        ""
                    };
                    extract_inline_assoc_bounds(key_owner, rhs_t, env);
                    extract_inline_assoc_bounds("", rhs_t, env);
                }
            }
        }
    }

    // 3. Scan `where` clause predicates (`<G as T>::Assoc: T2`, `L::Item: ToString`,
    //    `T::Assoc: Baz<<T::Assoc as Bar>::Target> + Bar`).
    if let Some(where_pos) = find_top_level_where_kw(hdr) {
        let clause = hdr[where_pos + 5..].trim();
        for pred in split_top_level_delim(clause, b',') {
            let p = pred.trim();
            if p.is_empty() {
                continue;
            }
            let Some((lhs_raw, rhs_raw)) = split_first_single_colon(p) else {
                continue;
            };
            let lhs = lhs_raw.trim();
            let rhs = collapse_ws(rhs_raw.trim());
            if rhs.is_empty() {
                continue;
            }
            if let Some(rest) = lhs.strip_prefix('<')
                && let Some(close_a) = find_matching_angle(lhs, 0)
                && let Some(assoc) = lhs[close_a + 1..].trim().strip_prefix("::")
            {
                let inside = rest[..close_a - 1].trim();
                let assoc_name = assoc.trim();
                if let Some((owner_raw, trait_raw)) = inside.split_once(" as ") {
                    let owner = owner_raw.trim();
                    let tname = trait_raw
                        .trim()
                        .split('<')
                        .next()
                        .unwrap_or("")
                        .rsplit("::")
                        .next()
                        .unwrap_or("")
                        .trim();
                    if is_simple_ident_str(owner) && is_simple_ident_str(assoc_name) {
                        env.assoc_bounds
                            .insert((owner.to_owned(), assoc_name.to_owned()), rhs.clone());
                        if !tname.is_empty() {
                            env.fn_assoc_trait
                                .entry((owner.to_owned(), assoc_name.to_owned()))
                                .or_insert_with(|| tname.to_owned());
                        }
                    }
                }
            } else if let Some((owner_raw, assoc_raw)) = lhs.split_once("::") {
                let owner = owner_raw.trim();
                let assoc_name = assoc_raw.trim();
                if is_simple_ident_str(owner) && is_simple_ident_str(assoc_name) {
                    env.assoc_bounds
                        .insert((owner.to_owned(), assoc_name.to_owned()), rhs);
                }
            }
        }
    }
}

fn extract_inline_assoc_bounds(owner: &str, bounds_str: &str, env: &mut FnParamEnv) {
    let bytes = bounds_str.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(close) = find_matching_angle(bounds_str, i)
        {
            let inner = &bounds_str[i + 1..close];
            for item in split_top_level_delim(inner, b',') {
                let it = item.trim();
                if let Some((a_lhs, a_rhs)) = split_first_single_colon(it) {
                    let aname = a_lhs.trim();
                    let abounds = collapse_ws(a_rhs.trim());
                    if is_simple_ident_str(aname) && !abounds.is_empty() {
                        env.assoc_bounds
                            .insert((owner.to_owned(), aname.to_owned()), abounds.clone());
                        env.assoc_bounds
                            .entry((String::new(), aname.to_owned()))
                            .or_insert(abounds);
                    }
                } else if let Some((a_lhs, a_rhs)) = split_first_top_eq(it) {
                    let aname = a_lhs.trim();
                    if is_simple_ident_str(aname)
                        && let Some(ty) = crate::sig::parse_type_expr(a_rhs.trim())
                    {
                        env.assoc_eq_types
                            .insert((owner.to_owned(), aname.to_owned()), ty.clone());
                        env.assoc_eq_types
                            .entry((String::new(), aname.to_owned()))
                            .or_insert(ty);
                    }
                }
            }
            i = close + 1;
        } else {
            i += 1;
        }
    }
}

/// Format raw Rust type syntax cleanly for Hover & Inlay Hints display, preserving:
/// - `*const` / `*mut` raw pointers
/// - `extern "C" fn(...)` ABI function pointers
/// - multi-bound `impl`/`dyn` trait objects with canonical `Sized`/`?Sized` normalization,
///   parenthesization under `&`/`&mut`/`*const`/`*mut`, and `+ 'static` object lifetime defaults
/// - anonymous const-arg braces (`Tr<{ 0 }>` -> `Tr<0>`) and `Target=u8` -> `Target = u8`.
pub(super) fn format_raw_type_syntax_for_display(raw: &str, has_sized_in_world: bool) -> String {
    format_raw_type_inner(raw.trim(), false, false, false, has_sized_in_world)
}

fn format_raw_type_inner(
    raw: &str,
    in_container_arg: bool,
    in_fn_param: bool,
    under_ptr_or_ref: bool,
    has_sized_in_world: bool,
) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    // Strip redundant outer parens unless it's a tuple (multiple top-level commas) or `()`.
    if s.starts_with('(')
        && s.ends_with(')')
        && find_matching_byte(s, 0, b'(', b')') == Some(s.len() - 1)
        && s != "()"
        && split_top_level_delim(&s[1..s.len() - 1], b',').len() == 1
    {
        return format_raw_type_inner(
            &s[1..s.len() - 1],
            in_container_arg,
            in_fn_param,
            under_ptr_or_ref,
            has_sized_in_world,
        );
    }

    // Raw pointer prefixes: `*const T` / `*mut T`
    if let Some(rest) = s.strip_prefix("*const ") {
        let inner = format_raw_type_inner(
            rest.trim(),
            in_container_arg,
            in_fn_param,
            true,
            has_sized_in_world,
        );
        return format!("*const {inner}");
    }
    if let Some(rest) = s.strip_prefix("*mut ") {
        let inner = format_raw_type_inner(
            rest.trim(),
            in_container_arg,
            in_fn_param,
            true,
            has_sized_in_world,
        );
        return format!("*mut {inner}");
    }

    // Reference prefix: `&'a mut T` / `&'static T` / `&mut T` / `&T`
    if let Some(rest) = s.strip_prefix('&') {
        let mut r = rest.trim_start();
        let mut had_explicit_lt = false;
        if r.starts_with('\'') {
            had_explicit_lt = true;
            let lt_end = r[1..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map(|p| p + 1)
                .unwrap_or(r.len());
            r = r[lt_end..].trim_start();
        }
        let is_mut = if let Some(after_mut) = r.strip_prefix("mut ") {
            r = after_mut.trim_start();
            true
        } else {
            false
        };
        // Strip HRTB `for<'a>` right after `&'static ` (RA elides HRTB on top-level `&'static for<'a> dyn Fn(...)`)
        let had_hrtb = if let Some(_after_for) = r.strip_prefix("for<")
            && let Some(close) = find_matching_angle(r, 3)
        {
            r = r[close + 1..].trim_start();
            true
        } else {
            false
        };
        // Add `+ 'static` default object lifetime for `dyn` inside container args (`Box<&(dyn Display + Sync)>`)
        // OR inside Fn parameter refs (`for<'a> dyn Fn(&'a dyn Fn(...), ...)`), NEVER on bare top-level `&'static dyn Fn(...)`!
        let child_in_container = in_container_arg || (in_fn_param && had_explicit_lt && !had_hrtb);
        let inner =
            format_raw_type_inner(r, child_in_container, in_fn_param, true, has_sized_in_world);
        return if is_mut {
            format!("&mut {inner}")
        } else {
            format!("&{inner}")
        };
    }

    // `extern "ABI" fn(...)`
    if s.starts_with("extern ") || s.starts_with("unsafe extern ") || s.starts_with("unsafe fn") {
        return collapse_ws(s);
    }

    // `impl ...` or `dyn ...`
    if let Some(after) = s.strip_prefix("impl ") {
        return format_trait_bounds_expr(
            "impl",
            after,
            in_container_arg,
            under_ptr_or_ref,
            has_sized_in_world,
        );
    }
    if let Some(after) = s.strip_prefix("dyn ") {
        return format_trait_bounds_expr(
            "dyn",
            after,
            in_container_arg,
            under_ptr_or_ref,
            has_sized_in_world,
        );
    }

    // Container / generic path `Vec<Box<...>>`
    if let Some(open) = find_first_top_angle(s)
        && let Some(close) = find_matching_angle(s, open)
    {
        let head = collapse_ws(s[..open].trim());
        let args_str = &s[open + 1..close];
        let tail = s[close + 1..].trim();
        let formatted_args: Vec<String> = split_top_level_delim(args_str, b',')
            .into_iter()
            .filter_map(|a| {
                let at = a.trim();
                if at.is_empty() {
                    return None;
                }
                if let Some((al, ar)) = split_first_top_eq(at) {
                    let ar_fmt =
                        format_raw_type_inner(ar.trim(), true, false, false, has_sized_in_world);
                    Some(format!("{} = {ar_fmt}", al.trim()))
                } else {
                    // Simplify anonymous const-arg braces `{ 0 }` -> `0`
                    let clean_at = strip_anon_const_braces(at);
                    Some(format_raw_type_inner(
                        clean_at,
                        true,
                        false,
                        false,
                        has_sized_in_world,
                    ))
                }
            })
            .collect();
        return if tail.is_empty() {
            format!("{head}<{}>", formatted_args.join(", "))
        } else {
            format!("{head}<{}>{tail}", formatted_args.join(", "))
        };
    }

    collapse_ws(s)
}

fn format_trait_bounds_expr(
    kw: &str,
    rest: &str,
    in_container_arg: bool,
    under_ptr_or_ref: bool,
    has_sized_in_world: bool,
) -> String {
    let raw_parts = split_top_level_delim(rest, b'+');
    let mut has_sized = false;
    let mut has_q_sized = false;
    let mut has_lifetime = false;
    let mut traits: Vec<String> = Vec::new();
    let mut lifetimes: Vec<String> = Vec::new();

    for part in raw_parts {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if p == "Sized" {
            has_sized = true;
            continue;
        }
        if p == "?Sized" {
            has_q_sized = true;
            continue;
        }
        if p.starts_with('\'') {
            has_lifetime = true;
            lifetimes.push(p.to_owned());
            continue;
        }
        traits.push(format_single_trait_bound(p, has_sized_in_world));
    }

    // For `impl Trait`: explicit `Sized` cancels `?Sized`; absent `Sized` in a no-core crate
    // implies `?Sized` (RA displays `impl T + ?Sized`).
    let mut out_parts: Vec<String> = traits;
    if kw == "impl" {
        if has_sized {
            // Drop both `Sized` and `?Sized`
        } else if has_q_sized || (!has_sized_in_world && !under_ptr_or_ref) {
            out_parts.push("?Sized".to_owned());
        }
        out_parts.extend(lifetimes);
    } else {
        // `dyn`: preserve explicit lifetimes; add `+ 'static` default object lifetime when inside a
        // container arg / nested `&dyn Fn(...)` with multiple bounds or nested dyn.
        out_parts.extend(lifetimes);
        if !has_lifetime && in_container_arg {
            out_parts.push("'static".to_owned());
        }
    }

    let joined = out_parts.join(" + ");
    if under_ptr_or_ref && out_parts.len() >= 2 {
        format!("({kw} {joined})")
    } else {
        format!("{kw} {joined}")
    }
}

fn format_single_trait_bound(bound: &str, has_sized_in_world: bool) -> String {
    let s = bound.trim();
    // Handle `Fn(args) -> ret` / `FnMut(...)` / `FnOnce(...)`
    if let Some(open_p) = find_first_top_byte(s, b'(')
        && let Some(close_p) = find_matching_byte(s, open_p, b'(', b')')
    {
        let head = s[..open_p].trim();
        let params_raw = &s[open_p + 1..close_p];
        let params: Vec<String> = split_top_level_delim(params_raw, b',')
            .into_iter()
            .filter_map(|p| {
                let pt = p.trim();
                if pt.is_empty() {
                    None
                } else {
                    Some(format_raw_type_inner(
                        pt,
                        false,
                        true,
                        false,
                        has_sized_in_world,
                    ))
                }
            })
            .collect();
        let after = s[close_p + 1..].trim();
        if let Some(ret_raw) = after.strip_prefix("->") {
            let ret =
                format_raw_type_inner(ret_raw.trim(), false, false, false, has_sized_in_world);
            if ret != "()" && !ret.is_empty() {
                return format!("{head}({}) -> {ret}", params.join(", "));
            }
        }
        return format!("{head}({})", params.join(", "));
    }
    // Handle generic trait bound `Deref<Target=u8>` or `Tr<{ 0 }>`
    if let Some(open) = find_first_top_angle(s)
        && let Some(close) = find_matching_angle(s, open)
    {
        let head = s[..open].trim();
        let args: Vec<String> = split_top_level_delim(&s[open + 1..close], b',')
            .into_iter()
            .filter_map(|a| {
                let at = a.trim();
                if at.is_empty() {
                    return None;
                }
                if let Some((al, ar)) = split_first_top_eq(at) {
                    let ar_fmt =
                        format_raw_type_inner(ar.trim(), false, false, false, has_sized_in_world);
                    Some(format!("{} = {ar_fmt}", al.trim()))
                } else {
                    let clean_at = strip_anon_const_braces(at);
                    Some(format_raw_type_inner(
                        clean_at,
                        false,
                        false,
                        false,
                        has_sized_in_world,
                    ))
                }
            })
            .collect();
        return format!("{head}<{}>", args.join(", "));
    }
    collapse_ws(s)
}

fn strip_anon_const_braces(s: &str) -> &str {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
        let it = inner.trim();
        if !it.is_empty() && !it.contains(';') {
            return it;
        }
    }
    t
}

fn is_simple_ident_str(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
            }
            prev_ws = true;
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn split_top_level_delim(s: &str, sep: u8) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        sep,
        crate::text_scan::TopLevelScanOpts {
            track_angles: true,
            skip_arrows: true,
            ..Default::default()
        },
    )
}

fn split_first_single_colon(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => brace += 1,
            b'}' => brace = (brace - 1).max(0),
            b':' if angle == 0 && paren == 0 && brack == 0 && brace == 0 => {
                if bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                    continue;
                }
                return Some((&s[..i], &s[i + 1..]));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_first_top_eq(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => brace += 1,
            b'}' => brace = (brace - 1).max(0),
            b'=' if angle == 0 && paren == 0 && brack == 0 && brace == 0 => {
                return Some((&s[..i], &s[i + 1..]));
            }
            _ => {}
        }
    }
    None
}

fn find_first_top_angle(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => brace += 1,
            b'}' => brace = (brace - 1).max(0),
            b'<' if paren == 0 && brack == 0 && brace == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn find_first_top_byte(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => brace += 1,
            b'}' => brace = (brace - 1).max(0),
            x if x == needle && angle == 0 && brack == 0 && brace == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn find_matching_angle(s: &str, open: usize) -> Option<usize> {
    crate::text_scan::find_matching_delim_byte(
        s.as_bytes(),
        open,
        b'<',
        b'>',
        true,
        false,
        usize::MAX,
    )
}

fn find_matching_byte(s: &str, open: usize, open_b: u8, close_b: u8) -> Option<usize> {
    crate::text_scan::find_matching_delim_byte(
        s.as_bytes(),
        open,
        open_b,
        close_b,
        false,
        false,
        usize::MAX,
    )
}

fn find_header_generics_angle(hdr: &str) -> Option<usize> {
    // Only return `<` that appears BEFORE any `(` or `where`.
    let bytes = hdr.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            return None;
        }
        if b == b'<' {
            return Some(i);
        }
    }
    None
}

fn find_fn_param_list_paren(hdr: &str) -> Option<usize> {
    let bytes = hdr.as_bytes();
    let mut angle = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' if angle == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_top_level_where_kw(hdr: &str) -> Option<usize> {
    let bytes = hdr.as_bytes();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut i = 0usize;
    while i + 5 <= bytes.len() {
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'w' if angle == 0 && paren == 0 && &bytes[i..i + 5] == b"where" => {
                let prev_ok =
                    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let next_ok = i + 5 == bytes.len()
                    || !(bytes[i + 5].is_ascii_alphanumeric() || bytes[i + 5] == b'_');
                if prev_ok && next_ok {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}
