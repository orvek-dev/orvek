//! Zero-Salsa, ephemeral Bump-Arena bridge to `ra-ap-rustc_next_trait_solver`.
//!
//! All interned `Ty<'a>`, `Predicate<'a>`, `GenericArgs<'a>`, `InferCtxt<'a>`, and
//! solver caches live strictly inside a per-query `QueryArena` and drop to 0 bytes
//! immediately when the query finishes.

pub mod def_id;
pub mod infer;
pub mod interner;
pub mod solver;
pub mod types;
pub mod world;

#[cfg(test)]
pub mod tests_suite;

pub use def_id::DefId;
pub use infer::{LocalTyVarOrigin, LocalTyVarTable};
pub use interner::{ArenaInterner, QueryArena};
pub use ra_ap_rustc_type_ir::TyVid;
pub use solver::SolverContext;
pub use world::SolverWorld;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_10_rust2024_solver_cases_pass() {
        let (world, ids) = tests_suite::build_test_world();
        let arena = QueryArena::new();
        let (passed, _, results) =
            arena.enter(&world, |cx| tests_suite::run_all_10_cases(cx, &ids, true));
        for r in &results {
            assert!(r.passed, "Case {} ({}) failed: {}", r.id, r.name, r.detail);
        }
        assert_eq!(passed, 10);
        assert!(arena.allocated_bytes() < 256 * 1024);
    }

    #[test]
    fn ephemeral_arena_100x_no_growth() {
        let (world, ids) = tests_suite::build_test_world();
        for _ in 0..100 {
            let arena = QueryArena::new();
            let (passed, _, _) =
                arena.enter(&world, |cx| tests_suite::run_all_10_cases(cx, &ids, false));
            assert_eq!(passed, 10);
            assert!(arena.allocated_bytes() < 256 * 1024);
        }
    }

    #[test]
    fn projection_on_no_assoc_lang_traits_never_panics() {
        use ra_ap_rustc_type_ir::inherent::Ty as _;
        use ra_ap_rustc_type_ir::lang_items::{SolverProjectionLangItem, SolverTraitLangItem};
        use ra_ap_rustc_type_ir::solve::NoSolution;
        use ra_ap_rustc_type_ir::{AliasTermKind, AliasTyKind, Interner};

        use crate::def_id::GenericParamKind;
        use crate::types::{AliasTerm, AliasTy, ParamEnv, ProjectionPredicate, Ty};
        use crate::world::GenericParamDesc;

        let mut world = SolverWorld::new();
        let foo = world.add_adt("Foo", vec![], vec![], None);
        let traits = [
            world.add_trait("Copy", vec![], false, Some(SolverTraitLangItem::Copy)),
            world.add_trait("Clone", vec![], false, Some(SolverTraitLangItem::Clone)),
            world.add_trait("Sized", vec![], false, Some(SolverTraitLangItem::Sized)),
        ];
        let bogus_assocs: Vec<DefId> = traits
            .iter()
            .map(|&tid| world.add_trait_assoc_ty(tid, "Bogus", vec![], vec![], vec![], None))
            .collect();
        let async_fn_trait = world.add_trait(
            "AsyncFn",
            vec![GenericParamDesc {
                index: 1,
                name: "Args".to_owned(),
                kind: GenericParamKind::Type,
            }],
            false,
            Some(SolverTraitLangItem::AsyncFn),
        );
        let async_fn_future = world.add_trait_assoc_ty(
            async_fn_trait,
            "CallRefFuture",
            vec![],
            vec![],
            vec![],
            Some(SolverProjectionLangItem::CallRefFuture),
        );

        let arena = QueryArena::new();
        arena.enter(&world, |cx| {
            let solver = SolverContext::new(cx);
            let empty_env = ParamEnv::empty(cx);
            let foo_ty = Ty::new_adt(cx, cx.adt_def(foo), cx.mk_args(&[]));
            for &assoc_id in &bogus_assocs {
                let alias = AliasTy::new_from_args(
                    cx,
                    AliasTyKind::Projection { def_id: assoc_id },
                    cx.mk_args(&[foo_ty.into()]),
                );
                assert_eq!(
                    solver.normalize_alias_one_step(empty_env, alias),
                    Err(NoSolution)
                );

                let proj_pred = ProjectionPredicate {
                    projection_term: AliasTerm::new(
                        cx,
                        AliasTermKind::ProjectionTy { def_id: assoc_id },
                        [foo_ty],
                    ),
                    term: foo_ty.into(),
                };
                assert_eq!(
                    solver.prove_projection(empty_env, proj_pred),
                    Err(NoSolution)
                );

                let proj_const_pred = ProjectionPredicate {
                    projection_term: AliasTerm::new(
                        cx,
                        AliasTermKind::ProjectionConst { def_id: assoc_id },
                        [foo_ty],
                    ),
                    term: foo_ty.into(),
                };
                assert_eq!(
                    solver.prove_projection(empty_env, proj_const_pred),
                    Err(NoSolution)
                );

                let alias_ty = cx.intern_ty(ra_ap_rustc_type_ir::TyKind::Alias(alias));
                let (norm, _) = solver
                    .deeply_normalize_ty(empty_env, alias_ty)
                    .expect("rigid fallback must not error or panic");
                assert_eq!(norm, alias_ty);
            }

            // `AsyncFn` missing the env-region arg at index 2 must be rejected cleanly.
            let bad_async_alias = AliasTy::new_from_args(
                cx,
                AliasTyKind::Projection {
                    def_id: async_fn_future,
                },
                cx.mk_args(&[foo_ty.into(), foo_ty.into()]),
            );
            assert_eq!(
                solver.normalize_alias_one_step(empty_env, bad_async_alias),
                Err(NoSolution)
            );
        });
    }

    #[test]
    fn local_ty_var_table_unifies_and_drains_dependents() {
        let mut tbl: LocalTyVarTable<String> = LocalTyVarTable::new();
        let v0 = tbl.new_var(LocalTyVarOrigin::GenericParam);
        let v1 = tbl.new_var(LocalTyVarOrigin::OptionNone);
        let v2 = tbl.new_var(LocalTyVarOrigin::DeferredExpr);

        assert_eq!(tbl.origin(v0), Some(LocalTyVarOrigin::GenericParam));
        assert_eq!(tbl.probe(v0), None);
        tbl.register_dependent(v0, 10);
        tbl.register_dependent(v1, 20);
        tbl.register_dependent(v1, 20); // deduped

        // Unifying two unknown vars merges their dependents without firing yet.
        assert!(tbl.unify_vars(v0, v1).is_empty());
        assert_eq!(tbl.root(v0), tbl.root(v1));

        // Assigning v0 wakes dependents of BOTH v0 and v1.
        let woken = tbl.assign(v0, "String".to_owned()).expect("newly known");
        assert_eq!(woken, vec![10, 20]);
        assert_eq!(tbl.probe(v1).map(String::as_str), Some("String"));

        // Second assign is a no-op (already known).
        assert!(tbl.assign(v1, "i32".to_owned()).is_none());

        // Unifying an unknown var with an already-known var immediately wakes its dependents.
        tbl.register_dependent(v2, 30);
        let woken2 = tbl.unify_vars(v2, v1);
        assert_eq!(woken2, vec![30]);
        assert_eq!(tbl.probe(v2).map(String::as_str), Some("String"));
    }
}
