//! 10 real Rust 2024 devilish trait-solving & normalization test cases.
//!
//! Every single case executes end-to-end through `ra_ap_rustc_next_trait_solver::solve`
//! (`SolverDelegateEvalExt::evaluate_root_goal`, `NormalizesTo`, `AliasRelate`, `NormalizationFolder`,
//! and `ena` unification) with fast paths disabled.

use ra_ap_rustc_ast_ir::{IntTy, Mutability, UintTy};
use ra_ap_rustc_type_ir::inherent::Ty as _;
use ra_ap_rustc_type_ir::lang_items::{SolverProjectionLangItem, SolverTraitLangItem};
use ra_ap_rustc_type_ir::solve::{Certainty, NoSolution};
use ra_ap_rustc_type_ir::{AliasTyKind, ImplPolarity, InferCtxtLike, PredicatePolarity, Variance};

use crate::def_id::{DefId, EarlyParamRegion, GenericParamKind, ParamTy, Symbol};
use crate::interner::ArenaInterner;
use crate::solver::SolverContext;
use crate::types::{
    AliasTerm, AliasTy, Clause, ParamEnv, ProjectionPredicate, Region, TraitRef, Ty,
};
use crate::world::{
    GenericParamDesc, SolverWorld, WorldArg, WorldClause, WorldRegion, WorldTraitRef, WorldTy,
};

/// Handles to every `DefId` registered in the shared read-only `SolverWorld`.
#[derive(Clone, Debug)]
pub struct TestIds {
    // Traits & Assoc Types
    pub sized: DefId,
    pub meta_sized: DefId,
    pub pointee_sized: DefId,
    pub debug: DefId,
    pub clone: DefId,
    pub copy: DefId,
    pub send: DefId,
    pub deref: DefId,
    pub deref_target: DefId,
    pub from: DefId,
    pub into: DefId,
    pub iterator: DefId,
    pub iterator_item: DefId,
    pub from_iterator: DefId,
    pub fn_once: DefId,
    pub fn_once_output: DefId,
    pub lending_iterator: DefId,
    pub lending_item: DefId,
    pub future: DefId,
    pub future_output: DefId,
    pub send_future: DefId,
    pub async_service: DefId,
    pub async_service_call_future: DefId,
    pub spawnable: DefId,

    // Opaque types
    pub call_opaque: DefId,

    // ADTs
    pub my_struct: DefId,
    pub no_debug: DefId,
    pub no_clone: DefId,
    pub inner: DefId,
    pub string: DefId,
    pub response: DefId,
    pub vec: DefId,
    pub box_adt: DefId,
    pub arc: DefId,
    pub mutex: DefId,
    pub vec_iter: DefId,
    pub map: DefId,
    pub my_fn: DefId,
    pub window_iter: DefId,
    pub rc: DefId,
    pub my_future: DefId,
    pub rc_future: DefId,
    pub spawn_task: DefId,
}

fn ty_param(index: u32, name: &'static str) -> GenericParamDesc {
    GenericParamDesc {
        index,
        name: name.to_owned(),
        kind: GenericParamKind::Type,
    }
}

fn lt_param(index: u32, name: &'static str) -> GenericParamDesc {
    GenericParamDesc {
        index,
        name: name.to_owned(),
        kind: GenericParamKind::Lifetime,
    }
}

fn w_param(index: u32, name: &'static str) -> WorldTy {
    WorldTy::Param {
        index,
        name: name.to_owned(),
    }
}

fn w_lt(index: u32, name: &'static str) -> WorldRegion {
    WorldRegion::EarlyParam {
        index,
        name: name.to_owned(),
    }
}

fn w_trait_clause(trait_id: DefId, args: Vec<WorldArg>) -> WorldClause {
    WorldClause::Trait {
        trait_ref: WorldTraitRef { trait_id, args },
        polarity: PredicatePolarity::Positive,
    }
}

/// Build the flat, read-only `SolverWorld` containing all traits, ADTs, GATs, opaques, and impls.
pub fn build_test_world() -> (SolverWorld, TestIds) {
    let mut w = SolverWorld::new();

    // --- Core / Lang Traits ---
    let sized = w.add_trait("Sized", vec![], false, Some(SolverTraitLangItem::Sized));
    let meta_sized = w.add_trait(
        "MetaSized",
        vec![],
        false,
        Some(SolverTraitLangItem::MetaSized),
    );
    let pointee_sized = w.add_trait(
        "PointeeSized",
        vec![],
        false,
        Some(SolverTraitLangItem::PointeeSized),
    );

    let debug = w.add_trait("Debug", vec![], false, None);
    let clone = w.add_trait("Clone", vec![], false, Some(SolverTraitLangItem::Clone));
    let copy = w.add_trait("Copy", vec![], false, Some(SolverTraitLangItem::Copy));
    w.set_trait_super_predicates(
        copy,
        vec![w_trait_clause(
            clone,
            vec![WorldArg::Ty(w_param(0, "Self"))],
        )],
    );

    // Auto trait Send (coinductive)
    let send = w.add_trait("Send", vec![], true, None);

    // trait Deref { type Target; }
    let deref = w.add_trait("Deref", vec![], false, None);
    let deref_target = w.add_trait_assoc_ty(deref, "Target", vec![], vec![], vec![], None);

    // trait From<T> / trait Into<T>
    let from = w.add_trait("From", vec![ty_param(1, "T")], false, None);
    let into = w.add_trait("Into", vec![ty_param(1, "T")], false, None);

    // trait Iterator { type Item; }
    let iterator = w.add_trait(
        "Iterator",
        vec![],
        false,
        Some(SolverTraitLangItem::Iterator),
    );
    let iterator_item = w.add_trait_assoc_ty(iterator, "Item", vec![], vec![], vec![], None);

    // trait FromIterator<A>
    let from_iterator = w.add_trait("FromIterator", vec![ty_param(1, "A")], false, None);

    // trait FnOnce<Args> { type Output; }
    let fn_once = w.add_trait("FnOnce", vec![ty_param(1, "Args")], false, None);
    let fn_once_output = w.add_trait_assoc_ty(fn_once, "Output", vec![], vec![], vec![], None);

    // GAT: trait LendingIterator { type Item<'a> where Self: 'a; }
    let lending_iterator = w.add_trait("LendingIterator", vec![], false, None);
    let lending_item = w.add_trait_assoc_ty(
        lending_iterator,
        "Item",
        vec![lt_param(1, "'a")],
        vec![WorldClause::TypeOutlives {
            ty: w_param(0, "Self"),
            region: w_lt(1, "'a"),
        }],
        vec![],
        None,
    );

    // trait Future { type Output; }
    let future = w.add_trait("Future", vec![], false, Some(SolverTraitLangItem::Future));
    let future_output = w.add_trait_assoc_ty(
        future,
        "Output",
        vec![],
        vec![],
        vec![],
        Some(SolverProjectionLangItem::FutureOutput),
    );

    // Supertrait: trait SendFuture: Future + Send {}
    let send_future = w.add_trait("SendFuture", vec![], false, None);
    w.set_trait_super_predicates(
        send_future,
        vec![
            w_trait_clause(future, vec![WorldArg::Ty(w_param(0, "Self"))]),
            w_trait_clause(send, vec![WorldArg::Ty(w_param(0, "Self"))]),
        ],
    );

    // trait Spawnable {}
    let spawnable = w.add_trait("Spawnable", vec![], false, None);

    // --- ADTs ---
    let my_struct = w.add_adt("MyStruct", vec![], vec![WorldTy::Int(IntTy::I32)], None);
    let no_debug = w.add_adt("NoDebug", vec![], vec![WorldTy::Int(IntTy::I32)], None);
    let no_clone = w.add_adt("NoClone", vec![], vec![WorldTy::Int(IntTy::I32)], None);
    let inner = w.add_adt("Inner", vec![], vec![WorldTy::Int(IntTy::I32)], None);
    let string = w.add_adt("String", vec![], vec![WorldTy::Uint(UintTy::U8)], None);
    let response = w.add_adt("Response", vec![], vec![WorldTy::Int(IntTy::I32)], None);

    let vec = w.add_adt("Vec", vec![ty_param(0, "T")], vec![w_param(0, "T")], None);
    w.set_adt_variances(vec, vec![Variance::Covariant]);

    let box_adt = w.add_adt("Box", vec![ty_param(0, "T")], vec![w_param(0, "T")], None);
    w.set_adt_variances(box_adt, vec![Variance::Covariant]);

    let arc = w.add_adt("Arc", vec![ty_param(0, "T")], vec![w_param(0, "T")], None);
    w.set_adt_variances(arc, vec![Variance::Covariant]);

    let mutex = w.add_adt("Mutex", vec![ty_param(0, "T")], vec![w_param(0, "T")], None);
    w.set_adt_variances(mutex, vec![Variance::Invariant]);

    let vec_iter = w.add_adt(
        "VecIter",
        vec![ty_param(0, "T")],
        vec![w_param(0, "T")],
        None,
    );
    w.set_adt_variances(vec_iter, vec![Variance::Covariant]);

    let map = w.add_adt(
        "Map",
        vec![ty_param(0, "I"), ty_param(1, "F")],
        vec![w_param(0, "I"), w_param(1, "F")],
        None,
    );
    w.set_adt_variances(map, vec![Variance::Covariant, Variance::Covariant]);

    let my_fn = w.add_adt("MyFn", vec![], vec![], None);
    let window_iter = w.add_adt("WindowIter", vec![], vec![], None);

    let rc = w.add_adt(
        "Rc",
        vec![ty_param(0, "T")],
        vec![WorldTy::RawPtr(Box::new(w_param(0, "T")), Mutability::Not)],
        None,
    );
    w.set_adt_variances(rc, vec![Variance::Covariant]);

    let my_future = w.add_adt("MyFuture", vec![], vec![WorldTy::Int(IntTy::I32)], None);
    let rc_future = w.add_adt(
        "RcFuture",
        vec![],
        vec![WorldTy::Adt(
            rc,
            vec![WorldArg::Ty(WorldTy::Int(IntTy::I32))],
        )],
        None,
    );
    let spawn_task = w.add_adt(
        "SpawnTask",
        vec![ty_param(0, "F")],
        vec![w_param(0, "F")],
        None,
    );
    w.set_adt_variances(spawn_task, vec![Variance::Covariant]);

    // --- RPITIT / AFIT Trait: trait AsyncService { type CallFuture<'a>: Future<Output = Response> + Send where Self: 'a; } ---
    let async_service = w.add_trait("AsyncService", vec![], false, None);
    let async_service_call_future = w.add_trait_assoc_ty(
        async_service,
        "CallFuture",
        vec![lt_param(1, "'a")],
        vec![WorldClause::TypeOutlives {
            ty: w_param(0, "Self"),
            region: w_lt(1, "'a"),
        }],
        vec![],
        None,
    );
    let call_future_proj = WorldTy::Projection {
        assoc_def_id: async_service_call_future,
        args: vec![
            WorldArg::Ty(w_param(0, "Self")),
            WorldArg::Region(w_lt(1, "'a")),
        ],
    };
    w.set_assoc_ty_item_bounds(
        async_service_call_future,
        vec![
            w_trait_clause(future, vec![WorldArg::Ty(call_future_proj.clone())]),
            WorldClause::Projection {
                assoc_def_id: future_output,
                args: vec![WorldArg::Ty(call_future_proj.clone())],
                term: WorldTy::Adt(response, vec![]),
            },
            w_trait_clause(send, vec![WorldArg::Ty(call_future_proj)]),
        ],
    );

    // --- Opaque return type: type CallOpaque<'a> = impl Future<Output = Response> + Send ---
    let call_opaque = w.add_opaque_ty("CallOpaque", vec![lt_param(0, "'a")], vec![], None);
    let call_opaque_ty = WorldTy::Opaque {
        def_id: call_opaque,
        args: vec![WorldArg::Region(w_lt(0, "'a"))],
    };
    w.set_opaque_item_bounds(
        call_opaque,
        vec![
            w_trait_clause(future, vec![WorldArg::Ty(call_opaque_ty.clone())]),
            WorldClause::Projection {
                assoc_def_id: future_output,
                args: vec![WorldArg::Ty(call_opaque_ty.clone())],
                term: WorldTy::Adt(response, vec![]),
            },
            w_trait_clause(send, vec![WorldArg::Ty(call_opaque_ty)]),
        ],
    );

    // =======================================================================
    // Trait Implementations
    // =======================================================================

    // Case 1: impl Debug for MyStruct
    w.add_impl(
        debug,
        vec![],
        WorldTraitRef {
            trait_id: debug,
            args: vec![WorldArg::Ty(WorldTy::Adt(my_struct, vec![]))],
        },
        vec![],
        ImplPolarity::Positive,
    );

    // Case 2: impl Clone for MyStruct; impl<T: Clone> Clone for Vec<T>
    w.add_impl(
        clone,
        vec![],
        WorldTraitRef {
            trait_id: clone,
            args: vec![WorldArg::Ty(WorldTy::Adt(my_struct, vec![]))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl(
        clone,
        vec![ty_param(0, "T")],
        WorldTraitRef {
            trait_id: clone,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                vec,
                vec![WorldArg::Ty(w_param(0, "T"))],
            ))],
        },
        vec![w_trait_clause(clone, vec![WorldArg::Ty(w_param(0, "T"))])],
        ImplPolarity::Positive,
    );

    // Case 3: impl<T> Deref for Arc<T>, Mutex<T>, Box<T> { type Target = T; }
    for wrapper in [arc, mutex, box_adt] {
        let imp = w.add_impl(
            deref,
            vec![ty_param(0, "T")],
            WorldTraitRef {
                trait_id: deref,
                args: vec![WorldArg::Ty(WorldTy::Adt(
                    wrapper,
                    vec![WorldArg::Ty(w_param(0, "T"))],
                ))],
            },
            vec![],
            ImplPolarity::Positive,
        );
        w.add_impl_assoc_ty(imp, deref_target, "Target", vec![], w_param(0, "T"));
    }

    // Case 4: Blanket impl chaining:
    //   impl<T> From<T> for T
    //   impl<T, U> Into<U> for T where U: From<T>
    //   impl From<i32> for i64
    w.add_impl(
        from,
        vec![ty_param(0, "T")],
        WorldTraitRef {
            trait_id: from,
            args: vec![WorldArg::Ty(w_param(0, "T")), WorldArg::Ty(w_param(0, "T"))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl(
        into,
        vec![ty_param(0, "T"), ty_param(1, "U")],
        WorldTraitRef {
            trait_id: into,
            args: vec![WorldArg::Ty(w_param(0, "T")), WorldArg::Ty(w_param(1, "U"))],
        },
        vec![w_trait_clause(
            from,
            vec![WorldArg::Ty(w_param(1, "U")), WorldArg::Ty(w_param(0, "T"))],
        )],
        ImplPolarity::Positive,
    );
    w.add_impl(
        from,
        vec![],
        WorldTraitRef {
            trait_id: from,
            args: vec![
                WorldArg::Ty(WorldTy::Int(IntTy::I64)),
                WorldArg::Ty(WorldTy::Int(IntTy::I32)),
            ],
        },
        vec![],
        ImplPolarity::Positive,
    );

    // Case 5: impl<T> Iterator for VecIter<T> { type Item = T; }
    let vec_iter_impl = w.add_impl(
        iterator,
        vec![ty_param(0, "T")],
        WorldTraitRef {
            trait_id: iterator,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                vec_iter,
                vec![WorldArg::Ty(w_param(0, "T"))],
            ))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        vec_iter_impl,
        iterator_item,
        "Item",
        vec![],
        w_param(0, "T"),
    );

    // Case 6: Chained Iterator::map + collect::<Vec<_>>:
    //   impl FnOnce<(i32,)> for MyFn { type Output = String; }
    //   impl<I, F, B> Iterator for Map<I, F>
    //       where I: Iterator, F: FnOnce<(I::Item,)>, <F as FnOnce<(I::Item,)>>::Output == B
    //       { type Item = B; }
    //   impl<T> FromIterator<T> for Vec<T>
    let my_fn_impl = w.add_impl(
        fn_once,
        vec![],
        WorldTraitRef {
            trait_id: fn_once,
            args: vec![
                WorldArg::Ty(WorldTy::Adt(my_fn, vec![])),
                WorldArg::Ty(WorldTy::Tuple(vec![WorldTy::Int(IntTy::I32)])),
            ],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        my_fn_impl,
        fn_once_output,
        "Output",
        vec![],
        WorldTy::Adt(string, vec![]),
    );

    let i_item_proj = WorldTy::Projection {
        assoc_def_id: iterator_item,
        args: vec![WorldArg::Ty(w_param(0, "I"))],
    };
    let map_iter_impl = w.add_impl(
        iterator,
        vec![ty_param(0, "I"), ty_param(1, "F"), ty_param(2, "B")],
        WorldTraitRef {
            trait_id: iterator,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                map,
                vec![WorldArg::Ty(w_param(0, "I")), WorldArg::Ty(w_param(1, "F"))],
            ))],
        },
        vec![
            w_trait_clause(iterator, vec![WorldArg::Ty(w_param(0, "I"))]),
            w_trait_clause(
                fn_once,
                vec![
                    WorldArg::Ty(w_param(1, "F")),
                    WorldArg::Ty(WorldTy::Tuple(vec![i_item_proj.clone()])),
                ],
            ),
            WorldClause::Projection {
                assoc_def_id: fn_once_output,
                args: vec![
                    WorldArg::Ty(w_param(1, "F")),
                    WorldArg::Ty(WorldTy::Tuple(vec![i_item_proj])),
                ],
                term: w_param(2, "B"),
            },
        ],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        map_iter_impl,
        iterator_item,
        "Item",
        vec![],
        w_param(2, "B"),
    );

    w.add_impl(
        from_iterator,
        vec![ty_param(0, "T")],
        WorldTraitRef {
            trait_id: from_iterator,
            args: vec![
                WorldArg::Ty(WorldTy::Adt(vec, vec![WorldArg::Ty(w_param(0, "T"))])),
                WorldArg::Ty(w_param(0, "T")),
            ],
        },
        vec![],
        ImplPolarity::Positive,
    );

    // Case 7: GAT LendingIterator impl:
    //   impl LendingIterator for WindowIter { type Item<'a> = &'a [u8]; }
    let window_lending_impl = w.add_impl(
        lending_iterator,
        vec![],
        WorldTraitRef {
            trait_id: lending_iterator,
            args: vec![WorldArg::Ty(WorldTy::Adt(window_iter, vec![]))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        window_lending_impl,
        lending_item,
        "Item",
        vec![lt_param(0, "'a")],
        WorldTy::Ref(
            w_lt(0, "'a"),
            Box::new(WorldTy::Slice(Box::new(WorldTy::Uint(UintTy::U8)))),
            Mutability::Not,
        ),
    );

    // Case 9: Negative auto-trait impl + Future impls + SpawnTask wrapper + supertrait
    //   impl<T> !Send for Rc<T> {}
    w.add_impl(
        send,
        vec![ty_param(0, "T")],
        WorldTraitRef {
            trait_id: send,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                rc,
                vec![WorldArg::Ty(w_param(0, "T"))],
            ))],
        },
        vec![],
        ImplPolarity::Negative,
    );

    //   impl Future for MyFuture { type Output = i32; }
    let my_fut_impl = w.add_impl(
        future,
        vec![],
        WorldTraitRef {
            trait_id: future,
            args: vec![WorldArg::Ty(WorldTy::Adt(my_future, vec![]))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        my_fut_impl,
        future_output,
        "Output",
        vec![],
        WorldTy::Int(IntTy::I32),
    );

    //   impl Future for RcFuture { type Output = i32; }
    let rc_fut_impl = w.add_impl(
        future,
        vec![],
        WorldTraitRef {
            trait_id: future,
            args: vec![WorldArg::Ty(WorldTy::Adt(rc_future, vec![]))],
        },
        vec![],
        ImplPolarity::Positive,
    );
    w.add_impl_assoc_ty(
        rc_fut_impl,
        future_output,
        "Output",
        vec![],
        WorldTy::Int(IntTy::I32),
    );

    //   impl<F: Send> Send for SpawnTask<F>
    w.add_impl(
        send,
        vec![ty_param(0, "F")],
        WorldTraitRef {
            trait_id: send,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                spawn_task,
                vec![WorldArg::Ty(w_param(0, "F"))],
            ))],
        },
        vec![w_trait_clause(send, vec![WorldArg::Ty(w_param(0, "F"))])],
        ImplPolarity::Positive,
    );

    //   impl<F: Future<Output = i32> + Send> Spawnable for SpawnTask<F>
    w.add_impl(
        spawnable,
        vec![ty_param(0, "F")],
        WorldTraitRef {
            trait_id: spawnable,
            args: vec![WorldArg::Ty(WorldTy::Adt(
                spawn_task,
                vec![WorldArg::Ty(w_param(0, "F"))],
            ))],
        },
        vec![
            w_trait_clause(future, vec![WorldArg::Ty(w_param(0, "F"))]),
            WorldClause::Projection {
                assoc_def_id: future_output,
                args: vec![WorldArg::Ty(w_param(0, "F"))],
                term: WorldTy::Int(IntTy::I32),
            },
            w_trait_clause(send, vec![WorldArg::Ty(w_param(0, "F"))]),
        ],
        ImplPolarity::Positive,
    );

    let ids = TestIds {
        sized,
        meta_sized,
        pointee_sized,
        debug,
        clone,
        copy,
        send,
        deref,
        deref_target,
        from,
        into,
        iterator,
        iterator_item,
        from_iterator,
        fn_once,
        fn_once_output,
        lending_iterator,
        lending_item,
        future,
        future_output,
        send_future,
        async_service,
        async_service_call_future,
        spawnable,
        call_opaque,
        my_struct,
        no_debug,
        no_clone,
        inner,
        string,
        response,
        vec,
        box_adt,
        arc,
        mutex,
        vec_iter,
        map,
        my_fn,
        window_iter,
        rc,
        my_future,
        rc_future,
        spawn_task,
    };
    (w, ids)
}

/// Summary of running a single test case.
#[derive(Debug)]
pub struct CaseResult {
    pub id: usize,
    pub name: &'static str,
    pub passed: bool,
    pub goals_evaluated: usize,
    pub detail: String,
}

fn adt<'a>(cx: ArenaInterner<'a>, id: DefId, args: &[Ty<'a>]) -> Ty<'a> {
    let gargs: Vec<_> = args.iter().copied().map(Into::into).collect();
    Ty::new_adt(cx, cx.world().adt_def(id), cx.intern_args(&gargs))
}

/// Run all 10 real Rust 2024 solver cases inside one `ArenaInterner<'a>`.
/// Returns `(passed_count, total_goals_evaluated, per_case_results)`.
pub fn run_all_10_cases<'a>(
    cx: ArenaInterner<'a>,
    ids: &TestIds,
    collect_details: bool,
) -> (usize, usize, Vec<CaseResult>) {
    let empty_env = ParamEnv::empty(cx);
    let mut results = Vec::with_capacity(if collect_details { 10 } else { 0 });
    let mut passed = 0usize;
    let mut goals = 0usize;

    let mut record = |id: usize, name: &'static str, ok: bool, n_goals: usize, detail: String| {
        if ok {
            passed += 1;
        }
        goals += n_goals;
        if collect_details {
            results.push(CaseResult {
                id,
                name,
                passed: ok,
                goals_evaluated: n_goals,
                detail,
            });
        }
    };

    // -----------------------------------------------------------------------
    // Case 1: Concrete trait impl (`MyStruct: Debug` -> Yes, `NoDebug: Debug` -> NoSolution)
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let my_struct_ty = adt(cx, ids.my_struct, &[]);
        let no_debug_ty = adt(cx, ids.no_debug, &[]);

        let r1 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.debug, [my_struct_ty]));
        let r2 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.debug, [no_debug_ty]));
        let ok = r1 == Ok(Certainty::Yes) && r2 == Err(NoSolution);
        record(
            1,
            "Concrete trait impl (MyStruct: Debug, !NoDebug: Debug)",
            ok,
            2,
            format!("MyStruct={r1:?}, NoDebug={r2:?}"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 2: Generic conditional impl (`Vec<MyStruct>: Clone` -> Yes, `Vec<NoClone>: Clone` -> NoSolution)
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let vec_my = adt(cx, ids.vec, &[adt(cx, ids.my_struct, &[])]);
        let vec_no = adt(cx, ids.vec, &[adt(cx, ids.no_clone, &[])]);

        let r1 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.clone, [vec_my]));
        let r2 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.clone, [vec_no]));
        let ok = r1 == Ok(Certainty::Yes) && r2 == Err(NoSolution);
        record(
            2,
            "Generic conditional impl (Vec<MyStruct>: Clone vs Vec<NoClone>)",
            ok,
            2,
            format!("Vec<MyStruct>={r1:?}, Vec<NoClone>={r2:?}"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 3: Multi-hop Deref chain normalization (`Arc<Mutex<Box<Inner>>>` -> `Inner`)
    //   Both step-by-step via `NormalizesTo` AND 3-deep nested projection in one pass!
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let inner_ty = adt(cx, ids.inner, &[]);
        let box_inner = adt(cx, ids.box_adt, &[inner_ty]);
        let mutex_box_inner = adt(cx, ids.mutex, &[box_inner]);
        let arc_mutex_box_inner = adt(cx, ids.arc, &[mutex_box_inner]);

        // Step 1: <Arc<Mutex<Box<Inner>>> as Deref>::Target -> Mutex<Box<Inner>>
        let hop1_alias = AliasTy::new(
            cx,
            AliasTyKind::Projection {
                def_id: ids.deref_target,
            },
            [arc_mutex_box_inner],
        );
        let (t1, c1) = solver
            .normalize_alias_one_step(empty_env, hop1_alias)
            .unwrap();

        // Step 2: <Mutex<Box<Inner>> as Deref>::Target -> Box<Inner>
        let hop2_alias = AliasTy::new(
            cx,
            AliasTyKind::Projection {
                def_id: ids.deref_target,
            },
            [t1],
        );
        let (t2, c2) = solver
            .normalize_alias_one_step(empty_env, hop2_alias)
            .unwrap();

        // Step 3: <Box<Inner> as Deref>::Target -> Inner
        let hop3_alias = AliasTy::new(
            cx,
            AliasTyKind::Projection {
                def_id: ids.deref_target,
            },
            [t2],
        );
        let (t3, c3) = solver
            .normalize_alias_one_step(empty_env, hop3_alias)
            .unwrap();

        // Bonus: 3-deep nested projection <<<Arc<Mutex<Box<Inner>>> as Deref>::Target as Deref>::Target as Deref>::Target
        let p1 = Ty::new_projection(cx, ids.deref_target, [arc_mutex_box_inner]);
        let p2 = Ty::new_projection(cx, ids.deref_target, [p1]);
        let p3 = Ty::new_projection(cx, ids.deref_target, [p2]);
        let (deep_ty, deep_cert) = solver.deeply_normalize_ty(empty_env, p3).unwrap();

        let ok = c1 == Certainty::Yes
            && t1 == mutex_box_inner
            && c2 == Certainty::Yes
            && t2 == box_inner
            && c3 == Certainty::Yes
            && t3 == inner_ty
            && deep_cert == Certainty::Yes
            && deep_ty == inner_ty;
        record(
            3,
            "Multi-hop Deref chain (Arc<Mutex<Box<Inner>>> -> Inner)",
            ok,
            4,
            format!("step3={t3:?} ({c3:?}), deep={deep_ty:?} ({deep_cert:?})"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 4: Blanket impl chaining (`From<T> for T` + `Into<U> for T where U: From<T>`)
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let my_struct_ty = adt(cx, ids.my_struct, &[]);
        let i32_ty = cx.intern_ty(ra_ap_rustc_type_ir::TyKind::Int(IntTy::I32));
        let i64_ty = cx.intern_ty(ra_ap_rustc_type_ir::TyKind::Int(IntTy::I64));

        // MyStruct: Into<MyStruct> via blanket From<T> for T + blanket Into<U> for T
        let r1 = solver.prove_trait(
            empty_env,
            TraitRef::new(cx, ids.into, [my_struct_ty, my_struct_ty]),
        );
        // i32: Into<i64> via impl From<i32> for i64 + blanket Into<U> for T
        let r2 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.into, [i32_ty, i64_ty]));
        // i64: Into<i32> -> NoSolution!
        let r3 = solver.prove_trait(empty_env, TraitRef::new(cx, ids.into, [i64_ty, i32_ty]));

        let ok = r1 == Ok(Certainty::Yes) && r2 == Ok(Certainty::Yes) && r3 == Err(NoSolution);
        record(
            4,
            "Blanket impl chaining (From/Into reflexive + i32->i64 vs i64->i32)",
            ok,
            3,
            format!("MyStruct->MyStruct={r1:?}, i32->i64={r2:?}, i64->i32={r3:?}"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 5: Associated type projection normalization (`<VecIter<MyStruct> as Iterator>::Item == MyStruct`)
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let my_struct_ty = adt(cx, ids.my_struct, &[]);
        let vec_iter_my = adt(cx, ids.vec_iter, &[my_struct_ty]);
        let item_proj = Ty::new_projection(cx, ids.iterator_item, [vec_iter_my]);

        let (norm_ty, cert) = solver.deeply_normalize_ty(empty_env, item_proj).unwrap();
        let ok = cert == Certainty::Yes && norm_ty == my_struct_ty;
        record(
            5,
            "Associated type projection (<VecIter<MyStruct> as Iterator>::Item == MyStruct)",
            ok,
            1,
            format!("normalized={norm_ty:?} ({cert:?})"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 6: Chained Iterator::map + collect::<Vec<_>>
    //   `Map<VecIter<i32>, MyFn>: Iterator`, `<Map<...> as Iterator>::Item == String`,
    //   AND `Vec<<Map<...> as Iterator>::Item>: FromIterator<String>`!
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let i32_ty = cx.intern_ty(ra_ap_rustc_type_ir::TyKind::Int(IntTy::I32));
        let string_ty = adt(cx, ids.string, &[]);
        let vec_iter_i32 = adt(cx, ids.vec_iter, &[i32_ty]);
        let my_fn_ty = adt(cx, ids.my_fn, &[]);
        let map_ty = adt(cx, ids.map, &[vec_iter_i32, my_fn_ty]);

        let r_iter = solver.prove_trait(empty_env, TraitRef::new(cx, ids.iterator, [map_ty]));
        let map_item_proj = Ty::new_projection(cx, ids.iterator_item, [map_ty]);
        let (norm_item, c_norm) = solver
            .deeply_normalize_ty(empty_env, map_item_proj)
            .unwrap();

        let vec_string = adt(cx, ids.vec, &[norm_item]);
        let r_collect = solver.prove_trait(
            empty_env,
            TraitRef::new(cx, ids.from_iterator, [vec_string, string_ty]),
        );

        let ok = r_iter == Ok(Certainty::Yes)
            && c_norm == Certainty::Yes
            && norm_item == string_ty
            && r_collect == Ok(Certainty::Yes);
        record(
            6,
            "Chained Iterator::map + FromIterator collect (Map<VecIter<i32>, MyFn> -> Vec<String>)",
            ok,
            3,
            format!(
                "Iterator={r_iter:?}, Item={norm_item:?} ({c_norm:?}), FromIterator={r_collect:?}"
            ),
        );
    }

    // -----------------------------------------------------------------------
    // Case 7: GAT (`LendingIterator`)
    //   `<WindowIter as LendingIterator>::Item<'r>` -> `&'r [u8]`
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let window_ty = adt(cx, ids.window_iter, &[]);
        let r_lt = Region::new_early_param(EarlyParamRegion {
            index: 0,
            name: Symbol("'r"),
        });
        let gat_proj = Ty::new_projection_from_args(
            cx,
            ids.lending_item,
            cx.intern_args(&[window_ty.into(), r_lt.into()]),
        );
        let expected = Ty::new_ref(cx, r_lt, Ty::new_slice(cx, Ty::new_u8(cx)), Mutability::Not);

        let (norm_ty, cert) = solver.deeply_normalize_ty(empty_env, gat_proj).unwrap();
        let ok = cert == Certainty::Yes && norm_ty == expected;
        record(
            7,
            "GAT LendingIterator (<WindowIter as LendingIterator>::Item<'r> == &'r [u8])",
            ok,
            1,
            format!("normalized={norm_ty:?} ({cert:?})"),
        );
    }

    // -----------------------------------------------------------------------
    // Case 8: RPITIT / AFIT + Opaque Item Bounds
    //   8a: Generic `S: AsyncService` -> `<S as AsyncService>::CallFuture<'r>: Future + Send`
    //       AND `<<S as AsyncService>::CallFuture<'r> as Future>::Output == Response`
    //   8b: Opaque `CallOpaque<'r>` -> `CallOpaque<'r>: Future + Send`
    //       AND `<CallOpaque<'r> as Future>::Output == Response`
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let response_ty = adt(cx, ids.response, &[]);
        let s_param = Ty::new_param(
            cx,
            ParamTy {
                index: 0,
                name: Symbol("S"),
            },
        );
        let r_lt = Region::new_early_param(EarlyParamRegion {
            index: 1,
            name: Symbol("'r"),
        });

        // ParamEnv: S: AsyncService
        let s_async_clause: Clause<'a> = ra_ap_rustc_type_ir::Upcast::upcast(
            TraitRef::new(cx, ids.async_service, [s_param]),
            cx,
        );
        let env = ParamEnv::new(cx, &[s_async_clause]);

        // 8a: RPITIT projection alias `<S as AsyncService>::CallFuture<'r>`
        let call_fut = Ty::new_projection_from_args(
            cx,
            ids.async_service_call_future,
            cx.intern_args(&[s_param.into(), r_lt.into()]),
        );
        let r_rpitit_fut = solver.prove_trait(env, TraitRef::new(cx, ids.future, [call_fut]));
        let r_rpitit_send = solver.prove_trait(env, TraitRef::new(cx, ids.send, [call_fut]));
        let rpitit_out_proj = Ty::new_projection(cx, ids.future_output, [call_fut]);
        let (rpitit_out, c_rpitit_out) = solver.deeply_normalize_ty(env, rpitit_out_proj).unwrap();

        // 8b: Rigid Opaque `CallOpaque<'r>` with item bounds `Future<Output = Response> + Send`
        let opaque_ty = Ty::new_alias(
            cx,
            AliasTy::new_from_args(
                cx,
                AliasTyKind::Opaque {
                    def_id: ids.call_opaque,
                },
                cx.intern_args(&[r_lt.into()]),
            ),
        );
        let r_op_fut = solver.prove_trait(empty_env, TraitRef::new(cx, ids.future, [opaque_ty]));
        let r_op_send = solver.prove_trait(empty_env, TraitRef::new(cx, ids.send, [opaque_ty]));
        let op_out_proj = Ty::new_projection(cx, ids.future_output, [opaque_ty]);
        let (op_out, c_op_out) = solver.deeply_normalize_ty(empty_env, op_out_proj).unwrap();

        let ok = r_rpitit_fut == Ok(Certainty::Yes)
            && r_rpitit_send == Ok(Certainty::Yes)
            && c_rpitit_out == Certainty::Yes
            && rpitit_out == response_ty
            && r_op_fut == Ok(Certainty::Yes)
            && r_op_send == Ok(Certainty::Yes)
            && c_op_out == Certainty::Yes
            && op_out == response_ty;
        record(
            8,
            "RPITIT/AFIT + Opaque item bounds (CallFuture<'r> & CallOpaque<'r> -> Future<Output=Response>+Send)",
            ok,
            6,
            format!(
                "rpitit=({r_rpitit_fut:?},{r_rpitit_send:?},{rpitit_out:?}), opaque=({r_op_fut:?},{r_op_send:?},{op_out:?})"
            ),
        );
    }

    // -----------------------------------------------------------------------
    // Case 9: tokio::spawn-style Multi-Bound / Supertrait / Auto-Trait Obligation
    //   `SpawnTask<MyFuture>: Send` -> Yes, `SpawnTask<RcFuture>: Send` -> NoSolution
    //   `SpawnTask<MyFuture>: Spawnable` (Future<Output=i32> + Send) -> Yes
    //   `SpawnTask<RcFuture>: Spawnable` -> NoSolution
    //   Supertrait elaboration: `where T: SendFuture` => `T: Future` + `T: Send`
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let my_fut = adt(cx, ids.my_future, &[]);
        let rc_fut = adt(cx, ids.rc_future, &[]);
        let spawn_my = adt(cx, ids.spawn_task, &[my_fut]);
        let spawn_rc = adt(cx, ids.spawn_task, &[rc_fut]);

        let r_send_ok = solver.prove_trait(empty_env, TraitRef::new(cx, ids.send, [spawn_my]));
        let r_send_err = solver.prove_trait(empty_env, TraitRef::new(cx, ids.send, [spawn_rc]));
        let r_spawn_ok =
            solver.prove_trait(empty_env, TraitRef::new(cx, ids.spawnable, [spawn_my]));
        let r_spawn_err =
            solver.prove_trait(empty_env, TraitRef::new(cx, ids.spawnable, [spawn_rc]));

        // Supertrait check: ParamEnv `[T: SendFuture]` elaborates `T: Future` and `T: Send`
        let t_param = Ty::new_param(
            cx,
            ParamTy {
                index: 0,
                name: Symbol("T"),
            },
        );
        let sf_clause: Clause<'a> =
            ra_ap_rustc_type_ir::Upcast::upcast(TraitRef::new(cx, ids.send_future, [t_param]), cx);
        let sf_env = ParamEnv::new(cx, &[sf_clause]);
        let r_sup_fut = solver.prove_trait(sf_env, TraitRef::new(cx, ids.future, [t_param]));
        let r_sup_send = solver.prove_trait(sf_env, TraitRef::new(cx, ids.send, [t_param]));

        let ok = r_send_ok == Ok(Certainty::Yes)
            && r_send_err == Err(NoSolution)
            && r_spawn_ok == Ok(Certainty::Yes)
            && r_spawn_err == Err(NoSolution)
            && r_sup_fut == Ok(Certainty::Yes)
            && r_sup_send == Ok(Certainty::Yes);
        record(
            9,
            "tokio::spawn multi-bound + auto-trait !Send + supertrait elaboration",
            ok,
            6,
            format!(
                "Send(My)={r_send_ok:?}, Send(Rc)={r_send_err:?}, Spawn(My)={r_spawn_ok:?}, Spawn(Rc)={r_spawn_err:?}, Super=({r_sup_fut:?},{r_sup_send:?})"
            ),
        );
    }

    // -----------------------------------------------------------------------
    // Case 10: Inference variable resolution via solver + ena unification
    //   10a: `<VecIter<?0> as Iterator>::Item == String` => `?0 == String`
    //   10b: `Vec<?1>: FromIterator<i32>` => `?1 == i32`
    //   10c: `Map<VecIter<?2>, MyFn>: Iterator` => infers `?2 == i32` across nested projection + FnOnce!
    //   10d: `MyStruct: Into<?3>` => faithfully returns `Ambiguity` (unconstrained Self `?3: From<MyStruct>`)
    // -----------------------------------------------------------------------
    {
        let solver = SolverContext::new(cx);
        let string_ty = adt(cx, ids.string, &[]);
        let i32_ty = cx.intern_ty(ra_ap_rustc_type_ir::TyKind::Int(IntTy::I32));
        let my_struct_ty = adt(cx, ids.my_struct, &[]);
        let my_fn_ty = adt(cx, ids.my_fn, &[]);

        // 10a: `<VecIter<?0> as Iterator>::Item == String`
        let infer0 = solver.next_ty_infer();
        let vec_iter_infer0 = adt(cx, ids.vec_iter, &[infer0]);
        let proj_pred = ProjectionPredicate {
            projection_term: AliasTerm::new(
                cx,
                ra_ap_rustc_type_ir::AliasTermKind::ProjectionTy {
                    def_id: ids.iterator_item,
                },
                [vec_iter_infer0],
            ),
            term: string_ty.into(),
        };
        let r10a = solver.prove_projection(empty_env, proj_pred);
        let resolved0 = solver.resolve_vars_if_possible(infer0);

        // 10b: `Vec<?1>: FromIterator<i32>`
        let infer1 = solver.next_ty_infer();
        let vec_infer1 = adt(cx, ids.vec, &[infer1]);
        let r10b = solver.prove_trait(
            empty_env,
            TraitRef::new(cx, ids.from_iterator, [vec_infer1, i32_ty]),
        );
        let resolved1 = solver.resolve_vars_if_possible(infer1);

        // 10c: `Map<VecIter<?2>, MyFn>: Iterator` -> infers `?2 == i32` through nested projection + FnOnce<(i32,)>!
        let infer2 = solver.next_ty_infer();
        let map_infer2 = adt(cx, ids.map, &[adt(cx, ids.vec_iter, &[infer2]), my_fn_ty]);
        let r10c = solver.prove_trait(empty_env, TraitRef::new(cx, ids.iterator, [map_infer2]));
        let resolved2 = solver.resolve_vars_if_possible(infer2);

        // 10d: `MyStruct: Into<?3>` -> `?3: From<MyStruct>` has unconstrained Self, so real rustc returns Ambiguity!
        let infer3 = solver.next_ty_infer();
        let r10d = solver.prove_trait(
            empty_env,
            TraitRef::new(cx, ids.into, [my_struct_ty, infer3]),
        );

        let ok = r10a == Ok(Certainty::Yes)
            && resolved0 == string_ty
            && r10b == Ok(Certainty::Yes)
            && resolved1 == i32_ty
            && r10c == Ok(Certainty::Yes)
            && resolved2 == i32_ty
            && matches!(r10d, Ok(Certainty::Maybe(_)));
        record(
            10,
            "Inference resolution (?0 proj->String, ?1 FromIterator->i32, ?2 Map+FnOnce->i32, ?3 Into->Ambig)",
            ok,
            4,
            format!(
                "?0={resolved0:?} ({r10a:?}), ?1={resolved1:?} ({r10b:?}), ?2={resolved2:?} ({r10c:?}), ?3_into={r10d:?}"
            ),
        );
    }

    (passed, goals, results)
}
