/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Tests automatic unrolling of promotable local-array loops and silent
//! rejection of ineligible, escaping, mixed-index, and out-of-budget loops.

mod common;

use common::{
    RangeBound, RangeForShape, append_range_for_loop, block, cond_br, func, goto, i1, iconst,
    mir_ctx, ret, u32t,
};
use dialect_mir::ops::{
    MirAddOp, MirAllocaOp, MirArrayElementAddrOp, MirBitXorOp, MirLoadOp, MirLtOp,
    MirNoUnrollHintOp, MirNotOp, MirStoreOp, MirUnrollHintOp,
};
use dialect_mir::types::{MirArrayType, MirPtrType};
use mir_transforms::analyses::loop_info::LoopInfo;
use mir_transforms::unroll::{unroll_annotated_and_automatic_loops, unroll_annotated_loops};
use pliron::context::{Context, Ptr};
use pliron::graph::dominance::DomInfo;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::pass::AnalysisManager;
use pliron::region::Region;
use pliron::r#type::TypeHandle;

/// Append a single-result `dialect-mir` operation to `$block` and return its
/// SSA result value.
macro_rules! append {
    ($ctx:expr, $block:expr, $op:ty, $results:expr, $operands:expr $(,)?) => {{
        let op = Operation::new(
            $ctx,
            <$op>::get_concrete_op_info(),
            $results,
            $operands,
            vec![],
            0,
        );
        op.insert_at_back($block, $ctx);
        op.deref($ctx).get_result(0)
    }};
}

/// How the store index is computed from the loop counter `i` and the
/// function's runtime argument `param`.
#[derive(Clone, Copy)]
enum Index {
    /// `arr[i]`: folds to a constant in every unrolled copy.
    Counter,
    /// `arr[i + 1]`: counter plus constant arithmetic that folds per copy.
    CounterPlusConst,
    /// `arr[0]`: already constant, with no dependence on the loop counter.
    ConstantZero,
    /// `arr[i ^ param]`: computed in the loop, but never becomes constant.
    CounterXorParam,
}

/// Optional loop annotation placed inside the test loop body.
#[derive(Clone, Copy, PartialEq)]
enum Marker {
    /// Unannotated loop eligible for automatic consideration.
    None,
    /// `#[nounroll]` marker opting the loop out of unrolling.
    NoUnroll,
}

/// Extra uses of the local array outside the candidate loop.
#[derive(Clone, Copy, PartialEq)]
enum ExtraUse {
    /// Only the loop body touches the local array.
    None,
    /// Constant-indexed read `arr[0]` after the loop exits.
    ConstantExitRead,
    /// Runtime-indexed read `arr[param]` after the loop exits (blocks SROA).
    RuntimeExitRead,
    /// Pointer to `arr` stored into an output pointer slot (pointer escapes).
    EscapingPointerStore,
}

/// Parameterized 1D loop test case description.
struct Shape {
    /// Constant trip count, or `None` for the runtime argument `param`.
    trip: Option<i64>,
    /// Number of `u32` elements in the local array.
    len: u64,
    /// How the in-loop array index is computed.
    index: Index,
    /// Loop unroll annotation state.
    marker: Marker,
    /// Additional uses of the allocation outside the loop.
    extra_use: ExtraUse,
    /// Extra arithmetic ops per iteration to exercise [`AUTO_UNROLL_MAX_OPS`].
    extra_ops: usize,
}

/// Build a single-function `dialect-mir` module matching `shape`.
fn build(ctx: &mut Context, shape: &Shape) -> (Ptr<Operation>, Ptr<Region>) {
    let u32 = u32t(ctx);
    let i1 = i1(ctx);
    let array: TypeHandle = MirArrayType::get(ctx, u32.into(), shape.len).into();
    let array_ptr: TypeHandle = MirPtrType::get_generic(ctx, array, true).into();
    let array_ptr_slot: TypeHandle = MirPtrType::get_generic(ctx, array_ptr, true).into();
    let elem_ptr: TypeHandle = MirPtrType::get_generic(ctx, u32.into(), true).into();

    let (module, region) = func(ctx, vec![u32.into(), array_ptr_slot], vec![]);
    let preheader = block(ctx, region, vec![u32.into(), array_ptr_slot]);
    let header = block(ctx, region, vec![u32.into()]);
    let latch = block(ctx, region, vec![]);
    let exit = block(ctx, region, vec![]);

    let param = preheader.deref(ctx).get_argument(0);
    let out_slot = preheader.deref(ctx).get_argument(1);
    let arr = append!(ctx, preheader, MirAllocaOp, vec![array_ptr], vec![]);
    let i0 = iconst(ctx, preheader, u32, 0);
    goto(ctx, preheader, header, vec![i0]);

    let i = header.deref(ctx).get_argument(0);
    let n = match shape.trip {
        Some(trip) => iconst(ctx, header, u32, trip),
        None => param,
    };
    let more = append!(ctx, header, MirLtOp, vec![i1.into()], vec![i, n]);
    let done = append!(ctx, header, MirNotOp, vec![i1.into()], vec![more]);
    cond_br(ctx, header, done, exit, latch);

    if shape.marker == Marker::NoUnroll {
        MirNoUnrollHintOp::new(ctx)
            .get_operation()
            .insert_at_back(latch, ctx);
    }
    let idx = match shape.index {
        Index::Counter => i,
        Index::CounterPlusConst => {
            let one = iconst(ctx, latch, u32, 1);
            append!(ctx, latch, MirAddOp, vec![u32.into()], vec![i, one])
        }
        Index::ConstantZero => iconst(ctx, latch, u32, 0),
        Index::CounterXorParam => {
            append!(ctx, latch, MirBitXorOp, vec![u32.into()], vec![i, param])
        }
    };
    let mut val = i;
    let one = iconst(ctx, latch, u32, 1);
    for _ in 0..shape.extra_ops {
        val = append!(ctx, latch, MirAddOp, vec![u32.into()], vec![val, one]);
    }
    let p = append!(
        ctx,
        latch,
        MirArrayElementAddrOp,
        vec![elem_ptr],
        vec![arr, idx],
    );
    Operation::new(
        ctx,
        MirStoreOp::get_concrete_op_info(),
        vec![],
        vec![p, val],
        vec![],
        0,
    )
    .insert_at_back(latch, ctx);

    let next = append!(ctx, latch, MirAddOp, vec![u32.into()], vec![i, one]);
    goto(ctx, latch, header, vec![next]);

    match shape.extra_use {
        ExtraUse::None => {}
        ExtraUse::ConstantExitRead => {
            let zero = iconst(ctx, exit, u32, 0);
            let ep = append!(
                ctx,
                exit,
                MirArrayElementAddrOp,
                vec![elem_ptr],
                vec![arr, zero],
            );
            let _ = append!(ctx, exit, MirLoadOp, vec![u32.into()], vec![ep]);
        }
        ExtraUse::RuntimeExitRead => {
            let ep = append!(
                ctx,
                exit,
                MirArrayElementAddrOp,
                vec![elem_ptr],
                vec![arr, param],
            );
            let _ = append!(ctx, exit, MirLoadOp, vec![u32.into()], vec![ep]);
        }
        ExtraUse::EscapingPointerStore => {
            Operation::new(
                ctx,
                MirStoreOp::get_concrete_op_info(),
                vec![],
                vec![out_slot, arr],
                vec![],
                0,
            )
            .insert_at_back(exit, ctx);
        }
    }
    ret(ctx, exit);
    (module, region)
}

/// Count natural loops currently present in `region`.
fn loop_count(ctx: &Context, region: Ptr<Region>) -> usize {
    let mut dom = DomInfo::default();
    let dt = dom.get_dom_tree(ctx, region);
    LoopInfo::compute(ctx, region, dt).loops().len()
}

/// Count remaining `mir.unroll_hint` operations in `region`.
fn hint_count(ctx: &Context, region: Ptr<Region>) -> usize {
    region
        .deref(ctx)
        .iter(ctx)
        .flat_map(|block| block.deref(ctx).iter(ctx).collect::<Vec<_>>())
        .filter(|&op| Operation::get_op::<MirUnrollHintOp>(op, ctx).is_some())
        .count()
}

/// Build `shape`, run [`unroll_annotated_and_automatic_loops`], and return
/// `(remaining_loops, warning_count)`.
fn run(shape: Shape) -> (usize, usize) {
    let mut ctx = mir_ctx();
    let (module, region) = build(&mut ctx, &shape);
    assert_eq!(loop_count(&ctx, region), 1, "the test loop is built");
    let warnings =
        unroll_annotated_and_automatic_loops(module, &mut ctx, &mut AnalysisManager::default())
            .expect("the pass runs");
    assert_eq!(
        hint_count(&ctx, region),
        0,
        "every planted hint is consumed"
    );
    (loop_count(&ctx, region), warnings.len())
}

/// Default 8-trip counter-indexed small-array shape for positive and mutated
/// negative tests.
fn base_shape() -> Shape {
    Shape {
        trip: Some(8),
        len: 8,
        index: Index::Counter,
        marker: Marker::None,
        extra_use: ExtraUse::ConstantExitRead,
        extra_ops: 0,
    }
}

/// Counter-indexed small local arrays with constant post-loop reads unroll
/// completely with zero warnings.
#[test]
fn a_counter_indexed_small_array_loop_is_unrolled() {
    assert_eq!(run(base_shape()), (0, 0));
    assert_eq!(
        run(Shape {
            extra_use: ExtraUse::None,
            ..base_shape()
        }),
        (0, 0)
    );
    assert_eq!(
        run(Shape {
            index: Index::CounterPlusConst,
            len: 16,
            ..base_shape()
        }),
        (0, 0)
    );
}

/// All nine range loops index one array. Until every iterator exit test
/// is normalized, the remaining runtime index prevents promotion for all nine.
#[test]
fn nine_sibling_range_loops_unroll_together() {
    let mut ctx = mir_ctx();
    let ty = u32t(&mut ctx);
    let array = MirArrayType::get(&mut ctx, ty.into(), 4);
    let array_ptr = MirPtrType::get_generic(&mut ctx, array.into(), true);
    let elem_ptr = MirPtrType::get_generic(&mut ctx, ty.into(), true);
    let (module, region) = func(&mut ctx, vec![], vec![]);
    let mut entry = block(&mut ctx, region, vec![]);
    let arr = append!(&mut ctx, entry, MirAllocaOp, vec![array_ptr.into()], vec![]);
    let shape = RangeForShape::new(RangeBound::Const(0), RangeBound::Const(4));
    for _ in 0..9 {
        let (body, exit, _, i) = append_range_for_loop(&mut ctx, ty, shape, region, entry);
        let term = body.deref(&ctx).get_terminator(&ctx).unwrap();
        let addr = Operation::new(
            &mut ctx,
            MirArrayElementAddrOp::get_concrete_op_info(),
            vec![elem_ptr.into()],
            vec![arr, i],
            vec![],
            0,
        );
        addr.insert_before(&ctx, term);
        let ptr = addr.deref(&ctx).get_result(0);
        Operation::new(
            &mut ctx,
            MirStoreOp::get_concrete_op_info(),
            vec![],
            vec![ptr, i],
            vec![],
            0,
        )
        .insert_before(&ctx, term);
        entry = exit;
    }
    ret(&mut ctx, entry);
    assert_eq!(loop_count(&ctx, region), 9);
    let mut analyses = AnalysisManager::default();
    // Seed a pre-unroll DomInfo entry on the shared manager so unrolling must
    // invalidate it rather than leaving a stale block tree behind.
    let _ = analyses.get_analysis_mut::<pliron::graph::dominance::DomInfo>(module, &ctx);
    let warnings = unroll_annotated_and_automatic_loops(module, &mut ctx, &mut analyses).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(loop_count(&ctx, region), 0);
    assert!(
        analyses
            .try_get_analysis::<pliron::graph::dominance::DomInfo>(module)
            .is_none(),
        "unrolling must invalidate cached dominance after mutating the CFG"
    );
    for block in region.deref(&ctx).iter(&ctx) {
        for op in block.deref(&ctx).iter(&ctx) {
            if Operation::get_op::<MirArrayElementAddrOp>(op, &ctx).is_some() {
                let idx_def = op
                    .deref(&ctx)
                    .get_operand(1)
                    .defining_op()
                    .expect("unrolled array index must have a defining op");
                assert!(
                    Operation::get_op::<dialect_mir::ops::MirConstantOp>(idx_def, &ctx).is_some(),
                    "every unrolled array projection index must fold to a constant"
                );
            }
        }
    }
    let second = unroll_annotated_and_automatic_loops(module, &mut ctx, &mut analyses).unwrap();
    assert!(second.is_empty());
    assert_eq!(loop_count(&ctx, region), 0);
}

/// Runtime trip counts stay rolled silently.
#[test]
fn a_runtime_trip_count_stays_rolled_without_a_warning() {
    assert_eq!(
        run(Shape {
            trip: None,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Non-constant-foldable indices (`i ^ param`) stay rolled silently.
#[test]
fn an_index_that_never_folds_stays_rolled_without_a_warning() {
    assert_eq!(
        run(Shape {
            index: Index::CounterXorParam,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Constant-only indices (`arr[0]`) that do not depend on the loop counter
/// stay rolled.
#[test]
fn a_constant_only_index_without_counter_dependence_stays_rolled() {
    assert_eq!(
        run(Shape {
            index: Index::ConstantZero,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Mixed counter + runtime indexing (`arr[i]` in loop plus `arr[param]` outside)
/// leaves the allocation non-promotable, so the loop stays rolled.
#[test]
fn mixed_runtime_access_outside_loop_keeps_loop_rolled() {
    assert_eq!(
        run(Shape {
            extra_use: ExtraUse::RuntimeExitRead,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Escaping the local array pointer prevents register promotion, so the loop
/// stays rolled.
#[test]
fn escaping_alloca_pointer_keeps_loop_rolled() {
    assert_eq!(
        run(Shape {
            extra_use: ExtraUse::EscapingPointerStore,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Nested `acc[i ^ param][0]` with a dynamic outer projection and constant
/// inner `[0]` must NOT trick automatic unrolling into expanding the loop.
#[test]
fn dynamic_outer_projection_with_constant_inner_index_stays_rolled() {
    let mut ctx = mir_ctx();
    let u32 = u32t(&mut ctx);
    let i1 = i1(&mut ctx);
    let row_ty: TypeHandle = MirArrayType::get(&mut ctx, u32.into(), 4).into();
    let mat_ty: TypeHandle = MirArrayType::get(&mut ctx, row_ty, 8).into();
    let mat_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, mat_ty, true).into();
    let row_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, row_ty, true).into();
    let elem_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, u32.into(), true).into();

    let (module, region) = func(&mut ctx, vec![u32.into()], vec![]);
    let preheader = block(&mut ctx, region, vec![u32.into()]);
    let header = block(&mut ctx, region, vec![u32.into()]);
    let latch = block(&mut ctx, region, vec![]);
    let exit = block(&mut ctx, region, vec![]);

    let param = preheader.deref(&ctx).get_argument(0);
    let mat = append!(&mut ctx, preheader, MirAllocaOp, vec![mat_ptr], vec![]);
    let i0 = iconst(&mut ctx, preheader, u32, 0);
    goto(&mut ctx, preheader, header, vec![i0]);

    let i = header.deref(&ctx).get_argument(0);
    let eight = iconst(&mut ctx, header, u32, 8);
    let more = append!(&mut ctx, header, MirLtOp, vec![i1.into()], vec![i, eight]);
    let done = append!(&mut ctx, header, MirNotOp, vec![i1.into()], vec![more]);
    cond_br(&mut ctx, header, done, exit, latch);

    let dyn_outer = append!(
        &mut ctx,
        latch,
        MirBitXorOp,
        vec![u32.into()],
        vec![i, param]
    );
    let row = append!(
        &mut ctx,
        latch,
        MirArrayElementAddrOp,
        vec![row_ptr],
        vec![mat, dyn_outer]
    );
    let zero = iconst(&mut ctx, latch, u32, 0);
    let elem = append!(
        &mut ctx,
        latch,
        MirArrayElementAddrOp,
        vec![elem_ptr],
        vec![row, zero]
    );
    Operation::new(
        &mut ctx,
        MirStoreOp::get_concrete_op_info(),
        vec![],
        vec![elem, i],
        vec![],
        0,
    )
    .insert_at_back(latch, &ctx);

    let one = iconst(&mut ctx, latch, u32, 1);
    let next = append!(&mut ctx, latch, MirAddOp, vec![u32.into()], vec![i, one]);
    goto(&mut ctx, latch, header, vec![next]);
    ret(&mut ctx, exit);

    let warnings =
        unroll_annotated_and_automatic_loops(module, &mut ctx, &mut AnalysisManager::default())
            .expect("the pass runs");
    assert_eq!((loop_count(&ctx, region), warnings.len()), (1, 0));
}

/// A 2D constant-trip loop nest (`4 x 4`) indexing `acc[m][n]` unrolls both
/// inner and outer loops iteratively, whereas a runtime outer trip (`param x 4`)
/// leaves both loops rolled because `acc` cannot be promoted.
#[test]
fn nested_2d_local_array_unrolls_when_both_bounds_are_constant_and_skips_runtime_outer() {
    for (outer_trip, expected_loops) in [(Some(4i64), 0usize), (None, 2usize)] {
        let mut ctx = mir_ctx();
        let u32 = u32t(&mut ctx);
        let i1 = i1(&mut ctx);
        let row_ty: TypeHandle = MirArrayType::get(&mut ctx, u32.into(), 4).into();
        let mat_ty: TypeHandle = MirArrayType::get(&mut ctx, row_ty, 4).into();
        let mat_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, mat_ty, true).into();
        let row_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, row_ty, true).into();
        let elem_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, u32.into(), true).into();

        let (module, region) = func(&mut ctx, vec![u32.into()], vec![]);
        let entry = block(&mut ctx, region, vec![u32.into()]);
        let outer_hdr = block(&mut ctx, region, vec![u32.into()]);
        let inner_pre = block(&mut ctx, region, vec![]);
        let inner_hdr = block(&mut ctx, region, vec![u32.into()]);
        let inner_body = block(&mut ctx, region, vec![]);
        let outer_latch = block(&mut ctx, region, vec![]);
        let exit = block(&mut ctx, region, vec![]);

        let param = entry.deref(&ctx).get_argument(0);
        let mat = append!(&mut ctx, entry, MirAllocaOp, vec![mat_ptr], vec![]);
        let m0 = iconst(&mut ctx, entry, u32, 0);
        goto(&mut ctx, entry, outer_hdr, vec![m0]);

        let m = outer_hdr.deref(&ctx).get_argument(0);
        let m_end = match outer_trip {
            Some(c) => iconst(&mut ctx, outer_hdr, u32, c),
            None => param,
        };
        let m_more = append!(
            &mut ctx,
            outer_hdr,
            MirLtOp,
            vec![i1.into()],
            vec![m, m_end]
        );
        let m_done = append!(&mut ctx, outer_hdr, MirNotOp, vec![i1.into()], vec![m_more]);
        cond_br(&mut ctx, outer_hdr, m_done, exit, inner_pre);

        let n0 = iconst(&mut ctx, inner_pre, u32, 0);
        goto(&mut ctx, inner_pre, inner_hdr, vec![n0]);

        let n = inner_hdr.deref(&ctx).get_argument(0);
        let n_end = iconst(&mut ctx, inner_hdr, u32, 4);
        let n_more = append!(
            &mut ctx,
            inner_hdr,
            MirLtOp,
            vec![i1.into()],
            vec![n, n_end]
        );
        let n_done = append!(&mut ctx, inner_hdr, MirNotOp, vec![i1.into()], vec![n_more]);
        cond_br(&mut ctx, inner_hdr, n_done, outer_latch, inner_body);

        let row = append!(
            &mut ctx,
            inner_body,
            MirArrayElementAddrOp,
            vec![row_ptr],
            vec![mat, m]
        );
        let elem = append!(
            &mut ctx,
            inner_body,
            MirArrayElementAddrOp,
            vec![elem_ptr],
            vec![row, n]
        );
        Operation::new(
            &mut ctx,
            MirStoreOp::get_concrete_op_info(),
            vec![],
            vec![elem, n],
            vec![],
            0,
        )
        .insert_at_back(inner_body, &ctx);
        let one_n = iconst(&mut ctx, inner_body, u32, 1);
        let next_n = append!(
            &mut ctx,
            inner_body,
            MirAddOp,
            vec![u32.into()],
            vec![n, one_n]
        );
        goto(&mut ctx, inner_body, inner_hdr, vec![next_n]);

        let one_m = iconst(&mut ctx, outer_latch, u32, 1);
        let next_m = append!(
            &mut ctx,
            outer_latch,
            MirAddOp,
            vec![u32.into()],
            vec![m, one_m]
        );
        goto(&mut ctx, outer_latch, outer_hdr, vec![next_m]);
        ret(&mut ctx, exit);

        assert_eq!(loop_count(&ctx, region), 2);
        let warnings =
            unroll_annotated_and_automatic_loops(module, &mut ctx, &mut AnalysisManager::default())
                .expect("the pass runs");
        assert_eq!(
            (loop_count(&ctx, region), warnings.len()),
            (expected_loops, 0)
        );
    }
}

/// Arrays exceeding [`AUTO_UNROLL_MAX_ARRAY_BYTES`] stay rolled.
#[test]
fn an_array_over_the_byte_limit_stays_rolled() {
    let len = mir_transforms::auto_unroll::AUTO_UNROLL_MAX_ARRAY_BYTES / 4 + 1;
    assert_eq!(
        run(Shape {
            len,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Trip counts exceeding [`AUTO_UNROLL_MAX_COPIES`] stay rolled.
#[test]
fn a_trip_count_over_the_copy_limit_stays_rolled() {
    let trip = mir_transforms::auto_unroll::AUTO_UNROLL_MAX_COPIES as i64 + 1;
    assert_eq!(
        run(Shape {
            trip: Some(trip),
            len: 128,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// Loop bodies whose cloned operation count exceeds [`AUTO_UNROLL_MAX_OPS`]
/// stay rolled without warnings.
#[test]
fn a_loop_over_the_operation_budget_stays_rolled() {
    assert_eq!(
        run(Shape {
            trip: Some(16),
            extra_ops: 300,
            ..base_shape()
        }),
        (1, 0)
    );
}

/// `#[nounroll]` keeps an otherwise-eligible loop rolled.
#[test]
fn nounroll_opts_a_loop_out() {
    let left = run(Shape {
        marker: Marker::NoUnroll,
        ..base_shape()
    });
    assert_eq!(left.0, 1, "#[nounroll] keeps the loop rolled");
}

/// [`unroll_annotated_loops`] leaves unannotated loops untouched.
#[test]
fn the_annotation_only_entry_point_does_not_unroll_automatically() {
    let mut ctx = mir_ctx();
    let (module, region) = build(&mut ctx, &base_shape());
    let warnings = unroll_annotated_loops(module, &mut ctx, &mut AnalysisManager::default())
        .expect("the pass runs");
    assert_eq!((loop_count(&ctx, region), warnings.len()), (1, 0));
}
