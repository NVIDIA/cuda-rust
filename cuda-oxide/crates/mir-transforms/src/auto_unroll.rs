/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Automatic full unrolling of constant-trip loops that promote a small local
//! array to registers.
//!
//! ```text
//! BEFORE (rolled at opt -O2 -> 128 B .local stack frame):
//!   let mut acc = [[0f32; 4]; 8];
//!   for n in 0..8 { acc[n] = mma(acc[n], a, b[n]); }
//!
//! AFTER (unrolled in mir-transforms -> constant indices -> 0 B .local):
//!   acc[0] = mma(acc[0], a, b[0]);
//!   ...
//!   acc[7] = mma(acc[7], a, b[7]);
//! ```
//!
//! `mem2reg` and LLVM's SROA can promote a function-local `mir.alloca` to
//! registers only when every element address resolves to a compile-time
//! constant. At `opt -O2`, LLVM's loop-unroll cost threshold (`150`) frequently
//! leaves short accumulator loops rolled, demoting the array to `.local` memory
//! (NVIDIA/cuda-rust#1815).
//!
//! This module proves when unrolling an unannotated innermost loop (and any
//! enclosing or sibling constant-trip loops that index the same allocation)
//! turns **every** access to a small local numeric array (`<= 512` bytes) into
//! a non-escaping, constant-indexed load or store:
//!
//! - The loop has no `#[unroll]` or `#[nounroll]` annotation, has a constant
//!   trip count of at most [`AUTO_UNROLL_MAX_COPIES`], and clones at most
//!   [`AUTO_UNROLL_MAX_OPS`] operations.
//! - At least one `mir.array_element_addr` inside the loop computes its index
//!   from the loop's induction variable (plus constants or enclosing
//!   constant-trip loop counters), not from a constant alone.
//! - **Whole-allocation promotion check**: every transitive use of the root
//!   `mir.alloca` across the function is a non-volatile `mir.load`, non-volatile
//!   destination `mir.store`, storage-lifetime marker, or field/element/cast
//!   projection whose array indices fold to constants once eligible constant-trip
//!   loops unroll (with nested loop trip products bounded by
//!   [`AUTO_UNROLL_MAX_COPIES`]). If any runtime-indexed access or pointer escape
//!   would keep the array in `.local` anyway, the loop is left rolled.
//!
//! Discovery runs iteratively from the inside out so multi-dimensional register
//! tiles (`for m in 0..4 { for n in 0..4 { acc[m][n] = ... } }`) unroll both
//! inner `n` and outer `m`. Loops that fail any check stay rolled silently.
//! `#[nounroll]` opts out a single loop, and `BackendOptions::no_auto_unroll`
//! (`CUDA_OXIDE_NO_AUTO_UNROLL`) disables automatic unrolling for a build.

use dialect_mir::attributes::MirCastKindAttr;
use dialect_mir::ops::aggregate::{MirArrayElementAddrOp, MirExtractFieldOp, MirFieldAddrOp};
use dialect_mir::ops::arithmetic::{
    MirAddOp, MirBitAndOp, MirBitOrOp, MirBitXorOp, MirCheckedAddOp, MirCheckedMulOp,
    MirCheckedSubOp, MirDivOp, MirMulOp, MirRemOp, MirShlOp, MirShrOp, MirSubOp,
};
use dialect_mir::ops::cast::MirCastOp;
use dialect_mir::ops::constants::MirConstantOp;
use dialect_mir::ops::control_flow::{MirNoUnrollHintOp, MirUnrollHintOp};
use dialect_mir::ops::memory::{MirAllocaOp, MirLoadOp, MirStoreOp};
use dialect_mir::ops::{MirStorageDeadOp, MirStorageLiveOp};
use dialect_mir::types::{MirArrayType, MirFP16Type, MirPtrType};
use pliron::basic_block::BasicBlock;
use pliron::builtin::types::{FP32Type, FP64Type, IntegerType};
use pliron::context::{Context, Ptr};
use pliron::graph::dominance::DomInfo;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::opts::simplify_cfg::simplify_cfg;
use pliron::pass::AnalysisManager;
use pliron::region::Region;
use pliron::result::Result;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::analyses::induction::{self, LoopRecurrences};
use crate::analyses::loop_info::LoopInfo;
use crate::canonicalize::{
    CanonicalizeOutcome, fold_branches_to_unreachable, hoist_header_constants,
    thread_iterator_exit_test,
};
use crate::unroll::collect_functions;

/// Largest local array, in bytes, whose loop is unrolled automatically.
///
/// Half of the 255 32-bit registers a thread can address (`128` 32-bit words),
/// large enough for typical per-thread `mma.sync` accumulator tiles (`8 x 4`
/// `f32` = 128 B, `4 x 4 x 4` `f32` = 256 B, `16 x 8` `f32` = 512 B).
pub const AUTO_UNROLL_MAX_ARRAY_BYTES: u64 = 512;

/// Maximum body copies automatic unrolling may create for one loop or nested
/// local-array loop nest.
pub const AUTO_UNROLL_MAX_COPIES: u64 = 64;

/// Maximum operations automatic unrolling may clone (`copies * body_ops`).
///
/// Kept far below the explicit `#[unroll]` limit (`65,536`) so automatic
/// unrolling only expands compact register-tile loops.
pub const AUTO_UNROLL_MAX_OPS: u64 = 4_096;

/// Environment variable name read at the `BackendOptions::from_env` boundary to
/// disable automatic local-array unrolling for a build.
pub const NO_AUTO_UNROLL_ENV: &str = "CUDA_OXIDE_NO_AUTO_UNROLL";

/// Precomputed induction variable, constant trip count, and operation count for
/// one unrollable constant-trip loop in a function.
#[derive(Clone, Copy)]
struct EligibleLoop {
    /// Primary counter block argument on the loop header.
    iv: Value,
    /// Exact constant trip count (`<= AUTO_UNROLL_MAX_COPIES`).
    trip: u64,
    /// Number of operations currently inside the loop's blocks.
    ops: u64,
}

/// Fast pre-filter returning `true` only when `func_op` contains both a small
/// numeric `mir.alloca` and a `mir.array_element_addr` operation.
///
/// Functions without both operations cannot contain an automatic-unroll
/// candidate and are left byte-for-byte untouched.
pub(crate) fn has_potential_candidate(ctx: &Context, func_op: Ptr<Operation>) -> bool {
    let region = func_op.deref(ctx).get_region(0);
    let mut has_small_alloca = false;
    let mut has_elem_addr = false;
    for block in region.deref(ctx).iter(ctx) {
        for op in block.deref(ctx).iter(ctx) {
            if let Some(alloca) = Operation::get_op::<MirAllocaOp>(op, ctx)
                && byte_size(ctx, alloca.pointee_type(ctx), 0)
                    .is_some_and(|bytes| bytes <= AUTO_UNROLL_MAX_ARRAY_BYTES)
            {
                has_small_alloca = true;
            } else if Operation::get_op::<MirArrayElementAddrOp>(op, ctx).is_some() {
                has_elem_addr = true;
            }
            if has_small_alloca && has_elem_addr {
                return true;
            }
        }
    }
    false
}

/// Normalize range `for` loop exit tests in `func_op` so `induction::analyze`
/// can see constant trip counts and header counters on enclosing and sibling
/// range loops before planting automatic unroll hints.
pub(crate) fn normalize_candidate_range_loops(
    func_op: Ptr<Operation>,
    module: Ptr<Operation>,
    ctx: &mut Context,
    function_changed: &mut bool,
    changed: &mut bool,
) -> Result<()> {
    let region = func_op.deref(ctx).get_region(0);
    let mut info = compute_loop_info(module, region, ctx)?;
    // A CFG rewrite ends the round, and a checked range step can take a
    // separate round before its exit test can be threaded. Allow eight
    // rounds per original loop so siblings don't share a fixed limit.
    let max_rounds = info.loops().len().saturating_mul(8);
    for _ in 0..max_rounds {
        let mut order: Vec<usize> = (0..info.loops().len()).collect();
        order.sort_by_key(|&id| info.loops()[id].blocks.len());
        let mut step_changed = false;
        for loop_id in order {
            if has_nounroll_or_partial_hint(ctx, &info.loops()[loop_id].blocks) {
                continue;
            }
            if let Some(ph) = info.preheader(ctx, region, loop_id)
                && hoist_header_constants(ctx, &info, loop_id, ph)
            {
                step_changed = true;
            }
            if matches!(
                thread_iterator_exit_test(ctx, &info, loop_id),
                CanonicalizeOutcome::Changed
            ) {
                step_changed = true;
                break;
            }
            if fold_branches_to_unreachable(ctx, &info.loops()[loop_id].blocks) {
                step_changed = true;
                break;
            }
        }
        if !step_changed {
            break;
        }
        *function_changed = true;
        *changed = true;
        simplify_cfg(func_op, ctx)?;
        info = compute_loop_info(module, region, ctx)?;
    }
    Ok(())
}

/// Plant a full-unroll hint in every qualifying innermost loop across `module`
/// and return the planted hint operations.
pub fn plant_auto_unroll_hints(
    module: Ptr<Operation>,
    ctx: &mut Context,
) -> Result<FxHashSet<Ptr<Operation>>> {
    let mut planted = FxHashSet::default();
    let skipped = FxHashSet::default();
    for func_op in collect_functions(module, ctx) {
        if !has_potential_candidate(ctx, func_op) {
            continue;
        }
        plant_in_function(func_op, module, ctx, &skipped, &mut planted)?;
    }
    Ok(planted)
}

/// Plant full-unroll hints in qualifying innermost loops of `func_op`, skipping
/// any loop header already recorded in `skipped_headers`.
pub(crate) fn plant_in_function(
    func_op: Ptr<Operation>,
    module: Ptr<Operation>,
    ctx: &mut Context,
    skipped_headers: &FxHashSet<Ptr<BasicBlock>>,
    planted: &mut FxHashSet<Ptr<Operation>>,
) -> Result<usize> {
    let region = func_op.deref(ctx).get_region(0);
    let info = compute_loop_info(module, region, ctx)?;
    let eligible = collect_eligible_loops(ctx, region, &info, None);
    let mut sites = Vec::new();
    for (loop_id, lp) in info.loops().iter().enumerate() {
        if !lp.children.is_empty()
            || skipped_headers.contains(&lp.header)
            || has_any_unroll_annotation(ctx, &lp.blocks)
            || !eligible.contains_key(&loop_id)
        {
            continue;
        }
        if let Some(site) = find_promotable_access_site(ctx, &info, &eligible, loop_id) {
            sites.push(site);
        }
    }
    let count = sites.len();
    for site in sites {
        let hint = MirUnrollHintOp::new(ctx, 0).get_operation();
        hint.insert_before(ctx, site);
        planted.insert(hint);
    }
    Ok(count)
}

/// Verify after loop normalization that unrolling `loop_id` stays within budget
/// and promotes at least one local numeric array whose every access across the
/// function resolves to a constant index.
pub(crate) fn check(
    ctx: &Context,
    info: &LoopInfo,
    loop_id: usize,
    rec: &LoopRecurrences,
) -> std::result::Result<(), String> {
    let lp = &info.loops()[loop_id];
    let trip = rec
        .trip_count
        .ok_or("the trip count is not a compile-time constant")?;
    if trip > AUTO_UNROLL_MAX_COPIES {
        return Err(format!(
            "{trip} iterations exceed the automatic limit of {AUTO_UNROLL_MAX_COPIES}"
        ));
    }
    let iv_index = rec.primary_iv.ok_or("no loop counter was found")?;
    let iv = lp.header.deref(ctx).get_argument(iv_index);
    let mut ops_per_copy = 0u64;
    for &block in &lp.blocks {
        ops_per_copy += block.deref(ctx).iter(ctx).count() as u64;
    }
    let total = ops_per_copy.saturating_mul(trip);
    if total > AUTO_UNROLL_MAX_OPS {
        return Err(format!(
            "unrolling would clone {total} operations; the automatic limit is {AUTO_UNROLL_MAX_OPS}"
        ));
    }
    let Some(region) = lp.header.deref(ctx).get_parent_region() else {
        return Err("loop header has no parent region".into());
    };
    let current = EligibleLoop {
        iv,
        trip,
        ops: ops_per_copy,
    };
    let eligible = collect_eligible_loops(ctx, region, info, Some((loop_id, current)));
    if find_promotable_access_site(ctx, info, &eligible, loop_id).is_none() {
        return Err("no small local array is fully promotable to constant-indexed accesses".into());
    }
    Ok(())
}

/// Compute dominance and natural loops for `region`.
fn compute_loop_info(
    module: Ptr<Operation>,
    region: Ptr<Region>,
    ctx: &mut Context,
) -> Result<LoopInfo> {
    let mut analyses = AnalysisManager::default();
    let mut dom_info = analyses.get_analysis_mut::<DomInfo>(module, ctx)?;
    let dom = dom_info.get_dom_tree(ctx, region);
    Ok(LoopInfo::compute(ctx, region, dom))
}

/// Gather all constant-trip loops in `info` that carry no `#[nounroll]` or
/// partial-unroll annotation and fit within [`AUTO_UNROLL_MAX_COPIES`] and
/// [`AUTO_UNROLL_MAX_OPS`].
fn collect_eligible_loops(
    ctx: &Context,
    region: Ptr<Region>,
    info: &LoopInfo,
    override_current: Option<(usize, EligibleLoop)>,
) -> FxHashMap<usize, EligibleLoop> {
    let mut map = FxHashMap::default();
    for (lid, lp) in info.loops().iter().enumerate() {
        if let Some((cur_id, cur)) = override_current
            && lid == cur_id
        {
            map.insert(lid, cur);
            continue;
        }
        if has_nounroll_or_partial_hint(ctx, &lp.blocks) {
            continue;
        }
        let Some(ph) = info.preheader(ctx, region, lid) else {
            continue;
        };
        let rec = induction::analyze(ctx, info, lid, ph);
        let (Some(trip), Some(iv_idx)) = (rec.trip_count, rec.primary_iv) else {
            continue;
        };
        if trip > AUTO_UNROLL_MAX_COPIES {
            continue;
        }
        let ops: u64 = lp
            .blocks
            .iter()
            .map(|b| b.deref(ctx).iter(ctx).count() as u64)
            .sum();
        if ops.saturating_mul(trip) > AUTO_UNROLL_MAX_OPS {
            continue;
        }
        let iv = lp.header.deref(ctx).get_argument(iv_idx);
        map.insert(lid, EligibleLoop { iv, trip, ops });
    }
    map
}

/// Return `true` when `blocks` contain any `mir.unroll_hint` or
/// `mir.nounroll_hint`.
fn has_any_unroll_annotation(ctx: &Context, blocks: &FxHashSet<Ptr<BasicBlock>>) -> bool {
    blocks.iter().any(|block| {
        block.deref(ctx).iter(ctx).any(|op| {
            Operation::get_op::<MirUnrollHintOp>(op, ctx).is_some()
                || Operation::get_op::<MirNoUnrollHintOp>(op, ctx).is_some()
        })
    })
}

/// Return `true` when `blocks` directly carry `#[nounroll]` or partial
/// `#[unroll(N)]` (`factor != 0`), preventing full unrolling of that loop.
fn has_nounroll_or_partial_hint(ctx: &Context, blocks: &FxHashSet<Ptr<BasicBlock>>) -> bool {
    blocks.iter().any(|block| {
        block.deref(ctx).iter(ctx).any(|op| {
            Operation::get_op::<MirNoUnrollHintOp>(op, ctx).is_some()
                || Operation::get_op::<MirUnrollHintOp>(op, ctx)
                    .is_some_and(|hint| hint.factor(ctx) != 0)
        })
    })
}

/// Find the first `mir.array_element_addr` in `loop_id` whose root `mir.alloca`
/// is small, driven by `loop_id`'s counter, and fully promotable across all
/// uses in the function.
fn find_promotable_access_site(
    ctx: &Context,
    info: &LoopInfo,
    eligible: &FxHashMap<usize, EligibleLoop>,
    loop_id: usize,
) -> Option<Ptr<Operation>> {
    let blocks = &info.loops()[loop_id].blocks;
    let first_block = *blocks.iter().next()?;
    let region = first_block.deref(ctx).get_parent_region()?;
    let mut checked_allocas = FxHashMap::default();

    for block in region.deref(ctx).iter(ctx) {
        if !blocks.contains(&block) {
            continue;
        }
        for op in block.deref(ctx).iter(ctx) {
            if Operation::get_op::<MirArrayElementAddrOp>(op, ctx).is_none() {
                continue;
            }
            let base = op.deref(ctx).get_operand(0);
            let Some(alloca_op) = root_small_alloca(ctx, base) else {
                continue;
            };
            let promotable = *checked_allocas.entry(alloca_op).or_insert_with(|| {
                alloca_promotes_via_loop(ctx, alloca_op, info, eligible, loop_id)
            });
            if promotable {
                return Some(op);
            }
        }
    }
    None
}

/// Walk `ptr` back through `mir.array_element_addr`, `mir.field_addr`, and
/// pointee-preserving pointer casts to a `mir.alloca` of at most
/// [`AUTO_UNROLL_MAX_ARRAY_BYTES`] bytes.
fn root_small_alloca(ctx: &Context, mut ptr: Value) -> Option<Ptr<Operation>> {
    for _ in 0..8 {
        let def = ptr.defining_op()?;
        if let Some(alloca) = Operation::get_op::<MirAllocaOp>(def, ctx) {
            let bytes = byte_size(ctx, alloca.pointee_type(ctx), 0)?;
            return (bytes <= AUTO_UNROLL_MAX_ARRAY_BYTES).then_some(def);
        }
        if Operation::get_op::<MirArrayElementAddrOp>(def, ctx).is_none()
            && Operation::get_op::<MirFieldAddrOp>(def, ctx).is_none()
            && !is_same_pointee_ptr_cast(ctx, def)
        {
            return None;
        }
        ptr = def.deref(ctx).get_operand(0);
    }
    None
}

/// Check that every transitive use of `alloca_op` in the function is a
/// non-escaping load/store whose array indices fold to constants once eligible
/// constant-trip loops unroll, and that at least one index inside `target_loop`
/// strictly depends on `target_loop`'s induction variable.
fn alloca_promotes_via_loop(
    ctx: &Context,
    alloca_op: Ptr<Operation>,
    info: &LoopInfo,
    eligible: &FxHashMap<usize, EligibleLoop>,
    target_loop: usize,
) -> bool {
    let target_blocks = &info.loops()[target_loop].blocks;
    let root = alloca_op.deref(ctx).get_result(0);
    let mut stack: Vec<(Value, u32, FxHashSet<usize>)> = vec![(root, 0, FxHashSet::default())];
    let mut visited_uses = 0usize;
    let mut drives_target_iv = false;

    while let Some((ptr_val, depth, chain_loops)) = stack.pop() {
        if depth > 8 {
            return false;
        }
        for use_ref in ptr_val.uses(ctx) {
            visited_uses += 1;
            if visited_uses > 512 || use_ref.find_index(ctx) != 0 {
                return false;
            }
            let user = use_ref.user_op();
            if let Some(load) = Operation::get_op::<MirLoadOp>(user, ctx) {
                if load.is_volatile(ctx) {
                    return false;
                }
            } else if let Some(store) = Operation::get_op::<MirStoreOp>(user, ctx) {
                if store.is_volatile(ctx) {
                    return false;
                }
            } else if Operation::get_op::<MirStorageLiveOp>(user, ctx).is_some()
                || Operation::get_op::<MirStorageDeadOp>(user, ctx).is_some()
            {
                continue;
            } else if Operation::get_op::<MirFieldAddrOp>(user, ctx).is_some()
                || is_same_pointee_ptr_cast(ctx, user)
            {
                stack.push((
                    user.deref(ctx).get_result(0),
                    depth + 1,
                    chain_loops.clone(),
                ));
            } else if Operation::get_op::<MirArrayElementAddrOp>(user, ctx).is_some() {
                let Some(user_block) = user.deref(ctx).get_parent_block() else {
                    return false;
                };
                let idx = user.deref(ctx).get_operand(1);
                let mut idx_loops = FxHashSet::default();
                if !trace_foldable_index(ctx, idx, user_block, info, eligible, 0, &mut idx_loops) {
                    return false;
                }
                if target_blocks.contains(&user_block) && idx_loops.contains(&target_loop) {
                    drives_target_iv = true;
                }
                let mut next_chain = chain_loops.clone();
                next_chain.extend(idx_loops);
                if !nested_budget_ok(&next_chain, info, eligible) {
                    return false;
                }
                stack.push((user.deref(ctx).get_result(0), depth + 1, next_chain));
            } else {
                return false;
            }
        }
    }
    drives_target_iv
}

/// Verify that the combined trip product and estimated unrolled operation count
/// across all nested loops indexing a multi-dimensional access stay within the
/// automatic limits.
fn nested_budget_ok(
    chain_loops: &FxHashSet<usize>,
    info: &LoopInfo,
    eligible: &FxHashMap<usize, EligibleLoop>,
) -> bool {
    let mut combined_trips = 1u64;
    let mut outermost: Option<(usize, usize)> = None;
    for &lid in chain_loops {
        let Some(entry) = eligible.get(&lid) else {
            return false;
        };
        combined_trips = combined_trips.saturating_mul(entry.trip);
        if combined_trips > AUTO_UNROLL_MAX_COPIES {
            return false;
        }
        let body_len = info.loops()[lid].blocks.len();
        if outermost.is_none_or(|(_, best_len)| body_len > best_len) {
            outermost = Some((lid, body_len));
        }
    }
    if let Some((outer_id, _)) = outermost
        && let Some(outer) = eligible.get(&outer_id)
        && outer.ops.saturating_mul(combined_trips) > AUTO_UNROLL_MAX_OPS
    {
        return false;
    }
    true
}

/// Return `true` when `op` is a `MirCastOp` (`PtrToPtr`) that preserves pointee
/// type and address space (such as reborrowing a local array slot).
fn is_same_pointee_ptr_cast(ctx: &Context, op: Ptr<Operation>) -> bool {
    let Some(cast) = Operation::get_op::<MirCastOp>(op, ctx) else {
        return false;
    };
    if !cast
        .get_attr_cast_kind(ctx)
        .is_some_and(|kind| matches!(*kind, MirCastKindAttr::PtrToPtr))
    {
        return false;
    }
    let src_ty = op.deref(ctx).get_operand(0).get_type(ctx);
    let dst_ty = op.deref(ctx).get_result(0).get_type(ctx);
    let (src_ref, dst_ref) = (src_ty.deref(ctx), dst_ty.deref(ctx));
    let (Some(src_ptr), Some(dst_ptr)) = (
        src_ref.downcast_ref::<MirPtrType>(),
        dst_ref.downcast_ref::<MirPtrType>(),
    ) else {
        return false;
    };
    src_ptr.pointee == dst_ptr.pointee && src_ptr.address_space == dst_ptr.address_space
}

/// Return `true` when `op` is an integer-to-integer `MirCastOp` that `sccp` can
/// constant-fold once its operand becomes a constant.
fn is_int_to_int_cast(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::get_op::<MirCastOp>(op, ctx).is_some_and(|cast| {
        cast.get_attr_cast_kind(ctx)
            .is_some_and(|kind| matches!(*kind, MirCastKindAttr::IntToInt))
    })
}

/// Return the byte size of a scalar integer/float or fixed-size array of such
/// elements, or `None` for any other type.
fn byte_size(ctx: &Context, ty: TypeHandle, depth: u32) -> Option<u64> {
    if depth > 8 {
        return None;
    }
    let ty_ref = ty.deref(ctx);
    if let Some(array) = ty_ref.downcast_ref::<MirArrayType>() {
        let (element, len) = (array.element_type(), array.size());
        drop(ty_ref);
        return byte_size(ctx, element, depth + 1)?.checked_mul(len);
    }
    if let Some(int) = ty_ref.downcast_ref::<IntegerType>() {
        return Some(u64::from(int.width()).div_ceil(8));
    }
    if ty_ref.downcast_ref::<FP32Type>().is_some() {
        return Some(4);
    }
    if ty_ref.downcast_ref::<FP64Type>().is_some() {
        return Some(8);
    }
    if ty_ref.downcast_ref::<MirFP16Type>().is_some() {
        return Some(2);
    }
    None
}

/// Recursively verify that `v` folds to a compile-time constant from constants
/// and the primary counters of eligible enclosing loops at `access_block`,
/// recording every loop counter `v` depends on in `used_loops`.
fn trace_foldable_index(
    ctx: &Context,
    v: Value,
    access_block: Ptr<BasicBlock>,
    info: &LoopInfo,
    eligible: &FxHashMap<usize, EligibleLoop>,
    depth: u32,
    used_loops: &mut FxHashSet<usize>,
) -> bool {
    if depth > 16 {
        return false;
    }
    if let Some((&lid, _)) = eligible
        .iter()
        .find(|&(&lid, entry)| entry.iv == v && info.loops()[lid].blocks.contains(&access_block))
    {
        used_loops.insert(lid);
        return true;
    }
    let Some(def) = v.defining_op() else {
        return false;
    };
    if Operation::get_op::<MirConstantOp>(def, ctx).is_some() {
        return true;
    }
    let foldable = Operation::get_op::<MirAddOp>(def, ctx).is_some()
        || Operation::get_op::<MirSubOp>(def, ctx).is_some()
        || Operation::get_op::<MirMulOp>(def, ctx).is_some()
        || Operation::get_op::<MirDivOp>(def, ctx).is_some()
        || Operation::get_op::<MirRemOp>(def, ctx).is_some()
        || Operation::get_op::<MirCheckedAddOp>(def, ctx).is_some()
        || Operation::get_op::<MirCheckedSubOp>(def, ctx).is_some()
        || Operation::get_op::<MirCheckedMulOp>(def, ctx).is_some()
        || Operation::get_op::<MirShlOp>(def, ctx).is_some()
        || Operation::get_op::<MirShrOp>(def, ctx).is_some()
        || Operation::get_op::<MirBitAndOp>(def, ctx).is_some()
        || Operation::get_op::<MirBitOrOp>(def, ctx).is_some()
        || Operation::get_op::<MirBitXorOp>(def, ctx).is_some()
        || is_int_to_int_cast(ctx, def)
        || Operation::get_op::<MirExtractFieldOp>(def, ctx).is_some();
    if !foldable {
        return false;
    }
    let operands: Vec<Value> = def.deref(ctx).operands().collect();
    operands.into_iter().all(|operand| {
        trace_foldable_index(
            ctx,
            operand,
            access_block,
            info,
            eligible,
            depth + 1,
            used_loops,
        )
    })
}
