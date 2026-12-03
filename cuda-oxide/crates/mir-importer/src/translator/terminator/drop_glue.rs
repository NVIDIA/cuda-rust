/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Drop glue analysis and emission for device code.
//!
//! This module provides two capabilities:
//!
//! 1. **No-op analysis** ([`drop_glue_is_noop`]): a conservative static proof
//!    that dropping a value does nothing observable and returns, allowing
//!    the `Drop` terminator to be lowered as a plain branch (fast path).
//!
//! 2. **Drop glue emission** (`emit_drop_glue`): when the no-op proof fails,
//!    emits a device-side call to the monomorphized `drop_in_place::<T>`
//!    function, which the collector has already gathered for translation.
//!
//! # No-op analysis
//!
//! rustc keeps a MIR `Drop` terminator for any type whose destructor
//! *might* do something. That includes types whose destructor turns out
//! to do nothing once generics are filled in. The motivating case is
//! `for x in arr` over a by-value array `[u32; 4]`: the loop iterates a
//! `core::array::IntoIter<u32, 4>`, whose destructor drops the
//! not-yet-yielded elements by calling `drop_in_place` on the "alive"
//! sub-slice of its element buffer. For `T = u32` the elements have no
//! destructor, so `drop_in_place::<[u32]>` resolves to rustc's empty
//! drop shim and the whole chain does nothing at runtime: it only
//! shuffles index values between local variables on the way to the
//! empty shim. The same holds for any element type without drop glue,
//! including plain `Copy` structs.
//!
//! What counts as "nothing observable":
//!
//! - Statements that exist only for analysis or storage bookkeeping
//!   (`StorageLive`, `Nop`, coverage markers, ...).
//! - Writes that stay inside the glue's own stack frame, i.e. the
//!   destination is a local variable and not a pointer dereference.
//!   Such writes die when the function returns.
//! - Calls and nested drops whose target passes this same check.
//!
//! Anything else (writes through pointers, asserts, inline asm, calls we
//! cannot resolve or whose body we cannot see) fails the proof.
//!
//! The proof also requires the glue to return. A reachable control-flow
//! cycle, or a call back into an instance that is already under proof,
//! fails it even when every statement is harmless: erasing a call that
//! may never return would let the code after the drop execute.
//!
//! The walk follows constant `switchInt` discriminants, so branches that
//! the compiler has already folded shut (for example checks behind the
//! `UbChecks` flag, which is off for device builds) do not have to be
//! proven; only code that can actually execute does.
//!
//! # Drop glue emission
//!
//! When the no-op proof fails, the type has an effectful destructor that
//! must actually run. `emit_drop_glue` resolves the monomorphized
//! `drop_in_place::<T>` instance, obtains its mangled symbol name (which
//! the collector uses as the export name for the translated device
//! function), and emits a `mir.call` passing the dropped place's address
//! as the sole `*mut T` argument.
//!
//! # Device-side destructor safety notes
//!
//! - Device-side destructors run synchronously; there is no async cleanup.
//! - Panicking in a destructor on device is not recoverable (panic=abort).
//! - Drop order follows Rust's standard LIFO semantics.
//! - Types with `Drop` must ensure their drop implementation is
//!   device-compatible (no host-only syscalls, allocations, etc.).

use crate::error::{TranslationErr, TranslationResult};
use crate::translator::values::{ValueMap, establish_declared_pointer_type};
use crate::translator::{rvalue, types};
use dialect_mir::attributes::{MirCastKindAttr, MirPointerKindAuthorityAttr};
use dialect_mir::ops::{MirCallOp, MirCastOp, MirConstantOp};
use pliron::basic_block::BasicBlock;
use pliron::builtin::attributes::IntegerAttr;
use pliron::context::{Context, Ptr};
use pliron::identifier::Legaliser;
use pliron::input_error;
use pliron::location::Location;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::utils::apint::APInt;
use rustc_public::mir;
use rustc_public::mir::mono::Instance;
use rustc_public::ty::{RigidTy, Ty, TyKind};
use std::num::NonZeroUsize;

/// Cap on the call-chain depth the proof is willing to follow. Real
/// no-op drop glue is shallow (the `IntoIter` case above is two levels:
/// the `drop_in_place` shim, then `Drop::drop`). The cap only exists so
/// pathological inputs cannot make the compiler crawl a huge call graph.
const MAX_PROOF_DEPTH: usize = 16;

/// Returns true when dropping a value of `dropped_ty` is provably a
/// no-op, meaning the `Drop` terminator can be lowered to a plain
/// branch without skipping any observable destructor work.
///
/// `dropped_ty` must be fully monomorphized (no generic parameters
/// left), which holds for every body the importer translates.
///
/// This is a thin wrapper over [`drop_instance_is_noop`], the single
/// no-op predicate shared by every site that must agree on whether a
/// drop is observable.
pub fn drop_glue_is_noop(dropped_ty: Ty) -> bool {
    drop_instance_is_noop(&Instance::resolve_drop_in_place(dropped_ty))
}

/// Returns true when the given `drop_in_place` instance is provably a
/// no-op, by walking the monomorphized shim MIR and proving every
/// reachable path does nothing observable (body-level proof).
///
/// This is THE no-op predicate for drop glue. Three decisions must stay
/// in exact lockstep, and all three consult this function:
///
/// 1. Whether `translate_drop` emits a `drop_in_place` call or a plain
///    branch (via [`drop_glue_is_noop`]).
/// 2. Whether the collector gathers the shim for translation
///    (`rustc-codegen-cuda`'s `collector::process_drop_place`).
/// 3. Whether device codegen keeps the shim in the translation set
///    (`rustc-codegen-cuda`'s `device_codegen` no-op filter).
///
/// If these drift, emitted calls reference uncollected symbols (or dead
/// shim bodies get translated and fail on unsupported constructs). Any
/// widening of this proof must be sound for ALL callers: a `Drop` impl
/// whose fields are trivially droppable can still be observable (e.g. a
/// raw-pointer RAII guard whose `drop` writes through the pointer), so
/// type-level "all fields drop-free" reasoning is NOT a valid fallback.
///
/// Must be called inside a `rustc_internal::run()` context so that
/// stable MIR queries are available.
pub fn drop_instance_is_noop(instance: &Instance) -> bool {
    instance_is_noop(instance, &mut Vec::new())
}

/// Emits a device-side call to `drop_in_place::<T>` for the given place.
///
/// This is the fallback path when [`drop_glue_is_noop`] returns false,
/// meaning the type has an effectful destructor that must actually execute.
/// The function:
///
/// 1. Resolves the monomorphized `drop_in_place::<T>` instance
/// 2. Obtains its mangled name (matching what the collector exported)
/// 3. Legalises the name through the same `Legaliser` used for all call sites
/// 4. Computes the dropped place's internal in-memory address
/// 5. Establishes the callee's declared pointer type (`*mut T`, or `&mut T`
///    for the nightly-2026-08-28 `core::ptr::drop_glue` shims) at the Rust
///    ABI boundary
/// 6. Emits a `mir.call` to the drop function with that pointer as argument
/// 7. Branches to the successor block
///
/// The caller (`translate_drop`) has already checked that the no-op fast path
/// does not apply.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_drop_glue(
    ctx: &mut Context,
    body: &mir::Body,
    place: &mir::Place,
    dropped_ty: Ty,
    target: mir::BasicBlockIdx,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    value_map: &mut ValueMap,
    block_map: &[Ptr<BasicBlock>],
    legaliser: &mut Legaliser,
    loc: Location,
) -> TranslationResult<Ptr<Operation>> {
    // Resolve the monomorphized drop_in_place::<T> instance.
    let drop_instance = Instance::resolve_drop_in_place(dropped_ty);
    let Some(drop_body) = drop_instance.body() else {
        return Err(input_error!(
            loc,
            TranslationErr::unsupported(
                "drop glue: resolved drop_in_place instance has no MIR body".to_string()
            )
        ));
    };
    let Some(declared_parameter) = drop_body.arg_locals().first() else {
        return Err(input_error!(
            loc,
            TranslationErr::unsupported(
                "drop glue: resolved drop_in_place instance has no pointer parameter".to_string()
            )
        ));
    };
    // Historically the drop shim was `drop_in_place::<T>(*mut T)`. Since
    // nightly-2026-08-28 rustc builds it from `core::ptr::drop_glue`
    // (`#[lang = "drop_glue"]`, rustc_mir_transform::shim::build_drop_shim),
    // whose declared parameter is `&mut T`. Both spellings are the same
    // single-pointer ABI; accept either and let the translated parameter
    // type drive the ABI-boundary pointer establishment below.
    if !matches!(
        declared_parameter.ty.kind(),
        TyKind::RigidTy(
            RigidTy::RawPtr(_, mir::Mutability::Mut) | RigidTy::Ref(_, _, mir::Mutability::Mut)
        )
    ) {
        return Err(input_error!(
            loc,
            TranslationErr::unsupported(
                "drop glue: drop shim's parameter is not the expected *mut/&mut pointer"
                    .to_string()
            )
        ));
    }
    let declared_parameter_type = types::translate_type(ctx, &declared_parameter.ty)?;

    // The mangled name is what the collector uses as the export/symbol name
    // for the translated device function.
    let mangled = drop_instance.mangled_name();
    let callee_name = legaliser.legalise(&mangled);

    // drop_in_place::<T> takes a single argument: *mut T (a mutable pointer
    // to the value being dropped). We obtain this by taking the address of
    // the dropped place.
    //
    // For a simple local `_N`, this is just the alloca slot pointer.
    // For a projected place like `_N.field`, we compute the field address.
    let (place_ptr, last_op) = compute_drop_place_address(
        ctx,
        body,
        place,
        dropped_ty,
        declared_parameter_type,
        value_map,
        block_ptr,
        prev_op,
        loc.clone(),
    )?;
    let (place_ptr, last_op) = establish_declared_pointer_type(
        ctx,
        place_ptr,
        declared_parameter_type,
        block_ptr,
        last_op,
        MirPointerKindAuthorityAttr::AbiBoundary,
    );
    if place_ptr.get_type(ctx) != declared_parameter_type {
        return Err(input_error!(
            loc,
            TranslationErr::unsupported(
                "drop glue: dropped-place address does not match the drop shim's pointer parameter"
                    .to_string()
            )
        ));
    }

    // The return type of drop_in_place is `()` (unit / void).
    let unit_ty = dialect_mir::types::MirTupleType::get(ctx, vec![]);

    // Emit the call: `drop_in_place::<T>(ptr)`
    let call_op = Operation::new(
        ctx,
        MirCallOp::get_concrete_op_info(),
        vec![unit_ty.into()],
        vec![place_ptr],
        vec![],
        0,
    );
    call_op.deref_mut(ctx).set_loc(loc.clone());

    let callee_attr = pliron::builtin::attributes::StringAttr::new(callee_name.to_string());
    call_op.deref_mut(ctx).attributes.set(
        pliron::identifier::Identifier::try_from("callee").unwrap(),
        callee_attr,
    );

    if let Some(prev) = last_op {
        call_op.insert_after(ctx, prev);
    } else {
        call_op.insert_at_front(block_ptr, ctx);
    }

    // Branch to the successor block.
    let target_block = block_map[target];
    let goto_op = Operation::new(
        ctx,
        dialect_mir::ops::MirGotoOp::get_concrete_op_info(),
        vec![],
        vec![],
        vec![target_block],
        0,
    );
    goto_op.deref_mut(ctx).set_loc(loc);
    goto_op.insert_after(ctx, call_op);

    Ok(goto_op)
}

/// Computes the in-memory address of the place being dropped.
///
/// `drop_in_place::<T>` expects a `*mut T` argument. For a bare local `_N`
/// this is just the local's alloca slot (which is already a pointer). For a
/// projected place (`_N.field`, `(*_N)`, etc.) we walk the projection chain
/// via `translate_place_address`. A bare zero-sized local has no slot and
/// gets a dangling aligned address of type `pointer_ty`, the drop shim's
/// declared parameter type (see [`emit_dangling_zst_address`]).
#[allow(clippy::too_many_arguments)]
fn compute_drop_place_address(
    ctx: &mut Context,
    body: &mir::Body,
    place: &mir::Place,
    dropped_ty: Ty,
    pointer_ty: TypeHandle,
    value_map: &ValueMap,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<(pliron::value::Value, Option<Ptr<Operation>>)> {
    // Try the full projection-aware address computation first.
    if let Some((addr, last_op)) = rvalue::translate_place_address(
        ctx,
        body,
        value_map,
        place,
        /* is_mutable */ true,
        block_ptr,
        prev_op,
        loc.clone(),
    )? {
        return Ok((addr, last_op));
    }

    // Fallback: for a bare local with no projection, the alloca slot IS
    // the pointer we need.
    if place.projection.is_empty()
        && let Some(slot) = value_map.get_slot(place.local)
    {
        return Ok((slot, prev_op));
    }

    // A zero-sized local is never given a slot, yet its destructor still
    // needs a non-null, aligned `*mut T`. No byte is read or written through
    // it, so no storage is needed either.
    if place.projection.is_empty()
        && let Ok(layout) = dropped_ty.layout()
        && layout.shape().size.bytes() == 0
    {
        let align = layout.shape().abi_align;
        return emit_dangling_zst_address(
            ctx, dropped_ty, align, pointer_ty, block_ptr, prev_op, loc,
        );
    }

    Err(input_error!(
        loc,
        TranslationErr::unsupported(format!(
            "drop glue: cannot compute in-memory address for dropped place {:?}",
            place
        ))
    ))
}

/// Emits an allocation-free dangling address for a zero-sized place with no
/// stack slot: `align as *mut T` (`NonNull::dangling()`), reborrowed as
/// `&mut *ptr` when the drop shim takes `&mut T`. The result has type `pointer_ty`.
///
/// Taking a reference to the value instead (`mir.ref`) lowers to an
/// `alloca {}` plus a store, which forces a `.local` stack frame for a
/// 0-byte type, and an alloca per iteration when the drop sits in a loop
/// (see #1756). A constant address costs nothing and is still non-null and
/// aligned, which is all a zero-byte access requires.
#[allow(clippy::too_many_arguments)]
fn emit_dangling_zst_address(
    ctx: &mut Context,
    dropped_ty: Ty,
    align: u64,
    pointer_ty: TypeHandle,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<(pliron::value::Value, Option<Ptr<Operation>>)> {
    let usize_ty = types::get_usize_type(ctx);
    let address = APInt::from_u64(align, NonZeroUsize::new(64).unwrap());
    let int_op = Operation::new(
        ctx,
        MirConstantOp::get_concrete_op_info(),
        vec![usize_ty.into()],
        vec![],
        vec![],
        0,
    );
    int_op.deref_mut(ctx).set_loc(loc.clone());
    let const_op = MirConstantOp::new(int_op);
    const_op.set_attr_value(ctx, IntegerAttr::new(usize_ty, address));
    if let Some(prev) = prev_op {
        int_op.insert_after(ctx, prev);
    } else {
        int_op.insert_at_front(block_ptr, ctx);
    }

    // The dialect only lets an integer become a raw pointer, so build
    // `*mut T` first, exactly as `NonNull::dangling()` does.
    let raw_ptr_ty = types::translate_type(ctx, &Ty::new_ptr(dropped_ty, mir::Mutability::Mut))?;
    let int_val = int_op.deref(ctx).get_result(0);
    let raw_op = Operation::new(
        ctx,
        MirCastOp::get_concrete_op_info(),
        vec![raw_ptr_ty],
        vec![int_val],
        vec![],
        0,
    );
    raw_op.deref_mut(ctx).set_loc(loc.clone());
    let raw_cast = MirCastOp::new(raw_op);
    raw_cast.set_attr_cast_kind(ctx, MirCastKindAttr::PointerWithExposedProvenance);
    raw_cast.set_pointer_kind_authority(ctx, MirPointerKindAuthorityAttr::StaticAddress);
    raw_op.insert_after(ctx, int_op);
    let raw_ptr = raw_op.deref(ctx).get_result(0);

    if raw_ptr_ty == pointer_ty {
        return Ok((raw_ptr, Some(raw_op)));
    }

    let reborrow_op = Operation::new(
        ctx,
        MirCastOp::get_concrete_op_info(),
        vec![pointer_ty],
        vec![raw_ptr],
        vec![],
        0,
    );
    reborrow_op.deref_mut(ctx).set_loc(loc);
    let reborrow = MirCastOp::new(reborrow_op);
    reborrow.set_attr_cast_kind(ctx, MirCastKindAttr::PtrToPtr);
    reborrow.set_pointer_kind_authority(ctx, MirPointerKindAuthorityAttr::Reborrow);
    reborrow_op.insert_after(ctx, raw_op);

    Ok((reborrow_op.deref(ctx).get_result(0), Some(reborrow_op)))
}

// ============================================================================
// Conservative no-op and termination analysis
// ============================================================================

/// Proves that erasing a call to `instance` preserves observable behavior,
/// including whether control can return to its caller.
///
/// `in_progress` holds the mangled names of instances currently being
/// proven further up the call stack. Meeting one again means termination
/// is not proven: even recursion with no externally visible writes can
/// diverge, and erasing such a call would make unreachable code execute.
/// Recursion therefore fails this conservative proof.
fn instance_is_noop(instance: &Instance, in_progress: &mut Vec<String>) -> bool {
    // Fast path: a type with no drop glue at all resolves to an "empty"
    // drop shim that exists only to fill vtable slots. rustc_public
    // exposes that directly.
    if instance.is_empty_shim() {
        return true;
    }

    if in_progress.len() >= MAX_PROOF_DEPTH {
        return false;
    }

    let name = instance.mangled_name();
    if in_progress.contains(&name) {
        return false;
    }

    // No body means we cannot see what the call does (an intrinsic, a
    // foreign function, ...). The proof must fail.
    let Some(body) = instance.body() else {
        return false;
    };

    in_progress.push(name);
    let result = body_is_noop(&body, in_progress);
    in_progress.pop();
    result
}

/// Walks every block of `body` reachable from the entry block and proves
/// that execution is effect-free and contains no reachable control-flow cycle.
///
/// A cycle fails the proof even when every statement in it is locally harmless:
/// removing a call that can diverge would change whether its continuation runs.
fn body_is_noop(body: &mir::Body, in_progress: &mut Vec<String>) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BlockState {
        Unseen,
        InProgress,
        Proven,
    }

    #[derive(Clone, Copy)]
    enum WorkItem {
        Enter(mir::BasicBlockIdx),
        Finish(mir::BasicBlockIdx),
    }

    let mut states = vec![BlockState::Unseen; body.blocks.len()];
    let mut worklist = vec![WorkItem::Enter(0)];

    while let Some(item) = worklist.pop() {
        match item {
            WorkItem::Finish(idx) => {
                debug_assert!(matches!(states[idx], BlockState::InProgress));
                states[idx] = BlockState::Proven;
                continue;
            }

            WorkItem::Enter(idx) => {
                match states[idx] {
                    // A completed block reached through another predecessor is
                    // ordinary CFG reconvergence.
                    BlockState::Proven => continue,

                    // A block already on the active DFS path is a reachable CFG
                    // cycle. Effect-freedom does not prove that it terminates.
                    BlockState::InProgress => return false,

                    BlockState::Unseen => {}
                }

                states[idx] = BlockState::InProgress;
                let block = &body.blocks[idx];

                for stmt in &block.statements {
                    if !statement_is_noop(&stmt.kind) {
                        return false;
                    }
                }

                // Only mark this block Proven after every runtime-reachable
                // successor has itself been proven.
                worklist.push(WorkItem::Finish(idx));

                match &block.terminator.kind {
                    mir::TerminatorKind::Return | mir::TerminatorKind::Unreachable => {}

                    mir::TerminatorKind::Goto { target } => {
                        worklist.push(WorkItem::Enter(*target));
                    }

                    mir::TerminatorKind::SwitchInt { discr, targets } => {
                        match const_operand_bits(discr) {
                            Some(value) => {
                                let target = targets
                                    .branches()
                                    .find(|(branch_value, _)| *branch_value == value)
                                    .map(|(_, target)| target)
                                    .unwrap_or_else(|| targets.otherwise());

                                worklist.push(WorkItem::Enter(target));
                            }

                            None => {
                                for target in targets.all_targets() {
                                    worklist.push(WorkItem::Enter(target));
                                }
                            }
                        }
                    }

                    mir::TerminatorKind::Drop { place, target, .. } => {
                        let Ok(place_ty) = place.ty(body.locals()) else {
                            return false;
                        };

                        let nested = Instance::resolve_drop_in_place(place_ty);
                        if !instance_is_noop(&nested, in_progress) {
                            return false;
                        }

                        worklist.push(WorkItem::Enter(*target));
                    }

                    mir::TerminatorKind::Call {
                        func,
                        destination,
                        target: Some(target),
                        ..
                    } => {
                        if place_writes_through_pointer(destination) {
                            return false;
                        }

                        let Ok(func_ty) = func.ty(body.locals()) else {
                            return false;
                        };

                        let TyKind::RigidTy(RigidTy::FnDef(def, args)) = func_ty.kind() else {
                            return false;
                        };

                        let Ok(callee) = Instance::resolve(def, &args) else {
                            return false;
                        };

                        if !instance_is_noop(&callee, in_progress) {
                            return false;
                        }

                        worklist.push(WorkItem::Enter(*target));
                    }

                    // Asserts, diverging calls, inline asm, resume/abort, and
                    // unknown terminators do not prove normal termination.
                    _ => return false,
                }
            }
        }
    }

    true
}

/// Returns true when executing this statement at runtime can have no
/// effect observable outside the enclosing function.
fn statement_is_noop(kind: &mir::StatementKind) -> bool {
    use mir::StatementKind;
    match kind {
        // Storage markers, analysis-only annotations, and literal
        // no-ops. None of these produce machine code with effects.
        StatementKind::StorageLive(_)
        | StatementKind::StorageDead(_)
        | StatementKind::Nop
        | StatementKind::ConstEvalCounter
        | StatementKind::Coverage(_)
        | StatementKind::PlaceMention(_)
        | StatementKind::FakeRead(..)
        | StatementKind::AscribeUserType { .. } => true,

        // MIR rvalues are pure (they compute a value; only the
        // assignment's destination writes anything), so an assignment
        // is harmless as long as the destination stays inside this
        // function's own stack frame: a local, or a field of a local,
        // but never a pointer dereference.
        StatementKind::Assign(place, _) | StatementKind::SetDiscriminant { place, .. } => {
            !place_writes_through_pointer(place)
        }

        // `assume` is a no-op at runtime (it only carries information
        // for the optimiser). `copy_nonoverlapping` writes through a
        // raw pointer and is never a no-op.
        StatementKind::Intrinsic(mir::NonDivergingIntrinsic::Assume(_)) => true,
        StatementKind::Intrinsic(mir::NonDivergingIntrinsic::CopyNonOverlapping(_)) => false,
    }
}

/// Returns true when writing to `place` writes through a pointer, i.e.
/// the write can land in memory that outlives the function. Writes to
/// plain locals (including fields of locals) vanish when the function
/// returns and are therefore unobservable.
fn place_writes_through_pointer(place: &mir::Place) -> bool {
    place
        .projection
        .iter()
        .any(|elem| matches!(elem, mir::ProjectionElem::Deref))
}

/// Extracts the raw bit value of a constant operand, e.g. the `false`
/// in `switchInt(false)`. Returns `None` for anything that is not a
/// fully evaluated scalar constant.
fn const_operand_bits(operand: &mir::Operand) -> Option<u128> {
    match operand {
        mir::Operand::Constant(const_op) => {
            let rustc_public::ty::ConstantKind::Allocated(alloc) = const_op.const_.kind() else {
                return None;
            };
            alloc.read_uint().ok()
        }
        // Keep proof reachability synchronized with collection and operand
        // translation through the device-wide runtime-check policy.
        mir::Operand::RuntimeChecks(_) => Some(u128::from(crate::DEVICE_RUNTIME_CHECKS_VALUE)),
        _ => None,
    }
}
