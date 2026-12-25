/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lowering for `core::intrinsics::black_box` (`core::hint::black_box`).
//!
//! `black_box` is a compiler optimization barrier that returns its argument
//! unchanged while preventing LLVM from constant-folding, eliminating, or
//! contracting operations across the call (such as FMA fusion in compensated
//! floating-point summation).
//!
//! Lowering strategy by lowered LLVM type:
//! - Zero-sized types (`()`, `[T; 0]`, empty structs): identity no-op with no
//!   inline assembly or stack allocation.
//! - Pure value register scalars (`bool`, `i8`..`i64`, `f16`, `f32`, `f64`):
//!   register-tied empty side-effecting inline assembly (`""`, `"=<reg>,0"`).
//!   This prevents optimization and FMA contraction without spilling values
//!   into `.local` memory or clobbering unrelated memory accesses.
//! - Pointers: register-tied empty side-effecting inline assembly with a
//!   `~{memory}` clobber (`""`, `"=l,0,~{memory}"`) so pointee writes before
//!   `black_box(&mut x)` and reads after it remain observable. Shared-memory
//!   pointers (`addrspace(3)`) bridge through generic `ptr` so the 64-bit `l`
//!   constraint remains valid under both 64-bit PTX/legacy and 32-bit modern
//!   NVVM (`p3:32`) layouts.
//! - Aggregates, `i128`, and fixed vectors: stack-slot `alloca` + `store` +
//!   `call void asm sideeffect "", "l,~{memory}"(ptr %slot)` + `load` with
//!   proven ABI alignment, matching `rustc_codegen_llvm`.

use crate::convert::types::{
    convert_type, is_zero_sized_type, llvm_packed_struct_contains_pointer_in_address_space,
    required_storage_align,
};
use llvm_export::op_interfaces::{CastOpInterface, CastOpWithNNegInterface};
use llvm_export::ops::{self as llvm, AsmKind, InlineAsmOpExt};
use llvm_export::types::{self as llvm_types, PointerTypeExt};
use pliron::builtin::attributes::IntegerAttr;
use pliron::builtin::types::{FP32Type, FP64Type, IntegerType, Signedness};
use pliron::context::{Context, Ptr};
use pliron::irbuild::dialect_conversion::DialectConversionRewriter;
use pliron::irbuild::inserter::Inserter;
use pliron::irbuild::rewriter::Rewriter;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::printable::Printable;
use pliron::result::Result;
use pliron::r#type::{TypeHandle, Typed};
use pliron::utils::apint::APInt;
use pliron::value::Value;
use std::num::NonZeroUsize;

/// Classification of how a lowered LLVM value crosses the `black_box` barrier.
///
/// Register-class scalars stay entirely in PTX registers to avoid `.local`
/// memory spills on hot GPU loops, pointers add a `~{memory}` clobber so
/// pointee memory remains live, and aggregates fall back to a stack slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlackBoxLoweringKind {
    /// Zero-sized value: identity forwarding with no emitted instructions.
    ZeroSized,
    /// Scalar held directly in a native PTX register class (`h`, `r`, `l`, `f`, `d`).
    DirectRegister {
        /// Tied output/input inline-asm constraint string (for example `"=f,0"`).
        constraint: &'static str,
    },
    /// Narrow integer (`i1`, `i8`) widened to a native PTX register class and truncated back.
    WidenedInteger {
        /// Bit width of the widened signless integer carrier (`16` or `32`).
        wide_bits: u32,
        /// Tied output/input inline-asm constraint string matching `wide_bits`.
        constraint: &'static str,
    },
    /// IEEE-754 `half` (`f16`) bitcast through `i16` for PTX's `h` register constraint.
    HalfRegister,
    /// Pointer value carrying memory provenance, clobbering `~{memory}`.
    Pointer {
        /// LLVM address space of the lowered pointer operand.
        address_space: u32,
    },
    /// Aggregate, `i128`, or vector lowered via `alloca` + `store` + empty asm + `load`.
    MemorySlot,
}

/// Convert an `anyhow::Error` from type helpers into a pliron lowering error.
///
/// Mirrors the helper in sibling op converters so type-conversion failures
/// surface with a clean verification diagnostic.
fn anyhow_to_pliron(error: anyhow::Error) -> pliron::result::Error {
    pliron::create_error!(
        pliron::location::Location::Unknown,
        pliron::result::ErrorKind::VerificationFailed,
        pliron::result::StringError(error.to_string())
    )
}

/// Classify `llvm_ty` into the most direct valid NVPTX `black_box` lowering.
///
/// Inspects the lowered LLVM type without mutating `ctx` so the caller can
/// emit operations cleanly without overlapping borrows.
fn classify_black_box_type(ctx: &Context, llvm_ty: TypeHandle) -> BlackBoxLoweringKind {
    if is_zero_sized_type(ctx, llvm_ty) {
        return BlackBoxLoweringKind::ZeroSized;
    }

    let ty_ref = llvm_ty.deref(ctx);
    if ty_ref.is::<FP32Type>() {
        return BlackBoxLoweringKind::DirectRegister { constraint: "=f,0" };
    }
    if ty_ref.is::<FP64Type>() {
        return BlackBoxLoweringKind::DirectRegister { constraint: "=d,0" };
    }
    if ty_ref.is::<llvm_types::HalfType>() {
        return BlackBoxLoweringKind::HalfRegister;
    }
    if let Some(int_ty) = ty_ref.downcast_ref::<IntegerType>() {
        return match int_ty.width() {
            1 => BlackBoxLoweringKind::WidenedInteger {
                wide_bits: 32,
                constraint: "=r,0",
            },
            8 => BlackBoxLoweringKind::WidenedInteger {
                wide_bits: 16,
                constraint: "=h,0",
            },
            16 => BlackBoxLoweringKind::DirectRegister { constraint: "=h,0" },
            32 => BlackBoxLoweringKind::DirectRegister { constraint: "=r,0" },
            64 => BlackBoxLoweringKind::DirectRegister { constraint: "=l,0" },
            _ => BlackBoxLoweringKind::MemorySlot,
        };
    }
    if let Some(ptr_ty) = ty_ref.downcast_ref::<llvm_types::PointerType>() {
        return BlackBoxLoweringKind::Pointer {
            address_space: ptr_ty.address_space(),
        };
    }

    BlackBoxLoweringKind::MemorySlot
}

/// Lower the placeholder `mir.call` for `core::intrinsics::black_box`.
///
/// Validates operand and result arity and type identity, then dispatches to
/// the ZST no-op, register-tied inline asm, pointer memory-clobbering asm, or
/// aligned stack-slot barrier path.
pub(crate) fn convert_rust_black_box(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    if op.deref(ctx).get_num_results() != 1 {
        return pliron::input_err!(loc, "black_box placeholder call must have one result");
    }

    let args: Vec<Value> = op.deref(ctx).operands().collect();
    let [value] = args.as_slice() else {
        return pliron::input_err!(loc, "black_box placeholder expects exactly one operand");
    };
    let value = *value;

    let mir_result_ty = op.deref(ctx).get_result(0).get_type(ctx);
    let llvm_ty = convert_type(ctx, mir_result_ty).map_err(anyhow_to_pliron)?;
    let value_ty = value.get_type(ctx);
    if value_ty != llvm_ty {
        return pliron::input_err!(
            loc,
            "black_box operand type {} does not match result type {}",
            value_ty.disp(ctx),
            llvm_ty.disp(ctx)
        );
    }

    match classify_black_box_type(ctx, llvm_ty) {
        BlackBoxLoweringKind::ZeroSized => {
            rewriter.replace_operation_with_values(ctx, op, vec![value]);
            Ok(())
        }
        BlackBoxLoweringKind::DirectRegister { constraint } => {
            let asm = llvm::InlineAsmOp::build(
                ctx,
                llvm_ty,
                vec![value],
                "",
                constraint,
                AsmKind::SideEffect,
            );
            let asm_op = asm.get_operation();
            crate::convert::preserve_location(ctx, op, asm_op);
            rewriter.insert_operation(ctx, asm_op);
            rewriter.replace_operation(ctx, op, asm_op);
            Ok(())
        }
        BlackBoxLoweringKind::WidenedInteger {
            wide_bits,
            constraint,
        } => {
            let wide_ty: TypeHandle = IntegerType::get(ctx, wide_bits, Signedness::Signless).into();
            let zext = llvm::ZExtOp::new_with_nneg(ctx, value, wide_ty, false);
            let zext_op = zext.get_operation();
            crate::convert::preserve_location(ctx, op, zext_op);
            rewriter.insert_operation(ctx, zext_op);
            let wide_val = zext_op.deref(ctx).get_result(0);

            let asm = llvm::InlineAsmOp::build(
                ctx,
                wide_ty,
                vec![wide_val],
                "",
                constraint,
                AsmKind::SideEffect,
            );
            let asm_op = asm.get_operation();
            crate::convert::preserve_location(ctx, op, asm_op);
            rewriter.insert_operation(ctx, asm_op);
            let opaque_wide = asm_op.deref(ctx).get_result(0);

            let trunc = llvm::TruncOp::new(ctx, opaque_wide, llvm_ty);
            let trunc_op = trunc.get_operation();
            crate::convert::preserve_location(ctx, op, trunc_op);
            rewriter.insert_operation(ctx, trunc_op);
            rewriter.replace_operation(ctx, op, trunc_op);
            Ok(())
        }
        BlackBoxLoweringKind::HalfRegister => {
            let i16_ty: TypeHandle = IntegerType::get(ctx, 16, Signedness::Signless).into();
            let to_bits = llvm::BitcastOp::new(ctx, value, i16_ty);
            let to_bits_op = to_bits.get_operation();
            crate::convert::preserve_location(ctx, op, to_bits_op);
            rewriter.insert_operation(ctx, to_bits_op);
            let bits = to_bits_op.deref(ctx).get_result(0);

            let asm =
                llvm::InlineAsmOp::build(ctx, i16_ty, vec![bits], "", "=h,0", AsmKind::SideEffect);
            let asm_op = asm.get_operation();
            crate::convert::preserve_location(ctx, op, asm_op);
            rewriter.insert_operation(ctx, asm_op);
            let opaque_bits = asm_op.deref(ctx).get_result(0);

            let to_half = llvm::BitcastOp::new(ctx, opaque_bits, llvm_ty);
            let to_half_op = to_half.get_operation();
            crate::convert::preserve_location(ctx, op, to_half_op);
            rewriter.insert_operation(ctx, to_half_op);
            rewriter.replace_operation(ctx, op, to_half_op);
            Ok(())
        }
        BlackBoxLoweringKind::Pointer { address_space } => {
            convert_pointer_black_box(ctx, rewriter, op, value, llvm_ty, address_space)
        }
        BlackBoxLoweringKind::MemorySlot => {
            convert_memory_slot_black_box(ctx, rewriter, op, value, mir_result_ty, llvm_ty)
        }
    }
}

/// Emit a register-tied pointer `black_box` with a `~{memory}` clobber.
///
/// Generic and 64-bit named-space pointers cross `"=l,0,~{memory}"` directly.
/// Shared-memory pointers (`addrspace(3)`) have target-dependent physical width
/// (32-bit in modern NVVM `p3:32`, 64-bit in PTX and legacy NVVM), so they
/// bridge through CUDA generic space (`addrspace(0)`) around the 64-bit `l`
/// asm constraint.
fn convert_pointer_black_box(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    value: Value,
    llvm_ty: TypeHandle,
    address_space: u32,
) -> Result<()> {
    if address_space != llvm_types::address_space::SHARED {
        let asm = llvm::InlineAsmOp::build(
            ctx,
            llvm_ty,
            vec![value],
            "",
            "=l,0,~{memory}",
            AsmKind::SideEffect,
        );
        let asm_op = asm.get_operation();
        crate::convert::preserve_location(ctx, op, asm_op);
        rewriter.insert_operation(ctx, asm_op);
        rewriter.replace_operation(ctx, op, asm_op);
        return Ok(());
    }

    let generic_ptr_ty: TypeHandle = llvm_types::PointerType::get_generic(ctx).into();
    let to_generic = llvm::AddrSpaceCastOp::new(ctx, value, generic_ptr_ty);
    let to_generic_op = to_generic.get_operation();
    crate::convert::preserve_location(ctx, op, to_generic_op);
    rewriter.insert_operation(ctx, to_generic_op);
    let generic_val = to_generic_op.deref(ctx).get_result(0);

    let asm = llvm::InlineAsmOp::build(
        ctx,
        generic_ptr_ty,
        vec![generic_val],
        "",
        "=l,0,~{memory}",
        AsmKind::SideEffect,
    );
    let asm_op = asm.get_operation();
    crate::convert::preserve_location(ctx, op, asm_op);
    rewriter.insert_operation(ctx, asm_op);
    let opaque_generic = asm_op.deref(ctx).get_result(0);

    let back_to_shared = llvm::AddrSpaceCastOp::new(ctx, opaque_generic, llvm_ty);
    let back_op = back_to_shared.get_operation();
    crate::convert::preserve_location(ctx, op, back_op);
    rewriter.insert_operation(ctx, back_op);
    rewriter.replace_operation(ctx, op, back_op);
    Ok(())
}

/// Emit a stack-slot `black_box` for aggregates, `i128`, and fixed vectors.
///
/// Mirrors `rustc_codegen_llvm`'s lowering: allocate a temporary stack slot
/// with proven ABI alignment, store the input value, pass the slot's 64-bit
/// generic pointer to `call void asm sideeffect "", "l,~{memory}"(ptr %slot)`,
/// and reload the value. Target-dependent packed aggregates containing shared
/// pointers fail closed because their by-value physical image varies by target
/// mode.
fn convert_memory_slot_black_box(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    value: Value,
    mir_result_ty: TypeHandle,
    llvm_ty: TypeHandle,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    if llvm_packed_struct_contains_pointer_in_address_space(
        ctx,
        llvm_ty,
        llvm_types::address_space::SHARED,
    ) {
        return pliron::input_err!(
            loc,
            "passing a packed aggregate containing a shared-memory pointer to black_box is \
             target-mode dependent and is not yet supported"
        );
    }

    let align = required_storage_align(ctx, mir_result_ty, llvm_ty)
        .and_then(|align| u32::try_from(align).ok())
        .ok_or_else(|| {
            pliron::input_error!(
                loc.clone(),
                "black_box cannot determine storage alignment for type {}",
                llvm_ty.disp(ctx)
            )
        })?;

    let i32_ty = IntegerType::get(ctx, 32, Signedness::Signless);
    let one_attr = IntegerAttr::new(
        i32_ty,
        APInt::from_i64(1, NonZeroUsize::new(32).expect("32 is non-zero")),
    );
    let one_const = llvm::ConstantOp::new(ctx, Box::new(one_attr));
    let one_op = one_const.get_operation();
    crate::convert::preserve_location(ctx, op, one_op);
    rewriter.insert_operation(ctx, one_op);
    let one_val = one_op.deref(ctx).get_result(0);

    let alloca = llvm::AllocaOp::new(ctx, llvm_ty, one_val, 0);
    let alloca_op = alloca.get_operation();
    llvm::set_op_alignment(ctx, alloca_op, align);
    crate::convert::preserve_location(ctx, op, alloca_op);
    rewriter.insert_operation(ctx, alloca_op);
    let slot_ptr = alloca_op.deref(ctx).get_result(0);

    let store = llvm::StoreOp::new(ctx, value, slot_ptr);
    let store_op = store.get_operation();
    llvm::set_op_alignment(ctx, store_op, align);
    crate::convert::preserve_location(ctx, op, store_op);
    rewriter.insert_operation(ctx, store_op);

    let void_ty: TypeHandle = llvm_types::VoidType::get(ctx).into();
    let asm = llvm::InlineAsmOp::build(
        ctx,
        void_ty,
        vec![slot_ptr],
        "",
        "l,~{memory}",
        AsmKind::SideEffect,
    );
    let asm_op = asm.get_operation();
    crate::convert::preserve_location(ctx, op, asm_op);
    rewriter.insert_operation(ctx, asm_op);

    let load = llvm::LoadOp::new(ctx, slot_ptr, llvm_ty);
    let load_op = load.get_operation();
    llvm::set_op_alignment(ctx, load_op, align);
    crate::convert::preserve_location(ctx, op, load_op);
    rewriter.insert_operation(ctx, load_op);
    rewriter.replace_operation(ctx, op, load_op);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::ops::test_util::*;
    use dialect_mir::ops::MirCallOp;
    use dialect_mir::rust_intrinsics::CALLEE_BLACK_BOX;
    use dialect_mir::types::{MirFP16Type, MirPtrType, MirStructType, MirTupleType};
    use pliron::builtin::attributes::StringAttr;

    /// Construct a MIR integer type handle with the given width and signedness.
    ///
    /// Local helper mirroring `cast::tests::int_ty` for `black_box` lowering tests.
    fn int_ty(ctx: &mut Context, width: u32, signedness: Signedness) -> TypeHandle {
        IntegerType::get(ctx, width, signedness).into()
    }

    /// Build a one-argument kernel returning `mir.call @black_box(arg)`.
    ///
    /// Keeps every lowering test focused on the exact MIR type under test and
    /// the resulting LLVM dialect instructions.
    fn build_black_box_kernel(
        ctx: &mut Context,
        value_ty: TypeHandle,
    ) -> (Ptr<Operation>, Ptr<pliron::basic_block::BasicBlock>) {
        let (module, block) = build_kernel(ctx, vec![value_ty], vec![value_ty]);
        let arg = block.deref(ctx).get_argument(0);
        let call = Operation::new(
            ctx,
            MirCallOp::get_concrete_op_info(),
            vec![value_ty],
            vec![arg],
            vec![],
            0,
        );
        MirCallOp::new(call).set_attr_callee(ctx, StringAttr::new(CALLEE_BLACK_BOX.into()));
        call.insert_at_back(block, ctx);
        let result = call.deref(ctx).get_result(0);
        append_mir_return(ctx, block, vec![result]);
        (module, block)
    }

    /// Test case describing one scalar register `black_box` lowering shape.
    ///
    /// Keeps the parameterized scalar test table readable without triggering
    /// `clippy::type_complexity` on nested function-pointer tuples.
    struct ScalarBlackBoxCase {
        /// Human-readable Rust type label for assertion messages.
        label: &'static str,
        /// Constructor producing the MIR type handle under test.
        make_ty: fn(&mut Context) -> TypeHandle,
        /// Expected PTX inline-assembly constraint string.
        expected_constraints: &'static str,
        /// Expected number of `llvm.zext` operations emitted.
        expected_zexts: usize,
        /// Expected number of `llvm.trunc` operations emitted.
        expected_truncs: usize,
    }

    #[test]
    fn register_scalars_lower_to_register_tied_empty_asm_without_spills() {
        let cases = [
            ScalarBlackBoxCase {
                label: "f32",
                make_ty: |ctx| FP32Type::get(ctx).into(),
                expected_constraints: "=f,0",
                expected_zexts: 0,
                expected_truncs: 0,
            },
            ScalarBlackBoxCase {
                label: "f64",
                make_ty: |ctx| FP64Type::get(ctx).into(),
                expected_constraints: "=d,0",
                expected_zexts: 0,
                expected_truncs: 0,
            },
            ScalarBlackBoxCase {
                label: "u16",
                make_ty: |ctx| int_ty(ctx, 16, Signedness::Unsigned),
                expected_constraints: "=h,0",
                expected_zexts: 0,
                expected_truncs: 0,
            },
            ScalarBlackBoxCase {
                label: "u32",
                make_ty: |ctx| int_ty(ctx, 32, Signedness::Unsigned),
                expected_constraints: "=r,0",
                expected_zexts: 0,
                expected_truncs: 0,
            },
            ScalarBlackBoxCase {
                label: "i64",
                make_ty: |ctx| int_ty(ctx, 64, Signedness::Signed),
                expected_constraints: "=l,0",
                expected_zexts: 0,
                expected_truncs: 0,
            },
            ScalarBlackBoxCase {
                label: "u8",
                make_ty: |ctx| int_ty(ctx, 8, Signedness::Unsigned),
                expected_constraints: "=h,0",
                expected_zexts: 1,
                expected_truncs: 1,
            },
            ScalarBlackBoxCase {
                label: "bool",
                make_ty: |ctx| int_ty(ctx, 1, Signedness::Signless),
                expected_constraints: "=r,0",
                expected_zexts: 1,
                expected_truncs: 1,
            },
        ];

        for case in &cases {
            let ScalarBlackBoxCase {
                label,
                make_ty,
                expected_constraints,
                expected_zexts,
                expected_truncs,
            } = *case;
            let mut ctx = make_ctx();
            let ty = make_ty(&mut ctx);
            let (module, _) = build_black_box_kernel(&mut ctx, ty);
            crate::lower_mir_to_llvm(&mut ctx, module)
                .unwrap_or_else(|e| panic!("lowering {label} failed: {e}"));
            let body = kernel_blocks(&ctx, module);

            assert_eq!(
                count_ops::<llvm::AllocaOp>(&ctx, &body),
                0,
                "{label} must not spill to local memory"
            );
            assert_eq!(count_ops::<llvm::ZExtOp>(&ctx, &body), expected_zexts);
            assert_eq!(count_ops::<llvm::TruncOp>(&ctx, &body), expected_truncs);

            let asms = find_all::<llvm::InlineAsmOp>(&ctx, &body);
            assert_eq!(asms.len(), 1, "{label} must emit one inline asm barrier");
            assert_eq!(
                asms[0]
                    .get_attr_llvm_inline_asm_template(&ctx)
                    .map(|a| String::from((*a).clone()))
                    .as_deref(),
                Some("")
            );
            assert_eq!(
                asms[0]
                    .get_attr_llvm_inline_asm_constraints(&ctx)
                    .map(|a| String::from((*a).clone()))
                    .as_deref(),
                Some(expected_constraints),
                "unexpected constraint for {label}"
            );
            assert_eq!(llvm::asm_kind(&ctx, &asms[0]), AsmKind::SideEffect);
        }
    }

    #[test]
    fn half_scalar_bitcasts_through_i16_register_asm() {
        let mut ctx = make_ctx();
        let f16_ty: TypeHandle = MirFP16Type::get(&ctx).into();
        let (module, _) = build_black_box_kernel(&mut ctx, f16_ty);
        crate::lower_mir_to_llvm(&mut ctx, module).expect("f16 black_box lowering failed");
        let body = kernel_blocks(&ctx, module);

        assert_eq!(count_ops::<llvm::AllocaOp>(&ctx, &body), 0);
        assert_eq!(count_ops::<llvm::BitcastOp>(&ctx, &body), 2);
        let asms = find_all::<llvm::InlineAsmOp>(&ctx, &body);
        assert_eq!(asms.len(), 1);
        assert_eq!(
            asms[0]
                .get_attr_llvm_inline_asm_constraints(&ctx)
                .map(|a| String::from((*a).clone()))
                .as_deref(),
            Some("=h,0")
        );
    }

    #[test]
    fn pointers_clobber_memory_and_shared_pointers_bridge_through_generic() {
        let mut ctx = make_ctx();
        let u32_ty = int_ty(&mut ctx, 32, Signedness::Unsigned);
        let generic_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, u32_ty, true).into();
        let (module, _) = build_black_box_kernel(&mut ctx, generic_ptr);
        crate::lower_mir_to_llvm(&mut ctx, module).expect("generic ptr lowering failed");
        let body = kernel_blocks(&ctx, module);
        assert_eq!(count_ops::<llvm::AddrSpaceCastOp>(&ctx, &body), 0);
        let asms = find_all::<llvm::InlineAsmOp>(&ctx, &body);
        assert_eq!(asms.len(), 1);
        assert_eq!(
            asms[0]
                .get_attr_llvm_inline_asm_constraints(&ctx)
                .map(|a| String::from((*a).clone()))
                .as_deref(),
            Some("=l,0,~{memory}")
        );

        let mut ctx = make_ctx();
        let u32_ty = int_ty(&mut ctx, 32, Signedness::Unsigned);
        let shared_ptr: TypeHandle =
            MirPtrType::get(&mut ctx, u32_ty, true, llvm_types::address_space::SHARED).into();
        let (module, _) = build_black_box_kernel(&mut ctx, shared_ptr);
        crate::lower_mir_to_llvm(&mut ctx, module).expect("shared ptr lowering failed");
        let body = kernel_blocks(&ctx, module);
        let asms = find_all::<llvm::InlineAsmOp>(&ctx, &body);
        assert_eq!(asms.len(), 1);
        let asm_op = asms[0].get_operation();
        let asm_arg = asm_op.deref(&ctx).get_operand(0);
        assert_eq!(
            asm_arg
                .get_type(&ctx)
                .deref(&ctx)
                .downcast_ref::<llvm_types::PointerType>()
                .map(llvm_types::PointerType::address_space),
            Some(llvm_types::address_space::GENERIC),
            "shared pointer must bridge through AS0 for the 64-bit l constraint"
        );
        let to_generic = asm_arg
            .defining_op()
            .expect("AS3->AS0 cast must feed the inline asm");
        assert!(
            Operation::get_op::<llvm::AddrSpaceCastOp>(to_generic, &ctx).is_some(),
            "inline asm operand must come from an addrspacecast"
        );
        let asm_res = asm_op.deref(&ctx).get_result(0);
        let back_casts: Vec<_> = asm_res
            .uses(&ctx)
            .into_iter()
            .filter_map(|u| Operation::get_op::<llvm::AddrSpaceCastOp>(u.user_op(), &ctx))
            .collect();
        assert_eq!(
            back_casts.len(),
            1,
            "inline asm result must cast back from AS0 to AS3"
        );
        assert_eq!(
            back_casts[0]
                .get_operation()
                .deref(&ctx)
                .get_result(0)
                .get_type(&ctx)
                .deref(&ctx)
                .downcast_ref::<llvm_types::PointerType>()
                .map(llvm_types::PointerType::address_space),
            Some(llvm_types::address_space::SHARED),
            "cast after inline asm must restore AS3"
        );
        assert_eq!(
            asms[0]
                .get_attr_llvm_inline_asm_constraints(&ctx)
                .map(|a| String::from((*a).clone()))
                .as_deref(),
            Some("=l,0,~{memory}")
        );
    }

    #[test]
    fn zero_sized_types_emit_no_asm_or_alloca() {
        let mut ctx = make_ctx();
        let unit_ty: TypeHandle = MirTupleType::get(&mut ctx, vec![]).into();
        let (module, block) = build_kernel(&mut ctx, vec![], vec![]);
        let unit_val = Operation::new(
            &mut ctx,
            dialect_mir::ops::MirConstructTupleOp::get_concrete_op_info(),
            vec![unit_ty],
            vec![],
            vec![],
            0,
        );
        unit_val.insert_at_back(block, &ctx);
        let unit_res = unit_val.deref(&ctx).get_result(0);
        let call = Operation::new(
            &mut ctx,
            MirCallOp::get_concrete_op_info(),
            vec![unit_ty],
            vec![unit_res],
            vec![],
            0,
        );
        MirCallOp::new(call).set_attr_callee(&ctx, StringAttr::new(CALLEE_BLACK_BOX.into()));
        call.insert_at_back(block, &ctx);
        append_mir_return(&mut ctx, block, vec![]);

        crate::lower_mir_to_llvm(&mut ctx, module).expect("ZST black_box lowering failed");
        let body = kernel_blocks(&ctx, module);
        assert_eq!(count_ops::<llvm::InlineAsmOp>(&ctx, &body), 0);
        assert_eq!(count_ops::<llvm::AllocaOp>(&ctx, &body), 0);
    }

    #[test]
    fn aggregates_and_i128_use_aligned_stack_slot_barrier() {
        let mut ctx = make_ctx();
        let u32_ty = int_ty(&mut ctx, 32, Signedness::Unsigned);
        let aligned_struct: TypeHandle = MirStructType::get_with_full_layout(
            &mut ctx,
            "Aligned16Pair".into(),
            vec!["a".into(), "b".into()],
            vec![u32_ty, u32_ty],
            vec![0, 1],
            vec![0, 4],
            16,
            16,
        )
        .into();
        let (module, _) = build_black_box_kernel(&mut ctx, aligned_struct);
        crate::lower_mir_to_llvm(&mut ctx, module).expect("aggregate black_box lowering failed");
        let body = kernel_blocks(&ctx, module);

        let allocas = find_all::<llvm::AllocaOp>(&ctx, &body);
        let stores = find_all::<llvm::StoreOp>(&ctx, &body);
        let loads = find_all::<llvm::LoadOp>(&ctx, &body);
        let asms = find_all::<llvm::InlineAsmOp>(&ctx, &body);
        assert_eq!(allocas.len(), 1);
        assert_eq!(stores.len(), 1);
        assert_eq!(loads.len(), 1);
        assert_eq!(asms.len(), 1);
        assert_eq!(
            llvm::op_alignment(&ctx, allocas[0].get_operation()),
            Some(16)
        );
        assert_eq!(
            llvm::op_alignment(&ctx, stores[0].get_operation()),
            Some(16)
        );
        assert_eq!(llvm::op_alignment(&ctx, loads[0].get_operation()), Some(16));
        assert_eq!(
            asms[0]
                .get_attr_llvm_inline_asm_constraints(&ctx)
                .map(|a| String::from((*a).clone()))
                .as_deref(),
            Some("l,~{memory}")
        );
    }

    #[test]
    fn packed_shared_pointer_aggregate_fails_closed() {
        let mut ctx = make_ctx();
        let u8_ty = int_ty(&mut ctx, 8, Signedness::Unsigned);
        let u32_ty = int_ty(&mut ctx, 32, Signedness::Unsigned);
        let shared_ptr: TypeHandle =
            MirPtrType::get(&mut ctx, u32_ty, true, llvm_types::address_space::SHARED).into();
        let packed_shared: TypeHandle = MirStructType::get_with_full_layout(
            &mut ctx,
            "PackedShared".into(),
            vec!["tag".into(), "ptr".into()],
            vec![u8_ty, shared_ptr],
            vec![0, 1],
            vec![0, 1],
            9,
            1,
        )
        .into();
        let (module, _) = build_black_box_kernel(&mut ctx, packed_shared);
        let error = crate::lower_mir_to_llvm(&mut ctx, module)
            .expect_err("packed AS3 aggregate black_box must fail closed");
        assert!(
            error.to_string().contains("shared-memory pointer"),
            "unexpected diagnostic: {error}"
        );
    }
}
