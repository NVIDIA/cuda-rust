/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lowering for `mir.memset` (`core::intrinsics::write_bytes`).
//!
//! Translates `mir.memset(dst, val, count)` into `llvm.memset.p<dst>.i<bits>`
//! after proving that the stamped MIR pointee type has a backend-independent
//! physical byte stride matching rustc's layout. Zero-sized pointees are erased
//! as no-ops; pointees carrying target-mode-dependent shared-memory pointers
//! (`addrspace(3)`), `MirDisjointSliceType`, unmodeled enums, or missing/non-
//! faithful layout metadata fail closed.

use super::common::anyhow_to_pliron;
use crate::convert::types::{
    StructLayoutInfo, build_struct_slot_map, convert_type, enum_unmodeled_in_memory,
    llvm_type_contains_pointer_in_address_space, llvm_type_size_align,
};
use crate::helpers;
use dialect_mir::types::{
    MirArrayType, MirDisjointSliceType, MirEnumType, MirFP16Type, MirPtrType, MirSliceType,
    MirStructType, MirTupleType, MirUnionType, address_space as mir_addr,
};
use llvm_export::attributes::IntegerOverflowFlagsAttr;
use llvm_export::op_interfaces::IntBinArithOpWithOverflowFlag;
use llvm_export::ops as llvm;
use llvm_export::types::{self as llvm_types, FuncType, VoidType, address_space as llvm_addr};
use pliron::builtin::attributes::IntegerAttr;
use pliron::builtin::op_interfaces::CallOpCallable;
use pliron::builtin::types::{FP32Type, FP64Type, IntegerType, Signedness};
use pliron::context::{Context, Ptr};
use pliron::identifier::Identifier;
use pliron::irbuild::dialect_conversion::{DialectConversionRewriter, OperandsInfo};
use pliron::irbuild::inserter::Inserter;
use pliron::irbuild::rewriter::Rewriter;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::printable::Printable;
use pliron::result::Result;
use pliron::r#type::{TypeHandle, Typed};
use pliron::utils::apint::APInt;
use rustc_hash::FxHashMap;

/// Convert `mir.memset` to `llvm.memset.p<dst>.i<bits>`, or erase it when the
/// stamped pointee type is zero-sized.
///
/// Validates via [`validate_memset_pointee_stride`] that the stamped pointee's
/// physical layout matches rustc's exact byte stride across LLVM NVPTX, legacy
/// NVVM, and modern NVVM (`p3:32`). Fails closed on shared-pointer pointees,
/// `MirDisjointSliceType`, unmodeled enums, and layout-less aggregates.
pub(crate) fn convert_memset(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    _operands_info: &OperandsInfo,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    let operands: Vec<_> = op.deref(ctx).operands().collect();
    let (dst, val, count) = match operands.as_slice() {
        [dst, val, count] => (*dst, *val, *count),
        _ => {
            return pliron::input_err!(loc, "memset operation requires exactly 3 operands");
        }
    };

    let pointee = {
        let op_ref = op.deref(ctx);
        op_ref
            .attributes
            .get::<pliron::builtin::attributes::TypeAttr>(
                &"memset_elem_type".try_into().expect("valid identifier"),
            )
            .map(|attr| attr.get_type(ctx))
            .ok_or_else(|| {
                pliron::create_error!(
                    op_ref.loc(),
                    pliron::result::ErrorKind::VerificationFailed,
                    pliron::result::StringError(
                        "mir.memset missing its memset_elem_type attribute; \
                         byte count has no fact to derive from"
                            .to_string()
                    )
                )
            })?
    };

    let mut validated = FxHashMap::default();
    let mut visiting = Vec::new();
    let elem_size = validate_memset_pointee_stride(ctx, pointee, &mut validated, &mut visiting)
        .map_err(|err| {
            pliron::create_error!(
                loc.clone(),
                pliron::result::ErrorKind::VerificationFailed,
                pliron::result::StringError(format!("mir.memset rejected pointee layout: {err}"))
            )
        })?;

    // Backstop check against the lowered LLVM storage image so target-mode
    // dependent pointers or size discrepancies can never slip through.
    let llvm_pointee_ty = convert_type(ctx, pointee).map_err(anyhow_to_pliron)?;
    if llvm_type_contains_pointer_in_address_space(ctx, llvm_pointee_ty, llvm_addr::SHARED) {
        return Err(pliron::create_error!(
            loc,
            pliron::result::ErrorKind::VerificationFailed,
            pliron::result::StringError(format!(
                "mir.memset pointee `{}` lowers to a type containing a shared-memory \
                 (addrspace(3)) pointer whose physical width is target-mode dependent",
                pointee.disp(ctx)
            ))
        ));
    }
    let Some((llvm_size, _)) = llvm_type_size_align(ctx, llvm_pointee_ty) else {
        return Err(pliron::create_error!(
            loc,
            pliron::result::ErrorKind::VerificationFailed,
            pliron::result::StringError(format!(
                "mir.memset pointee `{}` lowered to `{}` which has no exact LLVM byte size",
                pointee.disp(ctx),
                llvm_pointee_ty.disp(ctx)
            ))
        ));
    };
    if llvm_size != elem_size {
        return Err(pliron::create_error!(
            loc,
            pliron::result::ErrorKind::VerificationFailed,
            pliron::result::StringError(format!(
                "mir.memset pointee `{}` rustc stride ({elem_size} bytes) disagrees with \
                 lowered LLVM storage size ({llvm_size} bytes)",
                pointee.disp(ctx)
            ))
        ));
    }

    // Zero-sized pointees write zero bytes regardless of `count`; erase cleanly
    // instead of emitting a zero-length `llvm.memset` call.
    if elem_size == 0 {
        rewriter.erase_operation(ctx, op);
        return Ok(());
    }

    let bytes = if elem_size == 1 {
        count
    } else {
        let count_ty = count.get_type(ctx);
        let bits = count_ty
            .deref(ctx)
            .downcast_ref::<IntegerType>()
            .map(|ty| ty.width())
            .unwrap_or(64);
        let count_int_ty = IntegerType::get(ctx, bits, Signedness::Signless);
        let size_attr = IntegerAttr::new(
            count_int_ty,
            APInt::from_u64(
                elem_size,
                std::num::NonZeroUsize::new(bits as usize).expect("integer width is non-zero"),
            ),
        );
        let size_const = llvm::ConstantOp::new(ctx, Box::new(size_attr));
        let size_val = size_const.get_operation().deref(ctx).get_result(0);
        rewriter.insert_operation(ctx, size_const.get_operation());

        let flags = IntegerOverflowFlagsAttr::default();
        let mul = llvm::MulOp::new_with_overflow_flag(ctx, count, size_val, flags);
        rewriter.insert_operation(ctx, mul.get_operation());
        mul.get_operation().deref(ctx).get_result(0)
    };

    let i1_ty = IntegerType::get(ctx, 1, Signedness::Signless);
    let false_attr = IntegerAttr::new(
        i1_ty,
        APInt::from_u64(0, std::num::NonZeroUsize::new(1).expect("1 is non-zero")),
    );
    let volatile = llvm::ConstantOp::new(ctx, Box::new(false_attr));
    rewriter.insert_operation(ctx, volatile.get_operation());
    let volatile_val = volatile.get_operation().deref(ctx).get_result(0);

    let void_ty = VoidType::get(ctx);
    let func_ty = FuncType::get(
        ctx,
        void_ty.into(),
        vec![
            dst.get_type(ctx),
            val.get_type(ctx),
            bytes.get_type(ctx),
            volatile_val.get_type(ctx),
        ],
        false,
    );
    let parent_block = op.deref(ctx).get_parent_block().ok_or_else(|| {
        pliron::create_error!(
            loc.clone(),
            pliron::result::ErrorKind::VerificationFailed,
            pliron::result::StringError("memset operation has no parent block".to_string())
        )
    })?;
    let dst_ty = dst.get_type(ctx);
    let dst_as = dst_ty
        .deref(ctx)
        .downcast_ref::<llvm_types::PointerType>()
        .map(|pt| pt.address_space())
        .unwrap_or(0);
    let len_bits = bytes
        .get_type(ctx)
        .deref(ctx)
        .downcast_ref::<IntegerType>()
        .map(|t| t.width())
        .unwrap_or(64);
    let intrinsic_name = format!("llvm_memset_p{dst_as}_i{len_bits}");
    helpers::ensure_intrinsic_declared(ctx, parent_block, &intrinsic_name, func_ty)
        .map_err(anyhow_to_pliron)?;

    let callee: Identifier = intrinsic_name.as_str().try_into().map_err(|e| {
        pliron::create_error!(
            loc,
            pliron::result::ErrorKind::VerificationFailed,
            pliron::result::StringError(format!("Invalid memset intrinsic name: {e:?}"))
        )
    })?;
    let call = llvm::CallOp::new(
        ctx,
        CallOpCallable::Direct(callee),
        func_ty,
        vec![dst, val, bytes, volatile_val],
    );
    crate::convert::preserve_location(ctx, op, call.get_operation());
    rewriter.insert_operation(ctx, call.get_operation());
    rewriter.erase_operation(ctx, op);
    Ok(())
}

/// Classification of a MIR pointee type extracted before mutating `ctx` during
/// recursive `mir.memset` stride validation.
///
/// Copying lightweight type facts out of the `Context` borrow lets
/// [`validate_memset_pointee_stride`] invoke `convert_type` and
/// `build_struct_slot_map` without overlapping immutable and mutable borrows.
enum MemsetPointeeKind {
    /// Fixed-width integer scalar (including `i1` for Rust `bool`).
    Integer(u32),
    /// IEEE-754 scalar floating-point type with exact byte size.
    Float(u64),
    /// MIR pointer with its declared CUDA address space.
    Pointer {
        /// CUDA address space of the pointer (`3` is shared memory).
        address_space: u32,
    },
    /// Standard fat slice pointer `{ ptr, i64 }` (16 bytes on all targets).
    Slice,
    /// Compiler-internal `DisjointSlice` handle with no rustc byte-layout proof.
    DisjointSlice,
    /// Fixed-length MIR array `[T; N]`.
    Array {
        /// Element MIR type.
        element_ty: TypeHandle,
        /// Compile-time element count.
        size: u64,
    },
    /// MIR struct carrying optional rustc field offsets and total size.
    Struct(MirStructType),
    /// MIR tuple carrying optional rustc field offsets and total size.
    Tuple(MirTupleType),
    /// MIR enum carrying rustc discriminant and payload layout metadata.
    Enum(MirEnumType),
    /// MIR union carrying shared byte-zero storage metadata.
    Union(MirUnionType),
    /// Fixed-width LLVM vector type validated directly via `llvm_type_size_align`.
    LlvmVector,
    /// Unrecognized type that must fail closed rather than guess a byte stride.
    Unsupported,
}

/// Recursively prove the exact backend-independent byte stride of `pointee`
/// for `mir.memset`.
///
/// Rejects shared-memory (`addrspace(3)`) pointers anywhere inside the pointee
/// (whose physical width differs between 32-bit modern NVVM and 64-bit PTX /
/// legacy NVVM), `MirDisjointSliceType`, unmodeled enums, layout-less non-ZST
/// aggregates, non-byte-faithful struct/tuple layouts, and any size mismatch
/// between rustc metadata and lowered LLVM storage.
fn validate_memset_pointee_stride(
    ctx: &mut Context,
    pointee: TypeHandle,
    validated: &mut FxHashMap<TypeHandle, u64>,
    visiting: &mut Vec<TypeHandle>,
) -> std::result::Result<u64, anyhow::Error> {
    if let Some(&size) = validated.get(&pointee) {
        return Ok(size);
    }
    if visiting.contains(&pointee) {
        return Err(anyhow::anyhow!(
            "recursive by-value type `{}` has no finite memset stride",
            pointee.disp(ctx)
        ));
    }

    let kind = {
        let ty_ref = pointee.deref(ctx);
        if let Some(int_ty) = ty_ref.downcast_ref::<IntegerType>() {
            MemsetPointeeKind::Integer(int_ty.width())
        } else if ty_ref.is::<MirFP16Type>() || ty_ref.is::<llvm_types::HalfType>() {
            MemsetPointeeKind::Float(2)
        } else if ty_ref.is::<FP32Type>() {
            MemsetPointeeKind::Float(4)
        } else if ty_ref.is::<FP64Type>() {
            MemsetPointeeKind::Float(8)
        } else if let Some(ptr_ty) = ty_ref.downcast_ref::<MirPtrType>() {
            MemsetPointeeKind::Pointer {
                address_space: ptr_ty.address_space,
            }
        } else if ty_ref.is::<MirSliceType>() {
            MemsetPointeeKind::Slice
        } else if ty_ref.is::<MirDisjointSliceType>() {
            MemsetPointeeKind::DisjointSlice
        } else if let Some(arr_ty) = ty_ref.downcast_ref::<MirArrayType>() {
            MemsetPointeeKind::Array {
                element_ty: arr_ty.element_ty,
                size: arr_ty.size,
            }
        } else if let Some(struct_ty) = ty_ref.downcast_ref::<MirStructType>() {
            MemsetPointeeKind::Struct(struct_ty.clone())
        } else if let Some(tuple_ty) = ty_ref.downcast_ref::<MirTupleType>() {
            MemsetPointeeKind::Tuple(tuple_ty.clone())
        } else if let Some(enum_ty) = ty_ref.downcast_ref::<MirEnumType>() {
            MemsetPointeeKind::Enum(enum_ty.clone())
        } else if let Some(union_ty) = ty_ref.downcast_ref::<MirUnionType>() {
            MemsetPointeeKind::Union(union_ty.clone())
        } else if ty_ref.is::<llvm_types::VectorType>() {
            MemsetPointeeKind::LlvmVector
        } else {
            MemsetPointeeKind::Unsupported
        }
    };

    visiting.push(pointee);
    let result = match kind {
        MemsetPointeeKind::Integer(width) => {
            if width == 0 {
                Err(anyhow::anyhow!(
                    "zero-bit integer `{}` has no valid byte stride",
                    pointee.disp(ctx)
                ))
            } else {
                Ok(u64::from(width).div_ceil(8))
            }
        }
        MemsetPointeeKind::Float(bytes) => Ok(bytes),
        MemsetPointeeKind::Pointer { address_space } => {
            if address_space == mir_addr::SHARED {
                Err(anyhow::anyhow!(
                    "pointee contains a shared-memory (addrspace(3)) pointer `{}`; \
                     shared pointer width is target-mode dependent (32-bit in modern NVVM \
                     vs 64-bit in PTX/legacy), so byte-level memset is rejected",
                    pointee.disp(ctx)
                ))
            } else {
                Ok(8)
            }
        }
        MemsetPointeeKind::Slice => Ok(16),
        MemsetPointeeKind::DisjointSlice => Err(anyhow::anyhow!(
            "DisjointSlice type `{}` has no proven rustc byte-layout contract for memset",
            pointee.disp(ctx)
        )),
        MemsetPointeeKind::Array { element_ty, size } => {
            if size == 0 {
                Ok(0)
            } else {
                let elem_size =
                    validate_memset_pointee_stride(ctx, element_ty, validated, visiting)?;
                elem_size.checked_mul(size).ok_or_else(|| {
                    anyhow::anyhow!(
                        "array `{}` byte size overflows u64 ({elem_size} * {size})",
                        pointee.disp(ctx)
                    )
                })
            }
        }
        MemsetPointeeKind::Struct(struct_ty) => {
            let layout = StructLayoutInfo::of_struct(&struct_ty);
            validate_memset_struct_or_tuple(
                ctx,
                pointee,
                "struct",
                struct_ty.name(),
                &layout,
                struct_ty.has_explicit_layout(),
                validated,
                visiting,
            )
        }
        MemsetPointeeKind::Tuple(tuple_ty) => {
            if tuple_ty.get_types().is_empty() {
                Ok(0)
            } else {
                let layout = StructLayoutInfo::of_tuple(&tuple_ty);
                validate_memset_struct_or_tuple(
                    ctx,
                    pointee,
                    "tuple",
                    "tuple",
                    &layout,
                    tuple_ty.has_explicit_layout(),
                    validated,
                    visiting,
                )
            }
        }
        MemsetPointeeKind::Enum(enum_ty) => {
            if let Some(name) = enum_unmodeled_in_memory(ctx, pointee) {
                Err(anyhow::anyhow!(
                    "enum `{name}` has unknown physical layout; refusing to guess memset stride"
                ))
            } else {
                validate_memset_converted_aggregate(
                    ctx,
                    pointee,
                    "enum",
                    enum_ty.name(),
                    enum_ty.total_size(),
                    &enum_ty.all_field_types,
                    validated,
                    visiting,
                )
            }
        }
        MemsetPointeeKind::Union(union_ty) => validate_memset_converted_aggregate(
            ctx,
            pointee,
            "union",
            union_ty.name(),
            union_ty.total_size(),
            union_ty.field_types(),
            validated,
            visiting,
        ),
        MemsetPointeeKind::LlvmVector => {
            if llvm_type_contains_pointer_in_address_space(ctx, pointee, llvm_addr::SHARED) {
                Err(anyhow::anyhow!(
                    "vector `{}` contains a shared-memory (addrspace(3)) pointer",
                    pointee.disp(ctx)
                ))
            } else {
                let (size, _) = llvm_type_size_align(ctx, pointee).ok_or_else(|| {
                    anyhow::anyhow!(
                        "vector `{}` has no exact NVPTX byte size for memset",
                        pointee.disp(ctx)
                    )
                })?;
                Ok(size)
            }
        }
        MemsetPointeeKind::Unsupported => Err(anyhow::anyhow!(
            "unsupported pointee type `{}` has no proven byte stride for memset",
            pointee.disp(ctx)
        )),
    };
    visiting.pop();

    if let Ok(size) = result {
        validated.insert(pointee, size);
    }
    result
}

/// Validate a `MirEnumType` or `MirUnionType` pointee against its converted
/// LLVM storage image and recursively validate all declared payload fields.
///
/// Rejects any storage containing `addrspace(3)` pointers or disagreeing with
/// rustc's recorded `total_size`.
#[allow(clippy::too_many_arguments)]
fn validate_memset_converted_aggregate(
    ctx: &mut Context,
    pointee: TypeHandle,
    kind_noun: &str,
    name: &str,
    total_size: u64,
    fields: &[TypeHandle],
    validated: &mut FxHashMap<TypeHandle, u64>,
    visiting: &mut Vec<TypeHandle>,
) -> std::result::Result<u64, anyhow::Error> {
    let llvm_ty = convert_type(ctx, pointee)?;
    if llvm_type_contains_pointer_in_address_space(ctx, llvm_ty, llvm_addr::SHARED) {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` storage contains a shared-memory (addrspace(3)) pointer"
        ));
    }
    let (llvm_size, _) = llvm_type_size_align(ctx, llvm_ty).ok_or_else(|| {
        anyhow::anyhow!("{kind_noun} `{name}` lowered to unsupported LLVM size/alignment")
    })?;
    if llvm_size != total_size {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` rustc size ({total_size} bytes) disagrees with lowered \
             LLVM storage size ({llvm_size} bytes)"
        ));
    }
    for &field_ty in fields {
        validate_memset_pointee_stride(ctx, field_ty, validated, visiting)?;
    }
    Ok(total_size)
}

/// Validate a `MirStructType` or `MirTupleType` pointee for `mir.memset`.
///
/// Requires explicit rustc layout metadata for any non-ZST aggregate, proves
/// `by_value_layout_faithful` via [`build_struct_slot_map`], rejects embedded
/// shared-memory pointers, checks LLVM storage size equality, and recursively
/// validates every declared field.
#[allow(clippy::too_many_arguments)]
fn validate_memset_struct_or_tuple(
    ctx: &mut Context,
    pointee: TypeHandle,
    kind_noun: &str,
    name: &str,
    layout: &StructLayoutInfo,
    has_explicit_layout: bool,
    validated: &mut FxHashMap<TypeHandle, u64>,
    visiting: &mut Vec<TypeHandle>,
) -> std::result::Result<u64, anyhow::Error> {
    if layout.total_size == 0 {
        let llvm_ty = convert_type(ctx, pointee)?;
        let (llvm_size, _) = llvm_type_size_align(ctx, llvm_ty).ok_or_else(|| {
            anyhow::anyhow!("{kind_noun} `{name}` has unsupported LLVM size/alignment")
        })?;
        if llvm_size != 0 {
            return Err(anyhow::anyhow!(
                "{kind_noun} `{name}` has no rustc total_size metadata but lowers to \
                 {llvm_size} bytes; refusing to guess memset stride"
            ));
        }
        for &field_ty in &layout.field_types {
            let field_size = validate_memset_pointee_stride(ctx, field_ty, validated, visiting)?;
            if field_size != 0 {
                return Err(anyhow::anyhow!(
                    "{kind_noun} `{name}` claims zero total size but contains a \
                     {field_size}-byte field"
                ));
            }
        }
        return Ok(0);
    }

    if !has_explicit_layout {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` has no rustc field-offset metadata; refusing to guess \
             memset stride"
        ));
    }

    let map = build_struct_slot_map(ctx, layout)?;
    if !map.by_value_layout_faithful {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` does not lower to a byte-faithful physical layout"
        ));
    }
    if llvm_type_contains_pointer_in_address_space(ctx, map.llvm_struct_ty, llvm_addr::SHARED) {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` contains a shared-memory (addrspace(3)) pointer whose \
             physical width is target-mode dependent"
        ));
    }
    let (llvm_size, _) = llvm_type_size_align(ctx, map.llvm_struct_ty).ok_or_else(|| {
        anyhow::anyhow!(
            "{kind_noun} `{name}` lowered to `{}` with no exact LLVM size",
            map.llvm_struct_ty.disp(ctx)
        )
    })?;
    if llvm_size != layout.total_size {
        return Err(anyhow::anyhow!(
            "{kind_noun} `{name}` rustc size ({} bytes) disagrees with lowered LLVM storage \
             size ({llvm_size} bytes)",
            layout.total_size
        ));
    }

    for &field_ty in &layout.field_types {
        validate_memset_pointee_stride(ctx, field_ty, validated, visiting)?;
    }

    Ok(layout.total_size)
}

#[cfg(test)]
// Tests build MIR pointer types directly; production minting lives in mir-importer/facts.rs.
#[allow(clippy::disallowed_methods)]
mod tests {
    use crate::convert::ops::test_util::*;
    use dialect_mir::ops as mir;
    use dialect_mir::types::{
        EnumVariant, MirArrayType, MirDisjointSliceType, MirEnumType, MirPtrType, MirStructType,
        MirTupleType, MirUnionType,
    };
    use llvm_export::ops as llvm;
    use pliron::builtin::op_interfaces::{CallOpCallable, CallOpInterface};
    use pliron::builtin::types::{IntegerType, Signedness};
    use pliron::context::{Context, Ptr};
    use pliron::operation::Operation;
    use pliron::r#type::TypeHandle;

    /// Build a kernel containing a single `mir.memset(dst, val, count)` over
    /// `pointee` in `dst_address_space`.
    fn build_memset_kernel(
        ctx: &mut Context,
        pointee: TypeHandle,
        dst_address_space: u32,
    ) -> Ptr<Operation> {
        let dst_ty: TypeHandle = MirPtrType::get(ctx, pointee, true, dst_address_space).into();
        let u8_ty: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
        let u64_ty: TypeHandle = IntegerType::get(ctx, 64, Signedness::Unsigned).into();
        let (module, block) = build_kernel(ctx, vec![dst_ty, u8_ty, u64_ty], vec![]);
        let dst = block.deref(ctx).get_argument(0);
        let val = block.deref(ctx).get_argument(1);
        let count = block.deref(ctx).get_argument(2);
        let memset = mir::MirMemsetOp::build(ctx, dst, val, count).expect("mir.memset build");
        memset.insert_at_back(block, ctx);
        append_mir_return(ctx, block, vec![]);
        module
    }

    /// Extract the names of all direct LLVM calls emitted inside `module`.
    fn direct_call_names(ctx: &Context, module: Ptr<Operation>) -> Vec<String> {
        let blocks = kernel_blocks(ctx, module);
        find_all::<llvm::CallOp>(ctx, &blocks)
            .into_iter()
            .filter_map(|call| match call.callee(ctx) {
                CallOpCallable::Direct(id) => Some(id.to_string()),
                CallOpCallable::Indirect(_) => None,
            })
            .collect()
    }

    #[test]
    fn memset_lowers_scalars_aggregates_enums_unions_and_shared_dst() {
        let mut ctx = make_ctx();
        let u8_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let bool_ty: TypeHandle = IntegerType::get(&ctx, 1, Signedness::Unsigned).into();

        // 1. Byte scalar (`u8`) -> `llvm_memset_p0_i64` without extra scaling mul.
        let m_u8 = build_memset_kernel(&mut ctx, u8_ty, dialect_mir::types::address_space::GENERIC);
        crate::lower_mir_to_llvm(&mut ctx, m_u8).expect("u8 memset lowers");
        assert_eq!(direct_call_names(&ctx, m_u8), vec!["llvm_memset_p0_i64"]);
        let b_u8 = kernel_blocks(&ctx, m_u8);
        assert_eq!(
            count_ops::<llvm::MulOp>(&ctx, &b_u8),
            0,
            "stride-1 memset must not emit a redundant multiply"
        );

        // 2. Shared-memory destination (`addrspace(3)`) with `u32` pointee -> `llvm_memset_p3_i64`.
        let m_smem =
            build_memset_kernel(&mut ctx, u32_ty, dialect_mir::types::address_space::SHARED);
        crate::lower_mir_to_llvm(&mut ctx, m_smem).expect("shared-dst u32 memset lowers");
        assert_eq!(direct_call_names(&ctx, m_smem), vec!["llvm_memset_p3_i64"]);
        let b_smem = kernel_blocks(&ctx, m_smem);
        assert_eq!(
            count_ops::<llvm::MulOp>(&ctx, &b_smem),
            1,
            "stride-4 memset must scale element count by 4"
        );

        // 3. Struct with bool + trailing padding (`#[repr(C)] { a: u32, flag: bool }`, 8 bytes).
        let struct_ty: TypeHandle = MirStructType::get_with_full_layout(
            &mut ctx,
            "Flagged".into(),
            vec!["a".into(), "flag".into()],
            vec![u32_ty, bool_ty],
            vec![0, 1],
            vec![0, 4],
            8,
            4,
        )
        .into();
        let m_struct = build_memset_kernel(
            &mut ctx,
            struct_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        crate::lower_mir_to_llvm(&mut ctx, m_struct).expect("flagged struct memset lowers");
        assert_eq!(
            direct_call_names(&ctx, m_struct),
            vec!["llvm_memset_p0_i64"]
        );

        // 4. Modeled `Option<u32>` enum (8 bytes).
        let opt_u32: TypeHandle = MirEnumType::get_with_layout(
            &mut ctx,
            "OptionU32".into(),
            u32_ty,
            vec![0, 1],
            vec![
                EnumVariant::unit("None".into()),
                EnumVariant::new_with_layout("Some".into(), vec![u32_ty], vec![4], vec![4]),
            ],
            0,
            8,
            4,
        )
        .into();
        let m_enum = build_memset_kernel(
            &mut ctx,
            opt_u32,
            dialect_mir::types::address_space::GENERIC,
        );
        crate::lower_mir_to_llvm(&mut ctx, m_enum).expect("modeled enum memset lowers");
        assert_eq!(direct_call_names(&ctx, m_enum), vec!["llvm_memset_p0_i64"]);

        // 5. Union (`MaybeUninit<u32>`-shaped, 4 bytes).
        let unit_ty: TypeHandle = MirTupleType::get(&mut ctx, vec![]).into();
        let union_ty: TypeHandle = MirUnionType::get(
            &mut ctx,
            "MaybeUninitU32".into(),
            vec!["uninit".into(), "value".into()],
            vec![unit_ty, u32_ty],
            4,
            4,
        )
        .into();
        let m_union = build_memset_kernel(
            &mut ctx,
            union_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        crate::lower_mir_to_llvm(&mut ctx, m_union).expect("union memset lowers");
        assert_eq!(direct_call_names(&ctx, m_union), vec!["llvm_memset_p0_i64"]);
    }

    #[test]
    fn memset_erases_zst_pointees_as_noop() {
        let mut ctx = make_ctx();
        let unit_ty: TypeHandle = MirTupleType::get(&mut ctx, vec![]).into();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let empty_arr: TypeHandle = MirArrayType::get(&mut ctx, u32_ty, 0).into();
        let empty_struct: TypeHandle = MirStructType::get_with_full_layout(
            &mut ctx,
            "EmptyMarker".into(),
            vec![],
            vec![],
            vec![],
            vec![],
            0,
            1,
        )
        .into();

        for zst_ty in [unit_ty, empty_arr, empty_struct] {
            let module =
                build_memset_kernel(&mut ctx, zst_ty, dialect_mir::types::address_space::GENERIC);
            crate::lower_mir_to_llvm(&mut ctx, module).expect("ZST memset erases cleanly");
            assert!(
                direct_call_names(&ctx, module).is_empty(),
                "ZST memset must be erased with no llvm.memset call"
            );
        }
    }

    #[test]
    fn memset_rejects_shared_pointer_pointees_and_aggregates() {
        let mut ctx = make_ctx();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let shared_ptr_ty: TypeHandle = MirPtrType::get(
            &mut ctx,
            u32_ty,
            true,
            dialect_mir::types::address_space::SHARED,
        )
        .into();

        // Direct shared-memory pointer element (`*mut &mut SharedArray` -> pointee is AS3 ptr).
        let m_ptr = build_memset_kernel(
            &mut ctx,
            shared_ptr_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_ptr)
            .expect_err("bare AS3 pointer pointee must fail closed");
        assert!(
            err.to_string().contains("shared-memory (addrspace(3))"),
            "unexpected diagnostic: {err}"
        );

        // Tuple `(&mut SharedArray, u32)` — the exact #1753 soundness trap where
        // rustc host size is 16 bytes while modern NVVM `p3:32` allocates 8 bytes.
        let tuple_ty: TypeHandle = MirTupleType::get_with_layout(
            &mut ctx,
            vec![shared_ptr_ty, u32_ty],
            vec![0, 1],
            vec![0, 8],
            16,
            8,
        )
        .into();
        let m_tuple = build_memset_kernel(
            &mut ctx,
            tuple_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_tuple)
            .expect_err("tuple containing AS3 pointer must fail closed");
        assert!(
            err.to_string().contains("shared-memory (addrspace(3))"),
            "unexpected diagnostic: {err}"
        );

        // Union containing an AS3 pointer (e.g. `MaybeUninit<(&mut SharedArray, u32)>`).
        let unit_ty: TypeHandle = MirTupleType::get(&mut ctx, vec![]).into();
        let union_ty: TypeHandle = MirUnionType::get(
            &mut ctx,
            "MaybeUninitSharedPair".into(),
            vec!["uninit".into(), "value".into()],
            vec![unit_ty, tuple_ty],
            16,
            8,
        )
        .into();
        let m_union = build_memset_kernel(
            &mut ctx,
            union_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_union)
            .expect_err("union containing AS3 pointer must fail closed");
        assert!(
            err.to_string().contains("shared-memory (addrspace(3))"),
            "unexpected diagnostic: {err}"
        );
    }

    #[test]
    fn memset_rejects_disjoint_slice_unmodeled_enum_and_layoutless_struct() {
        let mut ctx = make_ctx();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();

        // 1. `MirDisjointSliceType` has no rustc byte-layout proof.
        let disjoint_ty: TypeHandle = MirDisjointSliceType::get(&mut ctx, u32_ty).into();
        let m_disjoint = build_memset_kernel(
            &mut ctx,
            disjoint_ty,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_disjoint)
            .expect_err("MirDisjointSliceType pointee must fail closed");
        assert!(
            err.to_string().contains("DisjointSlice"),
            "unexpected diagnostic: {err}"
        );

        // 2. Unmodeled enum (`EnumLayoutKind::Unknown`).
        let unknown_enum: TypeHandle = MirEnumType::get(
            &mut ctx,
            "OpaqueEnum".into(),
            u32_ty,
            vec![0, 1],
            vec![
                EnumVariant::unit("A".into()),
                EnumVariant::new("B".into(), vec![u32_ty]),
            ],
        )
        .into();
        let m_unknown_enum = build_memset_kernel(
            &mut ctx,
            unknown_enum,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_unknown_enum)
            .expect_err("unmodeled enum pointee must fail closed");
        assert!(
            err.to_string().contains("unknown physical layout"),
            "unexpected diagnostic: {err}"
        );

        // 3. Layout-less non-ZST struct (total_size == 0, no field_offsets).
        let layoutless: TypeHandle =
            MirStructType::get(&mut ctx, "NoLayout".into(), vec!["x".into()], vec![u32_ty]).into();
        let m_layoutless = build_memset_kernel(
            &mut ctx,
            layoutless,
            dialect_mir::types::address_space::GENERIC,
        );
        let err = crate::lower_mir_to_llvm(&mut ctx, m_layoutless)
            .expect_err("layout-less non-ZST struct must fail closed");
        assert!(
            err.to_string().contains("total_size"),
            "unexpected diagnostic: {err}"
        );
    }
}
