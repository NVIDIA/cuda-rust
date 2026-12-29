/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Memory address-space conversion operations.
//!
//! CUDA source-level pointers are generic; hardware instruction descriptors
//! (WGMMA/tcgen05 SMEM descriptors, `ldmatrix`/`stmatrix` operands) consume
//! raw space-local offsets instead. These operations expose that conversion
//! as a first-class step, mirroring CUDA C++'s `__cvta_generic_to_shared_offset`.
//!
//! `nvvm.tcgen05_smem_descriptor` is the step after it: it packs such an offset
//! and the layout fields into the 64-bit tcgen05 shared-memory descriptor, so a
//! backend sees one descriptor operation instead of shifts and ors.

use dialect_mir::types::{MirPtrType, address_space};
use pliron::{
    builtin::{
        op_interfaces::{NOpdsInterface, NResultsInterface},
        types::{IntegerType, Signedness},
    },
    common_traits::Verify,
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    result::Error,
    r#type::Typed,
    verify_err,
};
use pliron_derive::pliron_op;

/// Convert a generic-address pointer into its raw `.shared` window offset.
///
/// The operand is a pointer in the generic (or already shared) address
/// space; the result is either the native `u32` shared address consumed by
/// instructions such as `ldmatrix`, or the `u64` offset carrier used to build
/// hardware SMEM descriptors. Lowered as `addrspacecast` to `addrspace(3)`
/// followed by `ptrtoint`, which `llc` selects as `cvta.to.shared`.
#[pliron_op(
    name = "nvvm.cvta_generic_to_shared_offset",
    format,
    interfaces = [NOpdsInterface<1>, NResultsInterface<1>],
)]
pub struct CvtaGenericToSharedOffsetOp;

impl CvtaGenericToSharedOffsetOp {
    /// Wrap an existing operation pointer.
    pub fn new(op: Ptr<Operation>) -> Self {
        CvtaGenericToSharedOffsetOp { op }
    }
}

fn is_shared_offset_integer(ctx: &Context, ty: pliron::r#type::TypeHandle) -> bool {
    ty.deref(ctx)
        .downcast_ref::<IntegerType>()
        .is_some_and(|integer| {
            matches!(integer.width(), 32 | 64) && integer.signedness() == Signedness::Unsigned
        })
}

impl Verify for CvtaGenericToSharedOffsetOp {
    fn verify(&self, ctx: &Context) -> Result<(), Error> {
        let op = self.get_operation().deref(ctx);
        if op.get_num_operands() != 1 || op.get_num_results() != 1 {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_shared_offset requires one operand and one result"
            );
        }
        let pointer_ty = op.get_operand(0).get_type(ctx);
        let pointer_ty_obj = pointer_ty.deref(ctx);
        let Some(pointer_ty) = pointer_ty_obj.downcast_ref::<MirPtrType>() else {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_shared_offset operand must be a MIR pointer"
            );
        };
        if !matches!(
            pointer_ty.address_space,
            address_space::GENERIC | address_space::SHARED | 7
        ) {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_shared_offset operand must point to generic, shared or cluster shared memory"
            );
        }
        if !is_shared_offset_integer(ctx, op.get_result(0).get_type(ctx)) {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_shared_offset result must be u32 or u64"
            );
        }
        Ok(())
    }
}

/// Convert generic, CTA-shared or cluster-shared pointers to cluster offsets.
/// Generic and CTA-shared pointers first cast to AS7; AS7 inputs remain intact.
#[pliron_op(
    name = "nvvm.cvta_generic_to_cluster_shared_offset",
    format,
    interfaces = [NOpdsInterface<1>, NResultsInterface<1>],
)]
pub struct CvtaGenericToClusterSharedOffsetOp;

impl CvtaGenericToClusterSharedOffsetOp {
    /// Wrap an existing operation pointer.
    pub fn new(op: Ptr<Operation>) -> Self {
        CvtaGenericToClusterSharedOffsetOp { op }
    }
}

impl Verify for CvtaGenericToClusterSharedOffsetOp {
    fn verify(&self, ctx: &Context) -> Result<(), Error> {
        let op = self.get_operation().deref(ctx);
        if op.get_num_operands() != 1 || op.get_num_results() != 1 {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_cluster_shared_offset requires one operand and one result"
            );
        }
        let pointer_ty = op.get_operand(0).get_type(ctx);
        let pointer_ty_obj = pointer_ty.deref(ctx);
        let Some(pointer_ty) = pointer_ty_obj.downcast_ref::<MirPtrType>() else {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_cluster_shared_offset operand must be a MIR pointer"
            );
        };
        if !matches!(
            pointer_ty.address_space,
            address_space::GENERIC | address_space::SHARED | 7
        ) {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_cluster_shared_offset operand must point to generic, shared or cluster shared memory"
            );
        }
        if !is_shared_offset_integer(ctx, op.get_result(0).get_type(ctx)) {
            return verify_err!(
                op.loc(),
                "nvvm.cvta_generic_to_cluster_shared_offset result must be u32 or u64"
            );
        }
        Ok(())
    }
}

/// Pack the fields of a tcgen05 shared-memory descriptor into its `u64` encoding.
///
/// Operands are `[address, leading_dim_bytes, stride_bytes, base_offset,
/// leading_dim_absolute, swizzle]` with the types `u64, u32, u32, u8, bool, u8`.
/// The address is a raw `.shared` offset in bytes, as
/// `nvvm.cvta_generic_to_shared_offset` returns it. The three byte values lose
/// their low four bits and are masked to 14 bits, `base_offset` and `swizzle`
/// are masked to 3 bits, and bits 46-48 hold the fixed value `0b001`. This is
/// the encoding of `cuda_device::tcgen05::tcgen05_smem_descriptor`.
#[pliron_op(
    name = "nvvm.tcgen05_smem_descriptor",
    format,
    interfaces = [NOpdsInterface<6>, NResultsInterface<1>],
)]
pub struct Tcgen05SmemDescriptorOp;

impl Tcgen05SmemDescriptorOp {
    /// Operand widths in order: address, two byte offsets, base offset,
    /// leading-dimension mode, swizzle.
    pub const OPERAND_WIDTHS: [u32; 6] = [64, 32, 32, 8, 1, 8];

    /// Wrap an existing operation pointer.
    pub fn new(op: Ptr<Operation>) -> Self {
        Tcgen05SmemDescriptorOp { op }
    }
}

/// Match a Rust unsigned integer of `width` bits, or `bool` for width 1.
fn is_descriptor_field(ctx: &Context, ty: pliron::r#type::TypeHandle, width: u32) -> bool {
    ty.deref(ctx)
        .downcast_ref::<IntegerType>()
        .is_some_and(|integer| {
            // The importer types `bool` as a signless one-bit integer.
            integer.width() == width && (width == 1 || integer.signedness() == Signedness::Unsigned)
        })
}

impl Verify for Tcgen05SmemDescriptorOp {
    /// Check that the descriptor op has the six expected integer/boolean operand widths and a `u64` result.
    fn verify(&self, ctx: &Context) -> Result<(), Error> {
        let op = self.get_operation().deref(ctx);
        if op.get_num_operands() != 6 || op.get_num_results() != 1 {
            return verify_err!(
                op.loc(),
                "nvvm.tcgen05_smem_descriptor requires 6 operands [address, leading_dim_bytes, stride_bytes, base_offset, leading_dim_absolute, swizzle] and 1 result"
            );
        }
        for (index, width) in Self::OPERAND_WIDTHS.into_iter().enumerate() {
            if !is_descriptor_field(ctx, op.get_operand(index).get_type(ctx), width) {
                return verify_err!(
                    op.loc(),
                    "nvvm.tcgen05_smem_descriptor operands must be u64, u32, u32, u8, bool, u8"
                );
            }
        }
        if !is_descriptor_field(ctx, op.get_result(0).get_type(ctx), 64) {
            return verify_err!(op.loc(), "nvvm.tcgen05_smem_descriptor result must be u64");
        }
        Ok(())
    }
}
