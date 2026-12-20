/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Verified lowering facts for addresses of byte-faithful fields inside
//! canonical enum payloads.
//!
//! An enum payload holding a `bool` is stored with a canonical `i8` byte in
//! place of the semantic `i1`, so `mir.field_addr` refuses to hand out the
//! payload's address: loads and stores made through it would be typed with the
//! semantic type. Many such addresses never reach a load or store of the
//! payload, though. Rust code like
//!
//! ```text
//! if let Some(p) = &mut opt { let x = &mut p.count; ... *x += 1; }
//! ```
//!
//! projects the payload address straight down to a field (`p.count`, a `u64`)
//! whose bytes are the same in both representations, and only that field's
//! address escapes.
//!
//! Immediately before dialect conversion, this module proves that shape for
//! each refused payload address: every use is a struct or tuple
//! `mir.field_addr`, recursively, until the projected field's own storage type
//! equals its semantic type. Past that point any use is fine, because nothing
//! about the field's bytes needs coercion. Only when the whole use graph is
//! proven does it stamp the payload `mir.field_addr` with a lowering-private
//! capability that lets `convert_field_addr` emit the address.
//!
//! The proof also requires that the payload differs from its storage type only
//! in its `bool` leaves. A Rust `bool` and its canonical byte occupy the same
//! single byte with the same alignment, so every struct and tuple field
//! offset, computed from the semantic layout by the inner `mir.field_addr`
//! conversions, matches the canonical storage. A payload whose storage also
//! genericizes a shared-memory pointer can change size under `p3:32`, so it
//! keeps the fail-closed refusal.
//!
//! Anything not proven (a load or store of the payload or of an intermediate
//! field that still holds a `bool`, a call, a cast, a block argument, an array
//! or union projection) leaves the operation unstamped, and conversion refuses
//! it exactly as before.

use crate::convert::enum_payload_storage::enum_payload_storage_type;
use crate::convert::target_stable_storage::{StorageRewriteOptions, target_stable_storage_type};
use crate::convert::types::{build_enum_slot_map, convert_type, llvm_type_size_align};
use dialect_mir::ops::{MirDbgValueListOp, MirDbgValueOp, MirFieldAddrOp};
use dialect_mir::types::{MirEnumType, MirPtrType, MirStructType, MirTupleType};
use pliron::builtin::attributes::TypeAttr;
use pliron::context::{Context, Ptr};
use pliron::identifier::Identifier;
use pliron::linked_list::ContainsLinkedList;
use pliron::operation::Operation;
use pliron::result::Result;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

/// Attribute key recording the canonical storage type of a payload whose
/// address is proven to reach only byte-faithful fields.
const LEAF_PROJECTION_STORAGE_TYPE_KEY: &str =
    "cuda_oxide_enum_payload_leaf_projection_storage_type";

/// Construct a pliron [`Identifier`] from the static attribute key.
fn attr_key() -> Identifier {
    Identifier::try_new(LEAF_PROJECTION_STORAGE_TYPE_KEY.to_string())
        .expect("static enum payload attribute key must be valid")
}

/// The canonical payload storage type proven for `op`, if this pass stamped it.
///
/// `convert_field_addr` hands out the address of a canonical payload only when
/// this returns the same storage type it computes itself.
pub(crate) fn proven_leaf_projection_storage_type(
    ctx: &Context,
    op: Ptr<Operation>,
) -> Option<TypeHandle> {
    op.deref(ctx)
        .attributes
        .get::<TypeAttr>(&attr_key())
        .map(|attr| attr.get_type(ctx))
}

/// Collect `root` and every nested operation in its regions in pre-order.
fn collect_operations(ctx: &Context, root: Ptr<Operation>) -> Vec<Ptr<Operation>> {
    let mut result = Vec::new();
    let mut pending = vec![root];
    while let Some(operation) = pending.pop() {
        let nested = {
            let op = operation.deref(ctx);
            op.regions()
                .flat_map(|region| region.deref(ctx).iter(ctx))
                .flat_map(|block| block.deref(ctx).iter(ctx))
                .collect::<Vec<_>>()
        };
        pending.extend(nested);
        result.push(operation);
    }
    result
}

/// Whether a semantic LLVM type needs no coercion to be stored in an enum
/// payload, so an address of it can escape freely.
fn is_byte_faithful(ctx: &mut Context, semantic_ty: TypeHandle) -> Result<bool> {
    let storage_ty = enum_payload_storage_type(ctx, semantic_ty).map_err(anyhow_to_pliron)?;
    Ok(storage_ty == semantic_ty)
}

/// Whether `semantic_ty` differs from `storage_ty` only by `bool` leaves.
///
/// Rewriting without bool canonicalization must leave the type unchanged (no
/// shared-memory pointer is genericized), and the two must agree on size and
/// alignment.
fn differs_only_in_bool_leaves(
    ctx: &mut Context,
    semantic_ty: TypeHandle,
    storage_ty: TypeHandle,
) -> Result<bool> {
    let without_bools = target_stable_storage_type(
        ctx,
        semantic_ty,
        StorageRewriteOptions {
            canonicalize_bool: false,
        },
        "enum payload storage",
    )
    .map_err(anyhow_to_pliron)?;
    if without_bools.ty != semantic_ty {
        return Ok(false);
    }
    let semantic_layout = llvm_type_size_align(ctx, semantic_ty);
    let storage_layout = llvm_type_size_align(ctx, storage_ty);
    Ok(semantic_layout.is_some() && semantic_layout == storage_layout)
}

fn anyhow_to_pliron(error: anyhow::Error) -> pliron::result::Error {
    pliron::input_error_noloc!("{}", error)
}

/// The semantic LLVM type a `mir.field_addr` result points to.
fn field_addr_result_pointee(ctx: &mut Context, op: Ptr<Operation>) -> Result<Option<TypeHandle>> {
    let result_ty = op.deref(ctx).get_result(0).get_type(ctx);
    let pointee = result_ty
        .deref(ctx)
        .downcast_ref::<MirPtrType>()
        .map(|ptr| ptr.pointee);
    match pointee {
        Some(pointee) => Ok(Some(convert_type(ctx, pointee).map_err(anyhow_to_pliron)?)),
        None => Ok(None),
    }
}

/// Whether every use of `address`, a pointer to a semantic type that still
/// needs coercion, is a struct or tuple projection that reaches a
/// byte-faithful field.
///
/// An address with no projection at all proves nothing and stays refused, so
/// a bare payload address keeps the original diagnostic.
fn uses_reach_only_faithful_fields(ctx: &mut Context, address: Value) -> Result<bool> {
    let uses: Vec<(Ptr<Operation>, usize)> = address
        .uses(ctx)
        .into_iter()
        .map(|usage| (usage.user_op(), usage.find_index(ctx)))
        .collect();
    let mut projected_any = false;
    for (user, index) in uses {
        // Debug records describe the address without reading through it.
        if Operation::get_op::<MirDbgValueOp>(user, ctx).is_some()
            || Operation::get_op::<MirDbgValueListOp>(user, ctx).is_some()
        {
            continue;
        }
        let Some(field_addr) = Operation::get_op::<MirFieldAddrOp>(user, ctx) else {
            return Ok(false);
        };
        if index != 0 {
            return Ok(false);
        }
        let projects_struct_or_tuple = field_addr
            .get_attr_aggregate_ty(ctx)
            .map(|attr| attr.get_type(ctx))
            .is_some_and(|aggregate| {
                let aggregate = aggregate.deref(ctx);
                aggregate.is::<MirStructType>() || aggregate.is::<MirTupleType>()
            });
        if !projects_struct_or_tuple {
            return Ok(false);
        }
        let Some(field_ty) = field_addr_result_pointee(ctx, user)? else {
            return Ok(false);
        };
        projected_any = true;
        if is_byte_faithful(ctx, field_ty)? {
            continue;
        }
        let projected = user.deref(ctx).get_result(0);
        if !uses_reach_only_faithful_fields(ctx, projected)? {
            return Ok(false);
        }
    }
    Ok(projected_any)
}

/// The canonical storage type of the payload `op` addresses, if `op` is an
/// enum payload `mir.field_addr` that conversion would refuse and its whole
/// use graph is proven to reach only byte-faithful fields.
fn provable_payload_storage_type(
    ctx: &mut Context,
    op: Ptr<Operation>,
) -> Result<Option<TypeHandle>> {
    let Some(field_addr) = Operation::get_op::<MirFieldAddrOp>(op, ctx) else {
        return Ok(None);
    };
    let Some(aggregate) = field_addr
        .get_attr_aggregate_ty(ctx)
        .map(|attr| attr.get_type(ctx))
    else {
        return Ok(None);
    };
    if !aggregate.deref(ctx).is::<MirEnumType>() {
        return Ok(None);
    }
    let Some(field_index) = field_addr
        .get_attr_field_index(ctx)
        .map(|attr| attr.0 as usize)
    else {
        return Ok(None);
    };
    let map = build_enum_slot_map(ctx, aggregate).map_err(anyhow_to_pliron)?;
    let Some(&semantic_ty) = map.field_llvm_types.get(field_index) else {
        return Ok(None);
    };
    let storage_ty = enum_payload_storage_type(ctx, semantic_ty).map_err(anyhow_to_pliron)?;
    if storage_ty == semantic_ty || !differs_only_in_bool_leaves(ctx, semantic_ty, storage_ty)? {
        return Ok(None);
    }
    let address = op.deref(ctx).get_result(0);
    if !uses_reach_only_faithful_fields(ctx, address)? {
        return Ok(None);
    }
    Ok(Some(storage_ty))
}

/// Prove and stamp every canonical enum payload address that only reaches
/// byte-faithful fields.
///
/// Must run after the final MIR-producing transform and immediately before
/// dialect conversion. The attribute is a lowering-private capability: input
/// MIR that already carries it is rejected.
pub(crate) fn prepare_enum_payload_leaf_addresses(
    ctx: &mut Context,
    root: Ptr<Operation>,
) -> Result<()> {
    let operations = collect_operations(ctx, root);
    for &operation in &operations {
        if proven_leaf_projection_storage_type(ctx, operation).is_some() {
            return pliron::input_err_noloc!(
                "enum payload leaf-projection lowering facts must be created by mir-lower preparation, not supplied by input MIR"
            );
        }
    }

    let mut proven = Vec::new();
    for operation in operations {
        if let Some(storage_ty) = provable_payload_storage_type(ctx, operation)? {
            proven.push((operation, storage_ty));
        }
    }
    for (operation, storage_ty) in proven {
        operation
            .deref_mut(ctx)
            .attributes
            .set(attr_key(), TypeAttr::new(storage_ty));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::convert::ops::test_util::*;
    use dialect_mir::ops as mir;
    use dialect_mir::types::EnumVariant;
    use llvm_export::ops as llvm;
    use pliron::basic_block::BasicBlock;
    use pliron::builtin::types::{FP32Type, IntegerType, Signedness};
    use pliron::op::Op;

    /// `Counter { value: f32, active: bool }` and `enum E { A(Counter), B }`
    /// with a `u32` tag at byte 0 and the payload at byte 4.
    struct Fixture {
        enum_ty: TypeHandle,
        counter: TypeHandle,
        f32_ty: TypeHandle,
        bool_ty: TypeHandle,
    }

    fn fixture(ctx: &mut Context) -> Fixture {
        let f32_ty: TypeHandle = FP32Type::get(ctx).into();
        let bool_ty: TypeHandle = IntegerType::get(ctx, 1, Signedness::Signless).into();
        let counter: TypeHandle = MirStructType::get_with_full_layout(
            ctx,
            "Counter".into(),
            vec!["value".into(), "active".into()],
            vec![f32_ty, bool_ty],
            vec![0, 1],
            vec![0, 8],
            16,
            8,
        )
        .into();
        let tag: TypeHandle = IntegerType::get(ctx, 32, Signedness::Unsigned).into();
        let enum_ty: TypeHandle = MirEnumType::get_with_layout(
            ctx,
            "E".into(),
            tag,
            vec![0, 1],
            vec![
                EnumVariant::new_with_layout("A".into(), vec![counter], vec![8], vec![16]),
                EnumVariant::unit("B".into()),
            ],
            0,
            24,
            8,
        )
        .into();
        Fixture {
            enum_ty,
            counter,
            f32_ty,
            bool_ty,
        }
    }

    fn field_addr(
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        base: Value,
        field_ty: TypeHandle,
        index: u32,
    ) -> Ptr<Operation> {
        let ptr_ty: TypeHandle = MirPtrType::get_generic(ctx, field_ty, true).into();
        let op = mir::MirFieldAddrOp::build(ctx, base, ptr_ty, index).expect("field_addr build");
        op.insert_at_back(block, ctx);
        op
    }

    /// Load through `address` and store the value back, so the address is
    /// both read and written with `ty`.
    fn load_and_store(ctx: &mut Context, block: Ptr<BasicBlock>, address: Value, ty: TypeHandle) {
        let load = Operation::new(
            ctx,
            mir::MirLoadOp::get_concrete_op_info(),
            vec![ty],
            vec![address],
            vec![],
            0,
        );
        load.insert_at_back(block, ctx);
        let value = load.deref(ctx).get_result(0);
        let store = Operation::new(
            ctx,
            mir::MirStoreOp::get_concrete_op_info(),
            vec![],
            vec![address, value],
            vec![],
            0,
        );
        store.insert_at_back(block, ctx);
    }

    fn expect_refused(ctx: &mut Context, module: Ptr<Operation>) {
        let err = crate::lower_mir_to_llvm(ctx, module)
            .expect_err("the payload address must stay refused");
        assert!(
            err.err.to_string().contains("canonical storage type"),
            "unexpected error: {}",
            err.err
        );
    }

    /// `&mut c.value` beside a bool: the payload address only feeds a
    /// projection to an `f32`, so it lowers, with the field read and written
    /// as `f32` through the enum's own bytes.
    #[test]
    fn field_beside_bool_is_addressable() {
        let mut ctx = make_ctx();
        let f = fixture(&mut ctx);
        let enum_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, f.enum_ty, true).into();
        let (module, block) = build_kernel(&mut ctx, vec![enum_ptr], vec![]);
        let base = block.deref(&ctx).get_argument(0);
        let payload = field_addr(&mut ctx, block, base, f.counter, 0);
        let payload = payload.deref(&ctx).get_result(0);
        let value = field_addr(&mut ctx, block, payload, f.f32_ty, 0);
        let value = value.deref(&ctx).get_result(0);
        load_and_store(&mut ctx, block, value, f.f32_ty);
        append_mir_return(&mut ctx, block, vec![]);

        crate::lower_mir_to_llvm(&mut ctx, module)
            .expect("a byte-faithful field of a bool payload must be addressable");
        let body = kernel_blocks(&ctx, module);
        assert_eq!(count_ops::<llvm::GetElementPtrOp>(&ctx, &body), 2);
        assert_eq!(count_ops::<llvm::LoadOp>(&ctx, &body), 1);
        assert_eq!(count_ops::<llvm::StoreOp>(&ctx, &body), 1);
    }

    /// `&mut c.active` reaches the bool itself, whose bytes are canonical.
    #[test]
    fn bool_field_stays_refused() {
        let mut ctx = make_ctx();
        let f = fixture(&mut ctx);
        let enum_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, f.enum_ty, true).into();
        let (module, block) = build_kernel(&mut ctx, vec![enum_ptr], vec![]);
        let base = block.deref(&ctx).get_argument(0);
        let payload = field_addr(&mut ctx, block, base, f.counter, 0);
        let payload = payload.deref(&ctx).get_result(0);
        let flag = field_addr(&mut ctx, block, payload, f.bool_ty, 1);
        let flag = flag.deref(&ctx).get_result(0);
        load_and_store(&mut ctx, block, flag, f.bool_ty);
        append_mir_return(&mut ctx, block, vec![]);
        expect_refused(&mut ctx, module);
    }

    /// One proven projection does not cover a second use that reads the
    /// whole payload with its semantic type.
    #[test]
    fn payload_load_beside_a_projection_stays_refused() {
        let mut ctx = make_ctx();
        let f = fixture(&mut ctx);
        let enum_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, f.enum_ty, true).into();
        let (module, block) = build_kernel(&mut ctx, vec![enum_ptr], vec![]);
        let base = block.deref(&ctx).get_argument(0);
        let payload = field_addr(&mut ctx, block, base, f.counter, 0);
        let payload = payload.deref(&ctx).get_result(0);
        let value = field_addr(&mut ctx, block, payload, f.f32_ty, 0);
        let value = value.deref(&ctx).get_result(0);
        load_and_store(&mut ctx, block, value, f.f32_ty);
        load_and_store(&mut ctx, block, payload, f.counter);
        append_mir_return(&mut ctx, block, vec![]);
        expect_refused(&mut ctx, module);
    }

    /// A payload that also stores a shared-memory pointer as a generic one
    /// may change size between its semantic and storage forms, so field
    /// offsets computed from the semantic layout are not trusted, even for
    /// a `u32` field that is itself byte-faithful.
    #[test]
    fn shared_pointer_payload_stays_refused() {
        let mut ctx = make_ctx();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let bool_ty: TypeHandle = IntegerType::get(&ctx, 1, Signedness::Signless).into();
        let shared: TypeHandle = MirPtrType::get_shared(&mut ctx, u32_ty, true).into();
        let payload_ty: TypeHandle = MirStructType::get_with_full_layout(
            &mut ctx,
            "Mixed".into(),
            vec!["ptr".into(), "count".into(), "active".into()],
            vec![shared, u32_ty, bool_ty],
            vec![0, 1, 2],
            vec![0, 8, 12],
            16,
            8,
        )
        .into();
        let tag: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let enum_ty: TypeHandle = MirEnumType::get_with_layout(
            &mut ctx,
            "E".into(),
            tag,
            vec![0, 1],
            vec![
                EnumVariant::new_with_layout("A".into(), vec![payload_ty], vec![8], vec![16]),
                EnumVariant::unit("B".into()),
            ],
            0,
            24,
            8,
        )
        .into();
        let enum_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, enum_ty, true).into();
        let (module, block) = build_kernel(&mut ctx, vec![enum_ptr], vec![]);
        let base = block.deref(&ctx).get_argument(0);
        let payload = field_addr(&mut ctx, block, base, payload_ty, 0);
        let payload = payload.deref(&ctx).get_result(0);
        let count = field_addr(&mut ctx, block, payload, u32_ty, 1);
        let count = count.deref(&ctx).get_result(0);
        load_and_store(&mut ctx, block, count, u32_ty);
        append_mir_return(&mut ctx, block, vec![]);
        expect_refused(&mut ctx, module);
    }

    /// The capability is lowering-private: input MIR cannot claim it.
    #[test]
    fn input_cannot_supply_the_capability() {
        let mut ctx = make_ctx();
        let f = fixture(&mut ctx);
        let enum_ptr: TypeHandle = MirPtrType::get_generic(&mut ctx, f.enum_ty, true).into();
        let (module, block) = build_kernel(&mut ctx, vec![enum_ptr], vec![]);
        let base = block.deref(&ctx).get_argument(0);
        let payload = field_addr(&mut ctx, block, base, f.counter, 0);
        payload
            .deref_mut(&ctx)
            .attributes
            .set(attr_key(), TypeAttr::new(f.counter));
        append_mir_return(&mut ctx, block, vec![]);
        let err = crate::lower_mir_to_llvm(&mut ctx, module)
            .expect_err("a pre-stamped capability must be rejected");
        assert!(
            err.err
                .to_string()
                .contains("must be created by mir-lower preparation"),
            "unexpected error: {}",
            err.err
        );
    }
}
