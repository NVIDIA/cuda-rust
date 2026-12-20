/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Storing into an enum payload whose storage type differs from its usage
//! type.
//!
//! Two payload types are not stored in the form they are used:
//!
//! ```text
//!   used as:     bool (i1)             ptr to shared (addrspace 3)
//!   stored as:   full i8 byte          generic ptr
//! ```
//!
//! Building or unpacking a whole enum VALUE converts between the two forms on
//! the spot. A raw POINTER to the payload bytes cannot: it escapes, and every
//! load or store made through it later uses the usage type against bytes laid
//! out in the storage type. mir-lower refuses to hand out such a pointer.
//!
//! That refusal fired on an ordinary field write:
//!
//! ```rust,ignore
//! if let Flag::On(b) = &mut flag { *b = value }
//! ```
//!
//! MIR turns this into `(_flag as On).0 = value`, and the obvious translation
//! is "take the payload's address, store through it". This module translates
//! it without any payload address by rebuilding the whole enum:
//!
//! ```text
//!   (_flag as On).0 = v   ->   _e  = load _flag             // whole enum out
//!                              _e' = construct_enum On(v)   // new payload in
//!                              store _e' -> _flag           // whole enum back
//! ```
//!
//! Why this is correct:
//!
//! - `construct_enum` converts each payload to its storage form on the way
//!   in. That is exactly the conversion a raw address could not carry.
//! - Valid MIR only writes a variant's field when the enum already holds that
//!   variant, so rebuilding the same variant keeps the discriminant.
//! - In a variant with several fields, the untouched ones are read out of the
//!   loaded value and passed back in unchanged.
//!
//! A write can also reach below the payload, into a field of a struct or
//! tuple payload:
//!
//! ```rust,ignore
//! if let Some(p) = &mut pair_opt { p.x += 1 }    // Pair { x: i64, flag: bool }
//! ```
//!
//! After reference propagation the destination is `((_e as Some).0).0`. The
//! payload `Pair` contains a bool, so it uses canonical storage as a whole,
//! even though the field written is an `i64`. The same rebuild applies, with
//! one more step: the old payload is read out of the loaded enum, the new
//! value is inserted along the remaining field path, and the updated payload
//! goes into `construct_enum`:
//!
//! ```text
//!   ((_e as Some).0).0 = v   ->   _e  = load _e
//!                                 _p  = extract payload 0 of Some from _e
//!                                 _p' = insert_field _p[0] = v
//!                                 _e' = construct_enum Some(_p')
//!                                 store _e' -> _e
//! ```
//!
//! Only struct and tuple fields are followed below the payload. Any other
//! projection (a deref, an index, a nested downcast, a union field) keeps the
//! address path and its fail-closed refusal.

use pliron::basic_block::BasicBlock;
use pliron::context::{Context, Ptr};
use pliron::location::Location;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;
use rustc_public::CrateDefType;
use rustc_public::mir;
use rustc_public_bridge::IndexedVal;

use crate::error::{TranslationErr, TranslationResult};
use crate::translator::rvalue;
use crate::translator::types;
use crate::translator::values::ValueMap;

/// The enum place, variant and field an assignment destination names, when it
/// writes into a payload whose bytes use canonical storage.
pub(crate) struct CanonicalPayloadStore {
    /// The enum place: the destination without its `Downcast` and the
    /// projections after it.
    pub(crate) enum_place: mir::Place,
    /// The enum's Rust type.
    pub(crate) enum_rust_ty: rustc_public::ty::Ty,
    /// Variant named by the `Downcast`.
    pub(crate) variant: usize,
    /// Field within that variant.
    pub(crate) field: usize,
    /// Struct or tuple fields below the payload field, outermost first, each
    /// with the translated type of the field it names. Empty when the
    /// destination is the payload field itself.
    pub(crate) inner_path: Vec<(usize, TypeHandle)>,
}

/// A canonical enum-payload destination whose enclosing enum address was
/// materialized before a call.
pub(crate) struct PreparedCanonicalPayloadStore {
    enum_ptr: Value,
    store: CanonicalPayloadStore,
}

/// Classify an assignment destination.
///
/// `None` for every destination the ordinary address path still owns: a
/// payload whose storage equals its semantic type, a place that names no
/// payload, or an enum type this importer cannot resolve.
pub(crate) fn classify(
    ctx: &mut Context,
    body: &mir::Body,
    place: &mir::Place,
) -> TranslationResult<Option<CanonicalPayloadStore>> {
    let projection = &place.projection;
    // The destination is `enum_place`, a `Downcast`, the payload `Field`, and
    // then nothing but struct or tuple `Field`s. The last `Downcast` is the
    // only candidate: an earlier one is followed by a second `Downcast`.
    let Some(downcast_at) = projection
        .iter()
        .rposition(|elem| matches!(elem, mir::ProjectionElem::Downcast(_)))
    else {
        return Ok(None);
    };
    let (
        Some(mir::ProjectionElem::Downcast(variant)),
        Some(mir::ProjectionElem::Field(field, field_ty)),
    ) = (projection.get(downcast_at), projection.get(downcast_at + 1))
    else {
        return Ok(None);
    };
    let mut inner_rust_path = Vec::with_capacity(projection.len() - downcast_at - 2);
    for elem in &projection[downcast_at + 2..] {
        let mir::ProjectionElem::Field(index, ty) = elem else {
            return Ok(None);
        };
        inner_rust_path.push((*index, *ty));
    }

    let enum_place = mir::Place {
        local: place.local,
        projection: projection[..downcast_at].to_vec(),
    };
    let Ok(enum_rust_ty) = enum_place.ty(body.locals()) else {
        return Ok(None);
    };
    let enum_ty = types::translate_type(ctx, &enum_rust_ty)?;
    if !enum_ty.deref(ctx).is::<dialect_mir::types::MirEnumType>() {
        return Ok(None);
    }

    let field_type = types::translate_type(ctx, field_ty)?;
    if !rvalue::enum_payload_needs_storage_coercion_pub(ctx, field_type) {
        return Ok(None);
    }

    // Every step below the payload must be a struct or tuple field, which
    // `insert_field` can replace by value.
    let mut inner_path = Vec::with_capacity(inner_rust_path.len());
    let mut aggregate_ty = field_type;
    for (index, inner_rust_ty) in &inner_rust_path {
        if !is_struct_or_tuple(ctx, aggregate_ty) {
            return Ok(None);
        }
        aggregate_ty = types::translate_type(ctx, inner_rust_ty)?;
        inner_path.push((*index, aggregate_ty));
    }

    Ok(Some(CanonicalPayloadStore {
        enum_place,
        enum_rust_ty,
        variant: IndexedVal::to_index(variant),
        field: *field,
        inner_path,
    }))
}

fn is_struct_or_tuple(ctx: &Context, ty: TypeHandle) -> bool {
    let ty = ty.deref(ctx);
    ty.is::<dialect_mir::types::MirStructType>() || ty.is::<dialect_mir::types::MirTupleType>()
}

/// Materialize the enclosing enum address for a canonical payload call
/// destination.
///
/// Keeping the typed payload metadata together with the address lets the
/// result write happen after the callee without re-evaluating the MIR place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_call_store(
    ctx: &mut Context,
    body: &mir::Body,
    value_map: &ValueMap,
    store: CanonicalPayloadStore,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<Option<(PreparedCanonicalPayloadStore, Option<Ptr<Operation>>)>> {
    let Some((enum_ptr, prev)) = rvalue::translate_place_address(
        ctx,
        body,
        value_map,
        &store.enum_place,
        /* is_mutable */ true,
        block_ptr,
        prev_op,
        loc,
    )?
    else {
        return Ok(None);
    };

    Ok(Some((
        PreparedCanonicalPayloadStore { enum_ptr, store },
        prev,
    )))
}

/// Rebuild a canonical enum payload through an address prepared before a call.
pub(crate) fn rebuild_and_store_prepared(
    ctx: &mut Context,
    prepared: &PreparedCanonicalPayloadStore,
    new_value: Value,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<Ptr<Operation>> {
    let enum_ty = types::translate_type(ctx, &prepared.store.enum_rust_ty)?;
    rebuild_and_store_at_ptr(
        ctx,
        &prepared.store,
        prepared.enum_ptr,
        enum_ty,
        new_value,
        block_ptr,
        prev_op,
        loc,
    )
}

/// Rebuild the enum around `new_value` and store it back.
///
/// `Ok(None)` when the enum place has no address to load from and store to,
/// which leaves the caller on its existing path and its loud refusal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_and_store(
    ctx: &mut Context,
    body: &mir::Body,
    value_map: &ValueMap,
    store: &CanonicalPayloadStore,
    new_value: Value,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<Option<Option<Ptr<Operation>>>> {
    let enum_ty = types::translate_type(ctx, &store.enum_rust_ty)?;

    let Some((enum_ptr, prev)) = rvalue::translate_place_address(
        ctx,
        body,
        value_map,
        &store.enum_place,
        /* is_mutable */ true,
        block_ptr,
        prev_op,
        loc.clone(),
    )?
    else {
        return Ok(None);
    };

    Ok(Some(Some(rebuild_and_store_at_ptr(
        ctx, store, enum_ptr, enum_ty, new_value, block_ptr, prev, loc,
    )?)))
}

#[allow(clippy::too_many_arguments)]
fn rebuild_and_store_at_ptr(
    ctx: &mut Context,
    store: &CanonicalPayloadStore,
    enum_ptr: Value,
    enum_ty: TypeHandle,
    new_value: Value,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> TranslationResult<Ptr<Operation>> {
    let (load_op, enum_value) = emit_load(ctx, enum_ptr, enum_ty, block_ptr, prev_op, loc.clone());
    let mut prev = Some(load_op);

    let field_count = {
        let ty_obj = enum_ty.deref(ctx);
        let enum_ty_ref = ty_obj
            .downcast_ref::<dialect_mir::types::MirEnumType>()
            .expect("classify resolved this enum type");
        match enum_ty_ref.get_variant(store.variant) {
            Some(variant) => variant.field_types.len(),
            None => {
                return pliron::input_err!(
                    loc,
                    TranslationErr::unsupported(format!(
                        "payload store: variant {} is out of bounds for the enum",
                        store.variant
                    ))
                );
            }
        }
    };

    let mut payload_values = Vec::with_capacity(field_count);
    for field in 0..field_count {
        let field_rust_ty = payload_field_type(&store.enum_rust_ty, store.variant, field, &loc)?;
        if field == store.field && store.inner_path.is_empty() {
            payload_values.push(new_value);
            continue;
        }
        let (value, next) = rvalue::apply_enum_field_projection_pub(
            ctx,
            enum_value,
            &store.enum_rust_ty,
            IndexedVal::to_val(store.variant),
            field,
            &field_rust_ty,
            block_ptr,
            prev,
            loc.clone(),
        )?;
        prev = next;
        if field == store.field {
            let (updated, next) = insert_along_path(
                ctx,
                value,
                &store.inner_path,
                new_value,
                block_ptr,
                prev,
                loc.clone(),
            );
            payload_values.push(updated);
            prev = next;
            continue;
        }
        payload_values.push(value);
    }

    let construct = Operation::new(
        ctx,
        dialect_mir::ops::MirConstructEnumOp::get_concrete_op_info(),
        vec![enum_ty],
        payload_values,
        vec![],
        0,
    );
    construct.deref_mut(ctx).set_loc(loc.clone());
    dialect_mir::ops::MirConstructEnumOp::new(construct).set_attr_construct_enum_variant_index(
        ctx,
        dialect_mir::attributes::VariantIndexAttr(store.variant as u32),
    );
    match prev {
        Some(p) => construct.insert_after(ctx, p),
        None => construct.insert_at_front(block_ptr, ctx),
    }
    let rebuilt = construct.deref(ctx).get_result(0);

    Ok(emit_store(
        ctx,
        rebuilt,
        enum_ptr,
        block_ptr,
        Some(construct),
        loc,
    ))
}

/// The Rust type of one payload field, read from the enum's own definition.
fn payload_field_type(
    enum_rust_ty: &rustc_public::ty::Ty,
    variant: usize,
    field: usize,
    loc: &Location,
) -> TranslationResult<rustc_public::ty::Ty> {
    use rustc_public::ty::{RigidTy, TyKind};

    let TyKind::RigidTy(RigidTy::Adt(adt_def, args)) = enum_rust_ty.kind() else {
        return pliron::input_err!(
            loc.clone(),
            TranslationErr::unsupported("payload store: the destination is not an ADT".to_string())
        );
    };
    let variants = adt_def.variants();
    let Some(variant_def) = variants.get(variant) else {
        return pliron::input_err!(
            loc.clone(),
            TranslationErr::unsupported(format!(
                "payload store: variant {variant} is out of bounds"
            ))
        );
    };
    let fields = variant_def.fields();
    let Some(field_def) = fields.get(field) else {
        return pliron::input_err!(
            loc.clone(),
            TranslationErr::unsupported(format!("payload store: field {field} is out of bounds"))
        );
    };
    Ok(field_def.ty_with_args(&args))
}

/// Replace the field `path` names inside `aggregate` with `new_value`.
///
/// Reads each enclosing aggregate on the way down with `extract_field`, then
/// writes back up with `insert_field`, innermost first. With an empty path the
/// result is `new_value` itself.
fn insert_along_path(
    ctx: &mut Context,
    aggregate: Value,
    path: &[(usize, TypeHandle)],
    new_value: Value,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> (Value, Option<Ptr<Operation>>) {
    if path.is_empty() {
        return (new_value, prev_op);
    }
    let mut prev = prev_op;

    // enclosing[k] is the aggregate that path[k] indexes into.
    let mut enclosing = Vec::with_capacity(path.len());
    enclosing.push(aggregate);
    for &(field, field_ty) in &path[..path.len() - 1] {
        let base = *enclosing.last().expect("starts with the payload");
        let op = Operation::new(
            ctx,
            dialect_mir::ops::MirExtractFieldOp::get_concrete_op_info(),
            vec![field_ty],
            vec![base],
            vec![],
            0,
        );
        op.deref_mut(ctx).set_loc(loc.clone());
        dialect_mir::ops::MirExtractFieldOp::new(op)
            .set_attr_index(ctx, dialect_mir::attributes::FieldIndexAttr(field as u32));
        insert_op(ctx, op, block_ptr, prev);
        prev = Some(op);
        enclosing.push(op.deref(ctx).get_result(0));
    }

    let mut current = new_value;
    for ((field, _), base) in path.iter().zip(enclosing).rev() {
        let base_ty = base.get_type(ctx);
        let op = Operation::new(
            ctx,
            dialect_mir::ops::MirInsertFieldOp::get_concrete_op_info(),
            vec![base_ty],
            vec![base, current],
            vec![],
            0,
        );
        op.deref_mut(ctx).set_loc(loc.clone());
        dialect_mir::ops::MirInsertFieldOp::new(op)
            .set_attr_insert_index(ctx, dialect_mir::attributes::FieldIndexAttr(*field as u32));
        insert_op(ctx, op, block_ptr, prev);
        prev = Some(op);
        current = op.deref(ctx).get_result(0);
    }
    (current, prev)
}

fn insert_op(
    ctx: &mut Context,
    op: Ptr<Operation>,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
) {
    match prev_op {
        Some(p) => op.insert_after(ctx, p),
        None => op.insert_at_front(block_ptr, ctx),
    }
}

fn emit_store(
    ctx: &mut Context,
    value: Value,
    slot: Value,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> Ptr<Operation> {
    let op = Operation::new(
        ctx,
        dialect_mir::ops::MirStoreOp::get_concrete_op_info(),
        vec![],
        vec![slot, value],
        vec![],
        0,
    );
    op.deref_mut(ctx).set_loc(loc);
    match prev_op {
        Some(p) => op.insert_after(ctx, p),
        None => op.insert_at_front(block_ptr, ctx),
    }
    op
}

fn emit_load(
    ctx: &mut Context,
    slot: Value,
    pointee: TypeHandle,
    block_ptr: Ptr<BasicBlock>,
    prev_op: Option<Ptr<Operation>>,
    loc: Location,
) -> (Ptr<Operation>, Value) {
    let op = Operation::new(
        ctx,
        dialect_mir::ops::MirLoadOp::get_concrete_op_info(),
        vec![pointee],
        vec![slot],
        vec![],
        0,
    );
    op.deref_mut(ctx).set_loc(loc);
    match prev_op {
        Some(p) => op.insert_after(ctx, p),
        None => op.insert_at_front(block_ptr, ctx),
    }
    let value = op.deref(ctx).get_result(0);
    (op, value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dialect_mir::ops::{MirExtractFieldOp, MirInsertFieldOp};
    use dialect_mir::types::{MirStructType, MirTupleType};
    use pliron::builtin::types::{FP32Type, IntegerType, Signedness};
    use pliron::common_traits::Verify;

    /// `Nested { inner: (f32, bool), tag: u8 }`, the shape of the
    /// `mutate_deep_payload_field` kernel in the `enum_payload_addr` example.
    struct Fixture {
        ctx: Context,
        block: Ptr<BasicBlock>,
        nested: Value,
        f32_ty: TypeHandle,
        u8_ty: TypeHandle,
        tuple_ty: TypeHandle,
    }

    fn fixture() -> Fixture {
        let mut ctx = Context::new();
        crate::translator::register_dialects(&mut ctx);
        let f32_ty: TypeHandle = FP32Type::get(&ctx).into();
        let bool_ty: TypeHandle = IntegerType::get(&ctx, 1, Signedness::Signless).into();
        let u8_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
        let tuple_ty: TypeHandle = MirTupleType::get(&mut ctx, vec![f32_ty, bool_ty]).into();
        let nested_ty: TypeHandle = MirStructType::get(
            &mut ctx,
            "Nested".into(),
            vec!["inner".into(), "tag".into()],
            vec![tuple_ty, u8_ty],
        )
        .into();
        let block = BasicBlock::new(&mut ctx, None, vec![nested_ty, f32_ty, u8_ty]);
        let nested = block.deref(&ctx).get_argument(0);
        Fixture {
            ctx,
            block,
            nested,
            f32_ty,
            u8_ty,
            tuple_ty,
        }
    }

    /// The ops in the block, as (kind, field index), each one verified.
    fn emitted(ctx: &Context, block: Ptr<BasicBlock>) -> Vec<(&'static str, u32)> {
        block
            .iter(ctx)
            .map(|op| {
                if Operation::get_opid(op, ctx) == MirExtractFieldOp::get_opid_static() {
                    let extract = MirExtractFieldOp::new(op);
                    assert!(extract.verify(ctx).is_ok(), "extract_field verifies");
                    ("extract", extract.get_attr_index(ctx).unwrap().0)
                } else if Operation::get_opid(op, ctx) == MirInsertFieldOp::get_opid_static() {
                    let insert = MirInsertFieldOp::new(op);
                    assert!(insert.verify(ctx).is_ok(), "insert_field verifies");
                    ("insert", insert.get_attr_insert_index(ctx).unwrap().0)
                } else {
                    panic!("unexpected op in the rebuild path");
                }
            })
            .collect()
    }

    #[test]
    fn empty_path_returns_the_new_value_and_emits_nothing() {
        let Fixture {
            mut ctx,
            block,
            nested,
            ..
        } = fixture();
        let (result, prev) = insert_along_path(
            &mut ctx,
            nested,
            &[],
            nested,
            block,
            None,
            Location::Unknown,
        );
        assert_eq!(result, nested);
        assert!(prev.is_none());
        assert!(emitted(&ctx, block).is_empty());
    }

    #[test]
    fn one_level_path_inserts_into_the_payload() {
        let Fixture {
            mut ctx,
            block,
            nested,
            u8_ty,
            ..
        } = fixture();
        let new_tag = block.deref(&ctx).get_argument(2);
        let (result, prev) = insert_along_path(
            &mut ctx,
            nested,
            &[(1, u8_ty)],
            new_tag,
            block,
            None,
            Location::Unknown,
        );
        assert_eq!(emitted(&ctx, block), vec![("insert", 1)]);
        assert_eq!(result.get_type(&ctx), nested.get_type(&ctx));
        assert_eq!(prev.map(|op| op.deref(&ctx).get_result(0)), Some(result));
    }

    /// `n.inner.0 = v`: read `inner` out, put `v` into it, put it back.
    #[test]
    fn two_level_path_extracts_down_and_inserts_back_up() {
        let Fixture {
            mut ctx,
            block,
            nested,
            f32_ty,
            tuple_ty,
            ..
        } = fixture();
        let new_value = block.deref(&ctx).get_argument(1);
        let (result, prev) = insert_along_path(
            &mut ctx,
            nested,
            &[(0, tuple_ty), (0, f32_ty)],
            new_value,
            block,
            None,
            Location::Unknown,
        );
        assert_eq!(
            emitted(&ctx, block),
            vec![("extract", 0), ("insert", 0), ("insert", 0)]
        );
        assert_eq!(result.get_type(&ctx), nested.get_type(&ctx));
        // The outer insert takes the payload and the updated tuple.
        let outer = prev.expect("the outer insert is the last op");
        assert_eq!(outer.deref(&ctx).get_operand(0), nested);
        assert_eq!(outer.deref(&ctx).get_operand(1).get_type(&ctx), tuple_ty);
    }
}
