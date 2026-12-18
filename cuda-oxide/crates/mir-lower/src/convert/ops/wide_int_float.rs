/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! 128-bit integer <-> float casts, expanded into 64-bit-safe LLVM IR.
//!
//! On CPU targets `i128 as f64` and `f64 as u128` become compiler-builtins
//! calls (`__floattidf`, `__fixunsdfti`, ...). The device has no such library,
//! and only LLVM 23's NVPTX backend expands these conversions on its own; the
//! LLVM 21/22 `llc` releases cuda-oxide also supports, and libNVVM, are left
//! with a call they cannot resolve. So mir-lower expands them itself, using
//! only operations every supported backend handles: 128-bit integer logic and
//! shifts, `llvm.ctlz.i64`, and one hardware 64-bit `uitofp`.
//!
//! # Integer -> float
//!
//! A magnitude that fits in 64 bits converts with one `uitofp`, which rounds
//! correctly by itself. A wider one is normalized so its leading one sits at
//! bit 127; the top 64 bits then go through `uitofp`, with every bit below
//! them folded into bit 0 as a sticky bit. That keeps the rounding exact: the
//! float keeps at most 53 bits, so bit 0 lies below the rounding position,
//! where only "is anything below nonzero" matters. The result, in
//! `[2^63, 2^64]`, is scaled back by adding the shift to its exponent field.
//! For `f32`, a magnitude that rounds to `2^128` lands exactly on the
//! infinity encoding (exponent 255, mantissa 0), which is the correctly
//! rounded result. Signed sources convert their magnitude and set the sign
//! bit afterwards; round-to-nearest-even is symmetric, so this is exact too.
//!
//! # Float -> integer
//!
//! Rust's `as` truncates toward zero, maps NaN to 0, and saturates at the
//! destination's bounds. The expansion decodes the float's fields as
//! integers, shifts the significand (implicit bit included) left or right by
//! the unbiased exponent minus the mantissa width, and selects the special
//! cases: NaN -> 0, `|x| < 1` -> 0, out of range -> `MIN`/`MAX` by sign, and
//! for unsigned destinations any negative input -> 0. Shift amounts are masked
//! to 0..=127 so that lanes a later `select` discards never produce poison.

use super::cast::float_bit_width as float_type_bit_width;
use crate::helpers;
use llvm_export::attributes::{ICmpPredicateAttr, IntegerOverflowFlagsAttr};
use llvm_export::op_interfaces::{BinArithOp, CastOpInterface, IntBinArithOpWithOverflowFlag};
use llvm_export::ops as llvm;
use llvm_export::types::FuncType;
use pliron::builtin::attributes::{BoolAttr, IntegerAttr};
use pliron::builtin::op_interfaces::CallOpCallable;
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::{Context, Ptr};
use pliron::irbuild::dialect_conversion::DialectConversionRewriter;
use pliron::irbuild::inserter::Inserter;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::result::Result;
use pliron::r#type::TypeHandle;
use pliron::utils::apint::APInt;
use pliron::value::Value;
use std::num::NonZeroUsize;

/// The only integer width above 64 bits that Rust has.
pub(crate) const WIDE_INT_BITS: u32 = 128;

/// Bit layout of an IEEE binary float format the expansion handles.
#[derive(Clone, Copy, Debug)]
struct FloatFormat {
    /// Total width in bits.
    bits: u32,
    /// Explicitly stored mantissa bits (the implicit leading one excluded).
    mantissa_bits: u32,
    /// Exponent bias.
    bias: u32,
}

impl FloatFormat {
    /// The format of a float type `bits` wide, if the expansion supports it.
    fn of_width(bits: usize) -> Option<Self> {
        match bits {
            16 => Some(Self {
                bits: 16,
                mantissa_bits: 10,
                bias: 15,
            }),
            32 => Some(Self {
                bits: 32,
                mantissa_bits: 23,
                bias: 127,
            }),
            64 => Some(Self {
                bits: 64,
                mantissa_bits: 52,
                bias: 1023,
            }),
            _ => None,
        }
    }

    /// Mask of the biased exponent field, shifted down to bit 0.
    fn exponent_mask(self) -> u128 {
        (1u128 << (self.bits - 1 - self.mantissa_bits)) - 1
    }

    /// Bits of positive infinity (all-ones exponent, zero mantissa).
    fn infinity_bits(self) -> u128 {
        self.exponent_mask() << self.mantissa_bits
    }

    /// The sign bit.
    fn sign_bit(self) -> u128 {
        1u128 << (self.bits - 1)
    }
}

/// Small IR builder over the conversion rewriter, so the expansion reads as
/// the algorithm rather than as op plumbing. Every method inserts its op at
/// the rewriter's insertion point and returns the op's result.
struct Builder<'a> {
    ctx: &'a mut Context,
    rewriter: &'a mut DialectConversionRewriter,
}

impl Builder<'_> {
    fn insert(&mut self, op: Ptr<Operation>) -> Value {
        self.rewriter.insert_operation(self.ctx, op);
        op.deref(self.ctx).get_result(0)
    }

    fn int_ty(&mut self, width: u32) -> TypeHandle {
        IntegerType::get(self.ctx, width, Signedness::Signless).into()
    }

    fn constant(&mut self, width: u32, value: u128) -> Value {
        let ty = IntegerType::get(self.ctx, width, Signedness::Signless);
        let width = NonZeroUsize::new(width as usize).expect("integer widths are non-zero");
        let attr = IntegerAttr::new(ty, APInt::from_u128(value, width));
        let op = llvm::ConstantOp::new(self.ctx, Box::new(attr)).get_operation();
        self.insert(op)
    }

    fn icmp(&mut self, pred: ICmpPredicateAttr, lhs: Value, rhs: Value) -> Value {
        let op = llvm::ICmpOp::new(self.ctx, pred, lhs, rhs).get_operation();
        self.insert(op)
    }

    fn select(&mut self, cond: Value, on_true: Value, on_false: Value) -> Value {
        let op = llvm::SelectOp::new(self.ctx, cond, on_true, on_false).get_operation();
        self.insert(op)
    }

    fn and(&mut self, lhs: Value, rhs: Value) -> Value {
        let op = llvm::AndOp::new(self.ctx, lhs, rhs).get_operation();
        self.insert(op)
    }

    fn or(&mut self, lhs: Value, rhs: Value) -> Value {
        let op = llvm::OrOp::new(self.ctx, lhs, rhs).get_operation();
        self.insert(op)
    }

    fn add(&mut self, lhs: Value, rhs: Value) -> Value {
        let flags = IntegerOverflowFlagsAttr::default();
        let op = llvm::AddOp::new_with_overflow_flag(self.ctx, lhs, rhs, flags).get_operation();
        self.insert(op)
    }

    fn sub(&mut self, lhs: Value, rhs: Value) -> Value {
        let flags = IntegerOverflowFlagsAttr::default();
        let op = llvm::SubOp::new_with_overflow_flag(self.ctx, lhs, rhs, flags).get_operation();
        self.insert(op)
    }

    fn shl(&mut self, lhs: Value, rhs: Value) -> Value {
        let op = llvm::ShlOp::new(self.ctx, lhs, rhs).get_operation();
        op.deref_mut(self.ctx).attributes.set(
            llvm_export::op_interfaces::ATTR_KEY_INTEGER_OVERFLOW_FLAGS.clone(),
            IntegerOverflowFlagsAttr::default(),
        );
        self.insert(op)
    }

    fn lshr(&mut self, lhs: Value, rhs: Value) -> Value {
        let op = llvm::LShrOp::new(self.ctx, lhs, rhs).get_operation();
        self.insert(op)
    }

    fn trunc(&mut self, value: Value, width: u32) -> Value {
        let ty = self.int_ty(width);
        let op = llvm::TruncOp::new(self.ctx, value, ty).get_operation();
        self.insert(op)
    }

    fn zext(&mut self, value: Value, width: u32) -> Value {
        let ty = self.int_ty(width);
        let op = llvm::ZExtOp::new(self.ctx, value, ty).get_operation();
        set_nneg_flag_false(self.ctx, op);
        self.insert(op)
    }

    fn bitcast(&mut self, value: Value, ty: TypeHandle) -> Value {
        let op = llvm::BitcastOp::new(self.ctx, value, ty).get_operation();
        self.insert(op)
    }

    fn uitofp(&mut self, value: Value, ty: TypeHandle) -> Value {
        let op = llvm::UIToFPOp::new(self.ctx, value, ty).get_operation();
        set_nneg_flag_false(self.ctx, op);
        self.insert(op)
    }

    /// `llvm.ctlz.i64(value, false)`: defined (64) for a zero input.
    fn ctlz_i64(&mut self, anchor: Ptr<Operation>, value: Value) -> Result<Value> {
        let loc = anchor.deref(self.ctx).loc().clone();
        let i64_ty = self.int_ty(64);
        let i1_ty = self.int_ty(1);
        let zero_is_poison = self.constant(1, 0);
        let func_ty = FuncType::get(self.ctx, i64_ty, vec![i64_ty, i1_ty], false);
        let block = anchor
            .deref(self.ctx)
            .get_parent_block()
            .ok_or_else(|| pliron::input_error!(loc.clone(), "128-bit cast has no parent block"))?;
        let name = "llvm_ctlz_i64";
        helpers::ensure_intrinsic_declared(self.ctx, block, name, func_ty)
            .map_err(|e| pliron::input_error!(loc.clone(), "Failed to declare intrinsic: {e}"))?;
        let sym: pliron::identifier::Identifier = name
            .try_into()
            .map_err(|e| pliron::input_error!(loc, "Invalid intrinsic name: {:?}", e))?;
        let call = llvm::CallOp::new(
            self.ctx,
            CallOpCallable::Direct(sym),
            func_ty,
            vec![value, zero_is_poison],
        )
        .get_operation();
        Ok(self.insert(call))
    }
}

/// Mark a `zext`/`uitofp` as making no non-negativity promise, as the other
/// cast lowerings in this crate do.
fn set_nneg_flag_false(ctx: &mut Context, op: Ptr<Operation>) {
    let key: pliron::identifier::Identifier = "llvm_nneg_flag".try_into().unwrap();
    op.deref_mut(ctx).attributes.set(key, BoolAttr::new(false));
}

/// Look up the float format of `ty`, or fail with a located error naming
/// `what` (the cast being lowered).
fn float_format(
    ctx: &Context,
    anchor: Ptr<Operation>,
    ty: TypeHandle,
    what: &str,
) -> Result<FloatFormat> {
    let bits = float_type_bit_width(ctx, ty)?;
    FloatFormat::of_width(bits).ok_or_else(|| {
        pliron::input_error!(
            anchor.deref(ctx).loc(),
            "{what}: 128-bit conversions support f16, f32 and f64, not a {bits}-bit float"
        )
    })
}

/// Lower `val as F` for a 128-bit integer `val` (signed when `is_signed`)
/// and a float type `float_ty`. Intermediate ops are inserted; the returned
/// final op is not, so the caller inserts it and replaces `anchor` with it,
/// like the other cast lowerings.
pub(crate) fn emit_wide_int_to_float(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    anchor: Ptr<Operation>,
    val: Value,
    is_signed: bool,
    float_ty: TypeHandle,
) -> Result<Ptr<Operation>> {
    let fmt = float_format(ctx, anchor, float_ty, "IntToFloat")?;
    let mut b = Builder { ctx, rewriter };
    let w = WIDE_INT_BITS;
    let fw = fmt.bits;
    let fint_ty = b.int_ty(fw);

    let zero = b.constant(w, 0);
    let (negative, magnitude) = if is_signed {
        // `0 - i128::MIN` wraps back to `i128::MIN`, whose bits read as the
        // unsigned magnitude 2^127, which is what the conversion needs.
        let negative = b.icmp(ICmpPredicateAttr::SLT, val, zero);
        let negated = b.sub(zero, val);
        (Some(negative), b.select(negative, negated, val))
    } else {
        (None, val)
    };

    let sixty_four = b.constant(w, 64);
    let high = b.lshr(magnitude, sixty_four);
    let high = b.trunc(high, 64);
    let low = b.trunc(magnitude, 64);
    let zero64 = b.constant(64, 0);
    let fits_in_64 = b.icmp(ICmpPredicateAttr::EQ, high, zero64);
    let narrow = b.uitofp(low, float_ty);

    let wide = if fw == 16 {
        // Every magnitude of 2^64 or more is far above f16::MAX (65504), so
        // it rounds to infinity.
        let infinity = b.constant(fw, fmt.infinity_bits());
        b.bitcast(infinity, float_ty)
    } else {
        // Leading zeros of the high half: 0..=63 on this path. When the high
        // half is zero the value is 64, the shift below stays in range, and
        // the result is discarded by the final select.
        let leading = b.ctlz_i64(anchor, high)?;
        let leading_wide = b.zext(leading, w);
        let normalized = b.shl(magnitude, leading_wide);
        let top = b.lshr(normalized, sixty_four);
        let top = b.trunc(top, 64);
        let rest = b.trunc(normalized, 64);
        let rest_nonzero = b.icmp(ICmpPredicateAttr::NE, rest, zero64);
        let sticky = b.zext(rest_nonzero, 64);
        let rounded_input = b.or(top, sticky);
        let scaled_down = b.uitofp(rounded_input, float_ty);
        // Undo the normalization: the value was divided by 2^(64 - leading).
        let scaled_bits = b.bitcast(scaled_down, fint_ty);
        let sixty_four_narrow = b.constant(64, 64);
        let exponent_increase = b.sub(sixty_four_narrow, leading);
        let exponent_increase = if fw < 64 {
            b.trunc(exponent_increase, fw)
        } else {
            exponent_increase
        };
        let mantissa_bits = b.constant(fw, u128::from(fmt.mantissa_bits));
        let exponent_increase = b.shl(exponent_increase, mantissa_bits);
        let scaled_bits = b.add(scaled_bits, exponent_increase);
        b.bitcast(scaled_bits, float_ty)
    };

    let Some(negative) = negative else {
        return Ok(llvm::SelectOp::new(b.ctx, fits_in_64, narrow, wide).get_operation());
    };
    let unsigned = b.select(fits_in_64, narrow, wide);
    let bits = b.bitcast(unsigned, fint_ty);
    let sign_bit = b.constant(fw, fmt.sign_bit());
    let no_sign = b.constant(fw, 0);
    let sign = b.select(negative, sign_bit, no_sign);
    let signed_bits = b.or(bits, sign);
    Ok(llvm::BitcastOp::new(b.ctx, signed_bits, float_ty).get_operation())
}

/// Lower a saturating `val as i128`/`val as u128` for a float `val`, with
/// Rust's semantics: truncate toward zero, NaN -> 0, clamp to the bounds.
/// Intermediate ops are inserted; the returned final op is not (see
/// [`emit_wide_int_to_float`]).
pub(crate) fn emit_float_to_wide_int(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    anchor: Ptr<Operation>,
    val: Value,
    float_ty: TypeHandle,
    is_signed: bool,
) -> Result<Ptr<Operation>> {
    let fmt = float_format(ctx, anchor, float_ty, "FloatToInt")?;
    let mut b = Builder { ctx, rewriter };
    let w = WIDE_INT_BITS;
    let fw = fmt.bits;
    let fint_ty = b.int_ty(fw);

    let bits = b.bitcast(val, fint_ty);
    let abs_mask = b.constant(fw, fmt.sign_bit() - 1);
    let abs_bits = b.and(bits, abs_mask);
    let infinity = b.constant(fw, fmt.infinity_bits());
    let is_nan = b.icmp(ICmpPredicateAttr::UGT, abs_bits, infinity);
    let zero_narrow = b.constant(fw, 0);
    let negative = b.icmp(ICmpPredicateAttr::SLT, bits, zero_narrow);

    let mantissa_bits = b.constant(fw, u128::from(fmt.mantissa_bits));
    let exponent = b.lshr(bits, mantissa_bits);
    let exponent_mask = b.constant(fw, fmt.exponent_mask());
    let exponent = b.and(exponent, exponent_mask);
    let mantissa_mask = b.constant(fw, (1u128 << fmt.mantissa_bits) - 1);
    let mantissa = b.and(bits, mantissa_mask);
    let implicit_one = b.constant(fw, 1u128 << fmt.mantissa_bits);
    let significand = b.or(mantissa, implicit_one);
    let significand = b.zext(significand, w);

    // |x| < 1 truncates to 0 (subnormals and zeros included).
    let bias = b.constant(fw, u128::from(fmt.bias));
    let below_one = b.icmp(ICmpPredicateAttr::ULT, exponent, bias);
    // |x| >= 2^127 (signed) or 2^128 (unsigned) saturates. Infinity has the
    // all-ones exponent, which for f16 sits below that bound, so it is
    // tested separately (NaN shares that exponent but is handled first).
    let magnitude_bits = if is_signed { w - 1 } else { w };
    let overflow_exponent = b.constant(fw, u128::from(fmt.bias + magnitude_bits));
    let at_or_above_bound = b.icmp(ICmpPredicateAttr::UGE, exponent, overflow_exponent);
    let all_ones_exponent = b.icmp(ICmpPredicateAttr::EQ, exponent, exponent_mask);
    let overflows = b.or(at_or_above_bound, all_ones_exponent);

    // |x| = significand * 2^(exponent - bias - mantissa_bits).
    let binary_point = b.constant(fw, u128::from(fmt.bias + fmt.mantissa_bits));
    let shifts_left = b.icmp(ICmpPredicateAttr::UGE, exponent, binary_point);
    let shift_mask = b.constant(fw, u128::from(w - 1));
    let left_amount = b.sub(exponent, binary_point);
    let left_amount = b.and(left_amount, shift_mask);
    let right_amount = b.sub(binary_point, exponent);
    let right_amount = b.and(right_amount, shift_mask);
    let left_amount = b.zext(left_amount, w);
    let right_amount = b.zext(right_amount, w);
    let shifted_left = b.shl(significand, left_amount);
    let shifted_right = b.lshr(significand, right_amount);
    let magnitude = b.select(shifts_left, shifted_left, shifted_right);

    let zero = b.constant(w, 0);
    let in_range = if is_signed {
        let negated = b.sub(zero, magnitude);
        b.select(negative, negated, magnitude)
    } else {
        magnitude
    };
    let saturated = if is_signed {
        let min = b.constant(w, 1u128 << (w - 1));
        let max = b.constant(w, (1u128 << (w - 1)) - 1);
        b.select(negative, min, max)
    } else {
        b.constant(w, u128::MAX)
    };
    let result = b.select(overflows, saturated, in_range);
    let result = b.select(below_one, zero, result);
    let result = if is_signed {
        result
    } else {
        // Every negative input, -0.5 and -inf included, saturates to 0.
        b.select(negative, zero, result)
    };
    Ok(llvm::SelectOp::new(b.ctx, is_nan, zero, result).get_operation())
}
