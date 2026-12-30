/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Typed FP8 values in the E4M3 and E5M2 formats.
//!
//! The FP8 conversions in [`crate::convert`] take and return raw bits: one
//! `u16` holds two FP8 values, the first in the low byte. Any `u16` is
//! accepted, so f16 bits or plain integers passed by mistake still compile.
//! The types here give each format its own type, so a kernel can take
//! `&[E4m3x2]` instead of `&[u16]`:
//!
//! | Type       | Holds                                      | Layout |
//! |------------|--------------------------------------------|--------|
//! | [`E4m3`]   | one E4M3 value                             | `u8`   |
//! | [`E4m3x2`] | two E4M3 values, the first in the low byte | `u16`  |
//! | [`E5m2`]   | one E5M2 value                             | `u8`   |
//! | [`E5m2x2`] | two E5M2 values, the first in the low byte | `u16`  |
//!
//! E4M3 has 4 exponent bits and 3 mantissa bits. Its finite range is ±448, it
//! has no infinities, and `S.1111.111` is NaN. E5M2 has 5 exponent bits and 2
//! mantissa bits. Its finite range is ±57344, and it has infinities and NaNs
//! the way IEEE half precision does.
//!
//! ```text
//!                 to_f16x2, to_f32_pair: exact
//!            ┌──────────────────────────────────────┐
//!            │                                      ▼
//!   E4m3x2 / E5m2x2 (u16)            f16x2 bits (u32) or (f32, f32)
//!            ▲                                      │
//!            └──────────────────────────────────────┘
//!       from_f16x2, from_f32_pair: round to nearest even, saturate
//! ```
//!
//! # Conversions
//!
//! Widening to f16 or f32 is exact. Narrowing rounds to nearest, ties to
//! even, and saturates: a finite value beyond the largest finite FP8 value
//! and an infinity both become that largest value with the same sign (±448
//! for E4M3, ±57344 for E5M2). Every NaN becomes `0x7F`. Because every
//! narrowing conversion here saturates, none of them produces an E5M2
//! infinity; build one with `from_bits`.
//!
//! The `_relu` forms also turn every negative value, `-0` and `-inf`
//! included, into `+0`. A NaN stays NaN: `0x7F` when narrowing, and the f16
//! NaN `0x7FFF` when widening. These behaviors were measured on `sm_121`.
//!
//! The pair methods wrap the raw functions in [`crate::convert`] one to one
//! and return the same bits. Each conversion is one PTX `cvt` instruction
//! that handles two values, so converting one value costs as much as
//! converting a pair: use the pair types when the data allows.
//!
//! All conversions are device-only: they call a PTX instruction and panic
//! when executed on the host. They require `sm_89` and PTX ISA 8.1. The bit
//! accessors (`from_bits`, `to_bits`, `new`, `lo`, and `hi`) are pure and run
//! on the host and on the device.
//!
//! The narrowing conversions from `bf16x2` need an `a` or `f` target of
//! `sm_100` or newer, and are not wrapped here. Call
//! [`cvt_rn_satfinite_e4m3x2_bf16x2`](crate::convert::cvt_rn_satfinite_e4m3x2_bf16x2)
//! and its relatives directly.
//!
//! ```rust,ignore
//! use cuda_device::fp8::E4m3x2;
//!
//! #[kernel]
//! pub fn quantize(x: &[f32], scale: f32, mut out: DisjointSlice<E4m3x2>) {
//!     let idx = thread::index_1d();
//!     let i = idx.get();
//!     if let Some(o) = out.get_mut(idx) {
//!         *o = E4m3x2::from_f32_pair(x[2 * i] * scale, x[2 * i + 1] * scale);
//!     }
//! }
//! ```
//!
//! # Comparison
//!
//! The types do not implement `PartialEq` or `PartialOrd`. A derived
//! comparison would compare bits, so a NaN would equal itself and `+0` would
//! differ from `-0`. Compare `to_f32` results for numeric equality and
//! `to_bits` results for bit equality.
//!
//! # Host buffers
//!
//! Each type implements [`DeviceRepr`](crate::DeviceRepr) over its integer,
//! so cuda-core's `DeviceBuffer::wrap_elem` views a `DeviceBuffer<u8>` as a
//! `DeviceBuffer<E4m3>` (or a `DeviceBuffer<u16>` as a `DeviceBuffer<E4m3x2>`)
//! and `peel_elem` turns it back. A kernel that takes cuda-core's `f8e4m3fn`
//! storage type converts one value with `E4m3::from_bits(x.0)`.

use crate::convert::cvt_f32x2_f16x2;

/// Defines one FP8 format: a scalar type over `u8` and a pair type over `u16`.
///
/// The pair conversions wrap the given raw functions in [`crate::convert`],
/// and the scalar conversions go through the pair type. Both formats share
/// this one definition so that their APIs and documentation cannot drift
/// apart.
macro_rules! fp8_format {
    (
        name: $name:literal,
        max: $max:literal,
        scalar: $Scalar:ident,
        pair: $Pair:ident,
        to_f16x2: $to_f16x2:ident,
        to_f16x2_relu: $to_f16x2_relu:ident,
        from_f16x2: $from_f16x2:ident,
        from_f16x2_relu: $from_f16x2_relu:ident,
        from_f32_pair: $from_f32_pair:ident,
        from_f32_pair_relu: $from_f32_pair_relu:ident $(,)?
    ) => {
        #[doc = concat!("One ", $name, " value.")]
        ///
        /// It has the size and alignment of `u8` and holds the value's bit
        /// pattern. Every bit pattern is a valid value, and [`Default`] is
        /// positive zero. See the [module documentation](self) for the format
        /// and the conversion rules.
        #[repr(transparent)]
        #[derive(Clone, Copy, Default, Debug)]
        pub struct $Scalar(u8);

        // SAFETY: a `#[repr(transparent)]` wrapper over one `u8`, so it has
        // the layout and the valid values of `u8`. A `DeviceBuffer<u8>` can
        // be viewed as this type and back. Neither type needs destruction or
        // owns resources.
        unsafe impl cuda_repr::DeviceRepr<u8> for $Scalar {}

        // SAFETY: a transparent wrapper over one `u8`, so there is no padding
        // and every bit pattern, all zeroes included, is a valid value.
        unsafe impl bytemuck::Zeroable for $Scalar {}
        unsafe impl bytemuck::Pod for $Scalar {}

        impl $Scalar {
            /// Builds a value from its raw bit pattern.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn from_bits(bits: u8) -> Self {
                Self(bits)
            }

            /// Returns the raw bit pattern.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn to_bits(self) -> u8 {
                self.0
            }

            /// Converts an `f32`, rounding to nearest even and saturating at
            #[doc = concat!("the largest finite value, ±", $max, ". A NaN becomes `0x7F`.")]
            ///
            #[doc = concat!("Converts through [`", stringify!($Pair), "::from_f32_pair`] and")]
            /// keeps the low value. Device-only: panics on the host. Requires
            /// `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn from_f32(value: f32) -> Self {
                $Pair::from_f32_pair(value, 0.0).lo()
            }

            /// Widens the value to `f32`. The conversion is exact.
            ///
            #[doc = concat!("Converts through [`", stringify!($Pair), "::to_f32_pair`] and keeps")]
            /// the low value. Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn to_f32(self) -> f32 {
                $Pair::new(self, Self(0)).to_f32_pair().0
            }
        }

        #[doc = concat!("Two ", $name, " values packed in one `u16`.")]
        ///
        /// It has the size and alignment of `u16`. The first value uses the
        /// low byte and the second value the high byte, matching the raw
        /// conversions in [`crate::convert`]. Every bit pattern is a valid
        /// value, and [`Default`] is two positive zeros.
        #[repr(transparent)]
        #[derive(Clone, Copy, Default, Debug)]
        pub struct $Pair(u16);

        // SAFETY: a `#[repr(transparent)]` wrapper over one `u16`, so it has
        // the layout and the valid values of `u16`. A `DeviceBuffer<u16>` can
        // be viewed as this type and back. Neither type needs destruction or
        // owns resources.
        unsafe impl cuda_repr::DeviceRepr<u16> for $Pair {}

        // SAFETY: a transparent wrapper over one `u16`, so there is no
        // padding and every bit pattern, all zeroes included, is a valid
        // value.
        unsafe impl bytemuck::Zeroable for $Pair {}
        unsafe impl bytemuck::Pod for $Pair {}

        impl $Pair {
            /// Builds a pair from its raw bit pattern, the first value in the
            /// low byte.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }

            /// Returns the raw bit pattern, the first value in the low byte.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn to_bits(self) -> u16 {
                self.0
            }

            /// Packs two values, `lo` in the low byte.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn new(lo: $Scalar, hi: $Scalar) -> Self {
                Self((lo.0 as u16) | ((hi.0 as u16) << 8))
            }

            /// Returns the first value, from the low byte.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn lo(self) -> $Scalar {
                $Scalar(self.0 as u8)
            }

            /// Returns the second value, from the high byte.
            ///
            /// Pure: runs on the host and on the device.
            #[must_use]
            #[inline(always)]
            pub const fn hi(self) -> $Scalar {
                $Scalar((self.0 >> 8) as u8)
            }

            /// Converts two `f32` values, `lo` first, rounding to nearest even
            #[doc = concat!("and saturating at ±", $max, ". A NaN becomes `0x7F`.")]
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($from_f32_pair), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn from_f32_pair(lo: f32, hi: f32) -> Self {
                Self(crate::convert::$from_f32_pair(lo, hi))
            }

            /// The [`from_f32_pair`](Self::from_f32_pair) conversion with every
            /// negative result, `-0` included, set to `+0`. A NaN stays NaN.
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($from_f32_pair_relu), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn from_f32_pair_relu(lo: f32, hi: f32) -> Self {
                Self(crate::convert::$from_f32_pair_relu(lo, hi))
            }

            /// Converts a packed `f16x2`, given as the `u32` that
            /// [`crate::f16x2`] uses with the first value in the low half.
            /// Rounding, saturation, and NaN follow
            /// [`from_f32_pair`](Self::from_f32_pair).
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($from_f16x2), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn from_f16x2(packed: u32) -> Self {
                Self(crate::convert::$from_f16x2(packed))
            }

            /// The [`from_f16x2`](Self::from_f16x2) conversion with every
            /// negative result, `-0` included, set to `+0`. A NaN stays NaN.
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($from_f16x2_relu), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn from_f16x2_relu(packed: u32) -> Self {
                Self(crate::convert::$from_f16x2_relu(packed))
            }

            /// Widens both values to a packed `f16x2`, returned as the `u32`
            /// that [`crate::f16x2`] uses with the first value in the low
            /// half. The conversion is exact.
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($to_f16x2), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn to_f16x2(self) -> u32 {
                crate::convert::$to_f16x2(self.0)
            }

            /// The [`to_f16x2`](Self::to_f16x2) conversion with every negative
            /// value, `-0` included, widened to `+0`. A NaN becomes the f16
            /// NaN `0x7FFF`.
            ///
            #[doc = concat!("Wraps [`crate::convert::", stringify!($to_f16x2_relu), "`].")]
            /// Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn to_f16x2_relu(self) -> u32 {
                crate::convert::$to_f16x2_relu(self.0)
            }

            /// Widens both values to `f32`, the first value first. The
            /// conversion is exact.
            ///
            /// Widens to `f16x2` with [`to_f16x2`](Self::to_f16x2), then to
            /// `f32`. Device-only: panics on the host. Requires `sm_89`.
            #[must_use]
            #[inline(always)]
            pub fn to_f32_pair(self) -> (f32, f32) {
                cvt_f32x2_f16x2(self.to_f16x2())
            }
        }
    };
}

fp8_format! {
    name: "E4M3",
    max: "448",
    scalar: E4m3,
    pair: E4m3x2,
    to_f16x2: cvt_rn_f16x2_e4m3x2,
    to_f16x2_relu: cvt_rn_relu_f16x2_e4m3x2,
    from_f16x2: cvt_rn_satfinite_e4m3x2_f16x2,
    from_f16x2_relu: cvt_rn_satfinite_relu_e4m3x2_f16x2,
    from_f32_pair: cvt_rn_satfinite_e4m3x2_f32,
    from_f32_pair_relu: cvt_rn_satfinite_relu_e4m3x2_f32,
}

fp8_format! {
    name: "E5M2",
    max: "57344",
    scalar: E5m2,
    pair: E5m2x2,
    to_f16x2: cvt_rn_f16x2_e5m2x2,
    to_f16x2_relu: cvt_rn_relu_f16x2_e5m2x2,
    from_f16x2: cvt_rn_satfinite_e5m2x2_f16x2,
    from_f16x2_relu: cvt_rn_satfinite_relu_e5m2x2_f16x2,
    from_f32_pair: cvt_rn_satfinite_e5m2x2_f32,
    from_f32_pair_relu: cvt_rn_satfinite_relu_e5m2x2_f32,
}
