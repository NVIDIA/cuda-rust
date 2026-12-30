/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host contract of the typed FP8 values `E4m3`, `E4m3x2`, `E5m2`, and
//! `E5m2x2`.
//!
//! Only the methods that run on the host are called here. The conversions
//! wrap PTX instructions and are device-only; the `fp8_value_types` example
//! checks them on a GPU.

use cuda_device::DeviceRepr;
use cuda_device::fp8::{E4m3, E4m3x2, E5m2, E5m2x2};

/// Fails to compile when the type implements the bound: the second blanket
/// implementation then also applies and the inferred parameter is ambiguous.
///
/// Use: `assert_not_implemented!(Type: Bound)`. The check happens at compile
/// time; the expansion does nothing at run time.
macro_rules! assert_not_implemented {
    ($ty:ty: $($bound:tt)+) => {{
        /// Helper trait with one implementation per marker type.
        /// The call below compiles only when exactly one marker applies.
        trait AmbiguousIfImplemented<Marker> {
            /// Empty function whose only job is to force marker inference.
            fn check() {}
        }
        /// Applies to every type, with the unit marker.
        impl<T> AmbiguousIfImplemented<()> for T {}
        /// Marker for the implementation that needs the bound.
        #[allow(dead_code)]
        struct Implemented;
        /// Applies only to types that implement the bound.
        impl<T: $($bound)+> AmbiguousIfImplemented<Implemented> for T {}
        <$ty as AmbiguousIfImplemented<_>>::check();
    }};
}

/// Pins the size and alignment of the scalar types to `u8` and of the pair
/// types to `u16`.
#[test]
fn layouts_match_the_raw_integers() {
    assert_eq!(size_of::<E4m3>(), size_of::<u8>());
    assert_eq!(align_of::<E4m3>(), align_of::<u8>());
    assert_eq!(size_of::<E5m2>(), size_of::<u8>());
    assert_eq!(align_of::<E5m2>(), align_of::<u8>());
    assert_eq!(size_of::<E4m3x2>(), size_of::<u16>());
    assert_eq!(align_of::<E4m3x2>(), align_of::<u16>());
    assert_eq!(size_of::<E5m2x2>(), size_of::<u16>());
    assert_eq!(align_of::<E5m2x2>(), align_of::<u16>());
}

/// Pins `Default` for every type to all-zero bits, which is positive zero in
/// both formats.
#[test]
fn default_is_positive_zero() {
    assert_eq!(E4m3::default().to_bits(), 0);
    assert_eq!(E5m2::default().to_bits(), 0);
    assert_eq!(E4m3x2::default().to_bits(), 0);
    assert_eq!(E5m2x2::default().to_bits(), 0);
}

/// Pins the plain-data traits a kernel element type needs, and that copies
/// keep the bits.
#[test]
fn values_are_plain_copyable_data() {
    /// Compiles only when `T` has every listed trait; then checks that `T`
    /// needs no drop.
    fn check<T: Copy + Clone + Default + core::fmt::Debug + Send + Sync + 'static>() {
        assert!(!core::mem::needs_drop::<T>());
    }
    check::<E4m3>();
    check::<E5m2>();
    check::<E4m3x2>();
    check::<E5m2x2>();

    let one = E4m3::from_bits(0x38);
    let copy = one;
    assert_eq!(one.to_bits(), copy.to_bits());
    let pair = E5m2x2::from_bits(0x403C);
    let copy = pair;
    assert_eq!(pair.to_bits(), copy.to_bits());

    assert!(!format!("{one:?}").is_empty());
    assert!(!format!("{pair:?}").is_empty());
}

/// Pins `DeviceRepr<u8>` for the scalar types and `DeviceRepr<u16>` for the
/// pair types, the bound that lets a raw integer buffer be retyped.
#[test]
fn device_repr_links_each_type_to_its_raw_integer() {
    /// Compiles only when `Wrapper: DeviceRepr<Inner>`; then checks that
    /// both types have the same size and alignment and need no drop.
    fn check<Wrapper: DeviceRepr<Inner>, Inner>() {
        assert_eq!(size_of::<Wrapper>(), size_of::<Inner>());
        assert_eq!(align_of::<Wrapper>(), align_of::<Inner>());
        assert!(!core::mem::needs_drop::<Wrapper>());
        assert!(!core::mem::needs_drop::<Inner>());
    }
    check::<E4m3, u8>();
    check::<E5m2, u8>();
    check::<E4m3x2, u16>();
    check::<E5m2x2, u16>();
}

/// Pins `bytemuck::Pod`: a byte slice reinterprets as values and back
/// without changing a bit.
#[test]
fn values_are_pod() {
    let bytes: [u8; 4] = [0x38, 0xB8, 0x7E, 0x7F];
    let scalars: &[E4m3] = bytemuck::cast_slice(&bytes);
    let bits: Vec<u8> = scalars.iter().map(|value| value.to_bits()).collect();
    assert_eq!(bits, bytes);
    assert_eq!(bytemuck::cast_slice::<E4m3, u8>(scalars), &bytes);

    let words: [u16; 2] = [0x403C, 0x7B7C];
    let pairs: &[E5m2x2] = bytemuck::cast_slice(&words);
    assert_eq!(pairs[0].to_bits(), 0x403C);
    assert_eq!(pairs[1].to_bits(), 0x7B7C);
    assert_eq!(bytemuck::cast_slice::<E5m2x2, u16>(pairs), &words);
}

/// Pins the traits the types must not implement: comparison, `From`/`Into`
/// conversions, `Deref`, and the arithmetic operators. The types only store
/// and convert values, and a derived comparison would compare bits.
#[test]
fn comparison_conversion_and_operator_traits_are_absent() {
    assert_not_implemented!(E4m3: PartialEq);
    assert_not_implemented!(E4m3: PartialOrd);
    assert_not_implemented!(E4m3: From<u8>);
    assert_not_implemented!(E4m3: From<f32>);
    assert_not_implemented!(E4m3: Into<u8>);
    assert_not_implemented!(E4m3: Into<f32>);
    assert_not_implemented!(E4m3: core::ops::Deref);
    assert_not_implemented!(E4m3: core::ops::Add);

    assert_not_implemented!(E5m2: PartialEq);
    assert_not_implemented!(E5m2: PartialOrd);
    assert_not_implemented!(E5m2: From<u8>);
    assert_not_implemented!(E5m2: From<f32>);
    assert_not_implemented!(E5m2: core::ops::Add);

    assert_not_implemented!(E4m3x2: PartialEq);
    assert_not_implemented!(E4m3x2: PartialOrd);
    assert_not_implemented!(E4m3x2: From<u16>);
    assert_not_implemented!(E4m3x2: From<(f32, f32)>);
    assert_not_implemented!(E4m3x2: Into<u16>);
    assert_not_implemented!(E4m3x2: core::ops::Deref);
    assert_not_implemented!(E4m3x2: core::ops::Add);
    assert_not_implemented!(E4m3x2: core::ops::Mul);

    assert_not_implemented!(E5m2x2: PartialEq);
    assert_not_implemented!(E5m2x2: PartialOrd);
    assert_not_implemented!(E5m2x2: From<u16>);
    assert_not_implemented!(E5m2x2: From<(f32, f32)>);
    assert_not_implemented!(E5m2x2: core::ops::Add);
}

/// Pins the two formats as distinct types: an E4M3 value cannot be passed
/// where an E5M2 value is expected, so the formats cannot be mixed up.
#[test]
fn the_formats_do_not_convert_into_each_other() {
    assert_not_implemented!(E4m3: From<E5m2>);
    assert_not_implemented!(E5m2: From<E4m3>);
    assert_not_implemented!(E4m3x2: From<E5m2x2>);
    assert_not_implemented!(E5m2x2: From<E4m3x2>);
}

/// Pins `from_bits`, `to_bits`, `new`, `lo`, and `hi` as `const fn`: each
/// local constant below compiles only when its initializer is const.
#[test]
fn bit_and_packing_constructors_are_const() {
    /// E4M3 1.0, built from bits in a const context.
    const ONE: E4m3 = E4m3::from_bits(0x38);
    /// E4M3 2.0, built from bits in a const context.
    const TWO: E4m3 = E4m3::from_bits(0x40);
    /// Bits of `ONE`, read back in a const context.
    const ONE_BITS: u8 = ONE.to_bits();
    /// `ONE` in the low byte and `TWO` in the high byte.
    const PAIR: E4m3x2 = E4m3x2::new(ONE, TWO);
    /// Packed bits of `PAIR`.
    const PAIR_BITS: u16 = PAIR.to_bits();
    /// Bits of the low value of `PAIR`.
    const PAIR_LO_BITS: u8 = PAIR.lo().to_bits();
    /// Bits of the high value of `PAIR`.
    const PAIR_HI_BITS: u8 = PAIR.hi().to_bits();
    /// E5M2 +inf in the low byte and -inf in the high byte, from raw bits.
    const INFINITIES: u16 = E5m2x2::from_bits(0xFC7C).to_bits();

    assert_eq!(ONE_BITS, 0x38);
    assert_eq!(PAIR_BITS, 0x4038);
    assert_eq!(PAIR_LO_BITS, 0x38);
    assert_eq!(PAIR_HI_BITS, 0x40);
    assert_eq!(INFINITIES, 0xFC7C);
}

/// Pins `from_bits` then `to_bits` as the identity on all 256 scalar
/// patterns of both formats.
#[test]
fn scalar_bits_round_trip_for_every_pattern() {
    for bits in 0..=u8::MAX {
        assert_eq!(E4m3::from_bits(bits).to_bits(), bits);
        assert_eq!(E5m2::from_bits(bits).to_bits(), bits);
    }
}

/// Pins the pair layout on all 65536 patterns of both formats: `lo` reads the
/// low byte, `hi` the high byte, and `new` puts them back where they were.
#[test]
fn pair_bits_split_and_repack_for_every_pattern() {
    for bits in 0..=u16::MAX {
        let low = (bits & 0xFF) as u8;
        let high = (bits >> 8) as u8;

        let e4m3 = E4m3x2::from_bits(bits);
        assert_eq!(e4m3.to_bits(), bits);
        assert_eq!(e4m3.lo().to_bits(), low);
        assert_eq!(e4m3.hi().to_bits(), high);
        assert_eq!(E4m3x2::new(e4m3.lo(), e4m3.hi()).to_bits(), bits);

        let e5m2 = E5m2x2::from_bits(bits);
        assert_eq!(e5m2.to_bits(), bits);
        assert_eq!(e5m2.lo().to_bits(), low);
        assert_eq!(e5m2.hi().to_bits(), high);
        assert_eq!(E5m2x2::new(e5m2.lo(), e5m2.hi()).to_bits(), bits);
    }
}

/// Pins `new` to place its first argument in the low byte, the order every
/// raw FP8 conversion in `cuda_device::convert` uses.
#[test]
fn new_places_the_first_value_in_the_low_byte() {
    let pair = E4m3x2::new(E4m3::from_bits(0x01), E4m3::from_bits(0xFE));
    assert_eq!(pair.to_bits(), 0xFE01);
    let pair = E5m2x2::new(E5m2::from_bits(0xFE), E5m2::from_bits(0x01));
    assert_eq!(pair.to_bits(), 0x01FE);
}
