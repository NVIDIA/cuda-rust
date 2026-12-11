/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Typed FP8 values as kernel element types, checked against host references.
//!
//! Kernels take `&[E4m3x2]`, `&[E4m3]`, and `DisjointSlice<E4m3>`, and the
//! same forms for E5M2. The host uploads plain `u8` and `u16` buffers, retypes
//! them with `DeviceBuffer::wrap_elem`, and reads typed results back through
//! `peel_elem`.
//!
//! Every device result is compared with an independent host reference: a
//! decoder written from the two format definitions, and a brute-force
//! encoder that picks the nearest finite FP8 value, ties to the even code,
//! and saturates. For each format the checks are:
//!
//! 1. `widen_*`: all 65536 packed pairs to `(f32, f32)`.
//! 2. `widen_f16_*`: all 65536 pairs to `f16x2`, plain and `_relu`.
//! 3. `widen_scalar_*`: all 256 values to `f32`.
//! 4. `narrow_*`: `f32` pairs to FP8 with `from_f32_pair` and its `_relu`
//!    form, and with `from_f16x2` and its `_relu` form where both inputs are
//!    exact in f16 or NaN. The inputs are every finite value, every tie
//!    between neighbouring values, the nearest `f32` and f16 values either
//!    side of each tie, overflow, both infinities, NaN, both zeros, and
//!    fixed-seed random values. The two lanes of a pair get different inputs.
//! 5. `narrow_scalar_*`: the same inputs through `from_f32`.
//!
//! Data flow of one check:
//!
//! ```text
//!  host                         device                        host
//!  ┌───────────────┐ wrap_elem ┌───────────────────────┐     ┌──────────────────┐
//!  │ Vec<u8>/<u16> │ ────────► │ &[E4m3] / &[E4m3x2]   │ ──► │ compare with the │
//!  │ Vec<f32>      │ ────────► │ one result per thread │     │ host references  │
//!  └───────────────┘           └───────────────────────┘     └──────────────────┘
//! ```
//!
//! The program prints `PASS` when every check matches. Otherwise it prints
//! the first mismatches and `FAIL`, and exits with status 1. The conversions
//! need `sm_89`, so older GPUs print `skipping:`.
//!
//! Run: `cargo oxide run fp8_value_types`

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, Stream};
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::fp8::{E4m3, E4m3x2, E5m2, E5m2x2};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

/// Device kernels that take and return typed FP8 values.
///
/// Each kernel writes one output element per thread, so no two threads write
/// the same slot. The kernels come in E4M3 and E5M2 copies because the typed
/// API has no trait shared by the two formats to make them generic over.
#[cuda_module]
mod kernels {
    use super::*;

    /// Widens every E4M3 pair to two `f32` values.
    ///
    /// Each thread writes the `f32` bits of the low value to bits 0..32 and
    /// of the high value to bits 32..64 of its `u64`.
    #[kernel]
    pub fn widen_e4m3(x: &[E4m3x2], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let (lo, hi) = x[i].to_f32_pair();
            *o = u64::from(lo.to_bits()) | (u64::from(hi.to_bits()) << 32);
        }
    }

    /// Widens every E5M2 pair to two `f32` values.
    ///
    /// Each thread writes the `f32` bits of the low value to bits 0..32 and
    /// of the high value to bits 32..64 of its `u64`.
    #[kernel]
    pub fn widen_e5m2(x: &[E5m2x2], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let (lo, hi) = x[i].to_f32_pair();
            *o = u64::from(lo.to_bits()) | (u64::from(hi.to_bits()) << 32);
        }
    }

    /// Widens every E4M3 pair to `f16x2`, plain and with `_relu`.
    ///
    /// Each thread writes the plain packed `f16x2` to bits 0..32 and the
    /// `_relu` result to bits 32..64 of its `u64`.
    #[kernel]
    pub fn widen_f16_e4m3(x: &[E4m3x2], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = u64::from(x[i].to_f16x2()) | (u64::from(x[i].to_f16x2_relu()) << 32);
        }
    }

    /// Widens every E5M2 pair to `f16x2`, plain and with `_relu`.
    ///
    /// Each thread writes the plain packed `f16x2` to bits 0..32 and the
    /// `_relu` result to bits 32..64 of its `u64`.
    #[kernel]
    pub fn widen_f16_e5m2(x: &[E5m2x2], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = u64::from(x[i].to_f16x2()) | (u64::from(x[i].to_f16x2_relu()) << 32);
        }
    }

    /// Widens every single E4M3 value to `f32` with `E4m3::to_f32`.
    ///
    /// The scalar method converts a pair and keeps the low lane, so a lane
    /// mix-up there shows up here as wrong values for every nonzero code.
    #[kernel]
    pub fn widen_scalar_e4m3(x: &[E4m3], mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = x[i].to_f32();
        }
    }

    /// Widens every single E5M2 value to `f32` with `E5m2::to_f32`.
    ///
    /// The scalar method converts a pair and keeps the low lane, so a lane
    /// mix-up there shows up here as wrong values for every nonzero code.
    #[kernel]
    pub fn widen_scalar_e5m2(x: &[E5m2], mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = x[i].to_f32();
        }
    }

    /// Narrows `f32` pairs to E4M3 through all four pair conversions.
    ///
    /// Each thread packs four `u16` results into its `u64`, low to high:
    /// `from_f32_pair`, `from_f32_pair_relu`, `from_f16x2`, and
    /// `from_f16x2_relu`. The `f16x2` input is `cvt_f16x2_f32(lo, hi)`.
    #[kernel]
    pub fn narrow_e4m3(lo: &[f32], hi: &[f32], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let f16x2 = cvt_f16x2_f32(lo[i], hi[i]);
            *o = u64::from(E4m3x2::from_f32_pair(lo[i], hi[i]).to_bits())
                | (u64::from(E4m3x2::from_f32_pair_relu(lo[i], hi[i]).to_bits()) << 16)
                | (u64::from(E4m3x2::from_f16x2(f16x2).to_bits()) << 32)
                | (u64::from(E4m3x2::from_f16x2_relu(f16x2).to_bits()) << 48);
        }
    }

    /// Narrows `f32` pairs to E5M2 through all four pair conversions.
    ///
    /// Each thread packs four `u16` results into its `u64`, low to high:
    /// `from_f32_pair`, `from_f32_pair_relu`, `from_f16x2`, and
    /// `from_f16x2_relu`. The `f16x2` input is `cvt_f16x2_f32(lo, hi)`.
    #[kernel]
    pub fn narrow_e5m2(lo: &[f32], hi: &[f32], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let f16x2 = cvt_f16x2_f32(lo[i], hi[i]);
            *o = u64::from(E5m2x2::from_f32_pair(lo[i], hi[i]).to_bits())
                | (u64::from(E5m2x2::from_f32_pair_relu(lo[i], hi[i]).to_bits()) << 16)
                | (u64::from(E5m2x2::from_f16x2(f16x2).to_bits()) << 32)
                | (u64::from(E5m2x2::from_f16x2_relu(f16x2).to_bits()) << 48);
        }
    }

    /// Narrows each `f32` to one E4M3 value with `E4m3::from_f32`.
    ///
    /// The output is a `DisjointSlice<E4m3>`, so this also checks that typed
    /// values written on the device read back on the host as the same bytes.
    #[kernel]
    pub fn narrow_scalar_e4m3(x: &[f32], mut out: DisjointSlice<E4m3>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = E4m3::from_f32(x[i]);
        }
    }

    /// Narrows each `f32` to one E5M2 value with `E5m2::from_f32`.
    ///
    /// The output is a `DisjointSlice<E5m2>`, so this also checks that typed
    /// values written on the device read back on the host as the same bytes.
    #[kernel]
    pub fn narrow_scalar_e5m2(x: &[f32], mut out: DisjointSlice<E5m2>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            *o = E5m2::from_f32(x[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------

/// The FP8 NaN code that every narrowing conversion produces.
///
/// Both formats canonicalize a NaN input to this pattern, with the sign
/// bit clear.
const NAN_CODE: u8 = 0x7F;

/// The f16 NaN pattern that the `_relu` widening conversions produce.
///
/// Measured on `sm_121`; the plain widening keeps a NaN without pinning its
/// payload, so only its class is checked.
const F16_RELU_NAN: u16 = 0x7FFF;

/// Decodes an E4M3 bit pattern: bias 7, 3 mantissa bits, no infinities, and
/// `S.1111.111` is NaN.
///
/// Written from the format definition, independently of the device code, so
/// it can serve as the reference for every widening check.
fn decode_e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((code >> 3) & 0xF);
    let mantissa = f32::from(code & 0x7);
    if exponent == 0xF && code & 0x7 == 0x7 {
        return f32::NAN;
    }
    if exponent == 0 {
        return sign * mantissa / 8.0 * 2f32.powi(-6);
    }
    sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
}

/// Decodes an E5M2 bit pattern: bias 15, 2 mantissa bits, and IEEE-style
/// infinities and NaNs in the all-ones exponent.
///
/// Written from the format definition, independently of the device code, so
/// it can serve as the reference for every widening check.
fn decode_e5m2(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((code >> 2) & 0x1F);
    let mantissa = f32::from(code & 0x3);
    if exponent == 0x1F {
        return if code & 0x3 == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exponent == 0 {
        return sign * mantissa / 4.0 * 2f32.powi(-14);
    }
    sign * (1.0 + mantissa / 4.0) * 2f32.powi(exponent - 15)
}

/// Encodes `x` with the narrowing rule the `fp8` module documents: the
/// nearest finite value, ties to the code with an even mantissa, saturating
/// at the largest finite value, and NaN to [`NAN_CODE`].
///
/// It searches all 256 codes rather than manipulating bits, so it does not
/// share any logic with the hardware path. With `relu`, every negative
/// input, `-0` and `-inf` included, becomes `+0` first; a NaN stays NaN.
fn encode_reference(x: f32, decode: fn(u8) -> f32, relu: bool) -> u8 {
    if x.is_nan() {
        return NAN_CODE;
    }
    let x = if relu && x.is_sign_negative() { 0.0 } else { x };
    // Saturation: a magnitude at or beyond the largest finite value, an
    // infinity included, becomes that value. Clamping first also keeps every
    // distance below small enough for `f64` to compare exactly; against
    // `f32::MAX` they would all round to the same number.
    let max = (0..=u8::MAX)
        .map(decode)
        .filter(|value| value.is_finite())
        .fold(0.0, f32::max);
    let x = x.clamp(-max, max);
    let mut best: Option<(u8, f64)> = None;
    for code in 0..=u8::MAX {
        let value = decode(code);
        if !value.is_finite() {
            continue;
        }
        // A zero input keeps its sign, so only the zero of that sign counts.
        if value == 0.0 && value.is_sign_negative() != x.is_sign_negative() {
            continue;
        }
        let distance = (f64::from(value) - f64::from(x)).abs();
        let better = match best {
            None => true,
            Some((best_code, best_distance)) => {
                distance < best_distance
                    || (distance == best_distance && best_code & 1 == 1 && code & 1 == 0)
            }
        };
        if better {
            best = Some((code, distance));
        }
    }
    best.expect("every format has finite values").0
}

/// Returns the f16 bit pattern of `x` when f16 holds `x` exactly, and
/// `None` otherwise (including for NaN).
///
/// The `from_f16x2` checks use only inputs this accepts, so rounding to f16
/// first cannot change the expected FP8 result.
fn f16_bits(x: f32) -> Option<u16> {
    if x.is_nan() {
        return None;
    }
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let magnitude = x.abs();
    if magnitude == 0.0 {
        return Some(sign);
    }
    if magnitude.is_infinite() {
        return Some(sign | 0x7C00);
    }
    if magnitude < 2f32.powi(-14) {
        // Subnormal f16 values are whole multiples of 2^-24.
        let units = magnitude * 2f32.powi(24);
        return (units.fract() == 0.0).then_some(sign | units as u16);
    }
    let bits = magnitude.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = bits & 0x7F_FFFF;
    if exponent > 15 || mantissa & 0x1FFF != 0 {
        return None;
    }
    Some(sign | (((exponent + 15) as u16) << 10) | (mantissa >> 13) as u16)
}

/// The gap between the positive f16 value `x` and the next larger f16 value.
///
/// Inputs one f16 step either side of a tie are exact in f16, unlike the
/// neighbouring `f32` values, so they test how `from_f16x2` rounds as well as
/// how `from_f32_pair` does. Below `2^-14` f16 is subnormal and the step is
/// fixed at `2^-24`.
fn f16_step(x: f32) -> f32 {
    let exponent = ((x.to_bits() >> 23) & 0xFF) as i32 - 127;
    2f32.powi(exponent.max(-14) - 10)
}

/// Whether an f16 bit pattern is a NaN: all-ones exponent and a nonzero
/// mantissa.
///
/// Used where only the class of a NaN result is specified, not its payload.
fn f16_is_nan(bits: u16) -> bool {
    bits & 0x7C00 == 0x7C00 && bits & 0x03FF != 0
}

/// Whether two `f32` results agree: both NaN, or identical bits.
///
/// Bit equality keeps `+0` and `-0` apart, which a numeric comparison would
/// not.
fn same_f32(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// Builds the `f32` inputs for the narrowing checks of one format.
///
/// Every finite value with both signs; every tie between neighbouring
/// magnitudes, with the `f32` values and the f16 values just either side of
/// it; overflow,
/// infinities, NaN, zeros, and tiny values; then 4096 values from a
/// fixed-seed generator spread across and beyond the format's range.
fn narrow_inputs(decode: fn(u8) -> f32) -> Vec<f32> {
    let mut magnitudes: Vec<f32> = (0..=u8::MAX)
        .map(decode)
        .filter(|value| value.is_finite() && value.is_sign_positive())
        .collect();
    magnitudes.sort_by(f32::total_cmp);
    magnitudes.dedup();

    let mut inputs = Vec::new();
    for &value in &magnitudes {
        inputs.extend([value, -value]);
    }
    for pair in magnitudes.windows(2) {
        let tie = (pair[0] + pair[1]) / 2.0;
        let step = f16_step(tie);
        for value in [
            tie,
            f32::from_bits(tie.to_bits() - 1),
            f32::from_bits(tie.to_bits() + 1),
            tie - step,
            tie + step,
        ] {
            inputs.extend([value, -value]);
        }
    }
    let max = *magnitudes.last().expect("finite values");
    inputs.extend([
        max * 1.0625,
        -max * 1.0625,
        max * 2.0,
        1.0e6,
        -1.0e6,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        0.0,
        -0.0,
        1.0e-30,
        -1.0e-30,
    ]);

    let mut state = 0x2545_F491_u32;
    for _ in 0..4096 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sign = state & 0x8000_0000;
        // Biased exponents 107..=145 cover 2^-20 to 2^18: below the smallest
        // subnormal of either format up to beyond its largest finite value.
        let exponent = (107 + (state >> 8) % 39) << 23;
        let mantissa = (state.rotate_left(11)) & 0x7F_FFFF;
        inputs.push(f32::from_bits(sign | exponent | mantissa));
    }
    inputs
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

/// Counts mismatches across every check and prints the first few.
///
/// `main` reads the total at the end to choose between `PASS` and `FAIL`.
#[derive(Default)]
struct Report {
    /// Mismatches over the whole run; any value other than zero fails it.
    ///
    /// Only the first [`Report::PRINT_LIMIT`] are printed in full.
    failures: usize,
}

impl Report {
    /// How many mismatches are printed before the rest are only counted.
    ///
    /// Keeps a systematic failure from flooding the log.
    const PRINT_LIMIT: usize = 20;

    /// Records one comparison. `describe` builds the message only for a
    /// mismatch that is still under the print limit.
    ///
    /// Each message starts with `mismatch` so a log reader can find them.
    fn check(&mut self, ok: bool, describe: impl FnOnce() -> String) {
        if ok {
            return;
        }
        self.failures += 1;
        if self.failures <= Self::PRINT_LIMIT {
            println!("  mismatch: {}", describe());
        }
    }
}

/// Checks the `widen_*` results: each lane of each pair against the host
/// decoder.
///
/// `pairs[i]` holds the low code in bits 0..8 and the high code in bits
/// 8..16; `results[i]` holds the two `f32` bit patterns.
fn verify_widen(
    report: &mut Report,
    name: &str,
    decode: fn(u8) -> f32,
    pairs: &[u16],
    results: &[u64],
) {
    assert_eq!(pairs.len(), results.len(), "one result per input");
    for (&pair, &result) in pairs.iter().zip(results) {
        for (code, got) in [
            ((pair & 0xFF) as u8, f32::from_bits(result as u32)),
            ((pair >> 8) as u8, f32::from_bits((result >> 32) as u32)),
        ] {
            let want = decode(code);
            report.check(same_f32(want, got), || {
                format!("{name} to_f32_pair {pair:#06x}: code {code:#04x} want {want}, got {got}")
            });
        }
    }
}

/// Checks the `widen_f16_*` results: the plain and `_relu` `f16` bits of
/// each lane.
///
/// The plain widening must give the exact f16 value, or any NaN for a NaN
/// code. The `_relu` widening must also give `+0` for every negative code and
/// [`F16_RELU_NAN`] for every NaN code.
fn verify_widen_f16(
    report: &mut Report,
    name: &str,
    decode: fn(u8) -> f32,
    pairs: &[u16],
    results: &[u64],
) {
    assert_eq!(pairs.len(), results.len(), "one result per input");
    for (&pair, &result) in pairs.iter().zip(results) {
        let plain = result as u32;
        let relu = (result >> 32) as u32;
        for (code, got, got_relu) in [
            ((pair & 0xFF) as u8, plain as u16, relu as u16),
            ((pair >> 8) as u8, (plain >> 16) as u16, (relu >> 16) as u16),
        ] {
            let value = decode(code);
            let (plain_ok, relu_ok) = if value.is_nan() {
                (f16_is_nan(got), got_relu == F16_RELU_NAN)
            } else {
                let exact = f16_bits(value).expect("every FP8 value is exact in f16");
                let relu_want = if value.is_sign_negative() { 0 } else { exact };
                (got == exact, got_relu == relu_want)
            };
            report.check(plain_ok, || {
                format!("{name} to_f16x2 {pair:#06x}: code {code:#04x} ({value}) got {got:#06x}")
            });
            report.check(relu_ok, || {
                format!(
                    "{name} to_f16x2_relu {pair:#06x}: code {code:#04x} ({value}) \
                     got {got_relu:#06x}"
                )
            });
        }
    }
}

/// Checks the `widen_scalar_*` results: one `f32` per code.
///
/// `results[code]` must match the host decoder for every one of the 256
/// codes.
fn verify_widen_scalar(report: &mut Report, name: &str, decode: fn(u8) -> f32, results: &[f32]) {
    assert_eq!(results.len(), 256, "one result per code");
    for (code, &got) in (0..=u8::MAX).zip(results) {
        let want = decode(code);
        report.check(same_f32(want, got), || {
            format!("{name} to_f32 code {code:#04x}: want {want}, got {got}")
        });
    }
}

/// Checks the `narrow_*` results: all four pair conversions, both lanes.
///
/// The `from_f16x2` lanes are checked only when f16 holds both inputs
/// exactly or they are NaN, since otherwise rounding to f16 comes first and is
/// not what the reference models.
fn verify_narrow(
    report: &mut Report,
    name: &str,
    decode: fn(u8) -> f32,
    lo: &[f32],
    hi: &[f32],
    results: &[u64],
) {
    assert_eq!(lo.len(), results.len(), "one result per input");
    assert_eq!(hi.len(), results.len(), "one result per input");
    for ((&a, &b), &result) in lo.iter().zip(hi).zip(results) {
        let f16_holds = |x: f32| x.is_nan() || f16_bits(x).is_some();
        let exact_in_f16 = f16_holds(a) && f16_holds(b);
        let forms = [
            ("from_f32_pair", result as u16, false, true),
            ("from_f32_pair_relu", (result >> 16) as u16, true, true),
            ("from_f16x2", (result >> 32) as u16, false, exact_in_f16),
            ("from_f16x2_relu", (result >> 48) as u16, true, exact_in_f16),
        ];
        for (form, got, relu, checked) in forms {
            if !checked {
                continue;
            }
            let want = u16::from(encode_reference(a, decode, relu))
                | (u16::from(encode_reference(b, decode, relu)) << 8);
            report.check(got == want, || {
                format!("{name} {form}({a:e}, {b:e}): want {want:#06x}, got {got:#06x}")
            });
        }
    }
}

/// Checks the `narrow_scalar_*` results: one code per input.
///
/// `results[i]` must equal the reference encoding of `inputs[i]`.
fn verify_narrow_scalar(
    report: &mut Report,
    name: &str,
    decode: fn(u8) -> f32,
    inputs: &[f32],
    results: &[u8],
) {
    assert_eq!(inputs.len(), results.len(), "one result per input");
    for (&x, &got) in inputs.iter().zip(results) {
        let want = encode_reference(x, decode, false);
        report.check(got == want, || {
            format!("{name} from_f32({x:e}): want {want:#04x}, got {got:#04x}")
        });
    }
}

// ---------------------------------------------------------------------------
// Device buffers and launches
// ---------------------------------------------------------------------------

/// One-dimensional launch with one thread per element.
///
/// Every kernel here guards its accesses with `DisjointSlice::get_mut`, so
/// the extra threads of the last block do nothing.
fn launch_config(threads: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(u32::try_from(threads).expect("thread count fits in u32"))
}

/// Copies `data` to the device. Panics when the upload fails.
///
/// The typed uploads below retype the result with `wrap_elem`.
fn upload<T: cuda_core::DeviceCopy>(stream: &Stream, data: &[T]) -> DeviceBuffer<T> {
    DeviceBuffer::from_host(stream, data).expect("upload")
}

/// Allocates a zero-filled device buffer of `len` elements. Panics when the
/// allocation fails.
///
/// Kernels write one result per element.
fn zeroed<T: cuda_core::DeviceCopy>(stream: &Stream, len: usize) -> DeviceBuffer<T> {
    DeviceBuffer::zeroed(stream, len).expect("allocate output")
}

/// Every `u16` pattern, which as a pair covers every pair of FP8 codes.
///
/// The low byte walks fastest, so each code appears in both lanes.
fn all_pairs() -> Vec<u16> {
    (0..=u16::MAX).collect()
}

/// Runs every check for E4M3 and adds the mismatches to `report`.
///
/// The typed buffers come from plain `u8`, `u16`, and `f32` uploads.
fn run_e4m3(stream: &Stream, module: &kernels::LoadedModule, report: &mut Report) {
    let name = "E4M3";
    let pairs = all_pairs();
    let typed_pairs = upload(stream, &pairs).wrap_elem::<E4m3x2>();
    let codes: Vec<u8> = (0..=u8::MAX).collect();
    let typed_codes = upload(stream, &codes).wrap_elem::<E4m3>();
    let inputs = narrow_inputs(decode_e4m3);
    let reversed: Vec<f32> = inputs.iter().rev().copied().collect();
    let (lo, hi) = (upload(stream, &inputs), upload(stream, &reversed));

    let mut out = zeroed::<u64>(stream, pairs.len());
    // SAFETY: 1-D launch, one thread per pair; the kernel guards every access.
    unsafe { module.widen_e4m3(stream, launch_config(pairs.len()), &typed_pairs, &mut out) }
        .expect("launch widen_e4m3");
    verify_widen(
        report,
        name,
        decode_e4m3,
        &pairs,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u64>(stream, pairs.len());
    // SAFETY: 1-D launch, one thread per pair; the kernel guards every access.
    unsafe { module.widen_f16_e4m3(stream, launch_config(pairs.len()), &typed_pairs, &mut out) }
        .expect("launch widen_f16_e4m3");
    verify_widen_f16(
        report,
        name,
        decode_e4m3,
        &pairs,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<f32>(stream, codes.len());
    // SAFETY: 1-D launch, one thread per code; the kernel guards every access.
    unsafe { module.widen_scalar_e4m3(stream, launch_config(codes.len()), &typed_codes, &mut out) }
        .expect("launch widen_scalar_e4m3");
    verify_widen_scalar(
        report,
        name,
        decode_e4m3,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u64>(stream, inputs.len());
    // SAFETY: 1-D launch, one thread per input pair; the kernel guards every access.
    unsafe { module.narrow_e4m3(stream, launch_config(inputs.len()), &lo, &hi, &mut out) }
        .expect("launch narrow_e4m3");
    verify_narrow(
        report,
        name,
        decode_e4m3,
        &inputs,
        &reversed,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u8>(stream, inputs.len()).wrap_elem::<E4m3>();
    // SAFETY: 1-D launch, one thread per input; the kernel guards every access.
    unsafe { module.narrow_scalar_e4m3(stream, launch_config(inputs.len()), &lo, &mut out) }
        .expect("launch narrow_scalar_e4m3");
    let results = out
        .peel_elem::<u8>()
        .to_host_vec(stream)
        .expect("read back");
    verify_narrow_scalar(report, name, decode_e4m3, &inputs, &results);

    println!(
        "{name}: {} pairs, {} codes, {} narrowing inputs checked",
        pairs.len(),
        codes.len(),
        inputs.len()
    );
}

/// Runs every check for E5M2 and adds the mismatches to `report`.
///
/// The typed buffers come from plain `u8`, `u16`, and `f32` uploads.
fn run_e5m2(stream: &Stream, module: &kernels::LoadedModule, report: &mut Report) {
    let name = "E5M2";
    let pairs = all_pairs();
    let typed_pairs = upload(stream, &pairs).wrap_elem::<E5m2x2>();
    let codes: Vec<u8> = (0..=u8::MAX).collect();
    let typed_codes = upload(stream, &codes).wrap_elem::<E5m2>();
    let inputs = narrow_inputs(decode_e5m2);
    let reversed: Vec<f32> = inputs.iter().rev().copied().collect();
    let (lo, hi) = (upload(stream, &inputs), upload(stream, &reversed));

    let mut out = zeroed::<u64>(stream, pairs.len());
    // SAFETY: 1-D launch, one thread per pair; the kernel guards every access.
    unsafe { module.widen_e5m2(stream, launch_config(pairs.len()), &typed_pairs, &mut out) }
        .expect("launch widen_e5m2");
    verify_widen(
        report,
        name,
        decode_e5m2,
        &pairs,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u64>(stream, pairs.len());
    // SAFETY: 1-D launch, one thread per pair; the kernel guards every access.
    unsafe { module.widen_f16_e5m2(stream, launch_config(pairs.len()), &typed_pairs, &mut out) }
        .expect("launch widen_f16_e5m2");
    verify_widen_f16(
        report,
        name,
        decode_e5m2,
        &pairs,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<f32>(stream, codes.len());
    // SAFETY: 1-D launch, one thread per code; the kernel guards every access.
    unsafe { module.widen_scalar_e5m2(stream, launch_config(codes.len()), &typed_codes, &mut out) }
        .expect("launch widen_scalar_e5m2");
    verify_widen_scalar(
        report,
        name,
        decode_e5m2,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u64>(stream, inputs.len());
    // SAFETY: 1-D launch, one thread per input pair; the kernel guards every access.
    unsafe { module.narrow_e5m2(stream, launch_config(inputs.len()), &lo, &hi, &mut out) }
        .expect("launch narrow_e5m2");
    verify_narrow(
        report,
        name,
        decode_e5m2,
        &inputs,
        &reversed,
        &out.to_host_vec(stream).expect("read back"),
    );

    let mut out = zeroed::<u8>(stream, inputs.len()).wrap_elem::<E5m2>();
    // SAFETY: 1-D launch, one thread per input; the kernel guards every access.
    unsafe { module.narrow_scalar_e5m2(stream, launch_config(inputs.len()), &lo, &mut out) }
        .expect("launch narrow_scalar_e5m2");
    let results = out
        .peel_elem::<u8>()
        .to_host_vec(stream)
        .expect("read back");
    verify_narrow_scalar(report, name, decode_e5m2, &inputs, &results);

    println!(
        "{name}: {} pairs, {} codes, {} narrowing inputs checked",
        pairs.len(),
        codes.len(),
        inputs.len()
    );
}

/// Runs both formats and prints `PASS`, or `FAIL` with status 1.
///
/// The conversions need `sm_89`, so older GPUs print `skipping:` and exit
/// successfully, as the smoketest expects.
fn main() {
    println!("=== fp8_value_types ===");
    let ctx = CudaContext::new(0).expect("CUDA init");
    let (major, minor) = ctx.compute_capability().expect("compute capability");
    if (major, minor) < (8, 9) {
        println!("skipping: FP8 conversions require sm_89+ (device is sm_{major}{minor})");
        return;
    }
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("load embedded PTX");
    let mut report = Report::default();
    run_e4m3(&stream, &module, &mut report);
    run_e5m2(&stream, &module, &mut report);
    if report.failures == 0 {
        println!("PASS: every FP8 conversion matches the host references");
    } else {
        println!("FAIL: {} mismatches", report.failures);
        std::process::exit(1);
    }
}
