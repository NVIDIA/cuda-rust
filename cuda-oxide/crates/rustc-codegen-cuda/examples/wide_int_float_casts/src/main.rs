/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#![feature(f16)]

//! 128-bit integer <-> float casts on the device.
//!
//! Every `as` cast between `i128`/`u128` and `f16`/`f32`/`f64` runs on the
//! GPU and is compared bit for bit with the same cast on the host. CPU
//! targets lower these casts to compiler-builtins calls; the device has no
//! such library, so mir-lower expands them into 64-bit-safe IR instead.
//! The inputs cover the rounding and saturation edges (ties, values next to
//! powers of two, `MIN`/`MAX`, NaN, infinities, subnormals) plus a
//! pseudo-random sweep.
//!
//! Run: cargo oxide run wide_int_float_casts

use cuda_core::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, kernel, thread};
use cuda_host::cuda_module;

/// `i128 as f64`, kept out of line so it is its own device function.
#[inline(never)]
pub fn cvt_i128_f64(x: i128) -> f64 {
    x as f64
}

/// `i128 as f32`.
#[inline(never)]
pub fn cvt_i128_f32(x: i128) -> f32 {
    x as f32
}

/// `i128 as f16`.
#[inline(never)]
pub fn cvt_i128_f16(x: i128) -> f16 {
    x as f16
}

/// `u128 as f64`.
#[inline(never)]
pub fn cvt_u128_f64(x: u128) -> f64 {
    x as f64
}

/// `u128 as f32`.
#[inline(never)]
pub fn cvt_u128_f32(x: u128) -> f32 {
    x as f32
}

/// `u128 as f16`.
#[inline(never)]
pub fn cvt_u128_f16(x: u128) -> f16 {
    x as f16
}

/// `f64 as i128` (saturating, NaN to 0).
#[inline(never)]
pub fn cvt_f64_i128(x: f64) -> i128 {
    x as i128
}

/// `f32 as i128`.
#[inline(never)]
pub fn cvt_f32_i128(x: f32) -> i128 {
    x as i128
}

/// `f16 as i128`.
#[inline(never)]
pub fn cvt_f16_i128(x: f16) -> i128 {
    x as i128
}

/// `f64 as u128`.
#[inline(never)]
pub fn cvt_f64_u128(x: f64) -> u128 {
    x as u128
}

/// `f32 as u128`.
#[inline(never)]
pub fn cvt_f32_u128(x: f32) -> u128 {
    x as u128
}

/// `f16 as u128`.
#[inline(never)]
pub fn cvt_f16_u128(x: f16) -> u128 {
    x as u128
}

/// Integer-to-float conversions, selected by `mode`: 0-2 read the input as
/// `i128` and convert to f64/f32/f16, 3-5 read it as `u128`. Returns the
/// float's bits, zero-extended.
fn int_to_float_bits(x: u128, mode: u32) -> u64 {
    match mode {
        0 => cvt_i128_f64(x as i128).to_bits(),
        1 => u64::from(cvt_i128_f32(x as i128).to_bits()),
        2 => u64::from(cvt_i128_f16(x as i128).to_bits()),
        3 => cvt_u128_f64(x).to_bits(),
        4 => u64::from(cvt_u128_f32(x).to_bits()),
        _ => u64::from(cvt_u128_f16(x).to_bits()),
    }
}

/// Float-to-integer conversions, selected by `mode`: 0-2 read the low bits
/// of `bits` as f64/f32/f16 and convert to `i128`, 3-5 convert to `u128`.
/// Returns the integer's bits.
fn float_bits_to_int(bits: u64, mode: u32) -> u128 {
    let f64_in = f64::from_bits(bits);
    let f32_in = f32::from_bits(bits as u32);
    let f16_in = f16::from_bits(bits as u16);
    match mode {
        0 => cvt_f64_i128(f64_in) as u128,
        1 => cvt_f32_i128(f32_in) as u128,
        2 => cvt_f16_i128(f16_in) as u128,
        3 => cvt_f64_u128(f64_in),
        4 => cvt_f32_u128(f32_in),
        _ => cvt_f16_u128(f16_in),
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Converts `ints[i]` (two `u64` halves, low first) with `mode`.
    #[kernel]
    pub fn int_to_float(ints: &[u64], mode: u32, mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let x = u128::from(ints[2 * i]) | (u128::from(ints[2 * i + 1]) << 64);
            *slot = int_to_float_bits(x, mode);
        }
    }

    /// Converts the float whose bits are `bits[i]` with `mode`, writing the
    /// result as `[low, high]` halves.
    #[kernel]
    pub fn float_to_int(bits: &[u64], mode: u32, mut out: DisjointSlice<[u64; 2]>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let r = float_bits_to_int(bits[i], mode);
            *slot = [r as u64, (r >> 64) as u64];
        }
    }
}

/// Small deterministic generator, so a failure reproduces exactly.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// 128-bit inputs: powers of two and their neighbours (where rounding and
/// the 64-bit split change behaviour), round-to-even ties for each float
/// width, the type bounds, and random values of every bit length.
fn int_inputs() -> Vec<u128> {
    let mut v = vec![0, 1, u128::MAX, u128::MAX - 1, 1 << 127, (1 << 127) - 1];
    for shift in 0..128 {
        let p = 1u128 << shift;
        v.extend([p, p.wrapping_sub(1), p.wrapping_add(1)]);
        v.extend([p.wrapping_neg(), p.wrapping_sub(1).wrapping_neg()]);
    }
    // Halfway cases: an odd significand one bit wider than the format,
    // shifted up, sits exactly between two floats; +-1 breaks the tie.
    for precision in [11u32, 24, 53] {
        for shift in 0..(128 - precision - 1) {
            let tie = ((1u128 << precision) | 1) << shift;
            v.extend([tie, tie - 1, tie + 1, ((3u128 << precision) | 1) << shift]);
        }
    }
    let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
    for _ in 0..4096 {
        let x = u128::from(rng.next()) | (u128::from(rng.next()) << 64);
        let len = rng.next() % 129;
        v.push(if len == 128 {
            x
        } else {
            x & ((1u128 << len) - 1)
        });
    }
    v
}

/// Float inputs, as f64 bits: signed zeros, infinities, NaNs, subnormals,
/// values on both sides of 1 and of each saturation bound, and random bits.
/// The f32 and f16 modes reinterpret the low bits, so the list also carries
/// those formats' special values.
fn float_inputs() -> Vec<u64> {
    let mut v = Vec::new();
    for x in [
        0.0f64,
        1.0,
        0.5,
        0.999_999,
        1.5,
        2.0,
        f64::INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE,
    ] {
        v.extend([x.to_bits(), (-x).to_bits()]);
    }
    for e in 0..=130 {
        for x in [
            2f64.powi(e),
            2f64.powi(e).next_down(),
            2f64.powi(e).next_up(),
        ] {
            v.extend([x.to_bits(), (-x).to_bits()]);
        }
    }
    for e in 0..=130 {
        for x in [
            2f32.powi(e),
            2f32.powi(e).next_down(),
            2f32.powi(e).next_up(),
        ] {
            v.extend([u64::from(x.to_bits()), u64::from((-x).to_bits())]);
        }
    }
    v.extend((0..=u16::MAX).step_by(7).map(u64::from));
    v.extend([1, 0x8000_0001, 0x7fc0_0001, 0xffc0_0000, 0x7c01, 0xfe00]);
    let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
    v.extend((0..4096).map(|_| rng.next()));
    v
}

fn main() {
    println!("=== 128-bit integer <-> float casts ===");
    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");
    let mut errors = 0usize;

    let ints = int_inputs();
    let halves: Vec<u64> = ints
        .iter()
        .flat_map(|&x| [x as u64, (x >> 64) as u64])
        .collect();
    let ints_dev = DeviceBuffer::from_host(&stream, &halves).unwrap();
    for mode in 0..6u32 {
        let mut out = DeviceBuffer::<u64>::zeroed(&stream, ints.len()).unwrap();
        // SAFETY: one thread per input; the buffers cover every index.
        unsafe {
            module.int_to_float(
                &stream,
                LaunchConfig::for_num_elems(ints.len() as u32),
                &ints_dev,
                mode,
                &mut out,
            )
        }
        .expect("Kernel launch failed");
        let got = out.to_host_vec(&stream).unwrap();
        for (&x, &g) in ints.iter().zip(&got) {
            let want = int_to_float_bits(x, mode);
            if g != want {
                errors += 1;
                if errors <= 10 {
                    println!("int_to_float mode {mode}: {x:#x} -> {g:#x}, want {want:#x}");
                }
            }
        }
    }

    let floats = float_inputs();
    let floats_dev = DeviceBuffer::from_host(&stream, &floats).unwrap();
    for mode in 0..6u32 {
        let mut out = DeviceBuffer::<[u64; 2]>::zeroed(&stream, floats.len()).unwrap();
        // SAFETY: one thread per input; the buffers cover every index.
        unsafe {
            module.float_to_int(
                &stream,
                LaunchConfig::for_num_elems(floats.len() as u32),
                &floats_dev,
                mode,
                &mut out,
            )
        }
        .expect("Kernel launch failed");
        let got = out.to_host_vec(&stream).unwrap();
        for (&bits, &[lo, hi]) in floats.iter().zip(&got) {
            let got = u128::from(lo) | (u128::from(hi) << 64);
            let want = float_bits_to_int(bits, mode);
            if got != want {
                errors += 1;
                if errors <= 10 {
                    println!("float_to_int mode {mode}: {bits:#x} -> {got:#x}, want {want:#x}");
                }
            }
        }
    }

    let total = 6 * (ints.len() + floats.len());
    if errors == 0 {
        println!("PASS: {total} conversions match the host");
    } else {
        println!("FAIL: {errors} of {total} conversions differ from the host");
        std::process::exit(1);
    }
}
