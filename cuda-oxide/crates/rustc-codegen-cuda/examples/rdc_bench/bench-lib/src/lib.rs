/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Library half of the `rdc_bench` example.
//!
//! This crate owns small device helpers. The application crate calls them
//! from hot loops, so the cost of a call across the crate boundary shows in
//! the kernel run time.
//!
//! ```text
//! mix_device           #[device]                  owned by this crate
//! mix_device_noinline  #[device] #[inline(never)] owned by this crate, never inlined
//! mix_plain            plain function             private copy in each user crate
//! poly_device          #[device], struct argument owned by this crate
//! ```

use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

/// One round of an integer mix. All `mix_*` functions compute this.
///
/// The body is forced inline, so each `mix_*` function holds its own copy
/// and the benchmark compares only how the `mix_*` call itself compiles.
#[inline(always)]
fn mix_body(x: u32, k: u32) -> u32 {
    let v = (x ^ k).wrapping_mul(0x9E37_79B1);
    ((v << 13) | (v >> 19)).wrapping_add(k)
}

/// Integer mix as a `#[device]` function without an inline request.
///
/// Whole-program mode can inline it into a kernel of another crate. RDC
/// mode can do that only when it keeps the body for inlining.
#[device]
pub fn mix_device(x: u32, k: u32) -> u32 {
    mix_body(x, k)
}

/// Integer mix as a `#[device]` function that is never inlined.
///
/// Control case: every mode pays one call per round here.
#[device]
#[inline(never)]
pub fn mix_device_noinline(x: u32, k: u32) -> u32 {
    mix_body(x, k)
}

/// Integer mix as a plain function.
///
/// Control case: every crate that uses it compiles a private copy, in
/// every mode, so the optimizer can always inline it.
pub fn mix_plain(x: u32, k: u32) -> u32 {
    mix_body(x, k)
}

/// Coefficients of the polynomial in [`poly_device`]. Passed by value, so
/// the benchmark also covers an aggregate argument across the crate boundary.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Coeffs {
    /// Coefficient of `x * x`.
    pub a: f32,
    /// Coefficient of `x`.
    pub b: f32,
    /// Constant term.
    pub c: f32,
}

/// Evaluates `a*x*x + b*x + c` as a `#[device]` function.
#[device]
pub fn poly_device(x: f32, coeffs: Coeffs) -> f32 {
    (coeffs.a * x + coeffs.b) * x + coeffs.c
}

/// Doubles `a`, as a generic `#[device]` function.
///
/// Each crate that uses an instance emits it. `twice_in_lib` here and
/// `twice_in_app` in the application both use `gen_twice::<u32>`, so the
/// program has two equal definitions with one name, and the link must keep
/// one of them. Never inlined, so that the instance stays a function.
#[device]
#[inline(never)]
pub fn gen_twice<T: Copy + core::ops::Add<Output = T>>(a: T) -> T {
    a + a
}

/// Kernels that this library crate defines itself.
#[cuda_module]
pub mod lib_kernels {
    use super::*;

    /// Runs `rounds` rounds of [`mix_device`] per thread, inside the crate
    /// that owns `mix_device`. Reference for the best possible code.
    #[kernel]
    pub fn hash_in_lib(rounds: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let mut x = i as u32;
            let mut k = 0u32;
            while k < rounds {
                x = mix_device(x, k);
                k += 1;
            }
            *slot = x;
        }
    }

    /// Writes `2 * i` with the library's own instance of [`gen_twice`].
    #[kernel]
    pub fn twice_in_lib(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            *slot = gen_twice(i as u32);
        }
    }
}
