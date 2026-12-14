/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Benchmark: cost of a device function call across a crate boundary.
//!
//! Each kernel runs a hot loop that calls one helper of `bench-lib` per
//! round. Build this example in each mode and compare the times:
//!
//! ```text
//! CUDA_OXIDE_RDC=1 cargo oxide run rdc_bench   RDC: each crate once, link at the LLVM level
//! cargo oxide run rdc_bench                    whole-program mode (default)
//! ```
//!
//! ```text
//! kernel            helper                  expectation
//! hash_device       #[device], small leaf   slower only when the call stays
//! hash_noinline     #[device] never inline  one call per round in every mode
//! hash_plain        plain function          same code in every mode
//! poly_kernel       #[device], struct arg   slower only when the call stays
//! hash_in_lib       #[device], same crate   same code in every mode
//! ```
//!
//! `twice_in_app` and `twice_in_lib` are a link check, not a benchmark: both
//! crates emit the same instance of a generic `#[device]` function.
//! `hash_generic` is a link check for a generic kernel, whose module loads
//! through the loader that merges all PTX bundles.
//!
//! The program also checks which device bundles the binary holds; see
//! `check_embedded_bundles`.
//!
//! Output: one `BUNDLES` line, one `LOAD <module> <milliseconds>` line per module load, one
//! `BENCH <kernel> <milliseconds>` line per kernel (median of the timed
//! launches), then `SUCCESS` when every result matches the CPU.

use bench_lib::{
    Coeffs, gen_twice, lib_kernels, mix_device, mix_device_noinline, mix_plain, poly_device,
};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};
use std::time::Instant;

/// Kernels of the application crate. Each one calls a `bench-lib` helper.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rounds` calls of the `#[device]` helper per thread.
    #[kernel]
    pub fn hash_device(rounds: u32, mut out: DisjointSlice<u32>) {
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

    /// Writes `2 * i` with this crate's instance of the library's generic
    /// `#[device]` function. The library emits the same instance for its
    /// own kernel `twice_in_lib`.
    #[kernel]
    pub fn twice_in_app(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            *slot = gen_twice(i as u32);
        }
    }

    /// `rounds` calls of the never-inlined `#[device]` helper per thread.
    #[kernel]
    pub fn hash_noinline(rounds: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let mut x = i as u32;
            let mut k = 0u32;
            while k < rounds {
                x = mix_device_noinline(x, k);
                k += 1;
            }
            *slot = x;
        }
    }

    /// `rounds` calls of the plain helper per thread.
    #[kernel]
    pub fn hash_plain(rounds: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let mut x = i as u32;
            let mut k = 0u32;
            while k < rounds {
                x = mix_plain(x, k);
                k += 1;
            }
            *slot = x;
        }
    }

    /// `rounds` calls of the `#[device]` polynomial helper per thread.
    #[kernel]
    pub fn poly_kernel(rounds: u32, coeffs: Coeffs, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let mut x = (i % 1024) as f32 * (1.0 / 1024.0);
            let mut k = 0u32;
            while k < rounds {
                x = poly_device(x, coeffs);
                k += 1;
            }
            *slot = x;
        }
    }
}

/// A module with a generic kernel. Such a module loads through the loader
/// that merges the PTX of all bundles of the binary. In RDC mode that loader
/// must take the linked image, because this crate's own PTX only declares
/// `mix_device`.
#[cuda_module]
pub mod generic_kernels {
    use super::*;

    /// `R` calls of the library's `#[device]` helper per thread.
    #[kernel]
    pub fn hash_generic<const R: usize>(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let mut x = i as u32;
            let mut k = 0u32;
            while k < R as u32 {
                x = mix_device(x, k);
                k += 1;
            }
            *slot = x;
        }
    }
}

/// Rounds of the generic kernel `hash_generic`: a link check, not a benchmark.
const GENERIC_ROUNDS: usize = 64;

/// Number of threads, and of output elements, per launch.
const N: usize = 1 << 22;
/// Helper calls per thread.
const ROUNDS: u32 = 4096;
/// Timed launches per kernel. The reported time is their median.
const REPS: usize = 21;
/// The CPU checks every `CHECK_STRIDE`-th output element. A full check on
/// one CPU thread would take far longer than the GPU work it checks.
const CHECK_STRIDE: usize = 1021;

/// CPU reference for the three hash kernels: element `i` after `rounds` rounds.
fn hash_reference(i: u32, rounds: u32) -> u32 {
    let mut x = i;
    for k in 0..rounds {
        let v = (x ^ k).wrapping_mul(0x9E37_79B1);
        x = v.rotate_left(13).wrapping_add(k);
    }
    x
}

/// CPU reference for `poly_kernel`: element `i` after `rounds` rounds.
fn poly_reference(i: u32, rounds: u32, coeffs: Coeffs) -> f32 {
    let mut x = (i % 1024) as f32 * (1.0 / 1024.0);
    for _ in 0..rounds {
        x = (coeffs.a * x + coeffs.b) * x + coeffs.c;
    }
    x
}

/// Runs `launch` once to warm up, then `REPS` timed times. Returns the
/// median time of one launch in milliseconds. `sync` waits for the stream.
fn time_launches(mut launch: impl FnMut(), sync: impl Fn()) -> f64 {
    launch();
    sync();
    let mut times = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        launch();
        sync();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).expect("times are finite"));
    times[REPS / 2]
}

/// Cargo package names of the two crates of this program. Each one is the
/// name of that crate's own device bundle.
const CRATE_BUNDLES: [&str; 2] = ["rdc_bench", "bench-lib"];

/// Checks which device bundles the binary holds, prints them as one
/// `BUNDLES` line, and returns `false` when the binary holds too much.
///
/// ```text
/// whole-program mode:  "rdc_bench", "bench-lib"         each crate's complete module
/// RDC mode:            one linked image of both crates  and neither crate's own bundle
/// ```
///
/// The two crates call each other, so in RDC mode their own bundles have
/// open calls and nothing can load them. The binary must not carry them
/// next to the linked image: that would be the device code twice.
fn check_embedded_bundles() -> bool {
    let bundles =
        cuda_host::embedded::artifact_bundles_from_current_exe().expect("read embedded bundles");
    let names: Vec<&str> = bundles.iter().map(|bundle| bundle.name.as_str()).collect();
    let own = names
        .iter()
        .filter(|name| CRATE_BUNDLES.contains(name))
        .count();
    let images = names.len() - own;
    println!("BUNDLES {}", names.join(" "));
    if images > 0 && own > 0 {
        println!(
            "  FAILED: the binary holds {images} linked image(s) and also {own} bundle(s) of its member crates"
        );
        return false;
    }
    true
}

fn main() {
    let ctx = CudaContext::new(0).expect("create CUDA context");
    let stream = ctx.default_stream();
    // Module load includes the PTX compile, and in RDC mode the device link.
    let start = Instant::now();
    let module = kernels::load(&ctx).expect("load application kernels");
    println!("LOAD kernels {:.1}", start.elapsed().as_secs_f64() * 1000.0);
    let start = Instant::now();
    let lib_module = lib_kernels::load(&ctx).expect("load library kernels");
    println!(
        "LOAD lib_kernels {:.1}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    let config = LaunchConfig::for_num_elems(N as u32);
    let sync = || stream.synchronize().expect("synchronize");
    let mut failures = usize::from(!check_embedded_bundles());

    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    let expected: Vec<(usize, u32)> = (0..N)
        .step_by(CHECK_STRIDE)
        .map(|i| (i, hash_reference(i as u32, ROUNDS)))
        .collect();

    // Check one hash kernel result against the CPU and print its time.
    let mut report_hash = |name: &str, ms: f64, out: &DeviceBuffer<u32>| {
        let got = out.to_host_vec(&stream).expect("read output");
        let bad = expected.iter().filter(|(i, e)| got[*i] != *e).count();
        println!("BENCH {name} {ms:.4}");
        if bad != 0 {
            println!("  FAILED: {name}: {bad} wrong elements");
            failures += 1;
        }
    };

    let ms = time_launches(
        || {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe { module.hash_device(stream.as_ref(), config, ROUNDS, &mut out) }
                .expect("launch hash_device");
        },
        sync,
    );
    report_hash("hash_device", ms, &out);

    let ms = time_launches(
        || {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe { module.hash_noinline(stream.as_ref(), config, ROUNDS, &mut out) }
                .expect("launch hash_noinline");
        },
        sync,
    );
    report_hash("hash_noinline", ms, &out);

    let ms = time_launches(
        || {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe { module.hash_plain(stream.as_ref(), config, ROUNDS, &mut out) }
                .expect("launch hash_plain");
        },
        sync,
    );
    report_hash("hash_plain", ms, &out);

    let ms = time_launches(
        || {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe { lib_module.hash_in_lib(stream.as_ref(), config, ROUNDS, &mut out) }
                .expect("launch hash_in_lib");
        },
        sync,
    );
    report_hash("hash_in_lib", ms, &out);

    // Link check: a generic kernel that calls a library `#[device]` function.
    // Without a linked image, a module with generic kernels loads only from
    // PTX bundles. A whole-program build with NVVM IR output has neither, so
    // the check is skipped there and says so.
    match generic_kernels::load(&ctx) {
        Ok(generic_module) => {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe {
                generic_module.hash_generic::<GENERIC_ROUNDS>(stream.as_ref(), config, &mut out)
            }
            .expect("launch hash_generic");
            sync();
            let got = out.to_host_vec(&stream).expect("read output");
            let bad = (0..N)
                .step_by(CHECK_STRIDE)
                .filter(|&i| got[i] != hash_reference(i as u32, GENERIC_ROUNDS as u32))
                .count();
            if bad != 0 {
                println!("  FAILED: hash_generic: {bad} wrong elements");
                failures += 1;
            }
        }
        Err(error) if format!("{error:?}").contains("NoModules") => {
            println!("  SKIPPED: hash_generic: no PTX bundle and no linked image ({error:?})");
        }
        Err(error) => {
            println!("  FAILED: hash_generic: {error:?}");
            failures += 1;
        }
    }

    // Link check: both crates emit `gen_twice::<u32>`; each kernel must run.
    for name in ["twice_in_app", "twice_in_lib"] {
        // SAFETY: the launch shape and the buffer match the kernels.
        let launched = if name == "twice_in_app" {
            unsafe { module.twice_in_app(stream.as_ref(), config, &mut out) }
        } else {
            unsafe { lib_module.twice_in_lib(stream.as_ref(), config, &mut out) }
        };
        launched.expect("launch generic-instance kernel");
        sync();
        let got = out.to_host_vec(&stream).expect("read output");
        let bad = (0..N)
            .step_by(CHECK_STRIDE)
            .filter(|&i| got[i] != 2 * i as u32)
            .count();
        if bad != 0 {
            println!("  FAILED: {name}: {bad} wrong elements");
            failures += 1;
        }
    }

    let coeffs = Coeffs {
        a: 0.25,
        b: 0.5,
        c: 0.125,
    };
    let mut out_f = DeviceBuffer::<f32>::zeroed(&stream, N).expect("allocate output");
    let ms = time_launches(
        || {
            // SAFETY: the launch shape and the buffer match the kernel.
            unsafe { module.poly_kernel(stream.as_ref(), config, ROUNDS, coeffs, &mut out_f) }
                .expect("launch poly_kernel");
        },
        sync,
    );
    let got = out_f.to_host_vec(&stream).expect("read output");
    let bad = (0..N)
        .step_by(CHECK_STRIDE)
        .filter(|&i| (got[i] - poly_reference(i as u32, ROUNDS, coeffs)).abs() > 1e-4)
        .count();
    println!("BENCH poly_kernel {ms:.4}");
    if bad != 0 {
        println!("  FAILED: poly_kernel: {bad} wrong elements");
        failures += 1;
    }

    if failures == 0 {
        println!("SUCCESS");
    } else {
        std::process::exit(1);
    }
}
