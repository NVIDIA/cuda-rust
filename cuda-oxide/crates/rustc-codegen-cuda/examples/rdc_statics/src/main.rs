/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! A static must be one variable for all code of a kernel.
//!
//! `statics-lib` owns a device global, a user-named device global and a
//! shared-memory array. For each, a `#[device]` function writes it and a
//! plain function reads it. The kernels here call both.
//!
//! ```text
//! RDC mode             the #[device] writer is compiled in statics-lib,
//!                      the plain reader is compiled here
//! whole-program mode   both functions are compiled in this crate (default)
//! ```
//!
//! In both modes the reader must see what the writer stored. If each crate
//! had its own copy of the static, the reader would see the initial value.
//!
//! `statics-lib` also owns a `#[constant]`, which a `#[device]` function and
//! a plain function read. In RDC mode both crates then define the constant,
//! and the device link must keep one definition, which the host writes.
//!
//! ```bash
//! CUDA_OXIDE_RDC=1 cargo oxide run rdc_statics
//! cargo oxide run rdc_statics
//! ```

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};
use statics_lib::{
    LIB_SCALE_SYMBOL, TILE_SLOTS, counter_get, counter_set, named_get, named_set, scale_in_caller,
    scale_in_library, tile_load, tile_store,
};

/// Kernels that write a `statics-lib` static through its `#[device]`
/// function and read it back through its plain function.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// A thread that has an output element writes `seed` to the library's
    /// device global, then stores what it reads back. Expected output:
    /// `seed`.
    ///
    /// The global is not atomic, so two threads must not write it in one
    /// launch, also not the same value. The host passes an output of one
    /// element: only thread 0 gets an element, and only it writes.
    #[kernel]
    pub fn global_roundtrip(seed: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        if let Some(slot) = out.get_mut(idx) {
            counter_set(seed);
            *slot = counter_get();
        }
    }

    /// Same round trip as `global_roundtrip`, through the library's
    /// user-named (`#[no_mangle]`) device global. Same rule: the host
    /// passes an output of one element, so one thread writes.
    #[kernel]
    pub fn named_roundtrip(seed: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        if let Some(slot) = out.get_mut(idx) {
            named_set(seed);
            *slot = named_get();
        }
    }

    /// Reads the library's `#[constant]` through its `#[device]` function
    /// (compiled in the library) and through its plain function (compiled
    /// here). Expected output for element `i` and the constant `s`:
    /// `i * s + s`.
    #[kernel]
    pub fn constant_roundtrip(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(slot) = out.get_mut(idx) {
            *slot = scale_in_caller(scale_in_library(i));
        }
    }

    /// Every thread writes a value that depends only on its slot to the
    /// library's shared array, the block synchronizes, and the thread stores
    /// the value it reads back minus the slot part. Expected output: `7`
    /// everywhere.
    #[kernel]
    pub fn shared_roundtrip(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let tile_slot = thread::threadIdx_x() as usize % TILE_SLOTS;
        tile_store(tile_slot, tile_slot as u32 * 3 + 7);
        thread::sync_threads();
        let value = tile_load(tile_slot);
        if let Some(slot) = out.get_mut(idx) {
            *slot = value.wrapping_sub(tile_slot as u32 * 3);
        }
    }
}

/// Output elements of the shared-array launch. One block: the shared
/// array is per block, and every thread of the block must take part in the
/// round trip.
const N: usize = 256;

/// Output elements of a device-global launch. One element, so that one
/// thread writes the global; see `kernels::global_roundtrip`.
const GLOBAL_N: usize = 1;

/// Counts the elements of `got` that differ from `expected` and prints one
/// PASS or FAIL line for the check `name`. Returns `true` on PASS.
fn check(name: &str, got: &[u32], expected: u32) -> bool {
    let bad = got.iter().filter(|&&value| value != expected).count();
    if bad == 0 {
        println!("PASS {name}: all {} elements are {expected}", got.len());
        true
    } else {
        println!(
            "FAIL {name}: {bad} of {} elements differ from {expected} (first: {})",
            got.len(),
            got[0]
        );
        false
    }
}

fn main() {
    let ctx = CudaContext::new(0).expect("create CUDA context");
    let stream = ctx.default_stream();
    // The host writes the library's constant in the module that the kernels
    // run in, so it keeps the loaded module next to the kernel bindings.
    let image = cuda_host::load_embedded_module(&ctx, env!("CARGO_PKG_NAME"))
        .expect("load the device module");
    let module = kernels::from_module(image.clone()).expect("bind kernels");
    let config = LaunchConfig::for_num_elems(N as u32);
    let global_config = LaunchConfig::for_num_elems(GLOBAL_N as u32);
    let mut ok = true;

    let seed = 0x5EED_0042u32;
    let mut out = DeviceBuffer::<u32>::zeroed(&stream, GLOBAL_N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel. The output
    // has one element, so one thread writes the device global.
    unsafe { module.global_roundtrip(stream.as_ref(), global_config, seed, &mut out) }
        .expect("launch global_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("device global", &got, seed);

    let named_seed = 0x0A11_CE5Eu32;
    let mut out = DeviceBuffer::<u32>::zeroed(&stream, GLOBAL_N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel. The output
    // has one element, so one thread writes the device global.
    unsafe { module.named_roundtrip(stream.as_ref(), global_config, named_seed, &mut out) }
        .expect("launch named_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("user-named device global", &got, named_seed);

    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.shared_roundtrip(stream.as_ref(), config, &mut out) }
        .expect("launch shared_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("shared array", &got, 7);

    let scale = 5u32;
    let (constant, size) = image
        .get_global(LIB_SCALE_SYMBOL)
        .expect("find the library's constant");
    assert_eq!(size, size_of::<u32>(), "size of the library's constant");
    // SAFETY: the constant is a `u32` (size checked above), and `scale` is a
    // readable `u32`.
    unsafe { image.copy_bytes_to_device_global_sync(constant, (&raw const scale).cast(), size) }
        .expect("write the constant");
    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.constant_roundtrip(stream.as_ref(), config, &mut out) }
        .expect("launch constant_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    let bad = got
        .iter()
        .enumerate()
        .filter(|&(i, &value)| value != i as u32 * scale + scale)
        .count();
    if bad == 0 {
        println!(
            "PASS constant: all {} elements are i * {scale} + {scale}",
            got.len()
        );
    } else {
        println!(
            "FAIL constant: {bad} of {} elements differ from i * {scale} + {scale} (first: {})",
            got.len(),
            got[0]
        );
        ok = false;
    }

    if ok {
        println!("SUCCESS");
    } else {
        std::process::exit(1);
    }
}
