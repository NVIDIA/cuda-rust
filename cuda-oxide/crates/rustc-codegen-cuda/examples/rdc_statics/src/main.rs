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
//! RDC mode (default)   the #[device] writer is compiled in statics-lib,
//!                      the plain reader is compiled here
//! whole-program mode   both functions are compiled in this crate
//! ```
//!
//! In both modes the reader must see what the writer stored. If each crate
//! had its own copy of the static, the reader would see the initial value.
//!
//! ```bash
//! cargo oxide run rdc_statics
//! CUDA_OXIDE_RDC=0 cargo oxide run rdc_statics
//! ```

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};
use statics_lib::{
    TILE_SLOTS, counter_get, counter_set, named_get, named_set, tile_load, tile_store,
};

/// Kernels that write a `statics-lib` static through its `#[device]`
/// function and read it back through its plain function.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// Every thread writes `seed` to the library's device global, then
    /// stores what it reads back. Expected output: `seed` everywhere.
    #[kernel]
    pub fn global_roundtrip(seed: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        if let Some(slot) = out.get_mut(idx) {
            counter_set(seed);
            *slot = counter_get();
        }
    }

    /// Same round trip as `global_roundtrip`, through the library's
    /// user-named (`#[no_mangle]`) device global.
    #[kernel]
    pub fn named_roundtrip(seed: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        if let Some(slot) = out.get_mut(idx) {
            named_set(seed);
            *slot = named_get();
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

/// Output elements per launch. One block: the shared array is per block,
/// and every thread of the block must take part in the round trip.
const N: usize = 256;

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
    let module = kernels::load(&ctx).expect("load kernels");
    let config = LaunchConfig::for_num_elems(N as u32);
    let mut ok = true;

    let seed = 0x5EED_0042u32;
    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.global_roundtrip(stream.as_ref(), config, seed, &mut out) }
        .expect("launch global_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("device global", &got, seed);

    let named_seed = 0x0A11_CE5Eu32;
    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.named_roundtrip(stream.as_ref(), config, named_seed, &mut out) }
        .expect("launch named_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("user-named device global", &got, named_seed);

    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.shared_roundtrip(stream.as_ref(), config, &mut out) }
        .expect("launch shared_roundtrip");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("shared array", &got, 7);

    if ok {
        println!("SUCCESS");
    } else {
        std::process::exit(1);
    }
}
