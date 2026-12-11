/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! RDC mode links only the crates that a device call connects.
//!
//! ```text
//!                          ┌──► left-lib  (#[device] fn scale_plus)  ──┐
//! rdc_groups (kernel `run`)┤                                           ├──► math-lib
//!                          └──► right-lib (#[device] fn scale_twice) ──┘    (#[device] fn scale)
//!        one group: RDC mode links these four crates to one image
//!
//! other-kernels (kernel `offset`)
//!        no device call to or from another crate: not linked
//! ```
//!
//! The four crates form a diamond, and `rdc_groups` reaches `math-lib`
//! only through the two libraries. The link must find the whole group
//! from the calls between neighbours.
//!
//! Each kernel crate must load as its own module and give its own result.
//! `verify-code-shape.sh` checks, after an RDC build, that the linked image
//! has `run` and does not have `offset`: `other-kernels` stays a module of
//! its own, as in whole-program mode.
//!
//! ```bash
//! CUDA_OXIDE_RDC=1 cargo oxide run rdc_groups
//! cargo oxide run rdc_groups
//! ```

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};
use left_lib::scale_plus;
use right_lib::scale_twice;

/// The kernels of the application crate.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// Writes `scale_plus(i) + scale_twice(i)` to element `i`. Each of
    /// the two `#[device]` functions is in another crate and calls the
    /// `#[device]` function of `math-lib`.
    #[kernel]
    pub fn run(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            *slot = scale_plus(i as u32).wrapping_add(scale_twice(i as u32));
        }
    }
}

/// Output elements per launch.
const N: usize = 1024;

/// Counts the elements of `got` that differ from `expected(i)` and prints
/// one PASS or FAIL line for the check `name`. Returns `true` on PASS.
fn check(name: &str, got: &[u32], expected: impl Fn(u32) -> u32) -> bool {
    let bad = got
        .iter()
        .enumerate()
        .filter(|&(i, &value)| value != expected(i as u32))
        .count();
    if bad == 0 {
        println!("PASS {name}: all {} elements match", got.len());
        true
    } else {
        println!("FAIL {name}: {bad} of {} elements differ", got.len());
        false
    }
}

fn main() {
    let ctx = CudaContext::new(0).expect("create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("load the application kernels");
    let other = other_kernels::kernels::load(&ctx).expect("load the kernels of other-kernels");
    let config = LaunchConfig::for_num_elems(N as u32);
    let mut ok = true;

    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { module.run(stream.as_ref(), config, &mut out) }.expect("launch run");
    let got = out.to_host_vec(&stream).expect("read output");
    let scale = |x: u32| x.wrapping_mul(3).wrapping_add(1);
    ok &= check("run of rdc_groups", &got, |i| {
        scale(i).wrapping_add(5).wrapping_add(scale(scale(i)))
    });

    let mut out = DeviceBuffer::<u32>::zeroed(&stream, N).expect("allocate output");
    // SAFETY: the launch shape and the buffer match the kernel.
    unsafe { other.offset(stream.as_ref(), config, &mut out) }.expect("launch offset");
    let got = out.to_host_vec(&stream).expect("read output");
    ok &= check("offset of other-kernels", &got, |i| {
        i + other_kernels::OFFSET
    });

    if ok {
        println!("SUCCESS");
    } else {
        std::process::exit(1);
    }
}
