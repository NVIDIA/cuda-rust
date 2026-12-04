/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `pdl-bias-read-before-griddepcontrol-wait`, FIXED variant.
//!
//! Protocol (programmatic dependent launch, 64 threads: warp 0 is the activation loader, warp 1
//! the compute warp):
//!   compute warp: reads the bias (may be written by the preceding grid)
//!   loader warp: griddepcontrol.wait, then stages the activation into BUF
//!   CTA barrier
//!   compute warp: reads BUF, adds the bias, writes the output
//!   all: griddepcontrol.launch_dependents
//!   FIX: griddepcontrol.wait in the compute warp before the bias load.

use cuda_device::{
    DisjointSlice, SharedArray, barrier::nanosleep, cuda_module, grid, kernel, launch_bounds,
    launch_contract, programmatic_dependent_launch, thread, verify, warp,
};

const LOADER_WARP: u32 = 0;
const COMPUTE_WARP: u32 = 1;
const VEC: usize = 32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (64, 1, 1),
    )]
    #[programmatic_dependent_launch]
    #[verify(no_oob_idx(BUF), no_data_race(BUF), uniform_barriers)]
    pub fn pdl_dense(act: &[u32], bias: &[u32], mut out: DisjointSlice<u32>) {
        static mut BUF: SharedArray<u32, VEC, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let lane = tid % 32;

        let mut bias_val: u32 = 0;
        if warp_id == COMPUTE_WARP {
            // FIX (PR 7591): the bias may be written by the preceding kernel, so the compute warp
            // waits before reading it.
            grid::dependency::wait();
            if lane < bias.len() {
                bias_val = bias[lane];
            }
        }

        if warp_id == LOADER_WARP {
            // The activation is produced by the preceding grid: wait, then stage it.
            grid::dependency::wait();
            let a = if lane < act.len() { act[lane] } else { 0 };
            BUF[lane] = a;
        }
        thread::sync_threads();

        if warp_id == COMPUTE_WARP {
            let v = BUF[lane].wrapping_add(bias_val);
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = v;
            }
        }
        grid::dependency::trigger_dependents();
    }

    /// Predecessor grid for the hardware run only (the `late_store` kernel of the pair's
    /// gpu_check.py). It lets its dependents start at once, sleeps about 50 us, and only then
    /// writes the activation and the bias the dependent kernel reads. Not part of the pair and
    /// identical in both variants.
    #[kernel(launch_context = lc)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
    )]
    pub fn late_store(mut act: DisjointSlice<u32>, mut bias: DisjointSlice<u32>, base: u32) {
        let _ = lc;
        let tid = thread::threadIdx_x();
        unsafe { grid::dependency::trigger_dependents() };
        let mut i = 0u32;
        while i < 50 {
            unsafe { nanosleep(1000) };
            i += 1;
        }
        if let Some(a) = act.get_mut(thread::index_1d()) {
            *a = base + tid;
        }
        if let Some(b) = bias.get_mut(thread::index_1d()) {
            *b = base * 2 + tid;
        }
    }
}
