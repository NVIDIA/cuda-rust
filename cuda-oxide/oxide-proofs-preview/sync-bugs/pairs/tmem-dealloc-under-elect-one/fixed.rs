/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-dealloc-under-elect-one (FIXED variant).
//!
//! Warp 0 allocates TMEM (512 columns) and relinquishes the permit. Epilogue warps
//! 0-3 publish the TMEM address they would consume, then all warps rendezvous
//! before the teardown. 160 threads, one CTA. No MMA and no mbarrier, as in the litmus.
//!
//! FIX: the whole allocator warp issues the dealloc, gated on the warp-role check only.

use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract,
    tcgen05::{tcgen05_alloc, tcgen05_dealloc, tcgen05_relinquish_alloc_permit},
    thread, verify, warp,
};

const TMEM_COLS: u32 = 512;
const NUM_EPILOGUE_WARPS: u32 = 4;
const TMEM_ALLOCATOR_WARP: u32 = 0;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(160)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (160, 1, 1),
    )]
    #[verify(
        no_oob_idx(TMEM_ADDR),
        no_data_race(TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn tmem_dealloc_elect(mut out: DisjointSlice<u32>) {
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let warp_id = warp::warp_id();

        // Allocation: the allocator warp allocates and relinquishes the permit (full warp).
        if warp_id == TMEM_ALLOCATOR_WARP {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        // Epilogue warps publish the TMEM address they would consume.
        if warp_id < NUM_EPILOGUE_WARPS {
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = tmem_addr;
            }
        }

        // Rendezvous before the teardown.
        thread::sync_threads();

        // FIX: the whole allocator warp issues the dealloc.
        if warp_id == TMEM_ALLOCATOR_WARP {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
