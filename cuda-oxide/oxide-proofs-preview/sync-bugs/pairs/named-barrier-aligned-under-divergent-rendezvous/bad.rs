/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `named-barrier-aligned-under-divergent-rendezvous`, BAD variant.
//!
//! Protocol (192 threads = 6 warps): warps 0-3 (warp 0 allocates TMEM) and warp 4 rendezvous on
//! named barrier 2 (160 threads) from two different instructions, then read the published TMEM
//! address. A CTA-wide barrier precedes the dealloc by warp 0.
//!   BUG: the rendezvous uses the aligned `barrier.cta.sync.aligned`.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::barrier_cta_sync_aligned,
    cuda_module, kernel, launch_bounds, launch_contract,
    tcgen05::{tcgen05_alloc, tcgen05_dealloc, tcgen05_relinquish_alloc_permit},
    thread, verify, warp,
};

const RENDEZVOUS_ID: u32 = 2;
const RENDEZVOUS_THREADS: u32 = 160;
const NUM_TMEM_COLS: u32 = 32;
/// Hardware-check plumbing: TMEM_ADDR holds this value until the allocation is published.
const ADDR_SENTINEL: u32 = 0xFFFF_FFFF;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(192)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (192, 1, 1),
    )]
    #[verify(
        no_oob_idx(TMEM_ADDR),
        no_data_race(TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn split_allocation(mut out: DisjointSlice<u32>) {
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let warp_id = warp::warp_id();
        let mut addr = 0u32;

        // Plumbing for the hardware check only, identical in both variants: TMEM_ADDR starts as a
        // sentinel, so a thread that reads it before the allocation was published reports the
        // sentinel instead of whatever shared memory held.
        if thread::threadIdx_x() == 0 {
            TMEM_ADDR[0] = ADDR_SENTINEL;
        }
        thread::sync_threads();

        // Warp 4 reaches the allocation rendezvous from its own code path.
        if warp_id == 4 {
            // BUG: the aligned barrier.cta.sync.aligned, reached from two different instructions.
            {
                barrier_cta_sync_aligned(RENDEZVOUS_ID, RENDEZVOUS_THREADS)
            };
            addr = TMEM_ADDR[0];
        }

        // Warps 0-3 allocate (warp 0 is the allocator warp) and reach the same rendezvous.
        if warp_id < 4 {
            if warp_id == 0 {
                tcgen05_alloc(&raw mut TMEM_ADDR[0], NUM_TMEM_COLS);
            }
            // BUG: the aligned barrier.cta.sync.aligned, reached from two different instructions.
            {
                barrier_cta_sync_aligned(RENDEZVOUS_ID, RENDEZVOUS_THREADS)
            };
            addr = TMEM_ADDR[0];
        }

        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_relinquish_alloc_permit();
            tcgen05_dealloc(TMEM_ADDR[0], NUM_TMEM_COLS);
        }

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = addr;
        }
    }
}
