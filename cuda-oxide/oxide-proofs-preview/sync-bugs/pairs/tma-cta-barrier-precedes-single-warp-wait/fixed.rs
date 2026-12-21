/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-cta-barrier-precedes-single-warp-wait`, FIXED variant.
//!
//! 128 threads (4 warps). One thread of warp 0 arms `FULL` and issues one TMA load into
//! `TILE`. Only warp 0 waits on `FULL`. Warps 1..3 never wait on the mbarrier: they are
//! ordered after the TMA writes because the CTA barrier they pass is passed by warp 0 after
//! its wait. Then every thread reads one row of the tile through the generic proxy.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx, mbarrier_init,
        mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// Threads per CTA (4 warps), one tile row per thread.
const BLOCK_THREADS: usize = 128;
/// Columns per tile row.
const TILE_K: usize = 32;
/// Tile size in `f32` elements (16384 bytes).
const TILE_ELEMS: usize = BLOCK_THREADS * TILE_K;
/// Transaction bytes of the tile.
const TILE_BYTES: u32 = (TILE_ELEMS * 4) as u32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
    )]
    #[verify(no_oob_idx(TILE), no_data_race(TILE), uniform_barriers)]
    pub fn single_warp_wait(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        static mut TILE: SharedArray<f32, TILE_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();

        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // One tile: the elected lane of warp 0 arms the barrier and issues the TMA load.
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const FULL, 1, TILE_BYTES);
            cp_async_bulk_tensor_2d_g2s_cta(
                &raw mut TILE as *mut u8,
                tensor_map,
                0,
                0,
                &raw mut FULL,
            );
        }

        // Warp 0 alone waits for the TMA to complete; the CTA barrier passes that on to every warp.
        if warp_id == 0 {
            while !mbarrier_try_wait_parity(&raw const FULL, 0) {}
        }
        thread::sync_threads();

        // Every thread reads one row of the tile (generic-proxy reads of shared memory).
        let mut acc: f32 = 0.0;
        let mut col: usize = 0;
        while col < TILE_K {
            acc += TILE[tid * TILE_K + col];
            col += 1;
        }
        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = acc;
        }
    }
}
