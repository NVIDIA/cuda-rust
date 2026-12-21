/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `mbarrier-reinitialized-without-inval`, FIXED variant.
//!
//! Protocol (two tiles, 128 threads, one mbarrier BAR):
//!   thread 0: mbarrier.init(BAR, 128); all: fence.mbarrier_init; CTA-wide barrier
//!   every thread: TILE[tid] = src, mbarrier.arrive(BAR), wait for phase 0, read TILE[neighbour]
//!   CTA-wide barrier (end of tile)
//!   second tile: the same storage is initialized again.
//!   FIX: mbarrier.inval(BAR) before the second init.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive, mbarrier_init, mbarrier_inval, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread, verify,
};

const BLOCK_THREADS: usize = 128;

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
    pub fn reinit_tiles(src: &[f32], mut out: DisjointSlice<f32>) {
        static mut TILE: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;
        static mut BAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let neighbour = (tid + 1) % BLOCK_THREADS;
        let mut acc = 0.0f32;

        // ---- tile 0 ----
        if tid == 0 {
            mbarrier_init(&raw mut BAR, BLOCK_THREADS as u32);
        }
        fence_proxy_async_shared_cta();
        thread::sync_threads();

        let v0 = if tid < src.len() { src[tid] } else { 0.0 };
        TILE[tid] = v0;
        let _ = mbarrier_arrive(&raw const BAR);
        while !mbarrier_try_wait_parity(&raw const BAR, 0) {}
        acc += TILE[neighbour];

        // End of the tile: the barrier has completed its phase, nothing waits on it any more.
        thread::sync_threads();

        // ---- tile 1 ----
        if tid == 0 {
            // FIX (!30446): a completed barrier is invalidated before its storage is initialized again.
            mbarrier_inval(&raw mut BAR);
            mbarrier_init(&raw mut BAR, BLOCK_THREADS as u32);
        }
        fence_proxy_async_shared_cta();
        thread::sync_threads();

        let i1 = BLOCK_THREADS + tid;
        let v1 = if i1 < src.len() { src[i1] } else { 0.0 };
        TILE[tid] = v1;
        let _ = mbarrier_arrive(&raw const BAR);
        while !mbarrier_try_wait_parity(&raw const BAR, 0) {}
        acc += TILE[neighbour];

        thread::sync_threads();

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = acc;
        }
    }
}
