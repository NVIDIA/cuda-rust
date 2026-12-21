/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-store-proxy-fence-only-in-elected-thread`, BAD variant.
//!
//! 128 threads write a shared tile with generic stores, a CTA barrier joins them, and one
//! elected thread issues the TMA bulk store of the tile.
//! Only the elected thread that issues the store executes `fence.proxy.async`, after the
//! barrier. The other 127 writers never fence their stores towards the async proxy.

use cuda_device::{
    SharedArray,
    barrier::fence_proxy_async_shared_cta,
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{
        TmaDescriptor, cp_async_bulk_commit_group, cp_async_bulk_tensor_2d_s2g,
        cp_async_bulk_wait_group_read,
    },
    verify,
};

/// Threads per CTA (4 warps), every thread writes one vector of the tile.
const BLOCK_THREADS: usize = 128;
/// Elements per thread store.
const VEC: usize = 8;
/// Tile size in `f32` elements.
const TILE_ELEMS: usize = BLOCK_THREADS * VEC;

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
    pub fn store_tile(#[grid_constant] tensor_map: &TmaDescriptor, seed: f32) {
        static mut TILE: SharedArray<f32, TILE_ELEMS, 128> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;

        // STS producer: every thread writes one vector of the tile through the generic proxy.
        let mut j: usize = 0;
        while j < VEC {
            TILE[tid * VEC + j] = seed;
            j += 1;
        }

        // BUG (TileLang LowerBulk + InjectFenceProxy): the barrier joins the writers, then only
        // the elected issuing thread fences.
        thread::sync_threads();

        // Async-proxy consumer: one thread fences and issues the TMA store of the whole tile.
        if tid == 0 {
            // (`unsafe` is needed because the kernel has no `Barrier` static: the verify
            // macro treats the fence as a verified operation only next to one.)

            fence_proxy_async_shared_cta();

            cp_async_bulk_tensor_2d_s2g(&raw const TILE as *const u8, tensor_map, 0, 0);

            cp_async_bulk_commit_group();
            cp_async_bulk_wait_group_read(0);
        }
    }
}
