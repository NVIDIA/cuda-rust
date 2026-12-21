/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `smem-store-to-tma-without-proxy-fence`, FIXED variant.
//!
//! 128 threads write a tile into shared memory with generic stores and hand it to an
//! async-proxy reader, a TMA bulk store issued by one thread, after a CTA barrier.
//! Every writing thread executes `fence.proxy.async.shared::cta` after its stores and before
//! the handoff.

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

        // FIX (MR !23651): every writing thread fences its generic stores towards the async
        // proxy before the handoff.
        // (`unsafe` is needed because the kernel has no `Barrier` static: the verify
        // macro treats the fence as a verified operation only next to one.)

        fence_proxy_async_shared_cta();

        thread::sync_threads();

        // Async-proxy consumer: one thread issues the TMA store of the whole tile.
        if tid == 0 {
            cp_async_bulk_tensor_2d_s2g(&raw const TILE as *const u8, tensor_map, 0, 0);

            cp_async_bulk_commit_group();
            cp_async_bulk_wait_group_read(0);
        }
    }
}
