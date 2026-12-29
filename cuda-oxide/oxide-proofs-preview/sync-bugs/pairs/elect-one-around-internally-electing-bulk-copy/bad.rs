/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `elect-one-around-internally-electing-bulk-copy`, BAD variant.
//!
//! One CTA, one warp (32 threads). Thread 0 initializes the mbarrier and posts the transaction
//! bytes. The bulk copy is a collective operation: the whole warp reaches it and one issuing
//! lane is elected inside it with a full-mask `elect.sync`. All threads wait on the barrier,
//! thread 0 consumes the tile.
//!
//! cuda-oxide has no collective copy that elects internally. The raw TMA instruction is issued
//! by whichever thread executes it, so the internal election of `cute.copy` is written out here
//! as one full-mask `elect_sync` around the copy. BUG: a second, user-side `elect_sync`
//! wraps it, so the inner full-mask election is reached by one lane only.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive_expect_tx, mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// 32 x 8 f32 tile.
const TILE_ELEMS: usize = 256;
/// Bytes of one tile.
const TILE_BYTES: u32 = (TILE_ELEMS * 4) as u32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
    )]
    #[verify(no_oob_idx(SA), no_data_race(SA), uniform_barriers)]
    pub fn bulk_g2s(#[grid_constant] tensor_map: &TmaDescriptor, mut out: DisjointSlice<f32>) {
        static mut SA: SharedArray<f32, TILE_ELEMS, 128> = SharedArray::UNINIT;
        static mut MBAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;

        if tid == 0 {
            mbarrier_init(&raw mut MBAR, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const MBAR, 1, TILE_BYTES);
        }
        fence_proxy_async_shared_cta();
        thread::sync_threads();

        // BUG: the copy is wrapped in a user-side election although it elects its issuing lane
        // internally. Only the outer-elected lane reaches the inner full-mask elect.sync.
        if warp::is_elected_sync(u32::MAX) {
            if warp::is_elected_sync(u32::MAX) {
                cp_async_bulk_tensor_2d_g2s_cta(
                    &raw mut SA as *mut u8,
                    tensor_map,
                    0,
                    0,
                    &raw mut MBAR,
                );
            }
        }

        while !mbarrier_try_wait_parity(&raw const MBAR, 0) {}

        if tid == 0 {
            let val = SA[tid];
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = val;
            }
        }
    }
}
