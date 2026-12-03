/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `bulk-copy-issued-by-every-thread`, FIXED variant.
//!
//! One warp (32 threads). Thread 0 initializes the count-1 barrier, posts the tile's
//! transaction bytes and makes the one arrival. One elected lane issues the bulk copy into the
//! shared tile, so one `complete_tx` balances the bytes posted. Every thread waits on the
//! barrier, then thread 0 reads the tile back.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx, mbarrier_init,
        mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify,
};

/// Tile size in `f32` elements (32 x 8 floats, 1 KB per bulk copy).
const TILE_ELEMS: usize = 256;
/// Transaction bytes of one bulk copy.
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
    pub fn bulk_copy_tile(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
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

        // Thread 0 posts the 1024 bytes once and makes the barrier's one arrival.
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const MBAR, 1, TILE_BYTES);
        }

        // FIX: one lane issues the copy, one complete_tx of 1024 bytes balances the expect_tx.
        if tid == 0 {
            cp_async_bulk_tensor_2d_g2s_cta(
                &raw mut SA as *mut u8,
                tensor_map,
                0,
                0,
                &raw mut MBAR,
            );
        }

        while !mbarrier_try_wait_parity(&raw const MBAR, 0) {}

        // One-thread read-back of the tile.
        let mut acc: f32 = 0.0;
        if tid == 0 {
            let mut i: usize = 0;
            while i < TILE_ELEMS {
                acc += SA[i];
                i += 1;
            }
        }
        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = acc;
        }
    }
}
