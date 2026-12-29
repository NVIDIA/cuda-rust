/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `load-warp-skips-source-tile-epilogue-still-waits`, BAD variant.
//!
//! Protocol (160 threads: warp 0 is the epilogue-load warp, warps 1-4 are the epilogue):
//!   load warp: decides whether the source tile C is needed; if so its elected lane arms
//!     FULL_BAR with expect_tx and issues the TMA load into SMEM
//!   epilogue warps: decide with their own rule (`beta != 0`) whether C is needed; if so they
//!     wait on FULL_BAR and read one row of SMEM each
//!   BUG: the load warp loads C only if `dbeta_nonzero == 0 && beta != 0`.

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

const TILE_M: usize = 128; // rows of the source tile C, one per epilogue thread
const TILE_K: usize = 32; // cols
const TILE_SIZE: usize = TILE_M * TILE_K;
const TILE_BYTES: u32 = (TILE_SIZE * 4) as u32;
const LOAD_WARP: u32 = 0;
const FIRST_EPILOGUE_WARP: u32 = 1;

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
    #[verify(no_oob_idx(SMEM), no_data_race(SMEM), uniform_barriers)]
    pub fn epilogue_source_tile(
        #[grid_constant] tma_c_desc: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
        dbeta_nonzero: u32,
        beta: u32,
    ) {
        static mut SMEM: SharedArray<f32, TILE_SIZE, 128> = SharedArray::UNINIT;
        static mut FULL_BAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            mbarrier_init(&raw mut FULL_BAR, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Load warp: is_producer_load_needed().
        // BUG (Sm90ScalarBroadcast::is_zero before PR 3802): a null beta_ptr counts as "beta is
        // zero" whenever dBeta is nonzero, whatever the scalar beta says; the C tile is not
        // loaded and the load warp never arrives on FULL_BAR.
        if warp_id == LOAD_WARP {
            if dbeta_nonzero == 0 {
                if beta != 0 {
                    if lane_id == 0 {
                        let _ = mbarrier_arrive_expect_tx(&raw const FULL_BAR, 1, TILE_BYTES);
                        cp_async_bulk_tensor_2d_g2s_cta(
                            &raw mut SMEM as *mut u8,
                            tma_c_desc,
                            0,
                            0,
                            &raw mut FULL_BAR,
                        );
                    }
                }
            }
        }

        // Epilogue warps: the tile is needed whenever the scalar beta is nonzero; wait for it and
        // read one row per thread.
        if warp_id >= FIRST_EPILOGUE_WARP {
            let mut acc = 0.0f32;
            if beta != 0 {
                while !mbarrier_try_wait_parity(&raw const FULL_BAR, 0) {}
                let row = tid - 32;
                let mut col = 0usize;
                while col < TILE_K {
                    acc += SMEM[row * TILE_K + col];
                    col += 1;
                }
            }
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }
    }
}
