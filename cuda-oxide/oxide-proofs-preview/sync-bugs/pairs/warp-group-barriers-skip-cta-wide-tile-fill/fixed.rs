/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `warp-group-barriers-skip-cta-wide-tile-fill`, FIXED variant.
//!
//! Protocol (two iterations, 256 threads = warp group 0 (warps 0-3) and warp group 1 (warps 4-7)):
//!   all 256 threads fill TILE[tid]
//!   FIX: CTA-wide barrier after the fill
//!   group 1: named barrier 3 with 128 threads, then reads the half of TILE group 0 wrote
//!   group 0: named barrier 4 with 128 threads, then reads the half of TILE group 1 wrote
//!   FIX: CTA-wide barrier after the reads

use cuda_device::{
    DisjointSlice, SharedArray, barrier::barrier_cta_sync, cuda_module, kernel, launch_bounds,
    launch_contract, thread, verify,
};

const NUM_K: usize = 2;
const BLOCK_THREADS: usize = 256;
const GROUP_THREADS: usize = 128;
const GROUP1_BAR_ID: u32 = 3;
const GROUP0_BAR_ID: u32 = 4;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(no_oob_idx(TILE), no_data_race(TILE), uniform_barriers)]
    pub fn warp_group_fill(src: &[f32], mut out: DisjointSlice<f32>) {
        static mut TILE: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;

        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k < NUM_K {
            // All 256 threads fill the shared tile.
            let i = k * BLOCK_THREADS + tid;
            let v = if i < src.len() { src[i] } else { 0.0 };
            TILE[tid] = v;

            // FIX (TileLang PR 3520, first T.sync_threads()): order the fill against both readers.
            thread::sync_threads();

            // Warp group 1: its own 128-thread named barrier, then reads the other group's half.
            if tid >= GROUP_THREADS {
                {
                    barrier_cta_sync(GROUP1_BAR_ID, GROUP_THREADS as u32)
                };
                acc += TILE[tid - GROUP_THREADS];
            }

            // Warp group 0: its own 128-thread named barrier, then reads the other group's half.
            if tid < GROUP_THREADS {
                {
                    barrier_cta_sync(GROUP0_BAR_ID, GROUP_THREADS as u32)
                };
                acc += TILE[tid + GROUP_THREADS];
            }

            // FIX (TileLang PR 3520, second T.sync_threads()): keep the next fill from
            // overwriting a tile the other group is still reading.
            thread::sync_threads();

            k += 1;
        }

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = acc;
        }
    }
}
