/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `prefix-scan-reuses-warp-sums-without-iteration-barrier`, BAD variant.
//!
//! Protocol (per tile, four tiles, 128 threads = 4 warps):
//!   phase 1: lane 31 of each warp writes its warp's total (warp shuffle reduction, as in the
//!            record's block_prefix_sum_kernel) into WARP_SUMS[warp]
//!   CTA-wide barrier
//!   phase 2: thread 0 scans WARP_SUMS in place
//!   CTA-wide barrier
//!   phase 3: every thread reads WARP_SUMS[warp-1] and WARP_SUMS[last]
//!   BUG: no barrier at the end of the tile iteration.

use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread,
    verify, warp,
};

const NUM_TILES: usize = 4;
const BLOCK_THREADS: usize = 128;
const NUM_WARPS: usize = BLOCK_THREADS / 32;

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
    #[verify(no_oob_idx(WARP_SUMS), no_data_race(WARP_SUMS), uniform_barriers)]
    pub fn prefix_scan(src: &[f32], mut out: DisjointSlice<f32>) {
        static mut WARP_SUMS: SharedArray<f32, NUM_WARPS> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_idx = tid / 32;
        let lane = warp::lane_id();

        let mut previous_sum = 0.0f32;
        let mut acc = 0.0f32;
        let mut t = 0usize;
        while t < NUM_TILES {
            let i = t * BLOCK_THREADS + tid;
            let v = if i < src.len() { src[i] } else { 0.0 };

            // Phase 1: lane 31 of each warp writes the warp's total into WARP_SUMS[warp].
            let warp_total = warp::reduce_sum_f32(v);
            if lane == 31 {
                WARP_SUMS[warp_idx] = warp_total;
            }
            thread::sync_threads();

            // Phase 2: one thread scans WARP_SUMS in place (inclusive).
            if tid == 0 {
                let mut run = 0.0f32;
                let mut w = 0usize;
                while w < NUM_WARPS {
                    run += WARP_SUMS[w];
                    WARP_SUMS[w] = run;
                    w += 1;
                }
            }
            thread::sync_threads();

            // Phase 3: every thread reads the scanned sums.
            let mut before_warp = 0.0f32;
            if tid >= 32 {
                before_warp = WARP_SUMS[warp_idx - 1];
            }
            let total = WARP_SUMS[NUM_WARPS - 1];
            acc += previous_sum + before_warp + v;
            previous_sum += total;

            // BUG: no barrier here. A fast warp starts the next tile and its lane 31 writes
            // WARP_SUMS[w] while a slower warp w+1 still reads WARP_SUMS[w] for this tile.

            t += 1;
        }

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = acc;
        }
    }
}
