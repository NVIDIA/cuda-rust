/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-stage-refilled-before-consumer-warps-drain`, BAD variant (the tail rendezvous removed, nothing else).
//!
//! Two-stage, one-prefetch TMA pipeline, 128 threads (4 warps). One thread of warp 0 is the
//! only TMA issuer and all four warps drain every stage. Iteration k issues the fill of tile
//! k + 1 into stage (k + 1) % 2, then every thread waits on `FULL[k % 2]` and reads the
//! stage. There is no CTA rendezvous at the loop tail, so the next iteration's refill of a
//! stage can overtake the reads of warps 1..3.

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

/// Threads per CTA (4 warps).
const BLOCK_THREADS: usize = 128;
/// Double buffer.
const NUM_STAGES: usize = 2;
/// Stage size in `f32` elements (32 x 32, 4096 bytes).
const STAGE_ELEMS: usize = 1024;
/// Ring size in `f32` elements.
const RING_ELEMS: usize = NUM_STAGES * STAGE_ELEMS;
/// Transaction bytes of one stage.
const STAGE_BYTES: u32 = (STAGE_ELEMS * 4) as u32;
/// Tiles streamed through the ring.
const NUM_K_TILES: u32 = 4;
/// All four warps of the CTA drain every stage.
const CONSUMER_WARPS: u32 = 4;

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
    #[verify(no_oob_idx(RING, FULL), no_data_race(RING), uniform_barriers)]
    pub fn single_producer_pipeline(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        static mut RING: SharedArray<f32, RING_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: SharedArray<Barrier, NUM_STAGES, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();

        if tid == 0 {
            let mut s = 0usize;
            while s < NUM_STAGES {
                mbarrier_init(&raw mut FULL[s], 1);
                s += 1;
            }
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Prologue: fill the first stage (NUM_PREFETCH = 1).
        // (Adaptation: the stage index is written as `tid`, which is 0 under this guard. A literal
        // `FULL[0]` / `RING[0]` makes the verifier's symbolic table invalid, see attempt 4.)
        if tid == 0 {
            let pre_s = tid;
            let _ = mbarrier_arrive_expect_tx(&raw const FULL[pre_s], 1, STAGE_BYTES);
            let pre_base = pre_s * STAGE_ELEMS;
            cp_async_bulk_tensor_2d_g2s_cta(
                (&raw mut RING[pre_base]).cast::<u8>(),
                tensor_map,
                0,
                0,
                &raw mut FULL[pre_s],
            );
        }
        thread::sync_threads();

        // Main loop: issue the fill for tile k + 1, then drain stage k % NUM_STAGES.
        let mut drain_s: usize = 0;
        let mut drain_p: u32 = 0;
        let mut acc: f32 = 0.0;
        let mut k: u32 = 0;
        while k < NUM_K_TILES {
            // Issue the next fill before waiting for the current drain: safe because
            // fill_s != drain_s, and because the CTA barrier at the tail of the previous
            // iteration guarantees every warp finished reading fill_s.
            if tid == 0 {
                if k + 1 < NUM_K_TILES {
                    let fill_s = (drain_s + 1) % NUM_STAGES;
                    let _ = mbarrier_arrive_expect_tx(&raw const FULL[fill_s], 1, STAGE_BYTES);
                    let fill_base = fill_s * STAGE_ELEMS;
                    cp_async_bulk_tensor_2d_g2s_cta(
                        (&raw mut RING[fill_base]).cast::<u8>(),
                        tensor_map,
                        0,
                        ((k + 1) * 32) as i32,
                        &raw mut FULL[fill_s],
                    );
                }
            }

            // Wait for stage drain_s to be full. Every thread waits on the mbarrier itself.
            // (Adaptation: `warp_id < 4` holds for all four warps of the CTA. The verifier
            // accepts an mbarrier wait inside a loop only under a warp-role guard.)
            if warp_id < CONSUMER_WARPS {
                while !mbarrier_try_wait_parity(&raw const FULL[drain_s], drain_p) {}

                // Drain: every thread reads its part of the stage (generic-proxy reads).
                let drain_base = drain_s * STAGE_ELEMS;
                let mut c: usize = 0;
                while c < 8 {
                    acc += RING[drain_base + c * BLOCK_THREADS + tid];
                    c += 1;
                }
            }

            // Every thread fences its generic reads of the stage before the release boundary.
            fence_proxy_async_shared_cta();
            // BUG: no rendezvous here. The next iteration's fill of this stage is issued while
            // warps 1..3 may still be reading it. Only warp 0's own reads are ordered before it.

            drain_s += 1;
            if drain_s == NUM_STAGES {
                drain_s = 0;
                drain_p ^= 1;
            }
            k += 1;
        }

        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = acc;
        }
    }
}
