/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `producer-tail-starts-on-the-sentinel-stage`, FIXED variant.
//!
//! Protocol (96 threads: warp 0 is the scheduler/producer, warps 1 and 2 are consumers, 2 stages):
//!   producer, item i (3 work items, then the END sentinel): wait EMPTY[stage] with the pipeline
//!     state's parity, elected lane writes SLOT[stage] and arrives on FULL[stage]
//!   producer tail: one wait per stage on EMPTY, starting at the pipeline state
//!   consumers, item i: wait FULL[stage], read SLOT[stage], every thread arrives on EMPTY[stage]
//!   FIX: the pipeline state is advanced once after the sentinel's commit, before the tail.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive, mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

const NUM_STAGES: usize = 2;
const NUM_ITEMS: u32 = 3;
const PRODUCER_WARP: u32 = 0;
const FIRST_CONSUMER_WARP: u32 = 1;
const CONSUMER_THREADS: u32 = 64;
const END: u32 = u32::MAX;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(96)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (96, 1, 1),
    )]
    #[verify(no_oob_idx(SLOT, FULL, EMPTY), no_data_race(SLOT), uniform_barriers)]
    pub fn sentinel_tail(mut out: DisjointSlice<u32>) {
        static mut SLOT: SharedArray<u32, NUM_STAGES, 4> = SharedArray::UNINIT;
        /// count 1: the producer's elected lane
        static mut FULL: SharedArray<Barrier, NUM_STAGES, 8> = SharedArray::UNINIT;
        /// count 64: every consumer thread
        static mut EMPTY: SharedArray<Barrier, NUM_STAGES, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            let mut s = 0usize;
            while s < NUM_STAGES {
                mbarrier_init(&raw mut FULL[s], 1);
                mbarrier_init(&raw mut EMPTY[s], CONSUMER_THREADS);
                s += 1;
            }
        }
        fence_proxy_async_shared_cta();
        thread::sync_threads();

        // Producer (scheduler warp). Pipeline state = (stage, empty_parity): the j-th acquire of a
        // stage waits for parity (j & 1) ^ 1.
        if warp_id == PRODUCER_WARP {
            let mut stage: usize = 0;
            let mut empty_parity: u32 = 1;

            // Work items 0..2.
            let mut i: u32 = 0;
            while i < NUM_ITEMS {
                while !mbarrier_try_wait_parity(&raw const EMPTY[stage], empty_parity) {}
                if lane_id == 0 {
                    SLOT[stage] = i + 1;
                    let _ = mbarrier_arrive(&raw const FULL[stage]);
                }
                stage += 1;
                if stage == NUM_STAGES {
                    stage = 0;
                    empty_parity ^= 1;
                }
                i += 1;
            }

            // The END sentinel, committed from the current pipeline state.
            while !mbarrier_try_wait_parity(&raw const EMPTY[stage], empty_parity) {}
            if lane_id == 0 {
                SLOT[stage] = END;
                let _ = mbarrier_arrive(&raw const FULL[stage]);
            }

            // FIX (cudnn-frontend PR 2354): advance the state past the sentinel before the tail.
            stage += 1;
            if stage == NUM_STAGES {
                stage = 0;
                empty_parity ^= 1;
            }

            // Tail: wait once on every stage's empty barrier, starting at the pipeline state.
            let mut k: usize = 0;
            while k < NUM_STAGES {
                while !mbarrier_try_wait_parity(&raw const EMPTY[stage], empty_parity) {}
                stage += 1;
                if stage == NUM_STAGES {
                    stage = 0;
                    empty_parity ^= 1;
                }
                k += 1;
            }
        }

        // Consumers: wait for each item, read it, release the stage (every thread arrives).
        if warp_id >= FIRST_CONSUMER_WARP {
            let mut c_stage: usize = 0;
            let mut full_parity: u32 = 0;
            let mut acc: u32 = 0;
            let mut i: u32 = 0;
            while i < NUM_ITEMS + 1 {
                while !mbarrier_try_wait_parity(&raw const FULL[c_stage], full_parity) {}
                let v = SLOT[c_stage];
                if i < NUM_ITEMS {
                    acc += v;
                }
                let _ = mbarrier_arrive(&raw const EMPTY[c_stage]);
                c_stage += 1;
                if c_stage == NUM_STAGES {
                    c_stage = 0;
                    full_parity ^= 1;
                }
                i += 1;
            }
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }
    }
}
