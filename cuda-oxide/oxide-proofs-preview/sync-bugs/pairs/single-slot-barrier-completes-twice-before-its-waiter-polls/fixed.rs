/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `single-slot-barrier-completes-twice-before-its-waiter-polls`, FIXED variant.
//!
//! Protocol (96 threads: warp 0 is the waiter, warps 1 and 2 are the CG warps, 4 chunks):
//!   waiter, chunk c:  elected lane arrives on STATEQ_DONE[c % 2], then the warp waits for
//!                     UPDATE_READY and reads VAL[c % 2]
//!   CG warps, chunk c: (c > 0) wait for STATEQ_DONE[(c - 1) % 2] with parity ((c - 1) / 2) % 2,
//!                     warp 1's elected lane writes VAL[c % 2], one elected arrival per CG warp
//!                     on UPDATE_READY
//!   FIX: two UPDATE_READY slots (UPDATE_READY0 / UPDATE_READY1) selected by c % 2, waited with
//!        parity (c / 2) % 2.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive, mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

const WAITER_WARP: u32 = 0;
const FIRST_CG_WARP: u32 = 1;
const NUM_CG_WARPS: u32 = 2;
const NUM_CHUNKS: u32 = 4;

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
    #[verify(no_oob_idx(VAL, STATEQ_DONE), no_data_race(VAL), uniform_barriers)]
    pub fn chunk_chain(mut out: DisjointSlice<u32>) {
        static mut VAL: SharedArray<u32, 2, 4> = SharedArray::UNINIT;
        /// The waiter tells the CG warps that chunk c's state query is committed.
        static mut STATEQ_DONE: SharedArray<Barrier, 2, 8> = SharedArray::UNINIT;
        /// The CG warps tell the waiter that chunk c's update is in VAL[c % 2].
        static mut UPDATE_READY0: Barrier = Barrier::UNINIT;
        static mut UPDATE_READY1: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            mbarrier_init(&raw mut STATEQ_DONE[0], 1);
            mbarrier_init(&raw mut STATEQ_DONE[1], 1);
            // FIX (PR 8684): two UPDATE_READY slots, indexed by chunk % 2.
            mbarrier_init(&raw mut UPDATE_READY0, NUM_CG_WARPS);
            mbarrier_init(&raw mut UPDATE_READY1, NUM_CG_WARPS);
        }
        fence_proxy_async_shared_cta();
        thread::sync_threads();

        // Waiter: commit STATEQ_DONE(c), then wait for UPDATE_READY(c) and consume the update.
        if warp_id == WAITER_WARP {
            let mut acc = 0u32;
            let mut slot: usize = 0; // c % 2
            let mut parity: u32 = 0; // (c / 2) % 2
            let mut c: u32 = 0;
            while c < NUM_CHUNKS {
                if lane_id == 0 {
                    let _ = mbarrier_arrive(&raw const STATEQ_DONE[slot]);
                }
                // FIX: slot c % 2, parity (c / 2) % 2.
                if slot == 0 {
                    while !mbarrier_try_wait_parity(&raw const UPDATE_READY0, parity) {}
                    acc += VAL[slot];
                } else {
                    while !mbarrier_try_wait_parity(&raw const UPDATE_READY1, parity) {}
                    acc += VAL[slot];
                }
                warp::sync_mask(u32::MAX);

                slot += 1;
                if slot == 2 {
                    slot = 0;
                    parity ^= 1;
                }
                c += 1;
            }
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }

        // CG warps: chunk c's update is written to VAL[c % 2] and announced with one elected
        // arrival per warp; chunk c + 1 starts once STATEQ_DONE(c) is committed.
        if warp_id >= FIRST_CG_WARP {
            let mut slot: usize = 0; // c % 2
            let mut parity: u32 = 0; // (c / 2) % 2
            let mut c: u32 = 0;
            while c < NUM_CHUNKS {
                if lane_id == 0 {
                    if slot == 0 {
                        if warp_id == 1 {
                            VAL[slot] = c + 1;
                            let _ = mbarrier_arrive(&raw const UPDATE_READY0);
                        } else {
                            let _ = mbarrier_arrive(&raw const UPDATE_READY0);
                        }
                    } else {
                        if warp_id == 1 {
                            VAL[slot] = c + 1;
                            let _ = mbarrier_arrive(&raw const UPDATE_READY1);
                        } else {
                            let _ = mbarrier_arrive(&raw const UPDATE_READY1);
                        }
                    }
                }
                if c + 1 < NUM_CHUNKS {
                    while !mbarrier_try_wait_parity(&raw const STATEQ_DONE[slot], parity) {}
                }

                slot += 1;
                if slot == 2 {
                    slot = 0;
                    parity ^= 1;
                }
                c += 1;
            }
        }
    }
}
