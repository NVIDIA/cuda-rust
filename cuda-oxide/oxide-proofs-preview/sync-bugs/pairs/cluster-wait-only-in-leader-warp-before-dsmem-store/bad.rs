/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `cluster-wait-only-in-leader-warp-before-dsmem-store`, BAD variant.
//!
//! Cluster of 4 CTAs, 128 threads (4 warps) each. Every thread arrives at the cluster barrier
//! but only warp 0 of CTA rank 0 waits (BUG). Thread t (t < 4) then
//! writes this CTA's partial into CTA t's shared memory through DSMEM. A second cluster
//! arrive + wait publishes the remote stores, then thread 0 sums the slots it received.
//!
//! ADAPTATION (layout only): the litmus source stores into slot `my_rank` of CTA t. The
//! verifier's race check treats a DSMEM store as a store to the local array, so four threads
//! storing at index `my_rank` count as a race (see fixed_faithful.rs and its log). Here CTA t
//! receives rank r's partial at slot `4 * t + r`, which gives every writer thread its own index.

use cuda_device::{
    DisjointSlice, cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    shared::SharedArray, thread, verify, warp,
};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[cluster_launch(4, 1, 1)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
    )]
    #[verify(no_oob_idx(SLOTS), no_data_race(SLOTS), uniform_barriers)]
    pub fn cluster_exchange(mut out: DisjointSlice<u32>) {
        /// CTA t uses slots 4*t .. 4*t+3: slot[4*t + r] receives CTA r's partial through DSMEM.
        static mut SLOTS: SharedArray<u32, 16, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let my_rank = cluster::cluster_ctaidX();
        let _ = warp_id;

        // BUG: every thread arrives, but only warp 0 of rank 0 waits. The other threads go on
        // to write peer CTAs' shared memory while a peer may not have started, and arrive a
        // second time below before the first phase completed.
        {
            cluster::barrier_cluster_arrive();
        }
        if my_rank == 0 {
            if warp_id == 0 {
                {
                    cluster::barrier_cluster_wait();
                }
            }
        }

        // Thread t (t < 4) writes this CTA's partial into slot 4*t + my_rank of CTA t.
        // Written out per thread with constant offsets: with the index `tid * 4 + my_rank`
        // under `tid < 4` Lean's `omega` could not close the bounds goal (two attempts).
        if tid == 0 {
            *cluster::map_shared_rank_mut(&raw mut SLOTS[my_rank as usize], 0) = my_rank + 1;
        }
        if tid == 1 {
            *cluster::map_shared_rank_mut(&raw mut SLOTS[(my_rank + 4) as usize], 1) = my_rank + 1;
        }
        if tid == 2 {
            *cluster::map_shared_rank_mut(&raw mut SLOTS[(my_rank + 8) as usize], 2) = my_rank + 1;
        }
        if tid == 3 {
            *cluster::map_shared_rank_mut(&raw mut SLOTS[(my_rank + 12) as usize], 3) = my_rank + 1;
        }

        // Publish the remote stores and keep every CTA alive until the peers' stores landed.
        cluster::cluster_sync();

        // Each CTA combines the partials it received.
        if tid == 0 {
            let base = (my_rank * 4) as usize;
            let acc = SLOTS[base] + SLOTS[base + 1] + SLOTS[base + 2] + SLOTS[base + 3];
            if let Some(slot) = out.get_mut(idx) {
                *slot = acc;
            }
        }
    }
}
