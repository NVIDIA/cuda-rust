/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `relaxed-cluster-arrive-publishes-smem`, BAD variant.
//!
//! Cluster of 2 CTAs, 32 threads each. Every thread writes its element of the local tile.
//! BUG: the stores are "published" by a CTA barrier plus `barrier.cluster.arrive.relaxed` +
//! `barrier.cluster.wait`, which has no release semantics. Rank 0 then reads the peer's tile
//! through DSMEM. A second cluster arrive + wait completes the remote reads before exit.

use cuda_device::{
    DisjointSlice, cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    shared::SharedArray, thread, verify,
};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[cluster_launch(2, 1, 1)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
    )]
    #[verify(no_oob_idx(SMEM_BUF), no_data_race(SMEM_BUF), uniform_barriers)]
    pub fn cluster_tile_reduce(mut out: DisjointSlice<u32>) {
        static mut SMEM_BUF: SharedArray<u32, 32, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let rank = cluster::cluster_ctaidX();

        // Every CTA writes its local tile.
        SMEM_BUF[tid] = rank * 1000 + tid_u32;

        // BUG: a CTA barrier followed by a relaxed cluster arrival. The relaxed arrival only
        // rendezvous, it does not publish prior shared-memory stores to peer CTAs. Rank 0's
        // DSMEM reads below may see stale data.
        thread::sync_threads();
        {
            cluster::barrier_cluster_arrive_relaxed();
            cluster::barrier_cluster_wait();
        }

        // Rank 0 combines the peer CTA's tile through distributed shared memory.
        if rank == 0 {
            let peer_value = *cluster::map_shared_rank(&raw const SMEM_BUF[tid], 1);
            let local_value = SMEM_BUF[tid];
            if let Some(slot) = out.get_mut(idx) {
                *slot = local_value + peer_value;
            }
        }

        // Complete the remote reads before any CTA may exit.
        {
            cluster::barrier_cluster_arrive();
            cluster::barrier_cluster_wait();
        }
    }
}
