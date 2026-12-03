/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `dsmem-ring-signals-wrong-peer`, BAD variant (faithful port).
//!
//! Ring of 4 CTAs. Each CTA publishes its rank in shared memory behind a CTA barrier, then
//! arrives on the mbarrier of the CTA it reads from (the successor, BUG), waits on its
//! own mbarrier and reads the successor's slot through DSMEM. A cluster arrive + wait before
//! exit keeps the owner CTAs alive.

use cuda_device::{
    DisjointSlice,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, mbarrier_arrive_cluster, mbarrier_init,
        mbarrier_try_wait_parity,
    },
    cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    shared::{SharedArray, cvta_generic_to_shared_offset},
    thread, verify,
};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[cluster_launch(4, 1, 1)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
    )]
    #[verify(no_oob_idx(SMEM_DATA), no_data_race(SMEM_DATA), uniform_barriers)]
    pub fn dsmem_ring(mut out: DisjointSlice<u32>) {
        static mut SMEM_DATA: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut MBAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let my_rank = cluster::cluster_ctaidX();
        let peer_rank = (my_rank + 1) % 4; // the CTA whose data we read
        let reader_rank = (my_rank + 3) % 4; // the CTA that reads ours

        // count 1: one arrive tells this CTA that the data it is about to read is ready.
        if tid == 0 {
            mbarrier_init(&raw mut MBAR, 1);
        }
        cluster::cluster_sync();

        // Each CTA writes its own rank to local shared memory.
        if tid == 0 {
            SMEM_DATA[0] = my_rank;
        }
        thread::sync_threads();

        // BUG: the signal goes to the successor, the CTA we read from, instead of the
        // predecessor, the CTA that reads our data.
        if tid == 0 {
            let reader_bar_addr = cvta_generic_to_shared_offset(
                cluster::map_shared_rank(&raw const MBAR, peer_rank).cast::<u8>(),
            );
            mbarrier_arrive_cluster(reader_bar_addr);
        }

        // Wait until the CTA we read from signalled us, then read its value via DSMEM.
        while !mbarrier_try_wait_parity(&raw const MBAR, 0) {}
        if tid == 0 {
            let peer_val = *cluster::map_shared_rank(&raw const SMEM_DATA[0], peer_rank);
            if let Some(slot) = out.get_mut(idx) {
                *slot = peer_val;
            }
        }

        // The owner CTA must stay alive until peer accesses to its shared memory finish.
        cluster::cluster_sync();
    }
}
