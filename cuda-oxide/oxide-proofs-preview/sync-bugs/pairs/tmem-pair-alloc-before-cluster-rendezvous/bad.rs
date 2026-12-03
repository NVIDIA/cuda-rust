/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-pair-alloc-before-cluster-rendezvous (BAD variant).
//!
//! A 2-CTA cluster, 128 threads per CTA. Thread 0 initializes the program's mbarrier.
//! Warp 0 of each CTA allocates the pair's tensor memory with the cta_group::2 form
//! and relinquishes the permit. A second cluster barrier precedes the collective
//! dealloc.
//!
//! BUG: the cta_group::2 allocation is issued before the cluster barrier that
//! follows the mbarrier initialization.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{Barrier, fence_proxy_async_shared_cta, mbarrier_init},
    cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    tcgen05::{tcgen05_alloc_cg2, tcgen05_dealloc_cg2, tcgen05_relinquish_alloc_permit_cg2},
    thread, verify, warp,
};

const TMEM_COLS: u32 = 32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[cluster_launch(2, 1, 1)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
    )]
    #[verify(
        no_oob_idx(TMEM_ADDR),
        no_data_race(TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn tmem_pair_alloc(mut out: DisjointSlice<u32>) {
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();

        // The program's mbarrier initialization (one pipeline barrier stands in for all).
        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            fence_proxy_async_shared_cta();
        }

        // BUG: the pair's TMEM is allocated here, before the cluster barrier below proves
        // that the peer CTA is running.
        if warp_id == 0 {
            tcgen05_alloc_cg2(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit_cg2();
        }

        // The cluster barrier that publishes the mbarrier init (the program's rendezvous).
        cluster::cluster_sync();

        // Both CTAs finished with the pair's TMEM before either frees it, and both stay
        // alive for the collective dealloc.
        cluster::cluster_sync();
        let tmem_addr = TMEM_ADDR[0];
        if warp_id == 0 {
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = tmem_addr;
            }
        }
        if warp_id == 0 {
            tcgen05_dealloc_cg2(tmem_addr, TMEM_COLS);
        }
        cluster::cluster_sync();
    }
}
