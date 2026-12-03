/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `cta-pair-barrier-counts-whole-cluster`, BAD variant.
//!
//! Cluster of 4 CTAs = two CTA pairs (ranks {0,1} and {2,3}), 128 threads per CTA. The even
//! rank of a pair is its leader and owns the `EMPTY` barrier. Per fill: thread 0 of every CTA
//! posts the stage bytes on its own count-1 `FULL` barrier, the leader's warp 0 / lane 0 waits
//! (cluster scope) for `EMPTY` and multicasts one TMA tile into both CTAs of the pair, all 128
//! threads wait for `FULL`, read the stage, fence, and arrive (cluster scope) on the pair
//! leader's `EMPTY`. BUG: `EMPTY` is initialized for the threads of the whole cluster, 4 x 128 = 512,
//! although only the pair's 2 x 128 threads arrive on it per phase.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive_cluster, mbarrier_arrive_expect_tx, mbarrier_init,
        mbarrier_try_wait_parity, mbarrier_try_wait_parity_cluster,
    },
    cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_multicast},
    verify, warp,
};

/// Threads per CTA: the consumer agent.
const BLOCK_THREADS: u32 = 128;
/// CTAs of one pair.
const PAIR_CTAS: u32 = 2;
/// CTAs of the cluster (two pairs).
const CLUSTER_CTAS: u32 = 4;
/// 64 x 64 f32 stage.
const STAGE_ELEMS: usize = 4096;
/// Bytes of one stage.
const STAGE_BYTES: u32 = (STAGE_ELEMS * 4) as u32;
/// BUG: every cluster-scope barrier gets threadsPerCta x ctaCount arrivals, also the pair
/// leader's, on which only the pair's 2 x 128 threads arrive.
const EMPTY_COUNT: u32 = BLOCK_THREADS * CLUSTER_CTAS;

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
    #[verify(no_oob_idx(STAGE), no_data_race(STAGE), uniform_barriers)]
    pub fn pair_pipeline(#[grid_constant] tensor_map: &TmaDescriptor, mut out: DisjointSlice<f32>) {
        static mut STAGE: SharedArray<f32, STAGE_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;
        static mut EMPTY: Barrier = Barrier::UNINIT;

        let _ = lc;
        let _ = CLUSTER_CTAS;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;
        let my_rank = cluster::cluster_ctaidX();
        let leader_rank = (my_rank / 2) * 2; // the even rank of the pair owns the barriers
        let pair_mask = (3 + 9 * (leader_rank / 2)) as u16; // 0b0011 or 0b1100

        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            mbarrier_init(&raw mut EMPTY, EMPTY_COUNT); // meaningful on the pair leader
            fence_proxy_async_shared_cta();
        }
        cluster::cluster_sync();

        // ADAPTATION: the litmus source runs the fill in a loop of NUM_FILLS = 2 iterations.
        // The two iterations are written out here. With a loop on the CTA-uniform path the
        // verifier rejects the cluster barrier that follows the loop (see fixed_loop.rs and
        // the probe_* files). The producer's wait on EMPTY is unconditional. In the first fill
        // it names parity 1, which is complete on a fresh barrier (the source skips the wait).
        let mut acc: f32 = 0.0;
        // ---- Fill 0 (FULL phase parity 0, EMPTY phase parity 1) ----
        // Every destination CTA posts its own transaction bytes on its count-1 full barrier.
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const FULL, 1, STAGE_BYTES);
        }
        // Producer: the pair leader's elected thread refills both CTAs of the pair once the
        // pair's consumers have released the stage.
        if my_rank == leader_rank {
            if warp_id == 0 {
                if lane_id == 0 {
                    while !mbarrier_try_wait_parity_cluster(&raw const EMPTY, 1) {}
                    cp_async_bulk_tensor_2d_g2s_multicast(
                        &raw mut STAGE as *mut u8,
                        tensor_map,
                        0,
                        0,
                        &raw mut FULL,
                        pair_mask,
                    );
                }
            }
        }
        while !mbarrier_try_wait_parity_cluster(&raw const FULL, 0) {}
        // Consumer agent: all 128 threads read the stage ...
        acc += STAGE[tid];
        // ... fence their generic reads and release the stage to the pair leader:
        // 2 x 128 arrivals per phase, cluster scope.
        fence_proxy_async_shared_cta();
        let leader_empty_addr_0 = cvta_generic_to_shared_offset(
            cluster::map_shared_rank(&raw const EMPTY, leader_rank).cast::<u8>(),
        );
        mbarrier_arrive_cluster(leader_empty_addr_0);

        // ---- Fill 1 (FULL phase parity 1, EMPTY phase parity 0) ----
        // Every destination CTA posts its own transaction bytes on its count-1 full barrier.
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const FULL, 1, STAGE_BYTES);
        }
        // Producer: the pair leader's elected thread refills both CTAs of the pair once the
        // pair's consumers have released the stage.
        if my_rank == leader_rank {
            if warp_id == 0 {
                if lane_id == 0 {
                    while !mbarrier_try_wait_parity_cluster(&raw const EMPTY, 0) {}
                    cp_async_bulk_tensor_2d_g2s_multicast(
                        &raw mut STAGE as *mut u8,
                        tensor_map,
                        0,
                        0,
                        &raw mut FULL,
                        pair_mask,
                    );
                }
            }
        }
        while !mbarrier_try_wait_parity_cluster(&raw const FULL, 1) {}
        // Consumer agent: all 128 threads read the stage ...
        acc += STAGE[tid];
        // ... fence their generic reads and release the stage to the pair leader:
        // 2 x 128 arrivals per phase, cluster scope.
        fence_proxy_async_shared_cta();
        let leader_empty_addr_1 = cvta_generic_to_shared_offset(
            cluster::map_shared_rank(&raw const EMPTY, leader_rank).cast::<u8>(),
        );
        mbarrier_arrive_cluster(leader_empty_addr_1);

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = acc;
        }

        // Keep every CTA alive until the peers' remote arrivals and reads are done.
        cluster::cluster_sync();
    }
}
