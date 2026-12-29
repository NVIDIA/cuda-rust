/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `multicast-smem-consumed-without-local-wait`, BAD variant.
//!
//! Cluster of 2 CTAs. Thread 0 of every destination CTA initializes its local mbarrier and
//! posts the transaction bytes. The initializations are published with a cluster barrier.
//! Thread 0 of CTA 0 issues one multicast TMA copy into the same buffer of both CTAs, which
//! delivers its completion to the same barrier in every destination CTA. BUG: only thread 0 of the
//! issuing CTA waits on its barrier. CTA 1 reads its copy after a cluster barrier only.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta,
        mbarrier_arrive_expect_tx, mbarrier_init, mbarrier_try_wait_parity_cluster,
    },
    cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_multicast},
    verify,
};

/// 32 x 8 f32 tile.
const TILE_ELEMS: usize = 256;
/// Bytes of one tile.
const TILE_BYTES: u32 = (TILE_ELEMS * 4) as u32;
/// Both CTAs of the cluster receive the copy.
const MCAST_MASK: u16 = 0b11;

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
    #[verify(no_oob_idx(SA), no_data_race(SA), uniform_barriers)]
    pub fn multicast_g2s(#[grid_constant] tensor_map: &TmaDescriptor, mut out: DisjointSlice<f32>) {
        static mut SA: SharedArray<f32, TILE_ELEMS, 128> = SharedArray::UNINIT;
        static mut MBAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let my_rank = cluster::cluster_ctaidX();

        // Every destination CTA initializes its local mbarrier and posts its transaction bytes.
        if tid == 0 {
            mbarrier_init(&raw mut MBAR, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();
        if tid == 0 {
            let _ = mbarrier_arrive_expect_tx(&raw const MBAR, 1, TILE_BYTES);
        }

        // Publish every CTA's initialization cluster-wide before CTA 0 can issue the transaction.
        cluster::cluster_sync();

        if my_rank == 0 {
            if tid == 0 {
                cp_async_bulk_tensor_2d_g2s_multicast(
                    &raw mut SA as *mut u8,
                    tensor_map,
                    0,
                    0,
                    &raw mut MBAR,
                    MCAST_MASK,
                );
                // BUG: only the issuing CTA waits for completion. The destination CTA consumes
                // SA after a cluster barrier that does not establish completion of the
                // asynchronous copy.
                while !mbarrier_try_wait_parity_cluster(&raw const MBAR, 0) {}
            }
        }
        cluster::cluster_sync();

        // The last CTA of the cluster consumes its copy.
        if my_rank == 1 {
            if tid == 0 {
                let val = SA[tid] + SA[TILE_ELEMS - 1];
                if let Some(out_elem) = out.get_mut(idx) {
                    *out_elem = val;
                }
            }
        }

        // Keep every CTA alive until the peer accesses to its shared memory are complete.
        cluster::cluster_sync();
    }
}
