/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `multicast-commit-mask-names-absent-peer-cta`, BAD variant.
//!
//! Cluster of 4 CTAs along M, 1-SM MMA (cta_group::1), 128 threads per CTA. Thread 0 of every
//! CTA initializes `MBAR` for one arrival per CTA of the cluster. Warp 0 allocates TMEM. One
//! elected thread of warp 0 issues a `tcgen05.mma` and the producer commit
//! `tcgen05.commit ... multicast::cluster` with the arrival mask of the pipeline library. All
//! threads wait on `MBAR`, load their accumulator row, and the kernel tears down.
//! BUG: the v-peer terms enter the mask although the cluster layout has v-extent 1, so the
//! mask is 0b11111 and the commit arrives on the mbarrier of a CTA rank outside the cluster.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_mbarrier_init_release_cluster, fence_proxy_async_shared_cta, mbarrier_init,
        mbarrier_try_wait_parity_cluster,
    },
    cluster, cluster_launch, cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05AccumulatorType, Tcgen05ElementType, Tcgen05InstructionDescriptor, Tcgen05MmaShape,
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit_multicast,
        tcgen05_dealloc, tcgen05_fence_after_thread_sync, tcgen05_fence_before_thread_sync,
        tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait, tcgen05_mma_f16,
        tcgen05_relinquish_alloc_permit,
    },
    thread, verify, warp,
};

/// CTAs of the cluster, all along M: cta_layout_vmnk = (1,4,1,1):(1,1,4,4).
const CLUSTER_M: u32 = 4;
/// v-extent of the cluster layout: 1 for a 1-SM MMA, 2 for a 2-CTA MMA.
const V_EXTENT: u32 = 1;
const MMA_M: usize = 128;
const MMA_N: usize = 64;
const MMA_K: usize = 16;
/// Operand tiles as arrays of 8-byte words (four f16 each): A is 128 x 16 f16, B is 64 x 16 f16.
const A_WORDS: usize = MMA_M * MMA_K * 2 / 8;
const B_WORDS: usize = MMA_N * MMA_K * 2 / 8;
/// Four f16 2.0: every element of A is 2.0.
const A_WORD: u64 = 0x4000_4000_4000_4000;
/// Four f16 3.0: every element of B is 3.0.
const B_WORD: u64 = 0x4200_4200_4200_4200;
const TMEM_COLS: u32 = 64;

const MMA_IDESC: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape::M128_N64)
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Image of the CTA's own coordinate under mcast_mode_mn = (1, 1): every CTA of the cluster.
const OWN_MASK: u16 = (1 << CLUSTER_M) - 1;
/// Image of the "v-peer" coordinate (v ^ 1): mode v has stride 1, so with v-extent 1 it is the
/// own image shifted by one rank.
const PEER_MASK: u16 = OWN_MASK << 1;
/// BUG: the v-peer terms are added unconditionally. With v-extent 1 the mask is 0b11111 in a
/// four-CTA cluster: bit 4 names a CTA rank that does not exist.
const ARRIVAL_MASK: u16 = OWN_MASK | PEER_MASK;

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
    #[verify(
        no_oob_idx(SMEM_A, SMEM_B, TMEM_ADDR),
        no_data_race(SMEM_A, SMEM_B, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn umma_multicast_commit(mut out: DisjointSlice<f32>) {
        static mut SMEM_A: SharedArray<u64, A_WORDS, 128> = SharedArray::UNINIT;
        static mut SMEM_B: SharedArray<u64, B_WORDS, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut MBAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        // Every CTA's commit reaches every CTA of the cluster, so each barrier receives one
        // arrival per CTA.
        if tid == 0 {
            mbarrier_init(&raw mut MBAR, CLUSTER_M);
            fence_proxy_async_shared_cta();
        }
        // RUNNABILITY (not in the litmus source, where the MMA reads uninitialized shared
        // memory): the 128 threads fill the operand tiles with constants, A = 2.0 and B = 3.0,
        // and fence their stores for the async proxy that the MMA reads through.
        SMEM_A[tid * 4] = A_WORD;
        SMEM_A[tid * 4 + 1] = A_WORD;
        SMEM_A[tid * 4 + 2] = A_WORD;
        SMEM_A[tid * 4 + 3] = A_WORD;
        SMEM_B[tid * 2] = B_WORD;
        SMEM_B[tid * 2 + 1] = B_WORD;
        fence_proxy_async_shared_cta();
        cluster::cluster_sync();

        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        // Verifier discipline: stores by many threads need a barrier and then a proxy fence.
        fence_proxy_async_shared_cta();
        let tmem_addr = TMEM_ADDR[0];

        if warp_id == 0 {
            if lane_id == 0 {
                let smem_a_off = cvta_generic_to_shared_offset(&raw const SMEM_A as *const u8);
                let smem_b_off = cvta_generic_to_shared_offset(&raw const SMEM_B as *const u8);
                let a_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_a_off,
                    MMA_M,
                    MMA_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                let b_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_b_off,
                    MMA_N,
                    MMA_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                tcgen05_mma_f16(tmem_addr, a_desc, b_desc, MMA_IDESC, false);
                // The pipeline's producer_commit: one arrival on the barrier of every CTA in
                // the mask.
                tcgen05_commit_multicast(&raw mut MBAR as *mut u64, ARRIVAL_MASK);
            }
        }

        while !mbarrier_try_wait_parity_cluster(&raw const MBAR, 0) {}
        tcgen05_fence_after_thread_sync();
        let tmem_row = tmem_addr + ((warp_id * 32) << 16);
        let bits = tcgen05_ld_32x32b_x1_raw(tmem_row);
        tcgen05_load_wait();
        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = f32::from_bits(bits);
        }

        tcgen05_fence_before_thread_sync();
        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
        // Keep every CTA alive until the peers' arrivals on its barrier are done.
        cluster::cluster_sync();
    }
}
