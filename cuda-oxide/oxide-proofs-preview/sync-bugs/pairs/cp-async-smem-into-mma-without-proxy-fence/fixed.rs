/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `cp-async-smem-into-mma-without-proxy-fence`, FIXED variant.
//!
//! Protocol (160 threads: warps 0-3 copy A with plain cp.async and later drain the accumulator,
//! warp 4 issues the tcgen05 MMA):
//!   copy warps: two 16-byte cp.async segments per thread into SMEM_A, commit_group, wait_group 0
//!   CTA barrier
//!   MMA warp, elected lane: tcgen05.mma reading SMEM_A through descriptors (as A and as B), commit
//!   copy warps: wait on ACC_BAR, tcgen05.ld, load wait
//!   CTA barrier, dealloc
//!   FIX: `fence.proxy.async.shared::cta` after the wait_group, before the CTA barrier.

use cuda_device::{
    DisjointSlice, SharedArray,
    async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group},
    barrier::{Barrier, fence_proxy_async_shared_cta, mbarrier_init, mbarrier_try_wait_parity},
    cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05AccumulatorType, Tcgen05ElementType, Tcgen05InstructionDescriptor, Tcgen05MmaShape,
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit_shared_cluster,
        tcgen05_dealloc, tcgen05_fence_after_thread_sync, tcgen05_ld_32x32b_x1_raw,
        tcgen05_load_wait, tcgen05_mma_f16, tcgen05_relinquish_alloc_permit,
    },
    thread, verify, warp,
};

const MMA_M: usize = 128;
const MMA_N: usize = 128;
const MMA_K: usize = 16; // f16: 32 bytes per row, 4096 bytes of A = 256 x 16-byte cp.async segments
const A_WORDS: usize = MMA_M * MMA_K * 2 / 4;
const NUM_COPY_WARPS: u32 = 4;
const MMA_WARP: u32 = 4;
const NUM_TMEM_COLS: u32 = 128;

const MMA_IDESC: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape::M128_N128)
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(160)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (160, 1, 1),
    )]
    #[verify(
        no_oob_idx(SMEM_A, TMEM_ADDR),
        no_data_race(SMEM_A, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn cp_async_into_mma(a: &[u32], mut out: DisjointSlice<f32>) {
        static mut SMEM_A: SharedArray<u32, A_WORDS, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut ACC_BAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            mbarrier_init(&raw mut ACC_BAR, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], NUM_TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        // Producer warps: plain cp.async (generic proxy) brings A into shared memory.
        if warp_id < NUM_COPY_WARPS {
            let mut copy_i = 0usize;
            while copy_i < 2 {
                // 16-byte segment 0..255
                let seg = ((warp_id as usize) * 2 + copy_i) * 32 + (lane_id as usize);
                {
                    cp_async_cg_16(&raw mut SMEM_A[seg * 4], &raw const a[seg * 4]);
                }
                copy_i += 1;
            }
            {
                cp_async_commit_group();
                cp_async_wait_group(0);
            }
            // FIX (!28289): publish the completed generic-proxy writes to the async proxy before
            // the CTA barrier hands them to the MMA.
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // MMA warp: the tensor core reads A via shared-memory descriptors, async proxy. The same
        // tile is the B operand (C = A * A^T): the pair never fills its B buffer, and an MMA on
        // memory nobody wrote cannot be checked on hardware.
        if warp_id == MMA_WARP {
            if lane_id == 0 {
                let smem_a_off = cvta_generic_to_shared_offset(&raw const SMEM_A as *const u8);
                let a_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_a_off,
                    MMA_M,
                    MMA_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                let b_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_a_off,
                    MMA_N,
                    MMA_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                tcgen05_mma_f16(tmem_addr, a_desc, b_desc, MMA_IDESC, false);
                tcgen05_commit_shared_cluster(&raw mut ACC_BAR as *mut u64);
            }
        }

        // Epilogue: the four producer warps drain the accumulator.
        if warp_id < NUM_COPY_WARPS {
            while !mbarrier_try_wait_parity(&raw const ACC_BAR, 0) {}
            tcgen05_fence_after_thread_sync();
            let bits = tcgen05_ld_32x32b_x1_raw(tmem_addr + ((warp_id * 32) << 16));
            tcgen05_load_wait();
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = f32::from_bits(bits);
            }
        }

        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, NUM_TMEM_COLS);
        }
    }
}
