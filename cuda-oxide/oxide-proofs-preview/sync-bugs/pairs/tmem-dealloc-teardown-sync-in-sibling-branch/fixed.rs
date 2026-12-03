/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-dealloc-teardown-sync-in-sibling-branch (FIXED variant).
//!
//! Roles as in the litmus kernel: warps 0-3 are the epilogue warps that load the
//! accumulator from TMEM, warp 4 is the MMA warp that commits the accumulator to
//! ACC_FULL, warp 0 is also the TMEM allocator warp. 160 threads, one CTA.
//!
//! The Task Scheduling tutorial teardown shape, which is sound: the epilogue warps
//! rendezvous on a named barrier inside their own branch (128 threads), and the
//! allocator warp, one of them, deallocates in a sibling branch at kernel level.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, barrier_cta_sync, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05AccumulatorType, Tcgen05ElementType, Tcgen05InstructionDescriptor, Tcgen05MmaShape,
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit, tcgen05_dealloc,
        tcgen05_fence_after_thread_sync, tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait,
        tcgen05_mma_f16, tcgen05_relinquish_alloc_permit,
    },
    thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

const TILE_M: usize = 128;
const TILE_N: usize = 128;
const TILE_K: usize = 16;
const OPERAND_TILE_BYTES: usize = TILE_M * TILE_K * 2;
const TMEM_COLS: u32 = 512;
const MMA_WARP: u32 = 4;
const NUM_EPILOGUE_WARPS: u32 = 4;
const TMEM_ALLOCATOR_WARP: u32 = 0;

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
        no_oob_idx(SMEM_A, SMEM_B, TMEM_ADDR),
        no_data_race(SMEM_A, SMEM_B, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn tmem_dealloc_teardown(
        #[grid_constant] a_tmap: &TmaDescriptor,
        #[grid_constant] b_tmap: &TmaDescriptor,
        mut out: DisjointSlice<u32>,
    ) {
        static mut SMEM_A: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut SMEM_B: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut TMA_A_BAR: Barrier = Barrier::UNINIT;
        static mut TMA_B_BAR: Barrier = Barrier::UNINIT;
        static mut ACC_FULL: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let lane_id = warp::lane_id();
        let cta = thread::blockIdx_x();

        // One arrival completes the accumulator barrier: the MMA warp's tcgen05.commit.
        if tid == 0 {
            mbarrier_init(&raw mut TMA_A_BAR, 1);
            mbarrier_init(&raw mut TMA_B_BAR, 1);
            mbarrier_init(&raw mut ACC_FULL, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // TMEM allocation by the allocator warp, permit relinquished right after.
        if warp_id == TMEM_ALLOCATOR_WARP {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        // MMA warp: one thread issues the MMA and commits the accumulator to ACC_FULL.
        if warp_id == MMA_WARP {
            if lane_id == 0 {
                // Operands: this CTA's A tile and the B tile, loaded by TMA and awaited
                // by the issuing thread before the MMA.
                let _ =
                    mbarrier_arrive_expect_tx(&raw const TMA_A_BAR, 1, OPERAND_TILE_BYTES as u32);
                cp_async_bulk_tensor_2d_g2s_cta(
                    &raw mut SMEM_A as *mut u8,
                    a_tmap,
                    0,
                    (cta * 128) as i32,
                    &raw mut TMA_A_BAR,
                );
                let _ =
                    mbarrier_arrive_expect_tx(&raw const TMA_B_BAR, 1, OPERAND_TILE_BYTES as u32);
                cp_async_bulk_tensor_2d_g2s_cta(
                    &raw mut SMEM_B as *mut u8,
                    b_tmap,
                    0,
                    0,
                    &raw mut TMA_B_BAR,
                );
                while !mbarrier_try_wait_parity(&raw const TMA_A_BAR, 0) {}
                while !mbarrier_try_wait_parity(&raw const TMA_B_BAR, 0) {}
                tcgen05_fence_after_thread_sync();
                let smem_a_off = cvta_generic_to_shared_offset(&raw const SMEM_A as *const u8);
                let smem_b_off = cvta_generic_to_shared_offset(&raw const SMEM_B as *const u8);
                let a_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_a_off,
                    TILE_M,
                    TILE_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                let b_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_b_off,
                    TILE_N,
                    TILE_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                tcgen05_mma_f16(tmem_addr, a_desc, b_desc, MMA_IDESC, false);
                tcgen05_commit(&raw mut ACC_FULL as *mut u64);
            }
        }

        // Epilogue warps: wait for the accumulator, load it to registers, store it out.
        if warp_id < NUM_EPILOGUE_WARPS {
            while !mbarrier_try_wait_parity(&raw const ACC_FULL, 0) {}
            tcgen05_fence_after_thread_sync();
            let bits = tcgen05_ld_32x32b_x1_raw(tmem_addr + ((warp_id * 32) << 16));
            tcgen05_load_wait();
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = bits;
            }
            // All epilogue warps rendezvous on a named barrier, so every outstanding TMEM
            // load has completed before the allocator warp (one of them) deallocates.
            {
                barrier_cta_sync(3, 128)
            };
        }

        // The dealloc sits in a sibling branch at kernel level.
        if warp_id == TMEM_ALLOCATOR_WARP {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
