/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-release-arrive-before-alloc-phase-observed (BAD variant).
//!
//! Roles as in the litmus kernel: warp 0 is the MMA warp and the TMEM allocator,
//! warps 1-4 are the epilogue warps. 160 threads, one CTA.
//! BAR_TMEM_ALLOC has count 160 (32 MMA-warp threads + 128 epilogue threads per phase).
//! Phase 0 publishes the TMEM pointer, phase 1 means "done with TMEM".
//! BAR_MMA_EPILOG has count 1, completed by the MMA warp's tcgen05.commit.
//! The teardown is mbarrier-based, as in the litmus: the MMA warp waits for phase 1
//! of BAR_TMEM_ALLOC and then deallocates. There is no CTA-wide barrier before it.
//!
//! BUG: the MMA warp makes its release arrival without observing phase 0 complete,
//! so the arrival can count toward phase 0, the parity-1 wait returns at once and
//! TMEM is freed while the epilogue warps still load from it.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05AccumulatorType, Tcgen05ElementType, Tcgen05InstructionDescriptor, Tcgen05MmaShape,
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit, tcgen05_dealloc,
        tcgen05_fence_after_thread_sync, tcgen05_fence_before_thread_sync,
        tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait, tcgen05_mma_f16,
        tcgen05_relinquish_alloc_permit,
    },
    thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

const TILE_M: usize = 128;
const TILE_N: usize = 128;
const TILE_K: usize = 16;
const OPERAND_TILE_BYTES: usize = TILE_M * TILE_K * 2;
const TMEM_COLS: u32 = 128;
const MMA_WARP: u32 = 0;
const FIRST_EPILOGUE_WARP: u32 = 1;
const ALLOC_BAR_COUNT: u32 = 160;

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
    pub fn tmem_release_phase(
        #[grid_constant] a_tmap: &TmaDescriptor,
        #[grid_constant] b_tmap: &TmaDescriptor,
        mut out: DisjointSlice<u32>,
    ) {
        static mut SMEM_A: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut SMEM_B: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut TMA_A_BAR: Barrier = Barrier::UNINIT;
        static mut TMA_B_BAR: Barrier = Barrier::UNINIT;
        static mut BAR_TMEM_ALLOC: Barrier = Barrier::UNINIT;
        static mut BAR_MMA_EPILOG: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let lane_id = warp::lane_id();
        let cta = thread::blockIdx_x();

        if tid == 0 {
            mbarrier_init(&raw mut TMA_A_BAR, 1);
            mbarrier_init(&raw mut TMA_B_BAR, 1);
            mbarrier_init(&raw mut BAR_TMEM_ALLOC, ALLOC_BAR_COUNT);
            mbarrier_init(&raw mut BAR_MMA_EPILOG, 1); // completed by the MMA warp's commit
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // MMA warp (and TMEM allocator): allocate, publish the pointer with a phase-0
        // arrival, run the mainloop, then release TMEM and deallocate it.
        if warp_id == MMA_WARP {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
            tcgen05_fence_before_thread_sync();
            let _ = mbarrier_arrive(&raw const BAR_TMEM_ALLOC); // arrival 1: pointer published
            tcgen05_fence_after_thread_sync();
            let tmem_addr = TMEM_ADDR[0];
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
                tcgen05_commit(&raw mut BAR_MMA_EPILOG as *mut u64);
            }

            // BUG: the release arrival is made without observing phase 0 complete. With
            // two or more epilogue warps still missing their phase-0 arrival it counts
            // toward phase 0 and the parity-1 wait below passes at once.
            let _ = mbarrier_arrive(&raw const BAR_TMEM_ALLOC); // arrival 2: meant for phase 1
            while !mbarrier_try_wait_parity(&raw const BAR_TMEM_ALLOC, 1) {}
            tcgen05_fence_after_thread_sync();
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }

        // Epilogue warps: arrive (phase 0), wait for the published pointer, load the
        // accumulator from TMEM, store it out, arrive again (phase 1: done with TMEM).
        if warp_id >= FIRST_EPILOGUE_WARP {
            let _ = mbarrier_arrive(&raw const BAR_TMEM_ALLOC);
            while !mbarrier_try_wait_parity(&raw const BAR_TMEM_ALLOC, 0) {}
            while !mbarrier_try_wait_parity(&raw const BAR_MMA_EPILOG, 0) {}
            tcgen05_fence_after_thread_sync();
            let tmem_addr = TMEM_ADDR[0];
            let bits = tcgen05_ld_32x32b_x1_raw(tmem_addr + (((warp_id % 4) * 32) << 16));
            tcgen05_load_wait();
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = bits;
            }
            tcgen05_fence_before_thread_sync();
            let _ = mbarrier_arrive(&raw const BAR_TMEM_ALLOC);
        }
    }
}
