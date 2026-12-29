/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-load-partly-consumed-by-store-before-release (BAD variant).
//!
//! Roles as in the litmus kernel: warps 0-3 are the epilogue warps, warp 4 is the MMA
//! warp, warp 0 is also the TMEM allocator. 160 threads, one CTA.
//! ACC_FULL: one arrival, the MMA warp's tcgen05.commit.
//! ACC_EMPTY: one arrival per epilogue warp releases the accumulator stage back to
//! the MMA warp, which waits for it before the next MMA overwrites the stage.
//!
//! The epilogue warps read a two-column record with two tcgen05.ld and release the
//! stage without tcgen05.wait::ld, as in the litmus (both variants).
//!
//! BUG: only the first loaded value feeds the tcgen05.st that is waited for before
//! the release. The second value is consumed after the release, with nothing that
//! orders its load before the arrive.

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
        tcgen05_fence_after_thread_sync, tcgen05_ld_32x32b_x1_raw, tcgen05_mma_f16,
        tcgen05_relinquish_alloc_permit, tcgen05_st_32x32b_x1_raw, tcgen05_store_wait,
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
const RECORD_COL: u32 = 0;
const SCRATCH_COL: u32 = 64;
/// For the host driver only: this variant stores the combined value (true) or the second load (false).
const OUT_IS_COMBINED: bool = false;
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
    pub fn tmem_load_partly_consumed(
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
        static mut ACC_EMPTY: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let lane_id = warp::lane_id();
        let cta = thread::blockIdx_x();

        // full: one arrival (the MMA warp's tcgen05.commit).
        // empty: one arrival per epilogue warp releases the accumulator stage.
        if tid == 0 {
            mbarrier_init(&raw mut TMA_A_BAR, 1);
            mbarrier_init(&raw mut TMA_B_BAR, 1);
            mbarrier_init(&raw mut ACC_FULL, 1);
            mbarrier_init(&raw mut ACC_EMPTY, NUM_EPILOGUE_WARPS);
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

        // MMA warp: publish the accumulator, then wait for its release.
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
            // Wait until the epilogue warps released the stage before the next MMA
            // overwrites it.
            while !mbarrier_try_wait_parity(&raw const ACC_EMPTY, 0) {}
            tcgen05_fence_after_thread_sync();
            // The next MMA of the mainloop, which the release permits. It accumulates onto
            // the stage (the stage then holds 2 * C), commits to ACC_FULL again, and the
            // warp waits for that completion (phase 1) before the teardown.
            if lane_id == 0 {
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
                tcgen05_mma_f16(tmem_addr, a_desc, b_desc, MMA_IDESC, true);
                tcgen05_commit(&raw mut ACC_FULL as *mut u64);
            }
            while !mbarrier_try_wait_parity(&raw const ACC_FULL, 1) {}
        }

        // Epilogue warps: wait for the accumulator, load it, release the stage back to
        // the MMA warp, then store the registers out.
        if warp_id < NUM_EPILOGUE_WARPS {
            while !mbarrier_try_wait_parity(&raw const ACC_FULL, 0) {}
            tcgen05_fence_after_thread_sync();
            let row = tmem_addr + ((warp_id * 32) << 16);
            let a = tcgen05_ld_32x32b_x1_raw(row + RECORD_COL);
            let b = tcgen05_ld_32x32b_x1_raw(row + RECORD_COL + 1);
            // The first load is consumed in full by a dependent store that is waited for.
            {
                tcgen05_st_32x32b_x1_raw(row + SCRATCH_COL, a.wrapping_add(1))
            };
            tcgen05_store_wait();
            // BUG: the second load has no consumer and no tcgen05.wait::ld before the
            // stage is released.
            if lane_id == 0 {
                let _ = mbarrier_arrive(&raw const ACC_EMPTY);
            }
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = b;
            }
        }

        // Teardown rendezvous (see tmem-dealloc-without-teardown-sync).
        thread::sync_threads();

        if warp_id == TMEM_ALLOCATOR_WARP {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
