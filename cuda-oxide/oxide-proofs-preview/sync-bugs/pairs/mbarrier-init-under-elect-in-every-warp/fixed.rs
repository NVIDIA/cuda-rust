/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `mbarrier-init-under-elect-in-every-warp`, FIXED variant.
//!
//! Warp-specialized single-stage GEMM pipeline, 8 warps (256 threads): warp 0 is the TMA
//! producer, warp 1 the MMA consumer, warps 4-7 the epilogue. Three count-1 mbarriers: `FULL`
//! (TMA completion), `EMPTY` (stage free, pre-signalled once so the producer's first K tile can
//! proceed, then released by `tcgen05.commit`), `MMA` (accumulation done).
//! FIX: the init block (three `mbarrier.init`, one pre-signal arrive on `EMPTY`) runs under
//! `elect.sync` nested in a `warp_id == 0` guard.
//!
//! Simplified against the litmus source (none of it touches the init block): one operand
//! buffer and one TMA load per K tile instead of two, one `tcgen05.mma` per K tile instead of
//! four, one `tcgen05.ld` per epilogue thread, warps 2-3 idle instead of `exit`, no tensormap
//! prefetch, `relinquish_alloc_permit` right after the alloc.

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
const TILE_K: usize = 16;
const STAGE_BYTES: usize = TILE_M * TILE_K * 2;
const NUM_K_TILES: u32 = 4;
const TMEM_COLS: u32 = 128;
const TMA_WARP: u32 = 0;
const MMA_WARP: u32 = 1;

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
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(SMEM_A, TMEM_ADDR),
        no_data_race(SMEM_A, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn gemm_single_stage(#[grid_constant] a_tmap: &TmaDescriptor, mut out: DisjointSlice<f32>) {
        static mut SMEM_A: SharedArray<u8, STAGE_BYTES, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut MBAR_FULL: Barrier = Barrier::UNINIT;
        static mut MBAR_EMPTY: Barrier = Barrier::UNINIT;
        static mut MBAR_MMA: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;
        let _ = lane_id;

        // Step 3: one thread initializes the barriers and pre-arms `EMPTY`.
        // FIX: the election sits under a single-warp guard, so exactly one thread of the CTA
        // initializes the barriers and pre-arrives once.
        if warp_id == 0 {
            if warp::is_elected_sync(u32::MAX) {
                mbarrier_init(&raw mut MBAR_FULL, 1);
                mbarrier_init(&raw mut MBAR_EMPTY, 1);
                mbarrier_init(&raw mut MBAR_MMA, 1);
                fence_proxy_async_shared_cta();
            }
        }
        thread::sync_threads();
        if warp_id == 0 {
            if warp::is_elected_sync(u32::MAX) {
                let _ = mbarrier_arrive(&raw const MBAR_EMPTY); // pre-signal: buffer starts free
            }
        }
        // Step 5: the MMA warp owns the TMEM accumulator.
        if warp_id == MMA_WARP {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        // Producer: one elected thread drives the whole warp's TMA traffic.
        if warp_id == TMA_WARP {
            warp::sync_mask(u32::MAX);
            if warp::is_elected_sync(u32::MAX) {
                let mut kt: u32 = 0;
                let mut empty_parity: u32 = 0;
                while kt < NUM_K_TILES {
                    // `EMPTY` is pre-signalled and the consumer flips it once per K tile.
                    while !mbarrier_try_wait_parity(&raw const MBAR_EMPTY, empty_parity) {}
                    let _ = mbarrier_arrive_expect_tx(&raw const MBAR_FULL, 1, STAGE_BYTES as u32);
                    cp_async_bulk_tensor_2d_g2s_cta(
                        &raw mut SMEM_A as *mut u8,
                        a_tmap,
                        (kt * TILE_K as u32) as i32,
                        0,
                        &raw mut MBAR_FULL,
                    );
                    empty_parity ^= 1;
                    kt += 1;
                }
            }
        }

        // Consumer: one elected thread issues the MMAs for the whole warp.
        if warp_id == MMA_WARP {
            warp::sync_mask(u32::MAX);
            if warp::is_elected_sync(u32::MAX) {
                let smem_a_off = cvta_generic_to_shared_offset(&raw const SMEM_A as *const u8);
                let a_desc = Tcgen05SmemDescriptor::for_k_major(
                    smem_a_off,
                    TILE_M,
                    TILE_K,
                    2,
                    Tcgen05SwizzleMode::None,
                )
                .raw();
                let mut kt: u32 = 0;
                let mut full_parity: u32 = 0;
                while kt < NUM_K_TILES {
                    while !mbarrier_try_wait_parity(&raw const MBAR_FULL, full_parity) {}
                    tcgen05_fence_after_thread_sync();
                    tcgen05_mma_f16(tmem_addr, a_desc, a_desc, MMA_IDESC, kt != 0);
                    // Release the SMEM buffer back to the producer.
                    tcgen05_commit(&raw mut MBAR_EMPTY as *mut u64);
                    full_parity ^= 1;
                    kt += 1;
                }
                // Whole accumulation done: wake the epilogue.
                tcgen05_commit(&raw mut MBAR_MMA as *mut u64);
            }
        }

        // Epilogue: wait for the MMA, then copy the accumulator out.
        if warp_id >= 4 {
            while !mbarrier_try_wait_parity(&raw const MBAR_MMA, 0) {}
            tcgen05_fence_after_thread_sync();
            let tmem_row = tmem_addr + (((warp_id - 4) * 32) << 16);
            let bits = tcgen05_ld_32x32b_x1_raw(tmem_row);
            tcgen05_load_wait();
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = f32::from_bits(bits);
            }
            tcgen05_fence_before_thread_sync();
        }

        // Step 7: sync, then the MMA warp releases the TMEM it allocated.
        thread::sync_threads();
        if warp_id == MMA_WARP {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
