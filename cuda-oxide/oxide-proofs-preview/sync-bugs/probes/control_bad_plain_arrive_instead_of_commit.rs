/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-refills-mma-operands-without-commit-wait`, CONTROL (still buggy): `EMPTY` is completed by a plain `mbarrier_arrive` instead of `tcgen05.commit`.
//!
//! 128 threads (4 warps). Warp 0 runs the K loop: one elected thread TMA-loads the
//! single-buffered A and B operands of K tile k, the warp waits for them, the elected thread
//! issues `tcgen05.mma` reading both tiles through their shared-memory descriptors, commits
//! the MMA to `EMPTY` (`tcgen05.commit`) and the warp waits on `EMPTY` before the next K
//! tile's TMA loads overwrite the operands. After the loop the elected thread commits to
//! `ACC`, every warp waits on it, drains its 32 TMEM lanes, and warp 0 frees the TMEM.

use cuda_device::{
    DisjointSlice, LinearTiles, LocalIndex32, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05AccumulatorType, Tcgen05ElementType, Tcgen05InstructionDescriptor, Tcgen05MmaShape,
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit_shared_cluster,
        tcgen05_dealloc, tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait, tcgen05_mma_f16,
    },
    thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// Rows of the MMA tile (one TMEM lane per thread).
const TILE_M: usize = 128;
/// Columns of the MMA tile.
const TILE_N: usize = 128;
/// Reduction width of one MMA step (`f16` elements).
const TILE_K: usize = 16;
/// Bytes of one single-buffered operand tile.
const OPERAND_TILE_BYTES: usize = TILE_M * TILE_K * 2;
/// TMEM columns of the accumulator.
const TMEM_COLS: u32 = 128;
/// K tiles streamed through the single-buffered operands.
const NUM_K_TILES: u32 = 4;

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
    pub fn mma_k_loop(
        #[grid_constant] a_tmap: &TmaDescriptor,
        #[grid_constant] b_tmap: &TmaDescriptor,
        mut out: DisjointSlice<f32, LinearTiles<TILE_N>>,
    ) {
        static mut SMEM_A: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut SMEM_B: SharedArray<u8, OPERAND_TILE_BYTES, 128> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        /// Completion of the A tile's TMA load.
        static mut FULL_A: Barrier = Barrier::UNINIT;
        /// Completion of the B tile's TMA load.
        static mut FULL_B: Barrier = Barrier::UNINIT;
        /// Completion of the K tile's MMA (its shared-memory reads of A and B).
        static mut EMPTY: Barrier = Barrier::UNINIT;
        /// Completion of the whole accumulation.
        static mut ACC: Barrier = Barrier::UNINIT;

        let idx32 = thread::index_1d_u32(lc);
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            mbarrier_init(&raw mut FULL_A, 1);
            mbarrier_init(&raw mut FULL_B, 1);
            mbarrier_init(&raw mut EMPTY, 1);
            mbarrier_init(&raw mut ACC, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        if warp_id == 0 {
            let mut full_parity: u32 = 0;
            let mut empty_parity: u32 = 0;
            let mut k: u32 = 0;
            while k < NUM_K_TILES {
                // TMA load of the K tile into the single-buffered A/B operands.
                if lane_id == 0 {
                    let _ =
                        mbarrier_arrive_expect_tx(&raw const FULL_A, 1, OPERAND_TILE_BYTES as u32);
                    cp_async_bulk_tensor_2d_g2s_cta(
                        &raw mut SMEM_A as *mut u8,
                        a_tmap,
                        (k * 16) as i32,
                        0,
                        &raw mut FULL_A,
                    );
                    let _ =
                        mbarrier_arrive_expect_tx(&raw const FULL_B, 1, OPERAND_TILE_BYTES as u32);
                    cp_async_bulk_tensor_2d_g2s_cta(
                        &raw mut SMEM_B as *mut u8,
                        b_tmap,
                        (k * 16) as i32,
                        0,
                        &raw mut FULL_B,
                    );
                }

                while !mbarrier_try_wait_parity(&raw const FULL_A, full_parity) {}
                while !mbarrier_try_wait_parity(&raw const FULL_B, full_parity) {}
                full_parity ^= 1;

                // MMA reads A and B through the async proxy (shared-memory descriptors).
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
                    tcgen05_mma_f16(tmem_addr, a_desc, b_desc, MMA_IDESC, k > 0);

                    // STILL BUGGY: the elected thread arrives on `EMPTY` itself instead of
                    // committing the MMA to it. `EMPTY` completes at once and says nothing
                    // about the MMA's shared-memory reads of A and B.
                    let _ = mbarrier_arrive(&raw const EMPTY);
                }
                // The warp waits on `EMPTY`, which the plain arrive above already completed.
                while !mbarrier_try_wait_parity(&raw const EMPTY, empty_parity) {}
                empty_parity ^= 1;

                k += 1;
            }

            if lane_id == 0 {
                tcgen05_commit_shared_cluster(&raw mut ACC as *mut u64);
            }
        }

        thread::sync_threads();
        while !mbarrier_try_wait_parity(&raw const ACC, 0) {}

        // Epilogue: every warp drains its 32 TMEM lanes and stores them.
        let tmem_row_base = tmem_addr + ((warp_id * 32) << 16);
        let mut out_row = out.tile_thread32(idx32);
        let mut col = 0usize;
        while col < TILE_N {
            let bits = tcgen05_ld_32x32b_x1_raw(tmem_row_base + col as u32);
            tcgen05_load_wait();
            if let Some(ref mut row_view) = out_row
                && let Some(local_col) = LocalIndex32::<TILE_N>::new(col as u32)
            {
                row_view.at(local_col).write(f32::from_bits(bits));
            }
            col += 1;
        }

        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
