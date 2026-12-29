/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tcgen05-cp-drained-after-wait-st-only (FIXED variant).
//!
//! Four warps, 128 threads, one CTA. Every thread seeds its row of a 128x4 tile in
//! shared memory. Warp 0 allocates a TMEM tile, one thread of warp 0 copies the SMEM
//! tile into it with tcgen05.cp (128x128b), warp 0 drains the tile with tcgen05.ld
//! (32x32b) into shared memory, and threads 0-31 store it out.
//!
//! FIX: the copy is committed to an mbarrier (tcgen05.commit), warp 0 waits on it and
//! issues tcgen05.fence::after_thread_sync before the drain.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{Barrier, fence_proxy_async_shared_cta, mbarrier_init, mbarrier_try_wait_parity},
    cuda_module, kernel, launch_bounds, launch_contract,
    shared::cvta_generic_to_shared_offset,
    tcgen05::{
        Tcgen05SmemDescriptor, Tcgen05SwizzleMode, tcgen05_alloc, tcgen05_commit,
        tcgen05_cp_128x128b, tcgen05_dealloc, tcgen05_fence_after_thread_sync,
        tcgen05_fence_before_thread_sync, tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait,
        tcgen05_relinquish_alloc_permit,
    },
    thread, verify, warp,
};

const S2T_ROWS: usize = 128;
const MAX_LAYOUT_REGS: usize = 4;
const TILE_ELEMS: usize = S2T_ROWS * MAX_LAYOUT_REGS;
const TILE_ROWS: usize = 32;
const TMEM_COLS: u32 = 32;
/// Seed value of element i of the shared-memory tile is SEED_BASE + i.
const SEED_BASE: u32 = 1000;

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
        no_oob_idx(SMEM_VALUES, SMEM_BUF, TMEM_ADDR),
        no_data_race(SMEM_VALUES, SMEM_BUF, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn tcgen05_cp_drain(mut out: DisjointSlice<u32>) {
        static mut SMEM_VALUES: SharedArray<u32, TILE_ELEMS, 16> = SharedArray::UNINIT;
        static mut SMEM_BUF: SharedArray<u32, TILE_ELEMS, 16> = SharedArray::UNINIT;
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        static mut COPY_DONE: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();
        let lane_id = warp::lane_id();

        // Seed the tile in shared memory (stands in for an MMA accumulator result).
        SMEM_VALUES[tid * MAX_LAYOUT_REGS] = SEED_BASE + (tid as u32) * 4;
        SMEM_VALUES[tid * MAX_LAYOUT_REGS + 1] = SEED_BASE + (tid as u32) * 4 + 1;
        SMEM_VALUES[tid * MAX_LAYOUT_REGS + 2] = SEED_BASE + (tid as u32) * 4 + 2;
        SMEM_VALUES[tid * MAX_LAYOUT_REGS + 3] = SEED_BASE + (tid as u32) * 4 + 3;

        // FIX, part 1: the completion barrier of the shared-to-TMEM copy.
        if tid == 0 {
            mbarrier_init(&raw mut COPY_DONE, 1);
        }
        thread::sync_threads();
        fence_proxy_async_shared_cta();

        // Allocate a TMEM tile and copy the SMEM seed tile into it.
        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        if warp_id == 0 {
            if lane_id == 0 {
                let smem_off = cvta_generic_to_shared_offset(&raw const SMEM_VALUES as *const u8);
                let s2t_desc =
                    Tcgen05SmemDescriptor::from_bytes(smem_off, 16, 128, Tcgen05SwizzleMode::None)
                        .raw();
                tcgen05_cp_128x128b(tmem_addr, s2t_desc);
                // FIX, part 2: tcgen05.cp completes through commit and an mbarrier.
                tcgen05_commit(&raw mut COPY_DONE as *mut u64);
            }
            while !mbarrier_try_wait_parity(&raw const COPY_DONE, 0) {}
            tcgen05_fence_after_thread_sync();
        }

        // Drain the TMEM tile into shared memory with the 32x32b layout (warp 0).
        if warp_id == 0 {
            let loaded = tcgen05_ld_32x32b_x1_raw(tmem_addr);
            tcgen05_load_wait();
            SMEM_BUF[tid * MAX_LAYOUT_REGS] = loaded;
        }

        thread::sync_threads();
        if tid < TILE_ROWS {
            if let Some(out_elem) = out.get_mut(idx) {
                *out_elem = SMEM_BUF[tid * MAX_LAYOUT_REGS];
            }
        }

        tcgen05_fence_before_thread_sync();
        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
