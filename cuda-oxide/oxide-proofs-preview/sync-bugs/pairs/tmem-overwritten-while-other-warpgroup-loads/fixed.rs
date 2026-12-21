/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus/tmem-overwritten-while-other-warpgroup-loads (FIXED variant).
//!
//! Eight compute warps form two warp-groups (wg = warp / 4). 256 threads, one CTA.
//! Warp-group wg owns source columns [2*wg, 2*wg + 2) of its lanes. Its half-width
//! result overlays the front of the same region at column wg, so warp-group 1's
//! result lands on warp-group 0's source column 1. (Column counts reduced from
//! 32/16 to 2/1, the overlap is kept.)
//! Every warp seeds its source columns with tcgen05.st, loads them back with
//! tcgen05.ld, waits for its own loads, stores the result with tcgen05.st, and
//! drains the result.
//!
//! FIX: a barrier over all compute threads after the load wait and before the
//! result store, so every warp-group's loads are complete before any store. The
//! litmus uses a named barrier with all 256 block threads. The port uses
//! sync_threads(), the same set of threads.

use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract,
    tcgen05::{
        tcgen05_alloc, tcgen05_dealloc, tcgen05_fence_after_thread_sync,
        tcgen05_fence_before_thread_sync, tcgen05_ld_32x32b_x1_raw, tcgen05_load_wait,
        tcgen05_relinquish_alloc_permit, tcgen05_st_32x32b_x1_raw, tcgen05_store_wait,
    },
    thread, verify, warp,
};

const TMEM_COLS: u32 = 32;
const WG_COLS: u32 = 2;
const HALF_COLS: u32 = 1;
/// Seeds: thread tid stores SEED_LO + tid to its low source column and SEED_HI + tid to the high one.
const SEED_LO: u32 = 100;
const SEED_HI: u32 = 200;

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
        no_oob_idx(TMEM_ADDR),
        no_data_race(TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn tmem_overlay(mut out: DisjointSlice<u32>) {
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x();
        let warp_id = warp::warp_id();
        let wg = warp_id / 4;
        let lane_row = (warp_id % 4) * 32;

        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], TMEM_COLS);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();
        let tmem_addr = TMEM_ADDR[0];

        let row = tmem_addr + (lane_row << 16);
        let src_lo = row + WG_COLS * wg;
        let src_hi = row + WG_COLS * wg + HALF_COLS;
        let dst = row + HALF_COLS * wg;

        // Seed the source tile (stands in for the MMA that produces S / dP).
        {
            tcgen05_st_32x32b_x1_raw(src_lo, SEED_LO + tid)
        };
        {
            tcgen05_st_32x32b_x1_raw(src_hi, SEED_HI + tid)
        };
        tcgen05_store_wait();
        thread::sync_threads();
        tcgen05_fence_after_thread_sync();

        // The t2r copy of the source, then the per-thread wait.
        let lo = tcgen05_ld_32x32b_x1_raw(src_lo);
        let hi = tcgen05_ld_32x32b_x1_raw(src_hi);
        tcgen05_load_wait();
        // FIX: a barrier over all compute threads, so every warp-group's loads are
        // complete before any warp-group stores its result.
        thread::sync_threads();
        // The r2t copy of the result over the front of the source region.
        {
            tcgen05_st_32x32b_x1_raw(dst, lo)
        };
        tcgen05_store_wait();
        thread::sync_threads();

        // Drain the result.
        tcgen05_fence_after_thread_sync();
        let res = tcgen05_ld_32x32b_x1_raw(dst);
        tcgen05_load_wait();
        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = res.wrapping_add(hi);
        }

        tcgen05_fence_before_thread_sync();
        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, TMEM_COLS);
        }
    }
}
