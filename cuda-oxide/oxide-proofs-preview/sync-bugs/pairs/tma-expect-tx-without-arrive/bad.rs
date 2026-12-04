/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-expect-tx-without-arrive`, BAD variant (nearest form inside the verified fragment).
//!
//! Single-iteration warp-specialized pipeline (TileLang issue 2566). 384 threads: warps 0..3
//! are the producer warp-group, warps 4..11 the two consumer warp-groups. `FULL` has count 1,
//! `EMPTY` has count 256 (every consumer thread arrives). The producer group passes the
//! parity-1 wait on the fresh `EMPTY` barrier, then one thread issues the TMA load
//! without ever arriving on `FULL`. The
//! consumers wait on `FULL`, read the stage and release it on `EMPTY`.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_init,
        mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// Producer warp-group: warps 0..3 (threads 0..127).
const PRODUCER_WARPS: u32 = 4;
/// Consumer threads (two warp-groups, threads 128..383).
const CONSUMER_THREADS: usize = 256;
/// Stage size in `f32` elements (16384 bytes, the transaction count of the generated kernel).
const STAGE_ELEMS: usize = 4096;
/// Transaction bytes of the stage.
const STAGE_BYTES: u32 = (STAGE_ELEMS * 4) as u32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(384)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (384, 1, 1),
    )]
    #[verify(no_oob_idx(SMEM_A), no_data_race(SMEM_A), uniform_barriers)]
    pub fn expect_tx_pipeline(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        static mut SMEM_A: SharedArray<f32, STAGE_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;
        static mut EMPTY: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = warp::warp_id();

        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            mbarrier_init(&raw mut EMPTY, CONSUMER_THREADS as u32);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        if warp_id < PRODUCER_WARPS {
            // Waiting for parity 1 on a fresh barrier passes at once: the stage starts free.
            while !mbarrier_try_wait_parity(&raw const EMPTY, 1) {}
            if tid == 0 {
                // BUG: the barrier's single arrival is never made. cuda-oxide has no
                // `mbarrier_expect_tx` (bytes without an arrive), and inline PTX is refused by
                // the exporter (see bad_literal_inline_ptx.rs), so the nearest form inside the
                // fragment drops the whole `arrive.expect_tx`. `FULL` is never arrived on.
                cp_async_bulk_tensor_2d_g2s_cta(
                    &raw mut SMEM_A as *mut u8,
                    tensor_map,
                    0,
                    0,
                    &raw mut FULL,
                );
            }
        } else {
            // Consumer warp-groups: wait for the stage, read it, release it.
            while !mbarrier_try_wait_parity(&raw const FULL, 0) {}
            let ct = tid - 128;
            let mut acc: f32 = 0.0;
            let mut k: usize = 0;
            while k < 4 {
                acc += SMEM_A[k * CONSUMER_THREADS + ct];
                k += 1;
            }
            let _ = mbarrier_arrive(&raw const EMPTY);
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }
    }
}
