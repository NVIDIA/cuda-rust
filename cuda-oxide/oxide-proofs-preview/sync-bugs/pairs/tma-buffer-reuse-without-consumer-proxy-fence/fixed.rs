/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-buffer-reuse-without-consumer-proxy-fence`, FIXED variant.
//!
//! DeepEP low-latency combine handoff (issue 621, fixed by PR 642). 64 threads: warp 0
//! produces, warp 1 consumes. One shared buffer is reused by every batch. The producer warp
//! waits on `EMPTY` until the consumers released the buffer, then one elected thread arms
//! `FULL` and overwrites the buffer with the next batch through TMA (async proxy). The
//! consumer warp waits on `FULL`, reads the buffer through the generic proxy, every reading
//! thread executes `fence.proxy.async`, and one elected thread releases the buffer on `EMPTY`.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// Batches streamed through the one buffer.
const NUM_BATCHES: u32 = 4;
/// Buffer size in `f32` elements (256 bytes, reused by every batch).
const BUF_ELEMS: usize = 64;
/// Transaction bytes of one batch.
const BUF_BYTES: u32 = (BUF_ELEMS * 4) as u32;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (64, 1, 1),
    )]
    #[verify(no_oob_idx(BUF), no_data_race(BUF), uniform_barriers)]
    pub fn buffer_reuse_handoff(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        static mut BUF: SharedArray<f32, BUF_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;
        static mut EMPTY: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;
        let lane = tid % 32;

        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            mbarrier_init(&raw mut EMPTY, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Producer warp: wait until the consumers released the buffer, then overwrite it with
        // the next batch through TMA (async proxy).
        if warp_id == 0 {
            let mut empty_parity: u32 = 1;
            let mut i: u32 = 0;
            while i < NUM_BATCHES {
                while !mbarrier_try_wait_parity(&raw const EMPTY, empty_parity) {}
                if lane_id == 0 {
                    let _ = mbarrier_arrive_expect_tx(&raw const FULL, 1, BUF_BYTES);
                    cp_async_bulk_tensor_2d_g2s_cta(
                        &raw mut BUF as *mut u8,
                        tensor_map,
                        0,
                        i as i32,
                        &raw mut FULL,
                    );
                }
                empty_parity ^= 1;
                i += 1;
            }
        }

        // Consumer warp: wait for the batch, read the buffer (generic proxy), release it.
        if warp_id == 1 {
            let mut full_parity: u32 = 0;
            let mut acc: f32 = 0.0;
            let mut i: u32 = 0;
            while i < NUM_BATCHES {
                while !mbarrier_try_wait_parity(&raw const FULL, full_parity) {}
                acc += BUF[lane] + BUF[lane + 32];

                // FIX (DeepEP PR 642): every reading thread orders its generic reads before
                // the async proxy, then the buffer is released.
                fence_proxy_async_shared_cta();
                // The DSL's elect_sync is warp-collective: the whole warp is here before the
                // elected lane releases the buffer. `lane_id == 0` alone does not give that.
                warp::sync_mask(u32::MAX);
                if lane_id == 0 {
                    let _ = mbarrier_arrive(&raw const EMPTY);
                }
                full_parity ^= 1;
                i += 1;
            }
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }
    }
}
