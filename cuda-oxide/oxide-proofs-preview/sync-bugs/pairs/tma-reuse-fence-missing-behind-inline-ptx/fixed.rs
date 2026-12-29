/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-reuse-fence-missing-behind-inline-ptx`, FIXED variant.
//!
//! DeepEP low-latency combine handoff (issue 621, PR 642). 64 threads: warp 0 is the TMA
//! producer, warp 1 the consumer. The producer warp waits on `EMPTY` until the consumer
//! released the stage, then one elected thread arms `FULL` and refills the stage with a TMA
//! load. The consumer warp waits on `FULL`, reads the stage through the generic proxy,
//! runs one unrelated
//! pure-ALU inline-PTX helper, executes DeepEP's inline-PTX `fence_view_async_shared()`, and
//! one elected thread releases the stage on `EMPTY`.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

/// Handoffs (the DSL kernel takes this as a runtime argument, here it is a constant).
const NUM_ITERS: u32 = 4;
/// One stage buffer of 256 bytes.
const STAGE_ELEMS: usize = 64;
/// Transaction bytes of the stage.
const STAGE_BYTES: u32 = (STAGE_ELEMS * 4) as u32;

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
    #[verify(no_oob_idx(STAGE), no_data_race(STAGE), uniform_barriers)]
    pub fn stage_handoff(#[grid_constant] tensor_map: &TmaDescriptor, mut out: DisjointSlice<u32>) {
        static mut STAGE: SharedArray<u32, STAGE_ELEMS, 128> = SharedArray::UNINIT;
        static mut FULL: Barrier = Barrier::UNINIT;
        static mut EMPTY: Barrier = Barrier::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            mbarrier_init(&raw mut FULL, 1);
            mbarrier_init(&raw mut EMPTY, 1);
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Producer (DeepEP's TMA warp): wait until the consumer released the stage, then
        // refill it with a TMA load that completes on the full barrier. (Refill i loads row i
        // of the source, so that every refill carries different data and an overwrite under
        // the consumer's reads would show in `out`. The litmus kernel reloads the same data.)
        if warp_id == 0 {
            let mut empty_parity: u32 = 1;
            let mut i: u32 = 0;
            while i < NUM_ITERS {
                while !mbarrier_try_wait_parity(&raw const EMPTY, empty_parity) {}
                if lane_id == 0 {
                    let _ = mbarrier_arrive_expect_tx(&raw const FULL, 1, STAGE_BYTES);
                    cp_async_bulk_tensor_2d_g2s_cta(
                        &raw mut STAGE as *mut u8,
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

        // Consumer: wait for the TMA data, read it through the generic proxy, then release
        // the stage to the producer.
        if warp_id == 1 {
            let mut full_parity: u32 = 0;
            let mut acc: u32 = 0;
            let mut i: u32 = 0;
            while i < NUM_ITERS {
                while !mbarrier_try_wait_parity(&raw const FULL, full_parity) {}
                acc = acc.wrapping_add(STAGE[0]);
                // DeepEP's hot path runs through inline-PTX helpers. A pure-ALU helper stands in
                // for them here, between the read and the release.
                unsafe {
                    ptx_asm!(
                        "prmt.b32 %0, %1, 0, 0x3210;",
                        out("=r") acc,
                        in("r") acc,
                        options(register_only),
                    );
                }
                // FIX (DeepEP PR 642, fence_view_async_shared()): every reading thread orders its
                // generic reads before the async proxy, before the stage is released. The
                // string is DeepEP's, braces and whitespace included.
                unsafe {
                    ptx_asm!("{\n\tfence.proxy.async.shared::cta; \n}", clobber("memory"));
                }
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
