/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `tma-store-stage-rewritten-before-bulk-group-read`, FIXED variant.
//!
//! An epilogue stages output subtiles in a two-deep shared ring. For every subtile the 128
//! threads write it into its ring stage (generic proxy), fence, and join at a CTA barrier.
//! One thread then issues a TMA store of the stage, commits the bulk group and waits with
//! `cp.async.bulk.wait_group.read 1` until at most one store group is still reading, before
//! the barrier that lets the threads write the next subtile. After the loop the issuing
//! thread drains every store.

use cuda_device::{
    SharedArray,
    barrier::fence_proxy_async_shared_cta,
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{
        TmaDescriptor, cp_async_bulk_commit_group, cp_async_bulk_tensor_2d_s2g,
        cp_async_bulk_wait_group_read,
    },
    verify,
};

/// Threads per CTA (4 warps).
const BLOCK_THREADS: usize = 128;
/// Elements per thread per subtile.
const VEC: usize = 16;
/// Subtile size in `f32` elements (8 KB).
const TILE_ELEMS: usize = BLOCK_THREADS * VEC;
/// Ring depth.
const NUM_D_STAGES: usize = 2;
/// Ring size in `f32` elements.
const RING_ELEMS: usize = NUM_D_STAGES * TILE_ELEMS;
/// Subtiles stored per CTA.
const NUM_SUBTILES: u32 = 16;
/// Blocks launched by the host driver (many resident CTAs, as in the litmus pair).
const NUM_CTAS: usize = 1024;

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
    #[verify(no_oob_idx(RING), no_data_race(RING), uniform_barriers)]
    pub fn store_ring(#[grid_constant] tensor_map: &TmaDescriptor) {
        static mut RING: SharedArray<f32, RING_ELEMS, 128> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bidx = thread::blockIdx_x();

        let mut stage: usize = 0;
        let mut n: u32 = 0;
        while n < NUM_SUBTILES {
            // Epilogue threads write subtile n into its ring stage (generic proxy), then make
            // the writes visible to the async proxy and join before the store is issued.
            let base = stage * TILE_ELEMS;
            let mut j: usize = 0;
            while j < VEC {
                // Word (tid, j) of subtile n carries n * 100000 + tid * VEC + j + 1.
                RING[base + tid * VEC + j] = (n * 100000 + (tid * VEC + j) as u32 + 1) as f32;
                j += 1;
            }
            // (`unsafe` is needed because the kernel has no `Barrier` static.)

            fence_proxy_async_shared_cta();

            thread::sync_threads();

            // One thread stores the staged subtile to global memory and commits the bulk group.
            if tid == 0 {
                cp_async_bulk_tensor_2d_s2g(
                    (&raw const RING[base]).cast::<u8>(),
                    tensor_map,
                    0,
                    ((bidx * NUM_SUBTILES + n) * 128) as i32,
                );

                cp_async_bulk_commit_group();
                // FIX (cudnn-frontend PR 2351, PipelineTmaStore.producer_acquire): wait until
                // the store that last read the stage rewritten next has finished reading it.
                cp_async_bulk_wait_group_read(1);
            }
            thread::sync_threads();

            stage += 1;
            if stage == NUM_D_STAGES {
                stage = 0;
            }
            n += 1;
        }

        // producer_tail(): the issuing thread drains every store before the CTA exits.
        if tid == 0 {
            cp_async_bulk_wait_group_read(0);
        }
    }
}
