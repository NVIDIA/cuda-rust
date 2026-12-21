/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Port of litmus pair `cp-async-wait-group-leaves-consumed-tile-in-flight`, BAD variant.
//!
//! Protocol (64 threads, 4 tiles, one 16-byte cp.async segment per thread):
//!   prologue: K tile 0 -> KBUF stage 0, commit_group
//!   iteration i: prefetch K tile i+1 into the other KBUF stage, commit_group;
//!                wait_group 1, CTA barrier, read KBUF (tile i);
//!                copy V tile i -> VBUF, commit_group (the newest group);
//!                wait_group N, CTA barrier, read VBUF; CTA barrier
//!   BUG: N = 1 before the V consumer, which leaves the V copy itself pending.

use cuda_device::{
    DisjointSlice, SharedArray,
    async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group},
    cuda_module, kernel, launch_bounds, launch_contract, thread, verify,
};

const NUM_TILES: usize = 4;
const BLOCK_THREADS: usize = 64;
const SEG_ELEMS: usize = 4; // one 16-byte cp.async segment per thread
const TILE_ELEMS: usize = BLOCK_THREADS * SEG_ELEMS;
const KBUF_ELEMS: usize = 2 * TILE_ELEMS;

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
    #[verify(no_oob_idx(KBUF, VBUF), no_data_race(KBUF, VBUF), uniform_barriers)]
    pub fn pipelined_kv(k_src: &[u32], v_src: &[u32], mut out: DisjointSlice<u32>) {
        /// K is double-buffered and prefetched one iteration ahead.
        static mut KBUF: SharedArray<u32, KBUF_ELEMS, 128> = SharedArray::UNINIT;
        /// V is single-buffered and copied right before its consumer.
        static mut VBUF: SharedArray<u32, TILE_ELEMS, 128> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let seg = tid * SEG_ELEMS;

        // Prologue: K tile 0 (its own cp.async group).
        {
            cp_async_cg_16(&raw mut KBUF[seg], &raw const k_src[seg]);
            cp_async_commit_group();
        }

        let mut acc: u32 = 0;
        let mut i: usize = 0;
        while i < NUM_TILES {
            let cur = (i % 2) * TILE_ELEMS;
            // Prefetch K tile i+1 into the other stage; committed as one group, possibly empty.
            if i + 1 < NUM_TILES {
                let nxt = ((i + 1) % 2) * TILE_ELEMS;
                {
                    cp_async_cg_16(
                        &raw mut KBUF[nxt + seg],
                        &raw const k_src[(i + 1) * TILE_ELEMS + seg],
                    );
                }
            }
            {
                cp_async_commit_group()
            };

            // Consumer 1 reads K tile i: committed one iteration ago, so wait_group 1 covers it.
            {
                cp_async_wait_group(1)
            };
            thread::sync_threads();
            acc = acc.wrapping_add(KBUF[cur + tid]);

            // V tile i into its single buffer: the newest group when the consumer waits.
            {
                cp_async_cg_16(&raw mut VBUF[seg], &raw const v_src[i * TILE_ELEMS + seg]);
                cp_async_commit_group();
            }

            // BUG (TileLang issue 3526): the wait allows one group to stay pending, and the
            // pending group is the V copy itself.
            {
                cp_async_wait_group(1)
            };
            thread::sync_threads();
            acc = acc.wrapping_add(VBUF[tid]);

            // Every thread is done with VBUF and KBUF[cur] before the next iteration refills them.
            thread::sync_threads();
            i += 1;
        }

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = acc;
        }
    }
}
