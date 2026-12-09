/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 */

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DynamicSharedArray, cuda_module, device, kernel, thread, warp};

#[cuda_module]
mod kernels {
    use super::*;

    /// Sort each independent block of signed keys in ascending order.
    ///
    /// # Safety
    /// Launch N threads on x (N = 128 or 256), one block per chunk, with
    /// (10 * N + N / 32) u32 words of dynamic shared storage. Input and output must
    /// be disjoint allocations covering len elements.
    #[kernel]
    pub unsafe fn block_sort<const N: usize>(input: *const i32, output: *mut i32, len: usize) {
        let tid = thread::threadIdx_x() as usize;
        let index = thread::blockIdx_x() as usize * N + tid;
        // Tail lanes still participate in every collective. MAX sorts last.
        let signed = if index < len {
            unsafe { *input.add(index) }
        } else {
            i32::MAX
        };
        let sorted = unsafe { sort_key::<N>(signed) };
        if index < len {
            unsafe { output.add(index).write(sorted) };
        }
    }

    /// Stable block radix sort, specialized to one signed key per lane.
    ///
    /// # Safety
    /// All N threads in a one-dimensional block must call this collectively.
    /// Reserve the scratch described on `block_sort` for this call and
    /// synchronize the block before reusing that storage for another purpose.
    #[device]
    // Fixed offsets keep the nine raking counters in registers.
    #[allow(clippy::needless_range_loop)]
    pub unsafe fn sort_key<const N: usize>(signed: i32) -> i32 {
        const FULL: u32 = u32::MAX;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let warp_id = tid / 32;
        let storage = DynamicSharedArray::<u32, 4>::get_raw().cast::<u32>();
        let mut key = signed as u32 ^ 0x8000_0000;

        for pass in 0..8 {
            let shift = pass * 4;
            let digit = (key >> shift) & 15;
            // Pack bins d and d+8 into the low/high halves of one word.
            // Each lane owns a column. The ninth row pads the raking stride.
            for row in 0..9 {
                unsafe { storage.add(row * N + tid).write(0) };
            }
            let counter = unsafe { storage.add((digit as usize & 7) * N + tid) };
            let half = (digit >> 3) * 16;
            unsafe { counter.write(1 << half) };
            thread::sync_threads();

            // Each lane rakes nine contiguous counters into registers.
            let segment = unsafe { storage.add(tid * 9) };
            let mut cached = [0u32; 9];
            let mut sum = 0;
            for i in 0..9 {
                cached[i] = unsafe { *segment.add(i) };
                sum += cached[i];
            }
            let mut inclusive = sum;
            for bit in 0..5 {
                let delta = 1 << bit;
                let previous = warp::shuffle_up_sync(FULL, inclusive, delta);
                if lane >= delta {
                    inclusive += previous;
                }
            }
            let warp_totals = unsafe { storage.add(9 * N) };
            if lane == 31 {
                unsafe { warp_totals.add(warp_id).write(inclusive) };
            }
            thread::sync_threads();
            let mut total = 0;
            let mut before = inclusive - sum;
            for w in 0..N / 32 {
                let subtotal = unsafe { *warp_totals.add(w) };
                total += subtotal;
                if w < warp_id {
                    before += subtotal;
                }
            }
            // All lower-half bins precede every upper-half bin.
            before += total << 16;
            for i in 0..9 {
                unsafe { segment.add(i).write(before) };
                before += cached[i];
            }
            thread::sync_threads();
            let rank = (unsafe { *counter } >> half) & 0xffff;
            let exchange = unsafe { warp_totals.add(N / 32) };
            unsafe { exchange.add(rank as usize).write(key) };
            thread::sync_threads();
            key = unsafe { *exchange.add(tid) };
            // The next pass writes only the owner’s counter column before its first barrier.
        }
        (key ^ 0x8000_0000) as i32
    }
}

mod compare;

fn scratch_bytes(n: usize) -> u32 {
    // Nine packed counters per thread, one total per warp, one exchange key per thread.
    ((10 * n + n / 32) * size_of::<u32>()) as u32
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).unwrap();
    for n in [128, 256] {
        let len = n * 11 + 13;
        let keys: Vec<i32> = (0..len)
            .map(|i| match i % 7 {
                0 => i32::MAX,
                1 => i32::MIN,
                2 => -1,
                _ => (i as u32).wrapping_mul(2654435761) as i32,
            })
            .collect();
        let input = DeviceBuffer::from_host(&stream, &keys).unwrap();
        let output = DeviceBuffer::<i32>::zeroed(&stream, len).unwrap();
        let config = LaunchConfig {
            block_dim: (n as u32, 1, 1),
            grid_dim: (len.div_ceil(n) as u32, 1, 1),
            shared_mem_bytes: scratch_bytes(n),
        };
        let src = input.cu_deviceptr() as *const i32;
        let dst = output.cu_deviceptr() as *mut i32;
        // SAFETY: one key per thread, buffers live until the synchronized readback.
        unsafe {
            match n {
                128 => module.block_sort::<128>(&stream, config, src, dst, len),
                256 => module.block_sort::<256>(&stream, config, src, dst, len),
                _ => unreachable!(),
            }
        }
        .unwrap();
        let mut expected = keys;
        expected
            .chunks_mut(n)
            .for_each(|block| block.sort_unstable());
        assert_eq!(output.to_host_vec(&stream).unwrap(), expected);
        println!("passed: {n} signed keys per block, including a partial final block");
    }
    if let Some(path) = std::env::args().nth(1) {
        compare::run(&ctx, &module, &path);
    }
}
