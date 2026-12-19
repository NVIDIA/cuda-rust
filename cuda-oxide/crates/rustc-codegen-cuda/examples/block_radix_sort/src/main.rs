/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 */

mod compare;
use block_radix_sort as radix;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy, LaunchConfig};
use cuda_device::{DynamicSharedArray, cuda_module, kernel, thread};
use radix::{RadixKey, sort_bytes};

#[cuda_module]
mod kernels {
    use super::*;

    /// # Safety
    /// Launch N threads per block with sort_bytes(N, ITEMS) shared bytes.
    /// Input/output are disjoint and each covers len keys.
    #[kernel]
    #[allow(clippy::needless_range_loop)]
    pub unsafe fn block_sort<T: RadixKey, const N: usize, const ITEMS: usize>(
        input: *const T,
        output: *mut T,
        len: usize,
    ) {
        let base = (thread::blockIdx_x() as usize * N + thread::threadIdx_x() as usize) * ITEMS;
        let mut keys = [T::MAX; ITEMS];
        for i in 0..ITEMS {
            if base + i < len {
                keys[i] = unsafe { *input.add(base + i) };
            }
        }
        let storage = DynamicSharedArray::<u32, 4>::get_raw().cast::<u32>();
        unsafe { radix::sort_keys::<T, N, ITEMS>(&mut keys, storage) };
        for i in 0..ITEMS {
            if base + i < len {
                unsafe { output.add(base + i).write(keys[i]) };
            }
        }
    }

    /// Rank one digit for a caller that needs a permutation of input indices.
    /// # Safety
    /// Launch 128 threads with rank_words(128) shared words. Both buffers cover
    /// exactly four elements per thread, and do not overlap.
    #[kernel]
    pub unsafe fn digit_permutation(input: *const u32, output: *mut u32) {
        let tid = thread::threadIdx_x() as usize;
        let base = thread::blockIdx_x() as usize * 512;
        let mut keys = [0; 4];
        for (i, key) in keys.iter_mut().enumerate() {
            *key = unsafe { *input.add(base + tid * 4 + i) };
        }
        let storage = DynamicSharedArray::<u32, 4>::get_raw().cast::<u32>();
        let ranks = unsafe { radix::rank_digit::<128, 4>(&keys, 8, storage) };
        for (i, rank) in ranks.iter().enumerate() {
            unsafe {
                output
                    .add(base + *rank as usize)
                    .write((tid * 4 + i) as u32)
            };
        }
    }
}

fn check<T: RadixKey + Ord + DeviceCopy + std::fmt::Debug, const N: usize, const ITEMS: usize>(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    keys: &[T],
) {
    let input = DeviceBuffer::from_host(stream, keys).unwrap();
    let output = DeviceBuffer::<T>::zeroed(stream, keys.len()).unwrap();
    let cfg = LaunchConfig {
        grid_dim: (keys.len().div_ceil(N * ITEMS) as u32, 1, 1),
        block_dim: (N as u32, 1, 1),
        shared_mem_bytes: sort_bytes(N, ITEMS),
    };
    // SAFETY: one block per chunk, all lanes participate and the two
    // allocations cover every valid key through the synchronized readback.
    unsafe {
        module.block_sort::<T, N, ITEMS>(
            stream,
            cfg,
            input.cu_deviceptr() as *const T,
            output.cu_deviceptr() as *mut T,
            keys.len(),
        )
    }
    .unwrap();
    let mut expected = keys.to_vec();
    for chunk in expected.chunks_mut(N * ITEMS) {
        chunk.sort_unstable();
    }
    assert_eq!(output.to_host_vec(stream).unwrap(), expected);
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).unwrap();
    let keys: Vec<i32> = (0..4109)
        .map(|i| match i % 7 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => -1,
            _ => (i as u32).wrapping_mul(2654435761) as i32,
        })
        .collect();
    let unsigned: Vec<_> = keys.iter().map(|&k| k as u32).collect();
    check::<i32, 128, 1>(&module, &stream, &keys);
    check::<i32, 256, 1>(&module, &stream, &keys);
    check::<i32, 128, 2>(&module, &stream, &keys);
    check::<i32, 128, 4>(&module, &stream, &keys);
    check::<u32, 128, 4>(&module, &stream, &unsigned);
    check::<u32, 256, 2>(&module, &stream, &unsigned);
    let keys = &keys[..1024];
    let input = DeviceBuffer::from_host(&stream, keys).unwrap();
    let output = DeviceBuffer::<u32>::zeroed(&stream, keys.len()).unwrap();
    let cfg = LaunchConfig {
        grid_dim: (2, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: (radix::rank_words(128) * 4) as u32,
    };
    // SAFETY: two complete blocks of 512 keys, with separate input/output buffers.
    unsafe {
        module.digit_permutation(
            &stream,
            cfg,
            input.cu_deviceptr() as *const u32,
            output.cu_deviceptr() as *mut u32,
        )
    }
    .unwrap();
    let expected: Vec<_> = keys
        .chunks(512)
        .flat_map(|chunk| {
            let mut order: Vec<u32> = (0..512).collect();
            order.sort_by_key(|&i| (chunk[i as usize] as u32 >> 8) & 15);
            order
        })
        .collect();
    assert_eq!(output.to_host_vec(&stream).unwrap(), expected);
    if let Some(path) = std::env::args().nth(1) {
        compare::run(&ctx, &module, &path);
    }
    println!("PASS: block radix sort and stable digit permutation");
}
