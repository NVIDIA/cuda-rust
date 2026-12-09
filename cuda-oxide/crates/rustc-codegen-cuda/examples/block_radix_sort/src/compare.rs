/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{kernels, scratch_bytes};
use cuda_core::{CudaContext, DeviceBuffer, launch_kernel_on_stream};
use std::sync::Arc;

pub fn run(ctx: &Arc<CudaContext>, rust: &kernels::LoadedModule, path: &str) {
    let cub = ctx.load_module_from_file(path).unwrap();
    let stream = ctx.default_stream();
    let start = ctx.new_event().unwrap();
    let end = ctx.new_event().unwrap();
    for n in [128usize, 256] {
        let symbol = match n {
            128 => kernels::block_sort_ptx_name::<128>(),
            256 => kernels::block_sort_ptx_name::<256>(),
            _ => unreachable!(),
        };
        let funcs = [
            rust.as_cuda_module().load_function(symbol).unwrap(),
            cub.load_function(&format!("cub_{n}")).unwrap(),
        ];
        for blocks in [1usize, 256, 4096, 16384] {
            let len = blocks * n - 1;
            let mut state = 42u32;
            let mut keys: Vec<_> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as i32
                })
                .collect();
            let input = DeviceBuffer::from_host(&stream, &keys).unwrap();
            let outputs = [0, 1].map(|_| DeviceBuffer::<i32>::zeroed(&stream, len).unwrap());
            keys.chunks_mut(n).for_each(|x| x.sort_unstable());
            let launch = |which: usize| {
                let mut src = input.cu_deviceptr();
                let mut dst = outputs[which].cu_deviceptr();
                let mut count = len;
                let mut args = [
                    (&raw mut src).cast(),
                    (&raw mut dst).cast(),
                    (&raw mut count).cast(),
                ];
                // SAFETY: both symbols have the same pointer/pointer/size_t ABI;
                // dimensions, allocations and shared scratch match each kernel.
                unsafe {
                    launch_kernel_on_stream(
                        &funcs[which],
                        (blocks as u32, 1, 1),
                        (n as u32, 1, 1),
                        if which == 0 { scratch_bytes(n) } else { 0 },
                        &stream,
                        &mut args,
                    )
                }
                .unwrap();
            };
            for (which, output) in outputs.iter().enumerate() {
                launch(which);
                assert_eq!(output.to_host_vec(&stream).unwrap(), keys);
                for _ in 0..12 {
                    launch(which);
                }
            }
            const REPS: usize = 32;
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..21 {
                for step in 0..2 {
                    let which = (round + step) % 2;
                    start.record(&stream).unwrap();
                    for _ in 0..REPS {
                        launch(which);
                    }
                    end.record(&stream).unwrap();
                    samples[which].push(start.elapsed_ms(&end).unwrap() * 1000.0 / REPS as f32);
                }
            }
            for s in &mut samples {
                s.sort_by(f32::total_cmp);
            }
            let [r, c] = &samples;
            println!(
                "N={n} blocks={blocks}: Oxide {:.3} us [{:.3}, {:.3}], CUB {:.3} us [{:.3}, {:.3}]",
                r[10], r[5], r[15], c[10], c[5], c[15]
            );
        }
    }
}
