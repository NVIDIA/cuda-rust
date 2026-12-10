/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{kernels, sort_bytes};
use cuda_core::{CudaContext, DeviceBuffer, Function, Stream, launch_kernel_on_stream};
use std::sync::Arc;

pub fn run(ctx: &Arc<CudaContext>, rust: &kernels::LoadedModule, path: &str) {
    let cub = ctx.load_module_from_file(path).unwrap();
    let stream = ctx.default_stream();
    let start = ctx.new_event().unwrap();
    let end = ctx.new_event().unwrap();
    for (n, items, signed, symbol) in cases() {
        let ty = if signed { "i32" } else { "u32" };
        let funcs = [
            rust.as_cuda_module().load_function(symbol).unwrap(),
            cub.load_function(&format!("cub_{ty}_{n}_{items}")).unwrap(),
        ];
        for blocks in [1usize, 256, 4096, 16384] {
            let len = blocks * n * items - 1;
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
            keys.chunks_mut(n * items).for_each(|x| {
                x.sort_unstable_by_key(|v| {
                    if signed {
                        *v as u32 ^ 0x8000_0000
                    } else {
                        *v as u32
                    }
                })
            });
            let launch = |which: usize| {
                launch(
                    &funcs[which],
                    &stream,
                    n,
                    items,
                    len,
                    &input,
                    &outputs[which],
                    if which == 0 { sort_bytes(n, items) } else { 0 },
                );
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
                "{ty} N={n} items={items} blocks={blocks}: Oxide {:.3} us [{:.3}, {:.3}], CUB {:.3} us [{:.3}, {:.3}]",
                r[10], r[5], r[15], c[10], c[5], c[15]
            );
        }
    }
}

fn cases() -> [(usize, usize, bool, &'static str); 6] {
    [
        (128, 1, true, kernels::block_sort_ptx_name::<i32, 128, 1>()),
        (256, 1, true, kernels::block_sort_ptx_name::<i32, 256, 1>()),
        (128, 2, true, kernels::block_sort_ptx_name::<i32, 128, 2>()),
        (128, 4, true, kernels::block_sort_ptx_name::<i32, 128, 4>()),
        (128, 4, false, kernels::block_sort_ptx_name::<u32, 128, 4>()),
        (256, 2, false, kernels::block_sort_ptx_name::<u32, 256, 2>()),
    ]
}

#[allow(clippy::too_many_arguments)]
fn launch(
    func: &Function,
    stream: &Stream,
    n: usize,
    items: usize,
    len: usize,
    input: &DeviceBuffer<i32>,
    output: &DeviceBuffer<i32>,
    scratch: u32,
) {
    let mut src = input.cu_deviceptr();
    let mut dst = output.cu_deviceptr();
    let mut count = len;
    let mut args = [
        (&raw mut src).cast(),
        (&raw mut dst).cast(),
        (&raw mut count).cast(),
    ];
    // SAFETY: each selected symbol uses the same pointer/pointer/size_t ABI;
    // signed and unsigned 32-bit keys have identical layout. The specialization
    // determines the block width, items per lane and scratch requirement.
    unsafe {
        launch_kernel_on_stream(
            func,
            (len.div_ceil(n * items) as u32, 1, 1),
            (n as u32, 1, 1),
            scratch,
            stream,
            &mut args,
        )
    }
    .unwrap();
}
