/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cuda_async::device_operation::DeviceOp;
use cuda_core::Context;
use cutile::api::{randn, zeros};
use cutile::error::Error;
use cutile::tensor::{IntoPartition, Partition, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

use cutile_kernels::cutile::rowwise::kernels::rms_norm;

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("rms_norm", 0)? {
        return Ok(());
    }

    // Create the primary context for GPU 0.
    let device = Context::new(0)?;
    // Create a new stream on which we run CUDA operations.
    let stream = device.new_stream()?;
    let (m, n) = (4, 8);
    let generics = vec!["1".into(), n.to_string(), n.to_string()];
    let eps: f32 = 1e-8; // A sufficiently small number.
    let x: Arc<Tensor<f32>> = randn(0.0, 1.0, [m, n], None).sync_on(&stream)?.into();
    let w: Arc<Tensor<f32>> = randn(0.0, 1.0, [n], None).sync_on(&stream)?.into();
    let out: Partition<Tensor<f32>> = zeros(&[m, n]).sync_on(&stream)?.partition([1, n]);
    let (out, x, w, _) = rms_norm(out, x, w, eps)
        .generics(generics)
        .sync_on(&stream)?;
    let out_host: Vec<f32> = out.unpartition().to_host_vec().sync_on(&stream)?;
    let x = x.to_host_vec().sync_on(&stream)?;
    let w = w.to_host_vec().sync_on(&stream)?;
    for (row, output) in x.chunks_exact(n).zip(out_host.chunks_exact(n)) {
        let mean_square = row.iter().map(|x| x * x).sum::<f32>() / n as f32;
        let scale = (mean_square + eps).sqrt().recip();
        for ((&x, &w), &actual) in row.iter().zip(&w).zip(output) {
            let expected = x * scale * w;
            assert!((actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()));
        }
    }
    println!("rms_norm: all {m} rows matched the CPU reference");
    Ok(())
}
