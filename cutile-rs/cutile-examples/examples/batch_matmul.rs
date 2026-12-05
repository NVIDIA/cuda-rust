/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cuda_async::device_operation::DeviceOp;
use cuda_core::Context;
use cutile::api::{ones, zeros};
use cutile::error::Error;
use cutile::tensor::{IntoPartition, Partition, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

use cutile_kernels::cutile::linalg::kernels::batch_matmul;

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("batch_matmul", 0)? {
        return Ok(());
    }

    let device = Context::new(0)?;
    let stream = device.new_stream()?;

    let batch = 4usize;
    let (m, n, k) = (128usize, 256usize, 64usize);
    let (bm, bn, bk) = if device.compute_capability()? == (10, 0) {
        (16, 32, 16)
    } else {
        (32, 64, 16)
    };

    let a: Arc<Tensor<f32>> = ones(&[batch, m, k]).sync_on(&stream)?.into();
    let b: Arc<Tensor<f32>> = ones(&[batch, k, n]).sync_on(&stream)?.into();
    let c: Partition<Tensor<f32>> = zeros(&[batch, m, n])
        .sync_on(&stream)?
        .partition([1, bm, bn]);

    let generics = vec![
        "f32".to_string(),
        bm.to_string(),
        bn.to_string(),
        bk.to_string(),
        k.to_string(),
    ];
    let (c, _a, _b) = batch_matmul(c, a, b).generics(generics).sync_on(&stream)?;
    let c_host: Vec<f32> = c.unpartition().to_host_vec().sync_on(&stream)?;

    let expected = k as f32;
    assert!(c_host.iter().all(|&value| value == expected));
    println!("{batch} batched matrices matched");

    Ok(())
}
