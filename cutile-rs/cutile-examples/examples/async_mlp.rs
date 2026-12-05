/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cuda_async::device_context::global_policy;
use cuda_async::device_operation::*;
use cutile::api::{dup, DeviceOpReshape};
use cutile::tensor::{Partition, Tensor, ToHostVec};
use cutile::tile_kernel::{PartitionOp, TileKernel};
use cutile::{api, error::Error};
use cutile_kernels::cutile::linalg::kernels::small_mlp;
use std::sync::Arc;
use tokio::task::JoinHandle;

#[tokio::main(flavor = "multi_thread", worker_threads = 16)]
async fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("async_mlp", 0)? {
        return Ok(());
    }

    // Get device scheduling policies.
    let num_devices = 4;
    let devices = {
        let mut r = vec![];
        for _ in 0..num_devices {
            // Pretend we have multiple devices...
            r.push(global_policy(0)?);
        }
        r
    };

    let dim = 16;
    let rows_per_block = 4;
    let w0 = api::randn(0.0f32, 1.0, [dim, dim], None); // impl DeviceOp
    let w1 = api::randn(0.0f32, 1.0, [dim], None); // impl DeviceOp
    let w: (Arc<Tensor<f32>>, Arc<Tensor<f32>>) = zip!(w0.map(Into::into), w1.map(Into::into))
        .schedule(devices.first().unwrap())?
        .await?;
    let mut joins = vec![];
    for device in devices.iter().skip(1) {
        let w_copy = tokio::spawn(
            zip!(dup(&w.0).map(Into::into), dup(&w.1).map(Into::into)).schedule(device)?,
        );
        joins.push(w_copy);
    }
    let mut model_weights = vec![w];
    for join in joins {
        model_weights.push(join.await.unwrap()?);
    }

    // Asynchronously compute forward pass for each batch of data on each device.
    let mut futures: Vec<
        JoinHandle<Result<Partition<Tensor<f32>>, cuda_async::error::DeviceError>>,
    > = vec![];
    for i in 0..num_devices {
        let w = &model_weights[i];
        let (w0, w1) = (w.0.clone(), w.1.clone());
        let data = api::arange::<f32>(dim * dim).reshape(&[dim, dim]);
        let out = api::zeros::<f32>(&[dim]).partition([rows_per_block]);
        let (out1, _, _, _) = small_mlp(out, data, w0, w1)
            .generics(vec![rows_per_block.to_string(), dim.to_string()])
            .unzip();
        futures.push(tokio::spawn(out1.schedule(&devices[i])?));
    }

    // Wait on results.
    let mut outputs: Vec<Tensor<f32>> = vec![];
    for future in futures.into_iter() {
        let tensor = future.await.unwrap()?.unpartition();
        outputs.push(tensor);
    }
    let w0 = model_weights[0].0.clone().to_host_vec().await?;
    let w1 = model_weights[0].1.clone().to_host_vec().await?;
    let expected: Vec<f64> = (0..dim)
        .map(|i| {
            let dot = (0..dim)
                .map(|j| {
                    let hidden: f64 = (0..dim)
                        .map(|k| (i * dim + k) as f64 * f64::from(w0[k * dim + j]))
                        .sum();
                    hidden * f64::from(w1[j])
                })
                .sum::<f64>();
            dot.max(0.0)
        })
        .collect();
    for output in outputs {
        for (got, &want) in output.to_host_vec().await?.into_iter().zip(&expected) {
            assert!((f64::from(got) - want).abs() <= 0.01 + 1e-4 * want.abs());
        }
    }
    println!("All {num_devices} batches matched the reference");
    Ok(())
}
