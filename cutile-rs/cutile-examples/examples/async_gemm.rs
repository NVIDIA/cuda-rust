/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cuda_async::device_operation::*;
use cutile::api;
use cutile::half::f16;
use cutile::tensor::{Tensor, ToHostVec, Unpartition};
use cutile::tile_kernel::{PartitionOp, TileKernel};
use cutile::DType;
use cutile_kernels::cutile::linalg::kernels::gemm as gemm_kernel;
use std::sync::Arc;

fn gemm<T1: DType + cuda_core::DeviceCopy, T2: DType>(
    x: Arc<Tensor<T2>>,
    y: Arc<Tensor<T2>>,
) -> impl DeviceOp<Output = Tensor<T1>> {
    let (m, n, k) = (
        x.shape()[0] as usize,
        y.shape()[1] as usize,
        x.shape()[1] as usize,
    );
    let (bm, bn, bk) = (16, 32, 16);
    let generics = [
        T1::DTYPE.as_str().to_string(),
        T2::DTYPE.as_str().to_string(),
        bm.to_string(),
        bn.to_string(),
        bk.to_string(),
        "-1".into(),
        "-1".into(),
        k.to_string(),
        "0".into(),
    ];
    let z = api::zeros(&[m, n]).partition([bm, bn]); // impl DeviceOp
    let (z, _x, _y) = gemm_kernel(z, x, y).generics(generics.to_vec()).unzip();
    z.unpartition()
}

use cutile_examples::to_candle_tensor;

#[tokio::main(flavor = "multi_thread", worker_threads = 16)]
async fn main() -> Result<(), cuda_async::error::DeviceError> {
    if !cutile_examples::requirements::BASELINE.check("async_gemm", 0)? {
        return Ok(());
    }

    type In = f16;
    type Out = f32;
    let (m, n, k) = (64, 64, 16);
    let x: Arc<Tensor<In>> = api::randn_f16(In::zero(), In::one(), [m, k], None)
        .await?
        .into();
    let y: Arc<Tensor<In>> = api::randn_f16(In::zero(), In::one(), [k, n], None)
        .await?
        .into();
    let z = gemm::<Out, In>(x.clone(), y.clone()).await?;
    let z_host: Vec<Out> = z.to_host_vec().await?;
    let x_host: Vec<In> = x.to_host_vec().await?;
    let y_host: Vec<In> = y.to_host_vec().await?;
    let x_candle = to_candle_tensor(&x_host, &[m, k])
        .to_dtype(candle_core::DType::F32)
        .unwrap();
    let y_candle = to_candle_tensor(&y_host, &[k, n])
        .to_dtype(candle_core::DType::F32)
        .unwrap();
    let reference = x_candle
        .matmul(&y_candle)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(z_host.len(), reference.len());
    for (i, (&actual, &expected)) in z_host.iter().zip(&reference).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-4 + 1e-4 * expected.abs(),
            "GEMM mismatch at {i}: got {actual}, expected {expected}"
        );
    }
    println!("async_gemm: all {m} × {n} outputs matched the FP32 reference");
    Ok(())
}
