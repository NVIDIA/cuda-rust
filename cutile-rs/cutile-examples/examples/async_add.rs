/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cutile::prelude::*;
use cutile_kernels::cutile::pointwise::vector_ops::add;

#[tokio::main(flavor = "multi_thread", worker_threads = 16)]
async fn main() -> Result<(), cuda_async::error::DeviceError> {
    if !cutile_examples::requirements::BASELINE.check("async_add", 0)? {
        return Ok(());
    }

    let len = 32;

    // Run add kernel twice, chaining lazily with .then().
    let z_host: Vec<f32> = add(
        api::zeros(&[len]).partition([32]),
        api::arange(len),
        api::ones(&[len]),
    )
    .then(move |(sum, _, y)| add(api::zeros(&[len]).partition([32]), sum.unpartition(), y))
    .first()
    .unpartition()
    .to_host_vec()
    .await?;

    // The second launch consumes the first sum on the same stream.
    for (i, &v) in z_host.iter().enumerate() {
        let expected = i as f32 + 2.0;
        assert_eq!(expected, v, "index {}: {} != {}", i, expected, v);
    }
    println!("async_add: all values correct");
    Ok(())
}
