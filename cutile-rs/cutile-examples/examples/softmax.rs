/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cutile::prelude::*;

use cutile_kernels::cutile::rowwise::kernels::softmax;

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("softmax", 0)? {
        return Ok(());
    }

    // Create a context. Device 0 is associated with the context.
    let device = Context::new(0)?;
    // Create a new stream on which we run CUDA operations.
    let stream = device.new_stream()?;
    let (m, n) = (5usize, 73usize);
    let (bm, bn) = (1, n.next_power_of_two());
    let x = api::arange::<f32>(m * n)
        .reshape(&[m, n])
        .sync_on(&stream)?;
    let y = api::zeros::<f32>(&[m, n])
        .sync_on(&stream)?
        .partition([bm, bn]);
    let y_host: Vec<f32> = softmax(y, x)
        .generics(vec![bm.to_string(), bn.to_string(), n.to_string()])
        .first()
        .unpartition()
        .to_host_vec()
        .sync_on(&stream)?;
    let denom: f64 = (0..n).map(|i| (i as f64 - (n - 1) as f64).exp()).sum();
    for row in y_host.chunks_exact(n) {
        for (j, &actual) in row.iter().enumerate() {
            let expected = (j as f64 - (n - 1) as f64).exp() / denom;
            assert!((f64::from(actual) - expected).abs() < 1e-6);
        }
    }
    println!("Softmax matched the reference on {m} rows of {n} columns");
    Ok(())
}
