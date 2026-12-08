/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Run a small fused FP32 layer: ReLU((X @ W0) @ w1).

use cutile::prelude::*;
use cutile_kernels::cutile::linalg::kernels::small_mlp;

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("mlp", 0)? {
        return Ok(());
    }
    let stream = Context::new(0)?.new_stream()?;
    let dim = 16;
    let rows_per_block = 4;
    let data = api::arange::<f32>(dim * dim)
        .reshape(&[dim, dim])
        .sync_on(&stream)?;
    let w0 = api::randn(0.0f32, 1.0, [dim, dim], Some(7)).sync_on(&stream)?;
    let w1 = api::randn(0.0f32, 1.0, [dim], Some(13)).sync_on(&stream)?;
    let out = api::zeros::<f32>(&[dim])
        .sync_on(&stream)?
        .partition([rows_per_block]);
    let actual = small_mlp(out, &data, &w0, &w1)
        .generics(vec![rows_per_block.to_string(), dim.to_string()])
        .first()
        .unpartition()
        .to_host_vec()
        .sync_on(&stream)?;

    let w0 = w0.to_host_vec().sync_on(&stream)?;
    let w1 = w1.to_host_vec().sync_on(&stream)?;
    for (row, &got) in actual.iter().enumerate() {
        let dot = (0..dim)
            .map(|j| {
                let hidden: f64 = (0..dim)
                    .map(|k| (row * dim + k) as f64 * f64::from(w0[k * dim + j]))
                    .sum();
                hidden * f64::from(w1[j])
            })
            .sum::<f64>();
        let want = dot.max(0.0);
        assert!((f64::from(got) - want).abs() <= 0.01 + 1e-4 * want.abs());
    }
    println!("All {dim} MLP outputs matched the reference");
    Ok(())
}
