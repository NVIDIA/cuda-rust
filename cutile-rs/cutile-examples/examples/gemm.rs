/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cutile::prelude::*;
use cutile_kernels::cutile::linalg::kernels::gemm;

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("gemm", 0)? {
        return Ok(());
    }
    let device = Context::new(0)?;
    let stream = device.new_stream()?;
    let (m, n, k) = (256usize, 256usize, 256usize);
    let (bm, bn, bk) = if device.compute_capability()? == (10, 0) {
        (16, 32, 16)
    } else {
        (32, 64, 16)
    };
    let x = api::ones::<f32>(&[m, k]).sync_on(&stream)?;
    let y = api::ones::<f32>(&[k, n]).sync_on(&stream)?;
    let z = api::ones::<f32>(&[m, n])
        .sync_on(&stream)?
        .partition([bm, bn]);
    let grid = z.grid()?;
    let values = gemm(z, &x, &y)
        .generics(vec![
            "f32".into(),
            "f32".into(),
            bm.to_string(),
            bn.to_string(),
            bk.to_string(),
            m.to_string(),
            n.to_string(),
            k.to_string(),
            "1".into(),
        ])
        .const_grid(grid)
        .first()
        .unpartition()
        .to_host_vec()
        .sync_on(&stream)?;
    assert!(values.iter().all(|&value| value == (k + 1) as f32));
    println!("GEMM matched C + A @ B over all {m} by {n} outputs");
    Ok(())
}
