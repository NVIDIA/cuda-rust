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

use cutile_kernels::cutile::attention_f32::kernels::fmha;

#[allow(clippy::too_many_arguments)]
fn idx4(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    _bsz: usize,
    hsz: usize,
    m: usize,
    dsz: usize,
) -> usize {
    (((a * hsz + b) * m + c) * dsz) + d
}

#[allow(clippy::too_many_arguments)]
fn fmha_ref_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bsz: usize,
    hsz: usize,
    hkv: usize,
    m: usize,
    dsz: usize,
    qk_scale: f32,
    input_pos: usize,
    query_group_size: usize,
    causal: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; bsz * hsz * m * dsz];
    let mut scores = vec![0.0f32; m];

    for b in 0..bsz {
        for h in 0..hsz {
            let kv_h = h / query_group_size;
            debug_assert!(kv_h < hkv);
            for i in 0..m {
                let mut max_logit = f32::NEG_INFINITY;
                for (j, score) in scores.iter_mut().enumerate().take(m) {
                    if causal && j > i + input_pos {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for dd in 0..dsz {
                        dot += q[idx4(b, h, i, dd, bsz, hsz, m, dsz)]
                            * k[idx4(b, kv_h, j, dd, bsz, hkv, m, dsz)];
                    }
                    *score = dot * qk_scale;
                    max_logit = max_logit.max(*score);
                }

                let mut denom = 0.0f32;
                for score in scores.iter_mut().take(m) {
                    *score = (*score - max_logit).exp();
                    denom += *score;
                }

                for dd in 0..dsz {
                    let mut val = 0.0f32;
                    for (j, score) in scores.iter().enumerate().take(m) {
                        let p = *score / denom;
                        val += p * v[idx4(b, kv_h, j, dd, bsz, hkv, m, dsz)];
                    }
                    out[idx4(b, h, i, dd, bsz, hsz, m, dsz)] = val;
                }
            }
        }
    }

    out
}

fn run_attention_fmha(causal: bool, seq_len: usize) -> Result<(), Error> {
    let device = Context::new(0)?;
    let stream = device.new_stream()?;

    let (batch, heads, heads_kv, head_dim) = (2usize, 8usize, 4usize, 32usize);
    let (bm, bn) = (16, 32);
    let input_pos = if causal { 5i32 } else { 0i32 };
    let qk_scale = 1.0 / f32::sqrt(head_dim as f32);
    let group = heads / heads_kv;
    let q_shape = [batch * heads_kv, group, seq_len * head_dim];
    let kv_shape = [batch * heads_kv, seq_len, head_dim];
    let q: Arc<Tensor<f32>> = randn(0.0, 1.0, q_shape, Some(7)).sync_on(&stream)?.into();
    let k: Arc<Tensor<f32>> = randn(0.0, 1.0, kv_shape, Some(11)).sync_on(&stream)?.into();
    let v: Arc<Tensor<f32>> = randn(0.0, 1.0, kv_shape, Some(13)).sync_on(&stream)?.into();
    let out: Partition<Tensor<f32>> =
        zeros(&q_shape)
            .sync_on(&stream)?
            .partition([1, 1, bm * head_dim]);
    let generics = vec![
        bm.to_string(),
        bn.to_string(),
        head_dim.to_string(),
        seq_len.to_string(),
        (bm * head_dim).to_string(),
        i32::from(causal).to_string(),
    ];
    let (out, ..) = fmha(out, q.clone(), k.clone(), v.clone(), qk_scale, input_pos)
        .generics(generics)
        .sync_on(&stream)?;
    let out_host: Vec<f32> = out.unpartition().to_host_vec().sync_on(&stream)?;
    let q_host: Vec<f32> = q.to_host_vec().sync_on(&stream)?;
    let k_host: Vec<f32> = k.to_host_vec().sync_on(&stream)?;
    let v_host: Vec<f32> = v.to_host_vec().sync_on(&stream)?;
    let ref_host: Vec<f32> = fmha_ref_cpu(
        &q_host,
        &k_host,
        &v_host,
        batch,
        heads,
        heads_kv,
        seq_len,
        head_dim,
        qk_scale,
        input_pos as usize,
        group,
        causal,
    );

    let atol = 2e-3f32;
    let rtol = 2e-3f32;
    assert_eq!(out_host.len(), ref_host.len());
    for (i, (&got, &expected)) in out_host.iter().zip(&ref_host).enumerate() {
        assert!(
            (got - expected).abs() <= atol + rtol * expected.abs(),
            "attention mismatch at {i}: got {got}, expected {expected} (causal={causal}, sequence={seq_len})"
        );
    }

    println!(
        "attention_fmha ({}) check passed: shape=[{}, {}, {}, {}]",
        if causal { "causal" } else { "non-causal" },
        batch,
        heads,
        seq_len,
        head_dim
    );
    Ok(())
}

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("flash_attention", 0)? {
        return Ok(());
    }

    for seq_len in [64, 73] {
        run_attention_fmha(false, seq_len)?;
        run_attention_fmha(true, seq_len)?;
    }
    Ok(())
}
