/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cuda_async::device_operation::DeviceOp;
use cuda_core::Context;
use cutile::api::{randn, zeros};
use cutile::error::Error;
use cutile::tensor::{IntoPartition, ToHostVec};
use cutile::tile_kernel::TileKernel;

use cutile_kernels::cutile::attention_f32::kernels::{fmha, fmha_query_grid};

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
    causal: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; bsz * hsz * m * dsz];
    let mut scores = vec![0.0f32; m];
    let query_group_size = hsz / hkv;
    let query_index = |b, h, i, d| {
        if hsz == hkv {
            ((i * bsz * hsz + b * hsz + h) * dsz) + d
        } else {
            idx4(b, h, i, d, bsz, hsz, m, dsz)
        }
    };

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
                        dot +=
                            q[query_index(b, h, i, dd)] * k[idx4(b, kv_h, j, dd, bsz, hkv, m, dsz)];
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
                    out[query_index(b, h, i, dd)] = val;
                }
            }
        }
    }

    out
}

fn run_attention_fmha(causal: bool, seq_len: usize, heads_kv: usize) -> Result<(), Error> {
    let device = Context::new(0)?;
    let stream = device.new_stream()?;

    let (batch, heads) = (2, 8);
    let equal_heads = heads == heads_kv;
    let (bm, bn, head_dim) = if equal_heads {
        (32, 16, 64)
    } else {
        (16, 32, 32)
    };
    let input_pos = if causal { 5i32 } else { 0i32 };
    let qk_scale = 1.0 / f32::sqrt(head_dim as f32);
    let group = heads / heads_kv;
    // Adjacent blocks of the equal-head grid reuse K/V for one head.
    let q_shape = if equal_heads {
        [seq_len, batch * heads, head_dim]
    } else {
        [batch * heads_kv, group, seq_len * head_dim]
    };
    let kv_shape = [batch * heads_kv, seq_len, head_dim];
    let q = randn(0.0f32, 1.0, q_shape, Some(7)).sync_on(&stream)?;
    let k = randn(0.0f32, 1.0, kv_shape, Some(11)).sync_on(&stream)?;
    let v = randn(0.0f32, 1.0, kv_shape, Some(13)).sync_on(&stream)?;
    let out = zeros::<f32>(&q_shape).sync_on(&stream)?;
    let mask = usize::from(causal);
    let out = if equal_heads {
        fmha_query_grid(
            out.partition([bm, 1, head_dim]),
            &q,
            &k,
            &v,
            qk_scale,
            input_pos,
        )
        .generics(
            [bm, bn, head_dim, seq_len, mask]
                .map(|n| n.to_string())
                .to_vec(),
        )
        .sync_on(&stream)?
        .0
    } else {
        let width = bm * head_dim;
        fmha(
            out.partition([1, 1, width]),
            &q,
            &k,
            &v,
            qk_scale,
            input_pos,
        )
        .generics(
            [bm, bn, head_dim, seq_len, width, mask]
                .map(|n| n.to_string())
                .to_vec(),
        )
        .sync_on(&stream)?
        .0
    };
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
        "attention ({}, {heads_kv} KV heads) passed: shape=[{}, {}, {}, {}]",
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
        for heads_kv in [4, 8] {
            run_attention_fmha(false, seq_len, heads_kv)?;
            run_attention_fmha(true, seq_len, heads_kv)?;
        }
    }
    Ok(())
}
