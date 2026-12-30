/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cutile::cuda_core::Stream;
use cutile::half::f16;
use cutile::prelude::*;
use cutile_kernels::tileir::attention::{flash_attn_causal_f16, flash_attn_causal_seq_f16};
use cutile_kernels::tileir::attention_scheduled::{
    fmha_prefill_gqa_lpt, fmha_prefill_gqa_lpt_split, fmha_prefill_gqa_lpt_split_strided,
    fmha_prefill_gqa_lpt_strided, prefill_splitk_reduce_merge,
};
use cutile_kernels::tileir::norms_decode::rms_norm_persistent_f16;

fn on_test_thread(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(32_000_000)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

fn upload(values: &[f16], shape: &[usize], stream: &Arc<Stream>) -> Tensor<f16> {
    api::copy_host_vec_to_device(&Arc::new(values.to_vec()))
        .reshape(shape)
        .sync_on(stream)
        .unwrap()
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn mixed_precision_gemm_with_dynamic_output_dimensions() {
    use cutile_kernels::cutile::linalg::kernels::gemm;

    on_test_thread(|| {
        let (m, n, k) = (64, 64, 16);
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let a: Vec<_> = (0..m * k)
            .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) / 8.0))
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| f16::from_f32(((i % 17) as f32 - 8.0) / 16.0))
            .collect();
        let x = upload(&a, &[m, k], &stream);
        let y = upload(&b, &[k, n], &stream);
        let out = api::zeros::<f32>(&[m, n]).sync_on(&stream).unwrap();
        let values = gemm(out.partition([16, 32]), &x, &y)
            .generics(
                ["f32", "f16", "16", "32", "16", "-1", "-1", "16", "0"]
                    .map(str::to_owned)
                    .to_vec(),
            )
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        assert_eq!(values.len(), m * n);
        for (i, &got) in values.iter().enumerate() {
            let expected: f32 = (0..k)
                .map(|p| a[i / n * k + p].to_f32() * b[p * n + i % n].to_f32())
                .sum();
            // These dyadic products and their sums are exactly representable in FP32.
            assert_eq!(got, expected, "element {i}");
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn matvec_overwrites_reused_projection_buffers() {
    use cutile_kernels::cutile::linalg::kernels::matvec;

    on_test_thread(|| {
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let weights = api::arange::<f32>(4 * 16)
            .reshape(&[4, 16])
            .sync_on(&stream)
            .unwrap();
        let x = api::ones::<f32>(&[1, 16]).sync_on(&stream).unwrap();
        let mut out = api::full(f32::NAN, &[4]).sync_on(&stream).unwrap();
        let graph = CudaGraph::scope(&stream, |scope| {
            scope.record(
                matvec((&mut out).partition([2]), &x, &weights)
                    .generics(["2", "8", "16"].map(str::to_owned).to_vec()),
            )?;
            Ok(())
        })
        .unwrap();
        for _ in 0..2 {
            graph.launch().sync_on(&stream).unwrap();
            let values = out.dup().to_host_vec().sync_on(&stream).unwrap();
            assert_eq!(values, [120.0, 376.0, 632.0, 888.0]);
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn saxpy_preserves_f64_precision() {
    use cutile_kernels::cutile::pointwise::vector_ops::saxpy;

    on_test_thread(|| {
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let x = api::ones::<f64>(&[4, 8]).sync_on(&stream).unwrap();
        let y = api::ones::<f64>(&[4, 8]).sync_on(&stream).unwrap();
        let a = 2.0_f64.powi(-40);
        let result = saxpy(y.partition([1, 8]), a, &x)
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        assert_eq!(result, vec![1.0 + a; 32]);
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn query_grid_attention_masks_partial_rows_and_keys() {
    use cutile_kernels::cutile::attention_f32::kernels::fmha_query_grid;

    on_test_thread(|| {
        const HEADS: usize = 2;
        const Q_LEN: usize = 17;
        const K_LEN: usize = 19;
        const D: usize = 16;
        const PREFIX: usize = 3;
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let query_shape = [Q_LEN, HEADS, D];
        let kv_shape = [HEADS, K_LEN, D];
        let q = api::zeros::<f32>(&query_shape).sync_on(&stream).unwrap();
        let k = api::zeros::<f32>(&kv_shape).sync_on(&stream).unwrap();
        // Equal logits make the answer the average of the visible values.
        let values = (0..HEADS * K_LEN * D).map(|i| i as f32).collect();
        let v = api::copy_host_vec_to_device(&Arc::new(values))
            .reshape(&kv_shape)
            .sync_on(&stream)
            .unwrap();
        let output = api::full(f32::NAN, &query_shape)
            .sync_on(&stream)
            .unwrap()
            .partition([16, 1, D]);
        let (output, ..) = fmha_query_grid(output, q, k, v, 1.0, PREFIX as i32)
            .generics([16, 16, D, K_LEN, 1].map(|v| v.to_string()).to_vec())
            .sync_on(&stream)
            .unwrap();
        let actual = output.unpartition().to_host_vec().sync_on(&stream).unwrap();
        for (i, value) in actual.into_iter().enumerate() {
            let row = i / (HEADS * D);
            let head = (i / D) % HEADS;
            let last_key = (row + PREFIX).min(K_LEN - 1);
            let expected = (head * K_LEN * D + i % D) as f32 + (last_key * D) as f32 / 2.0;
            assert!(
                (value - expected).abs() < 1e-3,
                "at {i}: {value} != {expected}"
            );
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn prefill_matches_cpu_with_reserved_cache_strides_and_empty_splits() {
    on_test_thread(|| {
        const BM: usize = 16;
        const BN: usize = 32;
        const D: usize = 64;
        const GROUP: usize = 2;
        const HEAD_GROUPS: usize = 3;
        const Q_HEADS: usize = GROUP * HEAD_GROUPS;
        const Q_LEN: usize = 33;
        const SPLITS: usize = 4;
        const M_EFF: usize = BM * GROUP;
        const NS_M: usize = SPLITS * M_EFF;
        const BLOCKS: usize = Q_LEN.div_ceil(BM);
        const TILES: usize = BLOCKS * HEAD_GROUPS;
        const SWIZZLE: usize = 2;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        let values = |len, offset| {
            (0..len)
                .map(|i| f16::from_f32(((i * 17 + offset) % 41) as f32 / 41.0 - 0.5))
                .collect::<Vec<_>>()
        };
        let q_host = values(Q_LEN * Q_HEADS * D, 3);
        let q = upload(&q_host, &[Q_LEN, Q_HEADS, D], &stream);
        // Nonzero query_start covers cached-prefix prefill. The two KV lengths
        // exercise both masked tail loads and the EVEN_K specialization.
        for (kv_len, query_start, k_capacity, v_capacity) in [
            (40usize, 7usize, 40usize, 40usize),
            (64, 31, 64, 64),
            (40, 7, 96, 128),
            (64, 31, 128, 96),
        ] {
            let k_host = values(HEAD_GROUPS * kv_len * D, 9);
            let v_host = values(HEAD_GROUPS * kv_len * D, 21);
            // Distinct nonzero padding makes a mistaken active-length head
            // stride observable numerically even when it stays in bounds.
            let padded = |active: &[f16], capacity, fill| {
                let mut storage = vec![f16::from_f32(fill); HEAD_GROUPS * capacity * D];
                for head in 0..HEAD_GROUPS {
                    storage[head * capacity * D..head * capacity * D + kv_len * D]
                        .copy_from_slice(&active[head * kv_len * D..(head + 1) * kv_len * D]);
                }
                storage
            };
            let k = upload(
                &padded(&k_host, k_capacity, 4.0),
                &[HEAD_GROUPS, k_capacity, D],
                &stream,
            );
            let v = upload(
                &padded(&v_host, v_capacity, -4.0),
                &[HEAD_GROUPS, v_capacity, D],
                &stream,
            );
            let mut reference = vec![0.0f32; q_host.len()];
            for row in 0..Q_LEN {
                for head in 0..Q_HEADS {
                    let kv_head = head / GROUP;
                    let visible = (query_start + row + 1).min(kv_len);
                    let scores = (0..visible)
                        .map(|key| {
                            (0..D)
                                .map(|d| {
                                    q_host[(row * Q_HEADS + head) * D + d].to_f32()
                                        * k_host[(kv_head * kv_len + key) * D + d].to_f32()
                                })
                                .sum::<f32>()
                                * scale
                        })
                        .collect::<Vec<_>>();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                    let sum: f32 = weights.iter().sum();
                    for d in 0..D {
                        reference[(row * Q_HEADS + head) * D + d] = weights
                            .iter()
                            .enumerate()
                            .map(|(key, w)| w * v_host[(kv_head * kv_len + key) * D + d].to_f32())
                            .sum::<f32>()
                            / sum;
                    }
                }
            }
            // Both FP16 fallbacks use this KV layout. Only the Q/output axes
            // change. Exercise a partial query tile and a nonzero KV prefix.
            let q_by_head: Vec<_> = (0..Q_HEADS)
                .flat_map(|h| (0..Q_LEN).map(move |row| row * Q_HEADS + h))
                .flat_map(|i| q_host[i * D..(i + 1) * D].iter().copied())
                .collect();
            let q_by_head = upload(&q_by_head, &[Q_HEADS, Q_LEN, D], &stream);
            for sequence_major in [true, false] {
                let shape = if sequence_major {
                    [Q_LEN, Q_HEADS, D]
                } else {
                    [Q_HEADS, Q_LEN, D]
                };
                let mut output = api::full(f16::NAN, &shape).sync_on(&stream).unwrap();
                let tiles = [BM, BN, D].map(|n| n.to_string()).to_vec();
                // SAFETY: the query and output layouts match each entry, K/V
                // contain kv_len active rows, and the output has exclusive storage.
                unsafe {
                    if sequence_major {
                        flash_attn_causal_seq_f16(
                            &q,
                            &k,
                            &v,
                            (&mut output).partition([BM, 1, D]),
                            scale,
                            GROUP as i32,
                            kv_len as i32,
                            query_start as i32,
                        )
                        .generics(tiles)
                        .sync_on(&stream)
                        .unwrap();
                    } else {
                        flash_attn_causal_f16(
                            &q_by_head,
                            &k,
                            &v,
                            (&mut output).partition([1, BM, D]),
                            scale,
                            GROUP as i32,
                            kv_len as i32,
                            query_start as i32,
                        )
                        .generics(tiles)
                        .sync_on(&stream)
                        .unwrap();
                    }
                }
                let actual = output.to_host_vec().sync_on(&stream).unwrap();
                for (row_head, expected) in reference.as_chunks::<D>().0.iter().enumerate() {
                    let head_row = (row_head % Q_HEADS) * Q_LEN + row_head / Q_HEADS;
                    let offset = if sequence_major { row_head } else { head_row } * D;
                    for (&got, &want) in actual[offset..offset + D].iter().zip(expected) {
                        assert!((got.to_f32() - want).abs() < 0.002,
                            "attention layout sequence_major={sequence_major}, row/head={row_head}: {got} vs {want}");
                    }
                }
            }
            for schedule in 0..=3 {
                let direct = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                    .sync_on(&stream)
                    .unwrap();
                // SAFETY: each cache has its declared physical head stride and
                // at least kv_len active rows. Owners outlive the synchronized
                // launch; Q/output are contiguous, aligned and nonoverlapping.
                unsafe {
                    fmha_prefill_gqa_lpt_strided(
                        q.device_pointer(),
                        k.device_pointer(),
                        v.device_pointer(),
                        direct.device_pointer(),
                        value(scale),
                        value(GROUP as i32),
                        value(Q_LEN as i32),
                        value(kv_len as i32),
                        value((k_capacity * D) as i32),
                        value((v_capacity * D) as i32),
                        value(query_start as i32),
                        value(BLOCKS as i32),
                        value(HEAD_GROUPS as i32),
                        value(SWIZZLE as i32),
                        value((HEAD_GROUPS / SWIZZLE) as i32),
                        value((HEAD_GROUPS % SWIZZLE) as i32),
                    )
                }
                .generics(
                    [
                        BM,
                        BN,
                        D,
                        GROUP,
                        M_EFF,
                        1,
                        usize::from(kv_len % BN == 0),
                        1,
                        schedule,
                        schedule % 2,
                    ]
                    .map(|v| v.to_string())
                    .to_vec(),
                )
                .grid(((TILES + 1) as u32, 1, 1))
                .sync_on(&stream)
                .unwrap();
                let direct_values = direct.to_host_vec().sync_on(&stream).unwrap();
                for (index, (actual, expected)) in direct_values.iter().zip(&reference).enumerate()
                {
                    let actual = actual.to_f32();
                    assert!(actual.is_finite() && (actual - expected).abs() < 0.002,
                        "direct schedule={schedule}, kv_len={kv_len}, capacity={k_capacity}/{v_capacity}, index={index}: {actual} != {expected}");
                }
                if k_capacity == kv_len && v_capacity == kv_len {
                    let contiguous = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                        .sync_on(&stream)
                        .unwrap();
                    // SAFETY: this fixture uses the original contiguous ABI;
                    // the same ownership, shape and ordering contracts apply.
                    unsafe {
                        fmha_prefill_gqa_lpt(
                            q.device_pointer(),
                            k.device_pointer(),
                            v.device_pointer(),
                            contiguous.device_pointer(),
                            value(scale),
                            value(GROUP as i32),
                            value(Q_LEN as i32),
                            value(kv_len as i32),
                            value(query_start as i32),
                            value(BLOCKS as i32),
                            value(HEAD_GROUPS as i32),
                            value(SWIZZLE as i32),
                            value((HEAD_GROUPS / SWIZZLE) as i32),
                            value((HEAD_GROUPS % SWIZZLE) as i32),
                        )
                    }
                    .generics(
                        [
                            BM,
                            BN,
                            D,
                            GROUP,
                            M_EFF,
                            1,
                            usize::from(kv_len % BN == 0),
                            1,
                            schedule,
                            schedule % 2,
                        ]
                        .map(|v| v.to_string())
                        .to_vec(),
                    )
                    .grid(((TILES + 1) as u32, 1, 1))
                    .sync_on(&stream)
                    .unwrap();
                    let contiguous_values = contiguous.to_host_vec().sync_on(&stream).unwrap();
                    for (actual, expected) in contiguous_values.iter().zip(&reference) {
                        assert!(actual.is_finite() && (actual.to_f32() - expected).abs() < 0.002);
                    }
                }

                let partial = api::zeros::<f16>(&[TILES, NS_M, D])
                    .sync_on(&stream)
                    .unwrap();
                let lse = api::zeros::<f32>(&[TILES, NS_M]).sync_on(&stream).unwrap();
                let out = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                    .sync_on(&stream)
                    .unwrap();
                // SAFETY: CUDA allocations satisfy the alignment assumptions;
                // all shapes, strides, specialization constants and scratch sizes
                // match the entry contracts. Buffers remain alive and distinct,
                // and synchronous same-stream launches order producer and merge.
                if k_capacity == kv_len && v_capacity == kv_len {
                    unsafe {
                        fmha_prefill_gqa_lpt_split(
                            q.device_pointer(),
                            k.device_pointer(),
                            v.device_pointer(),
                            partial.device_pointer(),
                            lse.device_pointer(),
                            value(scale),
                            value(GROUP as i32),
                            value(Q_LEN as i32),
                            value(kv_len as i32),
                            value(query_start as i32),
                            value(BLOCKS as i32),
                            value(HEAD_GROUPS as i32),
                            value(SWIZZLE as i32),
                            value((HEAD_GROUPS / SWIZZLE) as i32),
                            value((HEAD_GROUPS % SWIZZLE) as i32),
                        )
                    }
                    .generics(
                        [
                            BM,
                            BN,
                            D,
                            GROUP,
                            M_EFF,
                            usize::from(kv_len % BN == 0),
                            SPLITS,
                            NS_M,
                            1,
                            schedule,
                        ]
                        .map(|v| v.to_string())
                        .to_vec(),
                    )
                    // One extra CTA verifies the guard replacing Grout's early return.
                    .grid(((TILES + 1) as u32, SPLITS as u32, 1))
                    .sync_on(&stream)
                    .unwrap();
                } else {
                    unsafe {
                        fmha_prefill_gqa_lpt_split_strided(
                            q.device_pointer(),
                            k.device_pointer(),
                            v.device_pointer(),
                            partial.device_pointer(),
                            lse.device_pointer(),
                            value(scale),
                            value(GROUP as i32),
                            value(Q_LEN as i32),
                            value(kv_len as i32),
                            value((k_capacity * D) as i32),
                            value((v_capacity * D) as i32),
                            value(query_start as i32),
                            value(BLOCKS as i32),
                            value(HEAD_GROUPS as i32),
                            value(SWIZZLE as i32),
                            value((HEAD_GROUPS / SWIZZLE) as i32),
                            value((HEAD_GROUPS % SWIZZLE) as i32),
                        )
                    }
                    .generics(
                        [
                            BM,
                            BN,
                            D,
                            GROUP,
                            M_EFF,
                            usize::from(kv_len % BN == 0),
                            SPLITS,
                            NS_M,
                            1,
                            schedule,
                        ]
                        .map(|v| v.to_string())
                        .to_vec(),
                    )
                    // One extra CTA verifies the guard replacing Grout's early return.
                    .grid(((TILES + 1) as u32, SPLITS as u32, 1))
                    .sync_on(&stream)
                    .unwrap();
                }
                // SAFETY: the matching producer completed above; merge writes
                // each output element once, with two nonoverlapping D chunks.
                unsafe {
                    prefill_splitk_reduce_merge(
                        partial.device_pointer(),
                        lse.device_pointer(),
                        out.device_pointer(),
                        value(Q_LEN as i32),
                        value(BLOCKS as i32),
                        value(HEAD_GROUPS as i32),
                        value(SWIZZLE as i32),
                        value((HEAD_GROUPS / SWIZZLE) as i32),
                        value((HEAD_GROUPS % SWIZZLE) as i32),
                    )
                }
                .generics(
                    [BM, GROUP, D, M_EFF, 32, SPLITS, NS_M, schedule, 1]
                        .map(|v| v.to_string())
                        .to_vec(),
                )
                .grid(((TILES + 1) as u32, (D / 32) as u32, 1))
                .sync_on(&stream)
                .unwrap();
                let actual = out.to_host_vec().sync_on(&stream).unwrap();
                for (index, (actual, expected)) in actual.iter().zip(&reference).enumerate() {
                    let actual = actual.to_f32();
                    assert!(actual.is_finite() && (actual - expected).abs() < 0.002,
                        "split schedule={schedule}, kv_len={kv_len}, capacity={k_capacity}/{v_capacity}, index={index}: {actual} != {expected}");
                }
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn persistent_rmsnorm_matches_cpu_across_grid_strides() {
    on_test_thread(|| {
        const N: usize = 64;
        const ROWS: usize = 7;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let x_host = (0..ROWS * N)
            .map(|i| f16::from_f32((i % 19) as f32 / 8.0 - 1.0))
            .collect::<Vec<_>>();
        let w_host = (0..N)
            .map(|i| f16::from_f32(0.5 + (i % 7) as f32 / 16.0))
            .collect::<Vec<_>>();
        let x = upload(&x_host, &[ROWS, N], &stream);
        let w = upload(&w_host, &[N], &stream);
        for blocks in [1, 3, 10] {
            let out = api::full(f16::NAN, &[ROWS, N]).sync_on(&stream).unwrap();
            // SAFETY: allocations are aligned and disjoint, strides are multiples
            // of 16, N is divisible by 32, and all buffers outlive the launch.
            unsafe {
                rms_norm_persistent_f16(
                    x.device_pointer(),
                    value(ROWS as i32),
                    value(N as i32),
                    w.device_pointer(),
                    out.device_pointer(),
                    value(N as i32),
                    value(1e-5f32),
                )
            }
            .generics(vec![N.to_string(), "32".into()])
            .grid((blocks, 1, 1))
            .sync_on(&stream)
            .unwrap();
            let actual = out.to_host_vec().sync_on(&stream).unwrap();
            for row in 0..ROWS {
                let rms = (x_host[row * N..(row + 1) * N]
                    .iter()
                    .map(|x| x.to_f32().powi(2))
                    .sum::<f32>()
                    / N as f32
                    + 1e-5)
                    .sqrt();
                for d in 0..N {
                    let expected = x_host[row * N + d].to_f32() / rms * w_host[d].to_f32();
                    let actual = actual[row * N + d].to_f32();
                    assert!(
                        actual.is_finite() && (actual - expected).abs() < 0.002,
                        "blocks={blocks}, row={row}, d={d}: {actual} != {expected}"
                    );
                }
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn batch_matmul_includes_partial_k_panel() {
    use cutile_kernels::cutile::linalg::kernels::batch_matmul;

    on_test_thread(|| {
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let batch = 2;
        for (m, n, k) in [
            (17, 13, 19),
            (16, 16, 19),
            (17, 16, 16),
            (16, 13, 16),
            (5, 3, 1),
        ] {
            let mut a = vec![0f32; batch * m * k];
            let mut b = vec![0f32; batch * k * n];
            for i in 0..batch * m {
                a[i * k + k - 1] = i as f32 - 7.0;
            }
            for g in 0..batch {
                for j in 0..n {
                    b[(g * k + k - 1) * n + j] = (g + j + 1) as f32;
                }
            }
            let x = api::copy_host_vec_to_device(&Arc::new(a))
                .reshape(&[batch, m, k])
                .sync_on(&stream)
                .unwrap();
            let y = api::copy_host_vec_to_device(&Arc::new(b))
                .reshape(&[batch, k, n])
                .sync_on(&stream)
                .unwrap();
            let output = api::full(f32::NAN, &[batch, m, n])
                .sync_on(&stream)
                .unwrap();
            let got = batch_matmul(output.partition([1, 16, 16]), &x, &y)
                .generics(vec![
                    "f32".into(),
                    "16".into(),
                    "16".into(),
                    "16".into(),
                    k.to_string(),
                ])
                .first()
                .unpartition()
                .to_host_vec()
                .sync_on(&stream)
                .unwrap();
            for (i, row) in got.chunks_exact(n).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    assert_eq!(value, (i as f32 - 7.0) * (i / m + j + 1) as f32);
                }
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn row_reductions_exclude_padding() {
    use cutile_kernels::cutile::rowwise::kernels::{rms_norm, softmax};

    on_test_thread(|| {
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let (rows, n) = (5, 7);
        let mut data: Vec<f32> = (0..rows * n)
            .map(|i| -17.0 + (i % 11) as f32 * 0.25)
            .collect();
        // Exercise the max subtraction and normalization with extreme logits.
        data[..n].copy_from_slice(&[-1000.0, 1000.0, 999.75, 500.0, 0.0, -1.0, 1000.0]);
        let weights: Vec<f32> = (0..n).map(|i| 0.25 + i as f32).collect();
        let x = api::copy_host_vec_to_device(&Arc::new(data.clone()))
            .reshape(&[rows, n])
            .sync_on(&stream)
            .unwrap();
        let w = api::copy_host_vec_to_device(&Arc::new(weights.clone()))
            .sync_on(&stream)
            .unwrap();
        let out = || {
            api::full(f32::NAN, &[rows, n])
                .sync_on(&stream)
                .unwrap()
                .partition([2, 8])
        };
        let genargs = vec!["2".into(), "8".into(), n.to_string()];
        let prob = softmax(out(), &x)
            .generics(genargs.clone())
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        let rms = rms_norm(out(), &x, &w, 1e-5)
            .generics(genargs)
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        for (i, row) in data.chunks_exact(n).enumerate() {
            let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum: f64 = row.iter().map(|&x| (f64::from(x) - max).exp()).sum();
            let scale = (row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / n as f64 + 1e-5)
                .sqrt()
                .recip();
            for (j, &x) in row.iter().enumerate() {
                assert!(
                    (f64::from(prob[i * n + j]) - (f64::from(x) - max).exp() / sum).abs() < 1e-6
                );
                assert!(
                    (f64::from(rms[i * n + j]) - f64::from(x) * scale * f64::from(weights[j]))
                        .abs()
                        < 1e-5
                );
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn rope_f16_rotates_each_head_row_in_place() {
    use cutile_kernels::cutile::positional::rope_f16;

    on_test_thread(|| {
        const HEADS: usize = 4;
        const D: usize = 64;
        const HALF_D: usize = D / 2;
        const POS: usize = 5;
        let stream = Context::new(0).unwrap().new_stream().unwrap();
        let inv_freq_h: Vec<f32> = (0..HALF_D)
            .map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / D as f32))
            .collect();
        let x_h: Vec<f16> = (0..HEADS * D)
            .map(|i| f16::from_f32(((i * 17 + 29) % 41) as f32 / 41.0 - 0.5))
            .collect();
        let inv_freq = api::copy_host_vec_to_device(&Arc::new(inv_freq_h.clone()))
            .sync_on(&stream)
            .unwrap();
        let mut x = upload(&x_h, &[HEADS, D], &stream);
        rope_f16((&mut x).partition([1, D]), &inv_freq, value(POS as i32))
            .generics(vec![D.to_string(), HALF_D.to_string()])
            .sync_on(&stream)
            .unwrap();
        let actual = x.to_host_vec().sync_on(&stream).unwrap();
        for head in 0..HEADS {
            for i in 0..HALF_D {
                let theta = POS as f32 * inv_freq_h[i];
                let (s, c) = theta.sin_cos();
                let lo = x_h[head * D + i].to_f32();
                let hi = x_h[head * D + HALF_D + i].to_f32();
                let exp_lo = lo * c - hi * s;
                let exp_hi = hi * c + lo * s;
                let act_lo = actual[head * D + i].to_f32();
                let act_hi = actual[head * D + HALF_D + i].to_f32();
                assert!(
                    act_lo.is_finite() && (act_lo - exp_lo).abs() < 0.003,
                    "head={head}, i={i} lo: {act_lo} != {exp_lo}"
                );
                assert!(
                    act_hi.is_finite() && (act_hi - exp_hi).abs() < 0.003,
                    "head={head}, i={i} hi: {act_hi} != {exp_hi}"
                );
            }
        }
    });
}
