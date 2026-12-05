/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! FP32 online-softmax attention with grouped heads and an optional causal mask.

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Q and output use `[B*KV_HEADS, GROUP, Q_LEN*D]`. K and V use `[B*KV_HEADS, N, D]`.
    /// Partition output by `[1, 1, BM*D]`. Each block owns rows from exactly one query head.
    /// For head dimension 64 and sequence length 1024, include `(BM, BN) = (32, 16)`
    /// when tuning. The query and key tile sizes can be chosen independently.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 2,),
        ),
    )]
    pub fn fmha<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const N: i32,
        const QEL: i32,
        const CAUSAL: i32,
    >(
        out: &mut Tensor<f32, { [1, 1, QEL] }>,
        q: &Tensor<f32, { [-1, -1, -1] }>,
        k: &Tensor<f32, { [-1, N, D] }>,
        v: &Tensor<f32, { [-1, N, D] }>,
        qk_scale: f32,
        input_pos: i32,
    ) {
        let pid = get_tile_block_id();
        let tq = q.load_like(out).reshape(shape![BM, D]);
        let result =
            attention_rows::<BM, BN, D, N, CAUSAL>(tq, k, v, pid.2, pid.0, qk_scale, input_pos);
        out.store(result.reshape(shape![1, 1, QEL]));
    }

    /// Equal-head attention with neighboring blocks processing query rows of the same head.
    /// Q and output use `[Q_LEN, B*HEADS, D]`, partitioned by `[BM, 1, D]`.
    /// K and V use `[B*HEADS, N, D]`. A strided view can express this grid over
    /// ordinary head-major Q and output buffers without moving their data.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 1,),
        ),
    )]
    pub fn fmha_query_grid<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const N: i32,
        const CAUSAL: i32,
    >(
        out: &mut Tensor<f32, { [BM, 1, D] }>,
        q: &Tensor<f32, { [-1, -1, -1] }>,
        k: &Tensor<f32, { [-1, N, D] }>,
        v: &Tensor<f32, { [-1, N, D] }>,
        qk_scale: f32,
        input_pos: i32,
    ) {
        let pid = get_tile_block_id();
        let tq = q.load_like(out).reshape(shape![BM, D]);
        let result =
            attention_rows::<BM, BN, D, N, CAUSAL>(tq, k, v, pid.0, pid.1, qk_scale, input_pos);
        out.store(result.reshape(shape![BM, 1, D]));
    }

    fn attention_rows<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const N: i32,
        const CAUSAL: i32,
    >(
        tq: Tile<f32, { [BM, D] }>,
        k: &Tensor<f32, { [-1, N, D] }>,
        v: &Tensor<f32, { [-1, N, D] }>,
        q_m_idx: i32,
        kv_head: i32,
        qk_scale: f32,
        input_pos: i32,
    ) -> Tile<f32, { [BM, D] }> {
        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale: Tile<f32, { [BM, BN] }> = broadcast_scalar(qk_scale / log2, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);

        let k_seqlen = N;
        let m_end: i32 = input_pos + (q_m_idx + 1i32) * BM;
        let mut mask_start: i32 = k_seqlen / BN;
        let mut tc: i32 = ceil_div(k_seqlen, BN);
        if CAUSAL == 1i32 {
            mask_start = (input_pos + q_m_idx * BM) / BN;
            let k_seqlen_tiles = k_seqlen / BN;
            mask_start = min(mask_start, k_seqlen_tiles);
            tc = ceil_div(min(m_end, k_seqlen), BN);
        }

        let k_part = k.partition(shape![1, BN, D]);
        let v_part = v.partition(shape![1, BN, D]);

        let offs_n_tile: Tile<i32, { [BN] }> = iota(shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> =
            offs_n_tile.reshape(shape![1, BN]).broadcast(shape![BM, BN]);

        let offs_m_iota: Tile<i32, { [BM] }> = iota(shape![BM]);
        let offs_m_iota = offs_m_iota.reshape(shape![BM, 1]);
        let offs_m: Tile<i32, { [BM, 1] }> =
            broadcast_scalar(q_m_idx * BM + input_pos, shape![BM, 1]) + offs_m_iota;
        let offs_m: Tile<i32, { [BM, BN] }> = offs_m.broadcast(shape![BM, BN]);
        let k_seqlen_tile: Tile<i32, { [BM, BN] }> = k_seqlen.broadcast(shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);

        for j in 0i32..num_tiles(&k_part, 1i32) {
            if CAUSAL == 0i32 || j < tc {
                let k_tile: Tile<f32, { [BN, D] }> =
                    k_part.load([kv_head, j, 0i32]).reshape(shape![BN, D]);
                let k_tile_trans: Tile<f32, { [D, BN] }> = k_tile.transpose();
                let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
                qk = mma(tq, k_tile_trans, qk) * qk_scale;

                if (CAUSAL == 1i32 || N % BN != 0i32) && j >= mask_start {
                    let offs_n: Tile<i32, { [BM, BN] }> =
                        broadcast_scalar(j * BN, shape![BM, BN]) + offs_n_tile;
                    let mut mask: Tile<bool, { [BM, BN] }> = constant(true, shape![BM, BN]);
                    if N % BN != 0i32 {
                        let lt_res: Tile<bool, { [BM, BN] }> = lt_tile(offs_n, k_seqlen_tile);
                        mask = mask & lt_res;
                    }
                    if CAUSAL == 1i32 {
                        let ge_res: Tile<bool, { [BM, BN] }> = ge_tile(offs_m, offs_n);
                        mask = mask & ge_res;
                    }
                    qk = qk + select(mask, mask_true, mask_false);
                }

                let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1);
                let qk_max: Tile<f32, { [BM, 1] }> = qk_max.reshape(shape![BM, 1]);
                let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max);
                let qk = qk - m_ij.broadcast(shape![BM, BN]);

                let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Disabled);
                let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1);
                let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(shape![BM, 1]);
                let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
                l_i = l_i * alpha + l_ij;
                acc = acc * alpha.broadcast(shape![BM, D]);

                let v_tile: Tile<f32, { [BN, D] }> =
                    v_part.load([kv_head, j, 0i32]).reshape(shape![BN, D]);
                // For larger heads, accumulate V-transpose times P-transpose to change
                // the register layout without moving either tensor in memory.
                if D >= 64i32 && N >= 256i32 {
                    acc = mma(v_tile.transpose(), p.transpose(), acc.transpose()).transpose();
                } else {
                    acc = mma(p, v_tile, acc);
                }
                m_i = m_ij;
            }
        }

        true_div(acc, l_i.broadcast(shape![BM, D]))
    }
}
