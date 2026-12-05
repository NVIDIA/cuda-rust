/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Dense matrix operations on tensor views.

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// C += A @ B. M and N can each be -1 for a dynamic extent.
    /// Set TRANSPOSE to 1 to accumulate the transposed product; the physical layouts stay unchanged.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 2,),
        ),
    )]
    pub fn gemm<
        Out: ElementType,
        In: ElementType,
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const M: i32,
        const N: i32,
        const K: i32,
        const TRANSPOSE: i32,
    >(
        z: &mut Tensor<Out, { [BM, BN] }>,
        x: &Tensor<In, { [M, K] }>,
        y: &Tensor<In, { [K, N] }>,
    ) {
        let a = x.partition(shape![BM, BK]);
        let b = y.partition(shape![BK, BN]);
        let pid = get_tile_block_id();
        let mut acc = z.load();
        for k in 0i32..num_tiles(&a, 1i32) {
            let av = a.load([pid.0, k]);
            let bv = b.load([k, pid.1]);
            if TRANSPOSE == 1i32 {
                acc = mma(bv.transpose(), av.transpose(), acc.transpose()).transpose();
            } else {
                acc = mma(av, bv, acc);
            }
        }
        z.store(acc);
    }

    fn batch_panel<E: ElementType, const R: i32, const C: i32, const K: i32, const BK: i32>(
        part: &Partition<E, { [1, R, C] }>,
        batch: i32,
        row: i32,
        column: i32,
    ) -> Tile<E, { [R, C] }> {
        let panel: Tile<E, { [1, R, C] }> = if K % BK == 0i32 {
            let full: Tile<E, { [1, R, C] }> = part.load([batch, row, column]);
            full
        } else {
            // A ragged K also changes the row stride. Mask both views for every
            // panel in this specialization, including interior panels.
            check_partition_access(part, [batch, row, column]);
            let tail: Tile<E, { [1, R, C] }> = load_view_tko(
                part,
                [batch, row, column],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Disabled,
            );
            tail
        };
        panel.reshape(shape![R, C])
    }

    /// Batched `[B,M,K] × [B,K,N]`. Keep the partial K panel for ragged inputs.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 2,),
        ),
    )]
    pub fn batch_matmul<
        E: ElementType,
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const K: i32,
    >(
        c: &mut Tensor<E, { [1, BM, BN] }>,
        a: &Tensor<E, { [-1, -1, K] }>,
        b: &Tensor<E, { [-1, K, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id(); // (batch_idx, m_idx, n_idx)
        let batch_idx = pid.0;
        let m_idx = pid.1;
        let n_idx = pid.2;

        let a_part: Partition<E, { [1, BM, BK] }> = a.partition(shape![1, BM, BK]);
        let b_part: Partition<E, { [1, BK, BN] }> = b.partition(shape![1, BK, BN]);

        let acc_val: E = convert_scalar(0i32);
        let mut acc: Tile<E, { [BN, BM] }> = broadcast_scalar(acc_val, shape![BN, BM]);
        for k_idx in 0i32..num_tiles(&a_part, 2i32) {
            let a_tile: Tile<E, { [BM, BK] }> =
                batch_panel::<E, BM, BK, K, BK>(&a_part, batch_idx, m_idx, k_idx);
            let b_tile: Tile<E, { [BK, BN] }> =
                batch_panel::<E, BK, BN, K, BK>(&b_part, batch_idx, k_idx, n_idx);
            acc = mma(b_tile.transpose(), a_tile.transpose(), acc);
        }
        c.store(acc.transpose().reshape(shape![1, BM, BN]));
    }

    /// Each resident block visits its mapped output tiles. The mapped indices
    /// bound the row and column, and the input partition bounds the K loop.
    /// The launcher checks the corresponding extents across tensors.
    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 2,),
            sm_100 = (occupancy = 2, num_cta_in_cga = 1,),
            sm_121 = (occupancy = 2, num_cta_in_cga = 1,),
        ),
        deny_in_kernel_checks = true,
    )]
    pub fn gemm_persistent<
        T: ElementType,
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const MAP_SHAPE: [i32; 2],
    >(
        mut z: MappedPartitionMut<T, { [BM, BN] }, MAP_SHAPE>,
        x: &Tensor<T, { [-1, -1] }>,
        y: &Tensor<T, { [-1, -1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_y = y.partition(shape![BK, BN]);

        for out_idx in z.iter_indices() {
            let (bid_m, bid_n) = out_idx.components();

            let mut tile_z: Tile<T, { [BM, BN] }> = constant(T::ZERO, shape![BM, BN]);
            for k_tile in 0i32..num_tiles(&part_x, 1) {
                let tile_x = part_x.load([bid_m, k_tile]);
                let tile_y = part_y.load([k_tile, bid_n]);
                // Accumulate (X @ Y).T in the MMA operand layout.
                tile_z =
                    mma(tile_y.transpose(), tile_x.transpose(), tile_z.transpose()).transpose();
            }
            z.store(tile_z, out_idx);
        }
    }

    /// Accumulate a matrix-vector product into an existing FP32 vector.
    #[cutile::entry(deny_in_kernel_checks = true)]
    pub fn matvec<const BN: i32, const BK: i32, const K: i32>(
        out: &mut Tensor<f32, { [BN] }>,
        x: &Tensor<f32, { [-1, K] }>,
        w: &Tensor<f32, { [-1, K] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x_part = x.partition(shape![1, BK]);
        let w_part = w.partition(shape![BN, BK]);
        let mut acc: Tile<f32, { [BN, BK] }> = constant(0.0f32, shape![BN, BK]);
        for k in 0i32..num_tiles(&w_part, 1i32) {
            check_partition_access(&x_part, [0i32, k]);
            let tx: Tile<f32, { [1, BK] }> = load_view_tko(
                &x_part,
                [0i32, k],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Disabled,
            );
            check_partition_access(&w_part, [pid.0, k]);
            let tw: Tile<f32, { [BN, BK] }> = load_view_tko(
                &w_part,
                [pid.0, k],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Disabled,
            );
            acc = acc + tw * tx.broadcast(shape![BN, BK]);
        }
        let sum: Tile<f32, { [BN] }> = reduce_sum(acc, 1i32);
        let result = out.load() + sum;
        out.store(result);
    }

    /// Fused FP32 `ReLU((X @ W0) @ w1)` for a small square hidden layer.
    #[cutile::entry(deny_in_kernel_checks = true)]
    pub fn small_mlp<const BM: i32, const D: i32>(
        out: &mut Tensor<f32, { [BM] }>,
        x: &Tensor<f32, { [-1, D] }>,
        a: &Tensor<f32, { [D, D] }>,
        b: &Tensor<f32, { [D] }>,
    ) {
        let idx = get_tile_block_id();
        let lhs = x.partition(shape![BM, D]).load([idx.0, 0i32]);
        let weights = a.partition(shape![D, D]).load([0i32, 0i32]);
        let vector = b.partition(shape![D]).load([0i32]);
        let zeros: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);
        let h: Tile<f32, { [BM, D] }> = mma(lhs, weights, zeros);
        let acc: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let zv: Tile<f32, { [BM, 1] }> = mma(h, vector.reshape(shape![D, 1]), acc);
        let z: Tile<f32, { [BM] }> = zv.reshape(shape![BM]);
        let zero: Tile<f32, { [BM] }> = constant(0.0f32, shape![BM]);
        out.store(max_tile(z, zero));
    }
}
