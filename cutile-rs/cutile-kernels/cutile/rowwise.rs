/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! FP32 row reductions. Partition outputs as `[rows per block, next power of two of N]`.

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    // Each row fits in one tile. Stream it through ordinary vector memory operations.
    fn load_rows<const R: i32, const W: i32, const N: i32>(
        x: &Tensor<f32, { [-1, N] }>,
    ) -> Tile<f32, { [R, W] }> {
        let id = get_tile_block_id();
        let part = x.partition(shape![R, W]);
        check_partition_access(&part, [id.0, id.1]);
        load_view_tko(
            &part,
            [id.0, id.1],
            ordering::Weak,
            scope::TileBlock,
            None,
            tma::Disabled,
        )
    }

    fn store_rows<const R: i32, const W: i32>(
        out: &mut Tensor<f32, { [R, W] }>,
        result: Tile<f32, { [R, W] }>,
    ) {
        let mut part = out.partition_mut(shape![R, W]);
        check_partition_access_mut(&part, [0i32, 0i32]);
        // SAFETY: out is this block's exclusive output tile. Index [0, 0] refers
        // to that tile and the partition view masks stores on its partial edges.
        unsafe {
            store_view_tko_mut(
                &mut part,
                result,
                [0i32, 0i32],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Disabled,
            );
        }
    }

    /// Normalize each full row and multiply by the per-column weights.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 2,),
        ),
    )]
    pub fn rms_norm<const ROWS: i32, const WIDTH: i32, const N: i32>(
        out: &mut Tensor<f32, { [ROWS, WIDTH] }>,
        x: &Tensor<f32, { [-1, N] }>,
        w: &Tensor<f32, { [N] }>,
        eps: f32,
    ) {
        cuda_tile_assert!(N <= WIDTH, "the tile must cover every column");
        let values = load_rows::<ROWS, WIDTH, N>(x);
        let weights = w.partition(shape![WIDTH]);
        check_partition_access(&weights, [0i32]);
        let weights: Tile<f32, { [WIDTH] }> = load_view_tko(
            &weights,
            [0i32],
            ordering::Weak,
            scope::TileBlock,
            None,
            tma::Disabled,
        );
        let sums: Tile<f32, { [ROWS] }> = reduce_sum(values * values, 1i32);
        let n: f32 = convert_scalar(N);
        let inv = rsqrt(
            sums / n.broadcast(shape![ROWS]) + eps.broadcast(shape![ROWS]),
            ftz::Disabled,
        );
        let scale = inv.reshape(shape![ROWS, 1]).broadcast(out.shape());
        let result = values * scale * weights.reshape(shape![1, WIDTH]).broadcast(out.shape());
        store_rows::<ROWS, WIDTH>(out, result);
    }

    /// Compute a stable softmax over N columns, excluding padded columns from the sum.
    #[cutile::entry(
        deny_in_kernel_checks = true,
        optimization_hints = (
            sm_100 = (occupancy = 2,),
            sm_121 = (occupancy = 2,),
        ),
    )]
    pub fn softmax<const BM: i32, const BN: i32, const N: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, N] }>,
    ) {
        cuda_tile_assert!(N <= BN, "the tile must cover every column");
        let tile_x = load_rows::<BM, BN, N>(x);
        let columns: Tile<i32, { [BN] }> = iota(shape![BN]);
        let width = N;
        let mask = lt_tile(columns, width.broadcast(shape![BN]))
            .reshape(shape![1, BN])
            .broadcast(y.shape());
        let padding: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);
        let tile_x = select(mask, tile_x, padding);
        let tile_x_max: Tile<f32, { [BM] }> = reduce_max(tile_x, 1i32);
        let tile_x_max: Tile<f32, { [BM, BN] }> =
            tile_x_max.reshape(shape![BM, 1]).broadcast(y.shape());
        let log2_e = 1.442_695_f32;
        let num: Tile<f32, { [BM, BN] }> = exp2(
            (tile_x - tile_x_max) * log2_e.broadcast(y.shape()),
            ftz::Disabled,
        );
        let denom: Tile<f32, { [BM] }> = reduce_sum(num, 1);
        let one: Tile<f32, { [BM] }> = constant(1.0f32, shape![BM]);
        let inv = (one / denom).reshape(shape![BM, 1]).broadcast(y.shape());
        store_rows::<BM, BN>(y, num * inv);
    }
}
