/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Row-major `C = A @ B.T` with FP16 inputs/output and FP32 accumulation.
//!
//! `GROUPS` batches independent MMA accumulators inside one tile block. `PARTS`
//! distributes K across blocks. Each of those blocks writes an exclusive FP32
//! workspace slice. A second launch sums the slices and rounds once to FP16.
//! With `PARTS=1`, the producer writes C directly.

#[cutile::module]
pub mod kernels {
    use cutile::core::*;
    use cutile::tileir as ir;

    unsafe fn matrix<T: ElementType, const HEIGHT: i32, const WIDTH: i32>(
        raw: *mut T,
    ) -> Tensor<T, { [HEIGHT, WIDTH] }> {
        let ptr: PointerTile<*mut T, { [] }> = pointer_to_tile(raw);
        let size: Shape<{ [HEIGHT, WIDTH] }> = shape![HEIGHT, WIDTH];
        let strides: Array<{ [WIDTH, 1] }> = const_array![WIDTH, 1];
        let token: Token = new_token_unordered();
        unsafe { ir::make_tensor_view(ptr, size, strides, token) }
    }

    unsafe fn workspace<const PARTS: i32, const ROWS: i32, const N: i32, const PLANE: i32>(
        raw: *mut f32,
    ) -> Tensor<f32, { [PARTS, ROWS, N] }> {
        let ptr: PointerTile<*mut f32, { [] }> = pointer_to_tile(raw);
        let size: Shape<{ [PARTS, ROWS, N] }> = shape![PARTS, ROWS, N];
        let strides: Array<{ [PLANE, N, 1] }> = const_array![PLANE, N, 1];
        let token: Token = new_token_unordered();
        unsafe { ir::make_tensor_view(ptr, size, strides, token) }
    }

    unsafe fn store_output<const ROWS: i32, const N: i32, const BM: i32, const BN: i32>(
        c: *mut f16,
        sum: Tile<f32, { [BM, BN] }>,
        m: i32,
        n: i32,
    ) {
        let cv: Tensor<f16, { [ROWS, N] }> = unsafe { matrix::<f16, ROWS, N>(c) };
        let mut part: PartitionMut<f16, { [BM, BN] }> =
            unsafe { cv.partition_full_mut(shape![BM, BN]) };
        let value: Tile<f16, { [BM, BN] }> = convert_tile(sum);
        if ROWS % BM == 0i32 && N % BN == 0i32 {
            let _t: Token = unsafe {
                ir::store_view_raw(
                    &part,
                    value,
                    [m, n],
                    None,
                    ordering::Weak,
                    scope::TileBlock,
                    tma::Disabled,
                    None,
                    [true, true],
                )
            };
        } else {
            unsafe {
                store_view_tko_mut(
                    &mut part,
                    value,
                    [m, n],
                    ordering::Weak,
                    scope::TileBlock,
                    None,
                    tma::Disabled,
                );
            }
        }
    }

    fn blocked_dot<
        const ROWS: i32,
        const N: i32,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const CHUNK: i32,
        const LATENCY: i32,
    >(
        a: &Tensor<f16, { [ROWS, K] }>,
        b: &Tensor<f16, { [N, K] }>,
        m: i32,
        n: i32,
        s: i32,
    ) -> Tile<f32, { [BM, BN] }> {
        let ap: Partition<f16, { [BM, BK] }> = a.partition(shape![BM, BK]);
        let bp: Partition<f16, { [BN, BK] }> = b.partition(shape![BN, BK]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for step in 0i32..(CHUNK / BK) {
            let k = s * (CHUNK / BK) + step;
            let x: Tile<f16, { [BM, BK] }> = load_view_tko(
                &ap,
                [m, k],
                ordering::Weak,
                scope::TileBlock,
                Some(LATENCY),
                tma::Enabled,
            );
            let y: Tile<f16, { [BN, BK] }> = load_view_tko(
                &bp,
                [n, k],
                ordering::Weak,
                scope::TileBlock,
                Some(LATENCY),
                tma::Enabled,
            );
            let yt: Tile<f16, { [BK, BN] }> = permute(y, const_array![1, 0]);
            acc = ir::mmaf(x, yt, acc);
        }
        acc
    }

    /// Compute one output tile for a contiguous K partition.
    ///
    /// With one partition this writes the final FP16 result. With multiple
    /// partitions each block owns one FP32 partial tile. Launch `finish` on
    /// the same stream to sum the partials before converting to FP16.
    ///
    /// # Safety
    /// A, B and C cover contiguous [rows, K], [N, K] and [rows, N] buffers.
    /// When CHUNK < K, partials covers [K / CHUNK, rows, N] FP32 values.
    /// Supply disjoint contiguous buffers for the duration of the launch. Legal
    /// schedules satisfy `K = PARTS * CHUNK` and `PLANE = ROWS * N`.
    /// For batched MMA use `CHUNK = GROUPS * INNER`. To accumulate successive
    /// INNER-wide tiles in one group, use GROUPS=1, BM>=16, B_LOAD=1 and a
    /// positive INNER that divides CHUNK. Products used for indexing must fit in i32. Use
    /// positive extents and target-supported MMA/reduction tile sizes. BM=8
    /// pads the MMA to 16 rows and crops the result.
    ///
    /// Launch (PARTS, ceil(ROWS/BM), ceil(N/BN)). If N_FIRST=1, exchange the
    /// last two grid axes. With one partition, N_FIRST=2 selects (ceil(ROWS/BM),
    /// ceil(N/BN),1). BM=8 supports a four-column result by padding the MMA operands.
    /// B_LOAD=0 reads a row-major B tile through registers,
    /// 1 enables TMA with LATENCY, and 2 loads in permuted MMA operand order.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn gemm_nt<
        const N: i32,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const CHUNK: i32,
        const GROUPS: i32,
        const INNER: i32,
        const LATENCY: i32,
        const B_LOAD: i32,
        const N_FIRST: i32,
        const ROWS: i32,
        const PARTS: i32,
        const PLANE: i32,
    >(
        a: *const f16,
        b: *const f16,
        c: *mut f16,
        partials: *mut f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let s = if PARTS == 1i32 { 0i32 } else { pid.0 };
        let m = if N_FIRST == 1i32 {
            pid.2
        } else if N_FIRST == 2i32 && PARTS == 1i32 {
            pid.0
        } else {
            pid.1
        };
        let n = if N_FIRST == 1i32 || (N_FIRST == 2i32 && PARTS == 1i32) {
            pid.1
        } else {
            pid.2
        };
        let av: Tensor<f16, { [ROWS, K] }> = unsafe { matrix::<f16, ROWS, K>(cast_mut(a)) };
        let bv: Tensor<f16, { [N, K] }> = unsafe { matrix::<f16, N, K>(cast_mut(b)) };
        let sum: Tile<f32, { [BM, BN] }> = if GROUPS == 1i32 && INNER < CHUNK {
            blocked_dot::<ROWS, N, K, BM, BN, INNER, CHUNK, LATENCY>(&av, &bv, m, n, s)
        } else {
            let ap: Partition<f16, { [BM, CHUNK] }> = av.partition(shape![BM, CHUNK]);
            let bp: Partition<f16, { [BN, CHUNK] }> = bv.partition(shape![BN, CHUNK]);
            let at: Tile<f16, { [BM, CHUNK] }> = if ROWS % BM == 0i32 {
                let (v, _l): (Tile<f16, { [BM, CHUNK] }>, Token) = unsafe {
                    ir::load_view_raw(
                        &ap,
                        [m, s],
                        None,
                        ordering::Weak,
                        scope::TileBlock,
                        tma::Enabled,
                        Some(LATENCY),
                        [true, true],
                        shape![BM, CHUNK],
                    )
                };
                v
            } else {
                let v: Tile<f16, { [BM, CHUNK] }> = load_view_tko(
                    &ap,
                    [m, s],
                    ordering::Weak,
                    scope::TileBlock,
                    Some(LATENCY),
                    tma::Enabled,
                );
                v
            };
            let a3: Tile<f16, { [BM, GROUPS, INNER] }> = at.reshape(shape![BM, GROUPS, INNER]);
            let lhs: Tile<f16, { [GROUPS, BM, INNER] }> = permute(a3, const_array![1, 0, 2]);
            let rhs: Tile<f16, { [GROUPS, INNER, BN] }> = if B_LOAD == 2i32 {
                let ptr: PointerTile<*mut f16, { [] }> =
                    addptr(pointer_to_tile(cast_mut(b)), s * CHUNK);
                let shape: Shape<{ [N, GROUPS, INNER] }> = shape![N, GROUPS, INNER];
                let strides: Array<{ [K, INNER, 1] }> = const_array![K, INNER, 1];
                let token: Token = new_token_unordered();
                let view: Tensor<f16, { [N, GROUPS, INNER] }> =
                    unsafe { ir::make_tensor_view(ptr, shape, strides, token) };
                let part: Partition<f16, { [GROUPS, INNER, BN] }> =
                    view.partition_permuted(shape![GROUPS, INNER, BN], const_array![1, 2, 0]);
                if N % BN == 0i32 {
                    let (value, _l): (Tile<f16, { [GROUPS, INNER, BN] }>, Token) = unsafe {
                        ir::load_view_raw(
                            &part,
                            [0i32, 0i32, n],
                            None,
                            ordering::Weak,
                            scope::TileBlock,
                            tma::Disabled,
                            None,
                            [true, true, true],
                            shape![GROUPS, INNER, BN],
                        )
                    };
                    value
                } else {
                    let value: Tile<f16, { [GROUPS, INNER, BN] }> = load_view_tko(
                        &part,
                        [0i32, 0i32, n],
                        ordering::Weak,
                        scope::TileBlock,
                        None,
                        tma::Disabled,
                    );
                    value
                }
            } else {
                let bt: Tile<f16, { [BN, CHUNK] }> = if B_LOAD == 1i32 {
                    if N % BN == 0i32 {
                        let (v, _l): (Tile<f16, { [BN, CHUNK] }>, Token) = unsafe {
                            ir::load_view_raw(
                                &bp,
                                [n, s],
                                None,
                                ordering::Weak,
                                scope::TileBlock,
                                tma::Enabled,
                                Some(LATENCY),
                                [true, true],
                                shape![BN, CHUNK],
                            )
                        };
                        v
                    } else {
                        let v: Tile<f16, { [BN, CHUNK] }> = load_view_tko(
                            &bp,
                            [n, s],
                            ordering::Weak,
                            scope::TileBlock,
                            Some(LATENCY),
                            tma::Enabled,
                        );
                        v
                    }
                } else {
                    let v: Tile<f16, { [BN, CHUNK] }> = load_view_tko(
                        &bp,
                        [n, s],
                        ordering::Weak,
                        scope::TileBlock,
                        None,
                        tma::Disabled,
                    );
                    v
                };
                let b3: Tile<f16, { [BN, GROUPS, INNER] }> = bt.reshape(shape![BN, GROUPS, INNER]);
                let v: Tile<f16, { [GROUPS, INNER, BN] }> = permute(b3, const_array![1, 2, 0]);
                v
            };
            if BM == 8i32 {
                let pad: Tile<f16, { [GROUPS, BM, INNER] }> =
                    constant(f16::ZERO, shape![GROUPS, BM, INNER]);
                let padded: Tile<f16, { [GROUPS, 16, INNER] }> = cat(lhs, pad, 1i32);
                let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
                let cropped: Tile<f32, { [GROUPS, BM, BN] }> = if BN == 4i32 {
                    let zeros: Tile<f16, { [GROUPS, INNER, BN] }> =
                        constant(f16::ZERO, shape![GROUPS, INNER, BN]);
                    let padded_rhs: Tile<f16, { [GROUPS, INNER, 8] }> = cat(rhs, zeros, 2i32);
                    let init: Tile<f32, { [GROUPS, 16, 8] }> =
                        constant(0.0f32, shape![GROUPS, 16, 8]);
                    let wide: Tile<f32, { [GROUPS, 16, 8] }> = ir::mmaf(padded, padded_rhs, init);
                    let real: Tile<f32, { [GROUPS, BM, BN] }> = extract(wide, [z, z, z]);
                    real
                } else {
                    let init: Tile<f32, { [GROUPS, 16, BN] }> =
                        constant(0.0f32, shape![GROUPS, 16, BN]);
                    let wide: Tile<f32, { [GROUPS, 16, BN] }> = ir::mmaf(padded, rhs, init);
                    let real: Tile<f32, { [GROUPS, BM, BN] }> = extract(wide, [z, z, z]);
                    real
                };
                let v: Tile<f32, { [BM, BN] }> = reduce_sum(cropped, 0i32);
                v
            } else {
                let init: Tile<f32, { [GROUPS, BM, BN] }> =
                    constant(0.0f32, shape![GROUPS, BM, BN]);
                let acc: Tile<f32, { [GROUPS, BM, BN] }> = ir::mmaf(lhs, rhs, init);
                let val: Tile<f32, { [BM, BN] }> = reduce_sum(acc, 0i32);
                val
            }
        };
        if CHUNK == K {
            unsafe {
                store_output::<ROWS, N, BM, BN>(c, sum, m, n);
            }
        } else {
            let wv: Tensor<f32, { [PARTS, ROWS, N] }> =
                unsafe { workspace::<PARTS, ROWS, N, PLANE>(partials) };
            let mut wp: PartitionMut<f32, { [1, BM, BN] }> =
                unsafe { wv.partition_full_mut(shape![1, BM, BN]) };
            let value: Tile<f32, { [1, BM, BN] }> = sum.reshape(shape![1, BM, BN]);
            unsafe {
                store_view_tko_mut(
                    &mut wp,
                    value,
                    [s, m, n],
                    ordering::Weak,
                    scope::TileBlock,
                    None,
                    tma::Disabled,
                );
            }
        }
    }

    /// Sum the completed K partitions of one output tile in FP32.
    ///
    /// # Safety
    /// The input covers contiguous [SPLITS, ROWS, N] FP32 values. The distinct
    /// output covers contiguous [ROWS, N] FP16 values. Set PLANE = ROWS * N
    /// and launch (1, ceil(ROWS / BM), ceil(N / BN)). All partials must be
    /// ready on this stream. Tile sizes must support the reduction and products
    /// used for indexing must fit in i32.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn finish<
        const N: i32,
        const BM: i32,
        const BN: i32,
        const SPLITS: i32,
        const ROWS: i32,
        const PLANE: i32,
    >(
        partials: *const f32,
        c: *mut f16,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let m = pid.1;
        let n = pid.2;
        let wv: Tensor<f32, { [SPLITS, ROWS, N] }> =
            unsafe { workspace::<SPLITS, ROWS, N, PLANE>(cast_mut(partials)) };
        let wp: Partition<f32, { [SPLITS, BM, BN] }> = wv.partition(shape![SPLITS, BM, BN]);
        let wt: Tile<f32, { [SPLITS, BM, BN] }> = load_view_tko(
            &wp,
            [0i32, m, n],
            ordering::Weak,
            scope::TileBlock,
            None,
            tma::Disabled,
        );
        let sum: Tile<f32, { [BM, BN] }> = reduce_sum(wt, 0i32);
        unsafe {
            store_output::<ROWS, N, BM, BN>(c, sum, m, n);
        }
    }
}
