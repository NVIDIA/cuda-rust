/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Output-tile schedules for row-major `C = A @ B.T` with FP16 operands
//! and FP32 accumulation. The block owns its output and rounds once to FP16.
#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    unsafe fn view<const H: i32, const W: i32>(raw: *mut f16) -> Tensor<f16, { [H, W] }> {
        let p: PointerTile<*mut f16, { [] }> = pointer_to_tile(raw);
        unsafe { make_tensor_view(p, shape![H, W], const_array![W, 1], new_token_unordered()) }
    }

    /// Form small dot products in FP32, then reduce K in two stages.
    ///
    /// # Safety
    /// A, B and C span disjoint, live row-major FP16 matrices of shapes `[M,K]`,
    /// `[N,K]` and `[M,N]`. K equals 32 * GROUPS. BM and BN divide M and N.
    /// Launch (1, N/BN, M/BM). All tile extents must be supported by the target.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn row_dots<
        const M: i32,
        const N: i32,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const GROUPS: i32,
    >(
        a: *const f16,
        b: *const f16,
        c: *mut f16,
    ) {
        let id: (i32, i32, i32) = get_tile_block_id();
        let m = if M == BM { 0i32 } else { id.2 };
        let n = id.1;
        let av: Tensor<f16, { [M, K] }> = unsafe { view::<M, K>(cast_mut(a)) };
        let bv: Tensor<f16, { [N, K] }> = unsafe { view::<N, K>(cast_mut(b)) };
        let cv: Tensor<f16, { [M, N] }> = unsafe { view::<M, N>(c) };
        let tok: Token = new_token_unordered();
        let ap: Partition<f16, { [BM, K] }> = av.partition(shape![BM, K]);
        let bp: Partition<f16, { [BN, K] }> = bv.partition(shape![BN, K]);
        let (at, _ta): (Tile<f16, { [BM, K] }>, Token) = unsafe {
            load_view_raw(
                &ap,
                [m, 0i32],
                Some(tok),
                ordering::Weak,
                scope::TileBlock,
                tma::Disabled,
                None,
                [true, true],
                shape![BM, K],
            )
        };
        let (bt, _tb): (Tile<f16, { [BN, K] }>, Token) = unsafe {
            load_view_raw(
                &bp,
                [n, 0i32],
                Some(tok),
                ordering::Weak,
                scope::TileBlock,
                tma::Disabled,
                None,
                [true, true],
                shape![BN, K],
            )
        };
        let af: Tile<f32, { [BM, K] }> = convert_tile(at);
        let bf: Tile<f32, { [BN, K] }> = convert_tile(bt);
        let lhs: Tile<f32, { [BM, BN, K] }> =
            af.reshape(shape![BM, 1, K]).broadcast(shape![BM, BN, K]);
        let rhs: Tile<f32, { [BM, BN, K] }> =
            bf.reshape(shape![1, BN, K]).broadcast(shape![BM, BN, K]);
        let dots: Tile<f32, { [BM, BN, K] }> = mulf(lhs, rhs, rounding::NearestEven, ftz::Disabled);
        let lanes: Tile<f32, { [BM, BN, GROUPS, 32] }> = dots.reshape(shape![BM, BN, GROUPS, 32]);
        let inner: Tile<f32, { [BM, BN, GROUPS] }> = reduce_sum(lanes, 3i32);
        let result: Tile<f32, { [BM, BN] }> = reduce_sum(inner, 2i32);
        let output: Tile<f16, { [BM, BN] }> = convert_tile(result);
        let cp: PartitionMut<f16, { [BM, BN] }> = unsafe { cv.partition_full_mut(shape![BM, BN]) };
        let _stored: Token = unsafe {
            store_view_raw(
                &cp,
                output,
                [m, n],
                Some(tok),
                ordering::Weak,
                scope::TileBlock,
                tma::Disabled,
                None,
                [true, true],
            )
        };
    }
    /// Accumulate G independent slices of K, then reduce them inside the block.
    ///
    /// # Safety
    /// A, B and C span disjoint, live row-major FP16 matrices of shapes `[ROWS,K]`,
    /// `[N,K]` and `[ROWS,N]`. K equals G * INNER. Pass INNER as group_stride, in
    /// elements. INNER must be divisible by eight and by BK. BN divides N.
    /// With SWAP=0 set (OM,ON)=(BM,BN) and grid (1,ceil(ROWS/BM),N/BN).
    /// With SWAP=1 set (OM,ON)=(BN,BM) and exchange the last two grid axes.
    /// Both orientations must use supported MMA tile sizes.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn batched<
        const ROWS: i32,
        const N: i32,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const G: i32,
        const INNER: i32,
        const BK: i32,
        const SWAP: i32,
        const OM: i32,
        const ON: i32,
    >(
        a: *const f16,
        b: *const f16,
        c: *mut f16,
        group_stride: i32,
    ) {
        let id: (i32, i32, i32) = get_tile_block_id();
        let m = if SWAP == 1i32 { id.2 } else { id.1 };
        let n = if SWAP == 1i32 { id.1 } else { id.2 };
        let tok: Token = new_token_unordered();
        let step: i32 = unsafe { assume_div_by::<i32, 8>(group_stride) };
        let av_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(a));
        let av_shape: Shape<{ [ROWS, G, INNER] }> = shape![ROWS, G, INNER];
        let av_strides: Array<{ [K, -1, 1] }> = Array::<{ [K, -1, 1] }> { dims: &[step] };
        let av: Tensor<f16, { [ROWS, G, INNER] }> =
            unsafe { make_tensor_view(av_ptr, av_shape, av_strides, tok) };
        let bv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(b));
        let bv_shape: Shape<{ [N, G, INNER] }> = shape![N, G, INNER];
        let bv_strides: Array<{ [K, -1, 1] }> = Array::<{ [K, -1, 1] }> { dims: &[step] };
        let bv: Tensor<f16, { [N, G, INNER] }> =
            unsafe { make_tensor_view(bv_ptr, bv_shape, bv_strides, tok) };
        let cv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(c);
        let cv_shape: Shape<{ [ROWS, N] }> = shape![ROWS, N];
        let cv_strides: Array<{ [N, 1] }> = const_array![N, 1];
        let cv: Tensor<f16, { [ROWS, N] }> =
            unsafe { make_tensor_view(cv_ptr, cv_shape, cv_strides, tok) };
        let ap: Partition<f16, { [BM, G, BK] }> = av.partition(shape![BM, G, BK]);
        let bp: Partition<f16, { [BN, G, BK] }> = bv.partition(shape![BN, G, BK]);
        let mut acc: Tile<f32, { [G, OM, ON] }> = constant(0.0f32, shape![G, OM, ON]);
        for k in 0i32..(INNER / BK) {
            let at: Tile<f16, { [BM, G, BK] }> = load_view_tko(
                &ap,
                [m, 0i32, k],
                ordering::Weak,
                scope::TileBlock,
                Some(10i32),
                tma::Enabled,
            );
            let (bt, _t): (Tile<f16, { [BN, G, BK] }>, Token) = unsafe {
                load_view_raw(
                    &bp,
                    [n, 0i32, k],
                    Some(tok),
                    ordering::Weak,
                    scope::TileBlock,
                    tma::Enabled,
                    Some(10i32),
                    [true, true, true],
                    shape![BN, G, BK],
                )
            };
            if SWAP == 1i32 {
                let left: Tile<f16, { [G, BN, BK] }> = permute(bt, const_array![1, 0, 2]);
                let right: Tile<f16, { [G, BK, BM] }> = permute(at, const_array![1, 2, 0]);
                acc = mmaf(left, right, acc);
            } else {
                let left: Tile<f16, { [G, BM, BK] }> = permute(at, const_array![1, 0, 2]);
                let right: Tile<f16, { [G, BK, BN] }> = permute(bt, const_array![1, 2, 0]);
                acc = mmaf(left, right, acc);
            }
        }
        let sum: Tile<f32, { [BM, BN] }> = if SWAP == 1i32 {
            let s: Tile<f32, { [BN, BM] }> = reduce_sum(acc, 0i32);
            let t: Tile<f32, { [BM, BN] }> = s.transpose();
            t
        } else {
            let s: Tile<f32, { [BM, BN] }> = reduce_sum(acc, 0i32);
            s
        };
        let out: Tile<f16, { [BM, BN] }> = convert_tile(sum);
        let mut cp: PartitionMut<f16, { [BM, BN] }> =
            unsafe { cv.partition_full_mut(shape![BM, BN]) };
        unsafe {
            store_view_tko_mut(
                &mut cp,
                out,
                [m, n],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Disabled,
            );
        }
    }

    fn advance<const I: i32>(
        a: &Partition<f16, { [64, 4, 64] }>,
        b: Tile<f16, { [16, 2048] }>,
        acc: Tile<f32, { [64, 16] }>,
        m: i32,
    ) -> Tile<f32, { [64, 16] }> {
        let at: Tile<f16, { [64, 4, 64] }> = load_view_tko(
            a,
            [m, I, 0i32],
            ordering::Weak,
            scope::TileBlock,
            None,
            tma::Enabled,
        );
        let left: Tile<f16, { [64, 256] }> = at.reshape(shape![64, 256]);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let k: Tile<i32, { [] }> = scalar_to_tile(I);
        let slice: Tile<f16, { [16, 256] }> = extract(b, [z, k]);
        let right: Tile<f16, { [256, 16] }> = slice.transpose();
        mmaf(left, right, acc)
    }

    /// Reuse each B tile over an unrolled K sweep for a narrow projection.
    ///
    /// # Safety
    /// The disjoint buffers span `[ROWS,2048]`, `[128,2048]` and `[ROWS,128]`
    /// contiguous FP16 elements. With N_FIRST=0 launch (1,ceil(ROWS/64),8).
    /// With N_FIRST=1 exchange the last two grid axes to visit columns first.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn resident<const ROWS: i32, const N_FIRST: i32>(
        a: *const f16,
        b: *const f16,
        c: *mut f16,
    ) {
        let id: (i32, i32, i32) = get_tile_block_id();
        let m = if N_FIRST == 1i32 { id.2 } else { id.1 };
        let n = if N_FIRST == 1i32 { id.1 } else { id.2 };
        let tok: Token = new_token_unordered();
        let av_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(a));
        let av_shape: Shape<{ [ROWS, 32, 64] }> = shape![ROWS, 32, 64];
        let av_strides: Array<{ [2048, 64, 1] }> = const_array![2048, 64, 1];
        let av: Tensor<f16, { [ROWS, 32, 64] }> =
            unsafe { make_tensor_view(av_ptr, av_shape, av_strides, tok) };
        let bv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(b));
        let bv_shape: Shape<{ [128, 2048] }> = shape![128, 2048];
        let bv_strides: Array<{ [2048, 1] }> = const_array![2048, 1];
        let bv: Tensor<f16, { [128, 2048] }> =
            unsafe { make_tensor_view(bv_ptr, bv_shape, bv_strides, tok) };
        let cv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(c);
        let cv_shape: Shape<{ [ROWS, 128] }> = shape![ROWS, 128];
        let cv_strides: Array<{ [128, 1] }> = const_array![128, 1];
        let cv: Tensor<f16, { [ROWS, 128] }> =
            unsafe { make_tensor_view(cv_ptr, cv_shape, cv_strides, tok) };
        let ap: Partition<f16, { [64, 4, 64] }> = av.partition(shape![64, 4, 64]);
        let bp: Partition<f16, { [16, 2048] }> = bv.partition(shape![16, 2048]);
        let (b_all, _t): (Tile<f16, { [16, 2048] }>, Token) = unsafe {
            load_view_raw(
                &bp,
                [n, 0i32],
                Some(tok),
                ordering::Weak,
                scope::TileBlock,
                tma::Enabled,
                None,
                [true, true],
                shape![16, 2048],
            )
        };
        let mut acc: Tile<f32, { [64, 16] }> = constant(0.0f32, shape![64, 16]);
        acc = advance::<0>(&ap, b_all, acc, m);
        acc = advance::<1>(&ap, b_all, acc, m);
        acc = advance::<2>(&ap, b_all, acc, m);
        acc = advance::<3>(&ap, b_all, acc, m);
        acc = advance::<4>(&ap, b_all, acc, m);
        acc = advance::<5>(&ap, b_all, acc, m);
        acc = advance::<6>(&ap, b_all, acc, m);
        acc = advance::<7>(&ap, b_all, acc, m);
        let out: Tile<f16, { [64, 16] }> = convert_tile(acc);
        let mut cp: PartitionMut<f16, { [64, 16] }> =
            unsafe { cv.partition_full_mut(shape![64, 16]) };
        unsafe {
            store_view_tko_mut(
                &mut cp,
                out,
                [m, n],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Enabled,
            );
        }
    }
    /// Give each block a full-width output tile and rotate its first K panel.
    ///
    /// # Safety
    /// A, B and C span disjoint, live row-major matrices of shapes `[ROWS,K]`,
    /// `[N,K]` and `[ROWS,N]`. BK divides K, K64 equals K/64, and STRIDE is
    /// nonnegative. Choose a supported MMA tile; with A3=1 use BK=128.
    /// The logical grid is (ceil(ROWS/BM),1,1). Index arithmetic must fit i32.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn stagger<
        const ROWS: i32,
        const N: i32,
        const K: i32,
        const BM: i32,
        const BK: i32,
        const STRIDE: i32,
        const LA: i32,
        const LB: i32,
        const K64: i32,
        const A3: i32,
    >(
        a: *const f16,
        b: *const f16,
        c: *mut f16,
    ) {
        let id: (i32, i32, i32) = get_tile_block_id();
        let m = id.0;
        let tok: Token = new_token_unordered();
        let av_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(a));
        let av_shape: Shape<{ [ROWS, K] }> = shape![ROWS, K];
        let av_strides: Array<{ [K, 1] }> = const_array![K, 1];
        let av: Tensor<f16, { [ROWS, K] }> =
            unsafe { make_tensor_view(av_ptr, av_shape, av_strides, tok) };
        let a3_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(a));
        let a3_shape: Shape<{ [ROWS, K64, 64] }> = shape![ROWS, K64, 64];
        let a3_strides: Array<{ [K, 64, 1] }> = const_array![K, 64, 1];
        let a3: Tensor<f16, { [ROWS, K64, 64] }> =
            unsafe { make_tensor_view(a3_ptr, a3_shape, a3_strides, tok) };
        let bv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(cast_mut(b));
        let bv_shape: Shape<{ [N, K] }> = shape![N, K];
        let bv_strides: Array<{ [K, 1] }> = const_array![K, 1];
        let bv: Tensor<f16, { [N, K] }> =
            unsafe { make_tensor_view(bv_ptr, bv_shape, bv_strides, tok) };
        let cv_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(c);
        let cv_shape: Shape<{ [ROWS, N] }> = shape![ROWS, N];
        let cv_strides: Array<{ [N, 1] }> = const_array![N, 1];
        let cv: Tensor<f16, { [ROWS, N] }> =
            unsafe { make_tensor_view(cv_ptr, cv_shape, cv_strides, tok) };
        let ap: Partition<f16, { [BM, BK] }> = av.partition(shape![BM, BK]);
        let ap3: Partition<f16, { [BM, 2, 64] }> = a3.partition(shape![BM, 2, 64]);
        let bp: Partition<f16, { [BK, N] }> =
            bv.partition_permuted(shape![BK, N], const_array![1, 0]);
        let start = (m * STRIDE) % (K / BK);
        let mut acc: Tile<f32, { [BM, N] }> = constant(0.0f32, shape![BM, N]);
        for offset in 0i32..(K / BK) {
            let k = (offset + start) % (K / BK);
            let at: Tile<f16, { [BM, BK] }> = if A3 == 1i32 {
                let t: Tile<f16, { [BM, 2, 64] }> = load_view_tko(
                    &ap3,
                    [m, k, 0i32],
                    ordering::Weak,
                    scope::TileBlock,
                    Some(LA),
                    tma::Enabled,
                );
                let t2: Tile<f16, { [BM, BK] }> = t.reshape(shape![BM, BK]);
                t2
            } else {
                let t: Tile<f16, { [BM, BK] }> = load_view_tko(
                    &ap,
                    [m, k],
                    ordering::Weak,
                    scope::TileBlock,
                    Some(LA),
                    tma::Enabled,
                );
                t
            };
            let (bt, _read): (Tile<f16, { [BK, N] }>, Token) = unsafe {
                load_view_raw(
                    &bp,
                    [k, 0i32],
                    Some(tok),
                    ordering::Weak,
                    scope::TileBlock,
                    tma::Enabled,
                    Some(LB),
                    [true, true],
                    shape![BK, N],
                )
            };
            acc = mmaf(at, bt, acc);
        }
        let output: Tile<f16, { [BM, N] }> = convert_tile(acc);
        let mut cp: PartitionMut<f16, { [BM, N] }> =
            unsafe { cv.partition_full_mut(shape![BM, N]) };
        unsafe {
            store_view_tko_mut(
                &mut cp,
                output,
                [m, 0i32],
                ordering::Weak,
                scope::TileBlock,
                None,
                tma::Enabled,
            );
        }
    }
}
