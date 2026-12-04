/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
//! Argmax / argmin along a tile axis by bit-packing.
//!
//! Each element is encoded as a single `u64`: the high 32 bits hold a
//! monotonically-encoded float key (integer order == IEEE-754 order), and the
//! low 32 bits hold the column index. A single `reduce_axis::<1>(Max)` (argmax)
//! or `(Min)` (argmin) over the packed `u64` tile therefore selects the winning
//! value, and the surviving low 32 bits are the winning index. For argmax, ties
//! on the key resolve to the largest index; for argmin, to the smallest index.
use cutile::api;
use cutile::prelude::*;
use cutile_compiler::compiler::utils::CompileOptions;
use std::sync::Arc;
mod common;

#[cutile::module]
mod argmax_pack_module {
    use cutile::core::*;

    /// Monotonic float -> u64 key packed with the per-column index into one
    /// `u64` tile: `(key << 32) | index`.
    fn pack_keys(t: Tile<f32, { [4, 8] }>) -> Tile<u64, { [4, 8] }> {
        let shape = const_shape![4, 8];

        // Monotonic encode: for a positive float flip only the sign bit, for a
        // negative float flip all bits, so unsigned integer order matches float
        // order.
        let bits: Tile<i32, { [4, 8] }> = bitcast(t);
        let thirty_one: Tile<i32, { [4, 8] }> = constant(31i32, shape);
        let sign_broadcast: Tile<i32, { [4, 8] }> = shri(bits, thirty_one);
        // i32::MIN (0x8000_0000) as a literal: the AST lowerer wants a literal,
        // not an associated const.
        let sign_bit: Tile<i32, { [4, 8] }> = constant(-2147483648i32, shape);
        let mask: Tile<i32, { [4, 8] }> = ori(sign_broadcast, sign_bit);
        let key_i32: Tile<i32, { [4, 8] }> = xori(bits, mask);
        let key_u32: Tile<u32, { [4, 8] }> = bitcast(key_i32);
        let key_u64: Tile<u64, { [4, 8] }> = exti(key_u32);

        // Per-column index 0..7, broadcast across the rows.
        let offs: Tile<i32, { [8] }> = iota(const_shape![8]);
        let offs_row: Tile<i32, { [1, 8] }> = reshape(offs, const_shape![1, 8]);
        let idx_i32: Tile<i32, { [4, 8] }> = broadcast(offs_row, shape);
        let idx_u32: Tile<u32, { [4, 8] }> = bitcast(idx_i32);
        let idx_u64: Tile<u64, { [4, 8] }> = exti(idx_u32);

        // Pack: key in the high 32 bits, index in the low 32 bits. The key fits
        // in 32 bits, so shifting it into the high half cannot drop bits
        // (`NoUnsignedWrap` holds; `None` is not serializable for `shli`).
        let thirty_two: Tile<u64, { [4, 8] }> = constant(32u64, shape);
        let shifted: Tile<u64, { [4, 8] }> = shli(key_u64, thirty_two, overflow::NoUnsignedWrap);
        ori(shifted, idx_u64)
    }

    /// Low 32 bits of the winning packed value are the winning index. Masking off
    /// the packed key first makes the value fit in `u32`, so the narrowing is
    /// lossless (`NoUnsignedWrap` holds; a plain `None` truncate is not
    /// serializable for `trunci`).
    fn unpack_index(winner: Tile<u64, { [4] }>) -> Tile<i32, { [4] }> {
        let low_mask: Tile<u64, { [4] }> = constant(4294967295u64, const_shape![4]);
        let idx_u64: Tile<u64, { [4] }> = andi(winner, low_mask);
        let idx_u32: Tile<u32, { [4] }> = trunci(idx_u64, overflow::NoUnsignedWrap);
        bitcast(idx_u32)
    }

    #[cutile::entry()]
    fn row_argmax(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<i32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let packed: Tile<u64, { [4, 8] }> = pack_keys(t);
        let winner: Tile<u64, { [4] }> = packed.reduce_axis::<1>(Max);
        out.store(unpack_index(winner));
    }

    #[cutile::entry()]
    fn row_argmin(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<i32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let packed: Tile<u64, { [4, 8] }> = pack_keys(t);
        let winner: Tile<u64, { [4] }> = packed.reduce_axis::<1>(Min);
        out.store(unpack_index(winner));
    }
}

use argmax_pack_module::{__module_ast_self, row_argmax, row_argmin};

fn compile_ir(entry: &str) -> Result<String, String> {
    common::compile_to_ir(
        __module_ast_self,
        "argmax_pack_module",
        entry,
        &[],
        &[("input", &[8, 1]), ("out", &[1])],
        &[],
        &[],
        None,
        &CompileOptions::default(),
    )
    .map_err(|e| format!("{e:?}"))
}

#[test]
fn row_argmax_lowers() {
    common::with_test_stack(|| {
        let text = compile_ir("row_argmax").expect("argmax by bit-packing should lower");
        println!("\n=== ROW_ARGMAX MLIR ===\n{text}");
        assert!(text.contains("dim=1"), "reduce along dim 1: {text}");
        assert!(
            text.contains("-> tile<4xi64>"),
            "packed u64 reduce collapses to a rank-1 result: {text}"
        );
        assert!(
            text.contains("maxi"),
            "the packed-u64 Max combine lowers to maxi: {text}"
        );
        assert!(
            text.contains("shli") && text.contains("trunci"),
            "pack shifts left and the unpack truncates: {text}"
        );
    });
}

#[test]
fn row_argmin_lowers() {
    common::with_test_stack(|| {
        let text = compile_ir("row_argmin").expect("argmin by bit-packing should lower");
        println!("\n=== ROW_ARGMIN MLIR ===\n{text}");
        assert!(text.contains("dim=1"), "reduce along dim 1: {text}");
        assert!(
            text.contains("-> tile<4xi64>"),
            "packed u64 reduce collapses to a rank-1 result: {text}"
        );
        assert!(
            text.contains("mini"),
            "the packed-u64 Min combine lowers to mini: {text}"
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn row_argmax_executes() {
    common::with_test_stack(|| {
        // Distinct per-row maxima at known columns.
        #[rustfmt::skip]
        let host: Vec<f32> = vec![
            1.0, 9.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, // max at col 1
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, // max at col 7
            5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, // max at col 0
            -3.0, -1.0, -2.0, 7.0, -5.0, -6.0, -7.0, -8.0, // max at col 3
        ];
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<i32>(&[4]).sync().expect("out");
        let (_, result) = row_argmax(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<i32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![1, 7, 0, 3]);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn row_argmin_executes() {
    common::with_test_stack(|| {
        // Distinct per-row minima at known columns.
        #[rustfmt::skip]
        let host: Vec<f32> = vec![
            1.0, 9.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, // min at col 0
            8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, // min at col 7
            5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, // min at col 7
            -3.0, -1.0, -2.0, -9.0, -5.0, -6.0, -7.0, -8.0, // min at col 3
        ];
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<i32>(&[4]).sync().expect("out");
        let (_, result) = row_argmin(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<i32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![0, 7, 7, 3]);
    });
}
