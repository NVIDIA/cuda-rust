/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
//! The `scan`/`scan_sum` lowering honors its `dim` and `identity` arguments.
//! A prefix scan is shape-preserving, so the result tile has the same shape as
//! the operand. The product scan pins the identity: it must seed with 1, since
//! a zero seed would collapse every prefix to zero.
use cutile::api;
use cutile::prelude::*;
use cutile_compiler::compiler::utils::CompileOptions;
use std::sync::Arc;
mod common;

#[cutile::module]
mod scan_module {
    use cutile::core::*;

    // Prefix sum along dim 1 (identity 0), forward.
    #[cutile::entry()]
    fn row_cumsum(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4, 8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = scan_sum(t, 1i32, reverse::Forward, 0.0f32);
        out.store(r);
    }

    // Prefix product along dim 1, forward. The identity must be 1: a zero seed
    // would collapse every prefix to zero.
    #[cutile::entry()]
    fn row_cumprod(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4, 8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r: Tile<f32, { [4, 8] }> = scan(t, 1i32, reverse::Forward, 1.0f32, |a, b| a * b);
        out.store(r);
    }

    // Unsigned BitAnd scan: the identity is all-ones (`u32::MAX`). The identity
    // evaluator must use the unsigned bound, not the signed one, or the high bit
    // of the seed is cleared and the scan is wrong.
    #[cutile::entry()]
    fn row_and_u32(input: &mut Tensor<u32, { [4, 8] }>, out: &mut Tensor<u32, { [4, 8] }>) {
        let t: Tile<u32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.scan_axis::<1>(BitAnd, reverse::Forward);
        out.store(r);
    }

    // Reverse (suffix) scan: the direction is threaded, not fixed to forward.
    #[cutile::entry()]
    fn row_suffix_sum(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4, 8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.scan_axis::<1>(Sum, reverse::Reverse);
        out.store(r);
    }
}
use scan_module::{__module_ast_self, row_cumsum};

fn ir(entry: &str) -> String {
    common::compile_to_ir(
        __module_ast_self,
        "scan_module",
        entry,
        &[],
        &[("input", &[8, 1]), ("out", &[8, 1])],
        &[],
        &[],
        None,
        &CompileOptions::default(),
    )
    .expect("compile")
}

#[test]
fn cumsum_honors_dim_and_identity() {
    common::with_test_stack(|| {
        let text = ir("row_cumsum");
        println!("{text}");
        assert!(text.contains("scan"), "lowers to a scan op");
        assert!(text.contains("dim=1"), "scan runs along dim 1");
        assert!(text.contains("identities=[0]"), "sum identity is 0");
    });
}

#[test]
fn cumprod_identity_is_one_not_zero() {
    common::with_test_stack(|| {
        let text = ir("row_cumprod");
        println!("{text}");
        assert!(text.contains("dim=1"), "dim 1 is honored");
        assert!(text.contains("mulf"), "the combine (a * b) lowers to mulf");
        assert!(
            text.contains("identities=[1]"),
            "product scan must seed identity 1, else every prefix is zero"
        );
    });
}

#[test]
fn unsigned_scan_identity_is_not_sign_truncated() {
    common::with_test_stack(|| {
        let text = ir("row_and_u32");
        println!("{text}");
        assert!(text.contains("andi"), "u32 BitAnd lowers to andi");
        assert!(text.contains("dim=1"), "scan runs along dim 1");
        assert!(
            !text.contains("2147483647"),
            "u32 BitAnd seed must be the unsigned all-ones, not sign-truncated to i32::MAX: {text}"
        );
    });
}

#[test]
fn reverse_scan_threads_direction() {
    common::with_test_stack(|| {
        let text = ir("row_suffix_sum");
        println!("{text}");
        assert!(text.contains("scan"), "lowers to a scan op");
        assert!(text.contains("dim=1"), "scan runs along dim 1");
        assert!(
            text.contains("reverse=true"),
            "reverse direction must be threaded, not fixed to forward: {text}"
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn cumsum_executes() {
    common::with_test_stack(|| {
        // row r, col c -> r*10 + c; inclusive prefix sum along c:
        // out[r][c] = sum_{k=0..=c} (r*10 + k) = (c+1)*r*10 + c*(c+1)/2.
        let host: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| (r * 10 + c) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4, 8]).sync().expect("out");
        let (_, result) = row_cumsum(input.partition([4, 8]), out.partition([4, 8]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        let want: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| ((c + 1) * r * 10 + c * (c + 1) / 2) as f32))
            .collect();
        assert_eq!(got, want);
    });
}
