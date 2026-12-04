/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
//! `t.reduce_axis::<DIM>(|a, b| ...)` / `t.scan_axis::<DIM>(|a, b| ..., dir)` — the
//! axis is bound in the turbofish. A bare combine closure is certified
//! structurally (reduce needs a commutative monoid, scan any monoid) and its
//! identity solved; a named `Monoid` (e.g. `Max`) is vouched instead. Reduce
//! returns `<Self as ReduceAlong<DIM>>::Reduced`; scan is shape-preserving.
use cutile::api;
use cutile::prelude::*;
use cutile_compiler::compiler::utils::CompileOptions;
use std::sync::Arc;
mod common;

#[cutile::module]
mod reduce_axis_module {
    use cutile::core::*;

    #[cutile::entry()]
    fn row_sum(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| a + b);
        out.store(r);
    }

    // Named-monoid arm: the operation comes from the catalog `Max` monoid.
    #[cutile::entry()]
    fn row_max(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Max);
        out.store(r);
    }

    // Certification cases: these type-check in Rust but the compiler must reject
    // them when it certifies the combine.
    #[cutile::entry()]
    fn row_diff(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| a - b); // not associative
        out.store(r);
    }
    #[cutile::entry()]
    fn row_dropb(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, _b| a); // projection: a semigroup, no identity
        out.store(r);
    }
    // Associative + commutative, but `2*a*b` has no in-type identity over i32
    // (it would be 1/2), so the certifier reports a semigroup and reduce rejects.
    #[cutile::entry()]
    fn row_scaled_i32(input: &mut Tensor<i32, { [4, 8] }>, out: &mut Tensor<i32, { [4] }>) {
        let t: Tile<i32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| 2 * a * b);
        out.store(r);
    }

    // Scan arm: inclusive prefix sum along dim 1 (shape-preserving).
    #[cutile::entry()]
    fn row_prefix_sum(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4, 8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.scan_axis::<1>(|a, b| a + b, reverse::Forward);
        out.store(r);
    }

    // Product scan: its identity is 1, not 0 — exercises the solved seed (a
    // fixed-zero seed would zero the whole row).
    #[cutile::entry()]
    fn row_prefix_prod(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4, 8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.scan_axis::<1>(|a, b| a * b, reverse::Forward);
        out.store(r);
    }

    // Harmonic-mean numerator: a reciprocal-conjugate commutative monoid
    // (identity +inf). Its combine lowers with division; the reduce path accepts
    // it because associativity is certified, not guessed from the opcodes.
    #[cutile::entry()]
    fn row_harmonic(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| 1.0f32 / (1.0f32 / a + 1.0f32 / b));
        out.store(r);
    }

    // Scaled product `2*a*b`: associative and commutative, with identity 1/2.
    // Pins the solved fractional (`Float`) identity through lowering.
    #[cutile::entry()]
    fn row_scaled_f32(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| 2.0f32 * a * b);
        out.store(r);
    }

    // Reduce along dim 0 (not dim 1): the axis is a real parameter, so the
    // result keeps dim 1 and the lowered op carries dim=0.
    #[cutile::entry()]
    fn col_sum(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [8] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<0>(|a, b| a + b);
        out.store(r);
    }

    // Log-sum-exp: a transport-of-structure commutative monoid (identity -inf).
    // exp/log have no element-level form, so instead of a combine region this
    // lowers as the three-stage composition `log(reduce(exp(t), +))`.
    #[cutile::entry()]
    fn row_logsumexp(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        // `exp`/`ln` are inherent `f32` methods, so the operands need an explicit
        // type (the blanket `Fn` impl leaves it ambiguous for method resolution).
        let r = t.reduce_axis::<1>(|a: f32, b: f32| (a.exp() + b.exp()).ln());
        out.store(r);
    }

    // Log2-sum-exp2: the base-2 conjugate, lowered as `log2(reduce(exp2(t), +))`.
    #[cutile::entry()]
    fn row_log2sumexp2(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a: f32, b: f32| (a.exp2() + b.exp2()).log2());
        out.store(r);
    }

    // Inline bitwise AND over u32: a commutative monoid whose identity is the
    // all-ones value, written as a bare closure rather than the named `BitAnd`.
    #[cutile::entry()]
    fn row_and_inline(input: &mut Tensor<u32, { [4, 8] }>, out: &mut Tensor<u32, { [4] }>) {
        let t: Tile<u32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(|a, b| a & b);
        out.store(r);
    }
}
use reduce_axis_module::{
    __module_ast_self, row_and_inline, row_log2sumexp2, row_logsumexp, row_max, row_prefix_prod,
    row_prefix_sum, row_sum,
};

fn scan_ir(entry: &str) -> Result<String, String> {
    common::compile_to_ir(
        __module_ast_self,
        "reduce_axis_module",
        entry,
        &[],
        &[("input", &[8, 1]), ("out", &[8, 1])],
        &[],
        &[],
        None,
        &CompileOptions::default(),
    )
    .map_err(|e| format!("{e:?}"))
}

fn try_ir(entry: &str) -> Result<String, String> {
    common::compile_to_ir(
        __module_ast_self,
        "reduce_axis_module",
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
fn reduce_axis_rejects_subtraction() {
    common::with_test_stack(|| {
        let err = try_ir("row_diff").expect_err("subtraction combine must be rejected");
        println!("row_diff: {err}");
        assert!(err.contains("not associative"), "message: {err}");
    });
}

#[test]
fn reduce_axis_rejects_dropped_operand() {
    common::with_test_stack(|| {
        let err = try_ir("row_dropb").expect_err("dropped-operand combine must be rejected");
        println!("row_dropb: {err}");
        // A projection is associative but has no identity: a semigroup, not a monoid.
        assert!(err.contains("semigroup"), "message: {err}");
    });
}

#[test]
fn reduce_axis_rejects_no_identity() {
    common::with_test_stack(|| {
        let err = try_ir("row_scaled_i32").expect_err("2*a*b over i32 has no in-type identity");
        println!("row_scaled_i32: {err}");
        assert!(
            err.contains("no identity") && err.contains("i32"),
            "message: {err}"
        );
    });
}

#[test]
fn reduce_axis_dim0_lowers() {
    common::with_test_stack(|| {
        let text = try_ir("col_sum").expect("reduce along dim 0 should lower");
        println!("{text}");
        assert!(
            text.contains("dim=0"),
            "reduce along dim 0, not a fixed dim 1: {text}"
        );
        assert!(
            text.contains("-> tile<8xf32>"),
            "dim 0 removed, dim 1 (= 8) kept: {text}"
        );
        assert!(text.contains("addf"), "the combine (a + b) lowers to addf");
    });
}

#[test]
fn reduce_axis_harmonic_conjugate_lowers() {
    common::with_test_stack(|| {
        // The reciprocal conjugate is a certified commutative monoid, so its
        // division-based combine lowers.
        let text = try_ir("row_harmonic").expect("harmonic combine is a commutative monoid");
        println!("{text}");
        assert!(text.contains("dim=1"), "reduce along dim 1");
        assert!(
            text.contains("divf"),
            "harmonic combine uses division: {text}"
        );
        assert!(
            text.contains("identities=[inf]"),
            "harmonic identity is +inf: {text}"
        );
    });
}

#[test]
fn reduce_axis_logsumexp_lowers_as_three_stages() {
    common::with_test_stack(|| {
        // log-sum-exp lowers by transport of structure: a tile-level `exp`
        // pre-map, a base `+` reduce seeded at 0, and a tile-level `log`
        // post-map. The combine region therefore holds `addf`, not exp/log.
        let text = try_ir("row_logsumexp").expect("log-sum-exp is a conjugate monoid");
        println!("{text}");
        assert!(text.contains("exp"), "pre-map exp over the tile: {text}");
        assert!(text.contains("log"), "post-map log over the result: {text}");
        assert!(text.contains("dim=1"), "reduce along dim 1: {text}");
        assert!(
            text.contains("addf"),
            "base combine is +, not exp/log: {text}"
        );
        assert!(
            text.contains("identities=[0]"),
            "base identity is 0 (overall identity -inf): {text}"
        );
        assert!(
            text.contains("-> tile<4xf32>"),
            "reduced rank-1 result: {text}"
        );
    });
}

#[test]
fn reduce_axis_log2sumexp2_lowers_as_three_stages() {
    common::with_test_stack(|| {
        // Base-2 analogue: `exp2` pre-map, base `+` reduce, `log2` post-map.
        let text = try_ir("row_log2sumexp2").expect("log2-sum-exp2 is a conjugate monoid");
        println!("{text}");
        assert!(text.contains("exp2"), "pre-map exp2: {text}");
        assert!(text.contains("log2"), "post-map log2: {text}");
        assert!(text.contains("addf"), "base combine is +: {text}");
        assert!(text.contains("identities=[0]"), "base identity 0: {text}");
    });
}

#[test]
fn reduce_axis_inline_bitand_lowers() {
    common::with_test_stack(|| {
        // A bare `|a, b| a & b` closure certifies as the AND monoid and lowers
        // like the named `BitAnd`: identity is the all-ones value (u32::MAX).
        let text = try_ir("row_and_inline").expect("inline AND is a commutative monoid");
        println!("{text}");
        assert!(text.contains("andi"), "bitwise AND lowers to andi: {text}");
        assert!(text.contains("dim=1"), "reduce along dim 1: {text}");
        assert!(
            text.contains("identities=[4294967295]"),
            "AND identity is all-ones (u32::MAX): {text}"
        );
    });
}

#[test]
fn reduce_axis_solves_fractional_identity() {
    common::with_test_stack(|| {
        // `2*a*b` over f32 is a commutative monoid with identity 1/2; the
        // compiler solves it and seeds the reduce with 0.5.
        let text = try_ir("row_scaled_f32").expect("2*a*b over f32 is a commutative monoid");
        println!("{text}");
        assert!(text.contains("mulf"), "the combine multiplies: {text}");
        assert!(
            text.contains("identities=[0.5]"),
            "solved identity is 1/2: {text}"
        );
    });
}

#[test]
fn reduce_axis_monoid_lowers() {
    common::with_test_stack(|| {
        let text = try_ir("row_sum").expect("sum reduce should lower");
        println!("{text}");
        assert!(text.contains("dim=1"), "reduce along dim 1");
        assert!(text.contains("-> tile<4xf32>"), "reduced rank-1 result");
        assert!(text.contains("addf"), "the combine (a + b) lowers to addf");
        assert!(
            text.contains("identities=[0]"),
            "sum identity solved to 0: {text}"
        );
    });
}

#[test]
fn reduce_axis_named_max_lowers() {
    common::with_test_stack(|| {
        let text = try_ir("row_max").expect("Max reduce should lower");
        println!("{text}");
        assert!(text.contains("dim=1") && text.contains("-> tile<4xf32>"));
        assert!(text.contains("maxf"), "Max's combine lowers to maxf");
        assert!(
            text.contains("identities=[-inf]"),
            "Max's identity is NEG_INFINITY"
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn reduce_axis_named_max_executes() {
    common::with_test_stack(|| {
        // row maxima are the last column: 7, 17, 27, 37.
        let host: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| (r * 10 + c) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4]).sync().expect("out");
        let (_, result) = row_max(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![7.0, 17.0, 27.0, 37.0]);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn reduce_axis_monoid_executes() {
    common::with_test_stack(|| {
        // row r, col c -> r*10 + c; row sum = 80r + 28.
        let host: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| (r * 10 + c) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4]).sync().expect("out");
        let (_, result) = row_sum(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![28.0, 108.0, 188.0, 268.0]);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn reduce_axis_logsumexp_executes() {
    common::with_test_stack(|| {
        // Small values so exp stays well-conditioned: col c -> c * 0.25.
        let host: Vec<f32> = (0..4)
            .flat_map(|_r| (0..8).map(move |c| c as f32 * 0.25))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4]).sync().expect("out");
        let (_, result) = row_logsumexp(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        // Every row is identical: log(sum_c exp(c * 0.25)).
        let want = (0..8).map(|c| (c as f32 * 0.25).exp()).sum::<f32>().ln();
        for g in got {
            assert!((g - want).abs() < 1e-4, "logsumexp {g} vs {want}");
        }
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn reduce_axis_log2sumexp2_executes() {
    common::with_test_stack(|| {
        // Exercises the exp2/log2 conjugation (and the exp2 ftz argument).
        let host: Vec<f32> = (0..4)
            .flat_map(|_r| (0..8).map(move |c| c as f32 * 0.25))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4]).sync().expect("out");
        let (_, result) = row_log2sumexp2(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        let want = (0..8).map(|c| (c as f32 * 0.25).exp2()).sum::<f32>().log2();
        for g in got {
            assert!((g - want).abs() < 1e-4, "log2sumexp2 {g} vs {want}");
        }
    });
}

#[test]
fn scan_axis_lowers_prefix_sum() {
    common::with_test_stack(|| {
        let text = scan_ir("row_prefix_sum").expect("scan should lower");
        println!("{text}");
        assert!(text.contains("scan"), "emits a scan op");
        assert!(text.contains("dim=1"), "scan along dim 1");
        assert!(
            text.contains("-> tile<4x8xf32>"),
            "scan is shape-preserving"
        );
        assert!(text.contains("addf"), "the combine (a + b) lowers to addf");
    });
}

#[test]
fn scan_axis_product_seeds_identity_one() {
    common::with_test_stack(|| {
        let text = scan_ir("row_prefix_prod").expect("product scan should lower");
        println!("{text}");
        assert!(text.contains("mulf"), "the product combine lowers to mulf");
        assert!(
            text.contains("identities=[1]"),
            "product scan seeds identity 1, not a fixed 0: {text}"
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn scan_axis_prefix_sum_executes() {
    common::with_test_stack(|| {
        // row r, col c -> r*10 + c; inclusive prefix sum along columns.
        let host: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| (r * 10 + c) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4, 8]).sync().expect("out");
        let (_, result) = row_prefix_sum(input.partition([4, 8]), out.partition([4, 8]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        let mut want = vec![0f32; 32];
        for r in 0..4 {
            let mut acc = 0.0;
            for c in 0..8 {
                acc += (r * 10 + c) as f32;
                want[r * 8 + c] = acc;
            }
        }
        assert_eq!(got, want);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn scan_axis_prefix_prod_executes() {
    common::with_test_stack(|| {
        // Small values so the running product stays exact in f32: col c -> c + 1.
        let host: Vec<f32> = (0..4)
            .flat_map(|_r| (0..8).map(move |c| (c + 1) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4, 8]).sync().expect("out");
        let (_, result) = row_prefix_prod(input.partition([4, 8]), out.partition([4, 8]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        let mut want = vec![0f32; 32];
        for r in 0..4 {
            let mut acc = 1.0;
            for c in 0..8 {
                acc *= (c + 1) as f32;
                want[r * 8 + c] = acc;
            }
        }
        assert_eq!(got, want);
    });
}
