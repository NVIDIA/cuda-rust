/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
//! Coverage across the monoid catalog: each operation (Max, Min, Sum, Prod,
//! BitAnd, BitOr, BitXor), spanning float, signed, and unsigned element types,
//! driven entirely through the `Monoid`/`Semigroup` traits.
use cutile::api;
use cutile::prelude::*;
use cutile_compiler::compiler::utils::CompileOptions;
use std::sync::Arc;
mod common;

#[cutile::module]
mod coverage_module {
    use cutile::core::*;

    #[cutile::entry()]
    fn max_f16(input: &mut Tensor<f16, { [4, 8] }>, out: &mut Tensor<f16, { [4] }>) {
        let t: Tile<f16, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Max);
        out.store(r);
    }
    #[cutile::entry()]
    fn min_f32(input: &mut Tensor<f32, { [4, 8] }>, out: &mut Tensor<f32, { [4] }>) {
        let t: Tile<f32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Min);
        out.store(r);
    }
    #[cutile::entry()]
    fn sum_i32(input: &mut Tensor<i32, { [4, 8] }>, out: &mut Tensor<i32, { [4] }>) {
        let t: Tile<i32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Sum);
        out.store(r);
    }
    #[cutile::entry()]
    fn prod_f64(input: &mut Tensor<f64, { [4, 8] }>, out: &mut Tensor<f64, { [4] }>) {
        let t: Tile<f64, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Prod);
        out.store(r);
    }
    #[cutile::entry()]
    fn and_u32(input: &mut Tensor<u32, { [4, 8] }>, out: &mut Tensor<u32, { [4] }>) {
        let t: Tile<u32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(BitAnd);
        out.store(r);
    }
    #[cutile::entry()]
    fn or_u32(input: &mut Tensor<u32, { [4, 8] }>, out: &mut Tensor<u32, { [4] }>) {
        let t: Tile<u32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(BitOr);
        out.store(r);
    }
    // u64 BitAnd: its all-ones identity is `u64::MAX`, which the integer
    // evaluator spells as `-1` in i64 and the encoder must narrow to all-ones.
    #[cutile::entry()]
    fn and_u64(input: &mut Tensor<u64, { [4, 8] }>, out: &mut Tensor<u64, { [4] }>) {
        let t: Tile<u64, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(BitAnd);
        out.store(r);
    }
    #[cutile::entry()]
    fn or_i16(input: &mut Tensor<i16, { [4, 8] }>, out: &mut Tensor<i16, { [4] }>) {
        let t: Tile<i16, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(BitOr);
        out.store(r);
    }
    #[cutile::entry()]
    fn xor_u8(input: &mut Tensor<u8, { [4, 8] }>, out: &mut Tensor<u8, { [4] }>) {
        let t: Tile<u8, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(BitXor);
        out.store(r);
    }
    #[cutile::entry()]
    fn max_i64(input: &mut Tensor<i64, { [4, 8] }>, out: &mut Tensor<i64, { [4] }>) {
        let t: Tile<i64, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Max);
        out.store(r);
    }
    #[cutile::entry()]
    fn prod_bf16(input: &mut Tensor<bf16, { [4, 8] }>, out: &mut Tensor<bf16, { [4] }>) {
        let t: Tile<bf16, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Prod);
        out.store(r);
    }
    // Integer product: its identity is 1, which the integer identity evaluator
    // must spell from `E::ONE` (a zero seed would make every product zero).
    #[cutile::entry()]
    fn prod_i32(input: &mut Tensor<i32, { [4, 8] }>, out: &mut Tensor<i32, { [4] }>) {
        let t: Tile<i32, { [4, 8] }> = input.load_tile(const_shape![4, 8], [0i32, 0i32]);
        let r = t.reduce_axis::<1>(Prod);
        out.store(r);
    }
}
use coverage_module::{__module_ast_self, and_u32, and_u64, min_f32, sum_i32};

fn ir(entry: &str) -> Result<String, String> {
    common::compile_to_ir(
        __module_ast_self,
        "coverage_module",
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
fn grid_lowers_each_op() {
    common::with_test_stack(|| {
        // (entry, op mnemonic, identity that would be WRONG for this op)
        let cases = [
            ("max_f16", "maxf", Some("identities=[0]")),
            ("min_f32", "minf", Some("identities=[0]")),
            ("sum_i32", "addi", None),
            ("prod_f64", "mulf", Some("identities=[0]")),
            ("and_u32", "andi", Some("identities=[0]")),
            ("or_u32", "ori", None),
            ("or_i16", "ori", None),
            ("xor_u8", "xori", None),
            ("max_i64", "maxi", Some("identities=[0]")),
            ("prod_bf16", "mulf", Some("identities=[0]")),
            ("prod_i32", "muli", Some("identities=[0]")),
            ("and_u64", "andi", None),
        ];
        let mut failures = Vec::new();
        for (entry, mnemonic, wrong_ident) in cases {
            match ir(entry) {
                Err(e) => {
                    println!("{entry}: COMPILE ERROR: {e}");
                    failures.push(format!("{entry}: {e}"));
                }
                Ok(text) => {
                    let line = text
                        .lines()
                        .find(|l| l.contains("dim=") && l.contains("identities"))
                        .unwrap_or("(none)")
                        .trim();
                    println!("{entry}: {line}");
                    let mut ok = text.contains(mnemonic)
                        && line.contains("dim=1")
                        && line.contains("-> tile<4x");
                    if let Some(wrong) = wrong_ident {
                        ok &= !line.contains(wrong);
                    }
                    if !ok {
                        failures.push(format!("{entry}: wrong IR: {line}"));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "grid failures:\n{}",
            failures.join("\n")
        );
    });
}

/// A 16-bit reduce lowers like every other width: the integer arm of
/// `compile_binary_op` handles `i16`/`u16`, so an in-region scalar op on a
/// 16-bit tile produces a value.
#[test]
fn sixteen_bit_scalar_ops_lower() {
    common::with_test_stack(|| {
        let text = ir("or_i16").expect("compile or_i16");
        let line = text
            .lines()
            .find(|l| l.contains("dim=") && l.contains("identities"))
            .unwrap_or("(none)");
        println!("or_i16: {}", line.trim());
        assert!(
            text.contains("ori"),
            "16-bit BitOr must lower to ori:\n{text}"
        );
        assert!(
            line.contains("dim=1") && line.contains("-> tile<4x"),
            "shape:\n{line}"
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn sum_i32_executes() {
    common::with_test_stack(|| {
        // row r, col c -> r*10 + c; row sum = 80r + 28.
        let host: Vec<i32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| r * 10 + c))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<i32>(&[4]).sync().expect("out");
        let (_, result) = sum_i32(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<i32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![28, 108, 188, 268]);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn and_u32_executes() {
    common::with_test_stack(|| {
        // Every column in row r is !(1<<r); the AND of the row is !(1<<r),
        // and with the all-ones identity the bit stays cleared.
        let host: Vec<u32> = (0..4)
            .flat_map(|r| (0..8).map(move |_| !(1u32 << r)))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<u32>(&[4]).sync().expect("out");
        let (_, result) = and_u32(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<u32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![!1u32, !2u32, !4u32, !8u32]);
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn and_u64_executes() {
    common::with_test_stack(|| {
        // Each row clears one high bit; the all-ones (u64::MAX) identity must
        // keep the other 63 bits set. A sign-truncated identity would wrongly
        // clear the high bits, so this exercises the `-1`->all-ones narrowing.
        let host: Vec<u64> = (0..4)
            .flat_map(|r| (0..8).map(move |_| !(1u64 << (r + 60))))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<u64>(&[4]).sync().expect("out");
        let (_, result) = and_u64(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<u64> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(
            got,
            vec![!(1u64 << 60), !(1u64 << 61), !(1u64 << 62), !(1u64 << 63)]
        );
    });
}

#[test]
#[ignore = "GPU: run via Modal"]
fn min_f32_executes() {
    common::with_test_stack(|| {
        // row r, col c -> (r*10 + c) as f32; row min = first column = 10r.
        let host: Vec<f32> = (0..4)
            .flat_map(|r| (0..8).map(move |c| (r * 10 + c) as f32))
            .collect();
        let input = api::copy_host_vec_to_device(&Arc::new(host))
            .sync()
            .expect("in")
            .reshape(&[4, 8])
            .expect("reshape");
        let out = api::zeros::<f32>(&[4]).sync().expect("out");
        let (_, result) = min_f32(input.partition([4, 8]), out.partition([4]))
            .grid((1, 1, 1))
            .sync()
            .expect("launch");
        let got: Vec<f32> = result.unpartition().to_host_vec().sync().expect("host");
        assert_eq!(got, vec![0.0, 10.0, 20.0, 30.0]);
    });
}

/// The catalog's identities are a function of both the operation and the
/// element type (`Max` over `f32` is `NEG_INFINITY`, over `i32` is `MIN`).
#[test]
fn catalog_identities_are_per_op_and_type() {
    use cutile::core::{Max, Min, Monoid, Prod, Sum};
    assert_eq!(<Max as Monoid<f32>>::IDENTITY, f32::NEG_INFINITY);
    assert_eq!(<Max as Monoid<i32>>::IDENTITY, i32::MIN);
    assert_eq!(<Min as Monoid<f32>>::IDENTITY, f32::INFINITY);
    assert_eq!(<Min as Monoid<i32>>::IDENTITY, i32::MAX);
    assert_eq!(<Sum as Monoid<i32>>::IDENTITY, 0);
    assert_eq!(<Prod as Monoid<f64>>::IDENTITY, 1.0);
}
