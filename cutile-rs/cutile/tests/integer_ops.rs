/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cutile::compile_api::KernelCompiler;
use cutile_compiler::compiler::utils::CompileOptions;

mod common;

#[cutile::module]
mod integer_ops_module {

    use cutile::core::*;

    #[cutile::entry()]
    fn maxi_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        // Test integer maximum operation
        let x: Tile<i64, S> = load_tile_mut(output);
        let y: Tile<i64, S> = load_tile_mut(output);
        let result: Tile<i64, S> = maxi(x, y);
        output.store(result);
    }

    #[cutile::entry()]
    fn mini_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        // Test integer minimum operation
        let x: Tile<i64, S> = load_tile_mut(output);
        let y: Tile<i64, S> = load_tile_mut(output);
        let result: Tile<i64, S> = mini(x, y);
        output.store(result);
    }

    #[cutile::entry()]
    fn mulhii_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        // Test multiply high operation
        let x: Tile<i64, S> = load_tile_mut(output);
        let y: Tile<i64, S> = load_tile_mut(output);
        let result: Tile<i64, S> = mulhii(x, y);
        output.store(result);
    }

    #[cutile::entry()]
    fn maxi_unsigned_kernel<const S: [i32; 1]>(output: &mut Tensor<u32, S>) {
        // Test integer maximum with unsigned types
        let x: Tile<u32, S> = load_tile_mut(output);
        let y: Tile<u32, S> = load_tile_mut(output);
        let result: Tile<u32, S> = maxi(x, y);
        output.store(result);
    }

    #[cutile::entry()]
    fn named_integer_arithmetic_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let x: Tile<i64, S> = load_tile_mut(output);
        let one: Tile<i64, S> = constant(1i64, output.shape());

        let sum: Tile<i64, S> = addi(x, one, overflow::NoSignedWrap);
        let diff: Tile<i64, S> = subi(sum, one, overflow::NoSignedWrap);
        let product: Tile<i64, S> = muli(diff, one, overflow::NoSignedWrap);
        let quotient: Tile<i64, S> = divi(product, one, rounding::Zero);
        let result: Tile<i64, S> = remi(quotient, one);
        output.store(result);
    }

    #[cutile::entry()]
    fn overflow_none_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let x: Tile<i64, S> = output.load();
        let one: Tile<i64, S> = constant(1i64, output.shape());
        let sum = addi(x, one, overflow::None);
        let diff = subi(sum, one, overflow::None);
        let product = muli(diff, x, overflow::None);
        let shifted = shli(product, one, overflow::None);
        let negated = negi(shifted, overflow::None);
        let narrowed: Tile<i32, S> = trunci(negated, overflow::None);
        let result: Tile<i64, S> = exti(narrowed);
        output.store(result);
    }

    #[cutile::entry()]
    fn cmpi_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let x: Tile<i64, S> = load_tile_mut(output);
        let y: Tile<i64, S> = constant(1i64, output.shape());
        let mask: Tile<bool, S> = cmpi(x, y, predicate::GreaterThanOrEqual);
        let result: Tile<i64, S> = select(mask, x, y);
        output.store(result);
    }

    /// Adds 200 to each element and subtracts 150. Both literals are above
    /// 127, which is `i8::MAX`.
    #[cutile::entry()]
    fn high_unsigned_literal_kernel<const S: [i32; 1]>(output: &mut Tensor<u8, S>) {
        let x: Tile<u8, S> = load_tile_mut(output);
        let high: u8 = 200u8;
        let highs: Tile<u8, S> = broadcast_scalar(high, output.shape());
        let mids: Tile<u8, S> = constant(150u8, output.shape());
        output.store(x + highs - mids);
    }
}

use integer_ops_module::__module_ast_self;

fn compile_ir(function_name: &str, generics: &[String], strides: &[(&str, &[i32])]) -> String {
    common::compile_to_ir(
        __module_ast_self,
        "integer_ops_module",
        function_name,
        generics,
        strides,
        &[],
        &[],
        None,
        &CompileOptions::default(),
    )
    .expect("Failed.")
}

#[test]
fn compile_maxi() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir("maxi_kernel", &[128.to_string()], &[("output", &[1])]);
        println!("\n=== MAXI MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("= maxi"),
            "Expected maxi operation in MLIR output"
        );
        assert!(
            module_op_str.contains("signed"),
            "Expected signedness attribute in maxi operation"
        );

        println!("\n✓ maxi operation verified in MLIR output");
    });
}

#[test]
fn compile_mini() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir("mini_kernel", &[128.to_string()], &[("output", &[1])]);
        println!("\n=== MINI MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("= mini"),
            "Expected mini operation in MLIR output"
        );
        assert!(
            module_op_str.contains("signed"),
            "Expected signedness attribute in mini operation"
        );
    });
}

#[test]
fn compile_mulhii() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir("mulhii_kernel", &[128.to_string()], &[("output", &[1])]);
        println!("\n=== MULHII MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("= mulhii"),
            "Expected mulhii operation in MLIR output"
        );

        println!("\n✓ mulhii operation verified in MLIR output");
    });
}

#[test]
fn compile_maxi_unsigned() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "maxi_unsigned_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== MAXI UNSIGNED MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("= maxi"),
            "Expected maxi operation in MLIR output"
        );
        assert!(
            module_op_str.contains("unsigned"),
            "Expected unsigned signedness attribute in maxi operation"
        );

        println!("\n✓ maxi with unsigned types verified in MLIR output");
    });
}

#[test]
fn compile_named_integer_arithmetic() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "named_integer_arithmetic_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== NAMED INTEGER ARITHMETIC MLIR ===\n{}", module_op_str);

        for op in ["addi", "subi", "muli", "divi", "remi"] {
            assert!(
                module_op_str.contains(format!("= {op}").as_str()),
                "Expected {op} operation in MLIR output"
            );
        }
        assert!(
            module_op_str.contains("overflow"),
            "Expected overflow attributes in named integer arithmetic"
        );
    });
}

#[test]
fn named_integer_arithmetic_serializes_bytecode() {
    let artifacts = KernelCompiler::new(
        __module_ast_self,
        "integer_ops_module",
        "named_integer_arithmetic_kernel",
    )
    .target("sm_120")
    .generics(vec!["128".to_owned()])
    .strides(&[("output", &[1])])
    .compile()
    .expect("named integer arithmetic should compile");
    let bytecode = artifacts
        .bytecode()
        .expect("divi/remi signedness must serialize to Tile IR bytecode");
    assert!(!bytecode.is_empty());
}

#[test]
fn overflow_none_serializes_bytecode() {
    common::with_test_stack(|| {
        for version in cutile_ir::bytecode::BytecodeVersion::SUPPORTED {
            let artifacts = KernelCompiler::new(
                __module_ast_self,
                "integer_ops_module",
                "overflow_none_kernel",
            )
            .target("sm_120")
            .generics(vec!["128".to_owned()])
            .strides(&[("output", &[1])])
            .bytecode_version(version)
            .compile()
            .expect("overflow::None calls should compile");
            let ir = artifacts.ir_text();
            for op in ["addi", "subi", "muli", "shli", "negi", "trunci"] {
                assert!(ir.contains(&format!("= {op}")), "missing {op}: {ir}");
            }
            let bytecode = artifacts
                .bytecode()
                .expect("overflow::None calls should serialize, not just print IR");
            cutile_ir::decode_bytecode(&bytecode).expect("valid bytecode");
        }
    });
}

#[test]
fn compile_cmpi() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir("cmpi_kernel", &[128.to_string()], &[("output", &[1])]);
        println!("\n=== CMPI MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("= cmpi"),
            "Expected cmpi operation in MLIR output"
        );
        assert!(
            module_op_str.contains("signed"),
            "Expected inferred signedness on cmpi"
        );
        assert!(
            module_op_str.contains("select"),
            "Expected select consuming the cmpi mask"
        );
    });
}

/// A constant holds the bits of an unsigned literal that is above the
/// maximum of the signed type of its width. `200u8` is the byte `-56i8`,
/// and Tile IR prints it as -56.
#[test]
fn compile_high_unsigned_literal() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "high_unsigned_literal_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== HIGH UNSIGNED LITERAL MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("constant <i8: -56> : tile<i8>"),
            "Expected the scalar literal `200u8` as the byte -56"
        );
        assert!(
            module_op_str.contains("i8: -106>"),
            "Expected the tile constant `150u8` as the byte -106"
        );
        assert!(
            !module_op_str.contains("i8: 0>"),
            "Expected no literal to be stored as zero"
        );
    });
}
