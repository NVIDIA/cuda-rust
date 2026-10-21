/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
mod common;
#[cutile::module]
mod arithmetic {
    use cutile::core::*;
    fn add_capacity(input: Tile<i32, { [] }>) -> Tile<i32, { [] }> {
        let capacity: Tile<i32, { [] }> = scalar_to_tile(4i32);
        input + capacity
    }
    #[cutile::entry]
    fn folded(output: &mut Tensor<i32, { [1] }>) {
        let begin: Tile<i32, { [] }> = scalar_to_tile(29i32);
        let first = add_capacity(begin);
        let result = add_capacity(first);
        output.store(result.reshape(const_shape![1]));
    }
    #[cutile::entry]
    fn singleton(output: &mut Tensor<i32, { [1] }>) {
        let a: Tile<i32, { [] }> = scalar_to_tile(29i32);
        let b: Tile<i32, { [] }> = scalar_to_tile(4i32);
        let a = a.reshape(const_shape![1]);
        let b = b.reshape(const_shape![1]);
        output.store(a + b);
    }
    #[cutile::entry]
    fn vector(output: &mut Tensor<i32, { [2] }>) {
        let a = constant(29i32, const_shape![2]);
        let b = constant(4i32, const_shape![2]);
        output.store(a + b);
    }
    #[cutile::entry]
    fn scalar(output: &mut Tensor<i64, { [1] }>) {
        let a = -37i64;
        let b = 4i64;
        let result: Tile<i64, { [] }> = scalar_to_tile(a + b);
        output.store(result.reshape(const_shape![1]));
    }
    #[cutile::entry]
    fn dynamic(output: &mut Tensor<i32, { [1] }>, value: i32) {
        let begin: Tile<i32, { [] }> = scalar_to_tile(value);
        let result = add_capacity(begin);
        output.store(result.reshape(const_shape![1]));
    }
}
#[test]
fn folded_and_runtime_rank_zero_arithmetic_preserve_tile_type() {
    common::with_test_stack(|| {
        for entry in ["folded", "dynamic", "singleton", "vector", "scalar"] {
            let ir = common::compile_to_ir(
                arithmetic::__module_ast_self,
                "arithmetic",
                entry,
                &[],
                &[("output", &[1])],
                &[],
                &[],
                None,
                &Default::default(),
            )
            .unwrap();
            match entry {
                "folded" => assert!(ir.contains("constant <i32: 37>"), "{ir}"),
                "dynamic" => assert!(ir.contains(" = addi "), "{ir}"),
                "singleton" => assert!(ir.contains("tile<1xi32>"), "{ir}"),
                "vector" => assert!(ir.contains("tile<2xi32>"), "{ir}"),
                "scalar" => assert!(
                    ir.contains("constant <i64: -37>")
                        && ir.contains(" = addi ")
                        && ir.contains("tile<1xi64>"),
                    "{ir}"
                ),
                _ => unreachable!(),
            }
        }
    });
}
