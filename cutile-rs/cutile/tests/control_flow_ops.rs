/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
use cutile::{self, api::*, tensor::*, tile_kernel::*};
use cutile_compiler::compiler::utils::CompileOptions;

mod common;

#[cutile::module]
mod control_flow_ops_module {

    use cutile::core::*;

    #[cutile::entry()]
    fn control_flow_test_kernel<const S: [i32; 1]>(
        output: &mut Tensor<f32, S>,
        dynamic_value: i32,
    ) {
        // Test what control flow operations are generated
        let mut sum: Tile<f32, S> = load_tile_mut(output);

        // Test for loop (should generate cuda_tile.for)
        for _i in 0i32..10i32 {
            sum = sum + sum;
        }

        // Test if/else (should generate cuda_tile.if with yield)
        if dynamic_value < 5i32 {
            sum = sum + sum;
        } else {
            sum = sum - sum;
        }

        output.store(sum);
    }

    #[cutile::entry()]
    fn break_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        // Test break statement in infinite loop
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        loop {
            sum = sum + sum;
            i = i + 1i32;
            if i >= 2i32 {
                break;
            }
        }
        output.store(sum);
    }

    /// Doubles the tile twice. The `continue` and the `break` have the
    /// label of their own loop.
    #[cutile::entry()]
    fn labeled_exit_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        'rounds: loop {
            sum = sum + sum;
            i = i + 1i32;
            if i < 2i32 {
                continue 'rounds;
            }
            break 'rounds;
        }
        output.store(sum);
    }

    /// The `break` has the label of the outer loop. The compiler rejects it.
    #[cutile::entry()]
    fn outer_break_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        'rounds: loop {
            loop {
                sum = sum + sum;
                i = i + 1i32;
                if i >= 2i32 {
                    break 'rounds;
                }
            }
        }
        output.store(sum);
    }

    /// The `continue` has the label of the outer loop. The compiler rejects
    /// it.
    #[cutile::entry()]
    fn outer_continue_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        'rounds: while i < 4i32 {
            i = i + 1i32;
            let mut j: i32 = 0;
            while j < 4i32 {
                j = j + 1i32;
                if j >= 2i32 {
                    continue 'rounds;
                }
                sum = sum + sum;
            }
        }
        output.store(sum);
    }

    #[cutile::entry()]
    fn if_return_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>, conditional: bool) {
        let mut val: Tile<i64, S> = output.load();
        let result: Tile<i64, S> = if conditional {
            val = val + val;
            constant(2, val.shape())
        } else {
            val = val + val + val;
            constant(3, val.shape())
        };
        val = val + result;
        output.store(val);
    }

    /// Adds one in each round of two loops over inclusive ranges. The loops
    /// run `last + 1` rounds and four rounds.
    #[cutile::entry()]
    fn inclusive_range_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, last: i32) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for _i in 0i32..=last {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        for _i in 1i32..=4i32 {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// Adds one for each number in `0..=last`. `last` is the largest element
    /// of `output`, read from a tile as a scalar.
    #[cutile::entry()]
    fn inclusive_range_from_tile_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i32, S>) {
        let held: Tile<i32, S> = load_tile_mut(output);
        let largest: Tile<i32, { [] }> = reduce_max(held, 0i32);
        let last: i32 = tile_to_scalar(largest);
        let mut acc: Tile<i32, S> = constant(0i32, output.shape());
        for _i in 0i32..=last {
            let ones: Tile<i32, S> = constant(1i32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// The end of the range is the maximum value of `i32`. The compiler
    /// rejects this kernel.
    #[cutile::entry()]
    fn inclusive_range_to_i32_max_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for _i in 2147483640i32..=2147483647i32 {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// The end of the range is the maximum value of `u32`. The compiler
    /// rejects this kernel.
    #[cutile::entry()]
    fn inclusive_range_to_u32_max_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for _i in 4294967290u32..=4294967295u32 {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    #[cutile::entry()]
    fn while_loop_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        // Test while loop
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut counter: i32 = 0i32;

        while counter < 10i32 {
            sum = sum + sum;
            counter = counter + 1i32;
        }

        output.store(sum);
    }

    /// Doubles the tile twice. One statement follows the `break` and one
    /// follows the `continue`. Both statements are unreachable.
    #[cutile::entry()]
    #[allow(unreachable_code, unused_assignments)]
    fn statement_after_exit_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        loop {
            sum = sum + sum;
            i = i + 1i32;
            if i < 2i32 {
                continue;
                i = 100i32;
            }
            if i >= 2i32 {
                break;
                i = 0i32;
            }
        }
        output.store(sum);
    }

    /// Doubles the tile twice. The `continue` and the `break` are each in a
    /// nested block.
    #[cutile::entry()]
    fn exit_in_block_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut i: i32 = 0;
        loop {
            sum = sum + sum;
            i = i + 1i32;
            if i < 2i32 {
                {
                    continue;
                }
            }
            if i >= 2i32 {
                {
                    break;
                }
            }
        }
        output.store(sum);
    }

    #[cutile::entry()]
    fn infinite_loop_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        // Test infinite loop
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        let mut counter: i32 = 0i32;

        // Simulate loop with while instead
        while counter < 10i32 {
            sum = sum + sum;
            counter = counter + 1i32;
        }

        output.store(sum);
    }

    #[cutile::entry()]
    fn step_by_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        for _i in (0i32..100i32).step_by(10) {
            sum = sum + sum;
        }
        output.store(sum);
    }

    /// Doubles the tile once for each number in `0i64..rounds`.
    #[cutile::entry()]
    fn wide_range_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, rounds: i64) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        for _i in 0i64..rounds {
            sum = sum + sum;
        }
        output.store(sum);
    }

    /// Doubles the tile once for each number in `0u8..3u8`.
    #[cutile::entry()]
    fn byte_range_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut sum: Tile<f32, S> = load_tile_mut(output);
        for _i in 0u8..3u8 {
            sum = sum + sum;
        }
        output.store(sum);
    }

    /// Adds the loaded tile to itself once for each number in `first..4`,
    /// an `i64` range. `first` is the smallest element of `output`, read
    /// from a tile as a scalar.
    #[cutile::entry()]
    fn wide_range_from_tile_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let held: Tile<i64, S> = load_tile_mut(output);
        let smallest: Tile<i64, { [] }> = reduce_min(held, 0i32);
        let first: i64 = tile_to_scalar(smallest);
        let mut acc: Tile<i64, S> = held;
        for _i in first..4i64 {
            acc = acc + held;
        }
        output.store(acc);
    }

    #[cutile::entry()]
    fn assume_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        // Test assume operation - provides optimization hints to compiler
        // Note: Using i64 tensor because bounded predicate only works with integers
        let tile: Tile<i64, S> = load_tile_mut(output);

        // Tell compiler to assume tile values are non-negative (bounded<0, ?>)
        // This can enable additional optimizations
        // Using Melih's const-generic assume_bounds_lower with lower bound of 0
        let assumed_tile: Tile<i64, S> = unsafe { assume_bounds_lower::<_, 0>(tile) };

        // Use the assumed tile
        let result: Tile<i64, S> = assumed_tile + constant(1i64, output.shape());

        output.store(result);
    }

    /// Adds one for each number in `first..last`, a range of unsigned
    /// integers.
    #[cutile::entry()]
    fn unsigned_range_test_kernel<const S: [i32; 1]>(
        output: &mut Tensor<f32, S>,
        first: u32,
        last: u32,
    ) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for _i in first..last {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// Adds one for each number in `0u32..last`.
    #[cutile::entry()]
    fn unsigned_counter_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, last: u32) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for _i in 0u32..last {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// Adds one for each number in `0u8..200u8` from 128 up. The range is
    /// constant, and its last number is above `i8::MAX`.
    #[cutile::entry()]
    fn narrow_unsigned_range_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for i in 0u8..200u8 {
            if i >= 128u8 {
                let ones: Tile<f32, S> = constant(1.0f32, output.shape());
                acc = acc + ones;
            }
        }
        output.store(acc);
    }

    /// Adds one for each number from 2000000000 up among `0`, `1000000000`,
    /// `2000000000` and `3000000000`. The range is constant, and its end,
    /// 4000000000, is above `i32::MAX`.
    #[cutile::entry()]
    fn high_unsigned_range_test_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        for i in (0u32..(2000000000u32 + 2000000000u32)).step_by(1000000000) {
            if i >= 2000000000u32 {
                let ones: Tile<f32, S> = constant(1.0f32, output.shape());
                acc = acc + ones;
            }
        }
        output.store(acc);
    }

    #[cutile::entry()]
    fn assume_non_negative_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let tile: Tile<i64, S> = load_tile_mut(output);

        // Assume values are non-negative (>= 0) using Melih's const-generic version
        let non_neg_tile: Tile<i64, S> = unsafe { assume_bounds_lower::<_, 0>(tile) };

        let result: Tile<i64, S> = non_neg_tile + constant(1i64, output.shape());
        output.store(result);
    }

    #[cutile::entry()]
    fn assume_div_by_test_kernel<const S: [i32; 1]>(output: &mut Tensor<i64, S>) {
        let tile: Tile<i64, S> = load_tile_mut(output);

        // Assume all values are divisible by 16 (using Melih's const generic version)
        let aligned_tile: Tile<i64, S> = unsafe { assume_div_by::<_, 16>(tile) };

        let result: Tile<i64, S> = aligned_tile + constant(1i64, output.shape());
        output.store(result);
    }

    #[cutile::entry()]
    fn assume_same_elements_test_kernel<const S: [i32; 2]>(output: &mut Tensor<i64, S>) {
        let tile: Tile<i64, S> = load_tile_mut(output);

        // Assume groups of size 2 along dim 0, size 4 along dim 1 have same elements
        // Using Melih's const-generic pattern instead of runtime parameters
        let same_tile: Tile<i64, S> = unsafe { assume_same_elements_2d::<_, 2, 4>(tile) };

        let result: Tile<i64, S> = same_tile + constant(1i64, output.shape());
        output.store(result);
    }

    /// Repro: for loop inside if doesn't propagate mutable variable.
    /// collect_mutated_variables_from_block doesn't recurse into
    /// nested control flow (for/while/if), so the if op doesn't
    /// yield acc, and post-if code uses the stale pre-if value.
    #[cutile::entry()]
    fn if_for_carry_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, flag: i32) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if flag > 0i32 {
            for _i in 0i32..10i32 {
                let ones: Tile<f32, S> = constant(1.0f32, output.shape());
                acc = acc + ones;
            }
        } else {
            acc = acc;
        }
        output.store(acc);
    }

    /// Same repro but with const generic flag (closer to Yinuo's report).
    #[cutile::entry()]
    fn if_for_carry_const_kernel<const S: [i32; 1], const FLAG: i32, const N: i32>(
        output: &mut Tensor<f32, S>,
    ) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if FLAG > 0i32 {
            for _i in 0i32..N {
                let ones: Tile<f32, S> = constant(1.0f32, output.shape());
                acc = acc + ones;
            }
        } else {
            acc = acc;
        }
        output.store(acc);
    }

    /// if/else as a tile expression: `let result = if cond { a } else { b };`
    #[cutile::entry()]
    fn if_else_tile_expr_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, flag: i32) {
        let ones: Tile<f32, S> = constant(1.0f32, output.shape());
        let twos: Tile<f32, S> = constant(2.0f32, output.shape());
        let result: Tile<f32, S> = if flag > 0i32 { ones } else { twos };
        output.store(result);
    }

    /// else-if as a tile expression: nested ifs in Rust source syntax.
    #[cutile::entry()]
    fn else_if_tile_expr_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, flag: i32) {
        let ones: Tile<f32, S> = constant(1.0f32, output.shape());
        let twos: Tile<f32, S> = constant(2.0f32, output.shape());
        let threes: Tile<f32, S> = constant(3.0f32, output.shape());
        let result: Tile<f32, S> = if flag < 0i32 {
            ones
        } else if flag < 1i32 {
            twos
        } else {
            threes
        };
        output.store(result);
    }

    /// else-if carrying a mutable variable through every branch.
    #[cutile::entry()]
    fn else_if_carry_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, flag: i32) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if flag < 0i32 {
            acc = acc + constant(1.0f32, output.shape());
        } else if flag < 1i32 {
            acc = acc + constant(2.0f32, output.shape());
        } else {
            acc = acc + constant(3.0f32, output.shape());
        }
        output.store(acc);
    }

    /// Nested mutation: for-in-if with runtime condition.
    /// The for loop mutates `acc` inside a dynamic if branch.
    #[cutile::entry()]
    fn nested_for_in_if_kernel<const S: [i32; 1]>(output: &mut Tensor<f32, S>, flag: i32) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if flag > 0i32 {
            for _i in 0i32..5i32 {
                let twos: Tile<f32, S> = constant(2.0f32, output.shape());
                acc = acc + twos;
            }
        } else {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// Nested mutation: for-in-if with const condition (const-folded path).
    #[cutile::entry()]
    fn nested_for_in_if_const_kernel<const S: [i32; 1], const FLAG: i32>(
        output: &mut Tensor<f32, S>,
    ) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if FLAG > 0i32 {
            for _i in 0i32..5i32 {
                let twos: Tile<f32, S> = constant(2.0f32, output.shape());
                acc = acc + twos;
            }
        } else {
            let ones: Tile<f32, S> = constant(1.0f32, output.shape());
            acc = acc + ones;
        }
        output.store(acc);
    }

    /// Deeply nested: if-in-for-in-if with const outer condition.
    /// Outer if is const-folded, for loop runs 4 times, inner if uses runtime flag.
    #[cutile::entry()]
    fn nested_if_for_if_kernel<const S: [i32; 1], const OUTER: i32>(
        output: &mut Tensor<f32, S>,
        inner_flag: i32,
    ) {
        let mut acc: Tile<f32, S> = constant(0.0f32, output.shape());
        if OUTER > 0i32 {
            for _i in 0i32..4i32 {
                if inner_flag > 0i32 {
                    let threes: Tile<f32, S> = constant(3.0f32, output.shape());
                    acc = acc + threes;
                } else {
                    acc = acc;
                }
            }
        } else {
            acc = acc;
        }
        output.store(acc);
    }
}

use control_flow_ops_module::{
    __module_ast_self, break_test_kernel, else_if_carry_kernel, else_if_tile_expr_kernel,
    if_else_tile_expr_kernel, if_for_carry_const_kernel, if_for_carry_kernel,
    if_return_test_kernel, nested_for_in_if_const_kernel, nested_for_in_if_kernel,
    nested_if_for_if_kernel,
};

fn compile_ir(function_name: &str, generics: &[String], strides: &[(&str, &[i32])]) -> String {
    common::compile_to_ir(
        __module_ast_self,
        "control_flow_ops_module",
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
fn compile_control_flow_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "control_flow_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== CONTROL FLOW TEST MLIR ===\n{}", module_op_str);

        let has_for = module_op_str.contains(" for ");
        let has_if = module_op_str.contains("if %");
        let has_continue = module_op_str.contains("continue ");
        let has_return = module_op_str.contains("return");

        println!("\n=== Control Flow Operations Found ===");
        println!("for:      {}", if has_for { "✓" } else { "✗" });
        println!("if:       {}", if has_if { "✓" } else { "✗" });
        println!("continue: {}", if has_continue { "✓" } else { "✗" });
        println!("return:   {}", if has_return { "✓" } else { "✗" });

        assert!(has_for, "Expected 'for' loop in MLIR");
        assert!(has_if, "Expected 'if' in MLIR");
        assert!(has_continue, "Expected 'continue' as loop terminator");
        assert!(has_return, "Expected 'return' at function end");

        println!("\n✓ All control flow operations generated (for, if, continue, return)!");
    });
}

#[test]
fn execute_if_result_test() {
    common::with_test_stack(|| {
        let arg: Tensor<i64> = ones(&[16]).sync().expect("Failed.");
        // If true, double and add 2.
        let (result, _) = if_return_test_kernel(arg.partition([4]), true)
            .sync()
            .expect("Failed.");
        let result: Vec<i64> = result.unpartition().to_host_vec().sync().expect("Failed.");
        assert!(result.iter().all(|x| *x == 4));

        // If false, triple and add 3.
        let arg: Tensor<i64> = ones(&[16]).sync().expect("Failed.");
        let (result, _) = if_return_test_kernel(arg.partition([4]), false)
            .sync()
            .expect("Failed.");
        let result: Vec<i64> = result.unpartition().to_host_vec().sync().expect("Failed.");
        assert!(result.iter().all(|x| *x == 6));
    });
}

#[test]
fn execute_break_test() {
    common::with_test_stack(|| {
        // break_test_kernel loads output, doubles it twice (loop runs 2 iterations then breaks),
        // and stores the result. Starting from 1.0, we expect 1.0 * 2 * 2 = 4.0.
        let arg: Tensor<f32> = ones(&[16]).sync().expect("Failed.");
        let (result,) = break_test_kernel(arg.partition([4]))
            .sync()
            .expect("Failed.");
        let result: Vec<f32> = result.unpartition().to_host_vec().sync().expect("Failed.");
        assert!(
            result.iter().all(|x| *x == 4.0),
            "Expected all elements to be 4.0, got: {:?}",
            result
        );
    });
}

/// The compiler accepts a `break` or `continue` with the label of its own
/// loop. The compiler rejects a `break` or `continue` with the label of an
/// outer loop, because a Tile IR `break` or `continue` applies only to the
/// loop that contains it.
#[test]
fn compile_labeled_exit_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "labeled_exit_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== LABELED EXIT TEST MLIR ===\n{}", module_op_str);
        assert!(
            module_op_str.contains("break") && module_op_str.contains("continue"),
            "Expected break and continue in MLIR output"
        );

        for (kernel, exit) in [
            ("outer_break_test_kernel", "break"),
            ("outer_continue_test_kernel", "continue"),
        ] {
            let error = common::compile_to_ir(
                __module_ast_self,
                "control_flow_ops_module",
                kernel,
                &[128.to_string()],
                &[("output", &[1])],
                &[],
                &[],
                None,
                &CompileOptions::default(),
            )
            .expect_err("Expected the label of an outer loop to be rejected");
            let message = error.to_string();
            assert!(
                message.contains(&format!(
                    "`{exit} 'rounds` names a loop that is not the innermost one"
                )),
                "Unexpected error for {kernel}: {message}"
            );
        }
    });
}

#[test]
fn compile_break_test() {
    common::with_test_stack(|| {
        let module_op_str =
            compile_ir("break_test_kernel", &[128.to_string()], &[("output", &[1])]);
        println!("\n=== BREAK TEST MLIR ===\n{}", module_op_str);

        let has_loop = module_op_str.contains("cuda_tile.loop");
        let has_break = module_op_str.contains("break");

        assert!(has_loop, "Expected loop operation in IR");
        assert!(has_break, "Expected break operation in IR");

        println!("\n✓ break statement compiled successfully");
    });
}

#[test]
fn compile_while_loop_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "while_loop_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== WHILE LOOP TEST MLIR ===\n{}", module_op_str);

        let has_loop = module_op_str.contains("cuda_tile.loop") || module_op_str.contains(" loop ");
        let has_break = module_op_str.contains("break ");

        assert!(has_loop, "Expected cuda_tile.loop operation in MLIR");
        assert!(has_break, "Expected break operation for while loop exit");

        println!("\n✓ while loop compiled to cuda_tile.loop with break!");
    });
}

/// A `for` over `start..=end` includes `end`. The upper bound of the Tile
/// IR loop is `end + 1`, which is a constant if `end` is a constant.
#[test]
fn compile_inclusive_range_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "inclusive_range_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== INCLUSIVE RANGE TEST MLIR ===\n{}", module_op_str);

        let sum = module_op_str
            .lines()
            .find(|line| line.contains(" = addi "))
            .expect("Expected `last + 1` in MLIR output");
        let upper = sum.trim().split(' ').next().unwrap();
        assert!(
            module_op_str.contains(&format!(" to {upper}, step ")),
            "Expected the first loop to run up to `last + 1`"
        );
        assert!(
            module_op_str.contains("constant <i32: 5> : tile<i32>"),
            "Expected the second loop to run up to 5"
        );
    });
}

/// `end + 1` wraps if `end` is the maximum value of its type. The first
/// loop of `inclusive_range_test_kernel` ends at an argument, so the kernel
/// asserts that the argument is less than the maximum. The second loop ends
/// at the constant 4 and needs no assert.
#[test]
fn compile_inclusive_range_asserts_end_below_maximum() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "inclusive_range_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        let asserts = module_op_str
            .lines()
            .filter(|line| line.contains("assert") && line.contains("maximum value of `i32`"))
            .count();
        assert_eq!(
            asserts, 1,
            "Expected one assert on the end of the first loop:\n{module_op_str}"
        );
    });
}

/// A `..=` range that ends at the maximum value of its type is a compile
/// error.
#[test]
fn compile_inclusive_range_to_type_maximum_is_rejected() {
    common::with_test_stack(|| {
        for (kernel, ty) in [
            ("inclusive_range_to_i32_max_kernel", "i32"),
            ("inclusive_range_to_u32_max_kernel", "u32"),
        ] {
            let result = common::compile_to_ir(
                __module_ast_self,
                "control_flow_ops_module",
                kernel,
                &[128.to_string()],
                &[("output", &[1])],
                &[],
                &[],
                None,
                &CompileOptions::default(),
            );
            let error = match result {
                Ok(ir) => panic!("Expected `{kernel}` to be rejected, got:\n{ir}"),
                Err(error) => format!("{error:?}"),
            };
            assert!(
                error.contains(&format!("maximum value of `{ty}`")),
                "Expected an error about the maximum value of `{ty}`, got: {error}"
            );
        }
    });
}

/// The loops of `inclusive_range_test_kernel` run `last + 1` and four times.
#[test]
fn execute_inclusive_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::inclusive_range_test_kernel((&mut output).partition([128]), 2i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 7.0).abs() < 1e-3),
            "Expected 7.0 (three rounds and four), got {}",
            host[0]
        );
    });
}

/// The end of a `for` over `start..=end` can be a scalar from
/// `tile_to_scalar`. The upper bound of the Tile IR loop is `end + 1`.
#[test]
fn compile_inclusive_range_from_tile_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "inclusive_range_from_tile_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!(
            "\n=== INCLUSIVE RANGE FROM TILE TEST MLIR ===\n{}",
            module_op_str
        );

        let sum = module_op_str
            .lines()
            .find(|line| line.contains(" = addi "))
            .expect("Expected `last + 1` in MLIR output");
        let upper = sum.trim().split(' ').next().unwrap();
        assert!(
            module_op_str.contains(&format!(" to {upper}, step ")),
            "Expected the loop to run up to `last + 1`"
        );
    });
}

/// The loop of `inclusive_range_from_tile_test_kernel` runs `last + 1`
/// times.
#[test]
fn execute_inclusive_range_from_tile_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::full(2i32, &[128]).sync().expect("alloc");
        control_flow_ops_module::inclusive_range_from_tile_test_kernel(
            (&mut output).partition([128]),
        )
        .sync()
        .expect("kernel");
        let host: Vec<i32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| *x == 3),
            "Expected 3 (three rounds), got {}",
            host[0]
        );
    });
}

#[test]
fn compile_loop_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "infinite_loop_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== LOOP TEST MLIR ===\n{}", module_op_str);

        let has_loop = module_op_str.contains("cuda_tile.loop") || module_op_str.contains(" loop ");
        let has_break = module_op_str.contains("break ");

        assert!(has_loop, "Expected cuda_tile.loop operation in MLIR");
        assert!(has_break, "Expected break operation for loop exit");

        println!("\n✓ loop expression compiled to cuda_tile.loop with break!");
    });
}

/// A `break` or a `continue` ends its block. The compiler emits nothing
/// for a statement after the exit, and nothing more for a block around a
/// nested block that contains the exit. The assembler rejects a kernel
/// with an operation after a terminator.
#[test]
fn compile_exit_ends_block_test() {
    common::with_test_stack(|| {
        for kernel in [
            "statement_after_exit_test_kernel",
            "exit_in_block_test_kernel",
        ] {
            let artifacts = cutile::compile_api::KernelCompiler::new(
                __module_ast_self,
                "control_flow_ops_module",
                kernel,
            )
            .generics(vec!["128".into()])
            .strides(&[("output", &[1])])
            .target("sm_120")
            .compile()
            .expect("Failed.");
            let module_op_str = artifacts.ir_text();
            println!("\n=== {kernel} MLIR ===\n{}", module_op_str);
            let lines: Vec<&str> = module_op_str.lines().map(str::trim).collect();
            for (index, line) in lines.iter().enumerate() {
                if line.starts_with("break") || line.starts_with("continue") {
                    assert!(
                        lines[index + 1].starts_with('}'),
                        "Expected `{line}` to end its block in {kernel}"
                    );
                }
            }
            let cubin = cutile_compiler::cuda_tile_runtime_utils::compile_tile_ir_module(
                artifacts.module(),
                "sm_120",
            )
            .expect("Expected the kernel to assemble");
            assert!(cubin.starts_with(b"\x7fELF"), "Expected a cubin");
        }
    });
}

/// The loops of `statement_after_exit_test_kernel` and of
/// `exit_in_block_test_kernel` double the tile twice.
#[test]
fn execute_exit_ends_block_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::ones::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::statement_after_exit_test_kernel((&mut output).partition([128]))
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 4.0).abs() < 1e-3),
            "Expected 4.0 (two rounds of doubling), got {}",
            host[0]
        );

        let mut output = cutile::api::ones::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::exit_in_block_test_kernel((&mut output).partition([128]))
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 4.0).abs() < 1e-3),
            "Expected 4.0 (two rounds of doubling), got {}",
            host[0]
        );
    });
}

#[test]
fn compile_step_by_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "step_by_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== STEP_BY TEST MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains(" for "),
            "Expected for loop in MLIR output"
        );
        assert!(
            module_op_str.contains(", step %"),
            "Expected step_by(10) to compile to a for-loop with step"
        );
    });
}

/// A `for` without `step_by` has a step with the type of its range: `i64`
/// for `0i64..n`, `i8` for `0u8..3u8`. Tile IR requires the bounds and the
/// step of a `for` to have the same type.
#[test]
fn compile_wide_range_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "wide_range_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== WIDE RANGE TEST MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains(") : tile<i64> iter_values("),
            "Expected a for loop over i64 in MLIR output"
        );
        assert!(
            module_op_str.contains("constant <i64: 1> : tile<i64>"),
            "Expected the step of a range of i64 to be an i64"
        );

        let narrow = compile_ir(
            "byte_range_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== BYTE RANGE TEST MLIR ===\n{}", narrow);
        assert!(
            narrow.contains("constant <i8: 1> : tile<i8>"),
            "Expected the step of a range of u8 to be an i8"
        );
    });
}

/// The step is also an `i64` if the start of the range is a scalar from
/// `tile_to_scalar`.
#[test]
fn compile_wide_range_from_tile_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "wide_range_from_tile_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!(
            "\n=== WIDE RANGE FROM TILE TEST MLIR ===\n{}",
            module_op_str
        );

        assert!(
            module_op_str.contains(") : tile<i64> iter_values("),
            "Expected a for loop over i64 in MLIR output"
        );
        assert!(
            module_op_str.contains("constant <i64: 1> : tile<i64>"),
            "Expected the step of a range of i64 to be an i64"
        );
    });
}

/// Doubles the tile three times in a loop over `0i64..rounds`. The Tile IR
/// assembler rejects the kernel if the step of the loop is not an `i64`.
#[test]
fn execute_wide_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::ones::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::wide_range_test_kernel((&mut output).partition([128]), 3i64)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 8.0).abs() < 1e-3),
            "Expected 8.0 (three rounds of doubling), got {}",
            host[0]
        );
    });
}

/// Doubles the tile three times in a loop over `0u8..3u8`. The step has
/// the narrow type of the range.
#[test]
fn execute_byte_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::ones::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::byte_range_test_kernel((&mut output).partition([128]))
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 8.0).abs() < 1e-3),
            "Expected 8.0 (three rounds of doubling), got {}",
            host[0]
        );
    });
}

/// Runs three rounds over `first..4`. `first` is read from a tile of ones.
#[test]
fn execute_wide_range_from_tile_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::full(1i64, &[128]).sync().expect("alloc");
        control_flow_ops_module::wide_range_from_tile_test_kernel((&mut output).partition([128]))
            .sync()
            .expect("kernel");
        let host: Vec<i64> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| *x == 4),
            "Expected 4 (three rounds), got {}",
            host[0]
        );
    });
}

#[test]
fn compile_assume_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "assume_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== ASSUME MLIR ===\n{}", module_op_str);

        // Verify assume operation appears
        assert!(
            module_op_str.contains("assume"),
            "Expected assume operation in MLIR output"
        );

        // Verify it has the bounded predicate attribute (bounded<0, ?> = non-negative)
        assert!(
            module_op_str.contains("bounded"),
            "Expected bounded predicate on assume operation"
        );

        println!(
            "\n✓ assume operation verified (compiler optimization hint with bounded predicate)"
        );
    });
}

/// Returns, for each `for` of the kernel `function_name` in source order,
/// whether the loop has the `unsigned_cmp` attribute. The Tile IR text does
/// not print this attribute.
fn loops_compare_unsigned(function_name: &str) -> Vec<bool> {
    use cutile_ir::bytecode::Opcode;
    use cutile_ir::ir::{Attribute, Module, OpId};
    fn visit(module: &Module, ids: &[OpId], found: &mut Vec<bool>) {
        for &id in ids {
            let op = module.op(id);
            if op.opcode == Opcode::For {
                found.push(op.attributes.iter().any(|(name, value)| {
                    name == "unsigned_cmp" && matches!(value, Attribute::Bool(true))
                }));
            }
            for &region in &op.regions {
                for &block in &module.region(region).blocks {
                    visit(module, &module.block(block).ops, found);
                }
            }
        }
    }
    let artifacts = cutile::compile_api::KernelCompiler::new(
        __module_ast_self,
        "control_flow_ops_module",
        function_name,
    )
    .generics(vec!["128".into()])
    .strides(&[("output", &[1])])
    .target("sm_120")
    .compile()
    .expect("Failed.");
    let mut found = Vec::new();
    visit(
        artifacts.module(),
        &artifacts.module().functions,
        &mut found,
    );
    found
}

/// A `for` over unsigned integers has an unsigned comparison. A `for` over
/// signed integers has a signed comparison.
#[test]
fn compile_unsigned_range_test() {
    common::with_test_stack(|| {
        assert_eq!(loops_compare_unsigned("unsigned_range_test_kernel"), [true]);
        assert_eq!(loops_compare_unsigned("step_by_test_kernel"), [false]);
    });
}

/// The compiler states the known bounds of a `for` as an assumption about
/// the counter. Tile IR compares the `i32` numbers of the assumption with
/// the counter as a signed integer. An unsigned counter with an unknown end
/// can reach 2^31, which is negative as a signed integer, so the compiler
/// emits no assumption for it. A signed counter keeps its assumption.
#[test]
fn compile_unsigned_counter_assumption_test() {
    common::with_test_stack(|| {
        let unsigned = compile_ir(
            "unsigned_counter_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        let counter = unsigned
            .split(" for ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .expect("Expected for loop in MLIR output");
        let about_counter = format!(", {counter} :");
        assert!(
            !unsigned
                .lines()
                .any(|line| line.contains(" assume ") && line.contains(&about_counter)),
            "{unsigned}"
        );

        let signed = compile_ir(
            "step_by_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        assert!(signed.contains("assume bounded<0, 90>"), "{signed}");
    });
}

/// Compiles the kernel `function_name` with the generic arguments `generics`
/// for each supported bytecode version and serializes the module. The
/// compilation validates the module for the target.
fn compile_for_each_version(function_name: &str, generics: &[&str]) {
    for version in cutile_ir::bytecode::BytecodeVersion::SUPPORTED {
        let artifacts = cutile::compile_api::KernelCompiler::new(
            __module_ast_self,
            "control_flow_ops_module",
            function_name,
        )
        .generics(generics.iter().map(|generic| generic.to_string()).collect())
        .strides(&[("output", &[1])])
        .target("sm_120")
        .bytecode_version(version)
        .compile()
        .unwrap_or_else(|error| panic!("{function_name} does not compile: {error}"));
        let bytecode = artifacts
            .bytecode()
            .expect("Expected the kernel to serialize");
        assert!(!bytecode.is_empty());
    }
}

/// A constant range of unsigned integers with a last number above
/// `i32::MAX` compiles for each supported bytecode version. An assumption
/// with these bounds cast to `i32` has an upper end below its lower end,
/// and the target validation rejects it.
#[test]
fn compile_high_unsigned_range_test() {
    common::with_test_stack(|| {
        compile_for_each_version("high_unsigned_range_test_kernel", &["128"]);
    });
}

/// The assumption about a counter passes the target validation: the numbers
/// fit the signed integer type of the counter width, and the lower end is
/// not above the upper end. `0u8..200u8` ends above `i8::MAX`, and `0..N`
/// is empty for `N = 0`. Both loops get no assumption.
#[test]
fn compile_counter_assumption_fits_test() {
    common::with_test_stack(|| {
        compile_for_each_version("narrow_unsigned_range_test_kernel", &["128"]);
        compile_for_each_version("if_for_carry_const_kernel", &["128", "1", "0"]);
    });
}

/// A `for` over `0..N` compiles and does not run for `N = 0`.
#[test]
fn execute_empty_const_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        if_for_carry_const_kernel((&mut output).partition([128]))
            .generics(vec![
                "128".to_string(), // S
                "1".to_string(),   // FLAG
                "0".to_string(),   // N
            ])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| x.abs() < 1e-3),
            "Expected 0.0 (no round), got {}",
            host[0]
        );
    });
}

/// The loop of `high_unsigned_range_test_kernel` reaches 2000000000 and
/// 3000000000.
#[test]
fn execute_high_unsigned_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::high_unsigned_range_test_kernel((&mut output).partition([128]))
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 2.0).abs() < 1e-3),
            "Expected 2.0 (2000000000 and 3000000000), got {}",
            host[0]
        );
    });
}

/// A range of unsigned integers that reaches 2^31 runs five rounds. With a
/// signed comparison, the end of the range is below its start.
#[test]
fn execute_unsigned_range_test() {
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        control_flow_ops_module::unsigned_range_test_kernel(
            (&mut output).partition([128]),
            2_147_483_645u32,
            2_147_483_650u32,
        )
        .sync()
        .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            host.iter().all(|x| (*x - 5.0).abs() < 1e-3),
            "Expected 5.0 (five rounds across 2^31), got {}",
            host[0]
        );
    });
}

#[test]
fn compile_assume_non_negative_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "assume_non_negative_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== ASSUME_NON_NEGATIVE MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("assume"),
            "Expected assume operation in MLIR output"
        );
        assert!(
            module_op_str.contains("bounded<0, ?>"),
            "Expected bounded<0, ?> predicate on assume operation"
        );

        println!("\n✓ assume_non_negative operation verified with bounded<0, ?>");
    });
}

#[test]
fn compile_assume_div_by_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "assume_div_by_test_kernel",
            &[128.to_string()],
            &[("output", &[1])],
        );
        println!("\n=== ASSUME_DIV_BY MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("assume"),
            "Expected assume operation in MLIR output"
        );
        assert!(
            module_op_str.contains("div_by<16>"),
            "Expected div_by<16> predicate on assume operation"
        );

        println!("\n✓ assume_div_by operation verified with div_by<16>");
    });
}

#[test]
fn compile_assume_same_elements_test() {
    common::with_test_stack(|| {
        let module_op_str = compile_ir(
            "assume_same_elements_test_kernel",
            &[4.to_string(), 8.to_string()],
            &[("output", &[2, 2])],
        );
        println!("\n=== ASSUME_SAME_ELEMENTS MLIR ===\n{}", module_op_str);

        assert!(
            module_op_str.contains("assume"),
            "Expected assume operation in MLIR output"
        );
        assert!(
            module_op_str.contains("same_elements<[2, 4]>"),
            "Expected same_elements<[2, 4]> predicate on assume operation"
        );

        println!("\n✓ assume_same_elements operation verified with same_elements<[2, 4]>");
    });
}

#[test]
fn if_for_carry_propagates_mutation() {
    // Repro: for loop inside if should propagate mutable variable updates.
    // flag=1 means the if body runs: acc += 1.0 ten times → acc = 10.0.
    // Bug: acc stays 0.0 because the if op doesn't yield the for's output.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        if_for_carry_kernel((&mut output).partition([128]), 1i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 10.0).abs() < 1e-3,
            "Expected 10.0 (for loop ran 10 times), got {}",
            host[0]
        );
    });
}

#[test]
fn if_for_carry_const_propagates_mutation() {
    // Same as above but with const generic FLAG and N.
    // FLAG=1, N=10 → acc = 10.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        if_for_carry_const_kernel((&mut output).partition([128]))
            .generics(vec![
                "128".to_string(), // S
                "1".to_string(),   // FLAG
                "10".to_string(),  // N
            ])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 10.0).abs() < 1e-3,
            "Expected 10.0 (const FLAG=1, N=10), got {}",
            host[0]
        );
    });
}

#[test]
fn if_else_tile_expr_returns_value() {
    // if/else as an expression: `let result = if flag > 0 { ones } else { twos };`
    // flag=1 → result = 1.0, flag=0 → result = 2.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        if_else_tile_expr_kernel((&mut output).partition([128]), 1i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 1.0).abs() < 1e-3,
            "flag=1: expected 1.0, got {}",
            host[0]
        );
    });
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        if_else_tile_expr_kernel((&mut output).partition([128]), 0i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 2.0).abs() < 1e-3,
            "flag=0: expected 2.0, got {}",
            host[0]
        );
    });
}

#[test]
fn else_if_tile_expr_returns_value() {
    for (flag, expected) in [(-1i32, 1.0f32), (0i32, 2.0f32), (1i32, 3.0f32)] {
        common::with_test_stack(move || {
            let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
            else_if_tile_expr_kernel((&mut output).partition([128]), flag)
                .sync()
                .expect("kernel");
            let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
            assert!(
                (host[0] - expected).abs() < 1e-3,
                "flag={flag}: expected {expected}, got {}",
                host[0]
            );
        });
    }
}

#[test]
fn else_if_carries_mutable_values() {
    for (flag, expected) in [(-1i32, 1.0f32), (0i32, 2.0f32), (1i32, 3.0f32)] {
        common::with_test_stack(move || {
            let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
            else_if_carry_kernel((&mut output).partition([128]), flag)
                .sync()
                .expect("kernel");
            let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
            assert!(
                (host[0] - expected).abs() < 1e-3,
                "flag={flag}: expected {expected}, got {}",
                host[0]
            );
        });
    }
}

// ---- Nested mutation tests ------------------------------------------------

#[test]
fn nested_for_in_if_dynamic() {
    // Runtime flag=1: for loop runs 5 times, acc += 2.0 each → 10.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_for_in_if_kernel((&mut output).partition([128]), 1i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 10.0).abs() < 1e-3,
            "flag=1: expected 10.0, got {}",
            host[0]
        );
    });
    // Runtime flag=0: else branch, acc += 1.0 → 1.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_for_in_if_kernel((&mut output).partition([128]), 0i32)
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 1.0).abs() < 1e-3,
            "flag=0: expected 1.0, got {}",
            host[0]
        );
    });
}

#[test]
fn nested_for_in_if_const_folded() {
    // Const FLAG=1: then branch const-folded in, for runs 5 times → 10.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_for_in_if_const_kernel((&mut output).partition([128]))
            .generics(vec!["128".into(), "1".into()])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 10.0).abs() < 1e-3,
            "FLAG=1: expected 10.0, got {}",
            host[0]
        );
    });
    // Const FLAG=0: else branch const-folded in, acc += 1.0 → 1.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_for_in_if_const_kernel((&mut output).partition([128]))
            .generics(vec!["128".into(), "0".into()])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 1.0).abs() < 1e-3,
            "FLAG=0: expected 1.0, got {}",
            host[0]
        );
    });
}

#[test]
fn nested_if_for_if_deep() {
    // Const OUTER=1, runtime inner_flag=1: for runs 4x, inner if adds 3.0 → 12.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_if_for_if_kernel((&mut output).partition([128]), 1i32)
            .generics(vec!["128".into(), "1".into()])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0] - 12.0).abs() < 1e-3,
            "OUTER=1, inner=1: expected 12.0, got {}",
            host[0]
        );
    });
    // Const OUTER=1, runtime inner_flag=0: for runs 4x, inner else is no-op → 0.0.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_if_for_if_kernel((&mut output).partition([128]), 0i32)
            .generics(vec!["128".into(), "1".into()])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0]).abs() < 1e-3,
            "OUTER=1, inner=0: expected 0.0, got {}",
            host[0]
        );
    });
    // Const OUTER=0: outer else is no-op → 0.0 regardless of inner_flag.
    common::with_test_stack(|| {
        let mut output = cutile::api::zeros::<f32>(&[128]).sync().expect("alloc");
        nested_if_for_if_kernel((&mut output).partition([128]), 1i32)
            .generics(vec!["128".into(), "0".into()])
            .sync()
            .expect("kernel");
        let host: Vec<f32> = output.dup().to_host_vec().sync().expect("to_host");
        assert!(
            (host[0]).abs() < 1e-3,
            "OUTER=0: expected 0.0, got {}",
            host[0]
        );
    });
}
