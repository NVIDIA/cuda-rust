/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Regression repro for nested mutable partition stores.
//!
//! The reported pattern is:
//! - caller passes an already partitioned mutable output tile, e.g. `[1, N]`
//! - kernel repartitions that `&mut Tensor` with `partition_mut([1, BLOCK])`
//! - kernel stores subtiles via local indices like `[0, j]`
//!
//! Direct stores to CTA-owned `[1, BLOCK]` outputs are used as the control.

use std::sync::Arc;

use cutile::api::{self, DeviceOpReshape};
use cutile::tensor::{IntoPartition, ToHostVec};
use cutile::tile_kernel::{DeviceOp, TileKernel};

mod common;

#[cutile::module]
mod nested_partition_mut_module {
    use cutile::core::*;

    #[cutile::entry()]
    fn direct_cta_owned_copy<const N: i32, const BLOCK: i32>(
        out: &mut Tensor<f32, { [1, BLOCK] }>,
        input: &Tensor<f32, { [-1, N] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row = pid.0;
        let block = pid.1;

        let input_part: Partition<f32, { [1, BLOCK] }> = input.partition(shape![1, BLOCK]);
        let tile: Tile<f32, { [1, BLOCK] }> = input_part.load([row, block]);
        out.store(tile);
    }

    #[cutile::entry()]
    fn nested_partition_mut_copy<const N: i32, const BLOCK: i32>(
        out: &mut Tensor<f32, { [1, N] }>,
        input: &Tensor<f32, { [-1, N] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row = pid.0;

        let input_part: Partition<f32, { [1, BLOCK] }> = input.partition(shape![1, BLOCK]);
        let mut out_part: PartitionMut<f32, { [1, BLOCK] }> = out.partition_mut(shape![1, BLOCK]);

        for j in 0i32..((N + BLOCK - 1) / BLOCK) {
            let tile: Tile<f32, { [1, BLOCK] }> = input_part.load([row, j]);
            out_part.store(tile, [0i32, j]);
        }
    }

    #[cutile::entry()]
    fn nested_partition_mut_copy_3d<const HEADS: i32, const N: i32, const BLOCK: i32>(
        out: &mut Tensor<f32, { [1, 1, N] }>,
        input: &Tensor<f32, { [-1, HEADS, N] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row = pid.0;
        let head = pid.1;

        let input_part: Partition<f32, { [1, 1, BLOCK] }> = input.partition(shape![1, 1, BLOCK]);
        let mut out_part: PartitionMut<f32, { [1, 1, BLOCK] }> =
            out.partition_mut(shape![1, 1, BLOCK]);

        for j in 0i32..((N + BLOCK - 1) / BLOCK) {
            let tile: Tile<f32, { [1, 1, BLOCK] }> = input_part.load([row, head, j]);
            out_part.store(tile, [0i32, 0i32, j]);
        }
    }

    #[cutile::entry()]
    fn nested_partition_read_modify_write<const N: i32, const BLOCK: i32>(
        data: &mut Tensor<f32, { [1, N] }>,
    ) {
        let read_part: Partition<f32, { [1, BLOCK] }> = data.partition(shape![1, BLOCK]);
        let one: Tile<f32, { [1, BLOCK] }> = constant(1.0f32, const_shape![1, BLOCK]);
        let lo: Tile<f32, { [1, BLOCK] }> = read_part.load([0i32, 0i32]);
        let hi: Tile<f32, { [1, BLOCK] }> = read_part.load([0i32, 1i32]);
        let mut write_part: PartitionMut<f32, { [1, BLOCK] }> =
            data.partition_mut(shape![1, BLOCK]);
        write_part.store(hi + one, [0i32, 0i32]);
        write_part.store(lo - one, [0i32, 1i32]);
    }

    #[allow(deprecated)]
    #[cutile::entry()]
    fn clipped_permuted_partition_read(
        data: &mut Tensor<f32, { [1, 6] }>,
        out: &mut Tensor<f32, { [1, 4] }>,
    ) {
        let part: Partition<f32, { [4, 1] }> =
            data.partition_permuted(shape![4, 1], const_array![1, 0]);
        let rows = num_tiles(&part, 0).into_dim();
        let bounded: BoundedPartition<f32, { [4, 1] }> = part.with_bounds((rows, Dim::new(1)));
        let mut sum: Tile<f32, { [4, 1] }> = constant(0.0f32, shape![4, 1]);
        for i in rows {
            sum = sum + bounded.load(coord((i, 0i32)));
        }
        out.store(sum.reshape(shape![1, 4]));
    }
}

fn assert_matrix_eq(actual: &[f32], expected: &[f32], rows: usize, cols: usize, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for row in 0..rows {
        for col in 0..cols {
            let idx = row * cols + col;
            assert!(
                (actual[idx] - expected[idx]).abs() < 1e-5,
                "{label}: element [{row}, {col}] expected {}, got {}\nactual: {actual:?}",
                expected[idx],
                actual[idx]
            );
        }
    }
}

#[test]
fn nested_partition_mut_store_uses_cta_local_indices() {
    common::with_test_stack(|| {
        const ROWS: usize = 4;
        const N: usize = 8;
        const BLOCK: usize = 2;

        let expected: Vec<f32> = (0..(ROWS * N)).map(|x| x as f32).collect();
        let input = api::copy_host_vec_to_device(&Arc::new(expected.clone()))
            .sync()
            .expect("input alloc");
        let input_2d = input.view(&[ROWS, N]).expect("input view");

        let direct_out = api::zeros::<f32>(&[ROWS, N]).sync().expect("direct alloc");
        let (direct_result, _) = nested_partition_mut_module::direct_cta_owned_copy(
            direct_out.partition([1, BLOCK]),
            &input_2d,
        )
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .sync()
        .expect("direct copy");
        let direct_host: Vec<f32> = direct_result
            .unpartition()
            .to_host_vec()
            .sync()
            .expect("direct to_host");
        assert_matrix_eq(&direct_host, &expected, ROWS, N, "direct control");

        let nested_out = api::zeros::<f32>(&[ROWS, N]).sync().expect("nested alloc");
        let (nested_result, _) = nested_partition_mut_module::nested_partition_mut_copy(
            nested_out.partition([1, N]),
            &input_2d,
        )
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .sync()
        .expect("nested copy");
        let nested_host: Vec<f32> = nested_result
            .unpartition()
            .to_host_vec()
            .sync()
            .expect("nested to_host");

        assert_matrix_eq(
            &nested_host,
            &expected,
            ROWS,
            N,
            "nested partition_mut repro",
        );
    });
}

#[test]
fn nested_partition_mut_3d_store_uses_cta_local_indices() {
    common::with_test_stack(|| {
        const ROWS: usize = 2;
        const HEADS: usize = 3;
        const N: usize = 10;
        const BLOCK: usize = 4;

        let expected: Vec<f32> = (0..(ROWS * HEADS * N)).map(|x| x as f32).collect();
        let input = api::copy_host_vec_to_device(&Arc::new(expected.clone()))
            .sync()
            .expect("input alloc");
        let input_3d = input.view(&[ROWS, HEADS, N]).expect("input view");

        let nested_out = api::zeros::<f32>(&[ROWS, HEADS, N])
            .sync()
            .expect("nested alloc");
        let (nested_result, _) = nested_partition_mut_module::nested_partition_mut_copy_3d(
            nested_out.partition([1, 1, N]),
            &input_3d,
        )
        .generics(vec![HEADS.to_string(), N.to_string(), BLOCK.to_string()])
        .sync()
        .expect("nested 3d copy");
        let nested_host: Vec<f32> = nested_result
            .unpartition()
            .to_host_vec()
            .sync()
            .expect("nested to_host");

        assert_eq!(nested_host.len(), expected.len());
        for (idx, (&actual, &expected)) in nested_host.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "nested partition_mut 3d repro: element {idx} expected {expected}, got {actual}\nactual: {nested_host:?}"
            );
        }
    });
}

#[test]
fn nested_partition_mut_allows_nested_tile_overhang() {
    common::with_test_stack(|| {
        const ROWS: usize = 3;
        const N: usize = 10;
        const BLOCK: usize = 4;

        let expected: Vec<f32> = (0..(ROWS * N)).map(|x| x as f32).collect();
        let input = api::copy_host_vec_to_device(&Arc::new(expected.clone()))
            .sync()
            .expect("input alloc");
        let input_2d = input.view(&[ROWS, N]).expect("input view");
        let nested_out = api::zeros::<f32>(&[ROWS, N]).sync().expect("nested alloc");

        let (nested_result, _) = nested_partition_mut_module::nested_partition_mut_copy(
            nested_out.partition([1, N]),
            &input_2d,
        )
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .sync()
        .expect("nested overhang copy");
        let nested_host: Vec<f32> = nested_result
            .unpartition()
            .to_host_vec()
            .sync()
            .expect("nested to_host");

        assert_matrix_eq(
            &nested_host,
            &expected,
            ROWS,
            N,
            "nested partition_mut overhang",
        );
    });
}

#[test]
fn nested_partition_read_on_mut_tensor_uses_cta_local_indices() {
    common::with_test_stack(|| {
        const ROWS: usize = 4;
        const N: usize = 8;
        const BLOCK: usize = 4;

        let input: Vec<f32> = (0..(ROWS * N)).map(|x| x as f32).collect();
        let data = api::copy_host_vec_to_device(&Arc::new(input.clone()))
            .reshape(&[ROWS, N])
            .sync()
            .expect("data alloc");
        let (result,) =
            nested_partition_mut_module::nested_partition_read_modify_write(data.partition([1, N]))
                .generics(vec![N.to_string(), BLOCK.to_string()])
                .sync()
                .expect("nested read-modify-write");
        let actual: Vec<f32> = result
            .unpartition()
            .to_host_vec()
            .sync()
            .expect("nested to_host");
        let mut expected = vec![0.0f32; ROWS * N];
        for row in 0..ROWS {
            for j in 0..BLOCK {
                expected[row * N + j] = input[row * N + BLOCK + j] + 1.0;
                expected[row * N + BLOCK + j] = input[row * N + j] - 1.0;
            }
        }
        assert_matrix_eq(
            &actual,
            &expected,
            ROWS,
            N,
            "nested partition read on &mut Tensor",
        );
    });
}

#[test]
fn clipped_permuted_partition_lowers_to_cta_local_view() {
    use cutile_compiler::compiler::utils::CompileOptions;

    let ir = common::compile_to_ir(
        nested_partition_mut_module::__module_ast_self,
        "nested_partition_mut_module",
        "clipped_permuted_partition_read",
        &[],
        &[("data", &[-1, 1]), ("out", &[-1, 1])],
        &[],
        &[],
        None,
        &CompileOptions::default(),
    )
    .expect("compile nested read of a non-divisible slab");
    assert_eq!(ir.matches("make_tensor_view").count(), 3, "{ir}");
    assert!(ir.contains("offset"), "{ir}");
    assert!(ir.contains("get_index_space_shape"), "{ir}");
}

#[test]
fn clipped_permuted_partition_counts_and_pads_only_its_own_elements() {
    common::with_test_stack(|| {
        // Slab columns 0..6 and 6..10. The first ends inside the root,
        // while the second has only one tile of four columns.
        let input: Vec<f32> = (1..=20).map(|x| x as f32).collect();
        let data = api::copy_host_vec_to_device(&Arc::new(input))
            .reshape(&[2, 10])
            .sync()
            .expect("data alloc");
        let out = api::zeros::<f32>(&[2, 8]).sync().expect("output alloc");
        let (_, result) = nested_partition_mut_module::clipped_permuted_partition_read(
            data.partition([1, 6]),
            out.partition([1, 4]),
        )
        .sync()
        .expect("permuted nested read");
        let actual = result.unpartition().to_host_vec().sync().expect("to_host");
        assert_matrix_eq(
            &actual,
            &[
                6., 8., 3., 4., 7., 8., 9., 10., 26., 28., 13., 14., 17., 18., 19., 20.,
            ],
            2,
            8,
            "CTA-local counts and padding",
        );
    });
}
