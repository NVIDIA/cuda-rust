// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end Lean verification for 2D runtime-stride kernels.
//!
//! The verified-examples CI job compiles this crate through the CUDA backend.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    /// Column-major 2D write (`col * dim_x + row`) guarded by `row < dim_x && col < dim_y`.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (dim_x * dim_y <= vec.len()),
    )]
    #[verify(no_oob_idx(vec), disjoint_writes(vec))]
    pub fn col_major_2d(vec: &mut [f64], dim_x: usize, dim_y: usize) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let idx = j * dim_x + i;
        if i < dim_x && j < dim_y {
            vec[idx] = 0.0;
        }
    }

    /// Row-major 2D write (`row * dim_y + col`) guarded by `row < dim_x && col < dim_y`.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (dim_x * dim_y <= vec.len()),
    )]
    #[verify(no_oob_idx(vec), disjoint_writes(vec))]
    pub fn row_major_2d(vec: &mut [f64], dim_x: usize, dim_y: usize) {
        let row = thread::index_2d_row();
        let col = thread::index_2d_col();
        let idx = row * dim_y + col;
        if row < dim_x && col < dim_y {
            vec[idx] = 0.0;
        }
    }

    // Red-Black style 2D indexing
    // #[kernel]
    // #[launch_bounds(512)]
    // #[launch_contract(
    //     domain = 2,
    //     block = (32, 16, 1),
    //     requires = (
    //         vec_a.len() == vec_b.len(),
    //         dim_x * dim_y <= vec_a.len(),
    //     ),
    // )]
    // #[verify(no_oob_idx(vec_a, vec_b), disjoint_writes(vec_a, vec_b))]
    // pub fn kernel_init_rhs_test(vec_a: &mut [f64], vec_b: &mut [f64], dim_x: usize, dim_y: usize) {
    //     let i = thread::index_2d_row();
    //     let j = thread::index_2d_col();
    //     let idx = j * (dim_x + 1) / 2 + i / 2;
    //     if i < dim_x && j < dim_y {
    //         if (i + j) % 2 == 0 {
    //             vec_a[idx] = 0.;
    //         } else {
    //             vec_b[idx] = 0.;
    //         }
    //     }
    // }
}

/// Entry point required by trybuild pass harness.
fn main() {}
