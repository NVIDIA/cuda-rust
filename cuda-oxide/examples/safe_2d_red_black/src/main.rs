// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end Lean verification for 2D red-black kernels.
//!
//! The verified-examples CI job compiles this crate through the CUDA backend.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    /// Red-Black style 2D indexing
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (
            vec_a.len() == vec_b.len(),
            dim_x * dim_y <= vec_a.len(),
        ),
    )]
    #[verify(no_oob_idx(vec_a, vec_b), disjoint_writes(vec_a, vec_b))]
    pub fn red_black_test(vec_a: &mut [f64], vec_b: &mut [f64], dim_x: usize, dim_y: usize) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let idx = j * ((dim_x + 1) / 2) + i / 2;
        if i < dim_x && j < dim_y {
            if (i + j) % 2 == 0 {
                vec_a[idx] = 0.;
            } else {
                vec_b[idx] = 0.;
            }
        }
    }

    /// Fake Red-Black style 2D indexing
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (
            dim_x * dim_y <= vec.len(),
        ),
    )]
    #[verify(no_oob_idx(vec), disjoint_writes(vec))]
    pub fn fake_red_black_test(vec: &mut [f64], dim_x: usize, dim_y: usize) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let idx = j * dim_x + i;
        if i < dim_x && j < dim_y {
            if (i + j) % 2 == 0 {
                vec[idx] = 0.;
            } else {
                vec[idx] = 0.;
            }
        }
    }

    /// Red-Black style 2D indexing, with small vec length
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (
            vec_a.len() == vec_b.len(),
            (dim_x + 1) * dim_y <= 2 * vec_a.len(),
        ),
    )]
    #[verify(no_oob_idx(vec_a, vec_b), disjoint_writes(vec_a, vec_b))]
    pub fn red_black_test_fixed_vec_dim(vec_a: &mut [f64], vec_b: &mut [f64], dim_x: usize, dim_y: usize) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let idx = j * ((dim_x + 1) / 2) + i / 2;
        if i < dim_x && j < dim_y {
            if (i + j) % 2 == 0 {
                vec_a[idx] = 0.;
            } else {
                vec_b[idx] = 0.;
            }
        }
    }

    /// Red-Black indexing with an explicitly supplied ceil-half row stride.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (
            vec_a.len() == vec_b.len(),
            dim_x <= 2 * dim_x_div_2,
            2 * dim_x_div_2 <= dim_x + 1,
            dim_x_div_2 * dim_y <= vec_a.len(),
        ),
    )]
    #[verify(no_oob_idx(vec_a, vec_b), disjoint_writes(vec_a, vec_b))]
    pub fn red_black_test_fixed_vec_dim_div2(
        vec_a: &mut [f64],
        vec_b: &mut [f64],
        dim_x: usize,
        dim_y: usize,
        dim_x_div_2: usize,
    ) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let half_i = i / 2;
        let idx = j * dim_x_div_2 + half_i;
        if i < dim_x && j < dim_y {
            if (i + j) % 2 == 0 {
                vec_a[idx] = 0.;
            } else {
                vec_b[idx] = 0.;
            }
        }
    }

    /// Red-Black indexing with an explicitly supplied ceil-half row stride.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (
            vec_a.len() == vec_b.len(),
            dim_x <= 2 * dim_x_div_2,
            2 * dim_x_div_2 < dim_x + 2,
            dim_x_div_2 * dim_y <= vec_a.len(),
        ),
    )]
    #[verify(no_oob_idx(vec_a, vec_b), disjoint_writes(vec_a, vec_b))]
    pub fn red_black_test_fixed_vec_dim_div2_other(
        vec_a: &mut [f64],
        vec_b: &mut [f64],
        dim_x: usize,
        dim_y: usize,
        dim_x_div_2: usize,
    ) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let half_i = i / 2;
        let idx = j * ((dim_x + 1) / 2) + half_i;
        if i < dim_x && j < dim_y {
            if (i + j) % 2 == 0 {
                vec_a[idx] = 0.;
            } else {
                vec_b[idx] = 0.;
            }
        }
    }
}

/// Entry point required by trybuild pass harness.
fn main() {}
