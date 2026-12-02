// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 2,
        block = (32, 16, 1),
        requires = (dim_x * dim_y <= vec.len()),
    )]
    #[verify(no_oob_idx(vec), disjoint_writes(vec))]
    pub fn test_2(vec: &mut [f64], dim_x: usize, dim_y: usize) {
        let i = thread::index_2d_row();
        let j = thread::index_2d_col();
        let idx = j * dim_x + i;
        if i < dim_x && j < dim_y {
            vec[idx] = 0.0;
        }
    }
}

fn main() {}
