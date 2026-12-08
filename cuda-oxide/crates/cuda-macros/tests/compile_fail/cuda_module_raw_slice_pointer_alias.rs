// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_macros::cuda_module;

type Row = [f32];

#[cuda_module]
mod kernels {
    use super::*;

    #[cuda_macros::kernel]
    fn invalid(p: *const Row, out: *mut u64) {
        let _ = (p, out);
    }
}

fn main() {}
