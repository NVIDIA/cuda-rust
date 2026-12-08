// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_macros::cuda_module;

type Value = f32;

#[cuda_module]
mod kernels {
    use super::*;

    #[cuda_macros::kernel]
    fn valid(p: *const f32, q: *mut Value, out: *mut u64) {
        let _ = (p, q, out);
    }
}

fn main() {}
