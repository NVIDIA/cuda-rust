// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile-fail check for calling `prepare_*` / `prepare_*_for` on uncontracted kernels (#1760).

use cuda_core::LaunchConfig1D;
use cuda_device::{cuda_module, kernel};

#[cuda_module]
mod kernels {
    use super::*;

    /// Uncontracted non-generic kernel.
    #[kernel]
    pub fn block_sum() {}

    /// Uncontracted generic kernel.
    #[kernel]
    pub fn map<T: Copy>(_x: *mut T) {}
}

/// Exercises plain, turbofish, and `_for` prepared-launch calls on uncontracted kernels.
pub fn try_prepare(m: &kernels::LoadedModule, cfg: LaunchConfig1D, w: &u32) {
    let _ = m.prepare_block_sum(cfg);
    let _ = m.prepare_map::<u32>(cfg);
    let _ = m.prepare_map_for(w, cfg);
}

fn main() {}
