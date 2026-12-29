// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Regression test ensuring diagnostic `prepare_*` stubs never collide with sibling kernels.

use cuda_device::{cuda_module, kernel};

#[cuda_module]
mod kernels {
    use super::*;

    /// Uncontracted kernel whose `prepare_foo` stub would collide with `fn prepare_foo` below.
    #[kernel]
    pub fn foo() {}

    /// Explicit kernel named `prepare_foo` that owns `LoadedModule::prepare_foo`.
    #[kernel]
    pub fn prepare_foo() {}

    /// Generic uncontracted kernel whose `prepare_bar_for` stub collides with `bar_for`'s stub.
    #[kernel]
    pub fn bar<T: Copy>(_x: *mut T) {}

    /// Uncontracted kernel whose `prepare_bar_for` stub shares the same name.
    #[kernel]
    pub fn bar_for() {}
}

/// Entry point required by trybuild pass harness.
fn main() {}
