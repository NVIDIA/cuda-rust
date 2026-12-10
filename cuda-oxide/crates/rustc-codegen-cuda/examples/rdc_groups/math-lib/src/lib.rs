/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Base library of the `rdc_groups` example: one `#[device]` function
//! that `left-lib` and `right-lib` call. The application crate does not
//! call it directly.

use cuda_device::device;

/// Returns `3 * x + 1`.
///
/// `#[device]`: this crate owns the one definition. Not inlined, so a
/// call from another crate really crosses the crate boundary, and RDC
/// mode must link the crates.
#[device]
#[inline(never)]
pub fn scale(x: u32) -> u32 {
    x.wrapping_mul(3).wrapping_add(1)
}
