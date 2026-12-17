/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Left side of the diamond in the `rdc_groups` example: one `#[device]`
//! function that calls the `#[device]` function of `math-lib`.

use cuda_device::device;
use math_lib::scale;

/// Returns `scale(x) + 5`.
///
/// `#[device]`, not inlined: the application calls it across a crate
/// boundary, and it calls `math-lib` across a second one. The
/// application itself has no call to `math-lib` through this path.
#[device]
#[inline(never)]
pub fn scale_plus(x: u32) -> u32 {
    scale(x).wrapping_add(5)
}
