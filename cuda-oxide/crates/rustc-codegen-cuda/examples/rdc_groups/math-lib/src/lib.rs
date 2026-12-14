/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Base library of the `rdc_groups` example: one `#[device]` function
//! that `left-lib` and `right-lib` call. The application crate does not
//! call it directly.
//!
//! It also has one `#[device(export_name = "...")]` function that no
//! kernel of the program calls. Code outside the program may call it, so
//! the linked image must keep it as a `.visible .func`.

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

/// Name of [`exported_shift`] in the device code.
pub const EXPORTED_SHIFT_SYMBOL: &str = "rdc_groups_exported_shift";

/// Returns `2 * x`.
///
/// An export: no kernel of the program calls it, and the `rdc-fatlto` link
/// must still keep it. `verify-code-shape.sh` checks that.
#[device(export_name = "rdc_groups_exported_shift")]
pub fn exported_shift(x: u32) -> u32 {
    x.wrapping_shl(1)
}
