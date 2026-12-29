// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// rustc reports `#[inline]` as ignored on a `#[no_mangle]` function, but the
// device backend honors it.
#![deny(unused_attributes)]

use cuda_device::device;

#[device]
#[inline]
fn hint(x: f32) -> f32 {
    x + 1.0
}

#[inline(always)]
#[device]
fn always(x: f32) -> f32 {
    x + 2.0
}

#[device]
#[cfg_attr(all(), inline(always))]
fn conditional(x: f32) -> f32 {
    x + 3.0
}

#[device(export)]
#[inline(always)]
fn exported(x: f32) -> f32 {
    x + 4.0
}

fn main() {
    assert_eq!(
        hint(0.0) + always(0.0) + conditional(0.0) + exported(0.0),
        10.0
    );
}
