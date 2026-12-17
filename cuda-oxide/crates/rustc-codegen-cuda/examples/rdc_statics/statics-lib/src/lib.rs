/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Library half of the `rdc_statics` example.
//!
//! This crate owns three statics. For each one, a `#[device]` function
//! writes it and a plain function reads it:
//!
//! ```text
//! static                  written by (#[device])   read by (plain function)
//! LIB_COUNTER             counter_set              counter_get
//! LIB_TILE                tile_store               tile_load
//! RDC_STATICS_NAMED       named_set                named_get
//! ```
//!
//! It also owns one `#[constant]`, which the host writes by its symbol
//! name ([`LIB_SCALE_SYMBOL`]). A `#[device]` function and a plain function
//! both read it:
//!
//! ```text
//! constant                read by (#[device])      read by (plain function)
//! LIB_SCALE               scale_in_library         scale_in_caller
//! ```
//!
//! In RDC mode the `#[device]` function is compiled in this crate, and the
//! plain function is compiled again in the crate that calls it. Both must
//! still use the same variable.

use cuda_device::{ConstantMemory, SharedArray, constant, device};

/// Number of `u32` slots in [`LIB_TILE`]. Callers pass a slot below this.
pub const TILE_SLOTS: usize = 256;

/// Device global of this library, in global memory. One per loaded module.
static mut LIB_COUNTER: u32 = 0;

/// Shared-memory array of this library. One per thread block.
static mut LIB_TILE: SharedArray<u32, TILE_SLOTS> = SharedArray::UNINIT;

/// Device global with a name that the user fixed. Host code can look such a
/// global up by this name, so the device symbol is the name itself.
#[unsafe(no_mangle)]
pub static mut RDC_STATICS_NAMED: u32 = 0;

/// Device symbol of [`LIB_SCALE`]. The kernels that read the constant are
/// in the crate that uses this library, so that crate's host code writes the
/// constant in its own loaded module, which it finds by this name.
pub const LIB_SCALE_SYMBOL: &str = "rdc_statics_lib_scale";

/// Constant memory of this library: factor and offset of
/// [`scale_in_library`] and [`scale_in_caller`]. The host writes it before a
/// kernel reads it.
#[constant(export_name = "rdc_statics_lib_scale")]
pub static LIB_SCALE: ConstantMemory<u32> = ConstantMemory::UNINIT;

/// Multiplies `value` by the constant.
///
/// `#[device]`: this crate owns the one definition, as for [`counter_set`].
#[device]
#[inline(never)]
pub fn scale_in_library(value: u32) -> u32 {
    value.wrapping_mul(LIB_SCALE.get())
}

/// Adds the constant to `value`.
///
/// Plain function: each crate that calls it compiles a private copy, which
/// reads the constant in that crate.
#[inline(never)]
pub fn scale_in_caller(value: u32) -> u32 {
    value.wrapping_add(LIB_SCALE.get())
}

/// Writes `value` to the counter.
///
/// `#[device]`: this crate owns the one definition. Not inlined, so a call
/// from another crate really crosses the crate boundary.
///
/// All threads of a launch share the counter, and it is not atomic.
/// At most one thread of a launch may call this function.
#[device]
#[inline(never)]
pub fn counter_set(value: u32) {
    // SAFETY: see the function documentation for the data-race rule.
    unsafe {
        LIB_COUNTER = value;
    }
}

/// Reads the counter.
///
/// Plain function: each crate that calls it compiles a private copy.
#[inline(never)]
pub fn counter_get() -> u32 {
    // SAFETY: the one thread that writes is the only thread that reads.
    unsafe { LIB_COUNTER }
}

/// Writes `value` to the user-named global. Same rules as [`counter_set`].
#[device]
#[inline(never)]
pub fn named_set(value: u32) {
    // SAFETY: see `counter_set` for the data-race rule.
    unsafe {
        RDC_STATICS_NAMED = value;
    }
}

/// Reads the user-named global. Plain function, as [`counter_get`].
#[inline(never)]
pub fn named_get() -> u32 {
    // SAFETY: the one thread that writes is the only thread that reads.
    unsafe { RDC_STATICS_NAMED }
}

/// Writes `value` to slot `slot` of the shared array.
///
/// `#[device]`: this crate owns the one definition. `slot` must be below
/// [`TILE_SLOTS`]. Threads that share a slot must write the same value.
#[device]
#[inline(never)]
pub fn tile_store(slot: usize, value: u32) {
    // SAFETY: `slot` is in bounds by the contract above.
    unsafe {
        SharedArray::as_raw_mut_ptr(&raw mut LIB_TILE)
            .add(slot)
            .write(value);
    }
}

/// Reads slot `slot` of the shared array.
///
/// Plain function: each crate that calls it compiles a private copy.
/// `slot` must be below [`TILE_SLOTS`], and the block must have synchronized
/// after the writes.
#[inline(never)]
pub fn tile_load(slot: usize) -> u32 {
    // SAFETY: `slot` is in bounds by the contract above.
    unsafe {
        SharedArray::as_raw_mut_ptr(&raw mut LIB_TILE)
            .add(slot)
            .read()
    }
}
