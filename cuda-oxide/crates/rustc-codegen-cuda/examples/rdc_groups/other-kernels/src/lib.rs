/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! A kernel crate with no device call to or from another crate.
//!
//! RDC mode must leave it alone: its kernel stays in this crate's own
//! module and does not go into the linked image of the other two crates.

use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

/// Value that [`kernels::offset`] adds to the element index.
pub const OFFSET: u32 = 1000;

/// The kernels of this crate.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// Writes `i + OFFSET` to element `i`. It calls no other crate.
    #[kernel]
    pub fn offset(mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            *slot = i as u32 + OFFSET;
        }
    }
}
