/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Regression for issue #1890.
//!
//! Device functions that return a zero-sized enum (one variant, no fields)
//! failed device codegen with:
//!
//! ```text
//! MirReturnOp operand count must match function result count
//! ```
//!
//! A zero-sized local gets no stack slot. The importer then emits `mir.return`
//! from that missing slot and must supply a placeholder value so the return
//! still matches the `mir.func` signature. It did so for zero-sized structs,
//! tuples and unions, but did not recognize a zero-sized enum, so the return
//! had no operand while the signature still listed the enum result.
//!
//! ```text
//! id_z(z, x) -> Zst            plain function returning the enum
//! pass::<Zst>(z) -> Zst        generic function instantiated with it
//! Zst::advance(self) -> Self   method returning `Self`
//!         │
//!         ▼
//! use_z(z, x) = x + 1          match on the returned value
//! ```
//!
//! A field-less single-variant enum with a `#[repr]` tag is not zero-sized:
//! `#[repr(u8)] enum TaggedU8 { Only = 7 }` is one byte. The slot check used
//! to call every field-less single-variant enum zero-sized, so these lost
//! their slot too and failed the same way. `run_tagged` covers them.
//!
//! Expected (post-fix): `run` prints `[1, 2, ..., 16]` and `run_tagged`
//! prints `[16, 17, ..., 31]`, one value per thread.
//!
//! Build and run with:
//!   cargo oxide run zst_enum_return

use cuda_core::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, kernel};
use cuda_host::cuda_module;

/// A zero-sized enum: one variant with no fields, so it occupies no bytes.
///
/// Generic code produces the same shape when a type parameter is a
/// unit-like enum, and `#[derive]`d marker enums have it too.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Zst {
    /// The only value of `Zst`.
    Only,
}

impl Zst {
    /// Return the next state. With a single variant this is always `Only`.
    ///
    /// Kept out of line so the `Self` return reaches the importer as a real
    /// `mir.return` instead of being inlined away.
    #[inline(never)]
    pub fn advance(self) -> Self {
        match self {
            Zst::Only => Zst::Only,
        }
    }
}

/// Return the zero-sized enum it receives. This is the shape from #1890.
///
/// `x` is unused; it keeps the function from being a pure constant.
#[inline(never)]
pub fn id_z(z: Zst, x: u32) -> Zst {
    let _ = x;
    z
}

/// Generic identity. Instantiated with `Zst`, it returns a zero-sized enum.
///
/// This is how zero-sized enum returns usually reach device code.
#[inline(never)]
pub fn pass<T: Copy>(t: T) -> T {
    t
}

/// A single-variant enum with a one-byte `u8` tag.
///
/// `#[repr(u8)]` gives it a tag, so it is one byte and not zero-sized.
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum TaggedU8 {
    /// The only value, stored as the tag byte `7`.
    Only = 7,
}

/// A single-variant enum with a C-sized tag.
///
/// `#[repr(C)]` gives it a C `int` tag, so it is four bytes on NVPTX.
#[derive(Clone, Copy)]
#[repr(C)]
pub enum TaggedC {
    /// The only value, stored as the tag `9`.
    Only = 9,
}

/// Return the one-byte tagged enum it receives.
///
/// Its return local needs a one-byte slot; it is not zero-sized.
#[inline(never)]
pub fn ret_tagged_u8(e: TaggedU8, x: u32) -> TaggedU8 {
    let _ = x;
    e
}

/// Return the C-sized tagged enum it receives.
///
/// Its return local needs a four-byte slot; it is not zero-sized.
#[inline(never)]
pub fn ret_tagged_c(e: TaggedC, x: u32) -> TaggedC {
    let _ = x;
    e
}

/// Consume a zero-sized enum by matching on it, and return `x + 1`.
///
/// Passing the enum as an argument already worked before the fix; this
/// shows the returned value is still usable afterwards.
#[inline(never)]
pub fn use_z(z: Zst, x: u32) -> u32 {
    match z {
        Zst::Only => x.wrapping_add(1),
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Each thread routes `Zst::Only` through the three returning functions,
    /// then writes `index + 1`.
    #[kernel]
    pub fn run(mut out: DisjointSlice<u32>) {
        if let Some((slot, idx)) = out.get_mut_indexed() {
            let i = idx.get() as u32;
            let z = id_z(Zst::Only, i);
            let z = pass(z);
            let z = z.advance();
            *slot = use_z(z, i);
        }
    }

    /// Each thread writes `index + 7 + 9`, reading both tags back from the
    /// returned tagged enums.
    #[kernel]
    pub fn run_tagged(mut out: DisjointSlice<u32>) {
        if let Some((slot, idx)) = out.get_mut_indexed() {
            let i = idx.get() as u32;
            let a = ret_tagged_u8(TaggedU8::Only, i) as u32;
            let b = ret_tagged_c(TaggedC::Only, i) as u32;
            *slot = i + a + b;
        }
    }
}

/// Compare `host` with `index + offset` and print up to five mismatches.
///
/// Returns how many elements differ, so `main` can sum both kernels.
fn count_errors(name: &str, host: &[u32], offset: u32) -> usize {
    println!("{name} output = {:?}", host);
    let mut errors = 0;
    for (i, &v) in host.iter().enumerate() {
        let expected = i as u32 + offset;
        if v != expected {
            if errors < 5 {
                eprintln!("  {name}: error at [{i}]: expected {expected}, got {v}");
            }
            errors += 1;
        }
    }
    errors
}

fn main() {
    const N: usize = 16;

    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let mut dev = DeviceBuffer::<u32>::zeroed(&stream, N).unwrap();
    let mut dev_tagged = DeviceBuffer::<u32>::zeroed(&stream, N).unwrap();

    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");
    // SAFETY: launch shape/resources match the kernel; buffers cover its accesses.
    unsafe {
        module.run(
            (stream).as_ref(),
            LaunchConfig::for_num_elems(N as u32),
            &mut dev,
        )
    }
    .expect("Kernel launch failed");
    // SAFETY: launch shape/resources match the kernel; buffers cover its accesses.
    unsafe {
        module.run_tagged(
            (stream).as_ref(),
            LaunchConfig::for_num_elems(N as u32),
            &mut dev_tagged,
        )
    }
    .expect("Kernel launch failed");

    let errors = count_errors("run", &dev.to_host_vec(&stream).unwrap(), 1)
        + count_errors("run_tagged", &dev_tagged.to_host_vec(&stream).unwrap(), 16);
    if errors == 0 {
        println!("\nSUCCESS: zero-sized and tagged single-variant enum returns lowered correctly");
    } else {
        println!("\nFAILED: {} mismatches", errors);
        std::process::exit(1);
    }
}
