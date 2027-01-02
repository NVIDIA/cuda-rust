/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reads fields of structs nested inside `#[repr(packed)]` parents (#1888).
//!
//! A struct placed in a packed parent is only as aligned as its offset there
//! allows, whatever its own alignment. Each kernel reads one such field from
//! device memory and must not assume more alignment than the address has: a
//! 4-byte load at byte 1 faults with "misaligned address". `natural_raw` is
//! the control: the same nested read at an aligned offset, through a pointer
//! LLVM knows nothing about, keeps its 4-byte load. `verify-code-shape.sh`
//! checks the PTX of both kinds.
//!
//! Run: cargo oxide run packed_nested_fields

use cuda_core::{CudaContext, DeviceBuffer, DriverError, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

/// Size 8, align 4.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Inner {
    pub x: u32,
    pub y: u8,
}

/// Size 9, align 1: `b` at byte 1, so `b.x` is 1-aligned.
#[derive(Clone, Copy)]
#[repr(C, packed)]
pub struct Packed {
    pub a: u8,
    pub b: Inner,
}

/// Size 16, align 8.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Wide {
    pub w: u64,
    pub z: u32,
}

/// Align 2: `wide` at byte 2, so `wide.z` (byte 10) is 2-aligned.
#[derive(Clone, Copy)]
#[repr(C, packed(2))]
pub struct Packed2 {
    pub h: u16,
    pub wide: Wide,
}

/// Size 12, align 4: `b` at byte 4, so `b.x` is 4-aligned.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Natural {
    pub a: u32,
    pub b: Inner,
}

unsafe impl cuda_core::DeviceCopy for Packed {}
unsafe impl cuda_core::DeviceCopy for Packed2 {}
unsafe impl cuda_core::DeviceCopy for Natural {}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn packed_scalar(ps: &[Packed], mut out: DisjointSlice<u32>) {
        let v = ps[0].a as u32;
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }

    #[kernel]
    pub fn packed_nested(ps: &[Packed], mut out: DisjointSlice<u32>) {
        let v = ps[0].b.x;
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }

    #[kernel]
    pub fn packed_raw(bytes: &[u8], mut out: DisjointSlice<u32>) {
        // SAFETY: `bytes` holds one `Packed`, whose alignment is 1.
        let v = unsafe { (*(bytes.as_ptr() as *const Packed)).b.x };
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }

    #[kernel]
    pub fn packed_two_nested(ps: &[Packed2], mut out: DisjointSlice<u32>) {
        let v = ps[0].wide.z;
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }

    #[device]
    #[inline(never)]
    pub fn nested_x(p: Packed) -> u32 {
        p.b.x
    }

    #[kernel]
    pub fn packed_by_value(ps: &[Packed], mut out: DisjointSlice<u32>) {
        let v = nested_x(ps[0]);
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }

    #[kernel]
    pub fn natural_raw(bytes: &[u8], mut out: DisjointSlice<u32>) {
        // SAFETY: `bytes` holds one `Natural` at the start of a device
        // allocation, which is at least 256-byte aligned.
        let v = unsafe { (*(bytes.as_ptr() as *const Natural)).b.x };
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = v;
        }
    }
}

type Launch<'a> = &'a dyn Fn(&mut DeviceBuffer<u32>) -> Result<(), DriverError>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx)?;
    let cfg = LaunchConfig::for_num_elems(1);

    let inner = Inner {
        x: 0x1122_3344,
        y: 9,
    };
    let packed = DeviceBuffer::from_host(&stream, &[Packed { a: 7, b: inner }])?;
    let wide = Wide {
        w: 5,
        z: 0x5566_7788,
    };
    let packed2 = DeviceBuffer::from_host(&stream, &[Packed2 { h: 3, wide }])?;
    let mut raw = [0u8; 9];
    raw[0] = 7;
    raw[1..5].copy_from_slice(&0x1122_3344u32.to_ne_bytes());
    let bytes = DeviceBuffer::from_host(&stream, &raw)?;
    let mut natural_bytes = [0u8; 12];
    natural_bytes[0..4].copy_from_slice(&1u32.to_ne_bytes());
    natural_bytes[4..8].copy_from_slice(&0x1122_3344u32.to_ne_bytes());
    natural_bytes[8] = 9;
    let natural = DeviceBuffer::from_host(&stream, &natural_bytes)?;

    let mut failures = 0;
    let mut check = |name: &str, expected: u32, launch: Launch| {
        let read = DeviceBuffer::<u32>::zeroed(&stream, 1).and_then(|mut out| {
            launch(&mut out)?;
            out.to_host_vec(&stream)
        });
        match read {
            Ok(v) if v[0] == expected => println!("  {name:<17} {:#010x}", v[0]),
            Ok(v) => {
                println!("  {name:<17} {:#010x}, expected {expected:#010x}", v[0]);
                failures += 1;
            }
            Err(e) => {
                println!("  {name:<17} error: {e}");
                failures += 1;
            }
        }
    };

    println!("=== Fields of structs nested in packed parents ===");
    // SAFETY: every kernel reads element 0 of a one-element buffer and writes
    // the one-element `out`.
    unsafe {
        check("packed_scalar", 7, &|out| {
            module.packed_scalar(&stream, cfg, &packed, out)
        });
        check("packed_nested", 0x1122_3344, &|out| {
            module.packed_nested(&stream, cfg, &packed, out)
        });
        check("packed_raw", 0x1122_3344, &|out| {
            module.packed_raw(&stream, cfg, &bytes, out)
        });
        check("packed_two_nested", 0x5566_7788, &|out| {
            module.packed_two_nested(&stream, cfg, &packed2, out)
        });
        check("packed_by_value", 0x1122_3344, &|out| {
            module.packed_by_value(&stream, cfg, &packed, out)
        });
        check("natural_raw", 0x1122_3344, &|out| {
            module.natural_raw(&stream, cfg, &natural, out)
        });
    }

    if failures == 0 {
        println!("\nPASSED");
        Ok(())
    } else {
        eprintln!("\nFAILED: {failures} kernel(s)");
        std::process::exit(1);
    }
}
