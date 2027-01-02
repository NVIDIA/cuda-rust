/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end GPU regression coverage for `core::hint::black_box` (#1822).
//!
//! Verifies that `core::hint::black_box` compiles and runs cleanly across
//! scalars, pointers (generic and shared memory), aggregates, over-aligned
//! structs, and zero-sized types, and prevents LLVM FMA contraction and
//! constant folding without emitting hardware fences or scalar local spills.
//!
//! Usage:
//!   cargo oxide run black_box
//!   cargo oxide run --emit-nvvm-ir --arch=sm_86 black_box

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

/// Zero-sized marker struct used to verify ZST `black_box` handling.
#[derive(Clone, Copy)]
pub struct EmptyMarker;

/// Plain C-layout struct exercised through the stack-slot `black_box` path.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Pair {
    /// Integer lane value.
    pub a: u32,
    /// Floating-point lane value.
    pub b: f32,
}

/// Struct containing a `bool` and trailing padding exercised through `black_box`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Flagged {
    /// Leading integer payload.
    pub a: u32,
    /// Boolean flag followed by three padding bytes.
    pub flag: bool,
}

/// Over-aligned 16-byte struct verifying alignment preservation on stack slots.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Aligned16 {
    /// First 32-bit word.
    pub x: u32,
    /// Second 32-bit word.
    pub y: u32,
}

/// Floating-point inputs for the FMA contraction barrier kernels.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FmaInputs {
    /// First `f32` multiplicand.
    pub b32: f32,
    /// Second `f32` multiplicand.
    pub w32: f32,
    /// `f32` addend.
    pub res32: f32,
    /// First `f64` multiplicand.
    pub b64: f64,
    /// Second `f64` multiplicand.
    pub w64: f64,
    /// `f64` addend.
    pub res64: f64,
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Guarded product + add where `black_box` inhibits LLVM FMA contraction.
    ///
    /// Verified in `verify-code-shape.sh`: PTX emits `mul.f32`/`add.f32` and
    /// `mul.f64`/`add.f64` with zero `fma.rn.*` instructions, zero `.local`
    /// spills, and zero hardware fences.
    #[kernel]
    pub fn fma_guarded(
        inputs: FmaInputs,
        mut out32: DisjointSlice<f32>,
        mut out64: DisjointSlice<f64>,
    ) {
        if thread::index_1d().get() != 0 {
            return;
        }
        let guarded32 = inputs.res32 + core::hint::black_box(inputs.b32 * inputs.w32);
        let guarded64 = inputs.res64 + core::hint::black_box(inputs.b64 * inputs.w64);
        unsafe {
            out32.as_mut_ptr().write(guarded32);
            out64.as_mut_ptr().write(guarded64);
        }
    }

    /// Unprotected control kernel without `black_box`.
    ///
    /// Verified in `verify-code-shape.sh`: LLVM contracts `b * w + res` into
    /// `fma.rn.f32` and `fma.rn.f64` when FMA contraction is enabled.
    #[kernel]
    pub fn fma_unprotected_control(
        inputs: FmaInputs,
        mut out32: DisjointSlice<f32>,
        mut out64: DisjointSlice<f64>,
    ) {
        if thread::index_1d().get() != 0 {
            return;
        }
        let fused32 = inputs.res32 + (inputs.b32 * inputs.w32);
        let fused64 = inputs.res64 + (inputs.b64 * inputs.w64);
        unsafe {
            out32.as_mut_ptr().write(fused32);
            out64.as_mut_ptr().write(fused64);
        }
    }

    /// Constant-folding barrier: `black_box(7u32)` prevents folding `7 * 6`
    /// into immediate `42` in LLVM IR and PTX.
    #[kernel]
    pub fn const_fold_barrier(mut out: DisjointSlice<u32>) {
        if thread::index_1d().get() != 0 {
            return;
        }
        let seven = core::hint::black_box(7u32);
        let prod = seven.wrapping_mul(6);
        unsafe {
            out.as_mut_ptr().write(prod);
        }
    }

    /// Exercise `black_box` across scalar integers, `bool`, `u128`/`i128`,
    /// generic pointers, shared-memory pointers, aggregates, and ZSTs.
    #[kernel]
    pub fn black_box_types(seed: u32, mut out: DisjointSlice<u64>) {
        static mut SMEM: SharedArray<u32, 4> = SharedArray::UNINIT;
        if thread::index_1d().get() != 0 {
            return;
        }

        // Scalars: bool, i8/u8, i16/u16, i32/u32, i64/u64, u128/i128.
        let b_true = core::hint::black_box(seed != 0);
        let b_false = core::hint::black_box(seed == 0);
        let v_u8 = core::hint::black_box((seed & 0xFF) as u8);
        let v_i8 = core::hint::black_box(-((seed & 0x3F) as i8));
        let v_u16 = core::hint::black_box((seed as u16).wrapping_add(1000));
        let v_i16 = core::hint::black_box(-(seed as i16));
        let v_u32 = core::hint::black_box(seed.wrapping_mul(3));
        let v_i32 = core::hint::black_box(-(seed as i32));
        let v_u64 = core::hint::black_box((seed as u64) << 33 | 0x55AA);
        let v_i64 = core::hint::black_box(-((seed as i64) << 17));
        let v_u128 = core::hint::black_box(((seed as u128) << 80) | 0xCAFE_BABE_u128);
        let v_i128 = core::hint::black_box(-(((seed as i128) << 65) + 7));

        let scalar_sum = (b_true as u64)
            .wrapping_add((b_false as u64) << 1)
            .wrapping_add(v_u8 as u64)
            .wrapping_add(v_i8 as i64 as u64)
            .wrapping_add(v_u16 as u64)
            .wrapping_add(v_i16 as i64 as u64)
            .wrapping_add(v_u32 as u64)
            .wrapping_add(v_i32 as i64 as u64)
            .wrapping_add(v_u64)
            .wrapping_add(v_i64 as u64)
            .wrapping_add((v_u128 >> 80) as u64)
            .wrapping_add((v_u128 & 0xFFFF_FFFF) as u64)
            .wrapping_add((v_i128 & 0xFFFF) as u64);

        // Generic pointer (`&mut` local) with memory side-effect visibility.
        let mut local_val = seed.wrapping_add(17);
        let ptr_mut = core::hint::black_box(&mut local_val as *mut u32);
        let local_read = unsafe { *ptr_mut };

        // Shared-memory pointer (`addrspace(3)` bridge through generic space).
        let smem_read = unsafe {
            SMEM[0] = seed.wrapping_add(99);
            let smem_ptr = core::hint::black_box(core::ptr::addr_of!(SMEM));
            (&(*smem_ptr))[0]
        };

        // Aggregates: Pair, Flagged (bool + pad), Aligned16, array, tuple, Option.
        let pair = core::hint::black_box(Pair {
            a: seed.wrapping_add(1),
            b: 2.5f32,
        });
        let flagged = core::hint::black_box(Flagged {
            a: seed.wrapping_add(2),
            flag: true,
        });
        let aligned = core::hint::black_box(Aligned16 {
            x: seed.wrapping_add(3),
            y: seed.wrapping_add(4),
        });
        let arr = core::hint::black_box([seed, seed + 1, seed + 2, seed + 3]);
        let tup = core::hint::black_box((seed + 5, true, -(seed as i64)));
        let opt = core::hint::black_box(Some(seed + 11));
        let opt_val = opt.unwrap_or_default();

        // Zero-sized types: (), [u32; 0], empty struct.
        let () = core::hint::black_box(());
        let empty_arr: [u32; 0] = core::hint::black_box([]);
        let _marker = core::hint::black_box(EmptyMarker);

        let agg_sum = (pair.a as u64)
            .wrapping_add(pair.b.to_bits() as u64)
            .wrapping_add(flagged.a as u64)
            .wrapping_add(flagged.flag as u64)
            .wrapping_add(aligned.x as u64)
            .wrapping_add(aligned.y as u64)
            .wrapping_add(arr[0] as u64)
            .wrapping_add(arr[3] as u64)
            .wrapping_add(tup.0 as u64)
            .wrapping_add(tup.1 as u64)
            .wrapping_add(tup.2 as u64)
            .wrapping_add(opt_val as u64)
            .wrapping_add(empty_arr.len() as u64);

        unsafe {
            let p = out.as_mut_ptr();
            p.write(scalar_sum);
            p.add(1).write(local_read as u64);
            p.add(2).write(smem_read as u64);
            p.add(3).write(agg_sum);
        }
    }
}

/// Host reference for `black_box_types` verifying bit-exact identity.
fn expected_black_box_types(seed: u32) -> [u64; 4] {
    let b_true = seed != 0;
    let b_false = seed == 0;
    let v_u8 = (seed & 0xFF) as u8;
    let v_i8 = -((seed & 0x3F) as i8);
    let v_u16 = (seed as u16).wrapping_add(1000);
    let v_i16 = -(seed as i16);
    let v_u32 = seed.wrapping_mul(3);
    let v_i32 = -(seed as i32);
    let v_u64 = (seed as u64) << 33 | 0x55AA;
    let v_i64 = -((seed as i64) << 17);
    let v_u128 = ((seed as u128) << 80) | 0xCAFE_BABE_u128;
    let v_i128 = -(((seed as i128) << 65) + 7);

    let scalar_sum = (b_true as u64)
        .wrapping_add((b_false as u64) << 1)
        .wrapping_add(v_u8 as u64)
        .wrapping_add(v_i8 as i64 as u64)
        .wrapping_add(v_u16 as u64)
        .wrapping_add(v_i16 as i64 as u64)
        .wrapping_add(v_u32 as u64)
        .wrapping_add(v_i32 as i64 as u64)
        .wrapping_add(v_u64)
        .wrapping_add(v_i64 as u64)
        .wrapping_add((v_u128 >> 80) as u64)
        .wrapping_add((v_u128 & 0xFFFF_FFFF) as u64)
        .wrapping_add((v_i128 & 0xFFFF) as u64);

    let agg_sum = (seed.wrapping_add(1) as u64)
        .wrapping_add(2.5f32.to_bits() as u64)
        .wrapping_add(seed.wrapping_add(2) as u64)
        .wrapping_add(1u64)
        .wrapping_add(seed.wrapping_add(3) as u64)
        .wrapping_add(seed.wrapping_add(4) as u64)
        .wrapping_add(seed as u64)
        .wrapping_add((seed + 3) as u64)
        .wrapping_add((seed + 5) as u64)
        .wrapping_add(1u64)
        .wrapping_add((-(seed as i64)) as u64)
        .wrapping_add((seed + 11) as u64);

    [
        scalar_sum,
        seed.wrapping_add(17) as u64,
        seed.wrapping_add(99) as u64,
        agg_sum,
    ]
}

/// Launch all `black_box` kernels and verify every GPU result on the host.
fn main() {
    println!("=== black_box ===");

    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");
    let cfg = LaunchConfig::for_num_elems(1);

    // 1. Guarded vs unprotected f32/f64 kernels (PTX FMA barrier checked by verify-code-shape.sh).
    let inputs = FmaInputs {
        b32: 3.25f32,
        w32: 4.5f32,
        res32: 1.75f32,
        b64: 3.25f64,
        w64: 4.5f64,
        res64: 1.75f64,
    };

    let mut g32 = DeviceBuffer::<f32>::zeroed(&stream, 1).expect("g32 alloc");
    let mut g64 = DeviceBuffer::<f64>::zeroed(&stream, 1).expect("g64 alloc");
    let mut c32 = DeviceBuffer::<f32>::zeroed(&stream, 1).expect("c32 alloc");
    let mut c64 = DeviceBuffer::<f64>::zeroed(&stream, 1).expect("c64 alloc");

    // SAFETY: one active thread writes one element to each output buffer.
    unsafe { module.fma_guarded(&stream, cfg, inputs, &mut g32, &mut g64) }
        .expect("fma_guarded launch");
    // SAFETY: one active thread writes one element to each output buffer.
    unsafe { module.fma_unprotected_control(&stream, cfg, inputs, &mut c32, &mut c64) }
        .expect("fma_unprotected_control launch");

    assert_eq!(
        g32.to_host_vec(&stream).expect("g32"),
        vec![inputs.res32 + inputs.b32 * inputs.w32]
    );
    assert_eq!(
        g64.to_host_vec(&stream).expect("g64"),
        vec![inputs.res64 + inputs.b64 * inputs.w64]
    );
    assert_eq!(
        c32.to_host_vec(&stream).expect("c32"),
        vec![inputs.res32 + inputs.b32 * inputs.w32]
    );
    assert_eq!(
        c64.to_host_vec(&stream).expect("c64"),
        vec![inputs.res64 + inputs.b64 * inputs.w64]
    );
    println!("PASS: fma_guarded and fma_unprotected_control runtime results");

    // 2. Constant-folding barrier.
    let mut cf_out = DeviceBuffer::<u32>::zeroed(&stream, 1).expect("cf_out alloc");
    // SAFETY: one active thread writes one `u32` to `cf_out`.
    unsafe { module.const_fold_barrier(&stream, cfg, &mut cf_out) }
        .expect("const_fold_barrier launch");
    assert_eq!(cf_out.to_host_vec(&stream).expect("cf_out"), vec![42]);
    println!("PASS: const_fold_barrier runtime result");

    // 3. All scalar, pointer, shared-pointer, aggregate, and ZST types.
    let seed = 42u32;
    let mut out = DeviceBuffer::<u64>::zeroed(&stream, 4).expect("out alloc");
    // SAFETY: one active thread writes four `u64` lanes to `out`.
    unsafe { module.black_box_types(&stream, cfg, seed, &mut out) }
        .expect("black_box_types launch");

    let got = out.to_host_vec(&stream).expect("out copy");
    let expected = expected_black_box_types(seed);
    assert_eq!(got, expected.to_vec(), "black_box_types results mismatch");
    println!("PASS: black_box scalars, pointers, shared memory, aggregates, and ZSTs");
    println!("PASS: black_box");
}
