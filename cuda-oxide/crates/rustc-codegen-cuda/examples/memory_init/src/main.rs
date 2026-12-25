/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end GPU regression coverage for `ptr::write_bytes`, `mem::zeroed`,
//! `MaybeUninit::zeroed`, and `<[T]>::fill` (#1752).
//!
//! Usage:
//!   cargo oxide run memory_init
//!   cargo oxide run --emit-nvvm-ir --arch=sm_86 memory_init

use core::mem::MaybeUninit;
use core::num::NonZeroU32;
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

/// Zero-sized marker struct verifying ZST `write_bytes` no-op erasure.
#[derive(Clone, Copy)]
pub struct EmptyMarker;

/// Plain `#[repr(C)]` struct containing a `bool` and trailing padding.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FlaggedRecord {
    /// Leading 32-bit word.
    pub id: u32,
    /// Trailing boolean flag followed by three padding bytes.
    pub active: bool,
    /// Trailing 64-bit counter.
    pub count: u64,
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Exercise `ptr::write_bytes` across `u8`, `u32`, `FlaggedRecord`,
    /// guard bytes, zero-sized types, and shared memory (`addrspace(3)`).
    #[kernel]
    pub fn test_write_bytes(
        mut byte_buf: DisjointSlice<u8>,
        mut word_buf: DisjointSlice<u32>,
        mut smem_out: DisjointSlice<u32>,
    ) {
        static mut SMEM: SharedArray<u32, 8> = SharedArray::UNINIT;
        if thread::index_1d().get() != 0 {
            return;
        }

        unsafe {
            // 1. Byte fill with guard bytes at indices 0 and 7 preserved.
            core::ptr::write_bytes(byte_buf.as_mut_ptr().add(1), 0x5Au8, 6);

            // 2. Multi-byte (`u32`, stride 4) fill with guard words at 0 and 5.
            core::ptr::write_bytes(word_buf.as_mut_ptr().add(1), 0xA5u8, 4);

            // 3. Zero-sized pointees (`()`, `[u32; 0]`, `EmptyMarker`) erase cleanly.
            let mut unit = ();
            core::ptr::write_bytes(&mut unit as *mut (), 0xFFu8, 16);
            let mut empty_arr: [u32; 0] = [];
            core::ptr::write_bytes(&mut empty_arr as *mut [u32; 0], 0xFFu8, 8);
            let mut marker = EmptyMarker;
            core::ptr::write_bytes(&mut marker as *mut EmptyMarker, 0xFFu8, 4);

            // 4. Shared-memory (`addrspace(3)`) destination fill.
            let smem_ptr = core::ptr::addr_of_mut!(SMEM).cast::<u32>();
            core::ptr::write_bytes(smem_ptr, 0x3Cu8, 4);
            core::ptr::write_bytes(smem_ptr.add(4), 0x00u8, 4);
            let out_ptr = smem_out.as_mut_ptr();
            let mut i = 0usize;
            while i < 8 {
                out_ptr.add(i).write(smem_ptr.add(i).read());
                i += 1;
            }
        }
    }

    /// Exercise `core::mem::zeroed` and `core::mem::MaybeUninit::zeroed` on
    /// scalars, fixed arrays, structs with padding/`bool`, `Option<u32>`, and
    /// `MaybeUninit<NonZeroU32>` overwritten before `assume_init`.
    #[kernel]
    pub fn test_zeroed_and_maybe_uninit(mut out: DisjointSlice<u64>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        unsafe {
            let z_u32: u32 = core::mem::zeroed();
            let z_f64: f64 = core::mem::zeroed();
            let z_arr: [u32; 8] = core::mem::zeroed();
            let z_rec: FlaggedRecord = core::mem::zeroed();
            let z_opt: Option<u32> = core::mem::zeroed();

            let mu_arr: [u32; 4] = MaybeUninit::<[u32; 4]>::zeroed().assume_init();
            let mu_rec: FlaggedRecord = MaybeUninit::<FlaggedRecord>::zeroed().assume_init();

            // `MaybeUninit<NonZeroU32>::zeroed()` is sound to construct; write
            // a valid non-zero value before calling `assume_init`.
            let mut mu_nz: MaybeUninit<NonZeroU32> = MaybeUninit::zeroed();
            mu_nz.write(NonZeroU32::new_unchecked(77));
            let nz_val = mu_nz.assume_init().get();

            let mut arr_or = 0u32;
            let mut i = 0usize;
            while i < 8 {
                arr_or |= z_arr[i];
                i += 1;
            }
            let mut mu_or = 0u32;
            let mut j = 0usize;
            while j < 4 {
                mu_or |= mu_arr[j];
                j += 1;
            }

            let opt_tag = match z_opt {
                None => 0u64,
                Some(v) => 1u64 + (v as u64),
            };

            let p = out.as_mut_ptr();
            p.write(z_u32 as u64);
            p.add(1).write(z_f64.to_bits());
            p.add(2).write((arr_or | mu_or) as u64);
            p.add(3)
                .write((z_rec.id as u64) | ((z_rec.active as u64) << 32) | z_rec.count);
            p.add(4)
                .write((mu_rec.id as u64) | ((mu_rec.active as u64) << 32) | mu_rec.count);
            p.add(5).write(opt_tag);
            p.add(6).write(nz_val as u64);
        }
    }

    /// Exercise `<[T]>::fill` on `[u8]`, `[i8]`, `[bool]`, and `[u32]` with
    /// zero, uniform-byte, and non-uniform patterns.
    #[kernel]
    pub fn test_slice_fill(mut bytes_out: DisjointSlice<u8>, mut words_out: DisjointSlice<u32>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        let mut local_u8 = [0xFFu8; 6];
        local_u8.fill(0x2Bu8);

        let mut local_i8 = [12i8; 4];
        local_i8.fill(-5i8);

        let mut local_bool = [true; 4];
        local_bool.fill(false);

        let mut local_u32_zero = [0xDEAD_BEEFu32; 4];
        local_u32_zero.fill(0);

        let mut local_u32_uniform = [0u32; 4];
        local_u32_uniform.fill(0x5A5A_5A5A);

        let mut local_u32_mixed = [0u32; 4];
        local_u32_mixed.fill(0x1234_5678);

        unsafe {
            let bp = bytes_out.as_mut_ptr();
            let mut i = 0usize;
            while i < 6 {
                bp.add(i).write(local_u8[i]);
                i += 1;
            }
            let mut j = 0usize;
            while j < 4 {
                bp.add(6 + j).write(local_i8[j] as u8);
                bp.add(10 + j).write(local_bool[j] as u8);
                j += 1;
            }

            let wp = words_out.as_mut_ptr();
            let mut k = 0usize;
            while k < 4 {
                wp.add(k).write(local_u32_zero[k]);
                wp.add(4 + k).write(local_u32_uniform[k]);
                wp.add(8 + k).write(local_u32_mixed[k]);
                k += 1;
            }
        }
    }
}

/// Launch all memory-initialization kernels and verify every GPU output on host.
fn main() {
    println!("=== memory_init ===");

    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");
    let cfg = LaunchConfig::for_num_elems(1);

    // 1. `ptr::write_bytes` (global bytes, global u32, ZSTs, shared memory).
    let mut byte_buf =
        DeviceBuffer::from_host(&stream, &[0x11u8, 0, 0, 0, 0, 0, 0, 0xEEu8]).expect("byte_buf");
    let mut word_buf =
        DeviceBuffer::from_host(&stream, &[0x1111_1111u32, 0, 0, 0, 0, 0xEEEE_EEEEu32])
            .expect("word_buf");
    let mut smem_out = DeviceBuffer::<u32>::zeroed(&stream, 8).expect("smem_out");

    // SAFETY: one active thread writes strictly within the allocated buffer lengths.
    unsafe { module.test_write_bytes(&stream, cfg, &mut byte_buf, &mut word_buf, &mut smem_out) }
        .expect("test_write_bytes launch");

    assert_eq!(
        byte_buf.to_host_vec(&stream).expect("byte_buf copy"),
        vec![0x11, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0xEE]
    );
    assert_eq!(
        word_buf.to_host_vec(&stream).expect("word_buf copy"),
        vec![
            0x1111_1111,
            0xA5A5_A5A5,
            0xA5A5_A5A5,
            0xA5A5_A5A5,
            0xA5A5_A5A5,
            0xEEEE_EEEE,
        ]
    );
    assert_eq!(
        smem_out.to_host_vec(&stream).expect("smem_out copy"),
        vec![
            0x3C3C_3C3C,
            0x3C3C_3C3C,
            0x3C3C_3C3C,
            0x3C3C_3C3C,
            0,
            0,
            0,
            0,
        ]
    );
    println!("PASS: ptr::write_bytes (u8, u32, guard bytes, ZSTs, SharedArray)");

    // 2. `mem::zeroed` and `MaybeUninit::zeroed`.
    let mut zero_out =
        DeviceBuffer::from_host(&stream, &[0xFFFF_FFFF_FFFF_FFFFu64; 7]).expect("zero_out");
    // SAFETY: one active thread writes seven u64 lanes.
    unsafe { module.test_zeroed_and_maybe_uninit(&stream, cfg, &mut zero_out) }
        .expect("test_zeroed_and_maybe_uninit launch");
    assert_eq!(
        zero_out.to_host_vec(&stream).expect("zero_out copy"),
        vec![0, 0, 0, 0, 0, 0, 77]
    );
    println!("PASS: mem::zeroed and MaybeUninit::zeroed");

    // 3. `<[T]>::fill`.
    let mut bytes_out = DeviceBuffer::<u8>::zeroed(&stream, 14).expect("bytes_out");
    let mut words_out = DeviceBuffer::<u32>::zeroed(&stream, 12).expect("words_out");
    // SAFETY: one active thread writes 14 bytes and 12 u32 words.
    unsafe { module.test_slice_fill(&stream, cfg, &mut bytes_out, &mut words_out) }
        .expect("test_slice_fill launch");

    let mut expected_bytes = vec![0x2Bu8; 6];
    expected_bytes.extend_from_slice(&[(-5i8) as u8; 4]);
    expected_bytes.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        bytes_out.to_host_vec(&stream).expect("bytes_out copy"),
        expected_bytes
    );

    let mut expected_words = vec![0u32; 4];
    expected_words.extend_from_slice(&[0x5A5A_5A5A; 4]);
    expected_words.extend_from_slice(&[0x1234_5678; 4]);
    assert_eq!(
        words_out.to_host_vec(&stream).expect("words_out copy"),
        expected_words
    );
    println!("PASS: <[T]>::fill (u8, i8, bool, u32)");
    println!("PASS: memory_init");
}
