/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Regression coverage for unaligned memory access.
//!
//! Covers both manually offset raw pointers and `#[repr(packed)]` field
//! projections formed with `addr_of!` / `addr_of_mut!`.
//!
//! Usage:
//!   cargo oxide run unaligned_memory
//!   CUDA_OXIDE_NO_OPT=1 cargo oxide run unaligned_memory

use cuda_core::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, device, kernel, thread};

/// Struct with a `bool` and trailing padding for `read_unaligned` regression (#1899).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct WithBoolAndPad {
    /// Leading 32-bit word.
    pub a: u32,
    /// Trailing boolean flag followed by 3 padding bytes.
    pub flag: bool,
}

/// Packed struct containing a `bool` and unaligned `u32` (#1899).
#[derive(Clone, Copy)]
#[repr(C, packed)]
pub struct PackedWithBool {
    /// Leading tag byte.
    pub tag: u8,
    /// Boolean flag at byte offset 1.
    pub flag: bool,
    /// Unaligned 32-bit value at byte offset 2.
    pub val: u32,
}

/// Nested struct containing `WithBoolAndPad` and a tuple with `bool` (#1899).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NestedBoolAggregate {
    /// Inner bool-and-padding struct.
    pub inner: WithBoolAndPad,
    /// Extra boolean flag.
    pub active: bool,
}

/// Four-field by-value struct exercising `read_unaligned(addr_of!(p))` followed by `p.f1` (#1901).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct QuadWords {
    /// First 32-bit word (`f0`).
    pub f0: u32,
    /// Second 32-bit word (`f1`), beyond `Unaligned<QuadWords>`'s single field index `0`.
    pub f1: u32,
    /// Third 32-bit word (`f2`).
    pub f2: u32,
    /// Fourth 32-bit word (`f3`).
    pub f3: u32,
}

/// Read `p` through `read_unaligned(addr_of!(p))` (casting `&p` to `*const Unaligned<QuadWords>`)
/// and then project `p.f1` and `p.f3` directly from the same parameter slot (#1901).
#[device]
#[inline(never)]
pub fn unaligned_copy_then_field_read(p: QuadWords) -> u64 {
    let copied: QuadWords = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(p)) };
    let q = p;
    (copied.f0 as u64) + (p.f1 as u64) + (q.f3 as u64)
}

#[cuda_module]
mod kernels {
    use super::*;

    #[repr(C, packed)]
    struct PackedPacket {
        tag: u8,
        value: u32,
    }

    #[repr(C, packed(2))]
    struct PackedPacket2 {
        tag: u8,
        value: u32,
    }

    #[kernel]
    pub fn read_unaligned_u32(input: &[u8], mut out: DisjointSlice<u32>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        if let Some(slot) = out.get_mut(thread::index_1d()) {
            unsafe {
                // `input.as_ptr().add(1)` is byte-aligned only. Casting it to
                // `*const u32` deliberately creates an under-aligned pointer.
                let ptr = input.as_ptr().add(1).cast::<u32>();
                *slot = core::ptr::read_unaligned(ptr);
            }
        }
    }

    #[kernel]
    pub fn write_unaligned_u32(value: u32, mut out: DisjointSlice<u8>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        unsafe {
            // Preserve byte 0 and byte 5 as guards. The `u32` write occupies
            // bytes 1..=4 and therefore starts at an address not aligned to 4.
            let ptr = out.as_mut_ptr().add(1).cast::<u32>();
            core::ptr::write_unaligned(ptr, value);
        }
    }

    #[kernel]
    pub fn read_packed_field(input: &[u8], mut out: DisjointSlice<u32>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        if let Some(slot) = out.get_mut(thread::index_1d()) {
            unsafe {
                let packet = input.as_ptr().cast::<PackedPacket>();
                let value_ptr = core::ptr::addr_of!((*packet).value);
                *slot = core::ptr::read_unaligned(value_ptr);
            }
        }
    }

    #[kernel]
    pub fn write_packed_field(value: u32, mut out: DisjointSlice<u8>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        unsafe {
            let packet = out.as_mut_ptr().cast::<PackedPacket>();
            let value_ptr = core::ptr::addr_of_mut!((*packet).value);
            core::ptr::write_unaligned(value_ptr, value);
        }
    }

    #[kernel]
    pub fn read_packed_two_field(input: &[u8], mut out: DisjointSlice<u32>) {
        if thread::index_1d().get() != 0 {
            return;
        }

        if let Some(slot) = out.get_mut(thread::index_1d()) {
            unsafe {
                let packet = input.as_ptr().cast::<PackedPacket2>();
                let value_ptr = core::ptr::addr_of!((*packet).value);
                *slot = core::ptr::read_unaligned(value_ptr);
            }
        }
    }

    /// Regression kernel for #1901: `read_unaligned(addr_of!(p))` followed by `p.f1` and `q.f3`.
    #[kernel]
    pub fn read_unaligned_then_project_fields(p: QuadWords, mut out: DisjointSlice<u64>) {
        if thread::index_1d().get() != 0 {
            return;
        }
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = unaligned_copy_then_field_read(p);
        }
    }

    /// Regression kernel for #1899: `read_unaligned` of `bool`, bool-bearing
    /// padded structs, packed structs with `bool`, `[bool; 4]`, tuples,
    /// `Option<PackedWithBool>`, shared-memory bytes, and ZSTs.
    #[kernel]
    pub fn read_unaligned_bool_and_aggregates(
        bytes: &[u8],
        local_flag: bool,
        local_struct: WithBoolAndPad,
        opt_packed: Option<PackedWithBool>,
        mut out: DisjointSlice<u32>,
    ) {
        static mut SMEM_BYTES: SharedArray<u8, 16> = SharedArray::UNINIT;
        if thread::index_1d().get() != 0 {
            return;
        }

        unsafe {
            // 1. Scalar `bool` from local (`addr_of!`) and unaligned global buffer.
            let b_local: bool = core::ptr::read_unaligned(core::ptr::addr_of!(local_flag));
            let b_global_true: bool =
                core::ptr::read_unaligned(bytes.as_ptr().add(1).cast::<bool>());
            let b_global_false: bool =
                core::ptr::read_unaligned(bytes.as_ptr().add(2).cast::<bool>());

            // 2. `WithBoolAndPad` from local (`addr_of!`) and unaligned global offset + 1.
            let s_local: WithBoolAndPad =
                core::ptr::read_unaligned(core::ptr::addr_of!(local_struct));
            let s_global: WithBoolAndPad =
                core::ptr::read_unaligned(bytes.as_ptr().add(3).cast::<WithBoolAndPad>());

            // 3. `PackedWithBool` from unaligned global offset + 11.
            let p_global: PackedWithBool =
                core::ptr::read_unaligned(bytes.as_ptr().add(11).cast::<PackedWithBool>());
            let p_val = p_global.val;

            // 4. `[bool; 4]` from shared memory at unaligned offset + 1.
            let smem_base = core::ptr::addr_of_mut!(SMEM_BYTES).cast::<u8>();
            smem_base.write(0xAA);
            smem_base.add(1).write(1);
            smem_base.add(2).write(0);
            smem_base.add(3).write(1);
            smem_base.add(4).write(1);
            let smem_ptr = smem_base.add(1).cast::<[bool; 4]>();
            let arr_smem: [bool; 4] = core::ptr::read_unaligned(smem_ptr);
            let arr_mask = (arr_smem[0] as u32)
                | ((arr_smem[1] as u32) << 1)
                | ((arr_smem[2] as u32) << 2)
                | ((arr_smem[3] as u32) << 3);

            // 5. Tuple `(u32, bool)` and nested bool aggregate via `addr_of!`.
            let tup: (u32, bool) = (s_local.a.wrapping_add(7), !s_local.flag);
            let tup_copy: (u32, bool) = core::ptr::read_unaligned(core::ptr::addr_of!(tup));
            let nested = NestedBoolAggregate {
                inner: s_local,
                active: true,
            };
            let nested_copy: NestedBoolAggregate =
                core::ptr::read_unaligned(core::ptr::addr_of!(nested));

            // 6. `Option<PackedWithBool>` via `read_unaligned`.
            let opt_copy: Option<PackedWithBool> =
                core::ptr::read_unaligned(core::ptr::addr_of!(opt_packed));
            let opt_sum = match opt_copy {
                Some(v) => {
                    let vv = v.val;
                    vv + (v.tag as u32) + (v.flag as u32)
                }
                None => 0xFFFF,
            };

            // 7. Zero-sized types: `()` and `[u8; 0]`.
            let unit_val = ();
            let () = core::ptr::read_unaligned(core::ptr::addr_of!(unit_val));
            let empty_arr: [u8; 0] = [];
            let empty_copy: [u8; 0] = core::ptr::read_unaligned(core::ptr::addr_of!(empty_arr));

            let dst = out.as_mut_ptr();
            dst.write(
                (b_local as u32) | ((b_global_true as u32) << 1) | ((b_global_false as u32) << 2),
            );
            dst.add(1).write(s_local.a + (s_local.flag as u32));
            dst.add(2).write(s_global.a + (s_global.flag as u32));
            dst.add(3)
                .write(p_val + (p_global.tag as u32) + (p_global.flag as u32));
            dst.add(4).write(arr_mask);
            dst.add(5).write(tup_copy.0 + (tup_copy.1 as u32));
            dst.add(6).write(
                nested_copy.inner.a + (nested_copy.active as u32) + (empty_copy.len() as u32),
            );
            dst.add(7).write(opt_sum);
        }
    }

    /// Write and read back `WithBoolAndPad` at byte offset + 1 while preserving
    /// surrounding guard bytes (#1899).
    #[kernel]
    pub fn write_then_read_unaligned_bool_struct(
        val: WithBoolAndPad,
        mut buf: DisjointSlice<u8>,
        mut out: DisjointSlice<u32>,
    ) {
        if thread::index_1d().get() != 0 {
            return;
        }
        unsafe {
            let unaligned_ptr = buf.as_mut_ptr().add(1).cast::<WithBoolAndPad>();
            core::ptr::write_unaligned(unaligned_ptr, val);
            let back = core::ptr::read_unaligned(unaligned_ptr);
            let dst = out.as_mut_ptr();
            dst.write(back.a);
            dst.add(1).write(back.flag as u32);
        }
    }
}

fn main() {
    println!("=== unaligned_memory ===");

    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");
    let cfg = LaunchConfig::for_num_elems(1);

    // ---------------------------------------------------------------------
    // Manual read_unaligned
    // ---------------------------------------------------------------------

    const READ_BYTES: [u8; 6] = [0xA5, 0x12, 0x34, 0x56, 0x78, 0x5A];
    let expected_read =
        u32::from_ne_bytes([READ_BYTES[1], READ_BYTES[2], READ_BYTES[3], READ_BYTES[4]]);

    let input = DeviceBuffer::from_host(&stream, &READ_BYTES).expect("read input allocation");
    let mut read_out = DeviceBuffer::<u32>::zeroed(&stream, 1).expect("read output allocation");

    // SAFETY: one thread executes the kernel; `input` contains at least five
    // bytes from the base, and `read_out` contains one writable `u32`.
    unsafe { module.read_unaligned_u32(&stream, cfg, &input, &mut read_out) }
        .expect("read_unaligned_u32 launch");

    let read_result = read_out.to_host_vec(&stream).expect("copy read result");
    assert_eq!(read_result, vec![expected_read], "read_unaligned result");
    println!("PASS: read_unaligned from base + 1");

    // ---------------------------------------------------------------------
    // Manual write_unaligned
    // ---------------------------------------------------------------------

    const WRITE_VALUE: u32 = 0x7856_3412;
    const LEFT_GUARD: u8 = 0xA5;
    const RIGHT_GUARD: u8 = 0x5A;

    let initial_write = [LEFT_GUARD, 0, 0, 0, 0, RIGHT_GUARD];
    let mut write_out =
        DeviceBuffer::from_host(&stream, &initial_write).expect("write output allocation");

    // SAFETY: one thread executes the kernel; `write_out` provides six writable
    // bytes, so the four-byte write beginning at byte 1 is fully in bounds.
    unsafe { module.write_unaligned_u32(&stream, cfg, WRITE_VALUE, &mut write_out) }
        .expect("write_unaligned_u32 launch");

    let write_result = write_out.to_host_vec(&stream).expect("copy write result");
    let expected_bytes = WRITE_VALUE.to_ne_bytes();

    assert_eq!(
        &write_result[1..5],
        &expected_bytes,
        "write_unaligned payload bytes"
    );
    println!("PASS: write_unaligned to base + 1");

    assert_eq!(write_result[0], LEFT_GUARD, "left guard byte");
    assert_eq!(write_result[5], RIGHT_GUARD, "right guard byte");
    println!("PASS: guard bytes preserved");

    // ---------------------------------------------------------------------
    // #[repr(C, packed)] field read
    // ---------------------------------------------------------------------

    let mut packed_read_out =
        DeviceBuffer::<u32>::zeroed(&stream, 1).expect("packed read output allocation");

    // SAFETY: `READ_BYTES` contains at least the five bytes occupied by
    // `PackedPacket`; the kernel only forms the raw field address and performs
    // an unaligned four-byte read from bytes 1..=4.
    unsafe { module.read_packed_field(&stream, cfg, &input, &mut packed_read_out) }
        .expect("read_packed_field launch");

    let packed_read_result = packed_read_out
        .to_host_vec(&stream)
        .expect("copy packed read result");
    assert_eq!(
        packed_read_result,
        vec![expected_read],
        "packed field read result"
    );
    println!("PASS: repr(packed) field read at rustc offset 1");

    // ---------------------------------------------------------------------
    // #[repr(C, packed)] field write
    // ---------------------------------------------------------------------

    let mut packed_write_out =
        DeviceBuffer::from_host(&stream, &initial_write).expect("packed write output allocation");

    // SAFETY: `packed_write_out` contains six writable bytes. `PackedPacket`
    // occupies bytes 0..=4, and its `value` field occupies bytes 1..=4.
    unsafe { module.write_packed_field(&stream, cfg, WRITE_VALUE, &mut packed_write_out) }
        .expect("write_packed_field launch");

    let packed_write_result = packed_write_out
        .to_host_vec(&stream)
        .expect("copy packed write result");
    assert_eq!(
        &packed_write_result[1..5],
        &expected_bytes,
        "packed field write payload bytes"
    );
    assert_eq!(
        packed_write_result[0], LEFT_GUARD,
        "packed write left guard byte"
    );
    assert_eq!(
        packed_write_result[5], RIGHT_GUARD,
        "packed write right guard byte"
    );
    println!("PASS: repr(packed) field write at rustc offset 1");

    // ---------------------------------------------------------------------
    // #[repr(C, packed(2))] field read
    // ---------------------------------------------------------------------

    const PACKED_TWO_BYTES: [u8; 7] = [0xA5, 0xCC, 0x12, 0x34, 0x56, 0x78, 0x5A];
    let expected_packed_two = u32::from_ne_bytes([
        PACKED_TWO_BYTES[2],
        PACKED_TWO_BYTES[3],
        PACKED_TWO_BYTES[4],
        PACKED_TWO_BYTES[5],
    ]);
    let packed_two_input =
        DeviceBuffer::from_host(&stream, &PACKED_TWO_BYTES).expect("packed(2) input allocation");
    let mut packed_two_out =
        DeviceBuffer::<u32>::zeroed(&stream, 1).expect("packed(2) output allocation");

    // SAFETY: `PackedPacket2::value` begins at byte 2 and occupies bytes 2..=5.
    unsafe { module.read_packed_two_field(&stream, cfg, &packed_two_input, &mut packed_two_out) }
        .expect("read_packed_two_field launch");

    let packed_two_result = packed_two_out
        .to_host_vec(&stream)
        .expect("copy packed(2) result");
    assert_eq!(
        packed_two_result,
        vec![expected_packed_two],
        "packed(2) field read result"
    );
    println!("PASS: repr(packed(2)) field read at rustc offset 2");

    // ---------------------------------------------------------------------
    // read_unaligned(addr_of!(p)) followed by direct p.f1 / q.f3 (#1901)
    // ---------------------------------------------------------------------

    let mut proj_out = DeviceBuffer::<u64>::zeroed(&stream, 1).expect("proj output allocation");
    let quad = QuadWords {
        f0: 10,
        f1: 20,
        f2: 30,
        f3: 40,
    };
    // SAFETY: one thread executes the kernel; `proj_out` provides one writable `u64`.
    unsafe { module.read_unaligned_then_project_fields(&stream, cfg, quad, &mut proj_out) }
        .expect("read_unaligned_then_project_fields launch");
    let proj_result = proj_out.to_host_vec(&stream).expect("copy proj result");
    assert_eq!(proj_result, vec![70], "read_unaligned + field_addr result");
    println!("PASS: read_unaligned(addr_of!(p)) followed by p.f1 and q.f3");

    // ---------------------------------------------------------------------
    // read_unaligned / write_unaligned for bool and bool-bearing aggregates (#1899)
    // ---------------------------------------------------------------------

    let mut bool_bytes = [0xA5u8; 20];
    bool_bytes[1] = 1; // b_global_true
    bool_bytes[2] = 0; // b_global_false
    // offset 3..11: WithBoolAndPad { a: 0x1122_3344, flag: true }
    bool_bytes[3..7].copy_from_slice(&0x1122_3344u32.to_ne_bytes());
    bool_bytes[7] = 1;
    // offset 11..17: PackedWithBool { tag: 9, flag: true, val: 0x0001_0000 }
    bool_bytes[11] = 9;
    bool_bytes[12] = 1;
    bool_bytes[13..17].copy_from_slice(&0x0001_0000u32.to_ne_bytes());

    let bool_in = DeviceBuffer::from_host(&stream, &bool_bytes).expect("bool_bytes alloc");
    let mut bool_out = DeviceBuffer::<u32>::zeroed(&stream, 8).expect("bool_out alloc");
    let local_struct = WithBoolAndPad { a: 100, flag: true };
    let opt_packed = Some(PackedWithBool {
        tag: 5,
        flag: true,
        val: 200,
    });

    // SAFETY: one active thread reads valid encoded bytes inside `bool_in` and writes 8 `u32` lanes.
    unsafe {
        module.read_unaligned_bool_and_aggregates(
            &stream,
            cfg,
            &bool_in,
            true,
            local_struct,
            opt_packed,
            &mut bool_out,
        )
    }
    .expect("read_unaligned_bool_and_aggregates launch");

    let bool_res = bool_out.to_host_vec(&stream).expect("copy bool_out");
    assert_eq!(
        bool_res,
        vec![
            0b011,       // local=true, global_true=true, global_false=false
            101,         // local_struct: 100 + 1
            0x1122_3345, // s_global: 0x1122_3344 + 1
            0x0001_000A, // p_global: 0x0001_0000 + 9 + 1
            0b1101,      // [true, false, true, true] from shared memory
            107,         // tuple: (107, false) -> 107 + 0
            101,         // nested: 100 + 1 + 0
            206,         // opt_packed: 200 + 5 + 1
        ],
        "read_unaligned bool and aggregate results"
    );
    println!(
        "PASS: read_unaligned of bool, bool structs, packed structs, [bool; 4] (smem), Option, and ZSTs"
    );

    let mut rt_buf_host = [0u8; 10];
    rt_buf_host[0] = LEFT_GUARD;
    rt_buf_host[9] = RIGHT_GUARD;
    let mut rt_buf = DeviceBuffer::from_host(&stream, &rt_buf_host).expect("rt_buf alloc");
    let mut rt_out = DeviceBuffer::<u32>::zeroed(&stream, 2).expect("rt_out alloc");
    let rt_val = WithBoolAndPad {
        a: 0xDEAD_BEEF,
        flag: true,
    };
    // SAFETY: `rt_buf` has 10 writable bytes; `WithBoolAndPad` occupies bytes 1..9.
    unsafe {
        module.write_then_read_unaligned_bool_struct(&stream, cfg, rt_val, &mut rt_buf, &mut rt_out)
    }
    .expect("write_then_read_unaligned_bool_struct launch");

    let rt_buf_after = rt_buf.to_host_vec(&stream).expect("copy rt_buf");
    let rt_out_after = rt_out.to_host_vec(&stream).expect("copy rt_out");
    assert_eq!(rt_buf_after[0], LEFT_GUARD, "left guard preserved");
    assert_eq!(rt_buf_after[9], RIGHT_GUARD, "right guard preserved");
    assert_eq!(
        rt_out_after,
        vec![0xDEAD_BEEF, 1],
        "unaligned round-trip value"
    );
    println!("PASS: write_unaligned + read_unaligned round-trip for WithBoolAndPad at base + 1");

    println!("PASS: unaligned_memory");
}
