/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! `DeviceBuffer::into_raw_parts` after work that has already completed.

use cuda_core::{CudaContext, DeviceBuffer};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[path = "support/stream_gate.rs"]
mod stream_gate;
use stream_gate::StreamGate;

// The copy has finished before `into_raw_parts` is called.
#[test]
fn into_raw_parts_after_a_synchronized_copy_returns_the_allocation() {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");
    let values = [1_u32, 2, 3, 4];

    for round in 0..200 {
        let mut buffer = DeviceBuffer::<u32>::zeroed(&stream, values.len()).unwrap();
        buffer.copy_from_host(&stream, &values).unwrap();
        let expected = buffer.cu_deviceptr();

        let (ptr, len, context) = buffer.into_raw_parts();
        assert_eq!(ptr, expected, "round {round}");
        assert_eq!(len, values.len());

        // SAFETY: the parts came from `into_raw_parts` on a synchronous
        // allocation of initialized `u32` values; ownership moves back once.
        let buffer = unsafe { DeviceBuffer::<u32>::from_raw_parts(ptr, len, context) };
        assert_eq!(buffer.to_host_vec(&stream).unwrap(), values);
    }
}

#[test]
fn into_raw_parts_after_a_synchronized_zero_fill_returns_the_allocation() {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    for _ in 0..200 {
        let mut buffer = DeviceBuffer::<u64>::from_host(&stream, &[7, 8, 9]).unwrap();
        buffer.zero_async(&stream).unwrap();
        stream.synchronize().unwrap();

        let (ptr, len, context) = buffer.into_raw_parts();
        // SAFETY: as above.
        let buffer = unsafe { DeviceBuffer::<u64>::from_raw_parts(ptr, len, context) };
        assert_eq!(buffer.to_host_vec(&stream).unwrap(), [0, 0, 0]);
    }
}

// The worker drops the old lease later. That must not free the memory.
#[test]
fn a_late_retirement_does_not_free_the_detached_allocation() {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    for _ in 0..20 {
        let baseline = Arc::strong_count(&ctx);
        let mut buffer = DeviceBuffer::<u32>::zeroed(&stream, 4).unwrap();
        buffer.copy_from_host(&stream, &[5, 6, 7, 8]).unwrap();
        let (ptr, len, context) = buffer.into_raw_parts();

        // Wait for the worker: the allocation holds a context ref until then.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(&ctx) > baseline + 1 {
            assert!(Instant::now() < deadline, "retirement did not finish");
            std::thread::yield_now();
        }
        // SAFETY: as above.
        let buffer = unsafe { DeviceBuffer::<u32>::from_raw_parts(ptr, len, context) };
        assert_eq!(buffer.to_host_vec(&stream).unwrap(), [5, 6, 7, 8]);
    }
}

// Unfinished work must still be refused.
#[test]
fn into_raw_parts_still_refuses_an_allocation_with_work_in_flight() {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");
    let mut buffer = DeviceBuffer::<u32>::from_host(&stream, &[1; 32]).unwrap();

    let gate = StreamGate::arm(&stream);
    buffer.zero_async(&stream).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| buffer.into_raw_parts()));
    gate.assert_held();
    drop(gate);
    stream.synchronize().unwrap();

    assert!(result.is_err(), "detached memory the GPU had yet to write");
}

// A shared buffer must still be refused.
#[test]
fn into_raw_parts_still_refuses_a_shared_allocation() {
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");
    let buffer = DeviceBuffer::<u32>::from_host(&stream, &[1, 2]).unwrap();
    let other_view = buffer.storage().clone();
    stream.synchronize().unwrap();

    let result = catch_unwind(AssertUnwindSafe(|| buffer.into_raw_parts()));

    assert!(result.is_err(), "detached memory that is still shared");
    drop(other_view);
}
