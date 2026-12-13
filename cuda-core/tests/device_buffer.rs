/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cuda_core::{CudaContext, DeviceBuffer, DeviceRepr, DriverError, PinnedHostBuffer};
use std::sync::{Arc, Mutex, MutexGuard};
#[path = "support/stream_gate.rs"]
mod stream_gate;
use std::time::Duration;
use stream_gate::StreamGate;

static GATED_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_gated_test() -> MutexGuard<'static, ()> {
    GATED_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Waits until the context has exactly `expected` strong owners.
fn wait_for_context_strong_count(ctx: &Arc<CudaContext>, expected: usize) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(ctx) != expected {
        assert!(
            std::time::Instant::now() < deadline,
            "context strong count did not settle at {expected}: {}",
            Arc::strong_count(ctx)
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn device_buffer_from_host_roundtrip() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let data = [1_u32, 2, 3, 4, 5];
    let dev_buf =
        DeviceBuffer::from_host(&stream, &data).expect("failed to allocate DeviceBuffer from host");

    assert_eq!(dev_buf.len(), 5);
    assert_eq!(dev_buf.num_bytes(), 20);
    assert!(!dev_buf.is_empty());

    let host_vec = dev_buf
        .to_host_vec(&stream)
        .expect("failed to copy back to host");
    assert_eq!(host_vec, data);
}

#[test]
fn device_buffer_zeroed_initializes_with_zeros() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let dev_buf =
        DeviceBuffer::<f32>::zeroed(&stream, 4).expect("failed to allocate zeroed DeviceBuffer");

    assert_eq!(dev_buf.len(), 4);
    assert_eq!(dev_buf.num_bytes(), 16);

    let host_vec = dev_buf
        .to_host_vec(&stream)
        .expect("failed to copy back to host");
    assert_eq!(host_vec, &[0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn zeroed_is_ready_before_cross_stream_readback() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let writer = ctx.new_stream().expect("failed to create writer stream");
    let reader = ctx.new_stream().expect("failed to create reader stream");
    // The GPU unit test `zeroed_records_a_completion_fence` also checks the
    // actual driver synchronization call. Absence of a worker message cannot
    // prove blocking: the worker may simply not have been scheduled.
    let buffer = DeviceBuffer::<u8>::zeroed(&writer, 1 << 20).unwrap();
    assert!(writer.query().expect("writer query failed"));
    assert_eq!(buffer.to_host_vec(&reader).unwrap(), vec![0; 1 << 20]);

    // Exercise bool's safe constructor too, reading its representation as
    // bytes so the test remains safe even if the ordering regresses.
    let flags = DeviceBuffer::<bool>::zeroed(&writer, 1024).unwrap();
    assert!(writer.query().unwrap());
    assert_eq!(
        flags.cast_elem::<u8>().to_host_vec(&reader).unwrap(),
        vec![0; 1024]
    );
}

#[test]
fn owned_wrapper_roundtrip_preserves_allocation_and_stream() {
    let _gated_test_guard = lock_gated_test();
    #[repr(transparent)]
    struct Counter(std::cell::UnsafeCell<u32>);
    // SAFETY: UnsafeCell has u32's layout and valid initialized representations;
    // neither representation needs Drop or introduces ownership obligations.
    unsafe impl DeviceRepr<u32> for Counter {}

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    // The live buffer adds exactly one context owner (its allocation) on top of
    // this context and its stream.
    let context_refs = Arc::strong_count(&ctx) + 1;
    let values = [1_u32, 7, 42];
    // SAFETY: the following blocking copy initializes the allocation before
    // any read. All accesses use the allocation stream and finish before drop.
    let mut words =
        unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, values.len()) }.unwrap();
    words.copy_from_host(&stream, &values).unwrap();
    wait_for_context_strong_count(&ctx, context_refs);
    let ptr = words.cu_deviceptr();
    let stream_refs = Arc::strong_count(&stream);
    assert_eq!(Arc::strong_count(&ctx), context_refs);

    let counters = words.wrap_elem::<Counter>();
    assert_eq!(counters.cu_deviceptr(), ptr);
    assert_eq!(counters.len(), values.len());
    assert!(Arc::ptr_eq(counters.context(), &ctx));
    assert_eq!(Arc::strong_count(&stream), stream_refs);
    assert_eq!(Arc::strong_count(&ctx), context_refs);

    let words = counters.peel_elem::<u32>();
    assert_eq!(words.cu_deviceptr(), ptr);
    assert_eq!(Arc::strong_count(&stream), stream_refs);
    assert_eq!(Arc::strong_count(&ctx), context_refs);
    assert_eq!(words.to_host_vec(&stream).unwrap(), values);
    drop(words);
    stream.synchronize().unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&stream) != stream_refs - 1 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(Arc::strong_count(&stream), stream_refs - 1);
}

#[test]
fn device_buffer_supports_empty_allocations() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let dev_buf =
        DeviceBuffer::<u8>::zeroed(&stream, 0).expect("failed to allocate empty device buffer");
    assert_eq!(dev_buf.len(), 0);
    assert_eq!(dev_buf.num_bytes(), 0);
    assert!(dev_buf.is_empty());

    let dev_buf_host = DeviceBuffer::<u8>::from_host(&stream, &[])
        .expect("failed to allocate empty device buffer from empty slice");
    assert_eq!(dev_buf_host.len(), 0);
    assert_eq!(dev_buf_host.num_bytes(), 0);
    assert!(dev_buf_host.is_empty());
}

#[test]
fn device_buffer_rejects_allocation_size_overflow() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");
    let overflowing_len = usize::MAX / std::mem::size_of::<u64>() + 1;

    assert!(DeviceBuffer::<u64>::zeroed(&stream, overflowing_len).is_err());
    // SAFETY: the constructor returns an error before allocation, and this
    // test never reads from the uninitialized buffer.
    assert!(unsafe { DeviceBuffer::<u64>::uninitialized_async(&stream, overflowing_len) }.is_err());
}

#[test]
fn device_buffer_async_compat_methods_roundtrip() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let data = [7_u32, 11, 13, 17];
    let mut dev = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, data.len()) }
        .expect("failed to allocate uninitialized device buffer");
    // SAFETY: `data` remains alive and unmodified until the later
    // `to_host_vec` call synchronizes the stream.
    unsafe { dev.copy_from_host_async_unchecked(&stream, &data) }
        .expect("failed to copy host data into device buffer");

    let mut clone = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, data.len()) }
        .expect("failed to allocate clone device buffer");
    clone
        .copy_from_device_async(&dev, &stream)
        .expect("failed to copy device buffer");
    assert_eq!(
        clone
            .to_host_vec(&stream)
            .expect("failed to copy clone back to host"),
        data
    );

    clone
        .zero_async(&stream)
        .expect("failed to zero device buffer");
    assert_eq!(
        clone
            .to_host_vec(&stream)
            .expect("failed to copy zeroed buffer back to host"),
        [0, 0, 0, 0]
    );

    // SAFETY: all prior work on these buffers ran on `stream` itself.
    unsafe { clone.drop_async(&stream) }.expect("failed to async free clone");
    unsafe { dev.drop_async(&stream) }.expect("failed to async free source");

    let empty = unsafe { DeviceBuffer::<u8>::uninitialized_async(&stream, 0) }
        .expect("failed to allocate empty uninitialized device buffer");
    // SAFETY: the empty buffer has no pending work on any stream.
    unsafe { empty.drop_async(&stream) }.expect("failed to async free empty buffer");
    stream.synchronize().expect("stream sync failed");
}

#[test]
fn async_allocation_ordinary_drop_retires_cross_stream_work() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let allocation_stream = ctx
        .new_stream()
        .expect("failed to create allocation stream");
    let use_stream = ctx.new_stream().expect("failed to create use stream");

    let mut dev = unsafe { DeviceBuffer::<u32>::uninitialized_async(&allocation_stream, 4) }
        .expect("failed to allocate async device buffer");
    use_stream
        .join(&allocation_stream)
        .expect("failed to order use stream after allocation stream");
    let gate = StreamGate::arm(&use_stream);
    dev.zero_async(&use_stream)
        .expect("failed to enqueue cross-stream use");

    drop(dev);
    gate.assert_held();
    assert!(!use_stream.query().unwrap(), "drop drained gated work");
    drop(gate);
    ctx.synchronize().expect("context cleanup failed");
}

#[test]
fn async_allocation_drop_async_orders_free_after_allocation_stream() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let allocation_stream = ctx
        .new_stream()
        .expect("failed to create allocation stream");
    let free_stream = ctx.new_stream().expect("failed to create free stream");

    let mut dev = unsafe { DeviceBuffer::<u32>::uninitialized_async(&allocation_stream, 4) }
        .expect("failed to allocate async device buffer");
    let gate = StreamGate::arm(&allocation_stream);
    dev.zero_async(&allocation_stream)
        .expect("failed to enqueue allocation-stream work");

    // SAFETY: the only pending work runs on the allocation stream, which
    // drop_async orders `free_stream` after; that ordering is what this
    // test observes.
    unsafe { dev.drop_async(&free_stream) }
        .expect("drop_async should order free after allocation stream");
    // The driver-call trace unit test checks that the allocation stream's
    // event is joined here; this exercises the real queued dependency too.
    assert!(!free_stream.query().unwrap());
    gate.assert_held();
    drop(gate);
    free_stream.synchronize().unwrap();
}

#[test]
fn sync_allocation_allows_async_drop_after_queued_work() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let mut dev = DeviceBuffer::<u32>::zeroed(&stream, 4)
        .expect("failed to allocate synchronous device buffer");
    let gate = StreamGate::arm(&stream);
    dev.zero_async(&stream)
        .expect("failed to enqueue work before async free");
    // SAFETY: all prior work on this buffer was enqueued on `stream` itself.
    unsafe { dev.drop_async(&stream) }
        .expect("synchronous allocation should support stream-ordered free");

    assert!(!stream.query().unwrap());
    gate.assert_held();
    drop(gate);
    stream.synchronize().unwrap();
}

#[test]
fn drop_async_bind_error_preserves_ordinary_cleanup() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");
    let dev = DeviceBuffer::<u8>::zeroed(&stream, 4096).expect("failed to allocate device buffer");
    let ptr = dev.cu_deviceptr();

    let mut base = 0;
    let mut size = 0;
    assert_eq!(
        unsafe { cuda_bindings::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) },
        cuda_bindings::cudaError_enum_CUDA_SUCCESS,
        "allocation must be live before drop_async"
    );

    let injected = DriverError(cuda_bindings::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
    ctx.record_err::<()>(Err(injected));
    assert_eq!(
        // SAFETY: no pending work on any stream touches this buffer.
        unsafe { dev.drop_async(&stream) },
        Err(injected),
        "drop_async must propagate the pre-disarm bind error"
    );

    ctx.bind_to_thread()
        .expect("ordinary drop should leave the context usable");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let status = unsafe { cuda_bindings::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) };
        if status == cuda_bindings::cudaError_enum_CUDA_ERROR_NOT_FOUND {
            break;
        }
        assert_eq!(status, cuda_bindings::cudaError_enum_CUDA_SUCCESS);
        assert!(
            std::time::Instant::now() < deadline,
            "retirement failed to reclaim the allocation"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn from_host_with_pinned_source_allows_source_drop_after_return() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let expected = vec![21_u32, 34, 55, 89];
    let input =
        PinnedHostBuffer::from_slice(&ctx, &expected).expect("failed to allocate pinned input");
    let dev = DeviceBuffer::from_host(&stream, input.as_slice())
        .expect("failed to copy pinned input to device");
    drop(input);

    assert_eq!(
        dev.to_host_vec(&stream)
            .expect("failed to copy device buffer back to host"),
        expected
    );
}

#[test]
fn copy_from_host_with_pinned_source_allows_source_reuse_after_return() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let expected = vec![3_u32, 5, 8, 13];
    let mut input =
        PinnedHostBuffer::from_slice(&ctx, &expected).expect("failed to allocate pinned input");
    let mut dev =
        DeviceBuffer::<u32>::zeroed(&stream, input.len()).expect("failed to allocate device");

    dev.copy_from_host(&stream, input.as_slice())
        .expect("failed to copy pinned input to device");
    input.as_mut_slice().fill(0);

    assert_eq!(
        dev.to_host_vec(&stream)
            .expect("failed to copy device buffer back to host"),
        expected
    );
}

// Dangerous-path regression: a stream-ordered (`cuMemAllocAsync`) buffer that
// is dropped *implicitly* while a copy is still in flight, with no explicit
// synchronization by the caller. Completion leases retain the allocation
// until the in-flight copy finishes, so it cannot race deallocation.
// Run under `compute-sanitizer --tool memcheck` to catch a regression.
#[test]
fn uninitialized_async_implicit_drop_retains_pending_work() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let n = 1 << 20; // 4 MiB of u32
    let src = DeviceBuffer::<u32>::zeroed(&stream, n).expect("failed to allocate source buffer");
    for _ in 0..64 {
        let mut dst = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, n) }
            .expect("failed to allocate uninitialized device buffer");
        // Enqueue a large async device-to-device copy, then let `dst` drop
        // immediately with no `stream.synchronize()` in between.
        dst.copy_from_device_async(&src, &stream)
            .expect("failed to enqueue device-to-device copy");
        drop(dst);
    }
    stream.synchronize().expect("stream sync failed");
}

#[test]
fn uninitialized_async_cast_elem_implicit_drop_is_stream_ordered() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).expect("failed to create CUDA context");
    let stream = ctx.new_stream().expect("failed to create CUDA stream");

    let n = 1 << 20; // 4 MiB of u32
    let src = DeviceBuffer::<u32>::zeroed(&stream, n).expect("failed to allocate source buffer");
    for _ in 0..64 {
        let mut dst = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, n) }
            .expect("failed to allocate uninitialized device buffer");
        dst.copy_from_device_async(&src, &stream)
            .expect("failed to enqueue device-to-device copy");
        let dst = dst.cast_elem::<std::num::Wrapping<u32>>();
        drop(dst);
    }
    stream.synchronize().expect("stream sync failed");
}

#[test]
fn mutable_subviews_share_allocation_and_split_disjoint_ranges() {
    let _gated_test_guard = lock_gated_test();
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let mut buffer = DeviceBuffer::<u32>::zeroed(&stream, 8).unwrap();
    let base = buffer.cu_deviceptr();
    let allocation_id = buffer.storage().allocation_id();

    let view = buffer.slice_mut(1..7).unwrap();
    assert_eq!(view.cu_deviceptr(), base + 4);
    assert_eq!(view.len(), 6);
    assert_eq!(view.num_bytes(), 24);
    assert!(!view.is_empty());
    assert_eq!(view.storage().allocation_id(), allocation_id);
    assert!(Arc::ptr_eq(view.context(), &ctx));

    let (left, right) = view.split_at_mut(2).unwrap();
    assert_eq!(left.cu_deviceptr(), base + 4);
    assert_eq!(left.len(), 2);
    assert_eq!(right.cu_deviceptr(), base + 12);
    assert_eq!(right.len(), 4);
    assert_eq!(
        left.storage().allocation_id(),
        right.storage().allocation_id()
    );

    let right = right.into_shared();
    assert_eq!(right.cu_deviceptr(), base + 12);
    assert_eq!(right.len(), 4);
    drop((left, right));

    let (empty_left, empty_right) = buffer.slice_mut(3..3).unwrap().split_at_mut(0).unwrap();
    assert!(empty_left.is_empty());
    assert!(empty_right.is_empty());
    assert_eq!(empty_left.cu_deviceptr(), base + 12);
    assert_eq!(empty_right.cu_deviceptr(), base + 12);
    drop((empty_left, empty_right));

    assert!(buffer.slice_mut(5..9).is_err());
    let start = 3;
    let end = 2;
    assert!(buffer.slice_mut(start..end).is_err());
    assert!(buffer.slice_mut(0..4).unwrap().split_at_mut(5).is_err());
    assert_eq!(buffer.to_host_vec(&stream).unwrap(), [0; 8]);
}
