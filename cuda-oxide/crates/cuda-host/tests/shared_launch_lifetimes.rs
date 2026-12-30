/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#![cfg(feature = "async")]

use cuda_async::{
    device_box::DeviceBox, device_operation::DeviceOperation, launch::AsyncKernelLaunchBuilder,
    scheduling_policies::SingleStream,
};
use cuda_core::{Context, DeviceBuffer, LaunchConfig, Stream, memory};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, mpsc},
    task::{Context as TaskContext, Waker},
    time::Duration,
};

const PTX: &str = ".version 7.0\n.target sm_52\n.address_size 64\n.visible .entry use_slice(.param .u64 ptr, .param .u64 len) { ret; }";

/// CUDA's driver callback thread services `cuLaunchHostFunc` callbacks for the
/// primary context sequentially, and driver module/allocation calls can block
/// while a host callback is parked. Serialize these host-callback-gated tests
/// so default multi-threaded `cargo test` runs do not contend on the driver's
/// callback worker and trip the gate watchdog.
static HOST_CALLBACK_GATE_LOCK: Mutex<()> = Mutex::new(());

/// Holds a host callback until the test releases it explicitly.
/// A rescue deadline fails the test; it cannot silently permit later assertions.
struct Gate {
    /// Explicit release, also sent during unwinding.
    /// This owns no CUDA objects and can wake the driver callback safely.
    release: mpsc::Sender<()>,
    /// Callback acknowledgement distinguishes explicit release from expiry.
    /// Reading it after release also covers a delayed watchdog notification.
    completed: mpsc::Receiver<bool>,
}

impl Gate {
    /// Enqueue the gate only after module, allocator and launch setup finishes.
    /// CUDA setup may synchronize a context and must not run behind this gate.
    fn arm(stream: &cuda_core::Stream) -> Self {
        let (release, wait) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        stream
            .launch_host_function(move || {
                let explicit = wait.recv_timeout(Duration::from_secs(60)).is_ok();
                let _ = done.send(explicit);
            })
            .unwrap();
        Self { release, completed }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        let _ = self.release.send(());
        let completed = self.completed.recv_timeout(Duration::from_secs(60));
        if !std::thread::panicking() {
            assert!(
                matches!(completed, Ok(true)),
                "GPU gate did not acknowledge explicit release: {completed:?}"
            );
        }
    }
}

fn pending_launch_keeps_access(forget: bool, atomic: bool) {
    let _guard = HOST_CALLBACK_GATE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let context = Context::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let other = context.new_stream().unwrap();
    let function = Arc::new(
        context
            .load_module_from_ptx_src(PTX)
            .unwrap()
            .load_function("use_slice")
            .unwrap(),
    );
    let buffer = DeviceBuffer::from_host(&stream, &[1u32; 32]).unwrap();
    let storage = buffer.storage().clone();
    let mut builder = AsyncKernelLaunchBuilder::new(function);
    if atomic {
        let buffer = buffer.wrap_elem::<cuda_device::atomic::DeviceAtomicU32>();
        cuda_host::push_async_read_only_device_slice(&mut builder, &buffer);
        drop(buffer);
    } else {
        let mut buffer = buffer;
        cuda_host::push_async_writable_device_slice(&mut builder, &mut buffer);
        drop(buffer);
    }
    // SAFETY: PTX declares exactly the pointer/length packet above and no
    // memory accesses. The descriptors still model a writable kernel argument,
    // so this test can observe exclusion without deliberately racing GPU memory.
    let launch = unsafe {
        builder.finalize_unchecked(LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        })
    };
    let mut future = launch
        .schedule(&SingleStream::from_stream(stream.clone()))
        .unwrap();
    let gate = Gate::arm(&stream);
    assert!(
        Pin::new(&mut future)
            .poll(&mut TaskContext::from_waker(Waker::noop()))
            .is_pending()
    );
    if forget {
        std::mem::forget(future);
    } else {
        drop(future);
    }
    assert!(
        storage.acquire(&other, false, false).is_err(),
        "early future release lost a writable argument's access lease"
    );
    drop(gate);
    stream.synchronize().unwrap();
    if forget {
        assert!(
            storage.acquire(&other, false, false).is_err(),
            "a forgotten submission conservatively retains its access leases"
        );
    } else {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while storage.acquire(&other, false, false).is_err() {
            assert!(
                std::time::Instant::now() < deadline,
                "completed work failed to release exclusion"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

#[test]
#[ignore = "requires a live CUDA GPU"]
fn dropped_borrowed_launch_retains_buffers_and_accesses() {
    pending_launch_keeps_access(false, false);
}
#[test]
#[ignore = "requires a live CUDA GPU"]
fn forgotten_borrowed_launch_retains_buffers_and_accesses() {
    pending_launch_keeps_access(true, false);
}
#[test]
#[ignore = "requires a live CUDA GPU"]
fn shared_atomic_arguments_exclude_ordinary_reads_after_drop() {
    pending_launch_keeps_access(false, true);
}

/// Checks that two streams can share a read lease on the same device slice.
/// The caller holds the gate lock so another test cannot park a callback here.
fn assert_concurrent_device_box_reads(stream: &Arc<Stream>, buffer: &DeviceBox<[u32]>) {
    let context = stream.context();
    let other = context.new_stream().unwrap();
    let function = Arc::new(
        context
            .load_module_from_ptx_src(PTX)
            .unwrap()
            .load_function("use_slice")
            .unwrap(),
    );
    assert!(!buffer.shared_access_writes());
    let make_launch = || {
        let mut builder = AsyncKernelLaunchBuilder::new(function.clone());
        cuda_host::push_async_read_only_device_slice(&mut builder, buffer);
        // SAFETY: the PTX's pointer/length signature matches the slice descriptor.
        // The no-op kernel never dereferences the slice.
        unsafe { builder.finalize_unchecked(LaunchConfig::for_num_elems(32)) }
    };
    let mut first = make_launch()
        .schedule(&SingleStream::from_stream(stream.clone()))
        .unwrap();
    let gate = Gate::arm(stream);
    assert!(
        Pin::new(&mut first)
            .poll(&mut TaskContext::from_waker(Waker::noop()))
            .is_pending()
    );
    // A read on another stream must succeed while the first read is gated.
    // Treating DeviceBox's ordinary u32 elements as interior-mutable would fail.
    make_launch().sync_on(&other).unwrap();
    drop(gate);
    cuda_async::futures::executor::block_on(first).unwrap();
}

/// Exercises read sharing for a box made from a synchronously allocated buffer.
/// This path also runs on devices without CUDA memory pools.
#[test]
#[ignore = "requires a live CUDA GPU"]
fn device_box_preserves_concurrent_read_permissions() {
    let _guard = HOST_CALLBACK_GATE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let context = Context::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let buffer = DeviceBox::from_buffer(DeviceBuffer::from_host(&stream, &[1u32; 32]).unwrap());
    assert_concurrent_device_box_reads(&stream, &buffer);
}

/// Exercises read sharing after transferring ownership of a stream-ordered allocation.
/// Only this test depends on CUDA memory-pool support.
#[test]
#[ignore = "requires a live CUDA GPU"]
fn raw_device_box_preserves_concurrent_read_permissions() {
    let _guard = HOST_CALLBACK_GATE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let context = Context::new(0).unwrap();
    if !context.supports_memory_pools().unwrap() {
        println!("skipping: device does not support CUDA memory pools");
        return;
    }

    let stream = context.new_stream().unwrap();
    let len = 32;
    let bytes = len * size_of::<u32>();
    let buffer = unsafe {
        let ptr = memory::malloc_async(stream.cu_stream(), bytes).unwrap();
        // SAFETY: the allocation is stream-ordered and the box becomes its only
        // owner. Initialize all u32 elements before handing the box to the test.
        let buffer = DeviceBox::<[u32]>::from_raw_parts(ptr, len, stream.clone());
        memory::memset_d8_async(ptr, 0, bytes, stream.cu_stream()).unwrap();
        buffer
    };
    stream.synchronize().unwrap();
    assert_concurrent_device_box_reads(&stream, &buffer);
}
