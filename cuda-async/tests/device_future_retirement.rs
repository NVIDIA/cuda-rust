/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic GPU regression tests verifying `DeviceFuture` completion
//! ordering and `CudaGraph` capture/replay with private stream-ordered
//! retirement (#1850).

use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_box::DeviceBox;
use cuda_async::device_future::DeviceFuture;
use cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cuda_async::error::DeviceError;
use cuda_core::{launch_kernel_on_stream, sys, Context, DeviceBuffer, IntoResult, Stream};
use futures::executor::block_on;
use std::future::{Future, IntoFuture};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const WATCHDOG: Duration = Duration::from_secs(10);

const PTX_NOOP: &str =
    ".version 8.0\n.target sm_52\n.address_size 64\n.visible .entry noop() { ret; }\n";

const PTX_DELAY_FILL: &str = r#"
.version 8.0
.target sm_70
.address_size 64
.visible .entry delay_fill(
    .param .u64 dst,
    .param .u32 val,
    .param .u64 rounds
)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<2>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [dst];
    ld.param.u32 %r1, [val];
    ld.param.u64 %rd2, [rounds];
    mov.u64 %rd3, 0;
LOOP:
    setp.ge.u64 %p1, %rd3, %rd2;
    @%p1 bra DONE;
    nanosleep.u32 1000000;
    add.u64 %rd3, %rd3, 1;
    bra LOOP;
DONE:
    st.global.u32 [%rd1], %r1;
    ret;
}
"#;

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_test() -> MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn has_gpu() -> bool {
    Context::device_count().map(|n| n > 0).unwrap_or(false)
}

fn wait_stream_refs(stream: &Arc<Stream>, expected: usize) {
    let deadline = Instant::now() + WATCHDOG;
    while Arc::strong_count(stream) > expected {
        assert!(
            Instant::now() < deadline,
            "watchdog: stream refcount stayed at {} (expected <= {expected})",
            Arc::strong_count(stream)
        );
        std::thread::yield_now();
    }
}

struct AllocDelayFill {
    func: Arc<cuda_core::Function>,
    val: u32,
    rounds: u64,
}

impl IntoFuture for AllocDelayFill {
    type Output = Result<DeviceBox<[u32]>, DeviceError>;
    type IntoFuture = DeviceFuture<DeviceBox<[u32]>, Self>;
    fn into_future(self) -> Self::IntoFuture {
        unimplemented!()
    }
}

impl DeviceOp for AllocDelayFill {
    type Output = DeviceBox<[u32]>;
    unsafe fn execute(self, ctx: &ExecutionContext) -> Result<DeviceBox<[u32]>, DeviceError> {
        let len = 256usize;
        let bytes = len * std::mem::size_of::<u32>();
        let dptr = ctx.alloc_async(bytes)?;
        let dbox = DeviceBox::<[u32]>::from_raw_parts(dptr, len, ctx.get_cuda_stream().clone());
        ctx.retain_buffer(dbox.storage().clone(), true)?;
        let mut p = dptr;
        let mut v = self.val;
        let mut r = self.rounds;
        let mut params: [*mut std::ffi::c_void; 3] = [
            (&mut p as *mut u64).cast(),
            (&mut v as *mut u32).cast(),
            (&mut r as *mut u64).cast(),
        ];
        launch_kernel_on_stream(
            &self.func,
            (1, 1, 1),
            (1, 1, 1),
            0,
            ctx.get_cuda_stream(),
            &mut params,
        )?;
        Ok(dbox)
    }
}

struct LaunchNoop(Arc<cuda_core::Function>);

impl IntoFuture for LaunchNoop {
    type Output = Result<(), DeviceError>;
    type IntoFuture = DeviceFuture<(), Self>;
    fn into_future(self) -> Self::IntoFuture {
        unimplemented!()
    }
}

impl DeviceOp for LaunchNoop {
    type Output = ();
    unsafe fn execute(self, ctx: &ExecutionContext) -> Result<(), DeviceError> {
        unsafe {
            launch_kernel_on_stream(
                &self.0,
                (1, 1, 1),
                (1, 1, 1),
                0,
                ctx.get_cuda_stream(),
                &mut [],
            )
        }?;
        Ok(())
    }
}

/// Runs a long (>20 us) GPU kernel through `DeviceFuture` so it takes the
/// reactor / host-function completion path (not the inline `cuStreamQuery`
/// spin), then immediately drops the returned `DeviceBox` so it retires on the
/// private retirement stream. Under `compute-sanitizer --tool memcheck`, this
/// verifies a driver-visible cross-stream ordering edge exists after completion.
#[test]
fn device_future_long_completion_and_drop_is_ordered_for_private_retirement() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    if ctx.compute_capability().expect("cc") < (7, 0) {
        return;
    }
    let stream = ctx.new_stream().expect("stream");
    let verify_stream = ctx.new_stream().expect("verify_stream");
    let module = ctx
        .load_module_from_ptx_src(PTX_DELAY_FILL)
        .expect("module");
    let func = Arc::new(module.load_function("delay_fill").expect("delay_fill"));
    let base_refs = Arc::strong_count(&stream);

    for i in 0..4u32 {
        let fut = DeviceFuture::scheduled(
            AllocDelayFill {
                func: func.clone(),
                val: 0xCAFE_0000 + i,
                rounds: 5, // 5 ms >> 20 us inline spin budget -> hits reactor/host-func path
            },
            ExecutionContext::new(stream.clone()),
        );
        let dbox = block_on(fut).expect("future must complete");
        // Verify data on a different stream without extra sync, then drop immediately.
        let buf = dbox.into_buffer();
        let host = buf
            .to_host_vec(&verify_stream)
            .expect("read on other stream");
        assert_eq!(host[0], 0xCAFE_0000 + i);
        drop(buf);
        wait_stream_refs(&stream, base_refs);
    }

    // Also test dropping the returned DeviceBox immediately WITHOUT calling
    // to_host_vec / stream.synchronize, while a second pipelined op keeps
    // `stream` busy (so `stream.query()` would be false!).
    let fut = DeviceFuture::scheduled(
        AllocDelayFill {
            func: func.clone(),
            val: 0xBEEF_1234,
            rounds: 5,
        },
        ExecutionContext::new(stream.clone()),
    );
    let dbox = block_on(fut).expect("future must complete");
    let keep_busy = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, 4) }.expect("busy");
    let mut p = keep_busy.cu_deviceptr();
    let mut v = 1u32;
    let mut r = 10u64;
    let mut params: [*mut std::ffi::c_void; 3] = [
        (&mut p as *mut u64).cast(),
        (&mut v as *mut u32).cast(),
        (&mut r as *mut u64).cast(),
    ];
    unsafe { launch_kernel_on_stream(&func, (1, 1, 1), (1, 1, 1), 0, &stream, &mut params) }
        .expect("pipelined work");
    // Drop `dbox` while `stream` is still busy with `keep_busy`!
    drop(dbox);
    stream.synchronize().expect("sync stream");
    drop(keep_busy);
    wait_stream_refs(&stream, base_refs);
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn device_future_completion_during_concurrent_global_capture_succeeds() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    if ctx.compute_capability().expect("cc") < (7, 0) {
        return;
    }
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let work_stream = ctx.new_stream().expect("work_stream");
    let noop_mod = ctx.load_module_from_ptx_src(PTX_NOOP).expect("noop mod");
    let noop = noop_mod.load_function("noop").expect("noop");
    let delay_mod = ctx
        .load_module_from_ptx_src(PTX_DELAY_FILL)
        .expect("delay mod");
    let delay = Arc::new(delay_mod.load_function("delay_fill").expect("delay_fill"));

    // Start the 15 ms DeviceFuture BEFORE entering GLOBAL capture on cap_stream,
    // then hold GLOBAL capture across its completion and drop.
    let (fut_launched_tx, fut_launched_rx) = std::sync::mpsc::channel();
    let (cap_entered_tx, cap_entered_rx) = std::sync::mpsc::channel();
    let (fut_done_tx, fut_done_rx) = std::sync::mpsc::channel();

    let work_s = work_stream.clone();
    let worker = std::thread::spawn(move || {
        let fut = DeviceFuture::scheduled(
            AllocDelayFill {
                func: delay,
                val: 0x1234_5678,
                rounds: 15,
            },
            ExecutionContext::new(work_s.clone()),
        );
        // Pin and poll once to submit work & arm reactor/completion event.
        let mut fut = Box::pin(fut);
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(matches!(
            fut.as_mut().poll(&mut cx),
            std::task::Poll::Pending
        ));
        fut_launched_tx.send(()).unwrap();

        // Wait until main thread is inside GLOBAL capture before completing!
        cap_entered_rx
            .recv_timeout(WATCHDOG)
            .expect("watchdog: capture did not start");
        let dbox = block_on(fut).expect("DeviceFuture must complete during GLOBAL capture");
        drop(dbox);
        fut_done_tx.send(()).unwrap();
    });

    fut_launched_rx
        .recv_timeout(WATCHDOG)
        .expect("watchdog: future did not launch");

    ctx.bind_to_thread().expect("bind");
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL)
    }
    .expect("begin GLOBAL capture");
    struct EndCap<'a>(&'a Stream, bool);
    impl Drop for EndCap<'_> {
        fn drop(&mut self) {
            if self.1 {
                if let Ok(g) = unsafe { self.0.end_capture() } {
                    if !g.is_null() {
                        let _ = unsafe { sys::cuGraphDestroy(g) };
                    }
                }
            }
        }
    }
    let mut cap_guard = EndCap(&cap_stream, true);
    unsafe { launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) }
        .expect("launch noop");
    cap_entered_tx.send(()).unwrap();

    fut_done_rx
        .recv_timeout(WATCHDOG)
        .expect("watchdog: future did not complete during GLOBAL capture");

    let mut status = MaybeUninit::uninit();
    unsafe { sys::cuStreamIsCapturing(cap_stream.cu_stream(), status.as_mut_ptr()) }
        .result()
        .expect("is_capturing");
    assert_eq!(
        unsafe { status.assume_init() },
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    cap_guard.1 = false;
    let graph = unsafe { cap_stream.end_capture() }.expect("end_capture must succeed");
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");

    worker.join().expect("worker join");
    work_stream.synchronize().expect("sync work");
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn cuda_graph_capture_and_replay_with_concurrent_async_drops() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let replay_stream = ctx.new_stream().expect("replay_stream");
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = Arc::new(module.load_function("noop").expect("noop"));

    let mut bufs = Vec::with_capacity(1000);
    for _ in 0..1000 {
        bufs.push(
            unsafe { DeviceBuffer::<u32>::uninitialized_async(&cap_stream, 256) }
                .expect("prealloc"),
        );
    }
    cap_stream.synchronize().expect("sync prealloc");

    let start = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let start_b = start.clone();
    let done_b = done.clone();
    let dropper = std::thread::spawn(move || {
        start_b.wait();
        for buf in bufs {
            drop(buf);
            if done_b.load(Ordering::Relaxed) {
                continue;
            }
            std::thread::yield_now();
        }
    });

    start.wait();
    for _ in 0..200 {
        let graph = CudaGraph::capture(cap_stream.clone(), LaunchNoop(noop.clone()))
            .expect("CudaGraph::capture must succeed under concurrent drops");
        graph
            .launch()
            .sync_on(&replay_stream)
            .expect("replay must succeed");
    }
    done.store(true, Ordering::Relaxed);
    dropper.join().expect("dropper join");
    assert_eq!(ctx.check_err(), Ok(()));
}
