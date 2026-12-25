/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic GPU regression tests for stream-ordered retirement safety
//! during CUDA graph capture (#1850).

use core::ffi::{c_int, c_void};
use cuda_core::{
    launch_kernel_on_stream, sys, Context, DeviceBuffer, DriverError, IntoResult, RawDeviceBuffer,
    Stream,
};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const WATCHDOG: Duration = Duration::from_secs(10);

const PTX_NOOP: &str =
    ".version 8.0\n.target sm_52\n.address_size 64\n.visible .entry noop() { ret; }\n";

// Writes `magic` to 256 u32 words at `ptr`, holds for `rounds` x 1 ms via
// `nanosleep.u32` (sm_70+), then reads all 256 words back and stores the
// mismatch count in `*out_corrupted`.
const PTX_CANARY: &str = r#"
.version 8.0
.target sm_70
.address_size 64
.visible .entry canary_hold_verify(
    .param .u64 ptr,
    .param .u32 magic,
    .param .u64 rounds,
    .param .u64 out_corrupted
)
{
    .reg .u64 %rd<6>;
    .reg .u32 %r<6>;
    .reg .pred %p<4>;
    ld.param.u64 %rd1, [ptr];
    ld.param.u32 %r1, [magic];
    ld.param.u64 %rd2, [rounds];
    ld.param.u64 %rd3, [out_corrupted];

    mov.u32 %r2, 0;
WRITE_LOOP:
    setp.ge.u32 %p1, %r2, 256;
    @%p1 bra HOLD_INIT;
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    st.global.cg.u32 [%rd5], %r1;
    add.u32 %r2, %r2, 1;
    bra WRITE_LOOP;

HOLD_INIT:
    mov.u64 %rd4, 0;
HOLD_LOOP:
    setp.ge.u64 %p2, %rd4, %rd2;
    @%p2 bra READ_INIT;
    nanosleep.u32 1000000;
    add.u64 %rd4, %rd4, 1;
    bra HOLD_LOOP;

READ_INIT:
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
READ_LOOP:
    setp.ge.u32 %p1, %r2, 256;
    @%p1 bra DONE;
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.cg.u32 %r4, [%rd5];
    setp.ne.u32 %p3, %r4, %r1;
    @%p3 add.u32 %r3, %r3, 1;
    add.u32 %r2, %r2, 1;
    bra READ_LOOP;

DONE:
    st.global.u32 [%rd3], %r3;
    ret;
}
"#;

// Serialize GPU tests in this binary so GLOBAL capture does not interfere with
// another test thread in the same process.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_test() -> MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn has_gpu() -> bool {
    Context::device_count().map(|n| n > 0).unwrap_or(false)
}

/// Deterministic handshake gate that parks the background retirement worker
/// without sleep-based synchronization.
struct WorkerGate {
    entered: Option<mpsc::Sender<()>>,
    release: mpsc::Receiver<()>,
}

impl Drop for WorkerGate {
    fn drop(&mut self) {
        if let Some(tx) = self.entered.take() {
            let _ = tx.send(());
        }
        let _ = self.release.recv_timeout(WATCHDOG);
    }
}

fn park_retirement_worker(idle: &Stream) -> mpsc::Sender<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    cuda_core::completion::retain_until_complete(
        WorkerGate {
            entered: Some(entered_tx),
            release: release_rx,
        },
        idle,
    )
    .expect("retain worker gate");
    idle.synchronize().expect("sync idle stream");
    entered_rx
        .recv_timeout(WATCHDOG)
        .expect("watchdog: retirement worker did not enter gate");
    release_tx
}

fn query_capture_status(stream: &Stream) -> Result<sys::CUstreamCaptureStatus, DriverError> {
    let mut status = MaybeUninit::uninit();
    unsafe { sys::cuStreamIsCapturing(stream.cu_stream(), status.as_mut_ptr()) }.result()?;
    Ok(unsafe { status.assume_init() })
}

fn count_graph_nodes(graph: sys::CUgraph) -> usize {
    let mut count = 0usize;
    unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }
        .result()
        .expect("cuGraphGetNodes");
    count
}

fn wait_until_stream_refs_drop(stream: &Arc<Stream>, expected_below: usize) {
    let deadline = Instant::now() + WATCHDOG;
    while Arc::strong_count(stream) >= expected_below {
        assert!(
            Instant::now() < deadline,
            "watchdog: stream refcount stayed at {} (expected < {expected_below})",
            Arc::strong_count(stream)
        );
        std::thread::yield_now();
    }
}

fn wait_until_ctx_refs_settle(ctx: &Arc<Context>, expected: usize) {
    let deadline = Instant::now() + WATCHDOG;
    while Arc::strong_count(ctx) != expected {
        assert!(
            Instant::now() < deadline,
            "watchdog: context refcount stayed at {} (expected {expected})",
            Arc::strong_count(ctx)
        );
        std::thread::yield_now();
    }
}

struct CaptureCleanup<'a> {
    stream: &'a Stream,
    active: bool,
}

impl<'a> CaptureCleanup<'a> {
    fn begin(stream: &'a Stream, mode: sys::CUstreamCaptureMode) -> Result<Self, DriverError> {
        unsafe { stream.begin_capture(mode) }?;
        Ok(Self {
            stream,
            active: true,
        })
    }

    fn end(mut self) -> Result<sys::CUgraph, DriverError> {
        self.active = false;
        unsafe { self.stream.end_capture() }
    }
}

impl Drop for CaptureCleanup<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(graph) = unsafe { self.stream.end_capture() } {
                if !graph.is_null() {
                    let _ = unsafe { sys::cuGraphDestroy(graph) };
                }
            }
        }
    }
}

fn run_same_stream_capture_test(mode: sys::CUstreamCaptureMode) {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let idle = ctx.new_stream().expect("idle");
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = module.load_function("noop").expect("noop");

    let victim = unsafe { DeviceBuffer::<u32>::uninitialized_async(&cap_stream, 1024) }
        .expect("uninitialized_async");
    cap_stream.synchronize().expect("sync before capture");
    let refs_before = Arc::strong_count(&cap_stream);

    let release_gate = park_retirement_worker(&idle);
    drop(victim);
    assert_eq!(Arc::strong_count(&cap_stream), refs_before);

    ctx.bind_to_thread().expect("bind");
    let capture = CaptureCleanup::begin(&cap_stream, mode).expect("begin_capture");
    unsafe { launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) }
        .expect("launch noop in capture");

    release_gate.send(()).expect("release worker");
    wait_until_stream_refs_drop(&cap_stream, refs_before);

    assert_eq!(
        query_capture_status(&cap_stream).expect("capture status"),
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE,
        "deferred free must not invalidate active capture"
    );
    let graph = capture.end().expect("end_capture must succeed");
    assert_eq!(
        count_graph_nodes(graph),
        1,
        "deferred free must not inject a MEM_FREE node into the graph"
    );
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");
    assert_eq!(
        ctx.check_err(),
        Ok(()),
        "deferred free during capture must not poison context error state"
    );
}

#[test]
fn same_stream_deferred_free_during_global_capture_succeeds() {
    run_same_stream_capture_test(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL);
}

#[test]
fn same_stream_deferred_free_during_thread_local_capture_succeeds() {
    run_same_stream_capture_test(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}

#[test]
fn same_stream_deferred_free_during_relaxed_capture_succeeds() {
    run_same_stream_capture_test(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED);
}

#[test]
fn unrelated_stream_deferred_free_during_global_capture_does_not_invalidate() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let other_stream = ctx.new_stream().expect("other_stream");
    let idle = ctx.new_stream().expect("idle");
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = module.load_function("noop").expect("noop");

    let victim = unsafe { DeviceBuffer::<u32>::uninitialized_async(&other_stream, 1024) }
        .expect("uninitialized_async");
    other_stream.synchronize().expect("sync other");
    let refs_before = Arc::strong_count(&other_stream);

    let release_gate = park_retirement_worker(&idle);
    drop(victim);

    ctx.bind_to_thread().expect("bind");
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL)
    }
    .expect("begin_capture");
    unsafe { launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) }
        .expect("launch noop");

    release_gate.send(()).expect("release worker");
    wait_until_stream_refs_drop(&other_stream, refs_before);

    assert_eq!(
        query_capture_status(&cap_stream).expect("capture status"),
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    let graph = unsafe { cap_stream.end_capture() }.expect("end_capture must succeed");
    assert_eq!(count_graph_nodes(graph), 1);
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn synchronous_buffer_deferred_free_during_global_capture_does_not_invalidate() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let idle = ctx.new_stream().expect("idle");
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = module.load_function("noop").expect("noop");

    let baseline_ctx_refs = Arc::strong_count(&ctx);
    let victim = DeviceBuffer::<u32>::zeroed(&idle, 256).expect("zeroed");
    assert_eq!(Arc::strong_count(&ctx), baseline_ctx_refs + 1);

    let release_gate = park_retirement_worker(&idle);
    drop(victim);

    ctx.bind_to_thread().expect("bind");
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL)
    }
    .expect("begin_capture");
    unsafe { launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) }
        .expect("launch noop");

    release_gate.send(()).expect("release worker");
    wait_until_ctx_refs_settle(&ctx, baseline_ctx_refs);

    assert_eq!(
        query_capture_status(&cap_stream).expect("capture status"),
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    let graph = unsafe { cap_stream.end_capture() }.expect("end_capture must succeed");
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn external_raw_capture_and_borrowed_stream_concurrent_drops_do_not_crash() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let owner_stream = ctx.new_stream().expect("owner_stream");
    let borrowed_stream = unsafe { Stream::borrow_raw(owner_stream.cu_stream().cast(), &ctx) };
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = module.load_function("noop").expect("noop");

    for mode in [
        sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL,
        sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED,
    ] {
        let mut bufs = Vec::with_capacity(1000);
        for _ in 0..1000 {
            bufs.push(
                unsafe { DeviceBuffer::<u32>::uninitialized_async(&borrowed_stream, 256) }
                    .expect("prealloc"),
            );
        }
        owner_stream.synchronize().expect("sync prealloc");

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

        // Drive capture via raw CUDA driver API (bypassing Stream::begin_capture),
        // simulating external framework / FFI capture on the underlying CUstream.
        ctx.bind_to_thread().expect("bind");
        let raw_stream = owner_stream.cu_stream();
        start.wait();
        for _ in 0..250 {
            unsafe { sys::cuStreamBeginCapture_v2(raw_stream, mode) }
                .result()
                .expect("raw begin_capture");
            unsafe {
                launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &owner_stream, &mut [])
            }
            .expect("launch noop");
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            unsafe { sys::cuStreamEndCapture(raw_stream, &mut graph) }
                .result()
                .expect("raw end_capture");
            assert_eq!(count_graph_nodes(graph), 1);
            unsafe { sys::cuGraphDestroy(graph) }
                .result()
                .expect("cuGraphDestroy");
        }
        done.store(true, Ordering::Relaxed);
        dropper.join().expect("dropper join");
        assert_eq!(ctx.check_err(), Ok(()));
    }
    drop(borrowed_stream);
    owner_stream.synchronize().expect("sync owner_stream");
}

#[test]
fn abandoned_capture_does_not_block_or_leak_pre_capture_allocations() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let abandoned_stream = ctx.new_stream().expect("abandoned");
    let healthy_stream = ctx.new_stream().expect("healthy");
    let idle = ctx.new_stream().expect("idle");

    let pre_cap_buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&abandoned_stream, 512) }
        .expect("pre_cap_buf");
    let healthy_buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&healthy_stream, 512) }
        .expect("healthy_buf");
    abandoned_stream.synchronize().expect("sync abandoned");
    healthy_stream.synchronize().expect("sync healthy");

    let abandoned_refs = Arc::strong_count(&abandoned_stream);
    let healthy_refs = Arc::strong_count(&healthy_stream);

    let release_gate = park_retirement_worker(&idle);
    drop(pre_cap_buf);
    drop(healthy_buf);

    ctx.bind_to_thread().expect("bind");
    unsafe {
        abandoned_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
    }
    .expect("begin abandoned capture");

    // Never end capture before verifying both allocations retire cleanly.
    release_gate.send(()).expect("release worker");
    wait_until_stream_refs_drop(&abandoned_stream, abandoned_refs);
    wait_until_stream_refs_drop(&healthy_stream, healthy_refs);
    assert_eq!(ctx.check_err(), Ok(()));

    // Cleanly terminate capture at test end so process teardown stays tidy.
    let g = unsafe { abandoned_stream.end_capture() }.expect("cleanup end_capture");
    unsafe { sys::cuGraphDestroy(g) }
        .result()
        .expect("cuGraphDestroy");
}

#[test]
fn uninitialized_async_rejects_active_and_invalidated_capture() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let expected = DriverError(sys::cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);

    // Active capture must be rejected without creating a graph MEM_ALLOC node.
    ctx.bind_to_thread().expect("bind");
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
    }
    .expect("begin_capture");
    let active_res = unsafe { DeviceBuffer::<u32>::uninitialized_async(&cap_stream, 256) };
    assert_eq!(
        active_res.err(),
        Some(expected),
        "uninitialized_async must reject active stream capture"
    );
    let graph = unsafe { cap_stream.end_capture() }.expect("end_capture");
    assert_eq!(
        count_graph_nodes(graph),
        0,
        "rejected allocation must not add any graph node"
    );
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");

    // Invalidated capture must also be rejected cleanly.
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL)
    }
    .expect("begin_capture global");
    let _ = cap_stream.synchronize(); // invalidates capture
    assert_eq!(
        query_capture_status(&cap_stream).expect("status"),
        sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_INVALIDATED
    );
    let inv_res = unsafe { DeviceBuffer::<u32>::uninitialized_async(&cap_stream, 256) };
    assert_eq!(
        inv_res.err(),
        Some(expected),
        "uninitialized_async must reject invalidated stream capture"
    );
    assert!(unsafe { cap_stream.end_capture() }.is_err());
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn borrowed_context_retire_resources_teardown_leaves_source_usable() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    // Fake borrowed context must not touch the CUDA driver on drop.
    let fake_ctx = unsafe { Context::borrow_raw(0x2000 as *mut c_void, 0, 0) };
    let fake_raw = unsafe { RawDeviceBuffer::borrowed_from_raw_parts(0x1000, 128, fake_ctx) };
    drop(fake_raw);

    // Real borrowed context allocating and retiring stream-ordered buffers must
    // destroy its own private retirement stream/events without hurting source.
    let source = Context::new(0).expect("source");
    let source_stream = source.new_stream().expect("source_stream");
    {
        let borrowed = unsafe {
            Context::borrow_raw(
                source.cu_ctx().cast(),
                source.cu_device() as c_int,
                source.ordinal(),
            )
        };
        let b_stream = borrowed.new_stream().expect("b_stream");
        let base_refs = Arc::strong_count(&b_stream);
        let buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&b_stream, 256) }
            .expect("borrowed alloc");
        drop(buf);
        wait_until_stream_refs_drop(&b_stream, base_refs + 1);
        b_stream.synchronize().expect("sync b_stream");
        assert_eq!(borrowed.check_err(), Ok(()));
    }

    let check = unsafe { DeviceBuffer::<u32>::uninitialized_async(&source_stream, 64) }
        .expect("source still usable after borrowed teardown");
    drop(check);
    source_stream.synchronize().expect("sync source_stream");
    assert_eq!(source.check_err(), Ok(()));
}

#[test]
fn in_flight_unsynced_allocation_dropped_during_global_capture_preserves_gpu_memory_integrity() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    if ctx.compute_capability().expect("cc") < (7, 0) {
        return;
    }

    let alloc_stream = ctx.new_stream().expect("alloc_stream");
    let use_stream = ctx.new_stream().expect("use_stream");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let poison_stream = ctx.new_stream().expect("poison_stream");
    let idle = ctx.new_stream().expect("idle");

    let canary_mod = ctx
        .load_module_from_ptx_src(PTX_CANARY)
        .expect("canary_mod");
    let canary_fn = canary_mod
        .load_function("canary_hold_verify")
        .expect("canary_fn");
    let noop_mod = ctx.load_module_from_ptx_src(PTX_NOOP).expect("noop_mod");
    let noop_fn = noop_mod.load_function("noop").expect("noop_fn");

    let out_buf = DeviceBuffer::<u32>::zeroed(&use_stream, 1).expect("out_buf");
    let buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&alloc_stream, 256) }
        .expect("uninitialized_async");
    use_stream.join(&alloc_stream).expect("join alloc");

    // Acquire a safe AllocationLease around the 25 ms canary kernel on use_stream.
    let lease = buf
        .storage()
        .acquire(&use_stream, true, false)
        .expect("acquire lease");
    let mut ptr = buf.cu_deviceptr();
    let mut magic: u32 = 0xA5A5_1337;
    let mut rounds: u64 = 25;
    let mut out_ptr = out_buf.cu_deviceptr();
    let mut params: [*mut c_void; 4] = [
        (&mut ptr as *mut u64).cast(),
        (&mut magic as *mut u32).cast(),
        (&mut rounds as *mut u64).cast(),
        (&mut out_ptr as *mut u64).cast(),
    ];
    unsafe {
        launch_kernel_on_stream(
            &canary_fn,
            (1, 1, 1),
            (1, 1, 1),
            0,
            &use_stream,
            &mut params,
        )
    }
    .expect("launch canary");
    lease
        .retain_until_complete(&use_stream)
        .expect("retain lease");

    let refs_before = Arc::strong_count(&alloc_stream);
    let release_gate = park_retirement_worker(&idle);
    // Drop user handle while canary is still holding GPU memory!
    drop(buf);

    // Begin GLOBAL capture on cap_stream while retirement runs in background.
    ctx.bind_to_thread().expect("bind");
    let capture = CaptureCleanup::begin(
        &cap_stream,
        sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL,
    )
    .expect("begin_capture global");
    unsafe { launch_kernel_on_stream(&noop_fn, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) }
        .expect("launch noop");

    release_gate.send(()).expect("release worker");
    wait_until_stream_refs_drop(&alloc_stream, refs_before);

    let graph = capture.end().expect("end_capture must succeed");
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");

    // Reuse pool memory aggressively and poison it after retirement.
    let reuse = unsafe { DeviceBuffer::<u32>::uninitialized_async(&poison_stream, 256) }
        .expect("reuse alloc");
    unsafe {
        sys::cuMemsetD32Async(
            reuse.cu_deviceptr(),
            0xDEAD_BEEF,
            256,
            poison_stream.cu_stream(),
        )
    }
    .result()
    .expect("poison memset");
    poison_stream.synchronize().expect("sync poison");
    drop(reuse);

    let corrupted = out_buf.to_host_vec(&use_stream).expect("read out_buf");
    assert_eq!(
        corrupted[0], 0,
        "canary kernel observed corrupted GPU words"
    );
    assert_eq!(ctx.check_err(), Ok(()));
}

/// Negative control proving `PTX_CANARY` genuinely catches unordered GPU UAF
/// (256/256 corrupted words) when cross-stream ordering is omitted.
/// Ignored by default because it intentionally triggers driver-level UB.
#[test]
#[ignore = "intentional negative control demonstrating UAF without ordering"]
fn negative_control_unordered_cross_stream_free_corrupts_canary() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    if ctx.compute_capability().expect("cc") < (7, 0) {
        return;
    }
    let alloc_stream = ctx.new_stream().expect("alloc_stream");
    let use_stream = ctx.new_stream().expect("use_stream");
    let poison_stream = ctx.new_stream().expect("poison_stream");
    let canary_mod = ctx
        .load_module_from_ptx_src(PTX_CANARY)
        .expect("canary_mod");
    let canary_fn = canary_mod
        .load_function("canary_hold_verify")
        .expect("canary_fn");
    let out_buf = DeviceBuffer::<u32>::zeroed(&use_stream, 1).expect("out_buf");

    ctx.bind_to_thread().expect("bind");
    let ptr =
        unsafe { cuda_core::memory::malloc_async(alloc_stream.cu_stream(), 1024) }.expect("malloc");
    let alloc_ev = alloc_stream.record_event(None).expect("alloc_ev");
    use_stream.wait_event(&alloc_ev).expect("wait alloc_ev");

    let mut p = ptr;
    let mut magic: u32 = 0xA5A5_1337;
    let mut rounds: u64 = 40;
    let mut out_ptr = out_buf.cu_deviceptr();
    let mut params: [*mut c_void; 4] = [
        (&mut p as *mut u64).cast(),
        (&mut magic as *mut u32).cast(),
        (&mut rounds as *mut u64).cast(),
        (&mut out_ptr as *mut u64).cast(),
    ];
    unsafe {
        launch_kernel_on_stream(
            &canary_fn,
            (1, 1, 1),
            (1, 1, 1),
            0,
            &use_stream,
            &mut params,
        )
    }
    .expect("launch canary");

    // Deliberately omit waiting on use_stream! Keep ptr2 mapped while poisoning
    // so the canary kernel reads poisoned words instead of faulting the context.
    poison_stream.wait_event(&alloc_ev).expect("wait alloc_ev");
    unsafe { cuda_core::memory::free_async(ptr, poison_stream.cu_stream()) }.expect("free");
    let ptr2 = unsafe { cuda_core::memory::malloc_async(poison_stream.cu_stream(), 1024) }
        .expect("realloc");
    assert_eq!(ptr2, ptr, "pool did not reuse freed address");
    unsafe { sys::cuMemsetD32Async(ptr2, 0xDEAD_BEEF, 256, poison_stream.cu_stream()) }
        .result()
        .expect("poison");
    poison_stream.synchronize().expect("sync poison");

    let corrupted = out_buf.to_host_vec(&use_stream).expect("read out_buf");
    unsafe { cuda_core::memory::free_async(ptr2, poison_stream.cu_stream()) }.expect("free2");
    poison_stream.synchronize().expect("sync free2");
    assert!(
        corrupted[0] > 0,
        "negative control must observe GPU memory corruption"
    );
}

#[test]
fn multi_stream_concurrent_reads_retire_cleanly() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let alloc_stream = ctx.new_stream().expect("alloc_stream");
    let stream_b = ctx.new_stream().expect("stream_b");
    let stream_c = ctx.new_stream().expect("stream_c");

    let mut src = unsafe { DeviceBuffer::<u32>::uninitialized_async(&alloc_stream, 1024) }
        .expect("src alloc");
    src.zero_async(&alloc_stream).expect("zero src");
    let mut dst_b =
        unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream_b, 1024) }.expect("dst_b alloc");
    let mut dst_c =
        unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream_c, 1024) }.expect("dst_c alloc");

    stream_b.join(&alloc_stream).expect("b join alloc");
    stream_c.join(&alloc_stream).expect("c join alloc");

    dst_b
        .copy_from_device_async(&src, &stream_b)
        .expect("copy b");
    dst_c
        .copy_from_device_async(&src, &stream_c)
        .expect("copy c");

    let refs_before = Arc::strong_count(&alloc_stream);
    drop(src);
    wait_until_stream_refs_drop(&alloc_stream, refs_before);
    assert_eq!(dst_b.to_host_vec(&stream_b).expect("read b"), vec![0; 1024]);
    assert_eq!(dst_c.to_host_vec(&stream_c).expect("read c"), vec![0; 1024]);
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn event_pool_bounded_reuse_under_concurrent_alloc_drop() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let baseline_ctx_refs = Arc::strong_count(&ctx);
    let barrier = Arc::new(Barrier::new(4));

    let mut handles = Vec::new();
    for _ in 0..4 {
        let ctx_t = ctx.clone();
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let s = ctx_t.new_stream().expect("stream");
            b.wait();
            for _ in 0..256 {
                let mut buf =
                    unsafe { DeviceBuffer::<u32>::uninitialized_async(&s, 256) }.expect("alloc");
                buf.zero_async(&s).expect("zero");
                drop(buf);
            }
            s.synchronize().expect("sync stream");
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    wait_until_ctx_refs_settle(&ctx, baseline_ctx_refs);
    assert_eq!(ctx.check_err(), Ok(()));
}

#[test]
fn sticky_context_error_does_not_leak_unrelated_healthy_allocations() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, 256) }.expect("alloc");
    stream.synchronize().expect("sync");
    let refs_before = Arc::strong_count(&stream);

    // Simulate a pre-existing sticky error on the context that the user has not
    // yet observed via `ctx.check_err()`.
    let sticky = DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
    ctx.record_err(Err::<(), _>(sticky));

    drop(buf);
    wait_until_stream_refs_drop(&stream, refs_before);

    // Background retirement must neither leak the healthy allocation nor steal
    // the user's unobserved sticky error.
    assert_eq!(
        ctx.check_err(),
        Err(sticky),
        "retirement worker must preserve unobserved sticky context errors"
    );
}

#[test]
fn from_raw_parts_async_during_capture_records_error_and_quarantines() {
    let _guard = lock_test();
    if !has_gpu() {
        return;
    }

    let ctx = Context::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let idle = ctx.new_stream().expect("idle");
    let noop_mod = ctx.load_module_from_ptx_src(PTX_NOOP).expect("noop mod");
    let noop_fn = noop_mod.load_function("noop").expect("noop fn");

    // Allocate a valid device pointer *before* capture, then detach it so we
    // can safely free it manually after testing `from_raw_parts_async` failure
    // semantics without leaking real VRAM.
    let buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, 64) }.expect("alloc");
    let (raw_ptr, _len, _ctx) = buf.into_raw_parts();
    stream.synchronize().expect("sync");

    // Pre-allocate a sentinel buffer on `idle` before capture so dropping it
    // flushes the retirement worker without calling `ctx.bind_to_thread()`
    // (which would consume `ctx.error_state`).
    let sentinel = unsafe { DeviceBuffer::<u32>::uninitialized_async(&idle, 4) }.expect("sentinel");
    idle.synchronize().expect("sync idle");
    let idle_refs = Arc::strong_count(&idle);

    let release_gate = park_retirement_worker(&idle);
    ctx.bind_to_thread().expect("bind");
    let capture = CaptureCleanup::begin(
        &stream,
        sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )
    .expect("begin capture");
    unsafe { launch_kernel_on_stream(&noop_fn, (1, 1, 1), (1, 1, 1), 0, &stream, &mut []) }
        .expect("launch noop");

    // Calling the non-fallible `from_raw_parts_async` on a capturing stream
    // must record `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` on `ctx` and
    // quarantine on drop instead of issuing an unordered or capture-violating free.
    let adopted =
        unsafe { cuda_core::RawDeviceBuffer::from_raw_parts_async(raw_ptr, 256, stream.clone()) };
    drop(adopted);
    drop(sentinel);
    release_gate.send(()).expect("release worker");
    wait_until_stream_refs_drop(&idle, idle_refs);

    // Capture must still end cleanly with only our 1 noop kernel node (zero
    // injected free node, zero crash).
    let graph = capture.end().expect("end_capture must succeed");
    assert_eq!(count_graph_nodes(graph), 1);
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("cuGraphDestroy");

    // Error must be loudly propagated via `ctx.check_err()`, not hidden.
    assert_eq!(
        ctx.check_err(),
        Err(DriverError(
            sys::cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        )),
        "from_raw_parts_async during capture must surface CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED"
    );

    // Because `adopted` was quarantined without freeing `raw_ptr`, we can still
    // cleanly free `raw_ptr` on `stream` now that capture has ended!
    ctx.bind_to_thread().expect("rebind");
    unsafe { cuda_core::memory::free_async(raw_ptr, stream.cu_stream()) }
        .expect("raw_ptr must not have been freed during capture");
    stream.synchronize().expect("sync free");
    assert_eq!(ctx.check_err(), Ok(()));
}
