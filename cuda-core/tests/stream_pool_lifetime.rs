/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic zero-`sleep` regression tests for primary-context `StreamPool`
//! lifetime, sibling `Context` drops, external primary-context retention,
//! concurrency races, and borrowed-context isolation (`#1944`).

use cuda_core::{launch_kernel_on_stream, sys, Context, DeviceBuffer, IntoResult};
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs;
use std::sync::{mpsc, Arc, Barrier, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const PTX_NOOP: &str =
    ".version 8.0\n.target sm_52\n.address_size 64\n.visible .entry noop() { ret; }\n";

fn has_gpu() -> bool {
    Context::device_count().map(|n| n > 0).unwrap_or(false)
}

/// Serializes GPU tests in this binary that observe process-wide primary
/// context state (`1 -> 0` transitions, handle counts, or RSS deltas).
fn serial_gpu_test() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn rss_kb() -> Option<usize> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|v| v.parse().ok())
}

fn wait_strong_count(ctx: &Arc<Context>, target: usize, timeout: Duration) {
    let dl = Instant::now() + timeout;
    while Arc::strong_count(ctx) > target {
        assert!(
            Instant::now() < dl,
            "timed out waiting for Arc::strong_count(&ctx) <= {target}, got {}",
            Arc::strong_count(ctx)
        );
        thread::yield_now();
    }
}

#[test]
fn sibling_drop_preserves_and_reuses_parked_streams() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let c_keep = Context::new(0).expect("c_keep");
    let h0 = {
        let s = c_keep.new_stream().expect("warm");
        s.cu_stream() as usize
    };
    let mut handles = HashSet::new();
    handles.insert(h0);
    for _ in 0..64 {
        let c_tmp = Context::new(0).expect("c_tmp");
        drop(c_tmp);
        let s = c_keep.new_stream().expect("reuse");
        handles.insert(s.cu_stream() as usize);
        drop(s);
    }
    assert_eq!(
        handles.len(),
        1,
        "sibling Context::drop evicted parked stream: saw {} unique handles instead of 1",
        handles.len()
    );
}

#[test]
fn sibling_drop_does_not_leak_handles_or_grow_rss() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let c_keep = Context::new(0).expect("c_keep");
    drop(c_keep.new_stream().expect("warm"));
    let rss0 = rss_kb();
    let mut handles = HashSet::new();
    for _ in 0..256 {
        let c_tmp = Context::new(0).expect("c_tmp");
        drop(c_tmp);
        let s = c_keep.new_stream().expect("stream");
        handles.insert(s.cu_stream() as usize);
        drop(s);
    }
    assert_eq!(
        handles.len(),
        1,
        "256 sibling drops leaked streams: unique_handles={}",
        handles.len()
    );
    if let (Some(before), Some(after)) = (rss0, rss_kb()) {
        let delta = after as isize - before as isize;
        assert!(
            delta < 512,
            "unexpected RSS growth under sibling drops: {delta:+} KiB"
        );
    }
}

#[test]
fn last_context_drop_reclaims_pool_and_starts_fresh_epoch() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let epoch1_handles: HashSet<usize> = {
        let c1 = Context::new(0).expect("c1");
        let streams: Vec<_> = (0..4).map(|_| c1.new_stream().expect("s")).collect();
        let set = streams.iter().map(|s| s.cu_stream() as usize).collect();
        drop(streams);
        wait_strong_count(&c1, 1, Duration::from_secs(5));
        set
    };
    assert_eq!(epoch1_handles.len(), 4);

    let c2 = Context::new(0).expect("c2");
    let s2 = c2.new_stream().expect("s2");
    let mut buf =
        unsafe { DeviceBuffer::<u32>::uninitialized_async(&s2, 256) }.expect("uninit_async");
    buf.zero_async(&s2).expect("zero_async");
    s2.synchronize().expect("sync epoch2 stream");
    let host = buf.to_host_vec(&s2).expect("to_host_vec");
    assert!(host.iter().all(|&v| v == 0));
    drop(buf);
    drop(s2);
    wait_strong_count(&c2, 1, Duration::from_secs(5));
}

#[test]
fn borrowed_and_foreign_contexts_never_touch_primary_pool() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let owner = Context::new(0).expect("owner");
    let parked = {
        let s = owner.new_stream().expect("seed");
        s.cu_stream() as usize
    };
    let borrowed = unsafe {
        Context::borrow_raw(
            owner.cu_ctx().cast(),
            owner.cu_device() as std::ffi::c_int,
            owner.ordinal(),
        )
    };
    let foreign_token = Arc::new(42u32);
    let foreign = unsafe {
        Context::borrow_with_owner(
            owner.cu_ctx().cast(),
            owner.cu_device() as std::ffi::c_int,
            owner.ordinal(),
            foreign_token.clone(),
        )
    };

    let sb = borrowed.new_stream().expect("sb");
    let sf = foreign.new_stream().expect("sf");
    assert_ne!(
        sb.cu_stream() as usize,
        parked,
        "borrowed popped owned pool"
    );
    assert_ne!(sf.cu_stream() as usize, parked, "foreign popped owned pool");
    sb.synchronize().unwrap();
    sf.synchronize().unwrap();
    drop(sb);
    drop(sf);
    drop(borrowed);
    drop(foreign);
    assert_eq!(Arc::strong_count(&foreign_token), 1);

    let s_after = owner.new_stream().expect("after");
    assert_eq!(
        s_after.cu_stream() as usize,
        parked,
        "borrowed/foreign drop must not evict owned parked stream"
    );
}

#[test]
fn fake_borrowed_context_performs_zero_cuda_calls_on_drop() {
    let fake = unsafe { Context::borrow_raw(0x2000 as *mut c_void, 0, 0) };
    assert_eq!(Arc::strong_count(&fake), 1);
    drop(fake);
}

#[test]
fn arc_strong_count_invariance_and_no_ownership_cycles() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let c1 = Context::new(0).expect("c1");
    assert_eq!(Arc::strong_count(&c1), 1, "c1 baseline must be 1");
    let c2 = Context::new(0).expect("c2");
    assert_eq!(
        Arc::strong_count(&c1),
        1,
        "sibling must not bump c1 strong_count"
    );
    assert_eq!(Arc::strong_count(&c2), 1, "c2 baseline must be 1");

    let s = c1.new_stream().expect("s");
    assert_eq!(Arc::strong_count(&c1), 2);
    let buf = DeviceBuffer::from_host(&s, &[1u32, 2, 3, 4]).expect("buf");
    assert_eq!(Arc::strong_count(&c1), 3, "buffer adds +1 strong_count");
    s.synchronize().unwrap();
    drop(buf);
    drop(s);
    wait_strong_count(&c1, 1, Duration::from_secs(5));

    let w1 = Arc::downgrade(&c1);
    let w2 = Arc::downgrade(&c2);
    drop(c1);
    drop(c2);
    assert!(w1.upgrade().is_none(), "c1 leaked via ownership cycle");
    assert!(w2.upgrade().is_none(), "c2 leaked via ownership cycle");
}

#[test]
fn concurrent_sibling_churn_preserves_hot_stream_reuse() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let anchor = Context::new(0).expect("anchor");
    let barrier = Arc::new(Barrier::new(6));
    let seen = Arc::new(Mutex::new(HashSet::<usize>::new()));

    let mut handles = Vec::new();
    for _ in 0..4 {
        let ctx = anchor.clone();
        let b = barrier.clone();
        let seen = seen.clone();
        handles.push(thread::spawn(move || {
            b.wait();
            let mut local = HashSet::new();
            for _ in 0..200 {
                let s = ctx.new_stream().expect("worker stream");
                local.insert(s.cu_stream() as usize);
                drop(s);
            }
            seen.lock().unwrap().extend(local);
        }));
    }
    for _ in 0..2 {
        let b = barrier.clone();
        let seen = seen.clone();
        handles.push(thread::spawn(move || {
            b.wait();
            let mut local = HashSet::new();
            for _ in 0..100 {
                let c = Context::new(0).expect("churn ctx");
                let s = c.new_stream().expect("churn stream");
                local.insert(s.cu_stream() as usize);
                drop(s);
                drop(c);
            }
            seen.lock().unwrap().extend(local);
        }));
    }
    for h in handles {
        h.join().expect("thread panicked");
    }
    let total_unique = seen.lock().unwrap().len();
    assert!(
        total_unique <= 8,
        "concurrent sibling churn leaked streams: saw {total_unique} unique handles (expected <= 8)"
    );
}

#[test]
fn concurrent_last_drop_vs_new_context_retain_release_race() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let barrier = Arc::new(Barrier::new(4));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let b = barrier.clone();
        threads.push(thread::spawn(move || {
            b.wait();
            for _ in 0..40 {
                let c = Context::new(0).expect("race ctx");
                let s = c.new_stream().expect("race stream");
                s.synchronize().expect("race sync");
                drop(s);
                drop(c);
            }
        }));
    }
    for t in threads {
        t.join().expect("race thread panicked");
    }

    let c_after = Context::new(0).expect("after");
    let h0 = {
        let s = c_after.new_stream().expect("after stream");
        s.synchronize().expect("after sync");
        s.cu_stream() as usize
    };
    let c_sib = Context::new(0).expect("sib");
    drop(c_sib);
    let s2 = c_after.new_stream().expect("after sib");
    assert_eq!(
        s2.cu_stream() as usize,
        h0,
        "post-race sibling drop evicted stream"
    );
}

#[test]
fn concurrent_retired_stream_background_return_survives_sibling_drops() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let c1 = Context::new(0).expect("c1");
    let c2 = Context::new(0).expect("c2");
    let c3 = Context::new(0).expect("c3");

    let s1 = c1.new_stream().expect("s1");
    let h1 = s1.cu_stream() as usize;

    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    s1.launch_host_function(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv_timeout(Duration::from_secs(5));
    })
    .expect("arm gate");
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("gate entered");

    drop(s1);
    assert!(
        Arc::strong_count(&c1) >= 2,
        "busy RetiredStream must retain Arc<Context>"
    );

    drop(c2);
    release_tx.send(()).unwrap();
    wait_strong_count(&c1, 1, Duration::from_secs(5));
    drop(c3);

    let s_reused = c1.new_stream().expect("reused");
    assert_eq!(
        s_reused.cu_stream() as usize,
        h1,
        "handle returned by background RetiredStream was lost across sibling drops"
    );
    c1.bind_to_thread().unwrap();
    let st = unsafe { sys::cuStreamQuery(s_reused.cu_stream()) };
    assert_eq!(st, sys::cudaError_enum_CUDA_SUCCESS);
}

#[test]
fn parallel_stream_drop_under_driver_activity_preserves_workaround() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let barrier = Arc::new(Barrier::new(5));
    let seen = Arc::new(Mutex::new(HashSet::<usize>::new()));
    let anchor = Context::new(0).expect("anchor");
    let mut threads = Vec::new();
    for _ in 0..4 {
        let b = barrier.clone();
        let seen = seen.clone();
        threads.push(thread::spawn(move || {
            let c = Context::new(0).expect("t ctx");
            b.wait();
            let mut local = HashSet::new();
            for _ in 0..100 {
                let s = c.new_stream().expect("t stream");
                local.insert(s.cu_stream() as usize);
                let buf = DeviceBuffer::from_host(&s, &[42u32; 64]).expect("from_host");
                s.synchronize().expect("sync");
                drop(buf);
                drop(s);
            }
            seen.lock().unwrap().extend(local);
            wait_strong_count(&c, 1, Duration::from_secs(5));
            drop(c);
        }));
    }
    {
        let b = barrier.clone();
        threads.push(thread::spawn(move || {
            b.wait();
            for _ in 0..50 {
                let c_tmp = Context::new(0).expect("c_tmp");
                drop(c_tmp);
            }
        }));
    }
    for t in threads {
        t.join().expect("parallel thread panicked");
    }
    drop(anchor);
    let unique = seen.lock().unwrap().len();
    assert!(
        unique <= 8,
        "parallel sibling threads created {unique} streams (expected <= 8 with reuse)"
    );
}

/// RAII guard pairing an external `cuDevicePrimaryCtxRetain` with
/// `cuDevicePrimaryCtxRelease_v2` on normal exit and unwind (`cuda.h:6528`).
struct ExternalRetainGuard {
    dev: sys::CUdevice,
    ctx: sys::CUcontext,
}

impl ExternalRetainGuard {
    fn retain(dev: sys::CUdevice) -> Self {
        let mut ctx: sys::CUcontext = std::ptr::null_mut();
        unsafe { sys::cuDevicePrimaryCtxRetain(&mut ctx, dev) }
            .result()
            .expect("external cuDevicePrimaryCtxRetain");
        Self { dev, ctx }
    }
}

impl Drop for ExternalRetainGuard {
    fn drop(&mut self) {
        let _ = unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.dev) };
    }
}

/// Simulates an external owner (e.g., PyTorch/cuBLAS) retaining the primary
/// context via CUDA Driver API while `cuda-core` repeatedly creates and drops
/// `Context::new(0)` handles.
#[test]
fn external_primary_ctx_retain_reuses_parked_stream_across_cycles() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let dev = Context::raw_device(0).expect("raw_device(0)");
    let ext = ExternalRetainGuard::retain(dev);

    // Warm up one cycle.
    {
        let c = Context::new(0).expect("warm ctx");
        drop(c.new_stream().expect("warm stream"));
    }

    let rss0 = rss_kb();
    let mut handles = HashSet::new();
    for _ in 0..256 {
        let c = Context::new(0).expect("cycle ctx");
        let s = c.new_stream().expect("cycle stream");
        handles.insert(s.cu_stream() as usize);
        drop(s);
        drop(c);
    }

    unsafe { sys::cuCtxSetCurrent(ext.ctx) }.result().unwrap();
    let live = handles
        .iter()
        .filter(|&&h| {
            let st = unsafe { sys::cuStreamQuery(h as sys::CUstream) };
            st == sys::cudaError_enum_CUDA_SUCCESS
        })
        .count();

    drop(ext);

    assert_eq!(
        handles.len(),
        1,
        "external primary ctx retain leaked streams across 256 cycles: unique_handles={} live={}",
        handles.len(),
        live
    );
    assert_eq!(live, 1);
    if let (Some(before), Some(after)) = (rss0, rss_kb()) {
        let delta = after as isize - before as isize;
        assert!(
            delta < 512,
            "unexpected RSS growth under external primary ctx retain: {delta:+} KiB"
        );
    }
}

/// Verifies that a dormant pool retained while an external owner kept the
/// primary context active is discarded (never returning stale handles) once
/// the external owner releases and a new primary context lifetime begins.
#[test]
fn external_primary_ctx_release_invalidates_dormant_pool() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let dev = Context::raw_device(0).expect("raw_device(0)");

    // Phase 1: external owner retains; cuda-core parks a stream and drops,
    // leaving a dormant pool tagged with epoch 1's cuCtxGetId.
    let ext1 = ExternalRetainGuard::retain(dev);
    let mut id1 = 0u64;
    unsafe { sys::cuCtxGetId(ext1.ctx, &mut id1) }
        .result()
        .expect("cuCtxGetId 1");
    {
        let c = Context::new(0).expect("c1");
        let s = c.new_stream().expect("s1");
        s.synchronize().expect("sync s1");
        drop(s);
        drop(c);
    }

    // Phase 2: external owner releases -> primary context is destroyed!
    drop(ext1);
    let mut flags = 0u32;
    let mut active = 0i32;
    unsafe { sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active) }
        .result()
        .expect("get state");
    assert_eq!(active, 0, "primary context must be inactive after release");

    // External owner re-retains -> brand new primary context (often same raw
    // CUcontext pointer, but guaranteed distinct cuCtxGetId).
    let ext2 = ExternalRetainGuard::retain(dev);
    let mut id2 = 0u64;
    unsafe { sys::cuCtxGetId(ext2.ctx, &mut id2) }
        .result()
        .expect("cuCtxGetId 2");
    assert_ne!(id1, id2, "recreated primary context must have new ctx_id");

    // Phase 3: cuda-core retains and uses a stream; must NOT pop stale handle.
    {
        let c2 = Context::new(0).expect("c2");
        let s2 = c2.new_stream().expect("s2");
        let mut buf = unsafe { DeviceBuffer::<u32>::uninitialized_async(&s2, 128) }.expect("alloc");
        buf.zero_async(&s2).expect("zero");
        s2.synchronize().expect("sync s2");
        let host = buf.to_host_vec(&s2).expect("to_host");
        assert!(host.iter().all(|&v| v == 0));
        drop(buf);
        drop(s2);
        wait_strong_count(&c2, 1, Duration::from_secs(5));
    }

    drop(ext2);
}

/// When NO `cuda-core` `Context` is live (`active_contexts == 0`), an external
/// owner calling `cuDevicePrimaryCtxReset_v2` is legal per `cuda.h:6525`; the
/// next `Context::new` must observe the changed `cuCtxGetId` and never pop a
/// pre-reset stream handle.
#[test]
fn external_primary_ctx_reset_while_dormant_invalidates_pool() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let dev = Context::raw_device(0).expect("raw_device(0)");

    let ext = ExternalRetainGuard::retain(dev);
    {
        let c1 = Context::new(0).expect("c1");
        let s1 = c1.new_stream().expect("s1");
        s1.synchronize().expect("sync s1");
        drop(s1);
        drop(c1);
    }

    // No cuda-core Context is retained now; external owner resets the device
    // and releases its prior retain count per `cuda.h:6527-6529`.
    unsafe { sys::cuDevicePrimaryCtxReset_v2(dev) }
        .result()
        .expect("ext reset");
    drop(ext);

    let c2 = Context::new(0).expect("c2 after reset");
    let s2 = c2.new_stream().expect("s2 after reset");
    let buf = DeviceBuffer::from_host(&s2, &[7u32; 32]).expect("from_host");
    s2.synchronize().expect("sync s2 after reset");
    assert_eq!(buf.to_host_vec(&s2).expect("readback"), vec![7u32; 32]);
    drop(buf);
    drop(s2);
    wait_strong_count(&c2, 1, Duration::from_secs(5));
    drop(c2);
}

/// Ensures cold-path identity queries (`cuDeviceGetUuid_v2`, `cuCtxGetId`,
/// `cuDevicePrimaryCtxGetState`) during sibling `Context::new`/`drop` on another
/// thread do not invalidate an active `CU_STREAM_CAPTURE_MODE_GLOBAL` capture.
#[test]
fn sibling_context_lifecycle_does_not_invalidate_global_capture() {
    if !has_gpu() {
        return;
    }
    let _guard = serial_gpu_test();
    let ctx = Context::new(0).expect("ctx");
    let cap_stream = ctx.new_stream().expect("cap_stream");
    let module = ctx.load_module_from_ptx_src(PTX_NOOP).expect("module");
    let noop = module.load_function("noop").expect("noop");

    ctx.bind_to_thread().expect("bind");
    unsafe {
        cap_stream.begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_GLOBAL)
    }
    .expect("begin GLOBAL capture");
    let launch_res =
        unsafe { launch_kernel_on_stream(&noop, (1, 1, 1), (1, 1, 1), 0, &cap_stream, &mut []) };

    let (done_tx, done_rx) = mpsc::channel();
    thread::spawn(move || {
        let sib = Context::new(0).expect("sibling during capture");
        drop(sib);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sibling thread finished");

    let end_res = unsafe { cap_stream.end_capture() };
    launch_res.expect("launch noop during GLOBAL capture");
    let graph =
        end_res.expect("GLOBAL capture must not be invalidated by sibling Context lifecycle");
    unsafe { sys::cuGraphDestroy(graph) }
        .result()
        .expect("destroy captured graph");
}
