/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completion-bound retirement without waiting in destructors.

use crate::error::IntoResult;
use crate::{Context, DriverError, Event, Stream};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Duration;

/// Maximum number of reusable `CU_EVENT_DISABLE_TIMING` handles cached per
/// [`Context`] for stream-ordered allocation retirement. Excess events returned
/// under burst concurrency are destroyed instead of retained indefinitely.
///
/// Sized at 128 to absorb single-thread scheduler-jitter bursts without
/// triggering producer/worker `cuEventCreate`/`cuEventDestroy` feedback loops,
/// while bounding idle per-context driver footprint (~200 KiB host RSS, 0 VRAM).
pub(crate) const RETIRE_EVENT_POOL_CAP: usize = 128;

struct CaptureModeGuard {
    prev: cuda_bindings::CUstreamCaptureMode,
}

impl Drop for CaptureModeGuard {
    fn drop(&mut self) {
        let mut mode = self.prev;
        // SAFETY: `mode` is a valid mode returned by `cuThreadExchangeStreamCaptureMode`.
        let _ = unsafe { cuda_bindings::cuThreadExchangeStreamCaptureMode(&mut mode) };
    }
}

/// Runs `f` with the calling thread temporarily in
/// `CU_STREAM_CAPTURE_MODE_RELAXED`, restoring the prior mode on every exit
/// path (including unwinding).
pub(crate) fn with_relaxed_capture_mode<T>(
    f: impl FnOnce() -> Result<T, DriverError>,
) -> Result<T, DriverError> {
    let mut mode = cuda_bindings::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
    // SAFETY: `mode` is a valid in/out pointer.
    unsafe { cuda_bindings::cuThreadExchangeStreamCaptureMode(&mut mode) }.result()?;
    let _guard = CaptureModeGuard { prev: mode };
    f()
}

/// Queries the capture status of `stream`. Legal even while `stream` is
/// actively capturing or invalidated.
pub(crate) fn query_stream_capture_status(
    stream: &Stream,
) -> Result<cuda_bindings::CUstreamCaptureStatus, DriverError> {
    let mut status = MaybeUninit::uninit();
    // SAFETY: `stream.cu_stream()` is a valid stream on the bound context and
    // `status` is a valid out-pointer.
    unsafe {
        cuda_bindings::cuStreamIsCapturing(stream.cu_stream(), status.as_mut_ptr()).result()?;
        Ok(status.assume_init())
    }
}

/// Per-[`Context`] private retirement stream and bounded reusable event pool.
///
/// Stored directly on [`Context`] using raw driver handles (`usize`) so there
/// is no `Arc<Context>` cycle, no `Arc::strong_count(&ctx)` bump, no global
/// lock, and no keying by raw `CUcontext` address or device ordinal.
#[derive(Debug, Default)]
pub(crate) struct RetireResources {
    /// Lazily initialized private `CU_STREAM_NON_BLOCKING` handle (`0` = unset).
    stream_handle: AtomicUsize,
    stream_init: Mutex<()>,
    /// Bounded cache of reusable `CU_EVENT_DISABLE_TIMING` raw `CUevent` handles.
    events: Mutex<Vec<usize>>,
    #[cfg(test)]
    events_created: AtomicUsize,
    #[cfg(test)]
    events_destroyed: AtomicUsize,
    #[cfg(test)]
    events_in_flight: AtomicUsize,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RetireStats {
    pub(crate) pooled: usize,
    pub(crate) created: usize,
    pub(crate) destroyed: usize,
    pub(crate) in_flight: usize,
}

impl RetireResources {
    /// Returns `true` if a retirement stream or any pooled event has been
    /// initialized on this context. Host-only fake-context tests never touch
    /// retirement resources, so [`Context::drop`] performs zero CUDA calls.
    pub(crate) fn has_resources(&self) -> bool {
        if self.stream_handle.load(Ordering::Acquire) != 0 {
            return true;
        }
        !self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
    }

    /// Returns this context's private `CU_STREAM_NON_BLOCKING` retirement
    /// stream, creating it lazily on first use.
    ///
    /// Caller must have bound the owning context to the calling thread (and
    /// entered `RELAXED` capture mode when called from retirement paths).
    pub(crate) fn retire_stream(&self) -> Result<cuda_bindings::CUstream, DriverError> {
        let handle = self.stream_handle.load(Ordering::Acquire);
        if handle != 0 {
            return Ok(handle as cuda_bindings::CUstream);
        }
        let _init_guard = self
            .stream_init
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let handle = self.stream_handle.load(Ordering::Acquire);
        if handle != 0 {
            return Ok(handle as cuda_bindings::CUstream);
        }
        let stream = crate::cudarc_shim::stream::create(
            crate::cudarc_shim::stream::StreamKind::NonBlocking,
        )?;
        self.stream_handle.store(stream as usize, Ordering::Release);
        Ok(stream)
    }

    /// Pops a cached `CU_EVENT_DISABLE_TIMING` handle or creates a fresh one.
    ///
    /// Caller must have bound the owning context to the calling thread.
    pub(crate) fn acquire_event(&self) -> Result<cuda_bindings::CUevent, DriverError> {
        let popped = self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let ev = match popped {
            Some(raw) => raw as cuda_bindings::CUevent,
            None => {
                let created = crate::cudarc_shim::event::create(
                    cuda_bindings::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING,
                )?;
                #[cfg(test)]
                self.events_created.fetch_add(1, Ordering::Relaxed);
                created
            }
        };
        #[cfg(test)]
        self.events_in_flight.fetch_add(1, Ordering::Relaxed);
        Ok(ev)
    }

    /// Returns a healthy event to the bounded pool, or destroys it if the pool
    /// is already at [`RETIRE_EVENT_POOL_CAP`].
    pub(crate) fn release_event(&self, context: &Context, ev: cuda_bindings::CUevent) {
        let mut pool = self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < RETIRE_EVENT_POOL_CAP {
            pool.push(ev as usize);
            #[cfg(test)]
            self.events_in_flight.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        drop(pool);
        self.discard_event(context, ev);
    }

    /// Destroys an event without returning it to the pool (used on error paths
    /// and when the pool is at capacity).
    pub(crate) fn discard_event(&self, context: &Context, ev: cuda_bindings::CUevent) {
        #[cfg(test)]
        self.events_in_flight.fetch_sub(1, Ordering::Relaxed);

        let _ = with_relaxed_capture_mode(|| {
            context.bind_to_thread_unchecked()?;
            // SAFETY: `ev` belongs to `context`; CUDA defers reclamation while
            // referenced by an in-flight stream wait.
            unsafe { crate::cudarc_shim::event::destroy(ev) }
        });
        #[cfg(test)]
        self.events_destroyed.fetch_add(1, Ordering::Relaxed);
    }

    /// Destroys all pooled events and synchronizes + destroys the private
    /// retirement stream during [`Context::drop`].
    ///
    /// Called only while `teardown_lock()` is held and `&mut Context` guarantees
    /// exclusive access (every allocation and deferred closure holding an
    /// `Arc<Context>` has already completed).
    pub(crate) fn teardown(&self, context: &Context) {
        let events = std::mem::take(
            &mut *self
                .events
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        let stream_raw = self.stream_handle.swap(0, Ordering::AcqRel);
        if events.is_empty() && stream_raw == 0 {
            return;
        }
        let _ = with_relaxed_capture_mode(|| {
            context.bind_to_thread_unchecked()?;
            for raw in events {
                // SAFETY: `raw` is an owned event created on `context`.
                let _ =
                    unsafe { crate::cudarc_shim::event::destroy(raw as cuda_bindings::CUevent) };
                #[cfg(test)]
                self.events_destroyed.fetch_add(1, Ordering::Relaxed);
            }
            if stream_raw != 0 {
                let retire_stream = stream_raw as cuda_bindings::CUstream;
                // Drain queued `cuMemFreeAsync` work before destroying the
                // stream (essential for borrowed contexts whose foreign owner
                // may destroy the context immediately after drop).
                // SAFETY: `retire_stream` is private to `context` and never captured.
                let _ = unsafe { crate::cudarc_shim::stream::synchronize(retire_stream) };
                let _ = unsafe { crate::cudarc_shim::stream::destroy(retire_stream) };
            }
            Ok(())
        });
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> RetireStats {
        let pooled = self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len();
        RetireStats {
            pooled,
            created: self.events_created.load(Ordering::Relaxed),
            destroyed: self.events_destroyed.load(Ordering::Relaxed),
            in_flight: self.events_in_flight.load(Ordering::Relaxed),
        }
    }
}

type Cleanup = Box<dyn FnOnce() + Send>;
struct Pending {
    event: Option<Arc<Event>>,
    cleanup: Cleanup,
}

fn enqueue(pending: Pending) {
    static QUEUE: OnceLock<Option<mpsc::Sender<Pending>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<Pending>();
        std::thread::Builder::new()
            .name("cuda-resource-retirement".into())
            .spawn(move || {
                let mut pending = Vec::<Pending>::new();
                loop {
                    match receiver.recv_timeout(Duration::from_millis(1)) {
                        Ok(item) => pending.push(item),
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    pending.extend(receiver.try_iter());
                    let mut i = 0;
                    while i < pending.len() {
                        let ready = match pending[i].event.as_ref() {
                            None => Ok(true),
                            Some(event) => with_relaxed_capture_mode(|| {
                                if event.query_unchecked()? {
                                    // `cuEventQuery() == CUDA_SUCCESS` does not
                                    // establish the full driver synchronization
                                    // barrier required before cross-stream
                                    // `cuMemFreeAsync`; synchronize the ready
                                    // event before releasing retained owners.
                                    event.synchronize_unchecked()?;
                                    Ok(true)
                                } else {
                                    Ok(false)
                                }
                            }),
                        };
                        match ready {
                            Ok(false) => i += 1,
                            Ok(true) => {
                                let item = pending.swap_remove(i);
                                // Preserve the event's context until cleanup has finished.
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    item.cleanup,
                                ));
                            }
                            Err(err) => {
                                // Completion is unknown: record the error on the
                                // owning context and leak the owner and its
                                // access lease rather than freeing memory or
                                // allowing conflicting work.
                                let item = pending.swap_remove(i);
                                if let Some(event) = item.event.as_ref() {
                                    event.context().record_err(Err::<(), _>(err));
                                }
                                std::mem::forget(item);
                            }
                        }
                    }
                }
                for item in pending {
                    std::mem::forget(item);
                }
            })
            .ok()
            .map(|_| sender)
    });
    if let Some(queue) = queue {
        if let Err(error) = queue.send(pending) {
            std::mem::forget(error.0);
        }
    } else {
        std::mem::forget(pending);
    }
}

pub(crate) fn defer(cleanup: impl FnOnce() + Send + 'static) {
    enqueue(Pending {
        event: None,
        cleanup: Box::new(cleanup),
    });
}

/// Keeps an owner or access lease alive until work already queued on `stream`
/// completes. Dropping the caller's future cannot shorten this lifetime.
///
/// Failure to record or observe completion intentionally leaks the owner;
/// releasing it could invalidate work that the driver has already accepted.
pub fn retain_until_complete(
    owner: impl Send + 'static,
    stream: &Stream,
) -> Result<(), DriverError> {
    let event = match stream.record_event(None) {
        Ok(event) => event,
        Err(error) => {
            std::mem::forget(owner);
            return Err(error);
        }
    };
    enqueue(Pending {
        event: Some(Arc::new(event)),
        cleanup: Box::new(move || drop(owner)),
    });
    Ok(())
}

/// Internal variant of [`retain_until_complete`] for destructors (`Stream::drop`):
/// binds the context without consuming `error_state` and runs under `RELAXED`
/// capture mode so dropping a non-capturing stream during an unrelated `GLOBAL`
/// capture does not leak or disturb capture.
pub(crate) fn retain_until_complete_unchecked(
    owner: impl Send + 'static,
    stream: &Stream,
) -> Result<(), DriverError> {
    let event = with_relaxed_capture_mode(|| {
        stream.context().bind_to_thread_unchecked()?;
        let cu_event = crate::cudarc_shim::event::create(
            cuda_bindings::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING,
        )?;
        let event = Event {
            cu_event,
            context: stream.context().clone(),
        };
        // SAFETY: `event` was created on `stream.context()` (currently bound)
        // and `stream` was verified non-capturing by the caller.
        unsafe { crate::cudarc_shim::event::record(event.cu_event, stream.cu_stream()) }?;
        Ok(event)
    });
    let event = match event {
        Ok(event) => event,
        Err(error) => {
            std::mem::forget(owner);
            return Err(error);
        }
    };
    enqueue(Pending {
        event: Some(Arc::new(event)),
        cleanup: Box::new(move || drop(owner)),
    });
    Ok(())
}

pub(crate) fn retain_until_event(owner: impl Send + 'static, event: Arc<Event>) {
    enqueue(Pending {
        event: Some(event),
        cleanup: Box::new(move || drop(owner)),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceBuffer;
    use std::time::Instant;

    fn has_gpu() -> bool {
        Context::device_count().map(|n| n > 0).unwrap_or(false)
    }

    fn wait_stream_refs(stream: &Arc<Stream>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(stream) > expected {
            assert!(
                Instant::now() < deadline,
                "watchdog: stream refs stuck at {} (expected <= {expected})",
                Arc::strong_count(stream)
            );
            std::thread::yield_now();
        }
    }

    /// Verifies that the per-context event pool stays bounded at
    /// `RETIRE_EVENT_POOL_CAP`, destroys overflow above the cap, and reuses
    /// cached handles in steady state without creating or destroying events.
    #[test]
    fn retire_event_pool_is_bounded_and_reuses_handles() {
        if !has_gpu() {
            return;
        }
        let ctx = Context::new(0).expect("ctx");
        let stream = ctx.new_stream().expect("stream");
        let base_refs = Arc::strong_count(&stream);

        let burst = RETIRE_EVENT_POOL_CAP * 2;
        let live: Vec<_> = (0..burst)
            .map(|_| unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, 64) }.unwrap())
            .collect();
        let during_burst = ctx.retire.stats();
        assert_eq!(during_burst.in_flight, burst);
        assert_eq!(during_burst.created, burst);
        assert_eq!(during_burst.pooled, 0);

        drop(live);
        wait_stream_refs(&stream, base_refs);
        stream.synchronize().unwrap();

        let after_burst = ctx.retire.stats();
        assert_eq!(after_burst.in_flight, 0);
        assert_eq!(after_burst.pooled, RETIRE_EVENT_POOL_CAP);
        assert_eq!(
            after_burst.destroyed,
            burst - RETIRE_EVENT_POOL_CAP,
            "overflow above CAP must be destroyed, not retained"
        );
        assert_eq!(
            after_burst.pooled + after_burst.destroyed,
            after_burst.created
        );

        for _ in 0..200 {
            let b = unsafe { DeviceBuffer::<u32>::uninitialized_async(&stream, 64) }.unwrap();
            drop(b);
            wait_stream_refs(&stream, base_refs);
        }
        let after_steady = ctx.retire.stats();
        assert_eq!(after_steady.created, after_burst.created);
        assert_eq!(after_steady.destroyed, after_burst.destroyed);
        assert_eq!(after_steady.in_flight, 0);
        assert!(after_steady.pooled <= RETIRE_EVENT_POOL_CAP);
        assert_eq!(ctx.check_err(), Ok(()));
    }
}
