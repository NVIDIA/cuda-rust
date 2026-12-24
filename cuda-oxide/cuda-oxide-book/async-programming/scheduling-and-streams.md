# Scheduling and Streams

Within one CUDA stream, operations execute strictly in FIFO order; across independent non-blocking streams, kernels and DMA transfers can overlap on the hardware:

```text
Stream 0:  [──── Kernel A ────]
Stream 1:       [──── Kernel B ────]    (overlaps when SMs / copy engines have capacity)
```

Instead of hardcoding stream handles into every function, `cuda-async` routes `DeviceOperation` graphs through a **`SchedulingPolicy`**.

---

## Built-In Scheduling Policies

### `StreamPoolRoundRobin` (default)

Calling `init_device_contexts(default_device, num_devices)` registers a thread-local context map that lazily creates a pool of **four non-blocking streams** per GPU. Each scheduled `DeviceOperation` advances an atomic counter (`fetch_add`) to pick the next stream:

```rust
use cuda_async::device_context::init_device_contexts;

init_device_contexts(0, 1)?; // GPU 0 default, 4-stream round-robin pool
```

```text
Pipeline 0  ->  Stream 0  ──► ████████████
Pipeline 1  ->  Stream 1  ──►   ████████████
Pipeline 2  ->  Stream 2  ──►     ████████████
Pipeline 3  ->  Stream 3  ──►       ████████████
```

Because an entire `and_then` pipeline is scheduled as a single `DeviceOperation`, all stages within one batch stay ordered on one stream while separate batches overlap across the pool.

### `SingleStream` (strict global order & debugging)

`SingleStream::from_stream(stream.clone())` routes every scheduled operation onto one stream. Use it to share a stream between `cutile-rs` Tile kernels and `cuda-oxide` SIMT kernels, or as a quick diagnostic: if a suspected pipeline bug disappears under `SingleStream`, you have a missing cross-stream dependency.

---

## From `DeviceOperation` to Completion

```{figure} images/device-future-polling.svg
:align: center
:width: 100%

Left: `DeviceFuture` submits work on the first poll, parks via `cuLaunchHostFunc`, and resolves on the second poll. Right: `.sync()` blocks the thread, whereas `.await` frees Tokio to run other tasks.
```

---

## Manual Stream & Event Control (`cuda-core`)

When interoperating with external CUDA libraries, timing kernels, or building explicit fork/join graphs on the synchronous API, use `CudaStream` and `CudaEvent` directly:

```rust
let main_stream = ctx.default_stream();
let buf_a = DeviceBuffer::from_host(&main_stream, &host_a)?;
let buf_b = DeviceBuffer::from_host(&main_stream, &host_b)?;

// Fork two non-blocking child streams synchronized after the uploads:
let s1 = main_stream.fork()?;
let s2 = main_stream.fork()?;

unsafe {
    module.process(&s1, cfg, &mut buf_a)?;
    module.process(&s2, cfg, &mut buf_b)?;
}

// Join both children back onto `main_stream` via GPU events (no host stall):
main_stream.join(&s1)?;
main_stream.join(&s2)?;
unsafe { module.combine(&main_stream, cfg, &buf_a, &buf_b)?; }
```

### GPU event timing

`stream.record_event(None)` disables timing overhead by default. Pass `CU_EVENT_DEFAULT` when measuring GPU elapsed milliseconds:

```rust
use cuda_bindings::CUevent_flags_enum_CU_EVENT_DEFAULT as CU_EVENT_DEFAULT;

let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
module.vecadd(&stream, &prepared, &a, &b, &mut c)?;
let stop = stream.record_event(Some(CU_EVENT_DEFAULT))?;
stop.synchronize()?;
println!("GPU elapsed: {:.3} ms", start.elapsed_ms(&stop)?);
```

---

## Choosing an Execution Path

| Workload                                  | Recommended Path                                     |
|:------------------------------------------|:-----------------------------------------------------|
| Single-stream CLI or test                 | `CudaStream` + `module.k(&stream, &prepared, ...)`   |
| Multi-stage pipeline (`GEMM -> ReLU`)     | `and_then` chain + `.await` or `.sync()`             |
| Concurrent independent requests / batches | `tokio::spawn(pipeline.into_future())` per batch     |
| Suspected cross-stream ordering bug       | Test with `SingleStream::from_stream(...)`           |
| External library stream interop           | `op.sync_on(&stream)`                                |
