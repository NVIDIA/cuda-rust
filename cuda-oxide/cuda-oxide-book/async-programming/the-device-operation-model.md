# The DeviceOperation Model

Synchronous `#[cuda_module]` methods take an explicit `&CudaStream` and enqueue work immediately. Asynchronous methods (`{kernel}_async` and `{kernel}_async_owned`) drop the stream parameter and return a lazy **`DeviceOperation`**, decoupling *what* GPU work to run from *which stream* executes it.

```{figure} images/device-operation-lifecycle.svg
:align: center
:width: 100%

`DeviceOperation` lifecycle: build a lazy operation graph on the CPU, let the scheduling policy assign a stream at execution time, submit GPU work plus a `cuLaunchHostFunc` callback, and wake the awaiting task on completion.
```

---

## Why Lazy Operations?

In CUDA C++, every kernel call and `cudaMemcpyAsync` requires choosing a `cudaStream_t` at the call site, baking your concurrency layout into every helper function.

cuda-async works like Rust's `Iterator` or `Future`: a `DeviceOperation` is an inert description of GPU work that does nothing until you run it. You can compose multi-stage chains with `and_then` and `zip!`, return them from functions, and pick the execution mode at the top level:

```rust
use cuda_async::device_context::init_device_contexts;
use cuda_async::device_operation::DeviceOperation;

init_device_contexts(0, 1)?;
let module = kernels::load_async(0)?;

// Builds an inert operation value (zero GPU calls yet):
let op = module.vecadd_async(&prepared, &a_dev, &b_dev, &mut c_dev)?;

// Picks a stream from the pool, enqueues, and awaits completion:
op.await?;
```

(Contracted kernels accept `&PreparedLaunch<K>` safely; uncontracted kernels take a raw `LaunchConfig` inside `unsafe` for the same geometry reason as sync launches.)

---

## The DeviceOperation Trait and ExecutionContext

```rust
pub trait DeviceOperation: Send + Sized + IntoFuture {
    type Output: Send;

    unsafe fn execute(self, context: &ExecutionContext) -> Result<Self::Output, DeviceError>;
}
```

When scheduled, the policy passes an `ExecutionContext` carrying the assigned `device` ordinal, `Arc<CudaContext>`, and `Arc<CudaStream>`. You rarely implement `DeviceOperation` by hand; instead you combine generated `*_async` / `*_async_owned` launches with built-in adapters (`value`, `with_context`, `and_then`, `zip!`).

---

## Four Ways to Run a DeviceOperation

| Method                             | Stream Selection       | Host Behavior                                      |
|:-----------------------------------|:-----------------------|:---------------------------------------------------|
| `op.sync()?`                       | Scheduling policy      | Blocks the calling OS thread until stream finishes |
| `op.await?`                        | Scheduling policy      | Yields the Tokio task; zero host threads blocked   |
| `op.sync_on(&stream)?`             | Caller-supplied stream | Runs on `stream` and blocks until complete         |
| `unsafe { op.async_on(&stream)? }` | Caller-supplied stream | Enqueues on `stream` and returns immediately       |

---

## Bridging Host Values and Raw Driver Calls

- **`value(x)`**: Wraps any `Send` host value into a no-op `DeviceOperation<Output = T>` so host data or buffer handles can flow through `zip!` and `and_then` chains:
  ```rust
  use cuda_async::device_operation::value;

  let (dev_buf, cfg) = zip!(h2d(raw), value(LayerConfig { dim: 64 })).sync()?;
  ```
- **`with_context(|ctx| ...)`**: Defers construction until the assigned `ExecutionContext` (and its `CudaStream`) is available, turning stream-ordered driver calls into reusable `DeviceOperation` helpers:
  ```rust
  use cuda_async::device_box::DeviceBox;
  use cuda_async::device_operation::{DeviceOperation, value, with_context};
  use cuda_core::DeviceBuffer;
  use std::sync::Arc;

  fn h2d(host_data: Vec<f32>) -> impl DeviceOperation<Output = DeviceBox<[f32]>> {
      with_context(move |ctx| {
          let host_data = Arc::new(host_data);
          ctx.retain(host_data.clone()).unwrap();
          let buf = unsafe {
              DeviceBuffer::from_host_async_unchecked(ctx.get_cuda_stream(), &host_data)
          }
          .unwrap();
          value(DeviceBox::from_buffer(buf))
      })
  }
  ```

---

## How .await Wakes Without Busy-Waiting (cuLaunchHostFunc)

Converting a `DeviceOperation` into a `DeviceFuture` (`IntoFuture`) runs a three-state machine with zero polling spin loops:

```text
Idle  ──(1st poll)──►  Executing  ──(CUDA driver callback)──►  Complete
                       submits GPU work + cuLaunchHostFunc      sets AtomicBool + wakes task
                       returns Poll::Pending                    2nd poll returns Poll::Ready
```

Because CUDA guarantees stream ordering, the `cuLaunchHostFunc` callback fires on a driver thread only after every preceding kernel and copy on that stream has completed, waking Tokio's `AtomicWaker` cleanly.

Next: [Combinators and Composition](combinators-and-composition.md) chains multi-step pipelines onto a single stream.
