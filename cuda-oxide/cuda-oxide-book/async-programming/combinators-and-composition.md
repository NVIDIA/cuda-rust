# Combinators and Composition

Calling `.sync()` or `.await` after every individual kernel launch round-trips through the stream scheduler each time, which can scatter dependent stages onto different streams and add host synchronization stalls between kernels. Combinators let you assemble an entire multi-stage pipeline into **one** `DeviceOperation` that executes top-to-bottom on a single stream.

---

## .and_then: Dependent Stages on One Stream

`a.and_then(|out| b(out))` runs `a` and `b` back-to-back on the **same** assigned CUDA stream, so CUDA's stream FIFO order guarantees `b` sees `a`'s writes with zero host round-trips in between:

```rust
let pipeline = h2d(batch_data)
    .and_then(|input| run_gemm(input, w0))
    .and_then(|hidden| run_relu(hidden))
    .and_then(d2h);

let host_out: Vec<f32> = pipeline.await?;
```

Owned async kernel launches (`module.{kernel}_async_owned(...)`) return ownership of the `DeviceBox` arguments they consumed when they complete, making it easy to thread buffers forward with `value(...)`:

```rust
let stage = unsafe { module.sgemm_naive_async_owned(cfg, m, n, k, 1.0, input, w0, 0.0, hidden)? }
    .and_then(move |(_input, _w0, hidden)| value((hidden, output, w1, module)));
```

When an intermediate closure needs the raw `CudaStream` directly (for example to record an event or stage a copy), use `.and_then_with_context(|ctx, prev_out| ...)`.

---

## zip!, .arc(), and unzip!

- **`zip!(op_a, op_b)` / `zip!(a, b, c)`**: Sequences two or three independent setup steps on the same stream and returns their outputs as a flat tuple `(A, B)` or `(A, B, C)` without nested closures:
  ```rust
  use cuda_async::zip;

  let setup = zip!(h2d(batch_data), zeros(DIM * DIM), zeros(DIM));
  ```
  *(Note: `zip!` is for tuple composition on one stream; to run independent pipelines concurrently on separate streams, spawn each pipeline with `tokio::spawn` as shown in [Concurrent Execution](concurrent-execution.md).)*
- **`.arc()`**: Wraps an operation's output in `Arc<T>` so read-only device allocations (such as model weights) can be cloned cheaply into many concurrent batch pipelines:
  ```rust
  let (w0, w1) = zip!(h2d(w0_host).arc(), h2d(w1_host).arc()).await?;
  ```
- **`unzip!(pair_op)`**: Splits a `(A, B)`-producing operation into two downstream operations backed by a shared memoization node so `pair_op` executes at most once.

---

## Putting It Together: Typed #[cuda_module] Pipeline

```{figure} images/combinator-dataflow.svg
:align: center
:width: 100%

Four-stage MLP batch pipeline: `zip!` allocates three `DeviceBox` buffers, and `and_then` chains GEMM, MatVec, in-place ReLU, and `d2h` on one stream.
```

```rust
let pipeline = zip!(h2d(batch_data), zeros(DIM * DIM), zeros(DIM))
    .and_then(
        move |(input, hidden, output): (
            DeviceBox<[f32]>,
            DeviceBox<[f32]>,
            DeviceBox<[f32]>,
        )| {
            // SAFETY: 2D grid/block matches `sgemm_naive` and buffers are DIM x DIM.
            let launch = unsafe {
                module.sgemm_naive_async_owned(
                    gemm_cfg,
                    DIM as u32,
                    DIM as u32,
                    DIM as u32,
                    1.0f32,
                    input,
                    w0,
                    0.0f32,
                    cuda_host::RowWidthOwned::new(hidden, DIM as u32),
                )
            }
            .unwrap();
            launch.and_then(move |(_input, _w0, hidden)| {
                value((hidden.into_buffer(), output, w1, module))
            })
        },
    )
    .and_then(
        move |(hidden, output, w1, module): (
            DeviceBox<[f32]>,
            DeviceBox<[f32]>,
            Arc<DeviceBox<[f32]>>,
            kernels::LoadedModule,
        )| {
            // SAFETY: 1D launch over DIM elements.
            let launch = unsafe {
                module.matvec_naive_async_owned(
                    matvec_cfg, DIM as u32, DIM as u32, hidden, w1, output,
                )
            }
            .unwrap();
            launch.and_then(move |(_hidden, _w1, output)| value((output, module)))
        },
    )
    .and_then(move |(output, module): (DeviceBox<[f32]>, kernels::LoadedModule)| {
        // SAFETY: 1D in-place ReLU over DIM elements.
        unsafe { module.relu_async_owned(relu_cfg, output) }.unwrap()
    })
    .and_then(d2h);
```

---

## Combinator Reference

| Combinator / Helper            | Purpose                                                  |
|:-------------------------------|:---------------------------------------------------------|
| `.and_then(f)` / `.apply(f)`   | Run `self`, then `f(output)` on the same stream          |
| `.and_then_with_context(f)`    | Like `and_then`, also passing `&ExecutionContext`        |
| `zip!(a, b)` / `zip!(a, b, c)` | Bundle 2 or 3 operations on one stream into a tuple      |
| `.arc()`                       | Wrap output in `Arc<T>` for sharing across tasks         |
| `unzip!(pair_op)`              | Split a pair-producing op into two memoized branches     |
| `value(x)`                     | Lift a host value into a no-op `DeviceOperation`         |
| `with_context(f)`              | Build an operation using the assigned `ExecutionContext` |
