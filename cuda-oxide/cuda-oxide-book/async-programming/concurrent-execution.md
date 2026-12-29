# Concurrent Execution

Combining `DeviceOperation` chains, `Arc`-shared device buffers, and `tokio::spawn` lets multiple independent GPU pipelines overlap across the round-robin stream pool without dedicating an OS thread per stream.

```{figure} images/concurrent-batches.svg
:align: center
:width: 100%

Four MLP forward passes spawned concurrently: shared weights are uploaded once as `Arc<DeviceBox>`, and Tokio distributes the four pipelines across streams 0..3.
```

---

## Spawning Concurrent Batch Pipelines

1. **Upload read-only weights once with `.arc()`**:
   ```rust
   init_device_contexts(0, 1)?;
   let module = kernels::load_async(0)?;

   let (w0, w1) = zip!(h2d(w0_host).arc(), h2d(w1_host).arc()).await?;
   ```
2. **Spawn one lazy `DeviceOperation` chain per batch**:
   ```rust
   use std::future::IntoFuture;

   let mut handles = Vec::with_capacity(num_batches);
   for batch in batches {
       let pipeline = build_forward_pass(batch, w0.clone(), w1.clone(), module.clone());
       handles.push(tokio::spawn(pipeline.into_future()));
   }
   ```

Calling `.into_future()` assigns each batch to the next stream in `StreamPoolRoundRobin` (batch 0 -> stream 0, batch 1 -> stream 1, ...). On the first Tokio poll, all four pipelines enqueue their H2D, kernel, and D2H stages onto their respective streams and return `Poll::Pending`, letting the GPU overlap smaller kernels and transfers while the host thread stays free.

See [Project: Async MLP Pipeline](../projects/async-mlp-pipeline.md) for the complete runnable source (`cargo oxide run async_mlp`).

---

## .sync() vs. .await vs. tokio::spawn

| Call                                   | Concurrency Behavior                                            |
|:---------------------------------------|:----------------------------------------------------------------|
| `pipeline.sync()?`                     | Blocks the calling OS thread (never call inside `async fn`!)    |
| `pipeline.await?`                      | Yields the current task, but waits before running the next line |
| `tokio::spawn(pipeline.into_future())` | Runs multiple pipelines concurrently across streams             |

---

## Memory Lifetimes in Async Pipelines

- **Owned kernel launches (`*_async_owned`)**: Move `DeviceBox` and `Arc<DeviceBox>` handles into the launch operation and return them in its output tuple, guaranteeing buffers outlive in-flight GPU kernels.
- **Host-to-device DMA (`ctx.retain`)**: When wrapping `from_host_async_unchecked` inside `with_context`, call `ctx.retain(Arc::new(host_vec))` before starting DMA so dropping or cancelling a future never frees host source memory while the copy engine is still reading it.

(concurrent-error-handling)=

## Handling Task Panics and GPU Errors Separately

Awaiting a `tokio::spawn` `JoinHandle` returns `Result<Result<T, DeviceError>, JoinError>`:

```rust
for (i, handle) in handles.into_iter().enumerate() {
    match handle.await {
        Ok(Ok(out)) => println!("Batch {i}: {} values", out.len()),
        Ok(Err(gpu_err)) => eprintln!("Batch {i} GPU error: {gpu_err}"),
        Err(join_err) => eprintln!("Batch {i} task panicked: {join_err}"),
    }
}
```

---

## Multi-GPU Contexts and Profiling

Pass a higher capacity to `init_device_contexts(default_device, num_devices)` when driving multiple GPUs (`init_device_contexts(0, 2)?`); allocations on GPU 0 require explicit peer access (`cuda_core::peer`) or staging before use on GPU 1.

To inspect stream overlap and spot accidental serialization, profile under Nsight Systems:

```bash
nsys profile --trace=cuda cargo oxide run async_mlp
```
