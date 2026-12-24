# Overlapping Transfers and Compute

Pageable host `Vec<T>` memory forces the CUDA driver to stage data through an internal bounce buffer before DMA, limiting overlap with kernel execution. `PinnedHostBuffer<T>` allocates page-locked host memory so copy engines can transfer chunks on non-default streams while SMs compute on earlier chunks.

Run the complete benchmark (`crates/rustc-codegen-cuda/examples/pinned_overlap`) with:

```bash
cargo oxide run pinned_overlap
```

---

## Sync vs. Async Pinned Copies

- **Blocking helper (`copy_to_pinned_host` / `copy_from_pinned_host`)**: Synchronizes `stream` before returning so `host` is immediately safe to read or reuse:
  ```rust
  device.copy_to_pinned_host(&stream, &mut host)?;
  ```
- **In-flight helper (`copy_to_pinned_host_async` / `copy_from_pinned_host_async`)**: Enqueues DMA without synchronizing. The caller (`unsafe`) must keep both buffers alive and unmutated until a stream event or sync confirms completion:
  ```rust
  // SAFETY: `host` and `device` stay live and untouched until `done` completes.
  unsafe { device.copy_to_pinned_host_async(&stream, &mut host)? };
  let done = stream.record_event(None)?;
  ```

Pre-allocate `DeviceBuffer`s once outside your loop (`DeviceBuffer::from_pinned_host` still performs a synchronous `cuMemAlloc` before copying).

---

## Three-Slot Ring Pipeline

```text
stream 0: [H2D 0] -> [kernel 0] -> [D2H 0] -> [H2D 3] -> [kernel 3] -> ...
stream 1:        [H2D 1] -> [kernel 1] -> [D2H 1] -> [H2D 4] -> ...
stream 2:               [H2D 2] -> [kernel 2] -> [D2H 2] -> ...
```

Each slot owns one non-blocking `CudaStream`, one persistent `DeviceBuffer`, one `PinnedHostBuffer`, and an optional completion event. Before reusing `slot`, the host waits on `completions[slot]` (`event.synchronize()?`), reads out the finished chunk, refills `stagers[slot]`, and enqueues the next round:

```rust
// SAFETY: slot buffers are idle after waiting on the previous completion event.
unsafe {
    devices[slot].copy_from_pinned_host_async(&streams[slot], &stagers[slot])?;
    module.increment(&streams[slot], config, &mut devices[slot])?;
    devices[slot].copy_to_pinned_host_async(&streams[slot], &mut stagers[slot])?;
}
completions[slot] = Some(streams[slot].record_event(None)?);
```

On an RTX 4090 (`sm_89`) over eight 32 MiB chunks (including host staging copies and event waits), rotating three pinned slots cuts end-to-end wall time from **175.0 ms** (serialized pageable) down to **99.3 ms** (**1.76x**). Because page-locked memory reduces OS pageable RAM, reuse a small ring (2-4 slots) rather than pinning entire datasets.
