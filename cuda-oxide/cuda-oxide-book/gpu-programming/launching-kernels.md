# Launching Kernels

`#[cuda_module]` is the standard way to load and launch GPU kernels in cuda-oxide: it embeds the compiled .oxart bundle into your host binary and generates typed Rust methods for every `#[kernel]` inside the module.

```{figure} images/launch-lifecycle.svg
:align: center
:width: 100%

Host launch flow: create a `CudaContext`, load the embedded module once, validate geometry with `prepare_*`, and enqueue the typed launch on a stream.
```

---

## 1. Safe Contracted Launches (#[launch_contract] + PreparedLaunch)

Adding `#[launch_contract(...)]` declares the grid/block rank, exact block shape, and optional buffer-length `requires` invariants that your kernel relies on:

```rust
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod contracted {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        if let Some((out, idx)) = c.get_mut_indexed() {
            let i = idx.get();
            *out = a[i] + b[i];
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    // SAFETY: this binary embeds the artifact compiled from `contracted`.
    let module = unsafe { contracted::load(&ctx)? };

    let a = DeviceBuffer::from_host(&stream, &[1.0f32; 1024])?;
    let b = DeviceBuffer::from_host(&stream, &[2.0f32; 1024])?;
    let mut c = DeviceBuffer::<f32>::zeroed(&stream, 1024)?;

    let prepared = module.prepare_vecadd(LaunchConfig1D::new(4, 256, 0))?;
    module.vecadd(&stream, &prepared, &a, &b, &mut c)?;

    assert_eq!(c.to_host_vec(&stream)?[0], 3.0);
    Ok(())
}
```

- **`prepare_vecadd`** checks block dimensions, SM shared-memory and thread limits, context ownership, and any cluster/cooperative residency limits once on the CPU, returning a reusable `PreparedLaunch<vecadd>` token that cannot be passed to any other kernel.
- **Loading (`contracted::load`)** is the single `unsafe` step on a contracted module: the caller vouches that the embedded artifact matches this module's ABI.
- **Raw escape hatch**: Contracted kernels also generate `vecadd_unchecked(&stream, raw_config, ...)` (`unsafe`) for one-off geometries outside the contract.

---

## 2. Raw Typed Launches (Uncontracted Kernels)

If a kernel omits `#[launch_contract]`, `#[cuda_module]` still type-checks every argument, and the launch method takes a raw `LaunchConfig` inside `unsafe` (because a raw `(grid_dim, block_dim)` tuple does not prove that `Y`/`Z` are inactive for `index_1d()`):

```rust
use cuda_core::LaunchConfig;

// SAFETY: 1D grid/block matches index_1d(), and all buffers hold 1024 elements.
unsafe {
    module.vecadd(&stream, LaunchConfig::for_num_elems(1024), &a, &b, &mut c)?;
}
```

| Kernel Parameter             | Host Argument          | Notes                                             |
|:-----------------------------|:-----------------------|:--------------------------------------------------|
| `&[T]`                       | `&DeviceBuffer<T>`     | Splits into `(ptr, len)`                          |
| `DisjointSlice<T>`           | `&mut DeviceBuffer<T>` | Safe parallel output (`RowWidth` for runtime 2D)  |
| `&mut [T]`                   | `&mut DeviceBuffer<T>` | Requires `#[verify(no_oob_idx, disjoint_writes)]` |
| `T` (`Copy` scalar / struct) | `T` by value           | Passed directly or as one `byval` slot            |

Remember that `Ok(())` from a launch means the kernel was **enqueued** on `stream`, not that it finished executing; synchronize the stream (or call `to_host_vec`) to observe runtime traps or results.

For tuning one generic kernel across multiple block sizes and unroll factors without runtime arguments, see [Compile-Time Kernel Policies](closures-and-generics.md).

---

## 3. LaunchConfig Shapes

```rust
use cuda_core::LaunchConfig;

// 1D helper: 256 threads/block, ceil(N / 256) blocks
let cfg_1d = LaunchConfig::for_num_elems(n as u32);

// Explicit 2D matrix grid with dynamic shared memory
let cfg_2d = LaunchConfig {
    grid_dim: ((cols + 15) / 16, (rows + 15) / 16, 1),
    block_dim: (16, 16, 1),
    shared_mem_bytes: 1024,
};
```

See {ref}`Choosing block size <execution-choosing-block-size>` for occupancy rules of thumb.

---

## 4. Typed Async Launches (cuda-async)

Enabling the `async` feature on `cuda-host` adds `{kernel}_async` (borrowing `&DeviceBuffer` / `&DeviceBox`) and `{kernel}_async_owned` (moving `DeviceBox` ownership for `'static` `tokio::spawn` tasks). Both return a lazy `DeviceOperation` with no stream argument:

```rust
use cuda_async::device_context::init_device_contexts;
use cuda_async::device_operation::DeviceOperation;
use std::future::IntoFuture;

init_device_contexts(0, 1)?;
let module = kernels::load_async(0)?;

// Borrowed form (checked PreparedLaunch is safe here too):
let op = module.vecadd_async(&prepared, &a_dev, &b_dev, &mut c_dev)?;
op.await?; // or op.sync()? without Tokio

// Owned form for spawning across Tokio tasks:
let owned_op = module.vecadd_async_owned(&prepared, a_box, b_box, c_box)?;
let (a_box, b_box, c_box) = tokio::spawn(owned_op.into_future()).await??;
```

See [Async GPU Programming](../async-programming/the-device-operation-model.md) for stream-pool scheduling and `and_then` / `zip!` composition.

---

## 5. Cluster and Cooperative Launches

- **Thread Block Clusters (`#[cluster_launch(x, y, z)]`, sm_90+)**: Emits `.reqnctapercluster` in PTX and submits via `cuLaunchKernelEx` so blocks in a cluster can exchange data through Distributed Shared Memory (`cuda_device::cluster`).
- **Grid-Wide Cooperative Sync (`#[cooperative_launch]`, sm_70+)**: Submits with `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` so every block is co-resident when calling `cuda_device::grid::sync()`. When paired with `#[launch_contract]`, `prepare_*` queries `cuOccupancyMaxActiveClusters` / SM residency and returns `CooperativeGridTooLarge` up front if the grid exceeds single-wave device capacity.

---

## 6. Low-Level Escape Hatch (cuda_launch!) and Artifact Policy

When loading an external sidecar .ptx / .cubin / .ltoir file by name at runtime without a compile-time `#[cuda_module]`, use `load_kernel_module` + `unsafe { cuda_launch! { ... } }`:

```rust
use cuda_host::{cuda_launch, load_kernel_module};

let module = load_kernel_module(&ctx, "vecadd")?;
// SAFETY: argument types/count match `vecadd`, and buffers outlive the stream.
unsafe {
    cuda_launch! {
        kernel: vecadd,
        stream: stream,
        module: module,
        config: LaunchConfig::for_num_elems(1024),
        args: [slice(a), slice(b), slice_mut(c)]
    }?;
}
```

Embedded .oxart bundles load PTX and cubins directly, and invoke libNVVM / nvJitLink using recorded target metadata for NVVM IR and LTOIR payloads (see the {ref}`installation guide <installation-toolkit-driver-compatibility>` if the driver reports PTX version error `222`).

---

## Common Launch Errors

| Driver Error                              | Typical Cause                                  | Fix                                                             |
|:------------------------------------------|:-----------------------------------------------|:----------------------------------------------------------------|
| `CUDA_ERROR_INVALID_VALUE`                | Zero grid/block axis or `> 1024` threads/block | Check `LaunchConfig` dimensions                                 |
| `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`      | Shared memory or per-block registers exceed SM | Lower `shared_mem_bytes` / block size or add `#[launch_bounds]` |
| `CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE` | Grid exceeds single-wave SM residency          | Shrink grid to `active_blocks_per_sm * num_sms`                 |
| `CUDA_ERROR_NO_BINARY_FOR_GPU`            | Cubin/PTX built for incompatible SM            | Rebuild with matching `--arch sm_XX`                            |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`      | Toolkit PTX newer than installed driver (222)  | Upgrade driver or point `CUDA_TOOLKIT_PATH` at 13.0             |
| `CUDA_ERROR_ILLEGAL_INSTRUCTION`          | Kernel hit `trap` (`panic!`, `assert!`, OOB)   | Run `cargo oxide sanitize` or `cargo oxide debug`               |
