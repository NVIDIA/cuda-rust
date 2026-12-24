# Writing Your First Kernel

Let's scaffold a standalone project, write a GPU kernel alongside host code in one Rust file, and run it.

---

## 1. Create and Run a Project

Install `cargo-oxide` if you are working outside the `cuda-oxide` repository:

```bash
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git cargo-oxide
```

Scaffold a new project and verify your environment:

```bash
cargo oxide new my_first_kernel
cd my_first_kernel
cargo oxide doctor
cargo oxide run
```

`cargo oxide new` writes a self-contained project:

```text
my_first_kernel/
├── .cargo/config.toml   # sets RUSTC_BOOTSTRAP = "1" for cargo check / rust-analyzer
├── Cargo.toml           # git dependencies on cuda-device, cuda-host, cuda-core
├── README.md            # quick-start commands
├── .gitignore           # ignores target/ and generated device artifacts
├── rust-toolchain.toml  # pins stable Rust 1.99.1 + required components
└── src/main.rs          # GPU kernel and host main() in one file
```

Running `cargo oxide run` compiles both halves and prints `PASSED: all 1024 elements correct`.

---

## 2. Anatomy of a Single-Source Program

Here is that template with one addition: element-wise addition factored into a plain Rust helper `add(a, b)`:

```rust
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

/// Plain Rust helper: no attribute needed.
/// The compiler discovers it automatically because `vecadd` calls it.
fn add(a: f32, b: f32) -> f32 {
    a + b
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(c_elem) = c.get_mut(idx) {
            *c_elem = add(a[i], b[i]);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    const N: usize = 1024;
    let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();

    let a_dev = DeviceBuffer::from_host(&stream, &a_host)?;
    let b_dev = DeviceBuffer::from_host(&stream, &b_host)?;
    let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    // SAFETY: this package owns the embedded device bundle for `kernels`.
    let module = unsafe { kernels::load(&ctx)? };
    let prepared = module.prepare_vecadd(LaunchConfig1D::new((N as u32).div_ceil(256), 256, 0))?;
    module.vecadd(&stream, &prepared, &a_dev, &b_dev, &mut c_dev)?;

    let c_host = c_dev.to_host_vec(&stream)?;
    let errors = (0..N)
        .filter(|&i| (c_host[i] - (a_host[i] + b_host[i])).abs() > 1e-5)
        .count();
    assert_eq!(errors, 0);
    println!("PASSED: all {N} elements correct");
    Ok(())
}
```

How each piece works:

- **Single-source build**: One `cargo oxide` command compiles `kernels` to GPU code, embeds the device bundle into the host executable, and compiles `main` through standard LLVM.
- **`#[kernel]`**: Marks a GPU entry point (PTX `.entry`). Its body never runs on the CPU.
- **Auto-discovered helpers**: `add` needs no attribute. Starting from each `#[kernel]`, the backend walks the call graph and compiles every reachable function for the GPU. (`#[device]` is only needed for standalone device libraries without a kernel, cross-crate exports, or `extern "C"` LTOIR FFI.)
- **`#[cuda_module]` and `#[launch_contract]`**: Generates `kernels::load(&ctx)`, `module.prepare_vecadd(...)`, and `module.vecadd(...)`. Because `#[launch_contract]` declares a 1D launch with 256 threads per block, `prepare_vecadd` checks the geometry once and hands back a branded `PreparedLaunch<vecadd>` so the launch call itself is safe. (Loading remains `unsafe` because the caller vouches that the embedded bundle belongs to this module.)
- **Transparent ABI**: Slices (`&[f32]`, `DisjointSlice<f32>`) cross the host/device boundary as `(ptr, len)` pairs and are reassembled at kernel entry. By-value structs and closures pass as a single `byval` `.param` using `rustc`'s exact field offsets, so `#[repr(C)]` is not required.

---

## 3. Going Async (`cargo oxide new --async`)

For multi-stream pipelines or Tokio services, pass `--async` when scaffolding:

```bash
cargo oxide new my_async_kernel --async
cd my_async_kernel
cargo oxide run
```

This adds `cuda-async` and `tokio`, keeping the kernel identical while switching host orchestration to lazy `DeviceOperation` values:

```rust
use cuda_async::device_context::{init_device_contexts, with_cuda_context};
use cuda_async::device_operation::DeviceOperation;
use cuda_core::LaunchConfig;
use cuda_device::{DisjointSlice, kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let idx_raw = idx.get();
        if let Some(c_elem) = c.get_mut(idx) {
            *c_elem = a[idx_raw] + b[idx_raw];
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cuda_async::device_box::DeviceBox;
    use cuda_core::memory::{malloc_async, memcpy_dtoh_async, memcpy_htod_async};
    use std::mem;

    init_device_contexts(0, 1)?;
    let module = kernels::load_async(0)?;

    const N: usize = 1024;
    let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();

    let (a_dev, b_dev, mut c_dev) = with_cuda_context(0, |ctx| {
        let stream = ctx.default_stream();
        let num_bytes = N * mem::size_of::<f32>();
        unsafe {
            let a = malloc_async(stream.cu_stream(), num_bytes).unwrap();
            let b = malloc_async(stream.cu_stream(), num_bytes).unwrap();
            let c = malloc_async(stream.cu_stream(), num_bytes).unwrap();
            memcpy_htod_async(a, a_host.as_ptr(), num_bytes, stream.cu_stream()).unwrap();
            memcpy_htod_async(b, b_host.as_ptr(), num_bytes, stream.cu_stream()).unwrap();
            stream.synchronize().unwrap();
            (
                DeviceBox::<[f32]>::from_raw_parts(a, N, stream.clone()),
                DeviceBox::<[f32]>::from_raw_parts(b, N, stream.clone()),
                DeviceBox::<[f32]>::from_raw_parts(c, N, stream.clone()),
            )
        }
    })?;

    // SAFETY: 1D launch and `vecadd` guards its index against `c`'s length.
    unsafe {
        module.vecadd_async(
            LaunchConfig::for_num_elems(N as u32),
            &a_dev,
            &b_dev,
            &mut c_dev,
        )
    }?
    .await?;

    let mut c_host = vec![0.0f32; N];
    with_cuda_context(0, |ctx| {
        let stream = ctx.default_stream();
        unsafe {
            memcpy_dtoh_async(
                c_host.as_mut_ptr(),
                c_dev.cu_deviceptr(),
                N * mem::size_of::<f32>(),
                stream.cu_stream(),
            )
            .unwrap();
            stream.synchronize().unwrap();
        }
    })?;

    let errors = (0..N)
        .filter(|&i| (c_host[i] - (a_host[i] + b_host[i])).abs() > 1e-5)
        .count();
    assert_eq!(errors, 0);
    println!("PASSED: all {N} elements correct");
    Ok(())
}
```

What changes on the async path:

| Piece                        | Sync (`cuda-core`)          | Async (`cuda-async`)                        |
|:-----------------------------|:----------------------------|:--------------------------------------------|
| **Stream selection**         | Explicit `&stream` argument | Lazy `DeviceOperation`; pool picks stream   |
| **Device buffer**            | `DeviceBuffer<T>`           | `DeviceBox<T>` (`cuMemFreeAsync` on drop)   |
| **Completion**               | `stream.synchronize()`      | `.sync()` (blocking) or `.await` (Tokio)    |
| **Multi-stage composition**  | Sequential host calls       | `.and_then(...)` and `zip!(...)`            |

See [Async GPU Programming](../async-programming/the-device-operation-model.md) and `cargo oxide run async_mlp` for multi-kernel pipelines.
