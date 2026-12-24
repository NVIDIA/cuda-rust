# Project: Async MLP Pipeline

This walkthrough traces [`async_mlp`](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide/crates/rustc-codegen-cuda/examples/async_mlp) (`cuda-oxide/crates/rustc-codegen-cuda/examples/async_mlp/`), a single-file multi-kernel pipeline that uploads shared weights once and runs four `GEMM -> MatVec -> ReLU -> D2H` batches concurrently across `cuda-async`'s four-stream pool.

```text
batch [64x64] ──► sgemm_naive(batch, W0) ──► hidden [64x64]
                                                 │
                               matvec_naive(hidden, W1) ──► output [64]
                                                               │
                                                         relu(output) ──► Vec<f32>
```

---

## 1. Crate Manifest (`Cargo.toml`)

All shared host crates (`cuda-core`, `cuda-async`) resolve from the same workspace or git source as `cuda-host` (which enables the `"async"` feature for `*_async_owned` launchers):

```toml
[dependencies]
cuda-device = { path = "../../../cuda-device" }
cuda-host   = { path = "../../../cuda-host", features = ["async"] }
cuda-core   = { path = "../../../../../cuda-core" }
cuda-async  = { path = "../../../../../cuda-async" }
tokio       = { version = "1", features = ["rt", "rt-multi-thread", "macros"] }
```

---

## 2. Device Kernels (`#[cuda_module]`)

`sgemm_naive` uses `DisjointSlice<f32, Runtime2DIndex>` (whose row width `DIM` is bound once on the host via `RowWidthOwned`), while `matvec_naive` and in-place `relu` use 1D `DisjointSlice<f32>`:

```rust
use cuda_async::device_box::DeviceBox;
use cuda_async::device_context::init_device_contexts;
use cuda_async::device_operation::{self, DeviceOperation, Zippable, value};
use cuda_async::zip;
use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, kernel, thread};
use cuda_host::cuda_module;
use std::future::IntoFuture;
use std::sync::Arc;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn sgemm_naive(
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        mut c: DisjointSlice<f32, thread::Runtime2DIndex>,
    ) {
        let row = thread::index_2d_row();
        let col = thread::index_2d_col();
        if let Some(c_idx) = thread::index_2d_runtime(&c) {
            if row < m as usize {
                let (n_sz, k_sz) = (n as usize, k as usize);
                let mut sum = 0.0f32;
                let mut i = 0usize;
                while i < k_sz {
                    sum += a[row * k_sz + i] * b[i * n_sz + col];
                    i += 1;
                }
                if let Some(c_elem) = c.get_mut(c_idx) {
                    *c_elem = alpha * sum + beta * (*c_elem);
                }
            }
        }
    }

    #[kernel]
    pub fn matvec_naive(
        _m: u32,
        n: u32,
        mat: &[f32],
        vec_in: &[f32],
        mut vec_out: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d();
        let row_raw = row.get();
        if let Some(out_elem) = vec_out.get_mut(row) {
            let n_sz = n as usize;
            let mut sum = 0.0f32;
            let mut j = 0usize;
            while j < n_sz {
                sum += mat[row_raw * n_sz + j] * vec_in[j];
                j += 1;
            }
            *out_elem = sum;
        }
    }

    #[kernel]
    pub fn relu(mut data: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        if let Some(elem) = data.get_mut(idx) {
            let val = *elem;
            *elem = if val > 0.0f32 { val } else { 0.0f32 };
        }
    }
}
```

---

## 3. Stream-Aware Memory Helpers (`with_context`)

`ctx.retain(...)` keeps the `Arc<Vec<f32>>` source alive until the stream finishes reading it, and `DeviceBox::from_buffer` converts the allocation for stream-ordered async drop:

```rust
fn h2d(host_data: Vec<f32>) -> impl DeviceOperation<Output = DeviceBox<[f32]>> {
    device_operation::with_context(move |ctx| {
        let host_data = Arc::new(host_data);
        ctx.retain(host_data.clone()).unwrap();
        let buffer =
            unsafe { DeviceBuffer::from_host_async_unchecked(ctx.get_cuda_stream(), &host_data) }
                .unwrap();
        value(DeviceBox::from_buffer(buffer))
    })
}

fn zeros(n: usize) -> impl DeviceOperation<Output = DeviceBox<[f32]>> {
    device_operation::with_context(move |ctx| {
        value(DeviceBox::from_buffer(
            DeviceBuffer::zeroed(ctx.get_cuda_stream(), n).unwrap(),
        ))
    })
}

fn d2h(dev: DeviceBox<[f32]>) -> impl DeviceOperation<Output = Vec<f32>> {
    device_operation::with_context(move |ctx| {
        value(dev.into_buffer().to_host_vec(ctx.get_cuda_stream()).unwrap())
    })
}
```

---

## 4. Concurrent Host Pipeline (`tokio::spawn`)

```rust
const DIM: usize = 64;
const BLOCK: u32 = 16;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_device_contexts(0, 1)?;
    let module = kernels::load_async(0)?;

    let w0_host: Vec<f32> = (0..DIM * DIM).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
    let w1_host: Vec<f32> = (0..DIM).map(|i| ((i % 5) as f32 - 2.0) * 0.01).collect();
    let (w0, w1) = zip!(h2d(w0_host).arc(), h2d(w1_host).arc()).await?;

    let mut handles = Vec::new();
    for batch_idx in 0..4 {
        let (w0, w1, module) = (w0.clone(), w1.clone(), module.clone());
        let batch_data: Vec<f32> = (0..DIM * DIM)
            .map(|i| ((i + batch_idx * 37) % 13) as f32 * 0.1)
            .collect();

        let gemm_cfg = LaunchConfig {
            grid_dim: ((DIM as u32).div_ceil(BLOCK), (DIM as u32).div_ceil(BLOCK), 1),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        };
        let vec_cfg = LaunchConfig::for_num_elems(DIM as u32);

        let pipeline = zip!(h2d(batch_data), zeros(DIM * DIM), zeros(DIM))
            .and_then(
                move |(input, hidden, output): (
                    DeviceBox<[f32]>,
                    DeviceBox<[f32]>,
                    DeviceBox<[f32]>,
                )| {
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
                    .expect("sgemm_naive launch");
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
                    let launch = unsafe {
                        module.matvec_naive_async_owned(
                            vec_cfg, DIM as u32, DIM as u32, hidden, w1, output,
                        )
                    }
                    .expect("matvec_naive launch");
                    launch.and_then(move |(_hidden, _w1, output)| value((output, module)))
                },
            )
            .and_then(move |(output, module): (DeviceBox<[f32]>, kernels::LoadedModule)| {
                unsafe { module.relu_async_owned(vec_cfg, output) }.expect("relu launch")
            })
            .and_then(d2h);

        handles.push(tokio::spawn(pipeline.into_future()));
    }

    for (i, handle) in handles.into_iter().enumerate() {
        let result: Vec<f32> = handle.await.expect("Tokio task panicked")?;
        assert!(result.iter().all(|&v| v >= 0.0));
        println!("Batch {i}: first 4 = {:?} [ReLU OK]", &result[..4]);
    }
    Ok(())
}
```

*(Note: Explicit tuple type annotations on deeply chained `.and_then` closures help `rustc` resolve nested `Zippable` types; importing `Zippable` is also required by `zip!`.)*

---

## 5. Run and Profile

```bash
cargo oxide run async_mlp
nsys profile --trace=cuda cargo oxide run async_mlp
```

For production error handling across spawned tasks instead of `.expect(...)`, use the three-arm `match` pattern in {ref}`Concurrent Execution <concurrent-error-handling>`.
