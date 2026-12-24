# cuda-oxide vs. CUDA C++

If you already know CUDA C++, cuda-oxide maps directly onto the same SIMT execution and hardware model. You still choose grid/block dimensions, shared-memory tiles, warp shuffles, TMA descriptors, and Tensor Core instructions; what changes is single-source Cargo builds, RAII host memory, and compile-time safety guarantees.

---

## Side-by-Side Cheat Sheet

| Concept                   | CUDA C++ (nvcc)                                    | cuda-oxide (Rust)                                                    |
|:--------------------------|:---------------------------------------------------|:---------------------------------------------------------------------|
| **Source & build**        | `.cu` / `.cuh` + nvcc / CMake                      | Single `.rs` file + `cargo oxide build` / `run`                      |
| **Kernel entry**          | `__global__ void k(...)`                           | `#[kernel] pub fn k(...)` inside `#[cuda_module]`                    |
| **Device helper**         | `__device__ float f(float x)`                      | Plain `fn f(x: f32) -> f32` (auto-discovered; `#[device]` for FFI)   |
| **Thread / block IDs**    | `threadIdx.x`, `blockIdx.x`, `blockDim.x`          | `thread::threadIdx_x()`, `blockIdx_x()`, `blockDim_x()`              |
| **Global 1D index**       | `blockIdx.x * blockDim.x + threadIdx.x`            | `thread::index_1d()` (typed `ThreadIndex` witness)                   |
| **Read-only buffer**      | `const float* __restrict__ a, size_t n`            | `a: &[f32]` (borrow-checked non-aliasing + length included)          |
| **Parallel output**       | `float* c` (unchecked raw pointer)                 | `mut c: DisjointSlice<f32>` (or `&mut [f32]` with `#[verify]`)       |
| **Static shared memory**  | `__shared__ float tile[256];`                      | `static mut TILE: SharedArray<f32, 256> = SharedArray::UNINIT;`      |
| **Dynamic shared memory** | `extern __shared__ float smem[];`                  | `let smem = DynamicSharedArray::<f32>::get();`                       |
| **Constant memory**       | `__constant__ float scale;` + `cudaMemcpyToSymbol` | `#[constant] static SCALE: ConstantMemory<f32>` + `module.set_scale` |
| **Grid-constant arg**     | `const __grid_constant__ CUtensorMap map`          | `#[grid_constant] map: &TmaDescriptor`                               |
| **Block barrier**         | `__syncthreads()`                                  | `thread::sync_threads()`                                             |
| **Warp shuffle / vote**   | `__shfl_xor_sync(0xffffffff, val, mask)`           | `warp::shuffle_xor_f32(val, mask)` / `warp::ballot(pred)`            |
| **Occupancy bounds**      | `__launch_bounds__(256, 2)`                        | `#[launch_bounds(256, 2)]`                                           |
| **Loop unrolling**        | `#pragma unroll 4` / `#pragma unroll 1`            | `#[unroll(4)]` / `#[unroll]` / `#[nounroll]`                         |
| **Kernel launch**         | `k<<<grid, block, smem, stream>>>(a, b, c, n)`     | `module.k(&stream, &prepared, &a, &b, &mut c)?`                      |
| **Device allocation**     | `cudaMalloc` + manual `cudaFree`                   | `DeviceBuffer<T>` (`cuMemFree` on drop) / `DeviceBox<T>` (async)     |
| **Device print / assert** | `printf(...)` / `assert(cond)`                     | `gpu_printf!(...)` / `gpu_assert!(cond, "msg")`                      |
| **Inline PTX**            | `asm volatile("..." : "=r"(y) : "r"(x));`          | `unsafe { ptx_asm!("...", out("=r") y, in("r") x); }`                |

---

## Side-by-Side Example: Vector Add

**CUDA C++ (`vecadd.cu`)**:

```cuda
__global__ __launch_bounds__(256)
void vecadd(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
// Host: cudaMalloc x3, cudaMemcpy x2, vecadd<<<(n+255)/256, 256>>>(...), cudaMemcpy, cudaFree x3
```

**cuda-oxide (`src/main.rs`)**:

```rust
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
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
```

---

## Four Practical Differences to Keep in Mind

1. **Bounds checks are on by default (and erasable when proved)**: In CUDA C++, `a[i]` is unchecked pointer arithmetic. In cuda-oxide, `a[i]` and `TILE[i]` trap if out of bounds unless you hoist the check with [`MatrixView32` / `LinearTiles`](../gpu-safety/bounds-checks.md), prove it in Lean 4 with [`#[verify(no_oob_idx(...))]`](../gpu-safety/verified-kernels.md), or explicitly opt out with `#[kernel(unchecked_indexing)]`.
2. **Host resource leaks disappear via RAII**: `DeviceBuffer`, `PinnedHostBuffer`, `CudaStream`, `CudaGraph`, and VMM handles release their driver resources on `Drop`, while `DeviceBox<T>` frees asynchronously via `cuMemFreeAsync` without stalling concurrent streams.
3. **Generics and closures instead of preprocessor macros**: Generic kernels (`pub fn scale<T: Copy + Mul<Output = T>>(...)`), `Fn` closures with captures, and zero-sized `Policy` traits monomorphize cleanly across crates without C++ header templates.
4. **No `#[repr(C)]` tax on structs**: Because both host and device code are compiled by the same rustc invocation, cuda-oxide queries rustc for exact byte offsets and reproduces `#[repr(Rust)]` struct and enum layouts automatically.
