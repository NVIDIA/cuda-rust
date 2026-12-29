# API Quick Reference

Condensed cheat sheet for the cuda-device, `cuda-host`, cuda-core, and cuda-async crates. Run `cargo doc --no-deps --open` inside cuda-oxide/ (or at the repository root for cuda-core and cuda-async) for full rustdoc.

---

## Attributes and Macros

### Module, Kernel, Loop, and Verification Attributes

```rust
use cuda_device::{
    DisjointSlice, cluster_launch, cooperative_launch, device, grid, kernel, launch_bounds,
    launch_contract, thread, verify,
};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn scaled(mut data: DisjointSlice<f32>, factor: f32) {
        if let Some((slot, _idx)) = data.get_mut_indexed() {
            let mut acc = *slot;
            #[unroll(4)]
            while acc < 16.0 {
                acc += factor;
            }
            *slot = acc;
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    #[verify(no_oob_idx(data), disjoint_writes(data))]
    pub fn verified_slice(data: &mut [f32]) {
        let idx = (thread::blockIdx_x() as usize) * 256 + (thread::threadIdx_x() as usize);
        if idx < data.len() {
            data[idx] *= 2.0;
        }
    }

    #[kernel]
    #[cluster_launch(4, 1, 1)]
    pub fn cluster_kernel(mut out: DisjointSlice<u32>) {
        let _ = out.get_mut_indexed();
    }

    #[kernel]
    #[cooperative_launch]
    pub fn grid_sync_kernel(mut out: DisjointSlice<u32>) {
        grid::sync();
        let _ = out.get_mut_indexed();
    }
}

#[device]
pub fn sqr(x: f32) -> f32 {
    x * x
}
```

| Attribute                                    | Purpose                                                              |
|:---------------------------------------------|:---------------------------------------------------------------------|
| `#[cuda_module]`                             | Embeds the .oxart bundle and generates typed `load` + launchers      |
| `#[kernel]`                                  | Marks a GPU entry point (`.entry` in PTX; returns `()`)              |
| `#[kernel(unchecked_indexing)]`              | Unsafe opt-out removing slice and `SharedArray` bounds checks        |
| `#[device]`                                  | Marks standalone/cross-crate helpers or `extern "C"` FFI blocks      |
| `#[launch_contract(...)]`                    | Declares `domain`, `block`, and `requires` for safe `PreparedLaunch` |
| `#[verify(...)]`                             | Preview: proves bounds, race freedom, barriers, & TMEM in Lean 4     |
| `#[launch_bounds(max_threads, min_blocks)]`  | Emits `.maxntid` (or `.reqntid` with contract) and `.minnctapersm`   |
| `#[grid_constant]`                           | Passes an immutable `&T` parameter by value with a shared address    |
| `#[constant]`                                | Places `ConstantMemory<T>` in constant cache + generates `set_*`     |
| `#[cluster_launch(x, y, z)]`                 | Declares cluster dimensions (`.reqnctapercluster`, sm_90+)           |
| `#[cooperative_launch]`                      | Submits via `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` for `grid::sync()`     |
| `#[tile_export(...)]`                        | Exports a Rust function into a cuTile .tilelib (`tilelib` CLI)       |
| `#[unroll]` / `#[unroll(N)]` / `#[nounroll]` | Full unroll, partial `N`x unroll, or keep rolled through ptxas       |

### Debug and Inline PTX Macros

```rust
use cuda_device::{gpu_assert, gpu_printf, ptx_asm};

gpu_printf!("thread {}: val = {}\n", idx, val);
gpu_assert!(val.is_finite());
gpu_assert!(val >= 0.0, "expected non-negative value");

let doubled: u32;
unsafe {
    ptx_asm!("add.u32 %0, %1, %1;", out("=r") doubled, in("r") x, options(register_only));
}
```

| Macro                              | Behavior                                                             |
|:-----------------------------------|:---------------------------------------------------------------------|
| `gpu_printf!(fmt, args...)`        | Device formatted print via CUDA `vprintf` (flushes on host sync)     |
| `gpu_assert!(cond)`                | Traps immediately (`CUDA_ERROR_ILLEGAL_INSTRUCTION`) if false        |
| `gpu_assert!(cond, "literal msg")` | Reports file/line + message via `__assertfail` (`CUDA_ERROR_ASSERT`) |
| `ptx_asm!(...)`                    | Unsafe inline PTX (`clobber("memory")`, `options(register_only)`)    |

---

## Thread Indexing and Safe Writes

```rust
use cuda_device::thread;

let idx     = thread::index_1d();                       // ThreadIndex<'_, Index1D>
let idx2d   = thread::index_2d::<128>();                // Option<ThreadIndex<'_, Index2D<128>>>
let idx2d_r = thread::index_2d_runtime(&out);           // Option<ThreadIndex<'_, Runtime2DIndex>>
let idx32   = thread::index_1d_u32(launch_context);     // ThreadIndex32<'_>
let pos32   = thread::coord_2d_u32(launch_context);     // ThreadCoord2D32<'_>

let tid_x  = thread::threadIdx_x();                     // u32
let bid_x  = thread::blockIdx_x();                      // u32
let bdim_x = thread::blockDim_x();                      // u32
```

| Function                                          | Returns                                   | Role                                       |
|:--------------------------------------------------|:------------------------------------------|:-------------------------------------------|
| `thread::index_1d()`                              | `ThreadIndex<'_, Index1D>`                | Unique 1D index (`Y = Z = 1`)              |
| `thread::index_2d::<S>()`                         | `Option<ThreadIndex<'_, Index2D<S>>>`     | Compile-time 2D row-stride witness         |
| `thread::index_2d_runtime(&slice)`                | `Option<ThreadIndex<'_, Runtime2DIndex>>` | Host-bound runtime row-width witness       |
| `thread::index_1d_u32(lc)`                        | `ThreadIndex32<'_>`                       | 32-bit 1D witness (`coordinates = u32`)    |
| `thread::coord_2d_u32(lc)`                        | `ThreadCoord2D32<'_>`                     | 32-bit 2D coordinate (`coordinates = u32`) |
| `thread::index_2d_{row,col}()`                    | `usize`                                   | Plain 2D row or column index for math      |
| `thread::{threadIdx,blockIdx,blockDim}_{x,y,z}()` | `u32`                                     | Raw hardware coordinate registers          |

### DisjointSlice<T, IndexSpace>

| Method                 | Signature                                     | Description                                  |
|:-----------------------|:----------------------------------------------|:---------------------------------------------|
| `get_mut_indexed()`    | `() -> Option<(&mut T, ThreadIndex<'_, IS>)>` | Mints `Index1D` / `Index2D<S>` witness + ref |
| `get_mut(idx)`         | `(ThreadIndex<'_, IS>) -> Option<&mut T>`     | Bounds-checked mutable slot for `idx`        |
| `tile_thread32(idx32)` | `(ThreadIndex32<'_>) -> Option<...>`          | Checks a fixed `LinearTiles<N>` tile once    |
| `tile_2d32(coord)`     | `(ThreadCoord2D32<'_>) -> Option<...>`        | Checks a `RowMajorTiles<R, C, S>` tile once  |
| `get_unchecked_mut(i)` | `unsafe (usize) -> &mut T`                    | Unchecked mutable slot access                |
| `len()`                | `() -> usize`                                 | Element count                                |

See {ref}`Check a tile once <check-a-tile-once>` and [The Safety Model](../gpu-safety/the-safety-model.md).

---

## Shared Memory and Barriers

```rust
use cuda_device::{DisjointSlice, DynamicSharedArray, SharedArray, kernel, thread};

#[kernel]
pub fn static_smem(data: &[f32], mut out: DisjointSlice<f32>) {
    static mut TILE: SharedArray<f32, 256> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    unsafe { TILE[tid] = data[thread::index_1d().get()]; }
    thread::sync_threads();
    if let Some((slot, _)) = out.get_mut_indexed() {
        *slot = unsafe { TILE[tid] };
    }
}

#[kernel]
pub fn dynamic_smem(data: &[f32]) {
    let buf: *mut f32 = DynamicSharedArray::<f32>::get();
    let second_half: *mut f32 = DynamicSharedArray::<f32>::offset(1024);
    let _ = (data, buf, second_half);
}
```

| Type / Function                               | Description                                                                  |
|:----------------------------------------------|:-----------------------------------------------------------------------------|
| `SharedArray<T, N, ALIGN = 0>`                | Static per-block shared array (`ALIGN = 128` for TMA; safe with `#[verify]`) |
| `DynamicSharedArray::<T, ALIGN = 16>::get()`  | Typed `*mut T` to launch-sized `shared_mem_bytes` pool                       |
| `DynamicSharedArray::<T, ALIGN>::offset(b)`   | Typed `*mut T` at byte offset `b` inside the dynamic pool                    |
| `thread::sync_threads()`                      | Block-wide barrier (`bar.sync 0`)                                            |
| `TmaBarrierHandle<Uninit>` / `ManagedBarrier` | Typestate Hopper+ mbarrier (`Uninit -> Ready -> Invalidated`)                |

---

## Warp Collectives, Vector Views, and Atomics

### cuda_device::warp

| Function                                          | Description                                                  |
|:--------------------------------------------------|:-------------------------------------------------------------|
| `warp::lane_id()` / `warp::warp_id()`             | Lane 0..31 (`%laneid`); `threadIdx.x / 32` (1D)              |
| `warp::shuffle_{xor,down,up}(val, d)` + `shuffle` | Full-warp shuffles (`u32`, `_f32`, `_f64`, `_u64`, `*_sync`) |
| `warp::{all,any,ballot,popc}(pred)`               | Warp-wide boolean votes and lane bitmasks                    |
| `reduce_{sum,max,min}_{f32,f64}(val)`             | 32-lane butterfly reductions (`_partial` for tails)          |
| `warp::redux_sync_{add,min_u32,max_i32}(mask, v)` | Single-instruction sm_80+ integer (sm_100a `f32`) reductions |

### Vectorized Views, Conversions, and Fast Math

| Module                        | Key Items                                                                                   |
|:------------------------------|:--------------------------------------------------------------------------------------------|
| `cuda_device::vector`         | `F32x2`, `F32x4`, `F64x2`, `U32x2`, `U32x4`, `U16x4`, `U16x8`, `as_vectors`                 |
| `cuda_device::convert`        | `bf16_to_f32`, `f32_to_bf16_rne`, `cvt_f32x2_{bf16x2,f16x2}`, `cvt_{bf16x2,f16x2}_f32`      |
| `cuda_device::{f16x2,bf16x2}` | Packed 2-way half/bfloat16 `fma`, `add`, `sub`, `mul`                                       |
| `cuda_device::float`          | `ex2_approx_f32`, `lg2_approx_f32`, `rsqrt_approx_f32`, `sin_approx_f32`, `tanh_approx_f32` |

### Scoped Atomics (cuda_device::atomic)

| Scope      | Types (21 total across 3 scopes x 7 widths) | PTX Scope |
|:-----------|:--------------------------------------------|:----------|
| **Block**  | `BlockAtomic{U32,I32,U64,I64,F16,F32,F64}`  | `.cta`    |
| **Device** | `DeviceAtomic{U32,I32,U64,I64,F16,F32,F64}` | `.gpu`    |
| **System** | `SystemAtomic{U32,I32,U64,I64,F16,F32,F64}` | `.sys`    |

`core::sync::atomic` integers, `AtomicBool`, and `AtomicPtr<T>` also compile on device (defaulting to `.sys` scope).

---

## Hopper & Blackwell Accelerators (sm_90+ / sm_100a)

| Module                 | Key Items                                                                            |
|:-----------------------|:-------------------------------------------------------------------------------------|
| `cuda_device::tma`     | `TmaDescriptor`, `cp_async_bulk_tensor_{1..5}d_{g2s,g2s_cta,s2g}`, multicast         |
| `cuda_device::cluster` | `block_rank()`, `cluster_size()`, `cluster_sync()`, `map_shared_rank()`              |
| `cuda_device::wmma`    | `ldmatrix_*`, `movmatrix`, `mma_m16n8k16_*`, `mma_m16n8k64_mxf4_*` (sm_120a)         |
| `cuda_device::wgmma`   | `make_smem_desc`, `wgmma_fence`, `wgmma_mma_m64n{64,128}k16_*`, `wgmma_wait_group`   |
| `cuda_device::tcgen05` | `TmemGuard`, `tcgen05_alloc`, `tcgen05_mma_*` (`_cg2`), `tcgen05_ld_*`, `stmatrix_*` |
| `cuda_device::clc`     | Hardware Cluster Launch Control (sm_100+ persistent work-stealing)                   |
| `cuda_device::debug`   | `clock64()`, `trap()`, `breakpoint()`, `prof_trigger::<N>()`                         |

---

## Host APIs (cuda-core, cuda-host, cuda-async)

```rust
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};

let ctx = CudaContext::new(0)?;
let stream = ctx.default_stream();
let a = DeviceBuffer::from_host(&stream, &host_a)?;
let mut c = DeviceBuffer::<f32>::zeroed(&stream, n)?;

// SAFETY: this package owns the embedded bundle for `kernels`.
let module = unsafe { kernels::load(&ctx)? };
let prepared = module.prepare_vecadd(LaunchConfig1D::new((n as u32).div_ceil(256), 256, 0))?;
module.vecadd(&stream, &prepared, &a, &mut c)?;
```

| Host Surface                             | Purpose                                                                                                                  |
|:-----------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|
| `CudaContext`, `CudaStream`              | GPU context, ordered streams (`fork`, `join`, `record_event`)                                                            |
| `DeviceBuffer<T>`, `PinnedHostBuffer<T>` | Sync-freed device buffers and page-locked DMA staging buffers                                                            |
| `DeviceBox<T>`, `DeviceOperation`        | Async-freed buffers and lazy stream-pool graphs (`and_then`, `zip!`)                                                     |
| `LaunchConfig1D/2D/3D` + `prepare_*`     | Safe contract-checked launch (`LaunchConfig` for raw `unsafe`)                                                           |
| `cuda_core::vmm` & `cuda_core::peer`     | Virtual address reservation/mapping and multi-GPU peer access                                                            |
| `cuda_host::KernelFamily`                | Validated CPU dispatch across AOT-compiled kernel variants                                                               |
| `cuda_device::config::Policy`            | Zero-sized compile-time specialization traits (see [Closures and Generics](../gpu-programming/closures-and-generics.md)) |
