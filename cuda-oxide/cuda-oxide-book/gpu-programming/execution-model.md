# The CUDA Execution Model

Every CUDA kernel launch runs across a hierarchy of **threads**, **warps**, **blocks**, and a **grid**. This chapter shows how that hardware model works and how cuda-oxide exposes each level in Rust.

:::{seealso}
[CUDA Programming Guide: Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/#programming-model) for NVIDIA's hardware specification.
:::

---

## Threads, Warps, Blocks, and Grids

| Level     | What It Is                             | Size                           | Key Property                                    |
|:----------|:---------------------------------------|:-------------------------------|:------------------------------------------------|
| **Grid**  | All blocks launched by one kernel call | Up to $2^{31} - 1$ blocks/axis | Blocks execute independently (unless clustered) |
| **Block** | Cooperating group of threads           | Up to 1,024 threads            | Shares fast on-chip `SharedArray` SRAM          |
| **Warp**  | 32 consecutive threads inside a block  | Always 32 lanes                | Executes instructions in lockstep (SIMT)        |

You specify the **grid dimensions** (blocks per grid) and **block dimensions** (threads per block) at launch; the hardware automatically groups every 32 consecutive threads into warps.

```{figure} images/simt-thread-hierarchy.svg
:align: center
:width: 100%

A 2x2 grid of thread blocks, each holding 256 threads arranged as 8 warps of 32 lanes, alongside their cuda-oxide accessors.
```

---

## Thread Indexing in cuda-oxide

Inside a kernel, each thread computes which element(s) it owns using `cuda_device::thread`:

```rust
use cuda_device::{DisjointSlice, kernel, thread};

#[kernel]
pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
    let idx = thread::index_1d();
    let i = idx.get();
    if let Some(c_elem) = c.get_mut(idx) {
        *c_elem = a[i] + b[i];
    }
}
```

| `cuda-oxide` API        | CUDA C++ Equivalent                     | Returns                          |
|:------------------------|:----------------------------------------|:---------------------------------|
| `thread::index_1d()`    | `blockIdx.x * blockDim.x + threadIdx.x` | Typed 1D `ThreadIndex` witness   |
| `thread::threadIdx_x()` | `threadIdx.x`                           | Thread position within its block |
| `thread::blockIdx_x()`  | `blockIdx.x`                            | Block position within the grid   |
| `thread::blockDim_x()`  | `blockDim.x`                            | Threads per block along X        |

`thread::index_1d()` maps threads to distinct elements when grid and block `Y` and `Z` dimensions are 1 (proved on the host by a `domain = 1` `PreparedLaunch`). For 2D and 3D kernels, combine the `_x()`, `_y()`, and `_z()` accessors, or use `thread::index_2d::<STRIDE>()` / `thread::index_2d_runtime(&slice)`.

---

## Warps and Branch Divergence

All 32 lanes of a warp share one instruction counter (**SIMT**: Single Instruction, Multiple Thread). When all 32 lanes take the same branch, the warp runs at full throughput; when lanes split across `if` / `else` arms (**branch divergence**), the hardware masks off inactive lanes, executes each taken path in turn, and reconverges:

```{figure} images/simt-warp-execution.svg
:align: center
:width: 100%

Left: uniform control flow executes in one pass across all 32 lanes. Right: odd/even branch divergence serializes the two arms before reconverging.
```

- **Warp-uniform branches are free**: Conditions like `if warp::warp_id() == 0` or `if block_idx < limit` evaluate identically across all 32 lanes of a warp.
- **Boundary guards only diverge in the tail warp**: In `if i < n`, every full interior warp takes the `true` path together; only the final partial warp masks off out-of-range lanes.
- **Avoid lane-alternating branches in hot loops**: Patterns like `if thread::threadIdx_x() % 2 == 0` split every warp in half on every iteration.

---

## SM Scheduling and Occupancy

The GPU hardware scheduler assigns thread blocks to **Streaming Multiprocessors (SMs)** as resources free up. Blocks run in any order, so launching far more blocks than the GPU has SMs is normal and lets the same kernel scale from a laptop GPU to a datacenter GPU:

```{figure} images/simt-hardware-mapping.svg
:align: center
:width: 100%

Eight thread blocks scheduled across four SMs; queued blocks launch automatically as earlier blocks finish and release registers and shared memory.
```

How many blocks can reside on one SM at the same time (**occupancy**) is bounded by whichever SM pool fills up first:

| SM Resource      | Typical Cap (Ampere / Blackwell) | Controlled By                      |
|:-----------------|:---------------------------------|:-----------------------------------|
| Resident threads | 1,536 to 2,048 per SM            | `block_dim`                        |
| 32-bit registers | 65,536 per SM                    | Kernel register usage              |
| Shared memory    | Up to 164-228 KB per SM          | `SharedArray` / `shared_mem_bytes` |
| Resident blocks  | 16 to 32 per SM                  | Grid & block dimensions            |

---

## Launch Configuration and Tail Bounds

On the host, `LaunchConfig1D` (with `#[launch_contract]`) or raw `LaunchConfig` sets grid and block sizes:

```rust
use cuda_core::{LaunchConfig, LaunchConfig1D};

// Contract-checked 1D config: ceil(N / 256) blocks of 256 threads, 0 dynamic smem
let cfg_checked = LaunchConfig1D::new((n as u32).div_ceil(256), 256, 0);

// Or raw 1D/2D config (requires an `unsafe` launch call)
let cfg_raw = LaunchConfig::for_num_elems(n as u32);
```

(execution-choosing-block-size)=

### Choosing block size

- **256 threads** (8 warps) is a solid default for elementwise and reduction kernels, balancing SM occupancy against per-thread register budget.
- **Keep block sizes a multiple of 32** (such as 128, 256, or 512) so every allocated warp is full.
- **Guard the rounded-up tail**: Because `div_ceil(256)` rounds the grid up to a whole block, trailing threads in the last block have `idx >= n`. `DisjointSlice::get_mut(idx)` returns `None` for those threads automatically so they exit cleanly without writing out of bounds.
