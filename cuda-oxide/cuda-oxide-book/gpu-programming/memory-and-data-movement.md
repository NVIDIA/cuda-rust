# Memory and Data Movement

GPUs have a multi-tier memory hierarchy separate from host DRAM. Choosing the right buffer type on the host and the right memory space inside the kernel determines most of a CUDA program's throughput.

---

## The GPU Memory Hierarchy

| Tier                     | Scope            | Typical Size       | Latency     | cuda-oxide Surface                  |
|:-------------------------|:-----------------|:-------------------|:------------|:------------------------------------|
| **Registers**            | Per thread       | Up to 255 x 32-bit | ~1 cycle    | Local variables                     |
| **Shared Memory**        | Per block        | 48-228 KB / SM     | ~5 cycles   | `SharedArray`, `DynamicSharedArray` |
| **Tensor Memory (TMEM)** | Per SM (sm_100a) | 256 KB / SM        | Tensor Core | `TmemGuard` / tcgen05               |
| **Constant Memory**      | Grid-wide        | 64 KB (read-only)  | Broadcast   | `#[constant]` + `ConstantMemory<T>` |
| **L1 / L2 Cache**        | SM / Chip        | Up to 50+ MB L2    | ~30 cycles  | Hardware-managed                    |
| **Global Memory (HBM)**  | Grid-wide        | 16-192 GB          | ~400 cycles | `DeviceBuffer<T>`, `DeviceBox<T>`   |

```{figure} images/memory-hierarchy.svg
:align: center
:width: 100%

CUDA memory tiers from fastest per-thread registers to high-capacity global HBM, alongside their cuda-oxide types.
```

---

## Contexts and Streams

A **`CudaContext`** binds to a GPU ordinal and owns its loaded modules, streams, and allocations. A **`CudaStream`** is an ordered FIFO queue: operations on the **same** stream run strictly in order, while operations on **different** non-blocking streams can overlap concurrently and synchronize via CUDA events (`fork` / `join`):

```rust
use cuda_core::CudaContext;

let ctx = CudaContext::new(0)?;
let stream = ctx.default_stream();
let worker = stream.fork()?; // waits for prior work on `stream`, then runs concurrently
```

```{figure} images/cuda-streams.svg
:align: center
:width: 100%

Single-stream FIFO execution (top) versus multi-stream concurrent execution synchronized with an event (bottom).
```

---

## DeviceBuffer<T> vs. DeviceBox<T>

```rust
use cuda_core::{CudaContext, DeviceBuffer};

let ctx = CudaContext::new(0)?;
let stream = ctx.default_stream();

let a_dev = DeviceBuffer::from_host(&stream, &host_data)?;
let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, 1024)?;
// ... launch kernel ...
let host_out: Vec<f32> = c_dev.to_host_vec(&stream)?;
```

| Property           | `DeviceBuffer<T>` (`cuda_core`)     | `DeviceBox<T>` (`cuda_async`)               |
|:-------------------|:------------------------------------|:--------------------------------------------|
| **Free on `Drop`** | `cuMemFree` (syncs device if busy)  | `cuMemFreeAsync` (stream-ordered, no stall) |
| **Launch surface** | Typed sync launches (`&stream`)     | Typed `*_async` / `*_async_owned` graphs    |
| **Best for**       | Single-stream and blocking programs | Multi-stream concurrent pipelines           |

`DeviceBuffer::from_host` and `DeviceBuffer::zeroed` synchronize `stream` before returning; in hot loops, allocate once up front and clear with `buf.zero_async(&stream)` or stage async DMA copies through `PinnedHostBuffer<T>` (see [Overlapping Transfers and Compute](../async-programming/overlapping-transfers-and-compute.md)).

---

(memory-argument-scalarization)=

## Kernel Argument Scalarization

Host x86_64 / aarch64 and device `nvptx64` do not share a fat-pointer ABI, so `#[cuda_module]` and mir-lower decompose slice views automatically at the kernel boundary:

```{figure} images/scalarization-abi.svg
:align: center
:width: 100%

Host launchers split `&DeviceBuffer<T>` into `(ptr, len)` kernel parameters, and the kernel prologue reassembles `&[T]` or `DisjointSlice<T>`.
```

| Kernel Parameter              | Host Argument           | Wire `.param` Representation               |
|:------------------------------|:------------------------|:-------------------------------------------|
| `&[T]`                        | `&DeviceBuffer<T>`      | `ptr: u64` + `len: u64`                    |
| `DisjointSlice<T>`            | `&mut DeviceBuffer<T>`  | `ptr: u64` + `len: u64` (+ width if 2D rt) |
| `&mut [T]` (with `#[verify]`) | `&mut DeviceBuffer<T>`  | `ptr: u64` + `len: u64`                    |
| Scalar / struct / closure     | `T` by value            | Scalar or single `byval` aggregate slot    |
| `#[grid_constant] &T`         | `T` by value (`unsafe`) | Single `byval` `T` borrowed by all threads |

---

## Safe Parallel Writes (DisjointSlice)

Raw mutable pointers let two GPU threads silently overwrite the same output slot. `DisjointSlice<T, IndexSpace>` pairs with an unforgeable `!Send + !Sync + !Copy + !Clone` `ThreadIndex<'kernel, IndexSpace>` witness (plus a matching `PreparedLaunch`) so each thread can only obtain `&mut T` to its own unique element:

```rust
use cuda_device::{DisjointSlice, kernel};

#[kernel]
pub fn scale_two(input: &[f32], mut out: DisjointSlice<f32>) {
    if let Some((slot, idx)) = out.get_mut_indexed() {
        *slot = input[idx.get()] * 2.0;
    }
}
```

See [Safe Kernels Using Rust's Type System](../gpu-safety/the-safety-model.md) for 2D strides (`Index2D<S>`, `RowWidth`), tile views (`LinearTiles<N>`), and `#[verify]`.

---

## Shared Memory (SharedArray & DynamicSharedArray)

Shared memory is per-block on-chip SRAM (`addrspace(3)`):

```rust
use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

#[kernel]
pub fn neighbor_sum(input: &[f32], mut out: DisjointSlice<f32>) {
    static mut TILE: SharedArray<f32, 256> = SharedArray::UNINIT;
    let idx = thread::index_1d();
    let tid = thread::threadIdx_x() as usize;

    unsafe { TILE[tid] = input[idx.get()]; }
    thread::sync_threads();

    let prev = if tid > 0 { unsafe { TILE[tid - 1] } } else { 0.0 };
    if let Some(slot) = out.get_mut(idx) {
        *slot = unsafe { TILE[tid] } + prev;
    }
}
```

- **Eliminate `unsafe` with `#[verify]`**: Adding `#[verify(no_oob_idx(TILE), no_data_race(TILE), uniform_barriers)]` proves `SharedArray` bounds and barrier phase separation in Lean 4 at compile time, letting you index `TILE[...]` directly in 100% safe Rust with bounds checks erased.
- **Runtime-sized pool**: Use `DynamicSharedArray::<f32>::get()` (and `offset(byte_offset)`) with `LaunchConfig::shared_mem_bytes`; pass `ALIGN = 128` (`SharedArray<T, N, 128>` or `DynamicSharedArray<T, 128>`) for Hopper+ TMA destinations.

---

## Constant Memory (#[constant])

Constant memory is a 64 KB read-only broadcast cache written from the host between launches (`module.set_<name>(&stream, &val)?`):

```rust
#[cuda_module]
mod kernels {
    use cuda_device::{ConstantMemory, DisjointSlice, constant, kernel};

    #[constant]
    static TABLE: ConstantMemory<[f32; 256]> = ConstantMemory::UNINIT;

    #[kernel]
    pub fn apply(mut out: DisjointSlice<f32>, step: usize) {
        let table: &[f32; 256] = TABLE.get_ref(); // borrow in constant space (no local spill!)
        if let Some((slot, _)) = out.get_mut_indexed() {
            *slot *= table[step & 255];
        }
    }
}
```

**Always prefer `get_ref()` over `get()` for arrays or structs**: `get()` copies the whole value onto every thread's `.local` stack before indexing, whereas `get_ref()` emits a direct `ld.const`. On an A10G (sm_86) 256-float lookup benchmark (`constant_memory_table`), `get_ref()` is **62x faster** than `get()` (258 us vs 16,065 us) when warp lanes read the same index. When lanes read *divergent* indices, a plain `const T: [f32; 256]` (promoted to an L1-cached global) beats constant memory (322 us vs 7,616 us) because the constant cache serializes distinct addresses within a warp.

---

## Unified Memory and HMM

On Linux (kernel 6.1.24+, Turing+ GPU with open kernel modules, `nvidia-smi -q | grep Addressing` showing `HMM` or `ATS` on Grace Hopper), **Heterogeneous Memory Management (HMM)** lets the GPU fault in ordinary host stack or heap addresses on demand:

| Approach                         | Best For                                                     |
|:---------------------------------|:-------------------------------------------------------------|
| **`DeviceBuffer` / `DeviceBox`** | Bulk arrays and bandwidth-sensitive kernels (always fastest) |
| **`move` closures**              | Small scalar/struct captures (copied in `.param`, portable)  |
| **HMM (`&T` captures)**          | Prototyping or rarely-read host structs on Linux Turing+     |
