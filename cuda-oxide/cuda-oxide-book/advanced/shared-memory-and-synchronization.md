# Shared Memory and Synchronization

Every CUDA thread block has a fast on-chip SRAM scratchpad called **shared memory** (`48-228 KB` per SM depending on architecture, ~5 cycles latency versus ~400 cycles for global HBM). cuda-oxide exposes it through compile-time **`SharedArray<T, N, ALIGN>`** and launch-sized **`DynamicSharedArray<T, ALIGN>`**, both backed by 32-bit `addrspace(3)` pointers.

```{figure} images/shared-memory-tiling.svg
:align: center
:width: 100%

Tiled matrix multiply: threads cooperatively stage global tiles into `SharedArray`s, synchronize, compute 16 multiply-adds per global load from SRAM, synchronize again, and advance along `K`.
```

---

## 1. Static Shared Memory (SharedArray)

Declare `SharedArray<T, N, ALIGN>` as a `static mut` inside the kernel body (`SharedArray::UNINIT` skips zero-initialization):

```rust
use cuda_device::thread::Runtime2DIndex;
use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

const TILE: usize = 16;

#[kernel]
pub fn tiled_sgemm(
    m: u32,
    n: u32,
    k: u32,
    a: &[f32],
    b: &[f32],
    mut c: DisjointSlice<f32, Runtime2DIndex>,
) {
    static mut TILE_A: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut TILE_B: SharedArray<f32, 256> = SharedArray::UNINIT;

    let n_sz = n as usize;
    let row = thread::index_2d_row();
    let col = thread::index_2d_col();
    let tx = thread::threadIdx_x() as usize;
    let ty = thread::threadIdx_y() as usize;

    let mut sum = 0.0f32;
    let mut t = 0u32;
    while t < k / TILE as u32 {
        let base = t as usize * TILE;

        // Phase 0: cooperative load into shared memory
        unsafe {
            TILE_A[ty * TILE + tx] = a[row * k as usize + base + tx];
            TILE_B[ty * TILE + tx] = b[(base + ty) * n_sz + col];
        }
        thread::sync_threads();

        // Phase 1: compute from shared memory
        let mut i = 0usize;
        while i < TILE {
            unsafe {
                sum += TILE_A[ty * TILE + i] * TILE_B[i * TILE + tx];
            }
            i += 1;
        }
        thread::sync_threads(); // wait before next iteration overwrites the tiles
        t += 1;
    }

    if let Some(c_idx) = thread::index_2d_runtime(&c)
        && row < m as usize
        && let Some(c_elem) = c.get_mut(c_idx)
    {
        *c_elem = sum;
    }
}
```

- **Zero `unsafe` with `#[verify]`**: Annotating the kernel with `#[verify(no_oob_idx(TILE_A, TILE_B), no_data_race(TILE_A, TILE_B), uniform_barriers)]` proves bounds and barrier phase separation in Lean 4 at compile time, allowing direct `TILE_A[...]` reads and writes without `unsafe` and erasing the runtime bounds checks (see [Provably Safe Kernels](../gpu-safety/verified-kernels.md)).
- **Raw pointers under edition 2024**: Prefer `SharedArray::as_raw_mut_ptr(&raw mut TILE)` over `as_mut_ptr()` / `as_ptr()` so threads derive element pointers without forming an aliasing `&mut SharedArray` reference.

### Alignment rules (ALIGN)

`ALIGN` must be 0 (natural alignment) or a non-zero power of two (128 for TMA destinations); any other value is a compile error. Lowering declares storage at `max(ALIGN, align_of::<T>())`, so `SharedArray<u64, 2, 1>` still gets 8-byte alignment and never faults with a misaligned address:

```{figure} images/shared-memory-alignment.svg
:align: center
:width: 100%

Shared-memory alignment validation: `ALIGN` must be 0 or a power of two, and every allocation is raised to at least `align_of::<T>()`.
```

---

## 2. Dynamic Shared Memory (DynamicSharedArray)

When tile sizes depend on launch parameters, request bytes via `LaunchConfig::shared_mem_bytes` and obtain pointers inside the kernel with `DynamicSharedArray::<T, ALIGN>::get()` (default `ALIGN = 16`, must be a non-zero power of two):

```rust
use cuda_device::{DisjointSlice, DynamicSharedArray, kernel, thread};

#[kernel]
pub fn reduce_dynamic(input: &[f32], n: u32, mut output: DisjointSlice<f32>) {
    let tid = thread::threadIdx_x() as usize;
    let idx = thread::index_1d().get();
    let smem: *mut f32 = DynamicSharedArray::<f32>::get();

    unsafe {
        *smem.add(tid) = if idx < n as usize { input[idx] } else { 0.0 };
    }
    thread::sync_threads();

    let mut stride = thread::blockDim_x() as usize / 2;
    while stride > 0 {
        if tid < stride {
            unsafe { *smem.add(tid) += *smem.add(tid + stride); }
        }
        thread::sync_threads();
        stride /= 2;
    }

    if tid == 0 {
        unsafe { *output.get_unchecked_mut(thread::blockIdx_x() as usize) = *smem; }
    }
}
```

Partition one dynamic pool across multiple arrays with byte offsets (`DynamicSharedArray::<f32>::offset(1024)`), keeping each byte offset aligned to `align_of::<T>()`.

---

## 3. Synchronization (thread::sync_threads())

`thread::sync_threads()` (`bar.sync 0`) waits until **every thread in the block** reaches the barrier and makes all prior shared/global writes visible across the block:

1. **Always sync between cross-thread writes and reads** (and again before the next loop iteration overwrites a tile).
2. **Never place `sync_threads()` inside a lane- or thread-divergent `if` branch**: all active threads in the block must reach the barrier, or the block deadlocks.

(compiler-ordering-around-the-barrier)=

### Compiler ordering and Rust aliasing across barriers

Both the LLVM NVPTX and libNVVM backends emit `sync_threads()` as a convergent full-memory barrier. How different access forms behave across `sync_threads()`:

| Access Form Across `sync_threads()`                       | Preserved?     | Why / Rule                                                                                    |
|:----------------------------------------------------------|:---------------|:----------------------------------------------------------------------------------------------|
| `TILE[i]` or `SharedArray::as_raw_mut_ptr(&raw mut TILE)` | **Yes**        | Plain `addrspace(3)` loads/stores stay on their side of the barrier                           |
| `DynamicSharedArray::<T>::get()` / `offset()`             | **Yes**        | Same raw-pointer ordering                                                                     |
| `&UnsafeCell<T>` or `&BlockAtomic*`                       | **Yes**        | Interior mutability prevents rustc from merging reads                                         |
| `ptx_asm!` (default or `clobber("memory")`)               | **Yes**        | `sideeffect` keeps order; add `clobber("memory")` if touching RAM                             |
| `ptx_asm!` with `options(register_only)`                  | **No**         | Pure register op; compiler may hoist or DCE across barriers                                   |
| `cp_async_*` copies                                       | **Wait first** | `bar.sync` does not wait on `cp.async`; call `cp_async_wait_group(0)` before `sync_threads()` |
| Live `&T` / `&[T]` / `&mut T` across a cross-thread write | **UB (No)**    | rustc assumes `&T` is immutable and merges reads into one load!                               |

Never hold a shared `&T` or `&[T]` reference across a barrier while another thread mutates the underlying shared-memory slot; index `SharedArray` directly, derive raw pointers per phase via `as_raw_mut_ptr`, or use `&UnsafeCell<T>`.

---

## 4. Shared-Memory Bank Conflicts

Shared memory has **32 four-byte banks** (`word i` maps to `bank i % 32`). When lanes in the same warp read *different* 4-byte addresses in the *same* bank (for example reading down a stride-32 column `TILE[lane * 32 + col]`), hardware serializes the accesses (2x to 32x slower). Reading the *exact same* address broadcasts in one transaction.

Two standard fixes eliminate column bank conflicts:
- **Pad the row stride by 1 element**: `SharedArray<f32, { 32 * 33 }>` shifts each row by one bank.
- **XOR swizzle** (built into Hopper/Blackwell TMA descriptors via `SWIZZLE_128B` and cute-layout's `Swizzle<B, M, S>`).
