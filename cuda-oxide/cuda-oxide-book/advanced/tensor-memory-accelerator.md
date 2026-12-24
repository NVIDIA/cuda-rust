# Tensor Memory Accelerator (TMA)

On Hopper (`sm_90+`) and Blackwell (`sm_100a`, `sm_120a`), the **Tensor Memory Accelerator (TMA)** copies 1D-5D tiles asynchronously between global HBM and 128-byte-aligned shared memory in hardware. Instead of all 128 or 256 threads computing addresses and issuing loads, **one elected thread** launches the bulk copy while compute warps work on earlier stages.

```{figure} images/tma-async-pipeline.svg
:align: center
:width: 100%

TMA async pipeline: the host encodes a 128-byte `TmaDescriptor`, one device thread issues the copy and arms an `mbarrier` byte count, and threads wait on the barrier before reading the swizzled tile.
```

---

## 1. Host `TmaDescriptor` + `#[grid_constant]`

A `TmaDescriptor` is a 128-byte, 64-byte-aligned hardware tensor map built on the host via `cuTensorMapEncodeTiled` (encoding base pointer, dimensions, strides, box tile shape, and bank-conflict-free `SWIZZLE_128B` layout) and passed by value into the kernel with `#[grid_constant]`:

```rust
use cuda_device::tma::TmaDescriptor;

#[kernel]
pub fn tma_stage(#[grid_constant] tensor_map: &TmaDescriptor, tile_x: i32, tile_y: i32) {
    // `tensor_map` lives in shared read-only parameter storage (no cudaMalloc needed)
}
```

---

## 2. Global-to-Shared Copies (`g2s` / `g2s_cta`) and `mbarrier`

Shared-memory TMA destinations **must be 128-byte aligned** (`SharedArray<T, N, 128>` or `DynamicSharedArray<T, 128>`).

Prefer `cp_async_bulk_tensor_*d_g2s_cta` when copying into the issuing block's own shared memory (especially on `sm_120`, where `.shared::cta` avoids `ptxas`'s `.shared::cluster` runtime CTA check), and use `_g2s` / `_g2s_multicast` for cluster targets:

```rust
use cuda_device::SharedArray;
use cuda_device::barrier::{Barrier, TmaBarrierHandle, Uninit};
use cuda_device::tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta};
use cuda_device::{kernel, thread};

const TILE_BYTES: u32 = 4096 * 4;

#[kernel]
pub fn load_2d_tile(#[grid_constant] desc: &TmaDescriptor, tile_x: i32, tile_y: i32) {
    static mut TILE: SharedArray<f32, 4096, 128> = SharedArray::UNINIT;
    static mut BAR: SharedArray<Barrier, 1, 128> = SharedArray::UNINIT;

    let bar = unsafe {
        TmaBarrierHandle::<Uninit>::from_static(SharedArray::as_raw_mut_ptr(&raw mut BAR))
            .init_by(thread::blockDim_x(), 0) // includes fence_proxy_async_shared_cta + sync
    };

    if thread::threadIdx_x() == 0 {
        let token = bar.arrive_expect_tx(TILE_BYTES);
        unsafe {
            cp_async_bulk_tensor_2d_g2s_cta(
                SharedArray::as_raw_mut_ptr(&raw mut TILE) as *mut u8,
                desc,
                tile_x,
                tile_y,
                bar.as_ptr() as *mut Barrier,
            );
        }
        bar.wait(token);
    } else {
        let token = bar.arrive();
        bar.wait(token);
    }

    // `TILE` is now populated and visible to all threads in the block.
    unsafe { bar.inval(); }
}
```

*(With [`#[verify(no_oob_idx(TILE), no_data_race(TILE), uniform_barriers)]`](../gpu-safety/verified-kernels.md), Lean 4 proves single-producer issuance, transfer byte bounds, and `mbarrier` wait-before-read ordering at compile time with zero `unsafe` blocks in the kernel body.)*

```{figure} images/mbarrier-thread-election.svg
:align: center
:width: 100%

`init_by(count, id)` and `inval_by(id)` elect by block-linear thread rank (`x + blockDim.x * (y + blockDim.y * z)`), so multi-dimensional blocks (`32x4x1`) initialize the barrier on exactly one thread.
```

---

## 3. Shared-to-Global Stores (`s2g`) and Cluster Multicast

- **Shared-to-global (`s2g`)**: Tracks completion with commit/wait groups instead of `mbarrier` (fence shared writes with `fence_proxy_async_shared_cta()` before issuing `s2g`):
  ```rust
  use cuda_device::tma::{
      cp_async_bulk_commit_group, cp_async_bulk_tensor_2d_s2g, cp_async_bulk_wait_group,
  };

  unsafe {
      cp_async_bulk_tensor_2d_s2g(smem_src, desc, tile_x, tile_y);
      cp_async_bulk_commit_group();
      cp_async_bulk_wait_group(0);
  }
  ```
- **Cluster multicast (`cp_async_bulk_tensor_2d_g2s_multicast`)**: Broadcasts one global HBM read into the shared memory of every CTA selected by `cta_mask: u16` inside a [Thread Block Cluster](cluster-programming.md).
