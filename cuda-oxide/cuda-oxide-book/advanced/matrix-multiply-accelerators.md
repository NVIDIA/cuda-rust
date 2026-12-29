# Matrix Multiply Accelerators

Tensor Cores deliver the bulk of matrix-multiply (`D = A * B + C`) throughput on modern NVIDIA GPUs. cuda-oxide exposes all three hardware programming models directly in `cuda_device` (plus higher-level typed layouts in [cute-rs](../cute/overview.md)):

| Model                   | Target GPUs                                              | Issue Scope             | Accumulator Storage | Max Instruction Tile |
|:------------------------|:---------------------------------------------------------|:------------------------|:--------------------|:---------------------|
| **`wmma` (`mma.sync`)** | Turing+ (sm_75+) & Consumer Blackwell (sm_120a)          | 1 warp (32 lanes)       | Registers           | 16x8x64 (MXFP4)      |
| **`wgmma`**             | Hopper (sm_90a)                                          | 1 warpgroup (128 lanes) | Registers           | 64x256x16            |
| **`tcgen05`**           | Datacenter Blackwell & Rubin (sm_100a / `103a` / `107a`) | 1 elected thread        | Dedicated TMEM      | 256x256 (2-CTA)      |

```{figure} images/tensor-core-datapath.svg
:align: center
:width: 100%

Hopper WGMMA vs. Blackwell tcgen05: both stream swizzled tiles from shared memory, while WGMMA accumulates across warpgroup registers and tcgen05 accumulates into dedicated Tensor Memory (TMEM).
```

---

## 1. Warp-Level MMA (cuda_device::wmma, sm_75+ & sm_120a)

All 32 lanes of a warp load operand fragments from shared memory with `ldmatrix` and execute mma.sync synchronously in registers. Workstation/consumer Blackwell (sm_120a, sm_121a) uses this path too, including block-scaled FP8/FP6/FP4 shapes (`mma_m16n8k64_mxf8f6f4_*`, `mma_m16n8k64_mxf4_f32`):

```rust
use cuda_device::wmma::{ldmatrix_x2_trans, ldmatrix_x4, mma_m16n8k16_f32_f16};

let a_frag: [u32; 4] = unsafe { ldmatrix_x4(smem_a_row_ptr) };
let b_frag: [u32; 2] = unsafe { ldmatrix_x2_trans(smem_b_col_ptr) };
let acc: [f32; 4] = unsafe { mma_m16n8k16_f32_f16([0.0; 4], a_frag, b_frag) };
```

---

## 2. Hopper Warpgroup MMA (cuda_device::wgmma, sm_90a)

On Hopper, four consecutive warps (128 threads) issue asynchronous `wgmma.mma_async` instructions from 64-bit shared-memory descriptors into register accumulators:

```rust
use cuda_device::wgmma::{
    make_smem_desc, wgmma_commit_group, wgmma_fence, wgmma_mma_m64n64k16_f32_bf16, wgmma_wait_group,
};

let a_desc = unsafe { make_smem_desc(tile_a_ptr as *const u8) };
let b_desc = unsafe { make_smem_desc(tile_b_ptr as *const u8) };
let mut acc = [[0.0f32; 8]; 4]; // 32 f32s/thread ([[0.0f32; 8]; 8] for m64n128)

unsafe {
    wgmma_fence();
    wgmma_mma_m64n64k16_f32_bf16(&mut acc, a_desc, b_desc);
    wgmma_commit_group();
    wgmma_wait_group::<0>();
}
```

To prevent LLVM from inserting register spills while an async WGMMA group is in flight, cuda-oxide fuses each validated WGMMA region into a single convergent inline-PTX scope:
- **Linear full-drain (`wait_group::<0>()`)**: Supported for `m64n64k16` (`bf16`, `f16`), `m64n64k8` (`tf32`), and `m64n128k16` (`bf16`, `f16`).
- **Counted `K`-loop fusion**: Supported for `m64n64k16` (`bf16`, `f16`) with affine descriptor advances, loading `acc` once before the loop and storing once after the final drain.
- **Static partial-wait pipeline (`wait_group::<N>()`, `N > 0`)**: Supported for `bf16` `m64n64k16` across `N + 1` round-robin accumulator slots followed by a final `wait_group::<0>()`. Unsupported schedules fail closed at compile time.

---

## 3. Blackwell 5th-Gen Tensor Cores (cuda_device::tcgen05, sm_100a)

Datacenter Blackwell (sm_100a) decouples Tensor Core accumulation from the register file with **Tensor Memory (TMEM)** and single-thread MMA issue:

1. **Allocate TMEM (warp-collective)**: Use `TmemGuard<TmemUninit, N_COLS>` (`N_COLS` power of two in `32..=512`), or verify raw `tcgen05_alloc` / `tcgen05_dealloc` with `#[verify(..., tmem_lifecycle)]`:
   ```rust
   use cuda_device::SharedArray;
   use cuda_device::tcgen05::{TmemGuard, TmemReady, TmemUninit};

   static mut TMEM_SLOT: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
   let tmem: TmemGuard<TmemReady, 128> = unsafe {
       TmemGuard::<TmemUninit, 128>::from_static(SharedArray::as_raw_mut_ptr(&raw mut TMEM_SLOT))
           .alloc()
   };
   ```
2. **Single-thread MMA + commit**: Build `Tcgen05InstructionDescriptor` and `Tcgen05SmemDescriptor`, issue `tcgen05_mma_f16` (or 2-CTA `_cg2` variants across a cluster pair) on one elected thread, and commit completion to an mbarrier with `tcgen05_commit`.
3. **Epilogue unload & dealloc**: Wait on the mbarrier, load slices from TMEM into registers (`tcgen05_ld_*` + `tcgen05_load_wait()`), pack with `convert::cvt_bf16x2_f32` + `stmatrix_*` for TMA `S2G` store, and call `tmem.dealloc()` before kernel exit.

---

## Speed-of-Light GEMM References in the Tree

- **Blackwell Native SIMT + Lean-Verified SoL (`examples/gemm_sol_final` & `examples/safe_gemm_sol_final`)**: Warp-specialized 2-CTA (`cta_group::2`) persistent BF16 GEMM with 6/7-stage multicast TMA, Cluster Launch Control (CLC) work-stealing, 512-column TMEM ping-pong, PDL, and TMA `S2G` epilogue, reaching **2,120 TFLOPS at 16384^3 on NVIDIA B200** (0 `unsafe` blocks in `safe_gemm_sol_final`; see [Provably Safe Kernels](../gpu-safety/verified-kernels.md)).
- **Step-by-step tutorial progression (`crates/rustc-codegen-cuda/examples/gemm_sol`)**: Incremental phases up to a compact 4-stage `cta_group::2` kernel (868 TFLOPS at 4096^3 on B200).
- **Blackwell & Vera Rubin cute-rs GEMMs (`cute-rs-preview/examples/`)**: `fp16_gemm_256x352_cute` (sm_100a), `blockscale_gemm_cute` (sm_120a), and `sm107_{bf16,mxfp8}_gemm_cute` (sm_107a Rubin up to 5.17 PFLOP/s; see [CuTe GEMM and Pipelines](../cute/gemm-and-pipelines.md)).
