# Blackwell Speed-of-Light FP16 GEMM (`gemm_sol_final`)

Native `cuda-oxide` SIMT + 5th-Gen Tensor Core (`tcgen05`) implementation of dense **FP16/BF16 Matrix Multiplication (`C = A × B^T`)** on **NVIDIA B200 (`sm_100a`)**, sustaining up to **`2.120 PFLOP/s`** (`102.7%` of live `cuBLASLt` top-8) across short-`K` (`K = 64..192`) and compute-bound (`4096³`, `8192³`, `16384³`) shapes.

---

## 1. Architecture: Warp-Specialized TMA, `TMEM` Ping-Pong, CLC & TMA `S2G`

![Inside One 2-CTA Cluster: 7-Stage TMA + 2-Stage TMEM + CLC Pipeline](svg/01-two-cta-7stage-pipeline.svg)

Each CTA runs `192` threads (`6` warps) specialized into three asynchronous roles, with Programmatic Dependent Launch (`#[programmatic_dependent_launch]`) overlapping back-to-back grid launches:

1. **Multicast / Persistent TMA Ring (`Warp 4`, `192–224 KiB` SMEM)**:
   Streams `SWIZZLE_128B` FP16 `A` and `B` tiles into shared-memory ring stages (`cp.async.bulk.tensor.2d`) with serpentine L2 N-band swizzling.
2. **Overlapped CLC Work-Stealing & 16-Slot Rings (`Warp 4`)**:
   In the 2-CTA cluster variants, issues `clc_try_cancel_multicast` 4 K-steps before the current tile ends into a 16-slot `CLC_RESPONSE` / `CLC_BAR` ring and publishes stolen coordinates into a 16-slot `TILE_INFO` / `TILE_READY` mailbox (`> 7` SMEM + `2` `TMEM` + `1` pre-wait stages so `K = 64` never wraps).
3. **2-Stage `TMEM` Ping-Pong & Wave-Tail Balancing (`Warp 5`)**:
   Issues `tcgen05.mma` into alternating 256-column Tensor Memory halves (`TMEM_0` at `0..256` and `TMEM_1` at `256..512`), switching to `N192` / `N224` descriptors on edge waves when enough row strips exist to fill all `148` B200 SMs.
4. **Shared-Memory Staging & 2D TMA `S2G` Epilogue (`Warps 0..3`)**:
   Unloads FP32 accumulators from `TMEM`, signals `ACCUM_EMPTY` immediately after the final `tcgen05.ld` so `Warp 5` can start the next tile, packs `bf16x2` packets into `SMEM_EPI`, and writes `C` via asynchronous 2D TMA stores (`cp.async.bulk.tensor.2d.global.shared::cta`).

---

## 2. Three-Entry Size-Specialized `KernelFamily` (`gemm_sol_final/output_tile@1`)

![Size-Specialized KernelFamily: M128xN256, M256xN256, and M512xN256](svg/02-size-specialized-family.svg)

`gemm_sol_final` registers **three** compiled kernels under `KernelFamily` (`gemm_sol_final/output_tile@1`) and automatically dispatches based on `(M, N, K)`:

| Variant ID | Kernel Entry | Selection Rule | Cluster & Pipeline | Epilogue (`SMEM_EPI`) |
|:-----------|:-------------|:---------------|:-------------------|:----------------------|
| `M128xN256` | `gemm_sol_short_k_m128n256` | `K <= 512` | 1-CTA persistent (`148` CTAs, `cta_group::1`), 4-stage `192 KiB` TMA | `32 KiB` 2-stage `SWIZZLE_128B` `[64, 32]` TMA `S2G` |
| `M256xN256` | `gemm_sol_clc_multicast_4_stage_pipeline` | `K > 512` and `M < 8192` (`4096³`) | 2-CTA cluster (`cta_group::2`) + CLC, 6-stage `192 KiB` multicast TMA, `G = 2` | `32 KiB` 2-stage `SWIZZLE_128B` `[64, 32]` TMA `S2G` |
| `M512xN256` | `gemm_sol_clc_multicast_4_stage_pipeline_large` | `K > 512` and `M >= 8192` (`8192³`, `16384³`) | 2-CTA cluster (`cta_group::2`) + CLC, 7-stage `224 KiB` multicast TMA, `G = 8` | `2 KiB` `[16, 16]` TMA `S2G` |

Manual variant override is supported via `GEMM_SOL_VARIANT=auto|m128xn256|m256xn256|m512xn256`.

---

## 3. Quick Start (Build & Run on B200 `sm_100a`)

Run from `cuda-oxide/`:

```bash
# Default (GEMM_SOL_MODE=both): full exact-BF16 validation + 6-shape benchmark suite
cargo oxide run gemm_sol_final

# Validation only (short-K, 4096^3, 8192x4096x64, 2048^2x64, and 12288^2x64 exact-BF16 checks)
GEMM_SOL_MODE=validate cargo oxide run gemm_sol_final

# Benchmark only (2,000 warmup launches, median of five 301-launch CUDA-event batches)
GEMM_SOL_MODE=bench cargo oxide run gemm_sol_final

# Inspect KernelFamily dispatch plan without opening a CUDA context
GEMM_SOL_MODE=plan cargo oxide run gemm_sol_final
```

To include the live `cuBLASLt` C reference (`vs cuBLAS` row) on the same GPU, build `bench/cublaslt_bench` once before running:

```bash
cd examples/gemm_sol_final/bench && bash build.sh
```

See [`bench/README.md`](bench/README.md) for standalone `cublaslt_bench` options (`--mode top8|exhaustive|both`).

---

## 4. Measured B200 (`sm_100a`) Throughput vs. Live `cuBLASLt`

Measured back-to-back on NVIDIA B200 (`sm_100a`) using `2,000` warmup launches followed by the median of `5 × 301` CUDA-event timed launches (`0` register spills across all 3 entries):

| Shape (`M × N × K`) | Selected Variant | Live `cuBLASLt` Top-8 | `cuda-oxide` (`gemm_sol_final`) | vs. `cuBLASLt` Top-8 |
|:--------------------|:-----------------|----------------------:|--------------------------------:|---------------------:|
| `4096 × 4096 × 64`  | `M128xN256` (`cg1`) | `280.1 TFLOP/s`       | **`284.9 TFLOP/s`** (`7.54 us`) | **`101.7%`** |
| `4096 × 4096 × 128` | `M128xN256` (`cg1`) | `511.3 TFLOP/s`       | **`508.8 TFLOP/s`** (`8.44 us`) | **`99.5%`**  |
| `4096 × 4096 × 192` | `M128xN256` (`cg1`) | `706.6 TFLOP/s`       | **`679.8 TFLOP/s`** (`9.48 us`) | **`96.2%`**  |
| `4,096³`            | `M256xN256` (`cg2`) | `1,846.6 TFLOP/s`     | **`1,855.8 TFLOP/s`** (`74.1 us`) | **`100.5%`** |
| `8,192³`            | `M512xN256` (`cg2`) | `2,083.4 TFLOP/s`     | **`2,070.0 TFLOP/s`** (`531.2 us`) | **`99.4%`** |
| `16,384³`           | `M512xN256` (`cg2`) | `2,064.6 TFLOP/s`     | **`2,119.3 TFLOP/s`** (`4.15 ms`) | **`102.7%`** |
