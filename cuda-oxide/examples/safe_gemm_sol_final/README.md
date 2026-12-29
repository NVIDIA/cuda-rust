# Lean 4 Verified Blackwell Speed-of-Light GEMM (`safe_gemm_sol_final`)

Compile-time Lean 4 formally verified (`#[verify(...)]`, preview) dense **FP16/BF16 Matrix Multiplication (`C = A × B^T`)** for **NVIDIA B200 (`sm_100a`)** with **zero `unsafe` blocks inside kernel code**, **95 proven bounds checks elided before PTX lowering**, **zero register spills**, and **`2.120 PFLOP/s`** peak throughput (`100%+` parity with the unchecked [`gemm_sol_final`](../gemm_sol_final/README.md) baseline).

---

## 1. Pipeline Overview

```text
  Warp 4 (Producer + CLC): [ grid::dependency::wait -> Multicast TMA Ring + 16-Slot TILE_INFO/CLC -> trigger_dependents ]
  Warp 5 (Leader MMA):     [ Tile 0 -> TMEM_0 (0..256) ] [ Tile 1 -> TMEM_1 (256..512) ] [ Tile 2 -> TMEM_0 ] ...
  Warps 0..3 (Epilogue):                                 [ tcgen05.ld -> Early ACCUM_EMPTY -> SMEM_EPI -> 2D TMA S2G ]
```

`safe_gemm_sol_final` verifies **three** size-specialized Blackwell kernels at compile time:

| Kernel Entry | Target Shapes | Architecture | Proven `mir.assert` Elisions | `ptxas` (`sm_100a`) |
|:-------------|:--------------|:-------------|-----------------------------:|:--------------------|
| `gemm_sol_short_k_m128n256` | `K <= 512` (`4096×4096×64..512`) | 1-CTA persistent (`148` CTAs, `cta_group::1`), 4-stage `192 KiB` TMA + `32 KiB` 2-stage `SWIZZLE_128B` TMA `S2G` + PDL | `23` elided | `93` regs, `0 B` spills |
| `gemm_sol_clc_multicast_4_stage_pipeline` | `K > 512`, `M < 8192` (`4096³`) | 2-CTA cluster (`cta_group::2`) + 16-slot CLC, 6-stage `192 KiB` multicast TMA + 16-slot `TILE_INFO` + `32 KiB` 2-stage TMA `S2G` + PDL | `36` elided | `101` regs, `0 B` spills |
| `gemm_sol_clc_multicast_4_stage_pipeline_large` | `K > 512`, `M >= 8192` (`8192³`, `16384³`) | 2-CTA cluster (`cta_group::2`) + 16-slot CLC, 7-stage `224 KiB` multicast TMA + 16-slot `TILE_INFO` + `2 KiB` `[16, 16]` TMA `S2G` + PDL | `36` elided | `59` regs, `0 B` spills |

---

## 2. What Lean 4 Proves at Compile Time (`0 sorryAx`)

| `#[verify(...)]` Clause | Hardware Invariant Proved | Lean 4 Contract |
|:------------------------|:--------------------------|:----------------|
| `#[launch_contract(requires = (...))]` | Checked once on the CPU inside `prepare_*` (`k >= 64`, `n == tiles_n * 128`, tile minimums) | `MirFunc.validInput` |
| `no_oob_idx(SMEM_*, *_BAR, ...)` | Every shared-memory tile, staging packet, mailbox slot, and barrier index stays in bounds; proven `mir.assert` checks are erased | `MirNoOobShared` + `MirAssertRedundant` |
| `no_data_race(SMEM_*, ...)` | Producer/consumer accesses across warps are separated by CTA barriers, `warp::sync_mask(u32::MAX)`, or `mbarrier` completion phases | `MirNoSharedRace` |
| `uniform_barriers` | CTA/cluster syncs, `mbarrier` init/arrive/wait scopes, async proxy fences, TMA `S2G` FIFO `wait_group_read` drains, and PDL `wait` dominance | `UniformBarriers` |
| `tmem_lifecycle` | 2-CTA `cluster_sync` rendezvous around `tcgen05_alloc_cg2` / `dealloc_cg2`, `512`-column bounds, 32-lane warpgroup slices, and `tcgen05.fence` handoffs | `TmemLifecycleMir` + `MirNoOobTmem` |

> **Trust boundary (TCB):** Proofs cover shared-memory, barrier, cluster, TMA, PDL, and `TMEM` safety (not floating-point output math); `rustc`, `mir-importer`, `lean-exporter`, Lean 4, `mir-lower`, LLVM/libNVVM, `ptxas`, and the CUDA driver remain in the TCB.

---

## 3. Build & Run

Requires CUDA Toolkit 13.1+ and Lean `v4.33.1` (`nix develop` in `cuda-oxide/` provides both). Run from `cuda-oxide/`:

```bash
# Build and verify all 3 kernels in Lean 4 (works on any host; emits PTX)
cargo oxide build safe_gemm_sol_final --arch sm_100a

# Default on B200 (GEMM_SOL_MODE=both): exact-BF16 validation + 6-shape benchmark
cargo oxide run safe_gemm_sol_final

# Validation only (4096x4096x{64..4096}, 8192x4096x64, 2048^2x64, and 12288^2x64)
GEMM_SOL_MODE=validate cargo oxide run safe_gemm_sol_final

# Benchmark only (2,000 warmup launches, median of five 301-launch CUDA-event batches)
GEMM_SOL_MODE=bench cargo oxide run safe_gemm_sol_final
```

If `examples/gemm_sol_final/bench/cublaslt_bench` has been built (`cd examples/gemm_sol_final/bench && bash build.sh`), `safe_gemm_sol_final` automatically measures and prints the live `cuBLASLt` reference on the same GPU.

---

## 4. Measured B200 (`sm_100a`) Throughput vs. Unchecked Baseline & `cuBLASLt`

Measured back-to-back on NVIDIA B200 (`sm_100a`) using `2,000` warmup launches followed by the median of `5 × 301` CUDA-event timed launches:

| Shape (`M × N × K`) | Unchecked (`gemm_sol_final`) | Lean-Verified (`safe_gemm_sol_final`) | Live `cuBLASLt` Top-8 | `safe` vs. Unchecked | `safe` vs. `cuBLASLt` |
|:--------------------|-----------------------------:|--------------------------------------:|----------------------:|---------------------:|----------------------:|
| `4096 × 4096 × 64`  | `284.9 TFLOP/s` | **`266.6 TFLOP/s`** (`8.05 us`) | `280.1 TFLOP/s` | `93.6%*` | `95.2%` |
| `4096 × 4096 × 128` | `508.8 TFLOP/s` | **`498.8 TFLOP/s`** (`8.61 us`) | `511.2 TFLOP/s` | `98.0%*` | `97.6%` |
| `4096 × 4096 × 192` | `679.8 TFLOP/s` | **`679.4 TFLOP/s`** (`9.48 us`) | `706.4 TFLOP/s` | **`99.9%`** | `96.2%` |
| `4,096³`            | `1,855.8 TFLOP/s` | **`1,849.0 TFLOP/s`** (`74.3 us`) | `1,846.7 TFLOP/s` | **`99.6%`** | **`100.1%`** |
| `8,192³`            | `2,070.0 TFLOP/s` | **`2,074.2 TFLOP/s`** (`530.1 us`) | `2,083.1 TFLOP/s` | **`100.2%`** | **`99.6%`** |
| `16,384³`           | `2,119.3 TFLOP/s` | **`2,120.0 TFLOP/s`** (`4.15 ms`) | `2,064.3 TFLOP/s` | **`100.0%`** | **`102.7%`** |

*\*At `K = 64..128` (`~8 us` total runtime), `safe_gemm_sol_final` additionally enforces `grid::dependency::wait()` in epilogue warps before TMA `S2G` stores so back-to-back PDL launches are provably WAW-hazard-free on output matrix `C`.*
