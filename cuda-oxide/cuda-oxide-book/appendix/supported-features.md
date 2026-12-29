# Supported Features

Current compiler, verification, and host/device runtime coverage across cuda-oxide.

**Legend:** **Full** = tested in CI, **Partial** = ships with documented scope limits, **Preview** = working end-to-end with evolving API, **N/A** = intentionally outside GPU scope.

---

## Compiler & Language Coverage

### Types, Memory, and Constants

| Feature                                         | Status      | Notes                                                                    |
|:------------------------------------------------|:------------|:-------------------------------------------------------------------------|
| Primitives (`i8`..`i128`, `f16`..`f64`, `bool`) | **Full**    | Signed, unsigned, IEEE `f16`/`f32`/`f64`, 64/128-bit integer ALU         |
| Generics & Const Generics                       | **Full**    | Monomorphized per concrete call site (`_TID_<hex32>` entries)            |
| Default `#[repr(Rust)]` Structs                 | **Full**    | Exact rustc field offsets reproduced on device (`#[repr(C)]` optional)   |
| Packed Structs (`#[repr(packed)]`)              | **Partial** | `addr_of!`, `read_unaligned`/`write_unaligned`, and byte-faithful values |
| Tuples, Arrays (`[T; N]`), Slices               | **Full**    | Constant/runtime indexing, subslice views, `CuSimd<T, N>`                |
| Enums & Pattern Matching                        | **Full**    | `Option`, `Result`, niche-encoded and custom payload enums               |
| Unions & `MaybeUninit<T>`                       | **Partial** | Byte-exact value/const support; mixed ptr/int relocations fail closed    |
| Const & Promoted Static Tables                  | **Full**    | Promoted to read-only device globals with static relocations             |
| Move & Reference Closures                       | **Full**    | In-kernel closures inline; host closures pass `byval` (or HMM)           |
| Volatile & Bulk Memory Ops                      | **Full**    | `read_volatile`, `write_volatile`, `copy_nonoverlapping`, `offset_from`  |
| Grid-Constant Parameters                        | **Full**    | `#[grid_constant] &T` passes `T` by value with a shared address          |

Read-only `const` arrays, structs, tuples, and promoted references (`&42`, `&TABLE`) materialize once as deduplicated module-level device globals (including pointer relocations with byte addends to device statics), avoiding per-thread `.local` stack copies. Pointers into per-block `SharedArray` or `Barrier` statics cannot appear inside `const` or `static` initializers and fail at compile time.

### Control Flow, Attributes, and Pipeline

| Feature                                     | Status      | Notes                                                                   |
|:--------------------------------------------|:------------|:------------------------------------------------------------------------|
| `if` / `match` / `while` / `for`            | **Full**    | Range, `.iter()`, `.enumerate()`, nested loops, `break`/`continue`      |
| Loop Unrolling (`#[unroll]`, `#[nounroll]`) | **Partial** | Counted `while` and `a..b` / `(a..b).rev()` `for` loops                 |
| Function Inlining Attributes                | **Full**    | `#[inline]`, `#[inline(always)]`, and `#[inline(never)]` honored        |
| Diverging Device Helpers (`-> !`)           | **Full**    | Real `-> !` bodies run before `unreachable`; panics trap                |
| Native SIMT Targets                         | **Full**    | sm_75 through sm_100a, sm_103a, sm_107a, and sm_120a                    |
| Embedded `.oxart` Bundles                   | **Full**    | `#[cuda_module]` embeds PTX, LTOIR, or cubins into host binary          |
| `libdevice` Float Math                      | **Full**    | `f32`/`f64` `.sin()`, `.exp()`, `.powf()`, and `libm::*` calls          |
| Bi-directional C++ / MathDx LTOIR           | **Full**    | `#[device] extern "C"` with CCCL, cuFFTDx, and cuBLASDx                 |
| Tile Libraries (`#[tile_export]`)           | **Preview** | Static and `--provider` .tilelib packaging (CUDA 13.5+)                 |
| Inline PTX (`ptx_asm!`)                     | **Partial** | Up to 64 `out`/`inout` + 256 `in`, `clobber("memory")`, `register_only` |
| `cuda-gdb` & Compute Sanitizer              | **Full**    | `--lineinfo`, `--device-debug` (`-G`), and `cargo oxide sanitize`       |
| Windows (`x86_64-pc-windows-msvc`)          | **Full**    | Native MSVC + CUDA 13.0+ support alongside x86_64/aarch64 Linux         |

For how `ptx_asm!` options interact with `sync_threads()`, see {ref}`Compiler ordering around the barrier <compiler-ordering-around-the-barrier>`.

---

## Safety, Verification, and High-Level CuTe

| Feature                                    | Status      | Notes                                                                                                                                  |
|:-------------------------------------------|:------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| `DisjointSlice<T, IndexSpace>`             | **Full**    | Race-free 1D/2D parallel writes paired with `ThreadIndex`                                                                              |
| `#[launch_contract]` & `PreparedLaunch<K>` | **Full**    | Host-checked grid/block rank, `requires` bounds, and cluster residency                                                                 |
| Matrix & Tile Views (`MatrixView32`)       | **Full**    | Hoists bounds checks out of hot inner loops in safe Rust                                                                               |
| Lean 4 Kernel Verification (`#[verify]`)   | **Preview** | Proves `no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`, `uniform_barriers`, `tmem_lifecycle`; erases proven checks |
| Typed CuTe Kernels (`cute-rs`)             | **Preview** | Layouts, TMA pipelines, and MMA via CUTLASS 4.8.1 (sm_100a/`103a`/`107a`/`120a`)                                                       |

---

## Device Intrinsics & Hardware Accelerators

| Area                                    | Status      | Minimum SM | Highlights                                                            |
|:----------------------------------------|:------------|:-----------|:----------------------------------------------------------------------|
| Thread, Block, Grid, & `ConstantMemory` | **Full**    | sm_70+     | `thread::*`, `grid::sync()`, `#[constant]`, `sync_threads`            |
| Shared Memory (`SharedArray`, Dynamic)  | **Full**    | sm_70+     | 32-bit `addrspace(3)` pointers, power-of-two `ALIGN`                  |
| Warp Collectives (`warp::*`)            | **Full**    | sm_70+     | Shuffles, votes, `match`, `redux.sync` (sm_80+ / `f32` sm_100a)       |
| Cooperative Groups                      | **Full**    | sm_70+     | `Grid`, `Cluster`, `ThreadBlock`, `WarpTile<N>`, scans                |
| Scoped Atomics & `AtomicPtr`            | **Full**    | sm_70+     | `Block` / `Device` / `System` across 7 scalar widths (`f16` included) |
| Packed `f16x2` / `bf16x2` & Fast Math   | **Full**    | sm_75+     | `f16x2`, `bf16x2`, `convert::cvt_*`, `float::*_approx*`               |
| Thread Block Clusters & DSMEM           | **Full**    | sm_90+     | `#[cluster_launch]`, `cluster_sync`, `map_shared_rank`                |
| TMA Bulk Tensor Copies (1D-5D)          | **Full**    | sm_90+     | `TmaDescriptor`, `g2s` / `g2s_cta` / `s2g`, multicast                 |
| Async Hardware Barriers (`mbarrier`)    | **Full**    | sm_90+     | Raw `mbarrier_*` and typestate `ManagedBarrier`                       |
| Warp-Level MMA (`wmma` + Sparse)        | **Full**    | sm_75+     | `ldmatrix`, `movmatrix`, mma.sync (through sm_120a MXFP4)             |
| Hopper Warpgroup MMA (`wgmma`)          | **Partial** | sm_90a     | `bf16`/`f16` `m64n64k16` & `m64n128k16`; `tf32` linear drain          |
| Blackwell `tcgen05`, `TMEM`, & `CLC`    | **Full**    | sm_100a    | 1-CTA & 2-CTA (`cg2`) MMA, `TmemGuard`, work-stealing                 |

---

## Host Runtime (cuda-core, cuda-host, cuda-async)

| Feature                                | Status   | Notes                                                                 |
|:---------------------------------------|:---------|:----------------------------------------------------------------------|
| Contexts, Streams, Events, & Buffers   | **Full** | `CudaContext`, `CudaStream` (`fork`/`join`), `DeviceBuffer<T>`        |
| Pinned Host Memory                     | **Full** | `PinnedHostBuffer<T>` for overlapped async DMA transfers              |
| CUDA Graphs                            | **Full** | Stream capture (`CudaGraph`) and low-overhead replay                  |
| Virtual Memory Management & P2P        | **Full** | `cuda_core::vmm` (`PhysicalAllocation`, `Mapping`) and `peer`         |
| `KernelFamily` & Compile-Time `Policy` | **Full** | Validated CPU variant selection and zero-arg specialization           |
| Lazy Async Graphs (`cuda-async`)       | **Full** | `DeviceOperation`, `DeviceBox<T>`, `and_then`, `zip!`, Tokio `.await` |

---

## Intentionally Outside Device Scope

| Feature                                  | Status      | Device Alternative                                                |
|:-----------------------------------------|:------------|:------------------------------------------------------------------|
| `std` (I/O, threads, networking)         | **N/A**     | Use `core`, `cuda_device`, host buffers, and `gpu_printf!`        |
| Heap Allocation (`Vec`, `Box`, `String`) | **N/A**     | No device `#[global_allocator]` wired; use slices & `SharedArray` |
| Dynamic Trait Objects (`dyn Trait`)      | **N/A**     | Use generics (`impl Trait` / type parameters, monomorphized)      |
| Stack Unwinding on `panic!`              | **N/A**     | Panics trap (`panic=abort`); use `Result` or `gpu_assert!`        |
| Standard `core::arch::asm!`              | **Planned** | Use `cuda_device::ptx_asm!` today                                 |
| Legacy Texture Memory                    | **N/A**     | Use slices, `ConstantMemory`, or Hopper+ TMA                      |
