# Glossary

Quick definitions of terms used throughout `cuda-oxide` and this book.

---

## `.oxart` Bundle (`oxide-artifacts`)
The architecture-neutral binary container that packages compiled GPU payloads (PTX, NVVM IR, LTOIR, or cubins) and target metadata directly inside the host executable for `#[cuda_module]`.

## ABI Scalarization
How `cuda-oxide` passes Rust types across the host/device launch boundary: slices (`&[T]`, `DisjointSlice<T>`) split into `(ptr, len)` pairs and reassemble at kernel entry, while structs and closures pass by value as a single `byval` `.param` matching `rustc`'s exact field offsets.

## Block (Thread Block / CTA)
A group of up to 1,024 threads scheduled onto one Streaming Multiprocessor (SM) that share on-chip `SharedArray` memory and synchronize via `thread::sync_threads()`.

## Cluster (Thread Block Cluster)
A Hopper+ (`sm_90+`) group of co-scheduled thread blocks within one GPC that can synchronize via `cluster::cluster_sync()` and read/write each other's shared memory directly through Distributed Shared Memory (DSMEM, `cluster::map_shared_rank`). Declared with `#[cluster_launch(x, y, z)]`.

## Codegen Backend (`rustc-codegen-cuda` + `cuda-oxide-codegen`)
`rustc-codegen-cuda` is the custom `rustc` dylib that collects `#[kernel]` call graphs through `rustc_public` while delegating host code to LLVM. `cuda-oxide-codegen` is the `rustc`-free compiler engine that runs `mem2reg`, `#[verify]`, `mir-transforms`, and LLVM / `libNVVM` / CUTLASS codegen.

## `cuda-async`
Shared async host crate (`cuda-async/` at the repository root) providing lazy `DeviceOperation` graphs, `DeviceFuture` (`cuLaunchHostFunc` wakeups), `DeviceBox<T>` (`cuMemFreeAsync` on drop), and round-robin stream-pool scheduling.

## `cuda-core`
Shared host Driver API crate (`cuda-core/` at the repository root) providing RAII `CudaContext`, `CudaStream`, `DeviceBuffer<T>`, `PinnedHostBuffer<T>`, `CudaGraph`, Virtual Memory Management (`vmm`), and peer access (`peer`).

## `cuda-device`
The `#![no_std]` device library providing GPU indexing (`thread::*`), `DisjointSlice`, `SharedArray`, `ConstantMemory`, `warp::*` collectives, scoped atomics, `mbarrier`, TMA, `wmma` / `wgmma` / `tcgen05`, and debug macros.

## `cute-rs` (preview)
Typed Rust frontend for CUTLASS CuTe layouts (`cute-layout`), swizzles, TMA pipelines, and Tensor Core MMAs (`cute-rs-preview/`), compiled ahead of time through `dialect-cute` and NVIDIA's CUTLASS 4.8.1 compiler for `sm_100a`, `sm_103a`, `sm_107a`, and `sm_120a`.

## `DisjointSlice<T, IndexSpace>`
Safe mutable output slice for kernels. Grants `&mut T` only when indexed with a matching `ThreadIndex<'kernel, IndexSpace>` (`Index1D`, `Index2D<S>`, `Runtime2DIndex`, `LinearTiles<N>`, or `RowMajorTiles`), preventing cross-thread write races without `unsafe`.

## HMM (Heterogeneous Memory Management)
Linux kernel + NVIDIA driver feature (Turing+, Linux 6.1.24+) that lets GPU threads dereference ordinary host stack or heap pointers via demand page faults (used automatically by non-`move` reference closures).

## Lane & Warp
A **warp** is 32 consecutive threads executing instructions in lockstep (SIMT). Each thread's position `0..31` within its warp is its **lane** (`warp::lane_id()`). Lanes exchange registers directly in ~1 cycle via `warp::shuffle_{xor,down,up}`.

## Lean 4 Verification (`#[verify(...)]`, preview)
Compile-time formal verification pass (`lean-exporter` + `oxide-proofs-preview/`). Transcribes `PostMem2Reg` MIR 1-to-1 into Lean 4 to prove `no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`, `uniform_barriers`, and `tmem_lifecycle`, then erases proven `mir.assert` bounds checks before PTX lowering.

## LTOIR (Link-Time Optimized IR)
Binary device IR produced by `libNVVM` and linked by `nvJitLink`, enabling cross-language device calls between Rust (`#[device]`), CUDA C++ / CCCL, MathDx (`cuFFTDx`, `cuBLASDx`), and cuTile [Tile Libraries](../advanced/tile-libraries.md) (`#[tile_export]`).

## `ManagedBarrier` (`mbarrier`)
Hardware asynchronous barrier in shared memory on Hopper+ (`sm_90+`) that tracks both thread arrivals and TMA byte transactions. `ManagedBarrier` / `TmaBarrierHandle` encode `Uninit -> Ready -> Invalidated` in Rust types.

## Pliron
Pure-Rust, MLIR-inspired compiler IR framework (`pliron =0.20.0`) using generational arenas, typed dialects, `PassManager` / `AnalysisManager`, and `DialectConversion`.

## `PreparedLaunch<K>`
Host-side proof token returned by `module.prepare_<kernel>(...)` when a kernel declares `#[launch_contract(...)]`. Validates dimensionality, exact block shape, `requires` buffer preconditions, shared memory, and cluster/cooperative residency once on the CPU so launching `K` is safe.

## PTX & `cubin` (SASS)
**PTX** is NVIDIA's virtual GPU assembly ISA (JIT-compiled at load time by the CUDA driver). A **`cubin`** contains architecture-specific native **SASS** machine instructions assembled ahead of time by `ptxas`, `nvJitLink`, or CUTLASS.

## `SharedArray<T, N, ALIGN>`
Compile-time-sized per-block shared memory (`addrspace(3)`), declared as `static mut` inside a kernel. Use `ALIGN = 128` for TMA destinations. Safe without `unsafe` when proved by `#[verify(no_oob_idx, no_data_race, uniform_barriers)]`.

## SM (Streaming Multiprocessor)
Core execution unit of an NVIDIA GPU containing warp schedulers, register files, L1 / shared memory, TMA engine, and Tensor Cores.

## Tensor Cores (`wmma`, `wgmma`, `tcgen05`)
Dedicated matrix multiply-accumulate hardware units: warp-level `mma.sync` (`cuda_device::wmma`, `sm_75+` and `sm_120a`), Hopper 4-warp `wgmma` (`sm_90a`), and Blackwell single-thread-issued 5th-gen `tcgen05` (`sm_100a` / `sm_107a`) accumulating into **Tensor Memory (`TMEM`)** managed by `TmemGuard`.

## `ThreadIndex<'kernel, IndexSpace>`
Unforgeable `!Send + !Sync + !Copy + !Clone` thread coordinate witness minted by `thread::index_1d()`, `index_2d::<S>()`, or `index_2d_runtime(&slice)` to unlock safe `DisjointSlice` writes.

## TMA (Tensor Memory Accelerator)
Hopper+ (`sm_90+`) hardware DMA engine that copies 1D-5D tiles asynchronously between global and 128B-aligned shared memory (including cross-CTA cluster multicast) from a 128-byte host-encoded `TmaDescriptor`.
