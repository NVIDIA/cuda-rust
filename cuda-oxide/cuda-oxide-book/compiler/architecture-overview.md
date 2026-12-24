# Architecture Overview

When you annotate a Rust function with `#[kernel]` and run `cargo oxide build`, `rustc` type-checks and borrow-checks it alongside your CPU code, and `cuda-oxide` compiles the GPU functions into an embedded device bundle. This section walks through how the compiler is put together. If you only want to write and launch kernels, you can skip straight to the earlier guides; if you want to understand the pipeline or contribute a pass, start here.

---

## Three Layers, One `cargo` Build

Rather than writing a separate Rust parser or a custom PTX register allocator from scratch, `cuda-oxide` leans on existing compilers where they are strongest and owns the GPU-specific middle-end in pure Rust:

- **Frontend (`rustc 1.99.1` + `rustc_public`)**: Pinned stable `rustc` handles parsing, name resolution, type inference, borrow checking, trait dispatch, monomorphization, and MIR optimizations. `rustc-codegen-cuda` reads the resulting monomorphized functions through `rustc_public` (Stable MIR).
- **Middle-end (`pliron`)**: [Pliron](https://github.com/vaivaswatha/pliron) is an MLIR-style compiler IR framework written in pure Rust (`cargo build`, no C++ or CMake). `mir-importer` translates Stable MIR into Pliron dialects (`dialect-mir`, `dialect-nvvm`, and `dialect-cute`), and `cuda-oxide-codegen` runs SSA promotion (`mem2reg`), optional Lean 4 formal verification (`#[verify]`), and `mir-transforms` optimizations.
- **Backends (LLVM / `libNVVM` and CUTLASS MLIR)**:
  - **Native SIMT (`cuda-device`, default)**: `mir-lower` lowers `dialect-mir` to `pliron-llvm`, `llvm-export` prints textual `.ll`, and either LLVM (`opt` + `llc`) emits PTX or `libNVVM` + `nvJitLink` emit LTOIR / cubins.
  - **Typed CuTe (`cute-rs`, preview)**: `cuda-oxide-mlir-export` prints `cute` + `nvvm` MLIR and compiles it through NVIDIA's pinned CUTLASS 4.8.1 compiler (`libCutlassCompiler.so`) into a validated cubin.

```{note}
Everything up to textual `.ll` or MLIR emission is written in Rust. For native PTX builds, the pinned Rust `1.99.1` toolchain already bundles an NVPTX-enabled LLVM 23 `llc` via `llvm-tools`, so fresh clones need no separate LLVM install.
```

---

## The Pipeline at a Glance

```{figure} images/compiler-pipeline.svg
:align: center
:width: 100%

From Rust source to an embedded `.oxart` bundle: `rustc` produces Stable MIR, `mir-importer` builds a Pliron module, `cuda-oxide-codegen` promotes locals to SSA, runs `#[verify]` proofs and `mir-transforms` passes, lowers through the selected backend, and embeds the resulting device artifact into the host binary.
```

Step by step:

1. **Macro expansion (`cuda-macros`)**: `#[kernel]` and `#[device]` stamp functions into the reserved `cuda_oxide_kernel_<hash>_*` / `cuda_oxide_device_<hash>_*` namespace (defined in `reserved-oxide-symbols`), while `#[cuda_module]` generates typed host loaders and launch methods.
2. **`rustc` frontend**: Parses, type-checks, borrow-checks, monomorphizes generics and closures, and runs MIR optimizations (with `JumpThreading` disabled so GPU barriers are never duplicated across branches, and `-Z always-encode-mir` enabled so cross-crate callees retain MIR).
3. **Collection and Stable MIR (`rustc-codegen-cuda`)**: Scans monomorphized items for device roots, walks their call graph to collect reachable device functions, and bridges each `Instance` to `rustc_public`.
4. **MIR import (`mir-importer`)**: Translates Stable MIR bodies into a shared Pliron module (`dialect-mir` for Rust types and control flow, `dialect-nvvm` for GPU intrinsics, and `dialect-cute` for `cute-rs` operations), initially using per-local `mir.alloca` stack slots.
5. **Preparation and `#[verify]` (`cuda-oxide-codegen`)**: Promotes stack slots to SSA (`pliron::opts::mem2reg`), runs Lean 4 safety proofs via `lean-exporter` on `#[verify(...)]` kernels (erasing proven `mir.assert` bounds checks before unrolling), and runs `mir-transforms` passes (such as `#[unroll]` and aggregate forwarding) through Pliron's `PassManager` and `AnalysisManager`.
6. **Backend lowering**:
   - **Native SIMT**: `mir-lower` converts `dialect-mir` to `pliron-llvm` via `DialectConversion` (`nvvm-transforms` legalizes the module when targeting `libNVVM`), `llvm-export` emits `.ll`, and `opt` + `llc` (or `libNVVM` + `nvJitLink`) produce PTX, LTOIR, or a cubin.
   - **CUTLASS MLIR (`cute-rs`)**: `dialect-cute` verifies whole-module layout and pipeline contracts, `cuda-oxide-mlir-export` prints CUTLASS 4.8.1 MLIR, and `libCutlassCompiler` compiles a cubin.
7. **Artifact packaging (`oxide-artifacts`)**: The compiled GPU payload and target metadata are wrapped in an `.oxart` bundle and linked directly into the host executable, so `kernels::load(&ctx)` needs no loose `.ptx` files at runtime.

---

## Crate Map

Here is every crate in the workspace and its role:

| Crate                     | Role                                                                |
|:--------------------------|:--------------------------------------------------------------------|
| `rustc-codegen-cuda`      | Custom `rustc` backend: collects device functions, delegates host   |
| `mir-importer`            | Translates `rustc_public` Stable MIR into Pliron dialects           |
| `cuda-oxide-codegen`      | `rustc`-free pipeline driver: prep, passes, PTX / LTOIR / CUTLASS   |
| `dialect-mir`             | Pliron dialect for Rust MIR types, places, and control flow         |
| `dialect-nvvm`            | Pliron dialect for NVIDIA GPU intrinsics (`tid`, warps, TMA, MMA)   |
| `dialect-cute`            | Pliron dialect for typed `cute-rs` tensors, pipelines, and MMA      |
| `dialect-iket`            | Pliron dialect for in-kernel event tracing                          |
| `iket-lower`              | Instrumentation lowering passes for `dialect-iket`                  |
| `dialect-ptx`             | Pliron dialect for structured terminal PTX                          |
| `mir-transforms`          | `PassManager` optimizations on `dialect-mir` (loop unrolling, etc.) |
| `mir-lower`               | `DialectConversion` lowering from `dialect-mir` to `pliron-llvm`    |
| `nvvm-transforms`         | Legalizes `pliron-llvm` modules for legacy or modern `libNVVM`      |
| `llvm-export`             | Re-exports `pliron-llvm` and prints textual `.ll` LLVM IR           |
| `cuda-oxide-mlir-export`  | CUTLASS 4.8.1 MLIR exporter profiles for `cute-rs`                  |
| `lean-exporter`           | Preview: transcribes `PostMem2Reg` MIR into Lean 4 for `#[verify]`  |
| `cargo-oxide`             | CLI driver (`cargo oxide build`, `run`, `pipeline`, `sanitize`, ...) |
| `cuda-device`             | `#![no_std]` device library: threads, warps, barriers, TMA, MMA     |
| `cute-layout`             | Shared `no_std` CuTe layout algebra, swizzles, and static proofs    |
| `cutlass-primitives`      | Typed instruction-level CUDA primitives and kernel ABI carriers     |
| `cute-rs`                 | Typed CuTe tensors, tiles, TMA pipelines, and Tensor Core MMA       |
| `cuda-macros`             | Proc macros (`#[cuda_module]`, `#[kernel]`, `#[verify]`, ...)       |
| `cuda-host`               | Typed module loaders, `PreparedLaunch`, `KernelFamily`, LTOIR       |
| `cuda-core`               | Shared host Driver API wrappers (`CudaContext`, `DeviceBuffer`, VMM)|
| `cuda-core-derive`        | `#[derive(DeviceCopy)]` macro for `cuda-core`                       |
| `cuda-async`              | Shared lazy `DeviceOperation` graph and stream-pool scheduler       |
| `cuda-bindings`           | Shared `bindgen` FFI to `cuda.h` (`libcuda` loaded at run time)     |
| `cuda-repr`               | Shared `no_std` representation contracts between host and device    |
| `cuda-intrinsics`         | Generated low-level CUDA intrinsic ABI declarations                 |
| `cuda-intrinsics-gen`     | Catalog resolver, PTX prober, and deterministic source generator    |
| `cuda-target-spec`        | Shared `sm_XX` / `compute_XX` target parser and PTX floor tables    |
| `cuda-toolkit-discovery`  | CUDA Toolkit discovery across Linux and Windows                     |
| `cuda-artifact-finalizer` | Driver-independent NVVM IR, LTOIR, and PTX finalization             |
| `oxide-artifacts`         | `.oxart` embedded device bundle format shared with `cuda-core`      |
| `oxide-tile-export`       | Shared metadata for `#[tile_export]` and `cargo oxide tilelib`      |
| `oxide-tilebc`            | Pure-Rust Tile IR bytecode writer for `.tilelib` interfaces         |
| `oxide-tile-provider-sys` | Build-time FFI bindings to the Tile IR linkage provider C ABI       |
| `oxide-tile-provider`     | On-demand LTOIR linkage provider runtime for parametric tile libs   |
| `libnvvm-sys`             | `dlopen` bindings to `libNVVM`                                      |
| `nvjitlink-sys`           | `dlopen` bindings to `nvJitLink`                                    |
| `ptx-parse`               | Lossless structural parser over PTX assembly text                   |
| `ptx-schedule`            | PTX `nanosleep` schedule-perturbation fuzzer                        |
| `reserved-oxide-symbols`  | Shared `cuda_oxide_*` symbol and env-var naming contract            |
| `fuzzer`                  | Differential CPU/GPU MIR fuzzing harness (`rustlantis` adapter)     |

### Dependency flow

```{figure} images/crate-dependency-flow.svg
:align: center
:width: 100%

Only `rustc-codegen-cuda` and `mir-importer` depend on `rustc_public`. Every optimization pass, verifier, and backend exporter downstream runs on `rustc`-free Pliron IR.
```

Keeping `rustc_private` confined to the thin entry boundary means `cuda-oxide-codegen`, `mir-transforms`, `mir-lower`, `lean-exporter`, and all dialect crates compile with ordinary Cargo commands, fast unit tests, and zero compiler-internal coupling.

---

## Host / Device Split

```{figure} images/host-device-split.svg
:align: center
:width: 100%

One `cargo oxide` command runs `rustc` once: GPU functions compile into an `.oxart` bundle while CPU code compiles through `rustc_codegen_llvm`, linking both into one binary.
```

When `cargo oxide run vecadd` invokes Cargo, it passes `-Z codegen-backend=librustc_codegen_cuda.so`:

1. **Every crate passes through `rustc` normally**: For crates with no `#[kernel]` or `#[device]` functions, `rustc-codegen-cuda` simply delegates straight to `rustc_codegen_llvm` while `-Z always-encode-mir` keeps optimized MIR in `.rmeta` for downstream kernels.
2. **Crates with kernels run both tracks**: `rustc-codegen-cuda` collects the kernel call graph (lazily pulling needed generic and helper MIR from dependency `.rmeta` blobs), compiles the device module through `mir-importer` and `cuda-oxide-codegen`, embeds the `.oxart` bundle, and then hands the crate to `rustc_codegen_llvm` so `main()`, CLI code, and Tokio compile as usual.
3. **Shared functions work on both sides**: A pure helper called by both CPU tests and a `#[kernel]` is compiled once by LLVM for the host and once by `cuda-oxide` for the GPU, with identical `rustc` type checking and diagnostics.

---

## What `rustc` Gives Us Up Front

Because `cuda-oxide` plugs in after `rustc`'s frontend and MIR optimizer, GPU kernels inherit standard Rust language features without reimplementing them:

| `rustc` Stage        | Payoff on the GPU                                                    |
|:---------------------|:---------------------------------------------------------------------|
| **Type checking**    | Errors surface with normal Rust spans before PTX codegen starts      |
| **Borrow checking**  | Host buffers cannot alias; `DisjointSlice` and `#[verify]` extend it |
| **Monomorphization** | Generic kernels (`map<f32, _>`) and const generics stamp out cleanly |
| **Trait resolution** | Static dispatch resolves before codegen with zero vtables            |
| **Closures**         | Captures lower to ordinary structs passed across the launch ABI      |
| **Pattern matching** | `enum`s and `match` arms arrive as explicit `SwitchInt` CFGs         |
| **MIR optimization** | Inlining, constant folding, and dead-code cleanup run before import  |

---

## Where to Go Next

- **[Pliron: MLIR-Style IR in Rust](pliron.md)**: Arenas, `Ptr<T>`, def-use chains, and op interfaces.
- **[`rustc_public` and Toolchain Pinning](rustc-public.md)**: How we pair Stable MIR with pinned stable Rust `1.99.1`.
- **[`rustc-codegen-cuda`](rustc-codegen-cuda.md)**: Backend loading, call-graph collection, and cross-crate `.rmeta` MIR.
- **[The MIR Importer](mir-importer.md)**: Translating Stable MIR into `dialect-mir` and `mem2reg` SSA.
- **[Compiler Optimizations](compiler-optimizations.md)**: `mir-transforms`, `PassManager`, loop unrolling, and stack-spill diagnostics.
- **[Pliron Dialects](mlir-dialects.md)**: Operations and types across `dialect-mir`, `pliron-llvm`, and `dialect-nvvm`.
- **[The Lowering Pipeline](lowering-pipeline.md)**: `DialectConversion` to LLVM IR, debug scopes, and `llc` / `libNVVM`.
- **[Adding New Intrinsics](adding-new-intrinsics.md)**: End-to-end walkthrough of how a GPU intrinsic lowers to PTX.
- **[Catalog-Generated Intrinsics](catalog-generated-intrinsics.md)**: Extending `intrinsics/overlay/*.toml` and `abi-v1.toml` via `cuda-intrinsics-gen`.
- **[Fuzzing and Differential Testing](fuzzing-and-differential-testing.md)**: Stress-testing codegen with `rustlantis` custom-MIR seeds.
