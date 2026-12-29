# The cuda-oxide Book

```{image} _static/images/banner-light.png
:alt: cuda-oxide: write CUDA (SIMT) kernels in pure Rust
:align: center
:width: 640px
:class: only-light mb-4
```

```{image} _static/images/banner-dark.png
:alt: cuda-oxide: write CUDA (SIMT) kernels in pure Rust
:align: center
:width: 640px
:class: only-dark mb-4
```

**cuda-oxide** compiles standard Rust directly to NVIDIA GPU code. Host and device code live in the same `.rs` file and build with one command: no DSLs, no separate `.cu` files, just Rust.

:::{note}
This book assumes you are comfortable with Rust (ownership, traits, generics). Later chapters on async pipelines also assume familiarity with `async`/`.await` and Tokio.

If you need a refresher, see [The Rust Programming Language](https://doc.rust-lang.org/book/), [Rust by Example](https://doc.rust-lang.org/rust-by-example/), or the [Async Book](https://rust-lang.github.io/async-book/).
:::

---

## Project Status

cuda-oxide (v0.5.0) is an early-stage alpha under active development: **expect rough edges, missing features, and API changes** between releases. Give it a spin on real workloads and let us know what works and what breaks.

---

## Quick Start

```rust
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(c_elem) = c.get_mut(idx) {
            *c_elem = a[i] + b[i];
        }
    }
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();

    // SAFETY: this package owns the embedded device bundle for `kernels`.
    let module = unsafe { kernels::load(&ctx).unwrap() };

    let a = DeviceBuffer::from_host(&stream, &[1.0f32; 1024]).unwrap();
    let b = DeviceBuffer::from_host(&stream, &[2.0f32; 1024]).unwrap();
    let mut c = DeviceBuffer::<f32>::zeroed(&stream, 1024).unwrap();

    let prepared = module
        .prepare_vecadd(LaunchConfig1D::new(1024u32.div_ceil(256), 256, 0))
        .unwrap();
    module.vecadd(&stream, &prepared, &a, &b, &mut c).unwrap();

    let result = c.to_host_vec(&stream).unwrap();
    assert_eq!(result[0], 3.0);
}
```

Once the [prerequisites](getting-started/installation.md) are installed, run it with `cargo oxide run vecadd`, or scaffold the same template in a standalone project with `cargo oxide new` (see [Writing Your First Kernel](getting-started/hello-gpu.md)).

:::{note}
`#[cuda_module]` embeds the compiled device bundle into your host binary and generates `kernels::load` plus typed launch methods. Adding `#[launch_contract]` gives you a safe two-step launch (`prepare_vecadd` + `vecadd`), covered in [Launching Kernels](gpu-programming/launching-kernels.md). Raw `LaunchConfig` launches and `cuda_launch!` stay available as `unsafe` escape hatches when you need custom geometry or runtime-loaded modules.
:::

---

## Why cuda-oxide?

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Rust on the GPU
:class-card: oxide-feature-card oxide-card-blue oxide-icon-gpu
Write GPU kernels with Rust's type system, generics, closures, and RAII host buffers. See [the safety model](gpu-safety/the-safety-model.md) for how multi-thread GPU safety works.
:::

:::{grid-item-card} SIMT Compiler
:class-card: oxide-feature-card oxide-card-violet oxide-icon-layers
A custom rustc codegen backend built on Stable MIR and Pliron that compiles pure Rust to PTX, LTOIR, and cubins. See the [architecture overview](compiler/architecture-overview.md).
:::

:::{grid-item-card} Async Pipelines
:class-card: oxide-feature-card oxide-card-amber oxide-icon-bolt
Build lazy `DeviceOperation` graphs, schedule across stream pools, and `.await` GPU completion without blocking host threads. See [async GPU programming](async-programming/the-device-operation-model.md).
:::

:::{grid-item-card} Typed CuTe (preview)
:class-card: oxide-feature-card oxide-card-emerald oxide-icon-grid
Encode layouts, swizzles, TMA pipelines, and Tensor Core MMA in Rust types with [cute-rs](cute/overview.md), compiled via CUTLASS 4.8.1 for Blackwell and Vera Rubin GPUs.
:::

:::{grid-item-card} Verified Kernels (preview)
:class-card: oxide-feature-card oxide-card-emerald oxide-icon-shield
Prove bounds, shared-memory race freedom, barrier uniformity, and async tcgen05 / TMEM lifecycles in Lean 4 with [`#[verify(...)]`](gpu-safety/verified-kernels.md), erasing proven checks before PTX codegen.
:::

:::{grid-item-card} Tooling & Interop
:class-card: oxide-feature-card oxide-card-blue oxide-icon-terminal
Embed .oxart GPU bundles into your host binary with `#[cuda_module]`, run sanitizers and cuda-gdb via [cargo oxide](getting-started/installation.md), or export [tile libraries](advanced/tile-libraries.md) to Tile C++ and Python.
:::

::::

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting Started

getting-started/installation
getting-started/windows
getting-started/hello-gpu
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Writing GPU Programs

gpu-programming/execution-model
gpu-programming/kernels-and-device-functions
gpu-programming/memory-and-data-movement
gpu-programming/virtual-memory-and-peer-access
gpu-programming/launching-kernels
gpu-programming/kernel-families
gpu-programming/closures-and-generics
gpu-programming/error-handling-and-debugging
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Safety on the GPU

gpu-safety/the-safety-model
gpu-safety/bounds-checks
gpu-safety/verified-kernels
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Async GPU Programming

async-programming/the-device-operation-model
async-programming/combinators-and-composition
async-programming/scheduling-and-streams
async-programming/concurrent-execution
async-programming/overlapping-transfers-and-compute
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Async Host Pipeline Walkthrough

projects/async-mlp-pipeline
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: CuTe in Rust (preview)

cute/overview
cute/support-matrix
cute/build-with-cutlass
cute/cutedsl-comparison
cute/layouts-and-tiling
cute/gemm-and-pipelines
cute/contracts
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Advanced GPU Features

advanced/shared-memory-and-synchronization
advanced/warp-level-programming
advanced/tensor-memory-accelerator
advanced/matrix-multiply-accelerators
advanced/cluster-programming
advanced/tile-libraries
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Inside the Compiler

compiler/architecture-overview
compiler/pliron
compiler/rustc-public
compiler/rustc-codegen-cuda
compiler/mir-importer
compiler/compiler-optimizations
compiler/mlir-dialects
compiler/lowering-pipeline
compiler/adding-new-intrinsics
compiler/catalog-generated-intrinsics
compiler/fuzzing-and-differential-testing
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Appendix

appendix/building-from-source
appendix/api-quick-reference
appendix/supported-features
appendix/cuda-cpp-comparison
appendix/ecosystem
appendix/glossary
```
