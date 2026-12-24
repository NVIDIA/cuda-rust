# The Rust + GPU Ecosystem

Several active projects target GPUs from Rust, each with a different design center. Here is where `cuda-oxide` fits alongside its neighbors.

---

## Landscape at a Glance

| Project          | Approach                        | Target              | Design Center                                    |
|:-----------------|:--------------------------------|:--------------------|:-------------------------------------------------|
| **cuda-oxide**   | `rustc` backend (Stable MIR)    | NVIDIA PTX / SASS   | Native SIMT, `#[verify]`, and `cute-rs` in Rust  |
| **cutile-rs**    | Tile IR DSL + JIT/AOT runtime   | NVIDIA Tile IR      | Tile-level CUDA kernels (sibling in `cuda-rust`) |
| **rust-cuda**    | `rustc` backend (NVVM IR)       | NVIDIA PTX          | Rust-first language ergonomics on NVIDIA GPUs    |
| **Rust-GPU**     | `rustc` backend (SPIR-V)        | Vulkan / Metal / DX | Graphics shaders and portable SPIR-V compute     |
| **CubeCL**       | Proc-macro DSL + JIT runtime    | CUDA / ROCm / WGPU  | Cross-vendor compute kernels (powers Burn)       |
| **std::offload** | `rustc` + LLVM offload (nightly)| NVIDIA / AMD / Intel| Implicit accelerator offload of CPU loops        |
| **cudarc**       | Host Driver/Runtime bindings    | NVIDIA              | Safe host bindings for launching external PTX/C++|
| **wgpu**         | WebGPU runtime + WGSL / Naga    | Cross-platform      | Portable graphics and compute via shader DSLs    |

---

## How `cuda-oxide` Relates to Neighboring Projects

- **`cutile-rs` (in the same `NVIDIA/cuda-rust` repository)**: Expresses computation over whole tiles compiled through CUDA Tile IR, whereas `cuda-oxide` gives explicit thread-, warp-, shared-memory-, and instruction-level SIMT control (plus typed `cute-rs` layouts). Both share `cuda-bindings`, `cuda-core`, and `cuda-async` at the repository root and interoperate on the same CUDA stream (and intra-kernel via [Tile Libraries](../advanced/tile-libraries.md)).
- **`rust-cuda`**: Also uses a custom `rustc` backend targeting NVIDIA GPUs. `rust-cuda` focuses on bringing general Rust idioms and `std`-like abstractions onto the device, whereas `cuda-oxide` brings the full CUDA hardware model (explicit SIMT, TMA, WGMMA, `tcgen05` / `TMEM`, clusters, LTOIR C++ FFI, and Lean 4 kernel verification) into safe Rust on a pinned stable toolchain. We collaborate regularly with the `rust-cuda` maintainers.
- **`Rust-GPU`, `CubeCL`, and `wgpu`**: Best when cross-vendor portability (Vulkan, Metal, DirectX, ROCm, WebGPU) matters more than direct access to NVIDIA-specific hardware units like TMA, DSMEM, and 5th-gen Tensor Cores.
- **`cudarc`**: A standalone host library for launching prebuilt PTX or cubins. `cuda-oxide` ships its own integrated host stack (`cuda-core` + `cuda-host`), though PTX emitted by `cargo oxide` can be loaded by `cudarc` too.

---

## Get Involved

Questions, workload discussions, and bug reports are welcome on [Discord](https://discord.gg/ZUEr4AhH5C), [GitHub Discussions](https://github.com/NVIDIA/cuda-rust/discussions), or the [`NVIDIA/cuda-rust` issue tracker](https://github.com/NVIDIA/cuda-rust/issues).
