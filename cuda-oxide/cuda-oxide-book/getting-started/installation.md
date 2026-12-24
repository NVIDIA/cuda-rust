# Installation

Everything you need to get `cargo oxide run vecadd` working on Linux. For native Windows (`x86_64-pc-windows-msvc`), see [Windows Setup](windows.md).

---

## Prerequisites

| Requirement      | Version             | Notes                                               |
|:-----------------|:--------------------|:----------------------------------------------------|
| **Linux**        | Ubuntu 24.04 tested | `x86_64` and `aarch64`                              |
| **NVIDIA GPU**   | Turing+ (`sm_75+`)  | Driver 580+ (CUDA 13.x driver, loaded at run time)  |
| **CUDA Toolkit** | 13.0+               | `nvcc`, `cuda.h`, and `curand.h`                    |
| **Clang**        | 21+                 | `clang-21` headers for `bindgen` (`cuda-bindings`)  |
| **Rust**         | `1.99.1` (pinned)   | Pinned in `cuda-oxide/rust-toolchain.toml`          |
| **LLVM**         | 21+ (optional)      | Bundled via `rustup`'s `llvm-tools` (LLVM 23 NVPTX) |

Two details worth knowing up front:

- **No build-time `libcuda` link**: `cuda-bindings` loads `libcuda` on the first driver call, so `cargo oxide build` and `pipeline` work on machines without a GPU or driver. Running a binary without a CUDA 13.x driver (R580+) fails on that first call with `CUDA_ERROR_NOT_INITIALIZED` and prints the paths it tried.
- **Target floor**: Without `--arch`, builds default to `sm_80` (or your detected GPU during `cargo oxide run` if older, such as `sm_75`). Hopper (`sm_90a`) and Blackwell (`sm_100a`, `sm_120a`) features require matching hardware or `--arch`.

---

## Fastest Paths: Dev Container or Nix

If you use either of these, you can skip the manual CUDA, Clang, LLVM, Rust, and Lean 4 steps below. Both still use the **host** NVIDIA driver (R580+).

### Dev Container

`cuda-oxide/.devcontainer/` ships CUDA 13.0, LLVM 21, Clang 21, Lean 4 (`v4.33.1`), and the pinned Rust toolchain. You only need an NVIDIA GPU, an R580+ driver, and Docker with the NVIDIA Container Toolkit.

Open `cuda-oxide/` in VS Code / Cursor and pick **Reopen in Container**, or run from the repository root:

```bash
npx -y @devcontainers/cli up --workspace-folder ./cuda-oxide \
  --config ./cuda-oxide/.devcontainer/devcontainer.json

npx -y @devcontainers/cli exec --workspace-folder ./cuda-oxide \
  --config ./cuda-oxide/.devcontainer/devcontainer.json cargo oxide doctor

npx -y @devcontainers/cli exec --workspace-folder ./cuda-oxide \
  --config ./cuda-oxide/.devcontainer/devcontainer.json cargo oxide run vecadd
```

### Nix (`flake.nix`)

With [Nix](https://nixos.org/download/) flakes enabled on `x86_64` or `aarch64` Linux, `cuda-oxide/flake.nix` provides a reproducible shell with CUDA 13, Clang/libclang, Lean 4 (`v4.33.1`), `cargo-oxide`, and the pinned Rust toolchain:

```bash
cd cuda-oxide
nix develop
cargo oxide run vecadd
```

To scaffold a standalone project without cloning this repo:

```bash
nix run 'github:NVIDIA/cuda-rust?dir=cuda-oxide#new' -- my-project
cd my-project && nix develop
```

Or add the flake to an existing project:

```bash
nix flake init -t 'github:NVIDIA/cuda-rust?dir=cuda-oxide'
nix develop
```

---

## Manual Setup

### 1. CUDA Toolkit

Install CUDA 13.0+ from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads) (including cuRAND headers, `libcurand-dev` on Ubuntu) and add it to `PATH`:

```bash
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
```

:::{tip}
If CUDA lives in a non-default path, set `CUDA_TOOLKIT_PATH` to the root containing `include/cuda.h`. When neither `CUDA_TOOLKIT_PATH` nor `CUDA_HOME` is set, discovery probes `/usr/local/cuda-13.3`, `/usr/local/cuda-13.2`, `/usr/local/cuda-13`, and `/usr/local/cuda` in that order, picking the first CUDA 13.0+ install. `cargo oxide doctor` shows which root won.
:::

(installation-toolkit-driver-compatibility)=

#### Toolkit and driver compatibility

CUDA minor-version compatibility lets a newer toolkit run precompiled `cubin`s on an older R580+ driver, **not** newer PTX:

```text
cubin ───────────────────────────► driver loads finished GPU code
PTX   ──► driver JIT-compiles ───► fails with error 222 if PTX is newer than driver
```

Normal `cuda-oxide` builds emit PTX via LLVM `llc` (for example PTX 8.7, accepted by driver 580). The `libNVVM` / `nvJitLink` path emits PTX matching the selected CUDA Toolkit (for example CUDA 13.3 emits PTX 9.3, which needs driver 610+ and fails on driver 580 with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, error 222).

If you hit error 222, either upgrade the host driver or point at an older CUDA 13.x toolkit:

```bash
CUDA_TOOLKIT_PATH=/usr/local/cuda-13.0 cargo oxide run <example> --arch sm_86
```

See the [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) and [minor-version compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) for exact driver tables.

### 2. Clang (for host `cuda-bindings`)

`cuda-bindings` runs [`bindgen`](https://github.com/rust-lang/rust-bindgen), which needs both `libclang.so` and Clang's own `stddef.h` header (`cargo oxide doctor` checks both):

```bash
sudo apt install clang-21 libclang-21-dev libclang-common-21-dev
```

If `apt.llvm.org` installed `clang-21` without an unversioned `clang` symlink on Ubuntu 24.04 / DGX-OS, register the alias:

```bash
sudo update-alternatives --install /usr/bin/clang   clang   /usr/bin/clang-21   100
sudo update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-21 100
```

### 3. Rust Toolchain

`cuda-oxide/rust-toolchain.toml` pins stable Rust `1.99.1` and its components, so `rustup` installs them automatically inside `cuda-oxide/`. To install manually:

```bash
rustup toolchain install 1.99.1
rustup component add rust-src rustc-dev rust-analyzer clippy rustfmt llvm-tools --toolchain 1.99.1
```

- **Required to build**: `rust-src` (device `core` cross-build), `rustc-dev` (compiler internals for the backend), and `llvm-tools` (ships LLVM 23 `llc` with NVPTX enabled).
- **Tooling**: `rust-analyzer` (IDE), `clippy` (lints), and `rustfmt` (`cargo oxide fmt`).

### 4. System LLVM 21+ (optional)

Because `llvm-tools` in `1.99.1` already bundles an NVPTX-capable `llc`, a separate system LLVM install is optional. If you want to use a distro LLVM instead, the pipeline probes `$CUDA_OXIDE_LLC`, then `rustup`'s `llc`, then `llc-23`, `llc-22`, and `llc-21` on `PATH`:

```bash
sudo apt install llvm-21
llc-21 --version | grep nvptx
```

LLVM 21 is the floor because LLVM 20 and earlier lack the TMA, `tcgen05`, and WGMMA intrinsics emitted for Hopper and Blackwell.

### 5. Official CUTLASS Compiler (optional, for `cute-rs`)

The [`cute-rs`](../cute/overview.md) preview compiles through NVIDIA's pinned CUTLASS 4.8.1 compiler (`x86_64` and `aarch64` Linux, CUDA 13). Install it once into Cargo's data directory:

```bash
cargo oxide toolchain install cutlass
```

Then select it per build with `CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir` (see [Build with the CUTLASS Compiler](../cute/build-with-cutlass.md)):

```bash
CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir \
  cargo oxide build elementwise_cute --arch sm_120a
```

(installation-lean-verifier)=

### 6. Lean 4 Verifier (optional, for `#[verify]`)

Kernels annotated with `#[verify(...)]` (preview; see [Provably Safe Kernels](../gpu-safety/verified-kernels.md)) run compile-time proofs in Lean `v4.33.1` (`cuda-oxide/oxide-proofs-preview/`). Unannotated kernels do not need Lean.

On a manual host setup, install [Elan](https://github.com/leanprover/elan) with the pinned toolchain:

```bash
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
  | sh -s -- -y --default-toolchain leanprover/lean4:v4.33.1
export PATH="$HOME/.elan/bin:$PATH"
lake --version
```

`cargo-oxide` builds `oxide-proofs-preview/` automatically on first use (or during `cargo oxide setup` / `update`).

---

## `cargo-oxide` CLI

Inside the `cuda-oxide/` directory, `cargo oxide` works out of the box via a workspace alias. For standalone projects outside this repo, install it with the pinned toolchain:

```bash
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git cargo-oxide
```

On first run, `cargo-oxide` builds and caches `librustc_codegen_cuda.so` under `~/.cargo/cuda-oxide/` using an atomic rename, so concurrent `rustc` invocations never observe a half-written library:

```{figure} images/backend-install-by-rename.svg
:align: center
:width: 100%

Atomic backend cache install: `cargo-oxide` writes a sibling temporary file and renames it into place so running `rustc` processes keep the old inode and new processes open a complete `.so`.
```

### Command reference

Every visible subcommand exposed by `cargo oxide --help`:

| Command         | Description                                                            |
|:----------------|:-----------------------------------------------------------------------|
| `run`           | Build and run an example or project                                    |
| `sanitize`      | Build and run under NVIDIA Compute Sanitizer                           |
| `build`         | Compile an example or project without running                          |
| `fuzz-schedule` | Perturb generated PTX instruction schedules to surface race bugs       |
| `tilelib`       | Package `#[tile_export]` functions as a cuTile `.tilelib`              |
| `test`          | Run Cargo tests through the cuda-oxide backend                         |
| `emit-ltoir`    | Compile device code to a binary `.ltoir` artifact (`--arch` required)  |
| `pipeline`      | Print every compilation stage (MIR, `dialect-mir`, LLVM IR, PTX)       |
| `lean-export`   | Export a kernel's MIR and generated Lean 4 safety theorems             |
| `debug`         | Build with debug info and launch `cuda-gdb`                            |
| `list`          | List bundled workspace examples and their GPU/SDK requirements         |
| `inspect`       | Build and print the generated PTX only                                 |
| `fmt`           | Format all crates (SIMT workspace, backend, fixtures, and examples)    |
| `new`           | Scaffold a standalone `cuda-oxide` project (`--async` for `cuda-async`)|
| `clean`         | Remove local `target/` dirs and generated device artifacts             |
| `doctor`        | Validate Rust, CUDA, Clang, LLVM, GPU driver, and optional tools       |
| `setup`         | Build and cache the codegen backend                                    |
| `update`        | Rebuild the cached codegen backend after compiler or pin changes       |
| `toolchain`     | Install managed toolchains (`cargo oxide toolchain install cutlass`)   |

Pass `--help` to any subcommand to see its flags.

### Optional host linker (`CUDA_OXIDE_LINKER=wild`)

To link host ELF binaries with [Wild](https://github.com/wild-linker/wild) instead of `rust-lld`, install `wild-linker` and set `CUDA_OXIDE_LINKER=wild` (in your shell or under `[env]` in `.cargo/cuda-oxide.toml`):

```bash
cargo install wild-linker
CUDA_OXIDE_LINKER=wild cargo oxide run vecadd
```

Device code generation and `.oxart` artifact finalization are unaffected.

---

## Verify Your Setup

```bash
cargo oxide doctor
cargo oxide run vecadd
```

`doctor` runs without a GPU or toolkit installed and pinpoints anything missing. Once green, `cargo oxide run vecadd` compiles the kernel, launches it on GPU 0, and prints `✓ SUCCESS: All 1024 elements correct!`.

:::{tip}
**Quick fixes for common `doctor` failures:**

- `No working llc found`: run `rustup component add llvm-tools --toolchain 1.99.1`, or set `CUDA_OXIDE_LLC=/usr/bin/llc-21`.
- `'stddef.h' file not found`: install Clang headers (`sudo apt install clang-21 libclang-common-21-dev`).
- `cuda.h not found`: set `CUDA_TOOLKIT_PATH` to your CUDA 13.0+ install root.
- `rust-src` / `rustc-dev` missing: run `rustup component add rust-src rustc-dev --toolchain 1.99.1`.
- `could not locate 'lake'`: needed only for `#[verify(...)]` kernels; see {ref}`Lean 4 Verifier <installation-lean-verifier>`.
:::
