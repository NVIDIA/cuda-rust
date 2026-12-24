# Kernels and Device Functions

A **kernel** (`#[kernel]`) is a GPU entry point launched from the host across a grid of threads; a **device function** runs on the GPU when called by a kernel or another device function. This chapter covers both, along with `#[grid_constant]`, conditional compilation, loop unrolling, and `#[launch_bounds]`.

---

## `#[kernel]`: GPU Entry Points

A `#[kernel]` function returns `()` and writes outputs through mutable buffer views:

```rust
use cuda_device::{DisjointSlice, kernel, thread};

#[kernel]
pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
    if let Some((out, idx)) = c.get_mut_indexed() {
        let i = idx.get();
        *out = a[i] + b[i];
    }
}
```

`#[kernel]` places the function in the reserved `cuda_oxide_kernel_<hash>_<name>` namespace so the backend collector finds it, emits a PTX `.entry`, and generates typed host launch metadata when wrapped in `#[cuda_module]`.

### Allowed kernel parameters

- **Read-only slices (`&[T]`)**: Passed as `(ptr, len)` and reassembled at entry.
- **Mutable outputs (`DisjointSlice<T, IS>`, or `&mut [T]` with `#[verify]`)**: Passed as `(ptr, len)` (plus a 32-bit row width word for `Runtime2DIndex`).
- **Scalars, structs, and closures (`Copy`)**: Scalars pass directly; structs and closures pass by value as a single `byval` `.param` matching `rustc`'s layout.
- **No heap types (`Vec`, `String`, `Box`)**: Device code has no `#[global_allocator]` configured today.

### `#[grid_constant]` parameters (`sm_70+`)

Put `#[grid_constant]` on an elided-lifetime `&T` parameter (`T: Copy`, sized, non-zero size, no `UnsafeCell` or shared-memory pointers) when the kernel needs a grid-wide read-only address for a launch-supplied value such as a 128-byte TMA descriptor:

```rust
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Descriptor {
    pub bytes: [u8; 128],
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn consume(#[grid_constant] desc: &Descriptor) {
        // Every thread borrows the same read-only parameter-space storage
    }
}
```

The host passes `Descriptor` by value in the launch packet (no separate `cudaMalloc` needed), and every GPU thread borrows that parameter storage without copying it to per-thread `.local` memory. Generated host launchers for `#[grid_constant]` kernels are always `unsafe` because `Copy` alone cannot prove that raw device pointers embedded *inside* a descriptor (like a `CUtensorMap` base address) remain valid and unaliased until the stream finishes.

---

## Device Helper Functions and Inlining

Plain Rust functions called by a `#[kernel]` are discovered automatically by the call-graph collector and compiled for the GPU with no attribute required:

```rust
fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo { lo } else if x > hi { hi } else { x }
}
```

Only add `#[device]` when there is no local `#[kernel]` root to walk from:

| Kind                      | PTX Output          | Host Launchable? | Can Return Value? | When to Use                              |
|:--------------------------|:--------------------|:-----------------|:------------------|:-----------------------------------------|
| `#[kernel]`               | `.entry`            | Yes              | No (`()`)         | Host-launched GPU entry points           |
| Plain `fn`                | `.func` (or inlined)| No               | Yes               | Normal helpers called by local kernels   |
| `#[device]`               | `.func`             | No               | Yes               | Standalone device libs, cross-crate, FFI |

### Inlining control (`#[inline]`)

Standard Rust inline attributes carry straight through to LLVM and `libNVVM`: `#[inline]` lowers to `inlinehint`, `#[inline(always)]` to `alwaysinline`, and `#[inline(never)]` to `noinline` (emitting a real `call.uni` to a `.func` in PTX). Generic `#[device]` helpers keep folding const-generic parameters cleanly because the collector-boundary `#[inline(never)]` on their host stub is not forwarded to device IR:

```{figure} images/inline-intent-mapping.svg
:align: center
:width: 100%

`#[inline]`, `#[inline(always)]`, and `#[inline(never)]` recorded as `inline_intent` on `mir.func` and honored by `opt` and `llc`.
```

---

## Conditional Compilation (`--device-cfg`)

`#[cfg(...)]` works in device code like anywhere else in Rust. Prefer Cargo features (`#[cfg(feature = "ampere_up")]`) in `Cargo.toml` when possible; when you want to inject an ad-hoc `cfg` from the CLI without editing `Cargo.toml`, pass `--device-cfg NAME` from inside the crate directory:

```bash
cargo oxide build --device-cfg ampere_up --arch sm_86
```

Keep three caveats in mind: `--device-cfg` applies to both host and device compilation for that build, switches `cargo oxide build` into crate-local passthrough mode (no example name positional argument), and must be paired with a matching `--arch` and `check-cfg` lint allowlist in `Cargo.toml`:

```toml
[lints.rust]
unexpected_cfgs = { level = "warn", check-cfg = ["cfg(ampere_up)"] }
```

---

(loop-unrolling)=

## Loop Unrolling (`#[unroll]`, `#[unroll(N)]`, `#[nounroll]`)

Inside a `#[kernel]` or `#[device]` function, annotate counted `while` loops or `a..b` / `(a..b).rev()` `for` loops to control unrolling:

```rust
// Full unroll (compile-time trip count, including const-generic math like N / 8):
let mut i = 0;
#[unroll]
while i < 4 {
    acc += buf[i];
    i += 1;
}

// Partial unroll by 4 (runtime limit `n`, invariant positive or blockDim_x() step):
let mut j = thread::threadIdx_x();
#[unroll(4)]
while j < n {
    sum += input[j as usize];
    j += thread::blockDim_x();
}

// Keep rolled through MIR, LLVM, libNVVM, and ptxas (prevents register-spill unrolls):
let mut tap = 0;
#[nounroll]
while tap < 4 {
    out += weight(tap) * data[base + tap];
    tap += 1;
}
```

- **Supported loop shapes**: `#[unroll]` supports multiple `continue` and `break` exits; `#[unroll(N)]` (`N >= 2`) requires `<` or `<=` against an invariant bound with a single header exit and automatically appends a scalar remainder loop when `n` is not divisible by `N`.
- **Automatic local-array unrolling**: Unannotated constant-trip loops (`<= 64` trips) indexing a small local numeric array (`<= 512` B) unroll automatically so the array promotes to registers instead of spilling to `.local` memory (opt out per loop with `#[nounroll]`).
- **Fail-closed diagnostics**: Unsupported loop shapes or expansions exceeding 1,024 copies / 8,192 blocks / 65,536 ops emit a compiler warning pointing at the `#[unroll]` attribute and keep the loop rolled.

---

## `#[launch_bounds]` and Spill Diagnostics

`#[launch_bounds(max_threads, min_blocks)]` (placed after `#[kernel]`) emits `.maxntid` and `.minnctapersm` so `ptxas` caps per-thread register allocation to hit your target occupancy. (When combined with `#[launch_contract(block = (x, y, z))]`, `.reqntid` replaces `.maxntid`.)

If a `#[launch_bounds]` cap forces `ptxas` to spill registers to `.local` memory during cubin materialization (`--materialize-cubin`), `cuda-oxide` emits a span warning on the kernel:

```text
warning: kernel `cuda_oxide_kernel_a1b2c3d4_my_kernel` compiled with
         `#[launch_bounds(256, 2)]` and spills registers
  = note: ptxas reports 96 bytes spill stores and 96 bytes spill loads
  = help: relax `min_blocks_per_sm` or reduce register pressure
```

Relax `min_blocks`, reduce live state, or set `CUDA_OXIDE_NO_SPILL_WARN=1` if you benchmarked the spill tradeoff and want to keep it.

---

## Crate Filtering, `no_std`, and Diverging Helpers

```{figure} images/collector-traversal.svg
:align: center
:width: 100%

Starting from `#[kernel]` roots, the collector walks reachable callees across your crate, `cuda_device`, `core`, and other `no_std` crates, rejecting `std` at compile time.
```

Device code runs in an implicit `#![no_std]` environment with `panic=abort` trap semantics:

- `unwrap()`, `assert!`, and `panic!(...)` compile cleanly and execute a GPU `trap` instruction on failure (`CUDA_ERROR_ILLEGAL_INSTRUCTION` on host sync; panic format strings are discarded since the GPU has no formatting runtime).
- A device helper declared `-> !` with a real body (such as writing an error flag and spinning in `loop {}`) is called normally and followed by `unreachable`, preserving its side effects:

```{figure} images/diverging-call-lowering.svg
:align: center
:width: 100%

A `-> !` helper with a real body runs its side effects before diverging; only `core::panicking` entry points, panic-only `-> !` stubs, and `-> !` function pointers lower directly to `trap`.
```
