# Error Handling and Debugging

GPU kernels do not unwind stacks or print backtraces when they fail. Depending on what went wrong, a bug surfaces as an immediate launch error, an asynchronous trap or assertion on stream sync, or silent wrong numbers. This chapter covers the tools cuda-oxide ships for catching and diagnosing each one.

```{figure} images/debug-workflow.svg
:align: center
:width: 100%

Diagnosing GPU failures across compile-time errors, runtime traps/assertions, and silent numerical or race bugs.
```

---

## 1. How GPU Failures Surface

| Failure Mode          | Host Symptom                                             | Typical Cause                                         |
|:----------------------|:---------------------------------------------------------|:------------------------------------------------------|
| **Launch failure**    | `Err(DriverError)` returned immediately                  | Invalid grid/block dims or shared-memory overflow     |
| **Device assertion**  | File/line + message printed, `CUDA_ERROR_ASSERT` on sync | `gpu_assert!(cond, "literal message")`                |
| **Hardware trap**     | `CUDA_ERROR_ILLEGAL_INSTRUCTION` on sync                 | `panic!`, `assert!`, OOB slice index, `debug::trap()` |
| **Silent corruption** | Sync succeeds, output values wrong                       | Missing barrier, shared-memory race, logic bug        |

Device assertions and hardware traps are **asynchronous**: `module.my_kernel(...)` returns `Ok(())` when the launch is enqueued, and the error surfaces when you call `stream.synchronize()`, `ctx.synchronize()`, `ctx.check_err()`, or `to_host_vec(&stream)`. After `CUDA_ERROR_ASSERT`, destroy and recreate the `CudaContext`; after `CUDA_ERROR_ILLEGAL_INSTRUCTION`, CUDA marks the process context poisoned so restart the process.

On the async path (cuda-async), operations return `Result<T, DeviceError>` wrapping `Driver`, `Context`, `KernelCache`, `Scheduling`, `Launch`, and `Internal` failures.

---

## 2. In-Kernel gpu_printf! and gpu_assert!

Standard `println!` and `format!` require `std` I/O and heap allocation. In device code, use `gpu_printf!` (backed by CUDA `vprintf`) and `gpu_assert!`:

```rust
use cuda_device::{DisjointSlice, gpu_assert, gpu_printf, kernel, thread};

#[kernel]
pub fn checked_scale(data: &[f32], mut out: DisjointSlice<f32>) {
    let idx = thread::index_1d();
    let i = idx.get();

    if i < 4 {
        gpu_printf!("lane {} read {:.3f}\n", i, data[i]);
    }
    gpu_assert!(data[i] >= 0.0, "expected non-negative input");

    if let Some(slot) = out.get_mut(idx) {
        *slot = data[i] * 2.0;
    }
}
```

- **`gpu_printf!`**: Buffers up to 1 MiB on device and flushes to host stdout only when the stream or context synchronizes. Guard prints with a thread check (`if i == 0`) so thousands of threads do not flood the FIFO.
- **`gpu_assert!(cond, "message")`**: Takes a string literal and calls `__assertfail` so CUDA prints the message, file, and line before returning `CUDA_ERROR_ASSERT`. The single-argument `gpu_assert!(cond)` (and ordinary Rust `assert!` / `unwrap()`) emits a bare `trap`.

---

## 3. Source & Variable Debugging (cargo oxide debug)

`cargo oxide debug` builds with debug metadata and launches cuda-gdb:

```bash
cargo oxide debug vecadd                 # line-table debug (fast, optimized PTX)
cargo oxide debug vecadd --tui           # TUI split view (--cgdb also supported)
cargo oxide debug vecadd --device-debug  # full -G variable inspection
```

| Mode            | CLI Flag / `CUDA_OXIDE_DEBUG`    | Optimization | What cuda-gdb Sees                               |
|:----------------|:---------------------------------|:-------------|:-------------------------------------------------|
| **Off**         | default (`off` / 0)              | Full (`-O2`) | Raw PTX/SASS only                                |
| **Line tables** | `--lineinfo` (`line-tables` / 1) | Full (`-O2`) | Rust file:line breakpoints, stepping, backtraces |
| **Full (`-G`)** | `--device-debug` (`full` / 2)    | Off (`-O0`)  | Line tables + `info args` / `info locals`        |

- **Start with `--lineinfo`** (the default for `cargo oxide debug` and `sanitize`): it keeps mem2reg, loop unrolling, and `opt -O2` enabled so performance and register usage match production.
- **Reach for `--device-debug`** when you want `print idx` or `info locals` inside cuda-gdb. Full mode skips mem2reg and `opt -O2` so scalars, pointers, structs, tuples, and fixed-size arrays stay in stack slots with rustc's exact field offsets (stop *after* the line that initializes a binding so it is live in scope; for device statics, run `set language auto` and `print crate_name::STATIC_NAME`). Note that `#[verify]` and cute-rs kernels require mem2reg and therefore support `--lineinfo` rather than `--device-debug`.

Inside cuda-gdb:

```text
(cuda-gdb) break vecadd
(cuda-gdb) run
(cuda-gdb) cuda block 0 thread 0
(cuda-gdb) info args
(cuda-gdb) info locals
```

(`debug::breakpoint()` emits a programmatic `brkpt` instruction; only call it under an attached debugger, or the kernel traps.)

---

## 4. Memory & Race Checking (cargo oxide sanitize)

`cargo oxide sanitize` runs your binary under NVIDIA Compute Sanitizer with `--lineinfo` and `--error-exitcode 86` enabled by default so any finding fails CI and names the exact Rust source line:

```bash
cargo oxide sanitize vecadd                     # memcheck: OOB and misaligned accesses (default)
cargo oxide sanitize sharedmem --tool racecheck # shared-memory read/write hazards
cargo oxide sanitize my_app --tool initcheck    # uninitialized global memory reads
cargo oxide sanitize my_app --tool synccheck    # divergent sync_threads / barrier misuse
```

Arguments after the first `--` go to compute-sanitizer; arguments after a second `--` go to your binary (`cargo oxide sanitize app -- --leak-check full -- --app-arg 1`). Pass `--no-fmad` when comparing bit-exact IEEE rounding against a CPU oracle.

---

## 5. Inspecting Generated Code & Profiling

```bash
cargo oxide doctor            # validate Rust, Clang, CUDA, LLVM, and GPU driver
cargo oxide inspect vecadd    # build and print final PTX only
cargo oxide pipeline vecadd   # print collected MIR, dialect-mir, LLVM IR, and PTX
cargo oxide clean             # remove local target/ and device artifacts (keeps ~/.cargo/cuda-oxide)
```

For hardware roofline, warp stall, and memory-throughput profiling, build with `--release --lineinfo` and run **Nsight Compute** (`ncu`):

```bash
cargo oxide build my_kernel --release --lineinfo
ncu --set full ./target/release/my_kernel
```

Use `cuda_device::debug::prof_trigger::<N>()` inside a kernel to emit `pmevent` markers on Nsight timelines.
