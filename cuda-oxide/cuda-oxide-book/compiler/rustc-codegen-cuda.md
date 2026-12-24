# The Code Generator: `rustc-codegen-cuda`

`rustc-codegen-cuda` is the thin shared-library boundary between `rustc` and the rest of `cuda-oxide`. It wraps `rustc`'s standard LLVM backend (`rustc_codegen_llvm`), extracts GPU kernels and their transitive callees during `codegen_crate`, runs the `cuda-oxide` device pipeline, and then hands host compilation and linking back to LLVM.

```{figure} images/codegen-flow.svg
:align: center
:width: 100%

Inside `rustc-codegen-cuda`: dependency crates with no device roots skip straight to host LLVM codegen, while crates containing `#[kernel]` or `#[device]` roots run call-graph collection, GPU compilation, and `.oxart` embedding first.
```

---

## How `rustc` Loads the Backend

`cargo-oxide` invokes `rustc` with three key flags:

| Flag                                      | Why It Is Required                                                         |
|:------------------------------------------|:---------------------------------------------------------------------------|
| `-Z codegen-backend=librustc_codegen_cuda.so` | Loads `CudaCodegenBackend` via `dlopen` + `__rustc_codegen_backend`    |
| `-Z mir-enable-passes=-JumpThreading`     | Prevents `rustc` from duplicating GPU barriers (`sync_threads`) into branches |
| `-Z always-encode-mir`                    | Serializes MIR for all functions in `.rmeta` so cross-crate calls resolve  |

The exported entry point constructs `CudaCodegenConfig` from environment variables and wraps `LlvmCodegenBackend`:

```rust
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    let config = CudaCodegenConfig::from_env();
    let llvm_backend = rustc_codegen_llvm::LlvmCodegenBackend::new();
    Box::new(CudaCodegenBackend { config, llvm_backend })
}
```

`join_codegen()` and `link()` delegate directly to `self.llvm_backend`. All GPU work happens inside `codegen_crate(tcx)`:

1. **Partition monomorphized items** (`tcx.collect_and_partition_mono_items(())`).
2. **Scan for device roots** matching the reserved prefixes from `reserved-oxide-symbols` (`cuda_oxide_kernel_<hash>_*` from `#[kernel]` and `cuda_oxide_device_<hash>_*` from `#[device]`).
3. **If roots exist**: Run the BFS call-graph collector, bridge collected `Instance`s to `rustc_public` ({ref}`below <rustc-codegen-device-function-collection>`), compile the device module via `mir-importer` and `cuda-oxide-codegen`, and embed the finalized `.oxart` bundle.
4. **Always**: Call `self.llvm_backend.codegen_crate(tcx)` so host code compiles normally.

---

(rustc-codegen-device-function-collection)=

## Device Function Collection

A `#[kernel]` can call plain unannotated Rust helpers, `cuda_device` wrappers, `cute-rs` methods, and `core` iterators or `Option` combinators. `collector::collect_device_functions` discovers all of them with a breadth-first walk over `Call` and `Drop` MIR terminators:

```text
worklist = [all #[kernel] and #[device] roots]
while let Some(instance) = worklist.pop() {
    let mir = tcx.instance_mir(instance.def);
    for terminator in mir.calls_and_drops() {
        if should_collect(callee) {
            worklist.push(callee);
        }
    }
}
```

### Crate and stub filtering

| Crate / Function Kind            | Collector Action                                                     |
|:---------------------------------|:---------------------------------------------------------------------|
| Local crate & `no_std` deps      | Collected and translated to device IR                                |
| `cuda_device` & `core`           | Collected (except intrinsic stubs, panic formatting, and `unreachable` stubs) |
| `cuda_device` intrinsic stubs    | Skipped here; `mir-importer` replaces the call with a `dialect-nvvm` op |
| `alloc`                          | Allowed by collector, but no device `#[global_allocator]` is wired today |
| `std`                            | Rejected with a clear `FORBIDDEN CRATE IN DEVICE CODE` compile error |

Checking the originating crate (`def_id.krate`) rather than display paths ensures `core` items re-exported through `std::prelude` work while accidental `println!` or filesystem calls fail immediately with a readable diagnostic.

### Kernel symbol naming (`_TID_<hex32>`)

- **Non-generic `#[kernel]`**: Exports its plain function name (`vecadd`).
- **Generic or closure-generic `#[kernel]`**: Appends `_TID_<hex32>` (`scale_TID_<hex32>`), where `<hex32>` is `rustc`'s 128-bit `tcx.type_id_hash(ty)` of the concrete `FnDef` item (with lifetimes erased). Host launchers compute the exact same hash via `core::intrinsics::type_id::<T>()`, keeping host lookup and device PTX entry names in lockstep within the pinned toolchain.
- **Internal device callees**: Sanitize `::` to `__` (or use mangled symbol names for generic instances), while `#[device]` and `#[device] extern "C"` strip their reserved prefixes at export time so C++ LTOIR linkers see clean names.

---

## Cross-Crate Device Compilation (`.rlib` + `.rmeta`)

```{figure} images/cross-crate-rlib.svg
:align: center
:width: 100%

Dependency crates without kernels compile once into standard `.rlib`s with optimized MIR stored in `.rmeta`. Downstream kernel crates pull only the functions they transitively call.
```

Because `cargo-oxide` passes `-Z always-encode-mir`, every `no_std` dependency crate stores optimized MIR for all of its functions (not just `#[inline]` or generic ones, so recursive helpers work too) inside its `.rmeta` metadata. Downstream kernel builds read `tcx.instance_mir()` on demand without recompiling dependencies from source, and unused library functions never enter the GPU module.

---

(rustc-codegen-environment-variables)=

## Backend Environment Variables

`cargo-oxide` sets most backend controls from CLI flags (`--arch`, `--verbose`, `--lineinfo`, `--device-debug`), and you can also set them directly in the environment:

| Variable                    | Effect                                                           |
|:----------------------------|:-----------------------------------------------------------------|
| `CUDA_OXIDE_VERBOSE=1`      | Print collected functions, pass decisions, and stage timings     |
| `CUDA_OXIDE_SHOW_RUSTC_MIR=1`| Dump raw `rustc` MIR before `mir-importer` runs                 |
| `CUDA_OXIDE_DUMP_MIR=1`     | Dump `dialect-mir` before and after `mem2reg` / preparation      |
| `CUDA_OXIDE_DUMP_LLVM=1`    | Dump `pliron-llvm` before textual `.ll` export                   |
| `CUDA_OXIDE_TARGET`         | Override target architecture (`--arch` takes precedence)         |
| `CUDA_OXIDE_DEVICE_BACKEND` | `native` (default) or `cutlass-mlir` (for `cute-rs` kernels)     |
| `CUDA_OXIDE_MIR_PASSES`     | Comma-separated opt-in `mir-transforms` passes                   |

Target precedence is `--arch` > `CUDA_OXIDE_TARGET` > detected GPU on `cargo oxide run` > feature-derived floor (at least `sm_80`, or the detected GPU if older).

Next: [The MIR Importer](mir-importer.md) shows how collected Stable MIR bodies become Pliron IR.
