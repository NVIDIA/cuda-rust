# `rustc_public` and Toolchain Pinning

`cuda-oxide` does not maintain a custom Rust parser or type checker. It hooks into `rustc` after borrow checking and monomorphization, reads the compiler's **Mid-level Intermediate Representation (MIR)** through **`rustc_public`** (Stable MIR), and pairs that interface with a pinned **stable** Rust release (`1.99.1`).

---

## Why Intercept MIR?

By the time `rustc` finishes frontend checking and produces MIR, the hardest parts of the Rust language are already resolved:

- **Borrow checking and lifetimes** have already been verified.
- **Generics and closures** are monomorphized into concrete functions and capture structs.
- **`for` loops, `?`, and `match` arms** are lowered into flat basic blocks (`bb0`, `bb1`, ...) ending in explicit terminators (`Goto`, `SwitchInt`, `Call`, `Assert`, `Return`).

For a simple function like `fn add(x: i32, y: i32) -> i32 { x + y }`, MIR has no nested expressions, just numbered locals and straight-line statements:

```text
// _0: i32 (return place), _1: i32 (x), _2: i32 (y), _3: (i32, bool)
bb0: {
    _3 = CheckedAdd(_1, _2);
    assert(!(_3.1), "attempt to compute `{} + {}`, which would overflow") -> bb1;
}
bb1: {
    _0 = (_3.0);
    return;
}
```

Intercepting compilation here gives `cuda-oxide` a typed, control-flow-explicit IR without reimplementing Rust's frontend.

---

## Bridging `rustc` Internals via `rustc_public`

`rustc`'s internal `rustc_middle` data structures change freely between compiler releases. Rather than coupling the whole translator to `rustc_middle`, `cuda-oxide` reads MIR through **`rustc_public`** (formerly `stable_mir`):

| Compiler Crate        | Role                                                                            |
|:----------------------|:--------------------------------------------------------------------------------|
| `rustc_public`        | Versioned public types (`Body`, `BasicBlock`, `Place`, `Ty`, `Instance`, ...)   |
| `rustc_public_bridge` | Bidirectional `Tables` mapping `rustc_middle` arena types to `rustc_public` IDs |

Inside `CudaCodegenBackend::codegen_crate(tcx)`, the backend opens a scoped thread-local bridge session and hands stable `Instance` handles to `mir-importer`:

```rust
let result = rustc_internal::run(tcx, || {
    let stable_instance = rustc_internal::stable(func.instance);
    let body = stable_instance.body().unwrap();
    mir_importer::run_pipeline(&functions, &config)
});
```

`TyCtxt<'tcx>` borrows from `rustc`'s arena, so `rustc_internal::run(tcx, || ...)` installs a scoped thread-local `CompilerInterface` (`compiler_interface::TLV`) for the duration of the closure. Queries like `stable_instance.body()` resolve against its cached `Tables`, and everything cleans up automatically when `run()` returns:

```text
rustc_internal::run(tcx, || {
    stable(instance)        -> with_bridge() -> Tables (internal <-> stable)
    stable_instance.body()  -> with()        -> cached MIR Body
})
```

---

## Pinning Official Stable Rust (`1.99.1`)

Even with `rustc_public`, `librustc_codegen_cuda.so` links against `librustc_driver.so` and must match the exact `rustc` build that loads it. Instead of chasing daily `nightly` snapshots, `cuda-oxide` pins an official **stable** Rust release in `cuda-oxide/rust-toolchain.toml`:

```toml
[toolchain]
channel = "1.99.1"
components = ["rust-src", "rustc-dev", "rust-analyzer", "clippy", "rustfmt", "llvm-tools"]
```

```{figure} images/ecosystem-and-bootstrap.svg
:align: center
:width: 100%

How custom Rust compiler backends ship in production, and what ships inside an official stable `rustup` release.
```

### How stable `rustc` loads a custom backend

Official stable `rustc` binaries are built from the same source tree as `nightly`, and `rustup` publishes the `rustc-dev` component (`librustc_driver.so`, `librustc_public.rlib`, `librustc_public_bridge.rlib`, and `librustc_middle.rlib`) for every stable release.

`cargo-oxide` (and `cuda-oxide/.cargo/config.toml` inside the workspace) sets `RUSTC_BOOTSTRAP=1` in the build environment. That unlocks `#![feature(rustc_private)]` and the required `-Z` flags (`-Z codegen-backend=...`, `-Z mir-enable-passes=-JumpThreading`, `-Z always-encode-mir`) on a stable compiler that has already gone through Rust's 12-week beta cycle.

```{figure} images/dev-workflow-shift.svg
:align: center
:width: 100%

Pinning stable `1.99.1` in `cuda-oxide/rust-toolchain.toml` with `RUSTC_BOOTSTRAP=1` managed by `cargo-oxide`.
```

When bumping the toolchain pin, run `cuda-oxide/scripts/check-toolchain-parity.sh` (which verifies `scaffold.rs`, `.devcontainer/devcontainer.json`, `flake.lock`, READMEs, and this book) and `nix flake update rust-overlay` inside `cuda-oxide/`.

### Quarantining new queries in `facts.rs`

When a new GPU feature needs compiler metadata not yet exposed by `rustc_public` (for example `ArgAttributes` getters in `rust-lang/rust#163242`), waiting 6-12 weeks for the next stable release would stall development. `crates/mir-importer/src/translator/facts.rs` acts as a narrow quarantine module:

1. **On the current stable pin**: Read the field from `rustc_middle` / `rustc_abi` inside `facts.rs` via `rustc_internal::internal(tcx, ...)` while upstreaming the `rustc_public` getter in parallel.
2. **On the next scheduled stable bump**: Replace that one helper in `facts.rs` with the upstreamed `rustc_public` method.

```{figure} images/upstream-rustc-public-flow.svg
:align: center
:width: 100%

Decoupling feature delivery from toolchain bumps by isolating temporary `rustc_middle` reads in `facts.rs`.
```

### Standalone distribution footprint

End users of a prebuilt SDK bundle do not need `rustc-dev` (~930 MB of `.rlib`s used only when compiling the backend itself). A self-contained runtime bundle containing `rustc`, `cargo`, `cargo-oxide`, `librustc_codegen_cuda.so` (34 MB stripped, 8.6 MB compressed), `librustc_driver.so`, `libLLVM.so`, and the pre-encoded `core`/`alloc`/`std` sysroot is ~453 MB on disk (~120 MB compressed):

```{figure} images/toolkit-bundle-and-sizes.svg
:align: center
:width: 100%

Runtime bundle footprint on `x86_64-unknown-linux-gnu` and the two-bucket toolchain maintenance workflow.
```

Next: [The Code Generator: `rustc-codegen-cuda`](rustc-codegen-cuda.md) covers how the backend intercepts `codegen_crate` and collects the GPU call graph.
