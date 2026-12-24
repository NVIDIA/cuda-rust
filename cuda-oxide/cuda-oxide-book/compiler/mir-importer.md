# The MIR Importer

mir-importer (`cuda-oxide/crates/mir-importer/`) translates rustc_public Stable MIR functions into a single Pliron module (dialect-mir, dialect-nvvm, and dialect-cute), then hands that rustc-free module to cuda-oxide-codegen for SSA promotion, verification, optimization, and backend codegen.

---

## Where mir-importer Sits

For each `CollectedFunction` discovered by rustc-codegen-cuda, `mir-importer::run_pipeline` coordinates the handoff between rustc and cuda-oxide-codegen:

```text
rustc_public::Instance::body()
  ──► mir-importer::translator  (builds alloca-form dialect-mir + dialect-nvvm + dialect-cute)
  ──► cuda-oxide-codegen        (mem2reg -> #[verify] Lean 4 -> mir-transforms -> LLVM or CUTLASS)
```

Keeping translation separate from optimization makes the importer's job straightforward: emit a faithful 1-to-1 Pliron representation of Rust's MIR semantics, verify structural invariants immediately, and leave SSA construction and loop rewrites to Pliron passes.

### Translator module map

| Module        | Responsibility                                                        |
|:--------------|:----------------------------------------------------------------------|
| `body`        | Function signature, entry `mir.alloca` seeding, pointer addrspace map |
| `block`       | Sequential basic-block translation                                    |
| `statement`   | Assignments, discriminant writes, storage markers, debug bindings     |
| `rvalue/`     | Binary/unary ops, casts, aggregates, constants, promoted statics      |
| `terminator/` | Branches, calls, drop glue, unwind stripping, and intrinsic dispatch  |
| `cute/`       | `DefId` + generic-type decoding for cute-rs operations                |
| `facts`       | Quarantine boundary for compiler queries not yet in rustc_public      |

---

## Two-Step SSA: Entry Allocas + mem2reg

Rust MIR is **not** in SSA form: any basic block can assign to or read from a local `_3` without threading it through block parameters. Pliron IR, by contrast, uses strict SSA with basic-block arguments at control-flow joins.

Rather than building SSA on the fly during import, we split the problem in two:

1. **mir-importer emits stack slots**: `translate_body` emits one `mir.alloca` per non-ZST local at the top of the entry block. Reads become `mir.load`, writes become `mir.store`, and every branch terminator has zero block arguments.
2. **`pliron::opts::mem2reg` promotes slots to SSA**: Right after structural verification, cuda-oxide-codegen runs mem2reg, replacing loads and stores on non-address-taken locals with direct SSA values and inserting block arguments only at control-flow merge points.

Given a two-block MIR snippet:

```text
bb0: { _1 = 42_i32; goto -> bb1; }
bb1: { _0 = _1;     return; }
```

The importer emits alloca-backed dialect-mir, and mem2reg collapses it to SSA:

```text
// Before mem2reg (emitted by mir-importer)      // After mem2reg
^bb0:                                            ^bb0:
  %s1 = mir.alloca : !mir.ptr<i32>                 %c = mir.constant 42_i32 : i32
  %c  = mir.constant 42_i32 : i32                  mir.goto ^bb1(%c : i32)
  mir.store %c, %s1                              ^bb1(%r : i32):
  mir.goto ^bb1                                    mir.return %r : i32
^bb1:
  %r = mir.load %s1 : i32
  mir.return %r : i32
```

(In `--device-debug` builds, mem2reg is skipped intentionally so source locals stay in addressable stack slots for cuda-gdb.)

---

## Type and Layout Translation

mir-importer preserves Rust's compound types as first-class dialect-mir types so downstream passes and lean-exporter can reason about fields, slices, and address spaces before flattening to LLVM:

| Rust Type                  | dialect-mir Type           | Lowered Representation                           |
|:---------------------------|:---------------------------|:-------------------------------------------------|
| `i8`..`i128`, `u8`..`u128` | `IntegerType` (signedness) | Signless LLVM integer (`i8`..`i128`)             |
| `f16`, `f32`, `f64`        | `mir.fp16` / float types   | `half`, `float`, `double`                        |
| `bool`                     | `IntegerType(1)`           | `i1`                                             |
| `(A, B)`                   | `MirTupleType`             | Anonymous LLVM struct with exact field offsets   |
| `struct Foo`               | `MirStructType`            | Padded LLVM struct matching rustc offsets        |
| `enum Option<T>`           | `MirEnumType`              | `{ discriminant, [M x i8] }` (+ align anchor)    |
| `&[T]`                     | `MirSliceType`             | `{ ptr, i64 }` (`(ptr, len)` at kernel ABI)      |
| `DisjointSlice<T, IS>`     | `MirDisjointSliceType`     | Bounds-checked mutable slice view                |
| `*const T` / `*mut T`      | `MirPtrType`               | `ptr addrspace(N)` (`global=1`, `shared=3`, ...) |

### Matching #[repr(Rust)] layouts automatically

rustc is free to reorder struct fields to minimize padding:

```text
Rust source:   struct Pair { flag: u8, wide: i128 }
rustc layout:  [wide: i128 @ byte 0][flag: u8 @ byte 16][15B tail pad]
LLVM struct:   { i128, i8, [15 x i8] }
```

mir-importer queries rustc for the exact byte offset and memory order (`mem_to_decl`) of every field and records them on `MirStructType`. Host and device agree on every byte offset automatically, so **`#[repr(C)]` is not required** to pass Rust structs or closures to a kernel.

---

## Intrinsic Dispatch

When `translate_terminator` sees a `Call`, it checks `try_dispatch_intrinsic()` before emitting a normal `mir.call`:

- **Catalog-generated intrinsics (~95% of GPU ops)**: Generated from `intrinsics/catalog.json` under `translator/terminator/intrinsics/generated/`. Calls like `cuda_device::thread::threadIdx_x` or `cuda_device::warp::shuffle_xor_sync` emit typed dialect-nvvm operations (`ReadPtxSregTidXOp`, `ShflSyncBflyI32Op`) directly in place. Higher-level shorthands like `warp::shuffle_xor` are ordinary `#[inline(always)]` wrappers in cuda-device that pass `u32::MAX` to the `_sync` stub.
- **Hand-written intrinsics**: Operations with custom multi-op semantics (such as `SharedArray` indexing in `addrspace(3)`, `ptx_asm!`, WGMMA regions, or `core::mem::swap`) live in sibling modules under `translator/terminator/intrinsics/`.
- **Ordinary device calls**: Everything else emits `mir.call` targeting the collected callee's sanitized symbol.

---

## Unwind Stripping and Drop Termination

Every fallible Rust operation in MIR carries both a `return` edge and an `unwind` edge:

```text
_2 = mul(_1, _3) -> [return: bb1, unwind: bb2]
```

CUDA's PTX toolchain does not expose stack unwinding today, so cuda-oxide uses `panic=abort` semantics on device without requiring a Cargo profile flag:

- **Unwind edges are ignored**: Only the `return` successor is translated.
- **Panic blocks lower to `nvvm.trap` + `mir.unreachable`**: Formatting code inside `core::panicking` blocks is skipped (since `&str` formatting machinery has no GPU runtime) and replaced by a hardware trap; use `gpu_assert!(cond, "msg")` or `gpu_printf!` when you want diagnostic text.
- **Non-returning destructors stay live**: Drop glue is erased only when the importer proves the destructor has no side effects *and* terminates. A destructor containing an infinite `loop {}` keeps its call so code after the drop never executes:

```{figure} images/drop-proof-termination.svg
:align: center
:width: 100%

Drop no-op erasure checks termination: an empty `if`/`else` destructor is erased, while a diverging `loop {}` destructor is preserved so code after it cannot run.
```

---

## Worked Example: vecadd After mem2reg

```rust
#[kernel]
pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
    let idx = thread::index_1d();
    let i = idx.get();
    if let Some(c_elem) = c.get_mut(idx) {
        *c_elem = a[i] + b[i];
    }
}
```

Running `cargo oxide pipeline vecadd` shows the imported and SSA-promoted dialect-mir (abbreviated):

```text
mir.func @vecadd(%a: mir.slice<f32>, %b: mir.slice<f32>,
                 %c: mir.disjoint_slice<f32>) {
^entry:
    %tid = nvvm.read_ptx_sreg_tid_x : i32
    // ... blockIdx.x * blockDim.x + threadIdx.x -> %idx ...
    %len = mir.extract_field %c[1]
    %in_bounds = mir.lt %idx, %len
    mir.cond_br %in_bounds, ^in_range, ^exit

^in_range:
    mir.assert %a_ok                     // bounds check on a[i] (elided if #[verify] proves it)
    %va = mir.load %a_ptr : f32
    mir.assert %b_ok                     // bounds check on b[i]
    %vb = mir.load %b_ptr : f32
    %sum = mir.add %va, %vb : f32
    mir.store %sum, %c_ptr : f32
    mir.goto ^exit

^exit:
    mir.return
}
```

Next: [Compiler Optimizations](compiler-optimizations.md) covers what happens to this SSA dialect-mir module before LLVM lowering.
