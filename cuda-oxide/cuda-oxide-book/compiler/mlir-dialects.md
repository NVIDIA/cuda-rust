# Pliron Dialects

On the native SIMT path, `cuda-oxide` lowers kernels across three Pliron dialects: **`dialect-mir`** (Rust semantics), **`dialect-nvvm`** (NVIDIA GPU intrinsics), and **`pliron-llvm`** (machine-level LLVM IR). Three sibling dialects sit alongside them for specialized workflows: **`dialect-cute`** (typed `cute-rs` kernels; see [CuTe in Rust](../cute/overview.md)), **`dialect-iket`** (in-kernel event tracing), and **`dialect-ptx`** (structured PTX analysis and schedule fuzzing).

```text
dialect-mir + dialect-nvvm
  ──► mem2reg + #[verify] + mir-transforms
  ──► mir-lower (DialectConversion)
  ──► pliron-llvm + dialect-nvvm calls
  ──► llvm-export (.ll) ──► opt + llc / libNVVM ──► PTX / LTOIR / Cubin
```

---

## 1. `dialect-mir`: Rust Types and Control Flow

`dialect-mir` (`cuda-oxide/crates/dialect-mir/`) keeps Rust's types, checked arithmetic, and bounds assertions intact until `mem2reg`, `#[verify]`, and `mir-transforms` have finished inspecting them.

### Custom types and GPU address spaces

| Type                 | Example                                           | Meaning                                  |
|:---------------------|:--------------------------------------------------|:-----------------------------------------|
| `mir.ptr`            | `mir.ptr<f32, mutable, addrspace: 3>`             | Typed pointer with GPU address space     |
| `mir.slice`          | `mir.slice<f32, addrspace: 1>`                    | Fat pointer `(ptr, len)`                 |
| `mir.disjoint_slice` | `mir.disjoint_slice<f32>`                         | Bounds-checked mutable output view       |
| `mir.tuple`          | `mir.tuple<i32, i1>`                              | Heterogeneous product type               |
| `mir.struct`         | `mir.struct<"Point", [f32, f32]>`                 | Struct carrying `rustc` field offsets    |
| `mir.union`          | `mir.union<"Repr", [a, b], [i32, f32], 4, 4>`     | Untagged union with exact size/alignment |
| `mir.enum`           | `mir.enum<"Option_i32", [("None", []), ...]>`     | Tagged union (discriminant + payload)    |
| `mir.array`          | `mir.array<f32, 256>`                             | Fixed-size array `[T; N]`                |
| `mir.fp16`           | `mir.fp16`                                        | IEEE 754 `f16`                           |

Address spaces on `mir.ptr` and `mir.slice` match NVPTX conventions: `0` (generic), `1` (global DRAM), `3` (per-block shared SRAM), `4` (constant cache), `5` (per-thread local stack), and `6` (Blackwell Tensor Memory, `TMEM`).

### Operations (63 ops across 12 modules)

| Category     | Representative Operations                                                        | Count |
|:-------------|:---------------------------------------------------------------------------------|------:|
| Function     | `mir.func`                                                                       |     1 |
| Control flow | `mir.goto`, `mir.cond_br`, `mir.return`, `mir.assert`, `mir.unreachable`, hints  |     7 |
| Constants    | `mir.constant`, `mir.float_constant`, `mir.undef`                                |     3 |
| Memory       | `mir.alloca`, `mir.load`, `mir.store`, `mir.ptr_offset`, `mir.shared_alloc`, ... |    11 |
| Arithmetic   | `mir.add`..`mir.rem`, `mir.checked_{add,sub,mul}`, shifts, bitwise ops           |    15 |
| Comparison   | `mir.eq`, `mir.ne`, `mir.lt`, `mir.le`, `mir.gt`, `mir.ge`, `mir.cmp`            |     7 |
| Aggregate    | `mir.extract_field`, `mir.insert_field`, `mir.construct_*`, `mir.field_addr`, ...|    10 |
| Enum         | `mir.get_discriminant`, `mir.set_discriminant`, `mir.construct_enum`, `mir.enum_payload` | 4 |
| Cast & Call  | `mir.cast`, `mir.call`                                                           |     2 |
| Storage/Dbg  | `mir.storage_live`, `mir.storage_dead`, `mir.dbg_value`                          |     3 |

`mir.assert` stays an explicit in-block operation rather than folding into a terminator branch: if Lean 4 proves `#[verify(no_oob_idx(...))]`, `lean-exporter` deletes the proven `mir.assert` cleanly; otherwise `mir-lower` splits the block into an in-bounds continuation and a hardware `trap` block.

---

## 2. `pliron-llvm` and `llvm-export`: Machine-Near LLVM IR

`cuda-oxide` consumes the upstream `pliron-llvm` (`=0.20.0`, 69 operations covering arithmetic, casts, GEPs, atomics, inline PTX, and control flow) with `default-features = false` so no C++ `llvm-sys` dependency enters the build. `cuda-oxide/crates/llvm-export/` re-exports that dialect, adds `llvm.dbg_value` plus GPU address-space helpers, and prints self-contained textual `.ll` files:

- **Block arguments become `phi` nodes**: A pre-pass assigns SSA names (`%v0`, `%v1`, ...) across all blocks so loop-header `phi` nodes can reference back-edge values defined later in the function.
- **Underscore-to-dot intrinsic names**: `llvm_nvvm_read_ptx_sreg_tid_x` prints as `@llvm.nvvm.read.ptx.sreg.tid.x`.
- **Automatic `convergent` attributes**: Barrier, warp-shuffle, vote, `mbarrier`, and bulk-copy intrinsics receive `attributes #0 = { convergent }` so LLVM never hoists or duplicates them across divergent branches.
- **Kernel entry metadata**: `#[kernel]` functions emit `define ptx_kernel void @name(...)` plus `!nvvm.annotations` (`.maxntid` / `.reqntid`, `.minnctapersm`, `.reqnctapercluster`).

---

## 3. `dialect-nvvm`: NVIDIA GPU Intrinsics

`dialect-nvvm` (`cuda-oxide/crates/dialect-nvvm/`) models GPU hardware instructions as typed Pliron operations that coexist alongside `dialect-mir` and `pliron-llvm` ops.

At catalog SHA-256 `e4d998bd` (stamped in every `ops/generated/*.rs` header), `dialect-nvvm` defines **592 operations** across 42 modules. (If the header stamp no longer starts with `e4d998bd`, regenerate or consult `intrinsics/generated-reference.md` for current counts.)

### Hand-written ops (7 modules, 30 ops)

Operations under `crates/dialect-nvvm/src/ops/` with custom verification or multi-instruction lowering outside the catalog schema:

| Module    | Operations                                                                   | Ops |
|:----------|:-----------------------------------------------------------------------------|----:|
| `asm`     | `inline_ptx` (`ptx_asm!`)                                                    |   1 |
| `atomic`  | Scoped atomic load, store, RMW, `cmpxchg`, and fence                         |   5 |
| `cluster` | Cluster index and cluster-count queries                                      |   2 |
| `debug`   | `__assertfail` and `vprintf` (`gpu_assert!`, `gpu_printf!`)                  |   2 |
| `grid`    | Cooperative `grid_sync`                                                      |   1 |
| `memory`  | Generic-to-shared conversion, `tcgen05` descriptors, global stores           |   3 |
| `wgmma`   | Hopper WGMMA descriptors and fused `m64n64` / `m64n128` regions              |  16 |

### Catalog-generated ops (35 modules, 562 ops from 1,066 catalog entries)

Generated by `cuda-intrinsics-gen` from `intrinsics/catalog.json` into `crates/dialect-nvvm/src/ops/generated/`:

| Area                        | Modules                                                                                | Ops |
|:----------------------------|:---------------------------------------------------------------------------------------|----:|
| Blackwell `tcgen05` & TMEM  | `tcgen05`                                                                              | 210 |
| Tensor Memory Accelerator   | `tma`                                                                                  | 116 |
| Packed SIMD ALU/cvt/atomic  | `packed_alu`, `packed_conversion`, `packed_atomic`                                     |  55 |
| Special registers           | `sreg` (`%tid`, `%ctaid`, `%ntid`, `%laneid`, `%clock64`, ...)                         |  44 |
| Warp collectives            | `warp_shuffle`, `redux`, `vote`, `warp_match`, `warp_barrier`, `active_mask`, `elect`  |  39 |
| Async copy & `mbarrier`     | `cp_async`, `mbarrier_extended`, `mbarrier_basic`, `sync`                              |  38 |
| Matrix fragments (`wmma`)   | `ldmatrix`, `register_mma`, `stmatrix`, `wgmma_control`, `movmatrix`, `sparse_mma`     |  22 |
| Execution & debug control   | `execution_control`, `debug_control`                                                   |  11 |
| Clusters & CLC              | `clc`, `cluster_barrier`, `cluster_memory`                                             |  10 |
| Scalar math & bit permute   | `dotprod`, `scalar_arithmetic`, `scalar_conversion`, `scalar_math`, `extended_minmax`, `prmt` | 9 |
| DPX integer min/max         | `integer_minmax`                                                                       |   8 |

Each generated intrinsic carries its minimum SM and PTX ISA floor in `intrinsics/catalog.json` (rendered in `intrinsics/generated-reference.md`). See [Catalog-Generated Intrinsics](catalog-generated-intrinsics.md) before adding a new GPU instruction.
