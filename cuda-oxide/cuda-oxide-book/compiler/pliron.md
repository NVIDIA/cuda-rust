# Pliron: MLIR-Style IR in Rust

`cuda-oxide` lowers Rust kernels through multiple intermediate representations rather than jumping straight from `rustc` MIR to PTX. The library underneath all of those IR layers is **[Pliron](https://github.com/vaivaswatha/pliron)**, an extensible compiler IR framework written in pure Rust and modeled on LLVM's MLIR.

---

## Why Dialects Instead of One Flat IR?

LLVM IR has a fixed instruction set (`add`, `load`, `getelementptr`, `br`, and friends). Once you flatten high-level Rust types, slice bounds checks, or Tensor Core tile operations into raw pointer math and inline assembly, downstream passes have a much harder time proving invariants or optimizing loops.

MLIR solves this by letting a compiler define multiple **dialects** (domain-specific sets of operations, types, and attributes) inside one shared module and lower between them in small, verifiable steps:

| Dialect           | What It Models                                           | Example Operations                           |
|:------------------|:---------------------------------------------------------|:---------------------------------------------|
| **`dialect-mir`** | Rust types, slices, enums, checked math, bounds asserts  | `mir.extract_field`, `mir.assert`            |
| **`dialect-cute`**| CuTe layouts, TMA pipelines, and Tensor Core MMA (preview)| `cute.zipped_divide`, `cute.tiled_gemm`      |
| **`dialect-nvvm`**| NVIDIA hardware registers, shuffles, barriers, TMA, TMEM | `nvvm.read_ptx_sreg_tid_x`, `nvvm.shfl_sync` |
| **`pliron-llvm`** | Machine-level integers, pointers, GEPs, and control flow | `llvm.add`, `llvm.load`, `llvm.cond_br`      |

Upstream MLIR lives inside the C++ LLVM monorepo (requiring CMake, TableGen, and gigabytes of C++ build artifacts). Pliron gives `cuda-oxide` the same dialect, region, pass-manager, and `DialectConversion` model in pure Rust:

| Aspect            | `pliron` (`=0.20.0`)                | Upstream C++ MLIR                  |
|:------------------|:------------------------------------|:-----------------------------------|
| **Language**      | Pure Rust                           | C++ (plus FFI glue)                |
| **Build**         | `cargo build`                       | CMake + LLVM monorepo              |
| **Op definitions**| Rust structs + `#[pliron_op]` macro | TableGen / ODS DSLs                |
| **Debugging**     | Standard Rust tests and debuggers   | C++ template frames + FFI boundary |

---

## Core Data Structures

### `Context` and Generational Arenas (`Ptr<T>`)

A `Context` owns every IR object in a compilation unit (operations, basic blocks, regions, and uniqued types) inside generational arenas (`slotmap`):

```rust
// Simplified view of pliron::context::Context
pub struct Context {
    operations: SlotMap<Ptr<Operation>, Operation>,
    basic_blocks: SlotMap<Ptr<BasicBlock>, BasicBlock>,
    regions: SlotMap<Ptr<Region>, Region>,
    dialects: HashMap<DialectName, Dialect>,
    type_store: TypeStore,
}
```

Instead of holding raw pointers or `Rc<RefCell<...>>` graphs, IR code passes lightweight `Copy` handles (`Ptr<Operation>`, `Ptr<BasicBlock>`) containing a 32-bit slot index plus a non-zero generation counter:

- `ptr.deref(ctx)` borrows `&T` immutably from `ctx`.
- `ptr.deref_mut(ctx)` borrows `&mut T` mutably from `ctx`.
- Deleting an operation bumps its slot generation, so any stale `Ptr<Operation>` panics cleanly instead of reading a recycled node.

### Operations, Types, and Attributes

Every operation belongs to a dialect (`dialect.op_name`) and is defined with proc macros from `pliron-derive`:

```rust
#[pliron_op(name = "mir.func", dialect = "mir")]
pub struct MirFuncOp;

#[pliron_op(name = "nvvm.read_ptx_sreg_tid_x", dialect = "nvvm")]
pub struct ReadPtxSregTidXOp;
```

- **Types (`#[pliron_type]`) are uniqued**: Creating `MirTupleType { types: vec![i32, f32] }` twice returns the same `Ptr<TypeObj>`, making type equality a pointer comparison.
- **Attributes (`#[pliron_attr]`) are stored inline per operation** (matching MLIR's modern properties design). Large shared payloads such as constant lookup tables can opt into deduplication explicitly via `UniquedKey<T>`.

### Memory-Safe Def-Use Chains

Every SSA `Value` in Pliron is either an operation result or a basic-block argument (Pliron's representation of PHI nodes):

```rust
pub enum Value {
    OpResult { op: Ptr<Operation>, index: usize },
    BlockArgument { block: Ptr<BasicBlock>, index: usize },
}
```

Definitions track their uses and uses point back to their definitions inside the arena. Calling `replace_all_uses_with` or erasing an operation updates both sides automatically without dangling `Value*` pointers.

---

## Op Interfaces and `PassManager`

Cross-cutting compiler passes (verification, printing, and dialect lowering) dispatch through **op interfaces** (`#[op_interface]`) rather than giant central `match` statements:

```rust
use pliron::derive::{op_interface, op_interface_impl};

#[op_interface]
pub trait MirToLlvmConversion {
    fn convert(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()>;
}

#[op_interface_impl]
impl MirToLlvmConversion for MirAddOp {
    fn convert(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        // Replace `mir.add` with `llvm.add` or `llvm.fadd`
    }
}
```

During lowering, `DialectConversion` queries `op_cast::<dyn MirToLlvmConversion>(op)` on each operation. Adding a new op only requires implementing the trait in its crate; dialect and interface registrations run automatically at link time when `Context::default()` initializes.

Analysis and optimization passes follow the same discipline through `pliron::pass::{Pass, Passes, Analysis, AnalysisManager}`: analyses like `LoopInfo` and dominance are computed on demand and cached in `AnalysisManager` until a mutating `Pass` reports `IRStatus::Changed`.

---

## Dialects in `cuda-oxide`

`cuda-oxide` defines five Pliron dialects locally and consumes one upstream:

- **`dialect-mir`**: Rust MIR types (`mir.tuple`, `mir.struct`, `mir.enum`, `mir.slice`, `mir.disjoint_slice`, address-spaced `mir.ptr`), checked/unchecked math, `mir.assert`, and control flow.
- **`dialect-nvvm`**: 592 typed NVIDIA GPU intrinsic ops (special registers, warp shuffles/votes/reductions, `mbarrier`, TMA, WGMMA, and `tcgen05` / `TMEM`).
- **`dialect-cute`**: Semantic IR for `cute-rs` tensors, layouts, TMA pipelines, and Tensor Core MMAs exported to CUTLASS MLIR.
- **`pliron-llvm`** (re-exported by `llvm-export`): Machine-level LLVM operations and types exported to `.ll` text.
- **`dialect-iket`** and **`dialect-ptx`**: Off-path dialects for in-kernel event tracing and structured PTX analysis/fuzzing.

See [Pliron Dialects](mlir-dialects.md) for a closer look at the operations on the main SIMT lowering path.
