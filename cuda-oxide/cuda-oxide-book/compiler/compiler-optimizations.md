# Compiler Optimizations

cuda-oxide gets Rust-level optimizations from rustc before import and machine-level optimizations from LLVM `opt -O2` + ptxas at the end. Between them sits mir-transforms (`cuda-oxide/crates/mir-transforms/`), which optimizes GPU code while Rust types, loop structure, and address spaces are still explicit in dialect-mir.

---

## Pass Pipeline Architecture

All middle-end analyses and transforms live on rustc-free dialect-mir (never inside rustc-codegen-cuda) and run through Pliron's PassManager (`Passes`) and AnalysisManager:

```text
mir-importer (alloca-form dialect-mir)
  ──► forward_compiler_result_bundles + scalarize_borrowed_aggregate_reads
  ──► pliron::opts::mem2reg              (promotes stack slots to SSA)
  ──► post-mem2reg aggregate forwarding  (recovers dynamically indexed result bundles)
  ──► lean-exporter (#[verify] detour)   (proves safety & erases proven mir.asserts)
  ──► auto_unroll + unroll               (#[unroll] and #[unroll(N)] loop rewrites)
  ──► nounroll                           (tags #[nounroll] backedges before lowering)
  ──► mir-lower -> LLVM / CUTLASS
```

Reusable analyses (`LoopInfo` in `crates/mir-transforms/src/analyses/loop_info.rs` and induction analysis in `crates/mir-transforms/src/analyses/induction.rs`) implement `pliron::pass::Analysis` and cache their results in AnalysisManager until a mutating `Pass` reports `IRStatus::Changed`. Every transform is **fail-closed**: if pointer provenance, aliasing, or loop bounds cannot be proved, the pass leaves the IR untouched (emitting a span warning when an explicit user attribute could not be honored).

`--device-debug` builds skip mem2reg and mir-transforms (except `nounroll` metadata) so local variables stay in addressable stack slots for cuda-gdb.

---

## Scalarization & Register Promotion Passes

GPU kernels pay a steep penalty whenever a small array or struct spills to `.local` memory (off-chip DRAM). Before and after mem2reg, two passes clear common Rust ABI artifacts so values stay in SSA registers:

- **`forward_compiler_result_bundles`** (`crates/mir-transforms/src/forward_compiler_result_bundles.rs`): Multi-register GPU intrinsics (like `ldmatrix` or `tcgen05.ld`) return Rust tuples or fixed arrays that mir-importer initially writes into temporary stack slots. Forwarding replaces reads from those slots with direct SSA extracts.
- **`scalarize_borrowed_aggregate_reads`** (`crates/mir-transforms/src/scalarize_borrowed_aggregate_reads.rs`): Reading a field through `&arg.field` on a by-value struct parameter takes the address of its entry `alloca`, which would otherwise block mem2reg. When all uses are read-only projections, this pass rewrites them to value extracts.

### Diagnosing surviving stack locals (--verbose)

After LLVM `opt -O2` finishes scalar replacement (SROA), verbose builds inspect the final .ll module and warn if any Rust local still lives in stack memory:

```bash
cargo oxide build <example> --verbose
```

```text
warning: local `scratch` (`[u32; 4]`, 16 bytes) in `kernel` could not be promoted to registers
  = note: indexed by a non-constant value; the allocation survives LLVM scalar replacement and remains stack-backed
  = help: use constant indexing or a small match/select when the index range is bounded
```

The most common cause is indexing a local array `arr[i]` with a runtime `i` inside a loop that was not unrolled.

---

## Loop Unrolling (#[unroll], #[unroll(N)], #[nounroll])

| Annotation / Pass | When It Applies                                                           | Effect                                                       |
|:------------------|:--------------------------------------------------------------------------|:-------------------------------------------------------------|
| `#[unroll]`       | Counted `while` or `a..b` / `(a..b).rev()` `for`                          | Fully unrolls compile-time trip counts (including `break`)   |
| `#[unroll(N)]`    | `N >= 2`, `<` or `<=` bound, single header exit                           | Unrolls `N`x main loop + remainder loop + disables re-unroll |
| `auto_unroll`     | Unannotated constant loop (`<= 64` trips) indexing `<= 512` B local array | Automatically plants full unroll so array promotes to regs   |
| `#[nounroll]`     | Any loop (opt out of `auto_unroll`, LLVM, & ptxas)                        | Attaches `!llvm.loop.unroll.disable` (`.pragma "nounroll"`)  |

Set `CUDA_OXIDE_NO_AUTO_UNROLL=1` to disable `auto_unroll` across a build. To bound compile time, a single unroll annotation caps expansion at 1,024 copies, 8,192 cloned blocks, and 65,536 cloned operations; larger or unrecognized loops emit a compiler warning pointing at the `#[unroll]` span and keep the original loop intact. See {ref}`Loop unrolling <loop-unrolling>` for full kernel-author rules.

### Pipeline stage-index peephole

In partially unrolled software pipelines (`#[unroll(4)]`), the loop counter `k_idx` is still a runtime value, yet `(k_idx + offset) & 3` (or unsigned `% 4`) has a fixed value in each unrolled body because `k_idx` advances by a multiple of 4 per outer trip:

```rust
let mut k_idx = 0u32;
#[unroll(4)]
while k_idx < k_iters {
    match k_idx & 3 {
        0 => stage_0(),
        1 => stage_1(),
        2 => stage_2(),
        _ => stage_3(),
    }
    k_idx += 1;
}
```

When the power-of-two period divides the unrolled step and the expression depends directly on `k_idx` (not an unproved runtime base `base + k_idx`), the unroller folds `k_idx & 3` to 0, 1, 2, and 3 across the four copies and constant-folds away the `match`.

---

## Three-Tier Optimization Policy & Opt-In Registry

To keep the core compiler small and predictable, new passes follow three tiers:

1. **Compiler defaults**: Must help broadly across workloads without hurting compile time or register pressure.
2. **Opt-in registry (`CUDA_OXIDE_MIR_PASSES`)**: Workload-helpful passes upstreamed into `crates/mir-transforms` and `crates/cuda-oxide-codegen/src/mir_pass_registry.rs`, enabled per build (for example `CUDA_OXIDE_MIR_PASSES=warp-aggregate-constant-fp-atomics`) or via attributes (`#[unroll]`).
3. **Project-local passes**: Niche workload transforms built externally on Pliron's `Pass` / `Analysis` traits.

Run the mir-transforms test suite with:

```bash
cargo test -p mir-transforms --all-targets
```

Next: [Pliron Dialects](mlir-dialects.md) details the operations and types that these passes inspect and lower.
