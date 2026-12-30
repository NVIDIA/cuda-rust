# Fuzzing and Differential Testing

Hand-written examples (`vecadd`, `gemm_sol_final`, `atomics`) test the code shapes humans write on purpose. Compiler bugs hide in the shapes nobody writes by hand: an unusual integer width cast right after a `SwitchInt`, nested tuples across a call boundary, or edge-case shift masks.

cuda-oxide uses a differential fuzzing harness built around **rustlantis** (`cuda-oxide/crates/fuzzer/`) to generate random `#[custom_mir]` programs, execute each one on both the CPU (rustc + LLVM) and the GPU (cuda-oxide -> PTX, launched `<<<1, 1>>>`), and compare a rolling hash of intermediate values.

---

## Why <<<1, 1>>>?

CPUs and GPUs have completely different concurrency models, so comparing multi-thread SIMT behavior against a single CPU thread would be meaningless. Running each generated MIR seed with **1 block and 1 thread** turns the GPU into a scalar execution oracle for the exact same MIR:

```text
generated #[custom_mir] seed
  ├──► rustc + host LLVM (CPU)       ──► 64-bit trace hash A
  └──► cuda-oxide -> PTX <<<1, 1>>>  ──► 64-bit trace hash B   (must match A!)
```

Instead of copying every intermediate local back to host memory, `fuzzer::dump_var(...)` folds scalars, arrays, tuples (up to 5 elements), structs, and enums, nested arbitrarily, into a single `u64` byte hash at multiple points across basic blocks.

---

## Harness Layout and Seed Flow

| Component                                             | Role                                                    |
|:------------------------------------------------------|:--------------------------------------------------------|
| `cuda-oxide/crates/fuzzer`                            | `#![no_std]` trace hash API + vendored `rustlantis`     |
| `cuda-oxide/crates/fuzzer/tools/mir_generator.py`     | Extracts `#[custom_mir]` and rewrites `dump_var` tuples |
| `cuda-oxide/crates/fuzzer/tools/run_seed.py`          | Batch runner, classifier, and failure artifact logger   |
| `crates/rustc-codegen-cuda/examples/rustlantis-smoke` | Host/GPU runner including `src/generated_case.rs`       |

For each numeric seed, `run_seed.py` generates a deterministic `#[custom_mir]` function, writes it into `rustlantis-smoke/src/generated_case.rs`, runs `cargo oxide run rustlantis-smoke`, and classifies the outcome.

---

## Running Campaigns

From the repository root:

```bash
# Run a single seed
python3 cuda-oxide/crates/fuzzer/tools/run_seed.py --seed 192

# Run a 20-seed sweep without stopping on the first failure
python3 cuda-oxide/crates/fuzzer/tools/run_seed.py --start 0 --count 20 --keep-going
```

Useful flags: `--keep-logs` (save passing seed logs too), `--no-build` (reuse an existing `rustlantis` binary), and `--append-summary` (append to `cuda-oxide/crates/fuzzer/artifacts/summary.jsonl` instead of overwriting it).

---

## Reading Seed Outcomes

| Status                   | Meaning                                                             |
|:-------------------------|:--------------------------------------------------------------------|
| `PASS`                   | CPU and GPU trace hashes matched                                    |
| `MISMATCH`               | Compiled and ran on both targets, different hashes (codegen bug!)   |
| `COMPILE_FAIL [backend]` | Valid scalar case rejected by cuda-oxide (missing MIR/type arm)     |
| `UNSUPPORTED [adapter]`  | Seed uses raw pointers/refs or `>5`-element tuples in its signature |

Raw pointers and references are skipped by design at the trace boundary because CPU and GPU virtual addresses differ (`[u128; 4]` and `(u32, f64)` hash cleanly; `*const i8` is declined by the adapter). Structs and enums that hold a pointer or a float are not traced either.

Every failing seed writes its command, compiler output, and exact `generated_case.rs` snapshot under `cuda-oxide/crates/fuzzer/artifacts/` so you can reproduce and fix the compiler gap directly.
