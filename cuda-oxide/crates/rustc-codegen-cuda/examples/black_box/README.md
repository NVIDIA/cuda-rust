# `black_box` Example

Regression coverage for `core::hint::black_box` (`core::intrinsics::black_box`)
in device kernels (issue #1822).

## What This Covers

1. **LLVM FMA contraction barrier (`f32` and `f64`)** — `fma_guarded` emits
   separate `mul`/`add` instructions with no `.local` spills and no hardware
   fences, while `fma_unprotected_control` contracts to `fma.rn.f32`/`fma.rn.f64`
   (verified by `verify-code-shape.sh`).
   Note: under default `--fmad=true`, `ptxas` may still fuse PTX `mul.f32` +
   `add.f32` without `.rn` into SASS `FFMA` (matching `nvcc`'s
   `asm volatile("" : "+f"(p))`); use `--no-fmad` (`CUDA_OXIDE_NO_FMA=1`) when
   strict double rounding through `ptxas` is required.
2. **Constant-folding barrier** — `const_fold_barrier` proves `black_box(7u32) * 6`
   keeps a live integer multiply/scale instead of folding into immediate `42`.
3. **Scalar register types** — `bool`, `u8`, `i8`, `u16`, `i16`, `u32`, `i32`,
   `u64`, `i64`, `u128`, `i128`, `f32`, `f64`.
4. **Pointers** — generic pointers (`&mut u32` -> `*mut u32`) and shared-memory
   (`SharedArray`) pointers (`addrspace(3)`).
5. **Aggregates and zero-sized types** — structs, bool-bearing padded structs,
   over-aligned `#[repr(C, align(16))]` structs, arrays, tuples, `Option<u32>`,
   `()`, `[u32; 0]`, and empty marker structs.

## Usage

```bash
cargo oxide run black_box
bash crates/rustc-codegen-cuda/examples/black_box/verify-code-shape.sh
cargo oxide run --emit-nvvm-ir --arch=sm_86 black_box
```
