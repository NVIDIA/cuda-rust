# Kernel Families

Real GPU workloads often ship multiple ahead-of-time compiled specializations of the same operation (for example a 256x256 GEMM tile for medium matrices, a 512x256 tile for large matrices, and a short-`K` kernel for skinny shapes). `cuda_host::KernelFamily` dispatches across a fixed array of compiled variants on the CPU while keeping **safety/eligibility** strictly separate from **performance preference**.

```{figure} images/kernel-family-selection.svg
:align: center
:width: 100%

`KernelFamily` selection flow: both manual `Force(id)` overrides and `Auto` cache/selector lookups pass through `KernelProblem::validate` before returning a launcher.
```

---

## Core Design: Eligibility vs. Preference

| Trait / Type                                    | Role                                                                            |
|:------------------------------------------------|:--------------------------------------------------------------------------------|
| `KernelFamily<Id, Entry, Meta, const N: usize>` | Owns `N` compiled variants under a versioned `name@revision` ID                 |
| `KernelVariant<Id, Entry, Meta>`                | Pairs a semantic `Id`, launcher `Entry`, and tuning/limit `Meta`                |
| `KernelProblem<Variant>`                        | **Eligibility (correctness)**: `validate(&self, variant)` rejects unsafe shapes |
| `KernelSelector<Problem, Variant, Id>`          | **Preference (speed)**: picks an `Id` from the non-empty `eligible` slice       |
| `KernelSelectionCache<Problem, Id>`             | Optional cache (`NoKernelSelectionCache` disables caching)                      |

Three rules keep dispatch sound as tuning evolves:

1. **Put every correctness requirement in `KernelProblem::validate`** (alignment, tile divisibility, minimum SM, shared-memory cap, grid limits). Never rely on `KernelSelector` to skip an invalid kernel.
2. **Use stable semantic `Id`s** (an `enum` like `GemmTile::M256xN256`, never array indices, function pointers, or `TypeId`), and bump the `u32` `revision` in `KernelFamily::try_new(name, revision, variants)` whenever variant membership, metadata, or declaration order changes.
3. **Treat cached IDs as untrusted hints**: `SelectionMode::Auto` re-resolves and re-runs `problem.validate(variant)` on every cache hit, falling back cleanly to `Selector` if a cached entry is unknown or no longer eligible. `SelectionMode::Force(id)` bypasses the cache and selector for CLI/env overrides while still enforcing `problem.validate` (returning `UnknownForcedVariant` or `IneligibleForcedVariant` on mismatch).

---

## Minimal Example

`KernelFamily` is pure CPU logic and can be unit-tested without a GPU (`cargo test -p cuda-host --test kernel_family`):

```rust
use cuda_host::{
    KernelFamily, KernelFamilyId, KernelProblem, KernelSelector, KernelVariant,
    NoKernelSelectionCache, SelectionMode, SelectionSource,
};
use std::convert::Infallible;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyId {
    Scalar,
    Chunk256,
}

#[derive(Clone, Copy)]
struct Meta {
    min_len: usize,
    multiple: usize,
}

type Entry = fn(&[f32], &mut [f32]);
type Variant = KernelVariant<CopyId, Entry, Meta>;

struct Problem {
    len: usize,
}

#[derive(Debug)]
struct NotAligned;
impl std::fmt::Display for NotAligned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("length incompatible with variant")
    }
}
impl std::error::Error for NotAligned {}

impl KernelProblem<Variant> for Problem {
    type Rejection = NotAligned;

    fn validate(&self, v: &Variant) -> Result<(), Self::Rejection> {
        let m = v.metadata();
        if self.len >= m.min_len && self.len.is_multiple_of(m.multiple) {
            Ok(())
        } else {
            Err(NotAligned)
        }
    }
}

fn dispatch(input: &[f32], output: &mut [f32]) -> Result<(), Box<dyn std::error::Error>> {
    let copy_all: Entry = |s, d| d.copy_from_slice(s);
    let family = KernelFamily::try_new(
        "vector-copy",
        1,
        [
            KernelVariant::new(CopyId::Scalar, copy_all, Meta { min_len: 0, multiple: 1 }),
            KernelVariant::new(CopyId::Chunk256, copy_all, Meta { min_len: 1024, multiple: 256 }),
        ],
    )?;

    // Annotate closure parameter types so FnMut lifetime inference stays general:
    let mut pick_widest = |_: KernelFamilyId, _: &Problem, eligible: &[&Variant]| {
        let best = eligible.iter().copied().max_by_key(|v| v.metadata().multiple).unwrap();
        Ok::<_, Infallible>(*best.id())
    };
    let mut cache = NoKernelSelectionCache;

    let problem = Problem { len: input.len() };
    let chosen = family.select(&problem, SelectionMode::Auto, &mut pick_widest, &mut cache)?;
    assert_eq!(chosen.source(), SelectionSource::Selector);
    (*chosen.variant().entry())(input, output);
    Ok(())
}
```

In GPU applications, `Entry` is a typed launcher function or enum wrapping generated `#[cuda_module]` methods. See [`gemm_sol_final`](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide/examples/gemm_sol_final) (which selects across `M256xN256`, `M512xN256`, and short-`K` Blackwell GEMM kernels with validated `GEMM_SOL_VARIANT` overrides) and [`cuda-oxide/crates/cuda-host/tests/kernel_family.rs`](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/cuda-host/tests/kernel_family.rs).
