# Closures and Generics

Rust's zero-cost abstractions (type generics, const generics, trait bounds, compile-time policies, and closures with captures) compile directly to specialized GPU entry points with zero virtual dispatch or runtime overhead.

---

## 1. Generic and Const-Generic Kernels

Any `#[kernel]` or `#[device]` function can take type parameters, trait bounds, and `const` generics:

```rust
use core::ops::Mul;
use cuda_device::{DisjointSlice, kernel};

#[kernel]
pub fn scale<T: Copy + Mul<Output = T>>(factor: T, input: &[T], mut out: DisjointSlice<T>) {
    if let Some((slot, idx)) = out.get_mut_indexed() {
        *slot = input[idx.get()] * factor;
    }
}

#[kernel]
pub fn add_const<const DELTA: u32>(mut out: DisjointSlice<u32>) {
    if let Some((slot, _)) = out.get_mut_indexed() {
        *slot += DELTA;
    }
}
```

Specialize at the host launch call site with standard turbofish syntax (`module.scale::<f32>(...)`, `module.add_const::<4>(...)`):

| Rust Instantiation          | Emitted PTX Entry Name |
|:----------------------------|:-----------------------|
| `vecadd` (non-generic)      | `vecadd`               |
| `scale::<f32>`              | `scale_TID_<hex32>`    |
| `add_const::<4>`            | `add_const_TID_<hex32>`|
| `map::<f32, _>` (closure)   | `map_TID_<hex32>`      |

`<hex32>` is `rustc`'s 128-bit `FnDef` type-id hash (with borrow lifetimes erased so lifetimes never duplicate PTX). Both host and device compute the same hash from the pinned toolchain, so treat PTX specialization names as build-coupled rather than a stable external symbol ABI.

---

## 2. Compile-Time Kernel Policies (`cuda_device::config`)

When tuning a kernel across block sizes, tile shapes, and loop-unroll factors, group those constants on a zero-sized policy trait instead of passing runtime branches:

```rust
use cuda_core::LaunchConfig1D;
use cuda_device::config::{Policy, PolicyId};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract};
use cuda_host::cuda_module;

trait TransformPolicy: Policy {
    const MAX_THREADS: u32;
    const MIN_BLOCKS: u32;
    const UNROLL: u32;
}

enum SmallPolicy {}
impl Policy for SmallPolicy {
    const ID: PolicyId = PolicyId::new(0x706f_6c69_6379_5f63, 1);
}
impl TransformPolicy for SmallPolicy {
    const MAX_THREADS: u32 = 64;
    const MIN_BLOCKS: u32 = 2;
    const UNROLL: u32 = 2;
}

enum WidePolicy {}
impl Policy for WidePolicy {
    const ID: PolicyId = PolicyId::new(0x706f_6c69_6379_5f63, 2);
}
impl TransformPolicy for WidePolicy {
    const MAX_THREADS: u32 = 256;
    const MIN_BLOCKS: u32 = 1;
    const UNROLL: u32 = 4;
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(P::MAX_THREADS, P::MIN_BLOCKS)]
    #[launch_contract(domain = 1)]
    pub fn transform<P: TransformPolicy>(mut out: DisjointSlice<u32>) {
        if let Some((slot, _)) = out.get_mut_indexed() {
            let mut step = 0;
            #[unroll(P::UNROLL)]
            while step < 8 {
                *slot = slot.rotate_left(1);
                step += 1;
            }
        }
    }
}
```

Each concrete policy produces its own PTX `.entry` with folded `.maxntid`, `.minnctapersm`, and unroll factor, and its own branded `PreparedLaunch`:

```rust
let small = module.prepare_transform::<SmallPolicy>(LaunchConfig1D::new(4, 64, 0))?;
module.transform::<SmallPolicy>(&stream, &small, &mut output)?;

let wide = module.prepare_transform::<WidePolicy>(LaunchConfig1D::new(1, 256, 0))?;
module.transform::<WidePolicy>(&stream, &wide, &mut output)?;
```

- **Where policy constants apply**: `#[launch_bounds(P::MAX_THREADS, P::MIN_BLOCKS)]` and `#[unroll(P::UNROLL)]` evaluate per monomorphized specialization (`#[launch_contract]` fields, cluster sizes, and dynamic shared memory take literals).
- **Metadata descriptors**: `cuda_device::config` also provides zero-cost type markers (`Tile`, `Atom`, `Shape1..3`, `RowMajor`, `ColumnMajor`, `Global`, `Shared`, `Register`, `TensorMemory`, `Thread`, `Warp`, `WarpGroup`, `Block`, `Cluster`) for domain libraries; see the [`policy_config`](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide/crates/rustc-codegen-cuda/examples/policy_config) example.

---

## 3. Passing Closures from Host to GPU

Kernels generic over `F: Fn(...)` accept closures directly at launch:

```rust
#[kernel]
pub fn map<F: Fn(f32) -> f32 + Copy>(f: F, input: &[f32], mut out: DisjointSlice<f32>) {
    if let Some((slot, idx)) = out.get_mut_indexed() {
        *slot = f(input[idx.get()]);
    }
}
```

```rust
let factor = 2.5f32;
// SAFETY: 1D launch and matching buffer lengths.
unsafe {
    module.map::<_>(
        &stream,
        LaunchConfig::for_num_elems(1024),
        move |x| x * factor,
        &input_dev,
        &mut output_dev,
    )?;
}
```

How closure captures cross the boundary:

| Closure Kind              | What Travels in `.param`              | Requirements & Tradeoff                         |
|:--------------------------|:--------------------------------------|:------------------------------------------------|
| **`move \|x\| ...` (default)** | Captured values copied by value (`byval`) | Works on every OS and GPU; host vars can drop |
| **Non-`move` `\|x\| ...`**| Host pointers inside `byval` struct   | Dereferenced via Linux HMM (Turing+); host vars must outlive GPU sync |
| **Zero-capture `\|x\| ...`**| Stripped (zero-sized type)          | Zero `.param` bytes                             |
| **In-kernel closure**     | Stays on GPU (inlined)                | Normal Rust semantics, zero ABI cost            |

Prefer `move` closures unless you intentionally want demand-paged HMM access to a host variable on Linux.

---

## 4. Cross-Crate Kernels

A library crate can export a `pub mod` annotated with `#[cuda_module]` (including generic kernels), and any downstream binary crate can load and launch it:

```rust
use my_kernel_lib::kernels;

// SAFETY: `my_kernel_lib` owns its embedded device bundle.
let module = unsafe { kernels::load(&ctx)? };
module.vecadd(&stream, &prepared, &a, &b, &mut c)?;
```

For generic cross-crate kernels, monomorphization and PTX emission happen when compiling the downstream crate that supplies the concrete type arguments. See `cross_crate_kernel` and `cuda_module_in_lib` in `crates/rustc-codegen-cuda/examples/`.
