# Tile Libraries

A **tile library** packages Rust SIMT functions (`#[tile_export]`) into a .tilelib archive so the CUDA Tile compiler (tileiras, CUDA 13.5+) can call them from inside a Tile C++ or cuTile Python kernel and link everything into one `cubin` (cutile-rs caller support is planned).

| Mode              | Rust Attribute                   | Packaging Command                                      | Tile Size `N`                        |
|:------------------|:---------------------------------|:-------------------------------------------------------|:-------------------------------------|
| **Static mode**   | `#[tile_export(tile_shape = N)]` | `cargo oxide tilelib <crate> --arch sm_120`            | Fixed `N` compiled ahead of time     |
| **Provider mode** | `#[tile_export]`                 | `cargo oxide tilelib <crate> --arch sm_120 --provider` | Caller picks `N`; compiled on demand |

```{figure} images/tilelib-direct-linkage.svg
:align: center
:width: 100%

Static .tilelib flow: `cargo oxide tilelib` emits .ltoir device code and .tilebc interface/implementation modules, packaged by tileiras.
```

---

## 1. Writing #[tile_export] Functions

Add `#[tile_export]` to a standard Rust function (from [`tilelib_relu`](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide/crates/rustc-codegen-cuda/examples/tilelib_relu)):

```rust
use cuda_device::{tile_export, warp};

/// 1. Fixed-size per-element export (128 independent thread calls)
#[tile_export(tile_shape = 128)]
pub fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// 2. In-place mutation with custom Tile declaration and C symbol names
#[tile_export(tile_shape = 128, name = "scale_in_place", symbol = "scale_in_place_impl")]
pub fn scale(x: &mut f32, factor: f32) {
    *x *= factor;
}

/// 3. Warp-synchronized export (all 32 lanes enter together)
#[tile_export(tile_shape = 128, sync = "warp")]
pub fn warp_sum(x: f32) -> f32 {
    let mut total = x;
    let mut offset = 16;
    while offset > 0 {
        total += warp::shuffle_xor_f32_sync(u32::MAX, total, offset);
        offset /= 2;
    }
    total
}

/// 4. Parametric export (no `tile_shape`; served via `--provider`)
#[tile_export]
pub fn relu_any(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}
```

### Attribute options and ABI rules

| Attribute Key               | Default            | Meaning                                                  |
|:----------------------------|:-------------------|:---------------------------------------------------------|
| `tile_shape = N`            | Parametric         | Fixed 1D tile extent (positive integer literal)          |
| `name = "..."`              | Rust function name | Tile-side declaration name                               |
| `symbol = "..."`            | `<name>_impl`      | Linker symbol in LTOIR (cannot start with `cuda_oxide_`) |
| `sync = "none"` or `"warp"` | `"none"`           | Invocation group (`"warp"` requires `N % (32 * F) == 0`) |
| `arch = ["sm_120", ...]`    | All targets        | Restricts supported compute capabilities                 |

| Rust Parameter              | Tile Access | Footprint `F` | Generated C Wrapper Parameter |
|:----------------------------|:------------|:--------------|:------------------------------|
| `x: T`                      | `in`        | 1             | `T` by value                  |
| `x: &T` / `&[T; F]`         | `in`        | 1 / `F`       | `*const T`                    |
| `x: &mut T` / `&mut [T; F]` | `inout`     | 1 / `F`       | `*mut T`                      |
| `-> T` (return value)       | `out`       | 1             | `*mut T` (appended last)      |

Compile-time rules enforced by `#[tile_export]` and `cargo oxide tilelib`:
- **Supported element types (`T`)**: `f16`, `f32`, `f64`, `i8`..`i64`, `u8`..`u64` (1D tiles only; no `bf16` or `SharedArray` scratch inside exports).
- **Inputs before outputs & uniform footprint**: All `in` parameters must precede `&mut` (`inout`) parameters, every export must have at least one `inout` or `out`, and all parameters of an export must share the same footprint `F`.

---

## 2. Building Static and Provider Libraries

```bash
# Static library (--print dumps human-readable .tilelib.mlir):
cargo oxide tilelib tilelib_relu --arch sm_120 --print

# Parametric provider library (embeds NVVM IR into a dlopen cdylib inside .tilelib):
cargo oxide tilelib tilelib_relu --arch sm_120 --provider
```

```{figure} images/tilelib-provider-linkage.svg
:align: center
:width: 100%

Provider .tilelib flow: tileiras loads the embedded provider .so during Tile compilation and compiles size-specialized wrappers (`relu_any_impl__N128`, `relu_any_impl__N256`) to LTOIR on demand.
```

Packaging the final .tilelib archive requires tileiras from **CUDA 13.5+** (set `OXIDE_TILE_PROVIDER_LOG=1` to trace provider queries). On CUDA 13.4, you can still verify all generated wrappers on the GPU via nvJitLink:

```bash
cargo oxide run tilelib_relu --emit-nvvm-ir --arch sm_120
```

---

## 3. Calling Exports from Tile Kernels

### From Tile C++ (nvcc --enable-tile --tile-preview simt)

```cpp
namespace ct = cuda::tiles;
using tile_f32 = ct::tile<float, ct::shape<128>>;

__experimental_foreign_decl__ __experimental_foreign_name__("relu")
    tile_f32 relu(tile_f32 x, [[cutile::experimental_inout]] tile_f32 relu_out);

[[cutile::hint(0, num_worker_warps_per_cta = 4)]] __tile_global__ void kernel(float* x, float* y) {
    auto xs = ct::partition_view { ct::tensor_span { x, ct::shape<128> {} }, ct::shape<128> {} };
    auto ys = ct::partition_view { ct::tensor_span { y, ct::shape<128> {} }, ct::shape<128> {} };
    ys.store(relu(xs.load(0), ys.load(0)), 0);
}
```

```bash
nvcc --enable-tile --tile-preview simt -Xtileiras=-l=tilelib_relu.tilelib \
     -std=c++20 -arch=sm_120 -o tile_caller cpp/tile_caller.cu
```

### From cuTile Python (cuda.tile_preview.foreign_call)

```python
import cuda.tile as ct
from cuda import tile_preview as tp

TILE = 128
LIB = tp.Tilelib(path="tilelib_relu.tilelib", version="0.1.0")


def relu_tile(x, y):
    pid = ct.bid(0)
    tile = ct.load(x, index=(pid,), shape=(TILE,))
    out_slot = ct.zeros((TILE,), dtype=ct.float32)
    (out,) = tp.foreign_call(
        tilelibs=(LIB,),
        symbol_name="relu",
        constant_params=(),  # pass (TILE,) for parametric --provider exports
        inputs=(tile, out_slot),
        output_types=((ct.float32, (TILE,)),),
    )
    ct.store(y, index=(pid,), tile=out)
```
