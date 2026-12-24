# The Lowering Pipeline

Once `mem2reg`, `#[verify]`, and `mir-transforms` finish preparing a `dialect-mir` module, `mir-lower` (`cuda-oxide/crates/mir-lower/`) converts every Rust-level type and operation into `pliron-llvm`, `nvvm-transforms` legalizes the module when targeting `libNVVM`, and `llvm-export` + `llc` (or `libNVVM` / `nvJitLink`) emit the final GPU binary.

---

## `DialectConversion` in `mir-lower`

Instead of hand-walking basic blocks, `mir-lower` uses Pliron's `DialectConversion` + `DialectConversionRewriter` framework. Every `dialect-mir` and `dialect-nvvm` operation implements the `MirToLlvmConversion` op interface (`crates/mir-lower/src/conversion_interface.rs`), and the framework handles type conversion on block arguments, def-before-use ordering, and operation replacement automatically.

For each `MirFuncOp`, `mir-lower`:

1. **Builds the `llvm.func` signature** (applying kernel-boundary scalarization or internal-call flattening).
2. **Propagates entry attributes** (`gpu_kernel`, `.maxntid` / `.reqntid`, `.minnctapersm`, `.reqnctapercluster`, inline intent).
3. **Moves basic blocks via `inline_region`** so branch targets stay valid without remapping.
4. **Inserts an entry prologue** to reassemble flattened slice parameters (`insertvalue`).
5. **Rewrites every op** through `MirToLlvmConversion::convert` across `convert/ops/*` and `convert/intrinsics/*`.

---

## Type Flattening and Address Spaces

LLVM has no signedness on integer types, no fat pointers, and no Rust enums:

| `dialect-mir` Type              | `pliron-llvm` Type            | Lowering Rule                                         |
|:--------------------------------|:------------------------------|:------------------------------------------------------|
| `IntegerType(32, Signed/Unsign)`| `i32` (signless)              | Sign moves onto ops (`icmp slt` vs `icmp ult`)        |
| `MirSliceType<T>`               | `{ ptr addrspace(1), i64 }`   | Fat pointer split into data pointer + element count   |
| `MirTupleType<A, B>`            | `{ A, B }`                    | Anonymous struct with `rustc` field offsets           |
| `MirStructType`                 | `{ fields..., [N x i8] }`     | Explicit padding arrays matching `rustc` layout       |
| `MirEnumType`                   | `{ discr, [M x i8] }`         | Tag + byte array sized to largest variant             |
| `MirPtrType<T, addrspace: 3>`   | `ptr addrspace(3)`            | Opaque pointer preserving GPU address space           |

### 32-bit shared-memory pointers (`addrspace(3)`)

`SharedArray` and `DynamicSharedArray` allocations emit module-level globals in `addrspace(3)`, and pointer offsets (`.add()`, indexing, `.cast()`) stay in `addrspace(3)` rather than casting eagerly to 64-bit generic `ptr`. Paired with `--nvptx-short-ptr` (`p3:32:32:32`), LLVM and `ptxas` keep shared-memory addresses in 32-bit `%r` registers and fold constant byte offsets directly into `ld.shared`, `st.shared`, and `ldmatrix` immediates.

### Over-aligned enums

When a `#[repr(align(N))]` enum's tag and payload bytes have smaller natural alignment than `N`, `mir-lower` prepends a zero-byte alignment anchor (capped at `[0 x i128]`) and stamps the exact Rust alignment onto every `alloca`, `load`, and `store`:

```{figure} images/enum-alignment-anchor.svg
:align: center
:width: 100%

Zero-length `[0 x i128]` alignment anchor on over-aligned enums, paired with explicit alignment attributes on memory operations.
```

(lowering-argument-scalarization)=

### Kernel ABI vs. internal calls

The CUDA Driver API passes kernel arguments through `.param` slots, so `mir-lower` distinguishes `#[kernel]` boundaries from internal device calls:

| Rust Parameter        | `#[kernel]` Entry Signature        | Internal `.func` Signature |
|:----------------------|:-----------------------------------|:---------------------------|
| `&[T]` / `DisjointSlice<T>` | `ptr addrspace(1), i64`      | Flattened scalars          |
| Scalar (`u32`, `f32`) | Passed directly                    | Passed directly            |
| Struct / closure `T`  | Single `byval` `{ ... }` `.param`  | Flattened fields           |
| `#[grid_constant] &T` | Single `byval` `T` (shared addr)   | Pointer                    |
| Zero-sized type (ZST) | Omitted from `.param` packet       | Omitted                    |

---

## Lowering GPU Intrinsics

`dialect-nvvm` operations lower through one of two routes:

1. **Direct LLVM NVVM intrinsic call** when LLVM's NVPTX backend exposes a matching built-in (filling in fixed immediate operands like the warp-width clamp `31` on shuffles):
   ```llvm
   %v0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
   %v1 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %val, i32 %mask, i32 31) #0
   ```
2. **Convergent inline PTX (`llvm.inline_asm`)** when no LLVM intrinsic exists or exact PTX modifiers are needed:
   ```llvm
   call void asm sideeffect convergent "wgmma.fence.sync.aligned;", ""()
   ```

---

## Debug Locations and Variable Scopes

`cuda-oxide` threads `rustc` source `Span`s through Pliron `Location`s into DWARF metadata:

- **`--lineinfo` (optimized line tables)**: Attaches `!DILocation` (creating `!DILexicalBlockFile` + `inlinedAt` chains when stepping from `src/main.rs` into cross-file helpers like `cuda-device/src/thread.rs`) while keeping full `mem2reg` and `opt -O2` performance.
- **`--device-debug` (full `-G` variable debug)**: Skips `mem2reg`, `mir-transforms` unrolling, and `opt -O2`, runs `llc -O0`, and emits `@llvm.dbg.declare` with `DICompositeType` field offsets so `cuda-gdb` can print structs, tuples, and locals across their lexical scope. Source-scope IDs keep caller and inlined-callee formal argument indices (`arg: 1`) distinct in DWARF.

---

## Symbol Sanitization

Reserved symbol prefixes keep kernel and FFI discovery unambiguous during MIR collection and are stripped before final output:

```text
#[kernel] pub fn vecadd          ──► @vecadd               (or @scale_TID_<hex32> when generic)
#[device] pub fn helper          ──► @helper               (strips cuda_oxide_device_<hash>_)
#[device] extern "C" { fn cub }  ──► declare ... @cub(...) (strips cuda_oxide_device_extern_<hash>_)
plain Rust helper foo::bar       ──► @foo__bar             (:: sanitized to __)
```

---

## Tool Resolution: `llc`, `opt`, and `libNVVM`

For standard PTX builds, `cuda-oxide-codegen` resolves `llc` first and then picks a **same-major** `opt` binary (so `opt` and `llc` never disagree on LLVM IR syntax):

| Priority | `llc` Resolution Order                            | Matching `opt` / `llvm-link` Order           |
|:---------|:--------------------------------------------------|:---------------------------------------------|
| 1st      | `$CUDA_OXIDE_LLC`                                 | `$CUDA_OXIDE_OPT` / `$CUDA_OXIDE_LLVM_LINK`  |
| 2nd      | `rustup` `llvm-tools` (`1.99.1` ships LLVM 23)    | Sibling binary next to chosen `llc`          |
| 3rd      | `llc-23`, `llc-22`, `llc-21` on `PATH`            | `rustup` `llvm-tools` (if same LLVM major)   |
| 4th      | `llc` on `PATH` (rejected if older than LLVM 21)  | `opt-23` / `opt-22` / `opt-21` (same major)  |

When a kernel calls CUDA `libdevice` math (`sin`, `cos`, `exp`, `pow`, ...) and IR-level `llvm-link` is unavailable, or when `--emit-nvvm-ir` / `emit-ltoir` / `tilelib` is requested, the pipeline routes through **`nvvm-transforms`** + `libNVVM` + `nvJitLink`:

- **Blackwell+ (`sm_100+`)**: Modern `libNVVM` accepts opaque-pointer LLVM IR.
- **Pre-Blackwell (`sm_70`..`sm_90a`)**: `nvvm-transforms` legalizes the module into CUDA's legacy LLVM 7 typed-pointer NVVM IR dialect. Operations whose memory ordering or scope would be silently weakened by legacy NVVM (such as block/system-scoped or acquire/release integer `cmpxchg`) are rewritten to explicit scoped inline PTX (`sm_70+`), and unsupported shapes fail closed rather than dropping ordering guarantees.

Next: [Adding New Intrinsics](adding-new-intrinsics.md) and [Catalog-Generated Intrinsics](catalog-generated-intrinsics.md) show how to extend the compiler with new GPU instructions.
