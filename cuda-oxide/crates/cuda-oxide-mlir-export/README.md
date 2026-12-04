# cuda-oxide MLIR export

This crate maps cuda-oxide operations to MLIR accepted by the pinned CUTLASS 4.7
compiler: explicit builtin, MIR, NVVM and CuTe mapping packs, source checks, typed
translation plans and consumer profiles. The generic printer comes from upstream
`pliron-mlir-interop`.

```text
shared Pliron module (dialect-mir, dialect-cute, dialect-nvvm)
        │ CuTe whole-module verification and the architecture gate
        ▼
typed target plan            explicit mapping recipes, checked value and block connections
        │ local ToMlirOp, ToMlirType and ToMlirAttr adapters
        ▼
Pliron target graph  ──►  upstream GenericOp and MlirPrinter  ──►  MLIR text
        │
        ▼
official CUTLASS 4.7 compiler  ──►  cubin, validated and embedded in the host binary
```

`render_module` returns `Result<String, TranslationError>`; an unsupported mapping or a
malformed plan is an error. The workspace pins crates.io `pliron-mlir-interop = "=0.1.0"`
with Pliron `=0.20.0`; no upstream source is vendored. Two compatibility pieces live in
the local adapter under `src/interop/`: typed discardable attributes render through the
upstream `MlirPrinter` and pass to `GenericOp::attr_raw`, and block-argument locations are
restored into complete block-header lines derived from the target graph, where each
header must match a single block or export fails rather than dropping a location. The
export manifest names this contract `pliron-mlir-interop-0.1.0+cuda-oxide.2`, so cached
artifacts cannot reuse an older printer contract. MIR, CuTe and NVVM mappings stay local;
upstream's bundled LLVM source-dialect translations are not used.

cuda-oxide installs the exact CUTLASS release archive, verifies the archive and library
digests, and loads that versioned library explicitly. The backend extracts and validates
the cubin and embeds it for the ordinary launch path. Set `CUDA_OXIDE_MLIR_OUTPUT=<file>`
to keep the MLIR text; select `CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir` to compile it.

The SM100 primitive pack additionally maps two-CTA FP16 TCGen05 MMA with A
collector selectors, tensor-memory allocation/load/commit/wait operations,
cluster synchronization, elected-lane results and multicast TMA. The
[`fp16_gemm_256x352_cute`](../../cute-rs-preview/examples/fp16_gemm_256x352_cute)
example exercises these together. It also preserves fixed cluster dimensions
in `nvvm.cluster_dim` and the scalar order of compiler-created register arrays.
A shared-memory operand descriptor built at runtime inside device code with
`Tcgen05SmemDescriptor` exports as one `nvvm.tcgen05_mma_smem_desc_v2` operation
rather than raw shifts and ORs (`const` items still fold at Rust compile time into
`u64` constants), so downstream MLIR passes see which shared buffer an MMA reads.
Unsupported primitive selectors and intrinsic identities fail at export.

## Primitive-only profile

Select `CUDA_OXIDE_MLIR_PROFILE=cutlass-primitives-mlir22` together with the
CUTLASS backend for Rust kernels using `cutlass_primitives`. This profile
accepts ordinary MIR plus the reviewed NVVM subset and rejects CuTe operations,
types and attributes recursively. It targets `sm_100a`, `sm_103a` and `sm_120a`; TCGen05
requires `sm_100a` or `sm_103a`, while MXF4 register MMA requires `sm_120a`. The default full
CuTe profile remains available. Profile identity participates in build caching.

Real Rust fixtures also exercise checked arithmetic, padded tuple carriers,
Direct/Single enum storage, static shared globals and Rust pointer-address
semantics. Of the niche enum layouts only the null-pointer `Option<&T>` shape
is accepted (one generic-space pointer, null meaning `None`); every other
niche encoding fails closed. Explicit NVVM shared offsets preserve AS3/AS7; Rust address casts
convert named pointers to generic addresses first. See the
[cutlass-primitives README](../../cute-rs-preview/cutlass-primitives/README.md).

See [`hoist_enum_scratch`](src/mir/checked.rs) for why enum scratch allocations
move to the function entry while their loads and stores stay in place.

## Quarantined diagnostic profile (`cuda-device-diag-mlir22`)

Native `cuda_device` SIMT kernels always compile through `cuda-oxide`'s native
LLVM/PTX pipeline; both `cutlass-full-cute-mlir22` and `cutlass-primitives-mlir22`
reject raw `cuda_device` operations such as `nvvm.barrier0`, `cp_async_cg_16`,
`cp_async_wait_all`, raw `tcgen05_mma_f16`, `tcgen05_commit_shared_cluster`, and
non-CG2 multicast TMA loads.

Select `CUDA_OXIDE_MLIR_PROFILE=cuda-device-diag-mlir22` **only** when exporting
MLIR for offline static-analysis passes (such as `cutlass-opt --nvvm-diag`) or
internal cross-checking. Never use it as a production or benchmark compilation
path for `cuda_device` kernels.

## Scalar code and control flow

These mappings handle the ordinary scalar code around a CuTe kernel:

```text
mir.func / mir.return        → func.func / func.return
mir.goto / mir.cond_br       → cf.br / cf.cond_br
mir.assert                  → cf.assert
mir.constant                 → arith.constant
mir.add / sub / mul          → arith.add* / sub* / mul*
mir.div / rem                → signed or unsigned arith operation
mir.lt / le / gt / ge        → arith.cmpi or arith.cmpf
mir.eq / ne                  → arith.cmpi or arith.cmpf
mir.cast                     → the matching arith conversion
```

Rust's `usize` is a 64-bit unsigned integer on the CUDA target. MLIR integer
types do not write signedness in the type, so it becomes `i64`:

```text
Pliron                           MLIR
builtin.integer ui64            i64
mir.div on that ui64            arith.divui
mir.lt  on that ui64            arith.cmpi ult
```

The operation name keeps the part that matters. A signed `i64` division uses
`arith.divsi`; an unsigned `u64` division uses `arith.divui`. The translator
looks at the Pliron type before both types become MLIR `i64`.

Control flow maps to `cf`, not `scf`. Rust MIR is already a graph of basic
blocks and can jump in shapes that are not a neat `if` or `for` loop:

```text
        mir.cond_br
          /      \
    block A     block B
          \      /
            join

                ↓

         cf.cond_br
          /      \
    block A     block B
          \      /
            join
```

Later MLIR passes may rebuild structured loops. The exporter does not guess
that structure while translating the graph.

## Pointers and small Rust values

The elementwise kernel still contains ordinary Rust values around its CuTe
views. They keep their physical shape when they cross into MLIR:

```text
mir.ptr<T>                 → !llvm.ptr
mir.slice<T>               → !llvm.struct<(!llvm.ptr, i64)>
mir.array<T, 4>            → !llvm.array<4 x T>
mir.struct<A, B>           → !llvm.struct<(A, B)>

mir.alloca / load / store  → llvm.alloca / load / store
mir.field_addr             → llvm.getelementptr
mir.extract_field          → llvm.extractvalue
```

Rust can reorder fields and insert padding. The translator reads the MIR
layout and rebuilds that exact physical order. It refuses packed or otherwise
different by-value layouts instead of silently changing an address.

For `#[grid_constant] value: &T`, the host passes `T` by value. Every thread
borrows the same read-only kernel parameter storage:

```text
host T -> one by-value launch argument -> device &T shared by the grid
```

The exporter records the value's size with `llvm.byval`, its Rust alignment
with `llvm.align`, and shared read-only storage with `nvvm.grid_constant`.
For a TMA descriptor this means 128 bytes aligned to 64 bytes. Slices expand
into pointer and length arguments, so these attributes follow the descriptor
to its new argument index.

The backend checks the cubin's parameter sizes and offsets before saving it.
Missing or inconsistent metadata fails compilation. The caller still owns
the [pointer validity and lifetime requirements](../../cuda-oxide-book/gpu-programming/kernels-and-device-functions.md#grid-constant-parameters)
for data accessed through the value.

The CUDA kernel marker also has an exact mapping:

```text
gpu_kernel = "true"        → cute.kernel
anything else              → translation error
```

## Tensor operations

The elementwise path keeps tensor layouts visible until CUTLASS lowers them:

```text
make tensor
    │
    ▼
divide it into tiles
    │
    ▼
pick this thread's tile
    │
    ├── full tile ──► cute.copy
    │
    └── edge tile ──► checked scalar load/store
```

The profile maps `cute.tensor_*` operations to CUTLASS's `cute` and
`cute_nvgpu` operations. First, the shared verifier checks tensor origins,
pipeline state, and operation ordering across the module. The verified CuTe
operations then go directly to MLIR translation.

Thread, block, and grid coordinates are direct NVVM mappings. For example:

```text
nvvm.read_ptx_sreg_tid_x    → nvvm.read.ptx.sreg.tid.x
nvvm.read_ptx_sreg_ntid_y   → nvvm.read.ptx.sreg.ntid.y
nvvm.read_ptx_sreg_nctaid_z → nvvm.read.ptx.sreg.nctaid.z
```

Only the reviewed coordinate reads are registered. Other NVVM operations fail
with a missing-mapping error until they get their own recipe.

## Mapping organization

The public registration functions and consumer profiles remain at the crate
root. Private `mir/` and `nvvm/` modules own their dialect mappings. The `cute/`
hierarchy groups tensor construction and GEMV, cooperative and TMA copy, MMA,
pipeline synchronization, epilogues, and scheduling. SM100 and SM120 recipes
live under the capability they implement; the independent SM100 attention
recipes retain their own contracts.

The full CuTe profile keeps registration sequencing explicit. The GEMM
foundation owns shared attributes and the MIR insert-field and extern-shared
adapters, including for SM100. The tensor profile owns the combined tensor-view
translator, which delegates elementwise views to their existing translator.
Shared registration is performed once and is not filtered by architecture.
