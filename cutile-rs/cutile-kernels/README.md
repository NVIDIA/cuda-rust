# cutile-kernels

Reusable cuTile Rust kernels.

This crate contains Rust source kernels launched from the host. To find
`.tilelib` packages whose device functions can be called from inside a kernel,
see [Finding tile libraries](../cutile-book/guide/tile-libraries.md#finding-tile-libraries).

## Choose a kernel API

- [`cutile_kernels::cutile`](cutile/) contains kernels with safe launchers.
  Writes go through exclusive output tensors or partitions. For example,
  [dense GEMM](cutile/linalg.rs) and [FP32 attention](cutile/attention_f32.rs)
  also use `deny_in_kernel_checks` to reject specializations with remaining
  device bounds checks.
- [`cutile_kernels::tileir`](tileir/) contains low-level kernels and experimental
  schedules. Start here for [FP16 split-K GEMM](tileir/gemm_split_k.rs),
  [fused QKV](tileir/qkv.rs), or [NVFP4 MoE](tileir/nvfp4_moe.rs). A kernel
  that obtains a pointer from a shared tensor reference and writes through it
  belongs here. Check the entry's bounds, layout, aliasing and launch requirements.

A safe kernel can use individual [Tile IR instructions](../cutile-book/reference/dsl-api.md#raw-tile-ir-versioned-surface).
The previous workload modules and `experimental` imports still point to the same
implementations.

**Peak performance requires CUDA Toolkit (CTK) 13.5 and its Tile IR assembler.**
This is a performance recommendation, not a new minimum for all kernels.
NVFP4 MoE requires block-scaled MMA support: Tile IR 13.3 or newer and SM100+
(including SM120/121). Other kernels retain their existing target requirements.
Select the 13.5 `tileiras` binary, for example via `CUTILE_TILEIRAS_PATH`;
the kernels can use the existing supported bytecode formats.

## Choosing a starting point

| Operation | Source | What to check before reuse |
| --- | --- | --- |
| Dense and batched GEMM | [`linalg::kernels`](cutile/linalg.rs) | `gemm` accumulates into C and can specialize dimensions and MMA orientation. `batch_matmul` overwrites C and includes a partial last K panel. `gemm_persistent` demonstrates a mapped grid. Compare larger FP32 shapes with cuBLAS. |
| FP32 row reductions and vector operations | [`rowwise::kernels`](cutile/rowwise.rs), [`pointwise::vector_ops`](cutile/pointwise.rs) | Give one block one or more complete rows for weighted RMSNorm or softmax. Set the width to the next power of two and retain the real column count. For add and SAXPY, tune the output partition along the contiguous dimension. |
| FP32 grouped-query attention | [`attention_f32::kernels::fmha`](cutile/attention_f32.rs) | Use `fmha` for grouped heads. For equal Q and KV head counts, `fmha_query_grid` puts adjacent query tiles for one head next to each other in the launch grid. Exercise causal offsets and partial sequence tiles with `cargo run --release -p cutile-examples --example flash_attention`. For long sequences, compare against fused SDPA on the same dtype and shape. |
| Prefill and decode attention | [`attention`](tileir/attention.rs), [`tileir::attention_scheduled`](tileir/attention_scheduled.rs) | Causal masking, query groups, tensor layout, active KV length versus reserved capacity, and split/merge scratch |
| GEMM and short causal attention | [`gemm`](tileir/gemm.rs), [`gemm_variants`](tileir/gemm_variants.rs), [`attention_f16`](tileir/attention_f16.rs) | Input/output precision, row alignment, masked tails, and tile working set; see the variant table below |
| Matrix-vector and narrow GEMM with transposed weights | [FP16 GEMM with transposed weights](#fp16-gemm-with-transposed-weights) | Compare row dots, grouped MMA and split-K as the number of input rows changes |
| Expert computation | [`moe_f16`](tileir/moe_f16.rs), [`nvfp4_moe`](tileir/nvfp4_moe.rs), [`moe`](tileir/moe.rs) | FP16 versus block-scaled FP4, routing layout, quantization, and all stages needed for the final weighted output |
| Normalization and fused epilogues | [`norms`](tileir/norms.rs), [`tileir::norms_decode`](tileir/norms_decode.rs), [`fused_transformer`](tileir/fused_transformer.rs) | Single-token versus multi-row work, in-place/aliasing rules, and whether fusion eliminates an intermediate |
| Embeddings, RoPE and KV movement | [`embeddings`](cutile/embeddings.rs), [`positional`](cutile/positional.rs), [`kv_cache`](cutile/kv_cache.rs), [unchecked RoPE](tileir/positional.rs), [sequence KV updates](tileir/kv_cache.rs), [`kvbm`](tileir/kvbm.rs) | Physical strides, position source, and cache/block layout; convenience variants have different calling contracts |
| Pointwise operations and selection | [`pointwise`](cutile/pointwise.rs), [`argmax`](cutile/argmax.rs), [fused LM-head argmax](tileir/argmax.rs) | Vector versus matrix layout, output type, and any required reduction launch |
| Fused QKV projection | [`qkv`](tileir/qkv.rs) | Head layout, quantization scales, slot bounds and schedule compatibility; use the host guide below |

The B200 QKV and NVFP4 MoE launch profiles are in the
[example run guide](../cutile-examples/README.md#b200-reference-profiles).
Those runners import the device implementations listed above.

For FP16 causal attention, `flash_attn_causal_seq_f16` takes sequence-major queries
and output `[sequence, heads, D]`. `flash_attn_causal_f16` takes head-major
queries and output `[heads, sequence, D]`. Both use head-major KV and share the
online softmax and value accumulation.

Start with an entry that matches the operation and buffer contract, then tune
its configuration. Compare it with the appropriate library baseline on the target workload.
The validation commands below exercise correctness.

For long FP32 attention, include rectangular tiles in the search. For example,
at sequence length 1024 and head dimension 64, compare 32 query rows and 16
keys per tile with 16 query rows and 32 keys. Try occupancies 1 and 2.
With `use cutile::tile_kernel::{CompileOptions, TileKernel};`,
apply `.compile_options(CompileOptions::default().occupancy(1))` to the launch
and measure it at the same tile shape before changing other knobs.

## FP16 GEMM with transposed weights

These raw entry points compute row-major `C[M,N] = A[M,K] @ B[N,K].T`
with FP16 inputs/output and FP32 accumulation.

```rust
use cutile_kernels::tileir::gemm_narrow_nt::kernels::{batched, resident, row_dots, stagger};
use cutile_kernels::tileir::gemm_split_k::kernels::{finish, gemm_nt};
```

| Entry | What to tune |
| --- | --- |
| `row_dots` | Give each block one or a few outputs for tiny M. It forms products in FP32, sums groups of 32 and then sums those groups. |
| `gemm_nt`, one partition | Sweep the K-panel width for a full-K tiled MMA. Multiple accumulator groups can be reduced inside the same block. |
| `batched` | Each block accumulates several K groups. Keep the extents static and pass the stride between K groups **in elements** at launch for both A and B. Try both MMA orientations. |
| `gemm_nt` + `finish` | Split K across blocks to expose more parallelism. Allocate `parts * M * N` FP32 elements and launch the reduction on the producer's stream. Time both launches. |
| `resident`, `stagger` | Reuse a weight panel across an unrolled K sweep (`resident` specializes N=128, K=2048), or use a full-width output tile and rotate its first K panel. Vary block order and cluster size. |

The [varying-M example and run command](../cutile-examples/README.md#narrow-and-split-k-gemm)
show the layouts, launch grids, validation and measured choice for each M.
The [narrow](tileir/gemm_narrow_nt.rs) and [split-K](tileir/gemm_split_k.rs)
entries document the buffer, stride and divisibility requirements for raw launches.

## Grout kernels

The corpus includes the kernels from
[Grout `23ae5a3`](https://github.com/elibol/grout/blob/23ae5a3e78dc39e242918824839ba8a35e4adce9/src/kernels.rs),
organized into separate modules. The current cuTile API adaptations are retained,
including guarded blocks in place of early returns in the LPT attention kernels.
The refresh adds vector operations, single-token embedding/RoPE/cache updates,
head-major attention, mixed-precision GEMM, split-K prefill and merge, and persistent
RMSNorm. The GEMM and persistent RMSNorm variants are experimental;
their presence does not imply they are Grout's default dispatch choices.

Kernel implementations belong here; runnable host-side examples in
[`cutile-examples`](../cutile-examples/README.md) import them instead of keeping
separate kernel copies.

`tileir::attention_scheduled::fmha_prefill_gqa_lpt_split` and `prefill_splitk_reduce_merge`
form a two-launch causal attention pipeline. Use matching specialization and
scheduling parameters. With `M_EFF = BM * GROUP` and
`NS_M = NUM_KV_SPLITS * M_EFF`, allocate partial attention as
`[num_q_blocks * num_head_groups, NS_M, D]` (f16) and partial log-sum-exp as
`[num_q_blocks * num_head_groups, NS_M]` (f32). The output is
`[q_len, num_head_groups * GROUP, D]`. See the entry-point safety contracts for
alignment, grid, and dimension requirements.

The raw-pointer `fmha_prefill_gqa_lpt` and `fmha_prefill_gqa_lpt_split` entries
retain their contiguous K/V contract: physical head stride `kv_len * D`.
For caches with reserved capacity, use `fmha_prefill_gqa_lpt_strided` or
`fmha_prefill_gqa_lpt_split_strided`. Immediately after `kv_len`, these take
`k_head_stride` and `v_head_stride`, independently, **in elements**. For example,
K/V storage `[kv_heads, capacity, D]` has head stride `capacity * D`, while
`kv_len` remains the active length. Token rows must still be contiguous with
stride `D`; this interface does not support arbitrary layouts. Split scratch
and the merge call are unchanged. The tensor-view attention entries are another
option when the existing view already carries the required strides.

## GEMM, causal attention and FP16 MoE variants

| Module | Choices and output |
| --- | --- |
| `tileir::gemm` | FP16 operands and output, FP32 accumulation; K must be divisible by the K tile size |
| `tileir::gemm_variants` | FP16 inputs, FP32 output; TMA/non-TMA access, transposed MMA, masked gathers for contiguous matrices with unaligned row strides |
| `tileir::attention_f16` | FP16 causal attention with FP32 output; single-tile, narrow-tail and streaming paths |
| `tileir::moe_f16` | Routed FP16 ReLU-squared MoE; direct gathers or packed input, FP32 weighted atomic combine |

These are experimental building blocks, not an automatic dispatch policy. Tile
sizes, layout constraints and scratch requirements are documented beside the
entries. Raw-pointer and gather entry points have explicit unsafe contracts.
The FP16 MoE path is separate from the block-scaled NVFP4 pipeline below.
It requires Tile IR 13.4 or newer for explicit inbounds TMA loads; its host
example and GPU regression skip only the MoE variants on older assemblers.

Choose a variant for its operation and layout. The FP32-output GEMMs are not
drop-in replacements for the FP16-output GEMM. Single-tile and narrow-tail
attention target short sequences; streaming attention bounds the working set
for longer sequences. Direct-gather MoE avoids input materialization, while
packed input adds a stage that can pay off through reuse. Measure the complete
pipeline, including scratch initialization and output combination. Example
configurations are starting points, not a restricted set of tuning choices.

From `cutile-rs/`, run the [host example](examples/kernel_variants.rs):

```sh
cargo run --release -p cutile-kernels --example kernel_variants -- all
# Or select gemm, attention or moe instead of all.
```

The example compares synthetic inputs against CPU references and exercises tail
tiles, empty experts, skewed routing and packed/unpacked execution. It does not
report benchmark rankings. Its host code is shared with the GPU regression
suite, while kernel implementations stay in this crate's [`tileir/`](tileir/).
Use stock CUDA 13.5 tooling for evaluation; available schedules depend on the
GPU. See the book's [performance guide](../cutile-book/guide/performance.md) for
choosing and measuring configurations.

```sh
cargo test -p cutile-kernels --test variants_gpu -- --ignored --test-threads=1
CUTILE_JIT_SANITIZE=memcheck compute-sanitizer --tool memcheck --error-exitcode 1 \
  target/release/examples/kernel_variants all
```

The sanitizer command requires the example binary built above and matching
CUDA Toolkit tools. Sanitized execution is for correctness, not timing.

## NVFP4 MoE

`tileir::nvfp4_moe` exposes six kernels by Emmet Zhang et al.:

| Entry | Role |
| --- | --- |
| `routing_group_pairwise_kernel` | Group up to 16 token/expert routes |
| `routing_group_histogram_kernel` | Group larger batches using expert counts and offsets |
| `nvfp4_quantize_kernel` | Quantize f16 activations to packed FP4 with FP8 block scales |
| `grouped_fc1_kernel` | Grouped FC1, ReLU-squared, and requantization |
| `grouped_fc2_kernel` | Grouped FC2 with BF16 output |
| `finalize_kernel` | Combine routed expert outputs with routing weights |

These are low-level, unchecked entry points. The
[`nvfp4_moe` example](../cutile-examples/examples/nvfp4_moe.rs) demonstrates the
buffer layouts, generic arguments, launch order, numerical checks, and CUDA graph
capture using this library. From `cutile-rs/`, run:

```sh
cargo run --release -p cutile-examples --example nvfp4_moe
```

The example is a synthetic correctness and timing fixture; its timings are not
a comparison against a production MoE library. See the
[validation instructions](../cutile-examples/README.md#validation) and
[known SM120 limitation](../cutile-examples/README.md#known-sm120-limitation)
before using its results. Opt-in B200 launch profiles and the large synthetic fixture
are documented in the [host example guide](../cutile-examples/README.md#b200-reference-profiles).

## Fused QKV

`tileir::qkv::fused_qkv` fuses FP16 QKV projection, FP32 per-head Q/K RMSNorm,
FP8 conversion, Q storage, and paged K/V scatter. V is not normalized. The
[runnable example and benchmark guide](../cutile-examples/fused_qkv.md) documents
the unsafe buffer/slot contract, full-output correctness fixture, and opt-in
CUDA graph timing sweep. Its opt-in `--profile b200` schedules are intended for
evaluation with CUDA 13.5 tooling; compiler support for individual schedules can
vary. Defaults retain the original schedule. Overlap is not guaranteed.
The adapted TileGym traversal retains its MIT license in the kernel source.

## Validation

From `cutile-rs/`, `cargo test -p cutile-kernels --test smoke` lowers the kernel
entry points to Tile IR and serializes bytecode. It does not launch GPU kernels.
NVFP4 compilation is checked for both SM100 and SM120 with explicit Tile IR
13.3 and 13.4 bytecode versions, independent of the selected assembler.
QKV compilation covers SM90/100/120 and the minimum supported formats as well
as SM100 with 13.5 bytecode. Its default example checks direct and graph launches.

`cargo test -p cutile-kernels --test gpu -- --ignored --test-threads=1` compares
ordinary/split-K prefill and persistent RMSNorm against CPU references on a CUDA
GPU. It covers all four prefill schedules, tail rows, cached prefixes, independent
K/V reserved capacities, empty splits, and multiple grid strides. Both suites
are included in the corresponding
`scripts/run_cpu_tests.sh` / `scripts/run_gpu_tests.sh` runners. The NVFP4 example
validates the complete MoE pipeline on supported devices.
