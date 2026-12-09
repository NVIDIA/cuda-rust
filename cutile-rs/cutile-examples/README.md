# cuTile Rust Examples

This crate contains runnable examples for the user-facing API and kernel DSL.

## Running examples

Run these commands from the `cutile-rs/` workspace, not the monorepo root.
For inference kernels, start in [`cutile-kernels`](../cutile-kernels/README.md).
The [fused QKV](../cutile-kernels/tileir/qkv.rs) and
[NVFP4 MoE](../cutile-kernels/tileir/nvfp4_moe.rs) runners import the
device code from there, as does the varying-M GEMM example below.

Most runners use an explicit stream. For async host execution, run
`cargo run -p cutile-examples --example async_add`: it chains two launches and
awaits the result. The [GEMM](examples/gemm.rs) and [MLP](examples/mlp.rs)
runners show synchronous launches of reusable kernels.

- Start with `cargo run -p cutile-examples --example hello_world` to verify the toolchain.
- Run `cargo run -p cutile-examples --example saxpy` for a small kernel launch example.
- Run `cargo run -p cutile-examples --example nvfp4` or select `--example mxfp8` to learn how to load operands and their block scales for one linear operation. Both check their outputs on supported targets.
- On B200 or DGX Spark with CUDA 13.5, run `cargo run --release -p cutile-examples --example nvfp4_moe -- --profile ctk13.5`. It checks the full MoE pipeline, from quantization and routing through the weighted output, and reports warm CUDA graph latency per batch size.
- Run `cargo run --release -p cutile-examples --example fused_qkv` to check fused QKV projection, Q/K RMSNorm, FP8 conversion and paged KV stores. On B200 or DGX Spark with CUDA 13.5, add `-- --bench --profile ctk13.5` to measure the schedule for each token count. See the [QKV guide](fused_qkv.md) for layouts and tuning options.
- Run `cargo run -p cutile-examples --example pdl` for a CUDA 13.4 programmatic dependent launch example: a producer/consumer kernel pair with output checking and a stream-order vs PDL timing comparison (sm_90 or newer).
- Use the [narrow and split-K GEMM example](#narrow-and-split-k-gemm) to choose an implementation as the number of input rows changes.
- Run the [block radix sort example](#block-radix-sort) to call CUB inside a cuTile Rust kernel.
- Run `cargo run --release -p cutile-examples --example autotune --features experimental-tune` for RMSNorm tuning with CPU compilation overlapped with GPU evaluation. It checks correctness and prepared-binary reuse; `-- --workers 4` increases preparation concurrency and `-- --serial` disables overlap for comparison. See the [autotuning guide](../cutile-book/guide/autotuning.md) for deadlines and finalist-confirmation requirements.

## Narrow and split-K GEMM

From `cutile-rs/`, run the example on your target GPU with Tile IR 13.4 or newer.

```sh
cargo run --release -p cutile-examples --example gemm_split_k -- 1 17 289 952 8828
```

The arguments are the row counts M for contiguous FP16 `A[M,2048] @ B[128,2048].T`.
The first table holds the 32×16×128 MMA tile, grid order and load hints fixed and
shows 1, 2, 4 and 8 K partitions. With one partition, the producer writes C.
With multiple partitions, each timed GEMM includes the FP32 partials and the launch
that sums them and writes FP16.

The second table screens [candidate schedules](examples/gemm_split_k/schedule.rs)
for row dots, full-K MMA, in-block grouped MMA, cross-block split-K, resident
weights and full-width tiles. It remeasures each family's finalist and all four
controls in alternating order on the same stream and buffers. Times are warm CUDA
graph device times per complete GEMM. The winner and its interquartile range
are specific to your GPU and inputs. A dash marks a family outside the sweep
for that shape. The default tries row dots through M=128. Add `--all-dots` to
try them at larger M wherever the launch grid is valid. Edit the candidate list
to explore other tile sizes, K groups, grid orders, cluster sizes and load hints.

Add `--check-only` after `--` to run eager and graph correctness checks without
timing. Every candidate is checked against an FP32 reference rounded to FP16,
including every output of the last partial tile and an output guard row. See the
[kernel contracts and imports](../cutile-kernels/README.md#fp16-gemm-with-transposed-weights).
`scripts/run_examples.sh` uses correctness mode for split-K GEMM and NVFP4 MoE.
Run the examples directly to collect timings.

## Block radix sort

Run this command from `cutile-rs/` with CUDA Toolkit 13.5, including `nvcc` and the CUB headers.
Install the matching [`cuda-tile-translate`](../cuda-tile-rs/README.md#install-cuda-tile-translate)
on `PATH` or set `CUTILE_TILE_TRANSLATE` to its executable.

```sh
cargo run -p cutile-examples --example block_radix_sort -- 128 256
```

The [Rust caller](examples/block_radix_sort.rs) builds the
[example tile library](examples/block_radix_sort/) for the selected GPU.
Each argument selects the number of signed 32-bit keys per block for one
launch. Supported sizes are 32, 64, 128, 256, 512, and 1024. The default
runs 128 and 256. The host pads the last tile with `i32::MAX` and checks
each tile against a CPU sort, including the partial final tile.
For a single ordering across the entire buffer, CUB provides the separate
`DeviceRadixSort` API. The example builds a custom provider as a demonstration
of the [CUDA 13.5 SIMT interoperability preview](https://docs.nvidia.com/cuda/tile-ir/latest/sections/prog_model.html#simt-interoperability).

## Toolkit and GPU requirements

Every example checks the selected `tileiras` and device before allocating
buffers or launching kernels. An unmet requirement prints `SKIP <example>:`
with the required and selected capabilities, then exits successfully.
Tool discovery, compilation, execution and validation errors still fail.

| Examples | Minimum requirements |
| --- | --- |
| All except those listed below | Tile IR 13.2 and a supported SM80+ target |
| `nvfp4`, `nvfp4_moe`, `mxfp8` | Tile IR 13.3 and SM100+ (including SM120/121) |
| `fused_qkv` | FP8-capable SM90+; SM90 requires Tile IR 13.3, while SM100/120 support 13.2 |
| `gemm_split_k` | Tile IR 13.4+ for explicit in-bounds tile loads and stores |
| `pdl` | Tile IR 13.4 and SM90+; the driver must support the extended launch API |
| `block_radix_sort` | Tile IR 13.5, matching `nvcc` with CUB headers, and `cuda-tile-translate` with 13.5 SIMT preview support |

The compiler's target rules also apply: SM90 requires Tile IR 13.3 and SM107
requires 13.4. These checks live in `src/requirements.rs`; they are not Cargo
features and do not change which APIs are compiled.

## NVFP4 MoE

`nvfp4_moe` measures the full pipeline's CUDA graph replay latency for batch
sizes 1, 2, 4, 8, 16, 32, 64, 128, and 256. Each batch uses 20 samples of
1,000 replays, with 50 warmups per sample. Compilation, allocation, transfers,
and output validation are outside the timed region. The original default
fixture remains H=I=1024, eight allocated experts, four active experts, top-k=4.
Direct launches and graph replay are checked against a deterministic reference.
The example imports [shared kernels](../cutile-kernels/tileir/nvfp4_moe.rs).

### B200 reference profiles

The opt-in B200 profiles provide SM100 schedules for evaluation with CUDA 13.5
tooling. Compiler support for individual schedules can vary; selecting this
profile does not guarantee that every schedule is supported by every assembler
build. The minimum execution requirements above remain unchanged for default
profiles.

Select matching public toolkit tools and libraries explicitly, and remove
inherited overrides from other toolkit installations:

```sh
export CUDA_TOOLKIT_PATH=/absolute/path/to/public/cuda-13.5
export CUDA_HOME="$CUDA_TOOLKIT_PATH"
export CUDA_PATH="$CUDA_TOOLKIT_PATH"
export CUDA_ROOT="$CUDA_TOOLKIT_PATH"
export CUDACXX="$CUDA_TOOLKIT_PATH/bin/nvcc"
export CUTILE_TILEIRAS_PATH="$CUDA_TOOLKIT_PATH/bin/tileiras"
export CUTILE_BYTECODE_VERSION=13.5
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_TOOLKIT_PATH/nvvm/lib64:$CUDA_TOOLKIT_PATH/lib64:$CUDA_TOOLKIT_PATH/lib"
export LIBRARY_PATH="$CUDA_TOOLKIT_PATH/lib64:$CUDA_TOOLKIT_PATH/lib"
unset LD_PRELOAD
export LIBCLANG_PATH=/absolute/path/to/libclang/directory

nvcc --version
"$CUTILE_TILEIRAS_PATH" --version
"$CUTILE_TILEIRAS_PATH" --list-versions
sha256sum "$CUTILE_TILEIRAS_PATH"
```

Preserve the repository's Rust toolchain pin.
Record actual backend-library loading during compilation (for example with
`LD_DEBUG=libs`), not just the version-command output.

From `cutile-rs/`:

```sh
cargo run --release --locked -p cutile-examples --example fused_qkv -- --bench --profile b200
cargo run --release --locked -p cutile-examples --example fused_qkv -- --bench --profile b200 --nontrivial
cargo run --release --locked -p cutile-examples --example nvfp4_moe -- --profile b200
cargo run --release --locked -p cutile-examples --example nvfp4_moe -- --profile b200 --shape large
```

`--profile b200` is explicit and requires SM100. Omitting it preserves the
original schedules; it is never selected based on a compiler filename.
MoE uses bounded persistent FC1/FC2 grids and per-batch tiles, occupancy,
latency and finalization settings. It still processes every device-computed
expert group; launch bounds do not assume four active experts.

To evaluate the schedules selected for the stock CUDA 13.5 toolkit on B200
or DGX Spark, pass `--profile ctk13.5` to either runner. For example:

```sh
cargo run --release -p cutile-examples --example nvfp4_moe -- --profile ctk13.5 --batch 16
```

For MoE, this selects 64 routed tokens per tile on B200. The large expert
fixture uses 128 tokens and two CTAs per cluster at batches 64, 128 and 256.
DGX Spark uses 16 tokens per tile.
On DGX Spark, batches of 32 or more use a bounded FC1/FC2 grid and a higher
weight-load latency hint.
For [fused QKV](fused_qkv.md), the tile and grid also depend on the token count.

`--shape large` selects H=6144, I=1536 and 192 allocated experts without a source
edit. Both shapes retain the same synthetic generator, top-k=4 and four active
experts. Label the shapes separately when reporting results. MoE prints every
selected schedule and all 20 `sample_csv,batch,sample,latency_us` records.
Timing still covers routing, quantization, FC1/ReLU-squared/requantization, FC2,
and weighted finalization.

For focused correctness/sanitizer runs, use `--batch 16 --check-only`, with
either shape or profile. This validates direct launches and graph replay
without timing. It does not suppress checks or change tolerances.

### Validation

An assembler may reject individual B200 schedules, including TN=32. Record the
selected schedule and compiler diagnostics when comparing compilers; silently
substituting another profile changes the comparison. `--profile default` retains
the original launch settings.

Run correctness and sanitizer checks separately from timing:

```sh
cargo build --release --locked -p cutile-examples --example fused_qkv --example nvfp4_moe
CUTILE_JIT_SANITIZE=memcheck "$CUDA_TOOLKIT_PATH/bin/compute-sanitizer" \
  --tool memcheck --error-exitcode 99 target/release/examples/fused_qkv
CUTILE_JIT_SANITIZE=memcheck "$CUDA_TOOLKIT_PATH/bin/compute-sanitizer" \
  --tool memcheck --error-exitcode 99 target/release/examples/nvfp4_moe \
  --shape large --batch 16 --check-only
```

QKV keeps its original unpadded M=67 tail/scatter fixture. Its masked slot load
also uses in-bounds addresses for inactive rows. Keep output checks enabled for
both direct launches and graph replay.

### Known SM120 limitation

Separately, on RTX 5090 (`sm_120`, driver 610.43.02), public `tileiras` 13.5.37
fails the original MoE direct-launch check at batch 16: normalized maximum error
0.5, maximum absolute error 1.578125. This reproduces with 13.4 and 13.5 bytecode.
Its cause remains unknown. This native numerical failure did not reproduce
in the B200 evaluations.
Retain all output checks.

## Testing older assemblers

To check compatibility, select the actual older assembler:

```sh
CUTILE_TILEIRAS_PATH=/usr/local/cuda-13.2/bin/tileiras scripts/run_examples.sh
CUTILE_TILEIRAS_PATH=/usr/local/cuda-13.3/bin/tileiras scripts/run_examples.sh
```

Run those commands from `cutile-rs/`. The runner counts passes,
skips and failures separately and shows error output for failures. It enables
`experimental-tune` by default so all examples can be built.
On aarch64, the CPU-reference dependency may also need
`RUSTFLAGS="-C target-cpu=native"`; see the comments in `Cargo.toml`.

An example that only uses baseline features must keep running on 13.2/13.3.
Do not raise its requirements to hide a compatibility regression.

## Reusable GEMM, attention and FP16 MoE variants

The [cutile-kernels example](../cutile-kernels/README.md#gemm-causal-attention-and-fp16-moe-variants)
provides correctness-checked host launches for GEMM memory variants, causal
attention specializations and routed FP16 MoE. Their implementations live in
`cutile-kernels`; no duplicate device kernels are maintained here.
