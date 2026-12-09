# Block radix sort in CUDA Oxide

Each block sorts 128 or 256 signed 32-bit keys in ascending order, one key per thread. Blocks are independent. The native Rust device function `kernels::sort_key::<N>(key)` returns the key at the caller's sorted lane position. All lanes participate, including lanes beyond the end of a partial block, which contribute `i32::MAX`.

From the `cuda-oxide/` workspace:

```sh
cargo oxide run block_radix_sort
```

The example ports the four-bit least-significant-digit passes and packed-counter ranking used by CUB's default `BlockRadixSort<int, N, 1>`. Flipping the sign bit gives unsigned radix order. On each pass, the block scans paired 16-bit digit counters, then scatters keys by their stable ranks. With one key per thread the initial count can be written directly. Keeping the exchange separate from the counters allows their reuse with fewer barriers. The launch reserves `(10 * N + N / 32) * 4` shared bytes per block.

## Compare with CUB

Build the optional C++ reference once for your GPU. The Rust example runs independently of that reference.

```sh
arch=sm_120  # set to the compute capability of your GPU
nvcc -O3 -arch="$arch" --cubin crates/rustc-codegen-cuda/examples/block_radix_sort/cub_reference.cu -o /tmp/block-sort-cub.cubin
cargo oxide run block_radix_sort --arch "$arch" -- /tmp/block-sort-cub.cubin
```

Both kernels read the same signed keys and write separate outputs, checked against a CPU sort of each chunk. The benchmark warms each kernel, alternates their order on the same stream, and prints median microseconds per launch with the interquartile range. Each of 21 samples covers 32 launches timed with CUDA events. Buffer allocation, compilation, and transfers are outside the timing.
