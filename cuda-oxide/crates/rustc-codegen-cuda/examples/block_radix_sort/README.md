# Block radix sort in CUDA Oxide

The example library exposes `sort_keys::<T, N, ITEMS>(&mut keys, scratch)`. Each of the `N` threads holds an array of `ITEMS` consecutive keys. The `RadixKey` trait maps a key to an order-preserving 32-bit representation and back. The example implements it for `i32` and `u32`. Each block sorts independently.

The example binary imports the library and checks block sizes of 128 and 256 with one, two or four keys per thread. Tail lanes contribute the maximum key. A second kernel uses `rank_digit::<128, 4>` directly to permute original indices by a single digit. Its CPU reference checks that equal digits preserve input order.

From the `cuda-oxide/` workspace:

```sh
cargo oxide run block_radix_sort
```

The example ports the four-bit least-significant-digit passes and packed-counter ranking used by CUB’s `BlockRadixSort<T, N, ITEMS>`. Signed keys flip their sign bit and unsigned keys use their bits directly. On each pass, the block scans paired 16-bit digit counters, then scatters keys by their stable ranks. The const-generic `if ITEMS == 1` lets the single-item specialization skip loading a previous count. Keeping the exchange separate from the counters allows their reuse with fewer barriers. Call `sort_bytes(N, ITEMS)` for the shared-memory launch size. All lanes must participate, `N` must be a multiple of 32 up to 1024, and `N * ITEMS` must fit in a 16-bit counter.

## Compare with CUB

Build the optional C++ reference once for your GPU. The Rust example runs independently of that reference.

```sh
arch=sm_120  # set to the compute capability of your GPU
nvcc -O3 -arch="$arch" --cubin crates/rustc-codegen-cuda/examples/block_radix_sort/cub_reference.cu -o /tmp/block-sort-cub.cubin
cargo oxide run block_radix_sort --arch "$arch" -- /tmp/block-sort-cub.cubin
```

Both kernels read the same input keys and write separate outputs, checked against a CPU sort of each chunk. The benchmark warms each kernel, alternates their order on the same stream, and prints median microseconds per launch with the interquartile range. Each of 21 samples covers 32 launches timed with CUDA events. Buffer allocation, compilation, and transfers are outside the timing.
