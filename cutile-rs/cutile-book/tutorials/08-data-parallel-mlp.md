# 8. Data Parallel MLP

The [MLP example](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-examples/examples/mlp.rs)
computes `ReLU((X @ W0) @ w1)` in FP32 and checks every output against a CPU
reference. The [kernel](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-kernels/cutile/linalg.rs)
assigns independent rows of X to blocks. For the 16-wide hidden layer each
block can hold its input rows and both sets of weights, keeping the intermediate
activations on chip.

Run it from `cutile-rs/` with `cargo run -p cutile-examples --release --example mlp`.
The example runs on one stream. To distribute this computation across GPUs,
give each GPU its own weights and a different batch of input rows, then launch
the same kernel for each batch. The independent batches need no inter-GPU
reduction. Wait for all batches before collecting their outputs.

- [Async host execution](07-intro-to-async.md)
- [Device operations](../guide/device-operations.md)
- [Host scheduling policies](../reference/host-api.md)
