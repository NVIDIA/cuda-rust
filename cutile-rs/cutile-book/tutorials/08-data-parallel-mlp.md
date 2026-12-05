# 8. Data Parallel MLP

The [async MLP example](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-examples/examples/async_mlp.rs) schedules a forward pass for each input batch and waits for all the results. It uses multiple scheduling policies on device 0 so you can run it on one GPU. With multiple GPUs, supply a different device ID to `global_policy` for each GPU and copy the weights onto that device.

The [device kernel](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-kernels/cutile/linalg.rs) computes `ReLU((X @ W0) @ w1)` in FP32. For the example’s 16-wide hidden layer, each block holds its batch tile and both sets of weights. The intermediate activations stay on chip.

```rust
use cutile_kernels::cutile::linalg::kernels::small_mlp;

let out = api::zeros::<f32>(&[dim]).partition([rows_per_block]);
let (out, _, _, _) = small_mlp(out, data, w0, w1)
    .generics(vec![rows_per_block.to_string(), dim.to_string()])
    .unzip();
futures.push(tokio::spawn(out.schedule(&devices[i])?));
```

The host schedules all the forward passes before awaiting their results. Changing the policy selects where a pass runs. Changing `rows_per_block` changes how much work each GPU block owns. For wider layers, measure a tiled GEMM and a separate output stage as well.

Run from `cutile-rs/` with `cargo run -p cutile-examples --release --example async_mlp`.

- [Device operations](../guide/device-operations.md)
- [Host scheduling policies](../reference/host-api.md)
