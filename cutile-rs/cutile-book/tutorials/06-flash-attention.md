# 6. Fused Multihead Attention

Attention computes a weighted combination of values across a sequence. In
transformers such as BERT and GPT, the input sequence produces query (Q),
key (K), and value (V) tensors:

```
Attention(Q, K, V) = softmax(Q @ K^T / √d) @ V
```

Where:
- **Q** (Query): "What am I looking for?"
- **K** (Key): "What do I contain?"
- **V** (Value): "What information do I have?"
- **d**: The embedding dimension of Q and K. This may differ from V.

The softmax produces **attention weights** — a probability distribution over positions in the sequence.

This fused multihead attention (FMHA) kernel processes Q, K, and V in tiles
using online softmax. The compiler selects the instructions for each tile
operation. The input precision and target GPU influence whether the two matrix
products use Tensor Cores. Elsewhere in the project,
FMHA is also called Flash Attention.

---

(the-memory-problem)=
## Attention score memory

The intermediate attention scores matrix is quadratic in the sequence length:

```text
Q shape: (batch, heads, seq_len, head_dim) = (1, 1, N, 64)
K shape: (batch, heads, seq_len, head_dim) = (1, 1, N, 64)

Q @ K^T → shape: (1, 1, N, N)
```

![Standard attention requires O(N²) memory for the attention scores matrix](../_static/images/flash-attention-memory.svg)

For N=65k, the scores matrix alone requires **4 billion elements**. Long sequences simply do not fit in GPU memory with naive attention.

---

(the-softmax-challenge)=
## Row-wise softmax

Softmax requires access to **all values in a row** to compute `reduce_max` and `reduce_sum`:

```rust
let max_x = reduce_max(x, axis);
let exp_x = exp(x - max_x);
let sum_exp = reduce_sum(exp_x, axis);
let result = exp_x / sum_exp;
```

In standard attention, each row has N elements, so the entire N×N matrix must be stored before computing softmax.

---

## Online Softmax

Softmax can be computed **incrementally** by processing one chunk at a time and maintaining running statistics.

![Online softmax processes chunks incrementally, updating running stats](../_static/images/flash-attention-online-softmax.svg)

When a new chunk introduces a larger maximum, previous results must be corrected:

```text
Before: We computed exp(x₁ - m₁) where m₁ was the old max.
After:  We need exp(x₁ - m₂) where m₂ is the new (larger) max.

Correction: exp(x₁ - m₂) = exp(x₁ - m₁) × exp(m₁ - m₂)
                            ^^^^^^^^^^^^   ^^^^^^^^^^^^^
                            what we had    correction factor (α)
```

The algorithm maintains three running values:
- `m`: Running maximum.
- `l`: Running sum of exponentials.
- `acc`: Running output accumulator.

When a new maximum appears, all previous results are rescaled by `exp(old_max - new_max)`.

---

## Memory Savings

![Flash Attention memory savings - comparing O(N²) vs O(N) memory usage](../_static/images/flash-attention-memory-savings.svg)

At any point the kernel stores:
- One Q tile: `BM × D` elements (e.g., 64 × 64 = 4,096).
- One K tile: `BN × D` elements (e.g., 32 × 64 = 2,048).
- One V tile: `BN × D` elements (e.g., 32 × 64 = 2,048).
- Running stats: `BM × 1` for max and sum (~64 each).
- Output accumulator: `BM × D` elements (4,096).

Total: ~12,000 elements per tile, regardless of sequence length.

---

## The Algorithm

```text
For each Q tile (row block of the output):
    Initialize: max = -∞, sum = 0, output = 0

    For each K,V tile (streaming through the sequence):
        1. Compute attention scores: scores = Q_tile @ K_tile^T
        2. Scale: scores = scores / √d
        3. Update running max: new_max = max(current_max, max(scores))
        4. Compute correction factor: α = exp(old_max - new_max)
        5. Rescale previous results: output *= α, sum *= α
        6. Compute new exponentials: P = exp(scores - new_max)
        7. Update sum: sum += sum(P)
        8. Accumulate: output += P @ V_tile
        9. Update max: current_max = new_max

    Normalize: output = output / sum
```

> **Implementation note:** The code below uses `exp2` instead of `exp` as a performance
> optimization — `exp2` is faster on GPU hardware. To compensate, the scale factor is
> divided by `ln(2)` so that `exp2(x / ln(2), ftz::Disabled) = exp(x)`. The correction factor `α` and
> softmax numerator `P` are both computed with `exp2` using this adjusted scale.

---

<a id="the-code"></a>
## FMHA kernel

The [shared FP32 kernel](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-kernels/cutile/attention_f32.rs)
loads one Q tile and streams through K and V. At the right edge, it masks
scores **before** taking the row maximum and sum. Zero-padding a key alone
would give the padded position a nonzero softmax weight.

The host views Q and output as `[batch * kv_heads, query_heads / kv_heads, seq_len * head_dim]`
and K/V as `[batch * kv_heads, seq_len, head_dim]`. The block coordinates then
select the KV head, the query within its group, and a block of query rows.
These views preserve the contiguous head-major storage.

For equal head counts, `fmha_query_grid` accepts Q and output as
`[seq_len, batch * heads, head_dim]`, with output partitions `[bm, 1, head_dim]`.
Adjacent blocks then read K/V for the same head. The two layouts share the
online-softmax computation. When the caller already has head-major storage,
a strided view with element strides `[head_dim, seq_len * head_dim, 1]`
expresses the query-first grid without a data copy.

```rust
use cutile_kernels::cutile::attention_f32::kernels::fmha;

let out = out.partition([1, 1, bm * head_dim]);
let generics = [bm, bn, head_dim, seq_len, bm * head_dim, usize::from(causal)]
    .map(|v| v.to_string())
    .to_vec();
let (out, _, _, _, _, _) = fmha(out, q, k, v, qk_scale, input_pos)
    .generics(generics)
    .sync_on(&stream)?;
```

## Key Takeaways

| Concept | Standard Attention | Fused Multihead Attention |
|---------|-------------------|---------------------------|
| Memory for scores | O(N²) — store full matrix | O(BM × BN) — one tile at a time |
| Softmax approach | Compute all, then normalize | Online: update as we go |
| When max changes | N/A (have all values) | Rescale previous results |
| K,V access pattern | Load all at once | Stream tile by tile |
| Low-level optimization | Manual (shared memory, warps, coalescing) | Handled by the compiler |

Rescaling adds computation, but avoids storing the full attention matrix.
This allows longer sequences to fit in GPU memory.

---

(full-production-example)=
## Reference implementation

The FP32 [kernel](https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/cutile-kernels/cutile/attention_f32.rs)
shares K/V across query heads and accepts a causal query offset. The host
example checks every output against a CPU reference on full and partial
tiles in both causal and noncausal mode. Run it from `cutile-rs/`.

```bash
cargo run --release -p cutile-examples --example flash_attention
```

For FP16 inference, see the head-major and sequence-major entries in
[cutile-kernels](https://github.com/NVIDIA/cuda-rust/tree/main/cutile-rs/cutile-kernels#choosing-a-starting-point).
Benchmark long sequences against a fused attention library at the required precision.

---

### Exercise 1: Trace the Memory

Calculate the memory usage for:
- Standard attention with N=1024.
- Fused multihead attention with N=1024, BM=64, BN=32.

How many times less memory does the fused kernel use?

### Exercise 2: Trace the causal mask

With `input_pos = 5`, which keys can the first query attend to? Compare the output with the same input at offsets 0 and 5 using the CPU reference in the example.

---

## See also

- [Tensors and Tiles](../guide/tensors-and-tiles.md) — `mma`, reductions, and broadcasting combined
- [Useful Mental Models](../guide/useful-mental-models.md) — why tiled access matters for bandwidth-bound kernels
- [Performance](../guide/performance.md) — Tensor Core utilization and tile-size selection
- [DSL API](../reference/dsl-api.md) — operator reference for the patterns used here
