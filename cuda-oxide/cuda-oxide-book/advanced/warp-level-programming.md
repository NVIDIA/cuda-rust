# Warp-Level Programming

All 32 threads (**lanes `0..31`**) in a hardware warp execute in lockstep and can exchange register values directly in ~1 cycle using **`cuda_device::warp`**, with zero shared-memory traffic and zero `sync_threads()` barriers.

---

## 1. Lane and Warp Identity

```rust
use cuda_device::warp;

let lane = warp::lane_id(); // 0..31 (%laneid hardware register)
let wid  = warp::warp_id(); // threadIdx.x / 32 (for 1D blocks; use thread_rank() / 32 in 2D/3D)
```

---

## 2. Warp Shuffles (`shuffle_*`)

Shuffles read a register straight from another lane in the same warp (available for `u32`, `_f32`, `_f64`, and `_u64`, plus explicit-mask `*_sync` forms):

| Function                      | Source Lane       | Typical Use                     |
|:------------------------------|:------------------|:--------------------------------|
| `warp::shuffle(val, src)`     | `src`             | Broadcast one lane (e.g. `0`)   |
| `warp::shuffle_xor(val, mask)`| `lane_id ^ mask`  | Butterfly all-reduce            |
| `warp::shuffle_down(val, d)`  | `lane_id + d`     | Reduction into lane `0`         |
| `warp::shuffle_up(val, d)`    | `lane_id - d`     | Inclusive prefix sum (scan)     |

### Butterfly reduction (`5` steps, no shared memory)

```{figure} images/warp-shuffle-reduction.svg
:align: center
:width: 100%

Five-step `shuffle_xor` butterfly reduction: after masks `16, 8, 4, 2, 1`, every lane holds the sum of all 32 inputs.
```

```rust
use cuda_device::warp;

fn warp_sum(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 16);
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 1);
    v
}
```

(`cuda_device::warp::reduce_sum_f32(v)` provides this ready-made, alongside `_max_`, `_min_`, `_f64`, and `_partial(v, n)` for tail warps.)

### Inclusive prefix scan (`shuffle_up`)

```rust
fn warp_inclusive_scan(mut val: f32) -> f32 {
    let mut offset = 1u32;
    while offset < 32 {
        let partner = warp::shuffle_up_f32(val, offset);
        if warp::lane_id() >= offset {
            val += partner;
        }
        offset *= 2;
    }
    val
}
```

---

## 3. Single-Instruction Hardware Reductions (`redux.sync`)

On Ampere+ (`sm_80+`), integer warp reductions collapse all 5 shuffle+ALU steps into **one** hardware `redux.sync` instruction (**4.74x faster** on an A10G microbenchmark: `33.6 us` vs `159.4 us`):

| Function                                      | Operation (requires full converged 32-lane warp) |
|:----------------------------------------------|:-------------------------------------------------|
| `warp::redux_sync_add(u32::MAX, v)`           | Wrapping `u32` sum across all 32 lanes           |
| `warp::redux_sync_min_{u32,i32}(m, v)`        | Signed or unsigned integer minimum               |
| `warp::redux_sync_max_{u32,i32}(m, v)`        | Signed or unsigned integer maximum               |
| `warp::redux_sync_{and,or,xor}(m, v)`         | Bitwise AND / OR / XOR                           |

(`cooperative_groups::warp_reduce` selects `redux.sync` automatically on `sm_80+` integer tiles.)

### Blackwell `f32` `redux.sync` (`sm_100a` / `sm_103a`)

Datacenter Blackwell (`sm_100a`, `sm_100f`, `sm_103a`, `sm_103f`; not available on `sm_120a`) adds `f32` min/max `redux.sync` with independent `.abs` and `.NaN` modifiers:

| Function                                                | Behavior on `NaN` Inputs         |
|:--------------------------------------------------------|:---------------------------------|
| `warp::redux_sync_{min,max}_f32(mask, v)`               | Ignores `NaN` lanes              |
| `warp::redux_sync_{min,max}_abs_f32(mask, v)`           | Min/max of `\|v\|`, ignores `NaN`|
| `warp::redux_sync_{min,max}_nan_f32(mask, v)`           | Propagates `NaN` if any lane is `NaN` |
| `warp::redux_sync_{min,max}_abs_nan_f32(mask, v)`       | Min/max of `\|v\|`, propagates `NaN` |

---

## 4. Warp Votes and Stream Compaction (`ballot`)

| Function             | Returns                                                   |
|:---------------------|:----------------------------------------------------------|
| `warp::all(pred)`    | `true` if every active lane has `pred == true`            |
| `warp::any(pred)`    | `true` if any active lane has `pred == true`              |
| `warp::ballot(pred)` | `u32` bitmask where bit `i` equals lane `i`'s `pred`      |
| `warp::popc(pred)`   | Count of active lanes with `pred == true`                 |

Combining `ballot` with a low-bit mask computes per-lane compaction offsets in two instructions:

```rust
let keep = val > 0.0;
let mask = warp::ballot(keep);
let lane = warp::lane_id();
let local_slot = (mask & ((1u32 << lane) - 1)).count_ones(); // number of kept lanes below `lane`
let warp_total = mask.count_ones();
```

---

## Warp Shuffles vs. Shared Memory

| Operation                     | Use `warp::*`              | Use `SharedArray`                |
|:------------------------------|:---------------------------|:---------------------------------|
| Reduce / scan `<= 32` values  | Yes (~5 cycles, 0 barriers)| No                               |
| Reduce 256 values (8 warps)   | Warp reduce -> 8-slot `SharedArray` -> 1 barrier -> final warp | Hybrid wins |
| Cross-warp or random indexing | Not possible               | Yes                              |
