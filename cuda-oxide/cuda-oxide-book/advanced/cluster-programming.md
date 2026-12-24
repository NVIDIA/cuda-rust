# Cluster Programming

Introduced on Hopper (`sm_90+`), a **Thread Block Cluster** is a group of up to 8 (or 16, architecture-dependent) thread blocks guaranteed to be co-scheduled simultaneously onto SMs within the same Graphics Processing Cluster (GPC). All blocks in a cluster share a unified **Distributed Shared Memory (DSMEM)** window, letting threads read and write a neighbor block's shared memory directly at on-chip SRAM latency without touching global HBM.

```{figure} images/cluster-dsmem-topology.svg
:align: center
:width: 100%

A 4-block cluster: each block owns local shared memory, and hardware maps all four into one DSMEM window accessible across blocks after `cluster_sync()`.
```

---

## 1. Declaring and Querying a Cluster

Annotate the kernel with `#[cluster_launch(x, y, z)]` (which emits `.reqnctapercluster` in PTX and submits on the host via `cuLaunchKernelEx`):

```rust
use cuda_device::{cluster, cluster_launch, kernel};

#[kernel]
#[cluster_launch(4, 1, 1)]
pub fn cluster_info() {
    let rank = cluster::block_rank();       // 0..cluster_size() - 1 within this cluster
    let size = cluster::cluster_size();     // total CTAs in the cluster (here 4)
    let cidx = cluster::cluster_idx();      // linear cluster index in the grid
    let ncls = cluster::num_clusters();     // total clusters in the grid

    let cx = cluster::cluster_ctaidX();     // 3D CTA coordinate in cluster (_ctaidY, _ctaidZ)
    let gx = cluster::cluster_idx_x();      // cluster X index in grid (cluster_grid_dim_x())
    let _ = (rank, size, cidx, ncls, cx, gx);
}
```

Grid dimensions along each axis must be an integer multiple of the declared cluster size along that axis.

---

## 2. Distributed Shared Memory (DSMEM)

Two APIs access a peer block's shared memory (`sm_90+`):

- **`cluster::map_shared_rank` / `map_shared_rank_mut` (general, any type)**: Maps a local shared-memory pointer to the same offset in target CTA `rank`'s shared memory. Dereferencing or writing through the returned pointer emits `ld.shared::cluster` / `st.shared::cluster` directly.
- **`cluster::dsmem_read_u32(local_ptr, rank)`**: Maps and reads a single `u32` in one call.

*(Never pass an already-mapped pointer into `map_shared_rank` a second time; always start from the local pointer.)*

### Mandatory synchronization order

Cross-block DSMEM reads require **both** a local block sync and a cluster-wide sync between writes and remote reads:

```text
1. Write local SharedArray  ──►  2. thread::sync_threads()  ──►  3. cluster::cluster_sync()  ──►  4. Read peer DSMEM
```

`sync_threads()` ensures all threads in your own block have finished writing; `cluster_sync()` ensures all peer blocks in the cluster have reached the handoff (and `mbarrier_arrive_cluster` signals remote `mbarrier`s asynchronously).

*(For 2-CTA clusters annotated with [`#[verify]`](../gpu-safety/verified-kernels.md), Lean 4 proves peer rank bounds such as `my_rank ^ 1 < 2` and enforces `cluster_sync()` separation at compile time.)*

---

## 3. Worked Example: 1D Stencil Halo Exchange

```rust
use cuda_device::{DisjointSlice, SharedArray, cluster, cluster_launch, kernel, thread};

const TILE_W: usize = 256;
const HALO: usize = 1;
const SMEM_W: usize = TILE_W + 2 * HALO;

#[kernel]
#[cluster_launch(4, 1, 1)]
pub fn stencil_1d(input: &[f32], mut output: DisjointSlice<f32>, n: u32) {
    static mut SMEM: SharedArray<f32, { SMEM_W }> = SharedArray::UNINIT;

    let tid = thread::threadIdx_x() as usize;
    let rank = cluster::block_rank();
    let global_idx = rank as usize * TILE_W + tid;

    if global_idx < n as usize {
        unsafe { SMEM[tid + HALO] = input[global_idx]; }
    }

    thread::sync_threads();
    cluster::cluster_sync();

    let base = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SMEM) as *const f32 };

    // Left boundary from `rank - 1`
    if tid == 0 && rank > 0 {
        unsafe {
            let peer = cluster::map_shared_rank(base.add(TILE_W), rank - 1);
            SMEM[0] = *peer;
        }
    }
    // Right boundary from `rank + 1`
    if tid == 0 && rank + 1 < cluster::cluster_size() {
        unsafe {
            let peer = cluster::map_shared_rank(base.add(HALO), rank + 1);
            SMEM[TILE_W + HALO] = *peer;
        }
    }

    thread::sync_threads();
    cluster::cluster_sync(); // ensure peers finish reading SMEM before exit

    if global_idx < n as usize {
        let val = unsafe {
            0.25 * SMEM[tid + HALO - 1] + 0.5 * SMEM[tid + HALO] + 0.25 * SMEM[tid + HALO + 1]
        };
        unsafe { *output.get_unchecked_mut(global_idx) = val; }
    }
}
```

---

## 4. TMA Multicast Across Clusters

Clusters also enable **TMA multicast** (`cp_async_bulk_tensor_2d_g2s_multicast`), broadcasting a single global HBM tile read into the shared memory of every CTA selected in `cta_mask: u16` (`0b1111` for all 4 blocks). In 2-CTA Blackwell GEMM (`cta_group::2`), pairing TMA multicast with paired `tcgen05` (`_cg2`) halves global memory traffic for shared operand tiles; see [Tensor Memory Accelerator](tensor-memory-accelerator.md) and [Matrix Multiply Accelerators](matrix-multiply-accelerators.md).
