// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Number of pipeline stages in the large-`K` (`8192^3` / `16384^3`) shared-memory `A`/`B` ring (`7` stages).
/// Holds `7 x 16 KiB` of `A` tiles followed by `7 x 16 KiB` of `B` tiles (`224 KiB` total per CTA).
const NUM_SMEM_STAGES: usize = 7;

/// Number of pipeline stages in the `4096^3` shared-memory `A`/`B` ring (`6` stages = `192 KiB`).
/// Leaves `36 KiB` of B200 shared memory free for the `32 KiB` double-buffered `SWIZZLE_128B` `SMEM_EPI` ring.
const MED_SMEM_STAGES: usize = 6;

/// Byte capacity of one per-CTA `128 x 64` `f16` operand stage (`16,384` bytes = `16 KiB`).
/// Used to advance `SMEM_BUF` stage pointers for both `A` and `B` operands.
const SMEM_STAGE_BYTES: usize = 16_384;

/// Starting byte offset (`114,688` bytes = `7 x 16 KiB`) of the 7-stage `B` ring in `SMEM_BUF`.
/// Placed immediately after the 7 contiguous `A` stages (`0..114,688`).
const B_SMEM_OFFSET: usize = NUM_SMEM_STAGES * SMEM_STAGE_BYTES;

/// Starting byte offset (`98,304` bytes = `6 x 16 KiB`) of the 6-stage `B` ring in `4096^3` `SMEM_BUF`.
/// Placed immediately after the 6 contiguous `A` stages (`0..98,304`).
const MED_B_SMEM_OFFSET: usize = MED_SMEM_STAGES * SMEM_STAGE_BYTES;

/// Total byte capacity (`196,608` bytes = `192 KiB`) of the 6-stage `A + B` ring at `4096^3`.
/// Combined with `32 KiB` `SMEM_EPI` (`224 KiB`), fits inside B200's `228 KiB` per-SM budget.
const MED_SMEM_TOTAL_BYTES: usize = 2 * MED_B_SMEM_OFFSET;

/// Byte size of one per-CTA `128 x 64` `f16` `A` tile transferred by 2D TMA (`16,384` bytes).
/// Across the 2-CTA cluster (`cta_group::2`), the pair loads a `256 x 64` `A` slice per K-step.
const A_TILE_BYTES: u32 = 128 * 64 * 2;

/// Byte size of one per-CTA `128 x 64` `f16` `B` tile for full `N = 256` output tiles (`16,384` bytes).
/// Across the 2-CTA cluster, both CTAs together receive `256 x 64` `f16` elements (`32 KiB`).
const B_TILE_BYTES_256: u32 = 128 * 64 * 2;

/// Byte size of one per-CTA `96 x 64` `f16` `B` tile for `N = 192` wave-tail tiles (`12,288` bytes).
/// Across the 2-CTA cluster, both CTAs together receive `192 x 64` `f16` elements (`24 KiB`).
const B_TILE_BYTES_192: u32 = 96 * 64 * 2;

/// Stride byte offset (`1,024` bytes) to the next core matrix down in a 128B-swizzled `tcgen05` SMEM layout.
/// Encoded into bits `32..45` of the 64-bit `tcgen05` shared-memory descriptor.
const SBO_BYTES: u32 = 1_024;

/// Leading byte offset (`16` bytes) to the next core matrix right in a 128B-swizzled `tcgen05` SMEM layout.
/// Encoded into bits `16..29` of the 64-bit `tcgen05` shared-memory descriptor.
const LBO_BYTES: u32 = 16;

/// `tcgen05` shared-memory descriptor swizzle code for 128-byte XOR swizzling (`2`).
/// Placed in bits `61..63` of the 64-bit `tcgen05` shared-memory descriptor.
const SWIZZLE_128B: u8 = 2;

/// Warp index (`4`) dedicated to the asynchronous TMA producer and CLC work-stealing loop.
/// Runs ahead of `MMA_WARP` across the shared-memory TMA ring and 8-slot `TILE_INFO` mailbox.
const TMA_WARP: u32 = 4;

/// Warp index (`5`) dedicated to issuing `tcgen05.mma` instructions on the leader CTA.
/// Consumes `SMEM_BUF` stages produced by `TMA_WARP` and commits accumulator stages to `Warps 0..3`.
const MMA_WARP: u32 = 5;

/// Number of `256`-column Tensor Memory (`TMEM`) accumulator stages (`2`: `TMEM_0` at `0..256`, `TMEM_1` at `256..512`).
/// Enables `MMA_WARP` to accumulate Tile `t + 1` into `TMEM_1` while `Warps 0..3` drain `TMEM_0`.
const NUM_ACCUM_STAGES: u32 = 2;

/// Number of `TMEM` columns per accumulator stage (`256` columns out of the 512-column CTA allocation).
/// Added to `tmem_addr` when selecting between stage `0` (`+0`) and stage `1` (`+256`).
const ACCUM_STAGE_COLS: u32 = 256;

/// Two-CTA cluster multicast mask (`0b11`) targeting both CTA rank `0` and CTA rank `1` in the pair.
/// Passed to `tcgen05_commit_multicast_cg2` so a single leader MMA commit arrives on both CTAs' mbarriers.
const CTA_MASK_PAIR: u16 = 0b11;

/// Bitmask (`0xFEFF_FFF8`) that clears the cluster-CTA rank bit (`bit 24`) on a shared-memory barrier address.
/// Used by `cp.async.bulk.tensor.2d...multicast::cluster.cta_group::2` to route TMA tx-completions to the leader CTA.
const PEER_BIT_MASK: u32 = 0xFEFF_FFF8;

/// Number of 2-CTA cluster pairs resident per wave on an NVIDIA B200 GPU (`148 SMs / 2 = 74` pairs).
/// Drives the wave-tail tile conversion math so the final GPU wave fills all `74` CTA pairs.
const B200_CLUSTER_PAIRS: u32 = 74;

/// Tile kind tag (`0`) for a full `M256 x N256` cooperative output tile (`128` N-columns per CTA).
/// Packed into bits `30..31` of `TILE_INFO[t_slot * 4 + 1]`.
const TILE_KIND_N256: u32 = 0;

/// Tile kind tag (`1`) for a wave-tail `M256 x N192` cooperative output tile (`96` N-columns per CTA).
/// Used at `4096^3` where converting `3 x 256` triplets into `4 x 192` tiles fills all `74` CTA pairs.
const TILE_KIND_N192: u32 = 1;

/// Tile kind tag (`2`) for a wave-tail `M256 x N224` cooperative output tile (`112` N-columns per CTA).
/// Used at `8192^3` and `16384^3` where converting `7 x 256` heptets into `8 x 224` tiles fills all `74` CTA pairs.
const TILE_KIND_N224: u32 = 2;

/// Compile-time `tcgen05` instruction descriptor for full `M256 x N256` FP16 -> FP32 2-CTA MMA.
const IDESC_256: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape::M256_N256)
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Compile-time `tcgen05` instruction descriptor for wave-tail `M256 x N192` FP16 -> FP32 2-CTA MMA.
const IDESC_192: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape { m: 256, n: 192 })
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Compile-time `tcgen05` instruction descriptor for wave-tail `M256 x N224` FP16 -> FP32 2-CTA MMA.
const IDESC_224: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape { m: 256, n: 224 })
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Number of Streaming Multiprocessors on an NVIDIA B200 GPU (`148` SMs = `2 x 74`).
/// Drives 1-CTA wave-tail tile conversion in `gemm_sol_short_k_m128n256` (`592 = 4 x 148` tiles).
const B200_SMS: u32 = 148;

/// Number of shared-memory TMA pipeline stages (`4`) in `gemm_sol_short_k_m128n256`.
/// Reserves `4 x 48 KiB = 192 KiB` (`16 KiB A + 32 KiB B`), leaving `36 KiB` for `32 KiB` `SMEM_EPI`.
const SHORT_SMEM_STAGES: usize = 4;

/// Per-stage `B` tile size (`256 x 64 x 2 = 32,768` bytes = `32 KiB`) in `gemm_sol_short_k_m128n256`.
/// Holds up to `4 x 64` (`N256`) or `3 x 64` (`N192`) `SWIZZLE_128B` `f16` columns per `K = 64` stage.
const SHORT_B_STAGE_BYTES: usize = 256 * 64 * 2;

/// Total `A` shared-memory ring size (`4 x 16,384 = 65,536` bytes = `64 KiB`) in `gemm_sol_short_k_m128n256`.
/// Paired with `128 KiB` `SMEM_B` (`192 KiB` total TMA ring) and `32 KiB` `SMEM_EPI`.
const SHORT_A_SMEM_BYTES: usize = SHORT_SMEM_STAGES * SMEM_STAGE_BYTES;

/// Total `B` shared-memory ring size (`4 x 32,768 = 131,072` bytes = `128 KiB`) in `gemm_sol_short_k_m128n256`.
/// Combined with `64 KiB` `SMEM_A` + `32 KiB` `SMEM_EPI` (`224 KiB` total), fits inside `228 KiB` per B200 SM.
const SHORT_B_SMEM_BYTES: usize = SHORT_SMEM_STAGES * SHORT_B_STAGE_BYTES;

/// Pack four `32`-bit (`bf16x2`) words into one `128`-bit (`16`-byte) little-endian packet
/// for single-instruction `STS.128` shared staging into `SMEM_EPI`.
#[inline(always)]
fn pack_u128(w0: u32, w1: u32, w2: u32, w3: u32) -> u128 {
    (w0 as u128) | ((w1 as u128) << 32) | ((w2 as u128) << 64) | ((w3 as u128) << 96)
}

/// Row width in `u128` (`16`-byte) packets (`8` packets = `128` bytes = `64` BF16s) for `SWIZZLE_128B` TMA `S2G`.
/// Matches one `128`-byte cache line per row with zero padding (`p ^ (row & 7)` swizzle eliminates bank conflicts).
const EPI_ROW_PKTS: usize = 8;

/// Per-warp `SWIZZLE_128B` TMA `S2G` box capacity in `u128` packets (`32` rows x `8` packets = `256` packets = `4 KiB`).
/// Each warp stages one `[64, 32]` `bf16` tile (`4,096` bytes, `128`-byte aligned).
const EPI_WARP_PKTS: usize = 32 * EPI_ROW_PKTS;

/// Per-stage `SMEM_EPI0` / `SMEM_EPI1` capacity across all `4` epilogue warps (`4 x 256 = 1,024` packets = `16 KiB`).
/// Two independent `16 KiB` shared statics (`32 KiB` total) overlap TMA `S2G` with `tcgen05.ld`.
const EPI_STAGE_PKTS: usize = 4 * EPI_WARP_PKTS;

/// Compile-time `tcgen05` instruction descriptor for 1-CTA `M128 x N256` FP16 -> FP32 MMA.
const SHORT_IDESC_256: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape::M128_N256)
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Compile-time `tcgen05` instruction descriptor for 1-CTA wave-tail `M128 x N192` FP16 -> FP32 MMA.
const SHORT_IDESC_192: u32 = Tcgen05InstructionDescriptor::builder()
    .shape(Tcgen05MmaShape { m: 128, n: 192 })
    .element_type(Tcgen05ElementType::F16)
    .accumulator_type(Tcgen05AccumulatorType::F32)
    .build()
    .raw();

/// Device kernel module containing the Lean-verified short-`K` (`M128xN256`), medium-`K` (`4096^3`),
/// and large-`K` (`8192^3` / `16384^3`) Blackwell speed-of-light (`sm_100a`) GEMM entries with zero `unsafe`.
///
/// ```text
/// LEAN-VERIFIED BLACKWELL (`sm_100a`) ZERO-UNSAFE GEMM PIPELINE
/// --------------------------------------------------------------------------------------------
/// Warp 4 (TMA + CLC):  [ PDL wait -> Multicast TMA Ring + CLC Steal -> PDL trigger_dependents ]
/// Warp 5 (Leader MMA): [ Tile 0 -> TMEM_0 ] [ Tile 1 -> TMEM_1 ] [ Tile 2 -> TMEM_0 ] ...
/// Warps 0..3 (Epilog):                      [ ld(TMEM_0) -> Early ACCUM_EMPTY -> TMA S2G      ]
/// ```
#[cuda_module]
mod kernels {
    use super::*;

    /// Lean-verified cooperative 2-CTA (`cta_group::2`) Blackwell GEMM kernel specialized for
    /// `4096^3` (`6`-stage `192 KiB` TMA ring + `32 KiB` double-buffered `SWIZZLE_128B` `[64, 32]`
    /// TMA `S2G` epilogue + early `ACCUM_EMPTY` release + Programmatic Dependent Launch).
    #[expect(
        clippy::collapsible_if,
        reason = "keep warp-uniform branch separate from lane-0 elect to avoid MIR short-circuit join block and preserve PTX register layout"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "verified GPU kernel entry passes flat #[grid_constant] TMA descriptors and scalar dimensions"
    )]
    #[kernel(launch_context = lc)]
    #[cluster_launch(2, 1, 1)]
    #[programmatic_dependent_launch]
    #[launch_bounds(192)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (192, 1, 1),
        requires = (
            k >= 64,
            n == _tiles_n * 128,
            tiles_m >= 1,
            _tiles_n >= 2,
        ),
    )]
    #[verify(
        no_oob_idx(
            SMEM_BUF,
            SMEM_EPI0,
            SMEM_EPI1,
            TMEM_ADDR,
            TILE_INFO,
            CLC_RESPONSE,
            TMA_BAR,
            MMA_BAR,
            TILE_READY
        ),
        no_data_race(SMEM_BUF, SMEM_EPI0, SMEM_EPI1, TMEM_ADDR, TILE_INFO, CLC_RESPONSE),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn gemm_sol_clc_multicast_4_stage_pipeline(
        #[grid_constant] a_tma: &TmaDescriptor,
        #[grid_constant] b_tma: &TmaDescriptor,
        #[grid_constant] b_tma_tail: &TmaDescriptor,
        #[grid_constant] c_tma: &TmaDescriptor,
        n: u32,
        k: u32,
        tiles_m: u32,
        _tiles_n: u32,
    ) {
        /// Contiguous `192 KiB` (`6 x 16 KiB` `A` + `6 x 16 KiB` `B`), 128-byte aligned SMEM ring.
        /// Written by `TMA_WARP` via 2D TMA multicast and consumed by `MMA_WARP` via `tcgen05.mma`.
        static mut SMEM_BUF: SharedArray<u8, MED_SMEM_TOTAL_BYTES, 128> = SharedArray::UNINIT;

        /// Even-chunk `16 KiB` (`4 x 256` `u128` packets) `SWIZZLE_128B` TMA `S2G` staging tray 0.
        /// Stages `[64, 32]` `bf16` tiles for chunks `0` and `2` while `SMEM_EPI1` drains in flight.
        static mut SMEM_EPI0: SharedArray<u128, EPI_STAGE_PKTS, 128> = SharedArray::UNINIT;

        /// Odd-chunk `16 KiB` (`4 x 256` `u128` packets) `SWIZZLE_128B` TMA `S2G` staging tray 1.
        /// Stages `[64, 32]` `bf16` tiles for chunks `1` and `3` while `SMEM_EPI0` drains in flight.
        static mut SMEM_EPI1: SharedArray<u128, EPI_STAGE_PKTS, 128> = SharedArray::UNINIT;

        /// Single 32-bit shared-memory slot holding the base `TMEM` column address allocated by `Warp 0`.
        /// Broadcast to all warps after the initial `cluster_sync()`.
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        /// Eight-slot (`8 x 4` `u32`, `> 6` TMA stages) tile mailbox passing `(tile_m, packed_col, has_work, pad)`
        /// from `TMA_WARP` to `MMA_WARP` and `Warps 0..3` without wrapping at `K = 64` (`k_iters == 1`).
        static mut TILE_INFO: SharedArray<u32, 32, 4> = SharedArray::UNINIT;

        /// Per-stage `mbarrier` array (`6` active stages) signaled when 2-CTA TMA loads complete.
        /// Waited on by `MMA_WARP` before issuing `tcgen05.mma` for that stage.
        static mut TMA_BAR: SharedArray<Barrier, MED_SMEM_STAGES, 8> = SharedArray::UNINIT;

        /// Per-stage `mbarrier` array (`6` active stages) signaled by `tcgen05_commit_multicast_cg2`
        /// when `MMA_WARP` finishes consuming a shared-memory stage.
        static mut MMA_BAR: SharedArray<Barrier, MED_SMEM_STAGES, 8> = SharedArray::UNINIT;

        /// Accumulator-full barrier for `TMEM` stage `0` (columns `0..256`), signaled after the K-loop.
        /// Waited on by `Warps 0..3` before unloading `TMEM_0`.
        static mut ACCUM_FULL0: Barrier = Barrier::UNINIT;

        /// Accumulator-full barrier for `TMEM` stage `1` (columns `256..512`), signaled after the K-loop.
        /// Waited on by `Warps 0..3` before unloading `TMEM_1`.
        static mut ACCUM_FULL1: Barrier = Barrier::UNINIT;

        /// Accumulator-empty barrier for `TMEM` stage `0` (arrival count `8`: 4 epilogue warps x 2 CTAs).
        /// Signaled by `lane_id == 0` of each epilogue warp right after the final `64`-col `tcgen05.ld`.
        static mut ACCUM_EMPTY0: Barrier = Barrier::UNINIT;

        /// Accumulator-empty barrier for `TMEM` stage `1` (arrival count `8`: 4 epilogue warps x 2 CTAs).
        /// Signaled by `lane_id == 0` of each epilogue warp right after the final `64`-col `tcgen05.ld`.
        static mut ACCUM_EMPTY1: Barrier = Barrier::UNINIT;

        /// Eight-slot `mbarrier` array synchronizing the 8-slot `TILE_INFO` descriptor mailbox.
        /// Signaled by `TMA_WARP` once `TILE_INFO[t_slot * 4 .. +3]` is written.
        static mut TILE_READY: SharedArray<Barrier, 8, 8> = SharedArray::UNINIT;

        /// 16-byte (`2 x u64`) response buffer written by `clusterlaunchcontrol.try_cancel`.
        /// Read by `TMA_WARP` after `CLC_BAR` completes to decode the next stolen CTA ID.
        static mut CLC_RESPONSE: SharedArray<u64, 2, 16> = SharedArray::UNINIT;

        /// Hardware barrier tracking completion of the 16-byte multicast CLC `try_cancel` response.
        /// Waited on by `TMA_WARP` before querying `clc_query_is_canceled`.
        static mut CLC_BAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let swizzle_g: u32 = if tiles_m == 16 { 2 } else { 8 };

        let tid = thread::threadIdx_x();
        let warp_id = warp::warp_id();
        let lane_id = tid % 32;

        let my_rank = cluster::cluster_ctaidX();
        let self_mask: u16 = 1u16 << my_rank;

        if tid == 0 {
            let mut s = 0usize;
            while s < MED_SMEM_STAGES {
                mbarrier_init(&raw mut TMA_BAR[s], 1);
                mbarrier_init(&raw mut MMA_BAR[s], 1);
                s += 1;
            }
            mbarrier_init(&raw mut ACCUM_FULL0, 1);
            mbarrier_init(&raw mut ACCUM_FULL1, 1);
            mbarrier_init(&raw mut ACCUM_EMPTY0, 8);
            mbarrier_init(&raw mut ACCUM_EMPTY1, 8);
            let mut ts = 0usize;
            while ts < 8 {
                mbarrier_init(&raw mut TILE_READY[ts], 1);
                ts += 1;
            }
            mbarrier_init(&raw mut CLC_BAR, 1);
            fence_proxy_async_shared_cta();
        }
        cluster::cluster_sync();
        if warp_id == 0 {
            tcgen05_alloc_cg2(&raw mut TMEM_ADDR[0], 512);
        }
        cluster::cluster_sync();
        let tmem_addr = TMEM_ADDR[0];
        let elect_one_cta = my_rank == 0;
        let k_iters = k / 64;

        if warp_id == TMA_WARP {
            if lane_id == 0 {
                cuda_device::grid::dependency::wait();
                let mut stage: usize = 0;
                let mut mma_parity: u32 = 1;
                let mut tile_seq: usize = 0;
                let mut clc_iter: u32 = 0;

                let cluster_base_id = thread::blockIdx_x() - my_rank;
                let mut raw_tile_idx = cluster_base_id / 2;
                let wide_tiles_n = _tiles_n / 2;
                let wide_total = tiles_m * wide_tiles_n;
                #[expect(
                    clippy::manual_div_ceil,
                    reason = "keep branchless (wide_total + 73) / 74 division in Warp 4"
                )]
                let num_waves = (wide_total + (B200_CLUSTER_PAIRS - 1)) / B200_CLUSTER_PAIRS;
                let work_total = num_waves * B200_CLUSTER_PAIRS;
                let num_convert = work_total - wide_total;
                let tail_cols: u32 = if tiles_m == 16 { 9 } else { 3 };
                let tail_strips: u32 = if tiles_m == 16 { 3 } else { 1 };
                let can_convert = num_convert > 0
                    && wide_tiles_n >= tail_cols
                    && num_convert <= tiles_m * tail_strips;
                let (head_cols, full_tiles, total_work) = if can_convert {
                    (
                        wide_tiles_n - tail_cols,
                        wide_total - 3 * num_convert,
                        work_total,
                    )
                } else {
                    (wide_tiles_n, wide_total, wide_total)
                };
                let head_tiles = tiles_m * head_cols;
                let resp_ptr = &raw mut CLC_RESPONSE[0];
                let aliased_tma_bar0 = core::ptr::with_exposed_provenance_mut::<Barrier>(
                    (&raw mut TMA_BAR[0]).expose_provenance() & (PEER_BIT_MASK as usize),
                );

                loop {
                    let clc_parity = clc_iter & 1;
                    if raw_tile_idx < total_work {
                        let (tile_m, col_bf16_base, tile_kind) = if raw_tile_idx < head_tiles {
                            let group_tiles = swizzle_g * tiles_m;
                            let group = raw_tile_idx / group_tiles;
                            let in_group = raw_tile_idx % group_tiles;
                            let n_start = group * swizzle_g;
                            let band_w = if swizzle_g < head_cols - n_start {
                                swizzle_g
                            } else {
                                head_cols - n_start
                            };
                            let raw_m = in_group / band_w;
                            let tm = if (group & 1) != 0 {
                                tiles_m - 1 - raw_m
                            } else {
                                raw_m
                            };
                            let tn = n_start + in_group % band_w;
                            (tm, tn * 256, TILE_KIND_N256)
                        } else if raw_tile_idx < full_tiles {
                            let rem = raw_tile_idx - head_tiles;
                            let t = rem / 3;
                            let sub = rem % 3;
                            let band = t / tiles_m;
                            let tm = t % tiles_m;
                            let tn = head_cols + band * 3 + sub;
                            (tm, tn * 256, TILE_KIND_N256)
                        } else {
                            let tail = raw_tile_idx - full_tiles;
                            let t = (full_tiles - head_tiles) / 3 + (tail / 4);
                            let sub = tail & 3;
                            let band = t / tiles_m;
                            let tm = t % tiles_m;
                            let tn_base = head_cols + band * 3;
                            (tm, tn_base * 256 + sub * 192, TILE_KIND_N192)
                        };

                        let packed_col = (col_bf16_base >> 5) | (tile_kind << 30);
                        let t_slot = tile_seq & 7;
                        TILE_INFO[t_slot * 4] = tile_m;
                        TILE_INFO[t_slot * 4 + 1] = packed_col;
                        TILE_INFO[t_slot * 4 + 2] = 1;
                        let _ = mbarrier_arrive(&raw const TILE_READY[t_slot]);
                        tile_seq += 1;

                        let m_offset = (tile_m * 256 + my_rank * 128) as i32;
                        let b_n_offset = if tile_kind == TILE_KIND_N192 {
                            (col_bf16_base + my_rank * 96) as i32
                        } else {
                            (col_bf16_base + my_rank * 128) as i32
                        };
                        let tx_bytes = if tile_kind == TILE_KIND_N192 {
                            (A_TILE_BYTES + B_TILE_BYTES_192) * 2
                        } else {
                            (A_TILE_BYTES + B_TILE_BYTES_256) * 2
                        };

                        let clc_prefetch_k = k_iters.saturating_sub(4);
                        let mut k_idx: u32 = 0;
                        #[unroll(4)]
                        while k_idx < k_iters {
                            let smem_a_ptr = &raw mut SMEM_BUF[stage * SMEM_STAGE_BYTES];
                            let smem_b_ptr =
                                &raw mut SMEM_BUF[MED_B_SMEM_OFFSET + stage * SMEM_STAGE_BYTES];
                            let tma_bar_const = &raw const TMA_BAR[stage];
                            let aliased_bar = aliased_tma_bar0.add(stage);
                            let mma_bar_const = &raw const MMA_BAR[stage];

                            while !mbarrier_try_wait_parity_cluster(mma_bar_const, mma_parity) {}

                            if elect_one_cta {
                                let _ = mbarrier_arrive_expect_tx(tma_bar_const, 1, tx_bytes);
                            }
                            let k_base = (k_idx * 64) as i32;
                            cp_async_bulk_tensor_2d_g2s_multicast_cg2(
                                smem_a_ptr,
                                a_tma,
                                k_base,
                                m_offset,
                                aliased_bar,
                                self_mask,
                            );
                            if tile_kind == TILE_KIND_N192 {
                                cp_async_bulk_tensor_2d_g2s_multicast_cg2(
                                    smem_b_ptr,
                                    b_tma_tail,
                                    k_base,
                                    b_n_offset,
                                    aliased_bar,
                                    self_mask,
                                );
                            } else {
                                cp_async_bulk_tensor_2d_g2s_multicast_cg2(
                                    smem_b_ptr,
                                    b_tma,
                                    k_base,
                                    b_n_offset,
                                    aliased_bar,
                                    self_mask,
                                );
                            }
                            if k_idx == clc_prefetch_k {
                                let _ = mbarrier_arrive_expect_tx(&raw const CLC_BAR, 1, 16);
                                if elect_one_cta {
                                    clc_try_cancel_multicast(
                                        resp_ptr.cast::<u8>(),
                                        &raw mut CLC_BAR,
                                    );
                                }
                            }

                            stage += 1;
                            if stage == MED_SMEM_STAGES {
                                stage = 0;
                                mma_parity ^= 1;
                            }
                            k_idx += 1;
                        }
                    } else {
                        let _ = mbarrier_arrive_expect_tx(&raw const CLC_BAR, 1, 16);
                        if elect_one_cta {
                            clc_try_cancel_multicast(resp_ptr.cast::<u8>(), &raw mut CLC_BAR);
                        }
                    }

                    while !mbarrier_try_wait_parity_cluster(&raw const CLC_BAR, clc_parity) {}
                    clc_iter += 1;

                    let resp_lo = CLC_RESPONSE[0];
                    let resp_hi = CLC_RESPONSE[1];
                    let is_canceled = clc_query_is_canceled(resp_lo, resp_hi);
                    if is_canceled == 0 {
                        let t_slot = tile_seq & 7;
                        TILE_INFO[t_slot * 4 + 2] = 0;
                        let _ = mbarrier_arrive(&raw const TILE_READY[t_slot]);
                        break;
                    }

                    let first_stolen = clc_query_get_first_ctaid_x(resp_lo, resp_hi);
                    raw_tile_idx = first_stolen / 2;
                }
                cuda_device::grid::dependency::trigger_dependents();
            }
        }

        if warp_id == MMA_WARP {
            if elect_one_cta && lane_id == 0 {
                let mut tile_iter: u32 = 0;
                let mut stage: usize = 0;
                let mut tma_parity: u32 = 0;
                let smem_a_base0 = cvta_generic_to_shared_offset(&raw const SMEM_BUF[0]);
                let smem_b_base0 = smem_a_base0 + MED_B_SMEM_OFFSET as u64;
                let a_desc0 =
                    build_smem_descriptor(smem_a_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);
                let b_desc0 =
                    build_smem_descriptor(smem_b_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);

                loop {
                    let t_slot = (tile_iter & 7) as usize;
                    let t_parity = (tile_iter >> 3) & 1;
                    while !mbarrier_try_wait_parity(&raw const TILE_READY[t_slot], t_parity) {}

                    let has_work = TILE_INFO[t_slot * 4 + 2];
                    if has_work == 0 {
                        break;
                    }
                    let packed_col = TILE_INFO[t_slot * 4 + 1];
                    let tile_kind = packed_col >> 30;
                    let idesc = if tile_kind == TILE_KIND_N192 {
                        IDESC_192
                    } else {
                        IDESC_256
                    };

                    let accum_stage = tile_iter % NUM_ACCUM_STAGES;
                    let tmem_stage_offset = accum_stage * ACCUM_STAGE_COLS;

                    if tile_iter >= NUM_ACCUM_STAGES {
                        let empty_parity =
                            ((tile_iter - NUM_ACCUM_STAGES) / NUM_ACCUM_STAGES) & 1;
                        if accum_stage == 0 {
                            while !mbarrier_try_wait_parity_cluster(
                                &raw const ACCUM_EMPTY0,
                                empty_parity,
                            ) {}
                        } else {
                            while !mbarrier_try_wait_parity_cluster(
                                &raw const ACCUM_EMPTY1,
                                empty_parity,
                            ) {}
                        }
                        tcgen05_fence_after_thread_sync();
                    }

                    let mut k_idx: u32 = 0;
                    #[unroll(4)]
                    while k_idx < k_iters {
                        let stage_desc_offset = (stage as u64) << 10;
                        let a_desc_s = a_desc0 + stage_desc_offset;
                        let b_desc_s = b_desc0 + stage_desc_offset;
                        let tma_bar_const = &raw const TMA_BAR[stage];
                        let mma_bar_mut = &raw mut MMA_BAR[stage];

                        while !mbarrier_try_wait_parity_cluster(tma_bar_const, tma_parity) {}
                        tcgen05_fence_after_thread_sync();

                        let tmem_dst = tmem_addr + tmem_stage_offset;
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s, b_desc_s, idesc, k_idx > 0);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 2, b_desc_s + 2, idesc, true);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 4, b_desc_s + 4, idesc, true);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 6, b_desc_s + 6, idesc, true);

                        tcgen05_commit_multicast_cg2(mma_bar_mut.cast::<u64>(), CTA_MASK_PAIR);

                        stage += 1;
                        if stage == MED_SMEM_STAGES {
                            stage = 0;
                            tma_parity ^= 1;
                        }
                        k_idx += 1;
                    }

                    if accum_stage == 0 {
                        tcgen05_commit_multicast_cg2(
                            (&raw mut ACCUM_FULL0).cast::<u64>(),
                            CTA_MASK_PAIR,
                        );
                    } else {
                        tcgen05_commit_multicast_cg2(
                            (&raw mut ACCUM_FULL1).cast::<u64>(),
                            CTA_MASK_PAIR,
                        );
                    }

                    tile_iter += 1;
                }
            }

            tcgen05_relinquish_alloc_permit_cg2();
        }

        if warp_id < 4 {
            cuda_device::grid::dependency::wait();
            let _ = n;
            let mut epi_tile_iter: u32 = 0;
            let leader_accum_empty0_addr = cvta_generic_to_shared_offset(
                cluster::map_shared_rank(&raw const ACCUM_EMPTY0, 0).cast::<u8>(),
            );
            let leader_accum_empty1_addr = cvta_generic_to_shared_offset(
                cluster::map_shared_rank(&raw const ACCUM_EMPTY1, 0).cast::<u8>(),
            );

            let w_base = (warp_id as usize) * EPI_WARP_PKTS;
            let l_base = (tid as usize) * EPI_ROW_PKTS;
            let swz_mask = (lane_id % 8) as usize;
            let t_row = warp_id * 32;

            loop {
                let t_slot = (epi_tile_iter & 7) as usize;
                let t_parity = (epi_tile_iter >> 3) & 1;
                while !mbarrier_try_wait_parity(&raw const TILE_READY[t_slot], t_parity) {}

                let has_work = TILE_INFO[t_slot * 4 + 2];
                if has_work == 0 {
                    break;
                }

                let tile_m = TILE_INFO[t_slot * 4];
                let packed_col = TILE_INFO[t_slot * 4 + 1];
                let tile_kind = packed_col >> 30;
                let col_bf16_start = (packed_col & 0x3FFF_FFFF) * 32;

                let accum_stage = epi_tile_iter % NUM_ACCUM_STAGES;
                let tmem_stage_offset = accum_stage * ACCUM_STAGE_COLS;
                let full_parity = (epi_tile_iter / NUM_ACCUM_STAGES) & 1;
                if accum_stage == 0 {
                    while !mbarrier_try_wait_parity_cluster(&raw const ACCUM_FULL0, full_parity) {}
                } else {
                    while !mbarrier_try_wait_parity_cluster(&raw const ACCUM_FULL1, full_parity) {}
                }
                tcgen05_fence_after_thread_sync();

                let box_row = (tile_m * 256 + my_rank * 128 + t_row) as i32;
                let tmem_base = tmem_addr + tmem_stage_offset + (t_row << 16);
                let chunks: u32 = if tile_kind == TILE_KIND_N192 { 3 } else { 4 };

                let mut pair = 0u32;
                #[unroll]
                while pair < 2 {
                    let c0 = pair * 2;
                    {
                        let raw = tcgen05_ld_32x32b_x64_raw(tmem_base + c0 * 64);
                        tcgen05_load_wait();
                        if c0 + 1 == chunks {
                            tcgen05_fence_before_thread_sync();
                            if lane_id == 0 {
                                if elect_one_cta {
                                    if accum_stage == 0 {
                                        let _ = mbarrier_arrive(&raw const ACCUM_EMPTY0);
                                    } else {
                                        let _ = mbarrier_arrive(&raw const ACCUM_EMPTY1);
                                    }
                                } else if accum_stage == 0 {
                                    mbarrier_arrive_cluster(leader_accum_empty0_addr);
                                } else {
                                    mbarrier_arrive_cluster(leader_accum_empty1_addr);
                                }
                            }
                        }

                        if lane_id == 0 {
                            cp_async_bulk_wait_group_read(1);
                        }
                        warp::sync_mask(u32::MAX);

                        let mut p = 0usize;
                        #[unroll]
                        while p < 8 {
                            let b = p * 8;
                            SMEM_EPI0[l_base + (p ^ swz_mask)] = pack_u128(
                                cvt_bf16x2_f32(f32::from_bits(raw[b]), f32::from_bits(raw[b + 1])),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 2]),
                                    f32::from_bits(raw[b + 3]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 4]),
                                    f32::from_bits(raw[b + 5]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 6]),
                                    f32::from_bits(raw[b + 7]),
                                ),
                            );
                            p += 1;
                        }

                        fence_proxy_async_shared_cta();
                        warp::sync_mask(u32::MAX);

                        if lane_id == 0 {
                            cp_async_bulk_tensor_2d_s2g(
                                (&raw const SMEM_EPI0[w_base]).cast::<u8>(),
                                c_tma,
                                (col_bf16_start + c0 * 64) as i32,
                                box_row,
                            );
                            cp_async_bulk_commit_group();
                        }
                    }

                    let c1 = pair * 2 + 1;
                    if c1 < chunks {
                        let raw = tcgen05_ld_32x32b_x64_raw(tmem_base + c1 * 64);
                        tcgen05_load_wait();
                        if c1 + 1 == chunks {
                            tcgen05_fence_before_thread_sync();
                            if lane_id == 0 {
                                if elect_one_cta {
                                    if accum_stage == 0 {
                                        let _ = mbarrier_arrive(&raw const ACCUM_EMPTY0);
                                    } else {
                                        let _ = mbarrier_arrive(&raw const ACCUM_EMPTY1);
                                    }
                                } else if accum_stage == 0 {
                                    mbarrier_arrive_cluster(leader_accum_empty0_addr);
                                } else {
                                    mbarrier_arrive_cluster(leader_accum_empty1_addr);
                                }
                            }
                        }

                        if lane_id == 0 {
                            cp_async_bulk_wait_group_read(1);
                        }
                        warp::sync_mask(u32::MAX);

                        let mut p = 0usize;
                        #[unroll]
                        while p < 8 {
                            let b = p * 8;
                            SMEM_EPI1[l_base + (p ^ swz_mask)] = pack_u128(
                                cvt_bf16x2_f32(f32::from_bits(raw[b]), f32::from_bits(raw[b + 1])),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 2]),
                                    f32::from_bits(raw[b + 3]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 4]),
                                    f32::from_bits(raw[b + 5]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 6]),
                                    f32::from_bits(raw[b + 7]),
                                ),
                            );
                            p += 1;
                        }

                        fence_proxy_async_shared_cta();
                        warp::sync_mask(u32::MAX);

                        if lane_id == 0 {
                            cp_async_bulk_tensor_2d_s2g(
                                (&raw const SMEM_EPI1[w_base]).cast::<u8>(),
                                c_tma,
                                (col_bf16_start + c1 * 64) as i32,
                                box_row,
                            );
                            cp_async_bulk_commit_group();
                        }
                    } else if lane_id == 0 {
                        cp_async_bulk_wait_group_read(0);
                    }

                    pair += 1;
                }

                epi_tile_iter += 1;
            }
            if lane_id == 0 {
                cp_async_bulk_wait_group_read(0);
            }
        }

        cluster::cluster_sync();
        if warp_id == 0 {
            tcgen05_dealloc_cg2(tmem_addr, 512);
        }
        cluster::cluster_sync();
    }

    /// Lean-verified cooperative 2-CTA (`cta_group::2`) Blackwell GEMM kernel specialized for
    /// compute-bound `8192^3` and `16384^3` shapes (`7`-stage `224 KiB` TMA ring + `2 KiB`
    /// `[16, 16]` TMA `S2G` epilogue + Programmatic Dependent Launch).
    #[expect(
        clippy::collapsible_if,
        reason = "keep warp-uniform branch separate from lane-0 elect to avoid MIR short-circuit join block and preserve 65-register PTX"
    )]
    #[kernel(launch_context = lc)]
    #[cluster_launch(2, 1, 1)]
    #[programmatic_dependent_launch]
    #[launch_bounds(192)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (192, 1, 1),
        requires = (
            k >= 64,
            n == _tiles_n * 128,
            tiles_m >= 32,
            _tiles_n >= 16,
        ),
    )]
    #[verify(
        no_oob_idx(
            SMEM_BUF,
            SMEM_EPI,
            TMEM_ADDR,
            TILE_INFO,
            CLC_RESPONSE,
            TMA_BAR,
            MMA_BAR,
            TILE_READY
        ),
        no_data_race(SMEM_BUF, SMEM_EPI, TMEM_ADDR, TILE_INFO, CLC_RESPONSE),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn gemm_sol_clc_multicast_4_stage_pipeline_large(
        #[grid_constant] a_tma: &TmaDescriptor,
        #[grid_constant] b_tma: &TmaDescriptor,
        #[grid_constant] c_tma: &TmaDescriptor,
        n: u32,
        k: u32,
        tiles_m: u32,
        _tiles_n: u32,
    ) {
        /// Contiguous `224 KiB` (`7 x 16 KiB` `A` + `7 x 16 KiB` `B`), 128-byte aligned SMEM ring.
        /// Written by `TMA_WARP` via 2D TMA multicast and consumed by `MMA_WARP` via `tcgen05.mma`.
        static mut SMEM_BUF: SharedArray<u8, 229376, 128> = SharedArray::UNINIT;

        /// Compact `2 KiB` (`4 x 32` `u128` packets = `4 x 512`B) `128`-byte-aligned TMA `S2G` staging window.
        /// Stages `[16, 16]` `bf16` sub-tiles from `Warps 0..3` with zero `unsafe` blocks in kernel source.
        static mut SMEM_EPI: SharedArray<u128, 128, 128> = SharedArray::UNINIT;

        /// Single 32-bit shared-memory slot holding the base `TMEM` column address allocated by `Warp 0`.
        /// Broadcast to all warps after the initial `cluster_sync()`.
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        /// Eight-slot (`8 x 4` `u32`, `> 7` TMA stages) tile mailbox passing `(tile_m, packed_col, has_work, pad)`
        /// from `TMA_WARP` to `MMA_WARP` and `Warps 0..3` without wrapping at `K = 64` (`k_iters == 1`).
        static mut TILE_INFO: SharedArray<u32, 32, 4> = SharedArray::UNINIT;

        /// Per-stage `mbarrier` array (`7` active stages) signaled when 2-CTA TMA loads complete.
        /// Waited on by `MMA_WARP` before issuing `tcgen05.mma` for that stage.
        static mut TMA_BAR: SharedArray<Barrier, 8, 8> = SharedArray::UNINIT;

        /// Per-stage `mbarrier` array (`7` active stages) signaled by `tcgen05_commit_multicast_cg2`
        /// when `MMA_WARP` finishes consuming a shared-memory stage.
        static mut MMA_BAR: SharedArray<Barrier, 8, 8> = SharedArray::UNINIT;

        /// Accumulator-full barrier for `TMEM` stage `0` (columns `0..256`), signaled after the K-loop.
        /// Waited on by `Warps 0..3` before unloading `TMEM_0`.
        static mut ACCUM_FULL0: Barrier = Barrier::UNINIT;

        /// Accumulator-full barrier for `TMEM` stage `1` (columns `256..512`), signaled after the K-loop.
        /// Waited on by `Warps 0..3` before unloading `TMEM_1`.
        static mut ACCUM_FULL1: Barrier = Barrier::UNINIT;

        /// Accumulator-empty barrier for `TMEM` stage `0` (arrival count `8`: 4 epilogue warps x 2 CTAs).
        /// Signaled by `lane_id == 0` of each epilogue warp after draining `TMEM_0`.
        static mut ACCUM_EMPTY0: Barrier = Barrier::UNINIT;

        /// Accumulator-empty barrier for `TMEM` stage `1` (arrival count `8`: 4 epilogue warps x 2 CTAs).
        /// Signaled by `lane_id == 0` of each epilogue warp after draining `TMEM_1`.
        static mut ACCUM_EMPTY1: Barrier = Barrier::UNINIT;

        /// Eight-slot `mbarrier` array synchronizing the 8-slot `TILE_INFO` descriptor mailbox.
        /// Signaled by `TMA_WARP` once `TILE_INFO[t_slot * 4 .. +3]` is written.
        static mut TILE_READY: SharedArray<Barrier, 8, 8> = SharedArray::UNINIT;

        /// 16-byte (`2 x u64`) response buffer written by `clusterlaunchcontrol.try_cancel`.
        /// Read by `TMA_WARP` after `CLC_BAR` completes to decode the next stolen CTA ID.
        static mut CLC_RESPONSE: SharedArray<u64, 2, 16> = SharedArray::UNINIT;

        /// Hardware barrier tracking completion of the 16-byte multicast CLC `try_cancel` response.
        /// Waited on by `TMA_WARP` before querying `clc_query_is_canceled`.
        static mut CLC_BAR: Barrier = Barrier::UNINIT;

        let _ = lc;
        let num_stages: usize = NUM_SMEM_STAGES;
        let b_smem_offset: usize = B_SMEM_OFFSET;
        let swizzle_g: u32 = 8;

        let tid = thread::threadIdx_x();
        let warp_id = warp::warp_id();
        let lane_id = tid % 32;

        let my_rank = cluster::cluster_ctaidX();
        let self_mask: u16 = 1u16 << my_rank;

        if tid == 0 {
            let mut s = 0usize;
            while s < NUM_SMEM_STAGES {
                mbarrier_init(&raw mut TMA_BAR[s], 1);
                mbarrier_init(&raw mut MMA_BAR[s], 1);
                s += 1;
            }
            mbarrier_init(&raw mut ACCUM_FULL0, 1);
            mbarrier_init(&raw mut ACCUM_FULL1, 1);
            mbarrier_init(&raw mut ACCUM_EMPTY0, 8);
            mbarrier_init(&raw mut ACCUM_EMPTY1, 8);
            let mut ts = 0usize;
            while ts < 8 {
                mbarrier_init(&raw mut TILE_READY[ts], 1);
                ts += 1;
            }
            mbarrier_init(&raw mut CLC_BAR, 1);
            fence_proxy_async_shared_cta();
        }
        cluster::cluster_sync();
        if warp_id == 0 {
            tcgen05_alloc_cg2(&raw mut TMEM_ADDR[0], 512);
        }
        cluster::cluster_sync();
        let tmem_addr = TMEM_ADDR[0];
        let elect_one_cta = my_rank == 0;
        let k_iters = k / 64;

        if warp_id == TMA_WARP {
            if lane_id == 0 {
                cuda_device::grid::dependency::wait();
                let mut stage: usize = 0;
                let mut mma_parity: u32 = 1;
                let mut tile_seq: usize = 0;
                let mut clc_iter: u32 = 0;

                let cluster_base_id = thread::blockIdx_x() - my_rank;
                let mut raw_tile_idx = cluster_base_id / 2;
                let wide_tiles_n = _tiles_n / 2;
                let wide_total = tiles_m * wide_tiles_n;
                #[expect(
                    clippy::manual_div_ceil,
                    reason = "keep branchless (wide_total + 73) / 74 division in Warp 4"
                )]
                let num_waves = (wide_total + (B200_CLUSTER_PAIRS - 1)) / B200_CLUSTER_PAIRS;
                let work_total = num_waves * B200_CLUSTER_PAIRS;
                let num_convert = work_total - wide_total;
                let can_convert = num_convert > 0 && wide_tiles_n >= 7 && num_convert <= tiles_m;
                let (head_cols, full_tiles, total_work) = if can_convert {
                    (wide_tiles_n - 7, wide_total - 7 * num_convert, work_total)
                } else {
                    (wide_tiles_n, wide_total, wide_total)
                };
                let head_tiles = tiles_m * head_cols;
                let resp_ptr = &raw mut CLC_RESPONSE[0];
                let aliased_tma_bar0 = core::ptr::with_exposed_provenance_mut::<Barrier>(
                    (&raw mut TMA_BAR[0]).expose_provenance() & (PEER_BIT_MASK as usize),
                );

                loop {
                    let clc_parity = clc_iter & 1;
                    if raw_tile_idx < total_work {
                        let (tile_m, col_bf16_base, tile_kind) = if raw_tile_idx < head_tiles {
                            let group_tiles = swizzle_g * tiles_m;
                            let group = raw_tile_idx / group_tiles;
                            let in_group = raw_tile_idx % group_tiles;
                            let n_start = group * swizzle_g;
                            let band_w = if swizzle_g < head_cols - n_start {
                                swizzle_g
                            } else {
                                head_cols - n_start
                            };
                            let raw_m = in_group / band_w;
                            let tm = if (group & 1) != 0 {
                                tiles_m - 1 - raw_m
                            } else {
                                raw_m
                            };
                            let tn = n_start + in_group % band_w;
                            (tm, tn * 256, TILE_KIND_N256)
                        } else if raw_tile_idx < full_tiles {
                            let rem = raw_tile_idx - head_tiles;
                            let t = rem / 7;
                            let sub = rem % 7;
                            (t, (head_cols + sub) * 256, TILE_KIND_N256)
                        } else {
                            let tail = raw_tile_idx - full_tiles;
                            let t = (full_tiles - head_tiles) / 7 + (tail / 8);
                            let sub = tail & 7;
                            (t, head_cols * 256 + sub * 224, TILE_KIND_N224)
                        };

                        let packed_col = (col_bf16_base >> 5) | (tile_kind << 30);
                        let t_slot = tile_seq & 7;
                        TILE_INFO[t_slot * 4] = tile_m;
                        TILE_INFO[t_slot * 4 + 1] = packed_col;
                        TILE_INFO[t_slot * 4 + 2] = 1;
                        let _ = mbarrier_arrive(&raw const TILE_READY[t_slot]);
                        tile_seq += 1;

                        let m_offset = (tile_m * 256 + my_rank * 128) as i32;
                        let b_n_offset = if tile_kind == TILE_KIND_N224 {
                            (col_bf16_base + my_rank * 112) as i32
                        } else {
                            (col_bf16_base + my_rank * 128) as i32
                        };
                        let tx_bytes = (A_TILE_BYTES + B_TILE_BYTES_256) * 2;

                        let clc_prefetch_k = k_iters.saturating_sub(4);
                        let mut k_idx: u32 = 0;
                        #[unroll(4)]
                        while k_idx < k_iters {
                            let smem_a_ptr = &raw mut SMEM_BUF[stage * SMEM_STAGE_BYTES];
                            let smem_b_ptr =
                                &raw mut SMEM_BUF[b_smem_offset + stage * SMEM_STAGE_BYTES];
                            let tma_bar_const = &raw const TMA_BAR[stage];
                            let aliased_bar = aliased_tma_bar0.add(stage);
                            let mma_bar_const = &raw const MMA_BAR[stage];

                            while !mbarrier_try_wait_parity_cluster(mma_bar_const, mma_parity) {}

                            if elect_one_cta {
                                let _ = mbarrier_arrive_expect_tx(tma_bar_const, 1, tx_bytes);
                            }
                            let k_base = (k_idx * 64) as i32;
                            cp_async_bulk_tensor_2d_g2s_multicast_cg2(
                                smem_a_ptr,
                                a_tma,
                                k_base,
                                m_offset,
                                aliased_bar,
                                self_mask,
                            );
                            cp_async_bulk_tensor_2d_g2s_multicast_cg2(
                                smem_b_ptr,
                                b_tma,
                                k_base,
                                b_n_offset,
                                aliased_bar,
                                self_mask,
                            );
                            if k_idx == clc_prefetch_k {
                                let _ = mbarrier_arrive_expect_tx(&raw const CLC_BAR, 1, 16);
                                if elect_one_cta {
                                    clc_try_cancel_multicast(
                                        resp_ptr.cast::<u8>(),
                                        &raw mut CLC_BAR,
                                    );
                                }
                            }

                            stage += 1;
                            if stage == num_stages {
                                stage = 0;
                                mma_parity ^= 1;
                            }
                            k_idx += 1;
                        }
                    } else {
                        let _ = mbarrier_arrive_expect_tx(&raw const CLC_BAR, 1, 16);
                        if elect_one_cta {
                            clc_try_cancel_multicast(resp_ptr.cast::<u8>(), &raw mut CLC_BAR);
                        }
                    }

                    while !mbarrier_try_wait_parity_cluster(&raw const CLC_BAR, clc_parity) {}
                    clc_iter += 1;

                    let resp_lo = CLC_RESPONSE[0];
                    let resp_hi = CLC_RESPONSE[1];
                    let is_canceled = clc_query_is_canceled(resp_lo, resp_hi);
                    if is_canceled == 0 {
                        let t_slot = tile_seq & 7;
                        TILE_INFO[t_slot * 4 + 2] = 0;
                        let _ = mbarrier_arrive(&raw const TILE_READY[t_slot]);
                        break;
                    }

                    let first_stolen = clc_query_get_first_ctaid_x(resp_lo, resp_hi);
                    raw_tile_idx = first_stolen / 2;
                }
                cuda_device::grid::dependency::trigger_dependents();
            }
        }

        if warp_id == MMA_WARP {
            if elect_one_cta && lane_id == 0 {
                let mut tile_iter: u32 = 0;
                let mut stage: usize = 0;
                let mut tma_parity: u32 = 0;
                let smem_a_base0 = cvta_generic_to_shared_offset(&raw const SMEM_BUF[0]);
                let smem_b_base0 = smem_a_base0 + b_smem_offset as u64;
                let a_desc0 =
                    build_smem_descriptor(smem_a_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);
                let b_desc0 =
                    build_smem_descriptor(smem_b_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);

                loop {
                    let t_slot = (tile_iter & 7) as usize;
                    let t_parity = (tile_iter >> 3) & 1;
                    while !mbarrier_try_wait_parity(&raw const TILE_READY[t_slot], t_parity) {}

                    let has_work = TILE_INFO[t_slot * 4 + 2];
                    if has_work == 0 {
                        break;
                    }
                    let packed_col = TILE_INFO[t_slot * 4 + 1];
                    let tile_kind = packed_col >> 30;
                    let idesc = if tile_kind == TILE_KIND_N224 {
                        IDESC_224
                    } else {
                        IDESC_256
                    };

                    let accum_stage = tile_iter % NUM_ACCUM_STAGES;
                    let tmem_stage_offset = accum_stage * ACCUM_STAGE_COLS;

                    if tile_iter >= NUM_ACCUM_STAGES {
                        let empty_parity =
                            ((tile_iter - NUM_ACCUM_STAGES) / NUM_ACCUM_STAGES) & 1;
                        if accum_stage == 0 {
                            while !mbarrier_try_wait_parity_cluster(
                                &raw const ACCUM_EMPTY0,
                                empty_parity,
                            ) {}
                        } else {
                            while !mbarrier_try_wait_parity_cluster(
                                &raw const ACCUM_EMPTY1,
                                empty_parity,
                            ) {}
                        }
                        tcgen05_fence_after_thread_sync();
                    }

                    let mut k_idx: u32 = 0;
                    #[unroll(4)]
                    while k_idx < k_iters {
                        let stage_desc_offset = (stage as u64) << 10;
                        let a_desc_s = a_desc0 + stage_desc_offset;
                        let b_desc_s = b_desc0 + stage_desc_offset;
                        let tma_bar_const = &raw const TMA_BAR[stage];
                        let mma_bar_mut = &raw mut MMA_BAR[stage];

                        while !mbarrier_try_wait_parity_cluster(tma_bar_const, tma_parity) {}
                        tcgen05_fence_after_thread_sync();

                        let tmem_dst = tmem_addr + tmem_stage_offset;
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s, b_desc_s, idesc, k_idx > 0);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 2, b_desc_s + 2, idesc, true);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 4, b_desc_s + 4, idesc, true);
                        tcgen05_mma_f16_cg2(tmem_dst, a_desc_s + 6, b_desc_s + 6, idesc, true);

                        tcgen05_commit_multicast_cg2(mma_bar_mut.cast::<u64>(), CTA_MASK_PAIR);

                        stage += 1;
                        if stage == num_stages {
                            stage = 0;
                            tma_parity ^= 1;
                        }
                        k_idx += 1;
                    }

                    if accum_stage == 0 {
                        tcgen05_commit_multicast_cg2(
                            (&raw mut ACCUM_FULL0).cast::<u64>(),
                            CTA_MASK_PAIR,
                        );
                    } else {
                        tcgen05_commit_multicast_cg2(
                            (&raw mut ACCUM_FULL1).cast::<u64>(),
                            CTA_MASK_PAIR,
                        );
                    }

                    tile_iter += 1;
                }
            }

            tcgen05_relinquish_alloc_permit_cg2();
        }

        if warp_id < 4 {
            cuda_device::grid::dependency::wait();
            let mut epi_tile_iter: u32 = 0;
            let leader_accum_empty0_addr = cvta_generic_to_shared_offset(
                cluster::map_shared_rank(&raw const ACCUM_EMPTY0, 0).cast::<u8>(),
            );
            let leader_accum_empty1_addr = cvta_generic_to_shared_offset(
                cluster::map_shared_rank(&raw const ACCUM_EMPTY1, 0).cast::<u8>(),
            );

            let _ = n;
            let is_odd_lane = (lane_id & 1) != 0;
            let is_bit1_lane = (lane_id & 2) != 0;
            let lane_row_in_16 = (lane_id / 4) + (lane_id % 2) * 8;
            let lane_pkt_in_16 = (lane_id / 2) % 2;
            let epi_warp_base = warp_id * 32;
            let epi_lane_slot = (epi_warp_base + lane_row_in_16 * 2 + lane_pkt_in_16) as usize;

            loop {
                let t_slot = (epi_tile_iter & 7) as usize;
                let t_parity = (epi_tile_iter >> 3) & 1;
                while !mbarrier_try_wait_parity(&raw const TILE_READY[t_slot], t_parity) {}

                let has_work = TILE_INFO[t_slot * 4 + 2];
                if has_work == 0 {
                    break;
                }

                let tile_m = TILE_INFO[t_slot * 4];
                let packed_col = TILE_INFO[t_slot * 4 + 1];
                let tile_kind = packed_col >> 30;
                let col_bf16_start = (packed_col & 0x3FFF_FFFF) * 32;

                let accum_stage = epi_tile_iter % NUM_ACCUM_STAGES;
                let tmem_stage_offset = accum_stage * ACCUM_STAGE_COLS;
                let full_parity = (epi_tile_iter / NUM_ACCUM_STAGES) & 1;
                if accum_stage == 0 {
                    while !mbarrier_try_wait_parity_cluster(&raw const ACCUM_FULL0, full_parity) {}
                } else {
                    while !mbarrier_try_wait_parity_cluster(&raw const ACCUM_FULL1, full_parity) {}
                }
                tcgen05_fence_after_thread_sync();

                let tile_row_base = tile_m * 256 + my_rank * 128 + warp_id * 32;

                let mut tmem_row_block = 0u32;
                while tmem_row_block < 2 {
                    let tmem_row = warp_id * 32 + tmem_row_block * 16;
                    let box_row = (tile_row_base + tmem_row_block * 16) as i32;

                    let mut col_chunk = 0u32;
                    #[unroll(never)]
                    while col_chunk < 4 {
                        let col_offset = col_chunk * 64;

                        let regs = tcgen05_ld_16x256b_x8_pure(
                            tmem_addr + tmem_stage_offset + (tmem_row << 16) + col_offset,
                        );
                        tcgen05_load_wait();

                        let max_pairs: usize =
                            if tile_kind == TILE_KIND_N224 && col_chunk == 3 {
                                2
                            } else {
                                4
                            };
                        let mut pair = 0usize;
                        #[unroll]
                        while pair < 4 {
                            if pair < max_pairs {
                                let base = pair * 8;
                                let p0_lo = cvt_bf16x2_f32(regs[base], regs[base + 1]);
                                let p0_hi = cvt_bf16x2_f32(regs[base + 2], regs[base + 3]);
                                let send0 = if is_odd_lane { p0_lo } else { p0_hi };
                                let recv0 = warp::shuffle_xor_sync(u32::MAX, send0, 1);
                                let lo0 = if is_odd_lane { recv0 } else { p0_lo };
                                let hi0 = if is_odd_lane { p0_hi } else { recv0 };

                                let p1_lo = cvt_bf16x2_f32(regs[base + 4], regs[base + 5]);
                                let p1_hi = cvt_bf16x2_f32(regs[base + 6], regs[base + 7]);
                                let send1 = if is_odd_lane { p1_lo } else { p1_hi };
                                let recv1 = warp::shuffle_xor_sync(u32::MAX, send1, 1);
                                let lo1 = if is_odd_lane { recv1 } else { p1_lo };
                                let hi1 = if is_odd_lane { p1_hi } else { recv1 };

                                let send_a = if is_bit1_lane { lo0 } else { lo1 };
                                let send_b = if is_bit1_lane { hi0 } else { hi1 };
                                let recv_a = warp::shuffle_xor_sync(u32::MAX, send_a, 2);
                                let recv_b = warp::shuffle_xor_sync(u32::MAX, send_b, 2);

                                let w0 = if is_bit1_lane { recv_a } else { lo0 };
                                let w1 = if is_bit1_lane { recv_b } else { hi0 };
                                let w2 = if is_bit1_lane { lo1 } else { recv_a };
                                let w3 = if is_bit1_lane { hi1 } else { recv_b };

                                if lane_id == 0 {
                                    cp_async_bulk_wait_group_read(0);
                                }
                                warp::sync_mask(u32::MAX);
                                SMEM_EPI[epi_lane_slot] = pack_u128(w0, w1, w2, w3);
                                fence_proxy_async_shared_cta();
                                warp::sync_mask(u32::MAX);
                                if lane_id == 0 {
                                    cp_async_bulk_tensor_2d_s2g(
                                        (&raw const SMEM_EPI[epi_warp_base as usize]).cast::<u8>(),
                                        c_tma,
                                        (col_bf16_start + col_offset + (pair as u32) * 16) as i32,
                                        box_row,
                                    );
                                    cp_async_bulk_commit_group();
                                }
                            }
                            pair += 1;
                        }

                        col_chunk += 1;
                    }
                    tmem_row_block += 1;
                }

                tcgen05_fence_before_thread_sync();
                if lane_id == 0 {
                    if elect_one_cta {
                        if accum_stage == 0 {
                            let _ = mbarrier_arrive(&raw const ACCUM_EMPTY0);
                        } else {
                            let _ = mbarrier_arrive(&raw const ACCUM_EMPTY1);
                        }
                    } else if accum_stage == 0 {
                        mbarrier_arrive_cluster(leader_accum_empty0_addr);
                    } else {
                        mbarrier_arrive_cluster(leader_accum_empty1_addr);
                    }
                }

                epi_tile_iter += 1;
            }
            if lane_id == 0 {
                cp_async_bulk_wait_group_read(0);
            }
        }

        cluster::cluster_sync();
        if warp_id == 0 {
            tcgen05_dealloc_cg2(tmem_addr, 512);
        }
        cluster::cluster_sync();
    }

    /// Lean-verified persistent 1-CTA (`cta_group::1`) Blackwell GEMM kernel specialized for
    /// epilogue-dominated short-`K` shapes (`K <= 512`: `M128xN256` + `M128xN192` wave-tail
    /// balancing across all `148` B200 SMs), using 1-call `B` TMA (`[64, 256]` / `[64, 192]`),
    /// `32 KiB` double-buffered `SWIZZLE_128B` TMA `S2G`, and Programmatic Dependent Launch.
    #[expect(
        clippy::collapsible_if,
        reason = "keep warp-uniform branch separate from lane-0 elect to avoid MIR short-circuit join block and preserve PTX register layout"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "verified GPU kernel entry passes flat #[grid_constant] TMA descriptors and scalar dimensions"
    )]
    #[kernel(launch_context = lc)]
    #[programmatic_dependent_launch]
    #[launch_bounds(192)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (192, 1, 1),
        requires = (
            k >= 64,
            n == tiles_n * 128,
            tiles_m >= 1,
            tiles_n >= 2,
        ),
    )]
    #[verify(
        no_oob_idx(
            SMEM_A,
            SMEM_B,
            SMEM_EPI0,
            SMEM_EPI1,
            TMEM_ADDR,
            TMA_BAR_A,
            TMA_BAR_B,
            MMA_BAR,
            ACCUM_FULL,
            ACCUM_EMPTY
        ),
        no_data_race(SMEM_A, SMEM_B, SMEM_EPI0, SMEM_EPI1, TMEM_ADDR),
        uniform_barriers,
        tmem_lifecycle
    )]
    pub fn gemm_sol_short_k_m128n256(
        #[grid_constant] a_tma: &TmaDescriptor,
        #[grid_constant] b_tma: &TmaDescriptor,
        #[grid_constant] b_tma_tail: &TmaDescriptor,
        #[grid_constant] c_tma: &TmaDescriptor,
        n: u32,
        k: u32,
        tiles_m: u32,
        tiles_n: u32,
    ) {
        /// Contiguous `64 KiB` (`4 x 16 KiB`), 128-byte aligned `A` TMA ring.
        /// Written by `TMA_WARP` via 2D TMA and consumed by `MMA_WARP` via `tcgen05.mma`.
        static mut SMEM_A: SharedArray<u8, SHORT_A_SMEM_BYTES, 128> = SharedArray::UNINIT;

        /// Contiguous `128 KiB` (`4 x 32 KiB`), 128-byte aligned `B` TMA ring (`[64, 256]` / `[64, 192]`).
        /// Written by `TMA_WARP` via 1-call 2D TMA and consumed by `MMA_WARP` via `tcgen05.mma`.
        static mut SMEM_B: SharedArray<u8, SHORT_B_SMEM_BYTES, 128> = SharedArray::UNINIT;

        /// Even-chunk `16 KiB` (`4 x 256` `u128` packets) `SWIZZLE_128B` TMA `S2G` staging tray 0.
        /// Stages `[64, 32]` `bf16` tiles for chunks `0` and `2` while `SMEM_EPI1` drains in flight.
        static mut SMEM_EPI0: SharedArray<u128, EPI_STAGE_PKTS, 128> = SharedArray::UNINIT;

        /// Odd-chunk `16 KiB` (`4 x 256` `u128` packets) `SWIZZLE_128B` TMA `S2G` staging tray 1.
        /// Stages `[64, 32]` `bf16` tiles for chunks `1` and `3` while `SMEM_EPI0` drains in flight.
        static mut SMEM_EPI1: SharedArray<u128, EPI_STAGE_PKTS, 128> = SharedArray::UNINIT;

        /// Single 32-bit shared-memory slot holding the base `TMEM` column address allocated by `Warp 0`.
        /// Broadcast to all warps after the initial `sync_threads()`.
        static mut TMEM_ADDR: SharedArray<u32, 1, 4> = SharedArray::UNINIT;

        /// Four-stage `mbarrier` array signaling `16 KiB` `A` 2D TMA arrival into `SMEM_A`.
        /// Awaited by `MMA_WARP` before issuing the four `K = 16` `tcgen05.mma` steps.
        static mut TMA_BAR_A: SharedArray<Barrier, SHORT_SMEM_STAGES, 8> = SharedArray::UNINIT;

        /// Four-stage `mbarrier` array signaling `24 KiB` / `32 KiB` `B` 2D TMA arrival into `SMEM_B`.
        /// Awaited by `MMA_WARP` before issuing the four `K = 16` `tcgen05.mma` steps.
        static mut TMA_BAR_B: SharedArray<Barrier, SHORT_SMEM_STAGES, 8> = SharedArray::UNINIT;

        /// Four-stage `mbarrier` array signaling `tcgen05.mma` consumption of stage `s`.
        /// Awaited by `TMA_WARP` before refilling stage `s` on the next ring wrap.
        static mut MMA_BAR: SharedArray<Barrier, SHORT_SMEM_STAGES, 8> = SharedArray::UNINIT;

        /// Two-stage `mbarrier` array signaling `256`-column `TMEM` accumulator completion (`0, 256`).
        /// Committed by `MMA_WARP` and awaited intra-CTA by `Warps 0..3`.
        static mut ACCUM_FULL: SharedArray<Barrier, 2, 8> = SharedArray::UNINIT;

        /// Two-stage `mbarrier` array signaling `256`-column `TMEM` release (`arrival count 4`).
        /// Signaled by `lane_id == 0` of `Warps 0..3` once the final `64`-col `tcgen05.ld` retires.
        static mut ACCUM_EMPTY: SharedArray<Barrier, 2, 8> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x();
        let warp_id = warp::warp_id();
        let lane_id = tid % 32;

        if tid == 0 {
            let mut s = 0usize;
            while s < SHORT_SMEM_STAGES {
                mbarrier_init(&raw mut TMA_BAR_A[s], 1);
                mbarrier_init(&raw mut TMA_BAR_B[s], 1);
                mbarrier_init(&raw mut MMA_BAR[s], 1);
                s += 1;
            }
            let mut a = 0usize;
            while a < 2 {
                mbarrier_init(&raw mut ACCUM_FULL[a], 1);
                mbarrier_init(&raw mut ACCUM_EMPTY[a], 4);
                a += 1;
            }
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_alloc(&raw mut TMEM_ADDR[0], 512);
            tcgen05_relinquish_alloc_permit();
        }
        thread::sync_threads();

        let tmem_addr = TMEM_ADDR[0];
        let k_iters = k / 64;
        let tiles_m128 = tiles_m << 1;
        let wide_tiles_n = tiles_n >> 1;
        let wide_total = tiles_m128 * wide_tiles_n;
        #[expect(
            clippy::manual_div_ceil,
            reason = "keep branchless wave division without checked overflow join in MIR"
        )]
        let num_waves = (wide_total + (B200_SMS - 1)) / B200_SMS;
        let work_total = num_waves * B200_SMS;
        let num_convert = work_total - wide_total;
        let use_tail_n192 =
            num_convert > 0 && wide_tiles_n >= 9 && num_convert <= tiles_m128 * 3;
        let (head_cols, full_tiles, total_work) = if use_tail_n192 {
            (wide_tiles_n - 9, wide_total - 3 * num_convert, work_total)
        } else {
            (wide_tiles_n, wide_total, wide_total)
        };
        let head_tiles = tiles_m128 * head_cols;
        let cta_id = thread::blockIdx_x();
        let grid_ctas = thread::gridDim_x();
        let group_tiles = tiles_m128 << 2;

        if warp_id == TMA_WARP {
            if lane_id == 0 {
                cuda_device::grid::dependency::wait();
                let mut stage: usize = 0;
                let mut mma_parity: u32 = 1;
                let mut raw_tile_idx = cta_id;
                while raw_tile_idx < total_work {
                    let (tm, col_bf16_base, is_n192) = if raw_tile_idx < head_tiles {
                        let (group, in_group) = if tiles_m128 == 32 {
                            (raw_tile_idx >> 7, raw_tile_idx & 127)
                        } else {
                            let g = raw_tile_idx / group_tiles;
                            (g, raw_tile_idx - g * group_tiles)
                        };
                        let n_start = group << 2;
                        let rem_n = head_cols - n_start;
                        let (raw_m, in_band) = if rem_n >= 4 {
                            (in_group >> 2, in_group & 3)
                        } else {
                            (in_group / rem_n, in_group % rem_n)
                        };
                        let m_idx = if (group & 1) != 0 {
                            tiles_m128 - 1 - raw_m
                        } else {
                            raw_m
                        };
                        (m_idx, (n_start + in_band) * 256, false)
                    } else if raw_tile_idx < full_tiles {
                        let rem = raw_tile_idx - head_tiles;
                        let t = rem / 3;
                        let sub = rem - t * 3;
                        let (band, m_idx) = if tiles_m128 == 32 {
                            (t >> 5, t & 31)
                        } else {
                            let b = t / tiles_m128;
                            (b, t - b * tiles_m128)
                        };
                        (m_idx, (head_cols + band * 3 + sub) * 256, false)
                    } else {
                        let tail = raw_tile_idx - full_tiles;
                        let t = (full_tiles - head_tiles) / 3 + (tail >> 2);
                        let sub = tail & 3;
                        let (band, m_idx) = if tiles_m128 == 32 {
                            (t >> 5, t & 31)
                        } else {
                            let b = t / tiles_m128;
                            (b, t - b * tiles_m128)
                        };
                        (m_idx, (head_cols + band * 3) * 256 + sub * 192, true)
                    };

                    let m_offset = (tm * 128) as i32;
                    let n_offset = col_bf16_base as i32;
                    let b_tx_bytes: u32 = if is_n192 { 24_576 } else { 32_768 };

                    let mut k_idx: u32 = 0;
                    #[unroll(3)]
                    while k_idx < k_iters {
                        let smem_a_ptr = &raw mut SMEM_A[stage * SMEM_STAGE_BYTES];
                        let smem_b_ptr = &raw mut SMEM_B[stage * SHORT_B_STAGE_BYTES];
                        let tma_bar_a_const = &raw const TMA_BAR_A[stage];
                        let tma_bar_a_mut = &raw mut TMA_BAR_A[stage];
                        let tma_bar_b_const = &raw const TMA_BAR_B[stage];
                        let tma_bar_b_mut = &raw mut TMA_BAR_B[stage];
                        let mma_bar_const = &raw const MMA_BAR[stage];

                        while !mbarrier_try_wait_parity(mma_bar_const, mma_parity) {}

                        let _ = mbarrier_arrive_expect_tx(tma_bar_a_const, 1, 16_384);
                        let _ = mbarrier_arrive_expect_tx(tma_bar_b_const, 1, b_tx_bytes);
                        let k_base = (k_idx * 64) as i32;
                        cp_async_bulk_tensor_2d_g2s_cta(
                            smem_a_ptr,
                            a_tma,
                            k_base,
                            m_offset,
                            tma_bar_a_mut,
                        );
                        if is_n192 {
                            cp_async_bulk_tensor_2d_g2s_cta(
                                smem_b_ptr,
                                b_tma_tail,
                                k_base,
                                n_offset,
                                tma_bar_b_mut,
                            );
                        } else {
                            cp_async_bulk_tensor_2d_g2s_cta(
                                smem_b_ptr,
                                b_tma,
                                k_base,
                                n_offset,
                                tma_bar_b_mut,
                            );
                        }

                        stage += 1;
                        if stage == SHORT_SMEM_STAGES {
                            stage = 0;
                            mma_parity ^= 1;
                        }
                        k_idx += 1;
                    }
                    raw_tile_idx += grid_ctas;
                }
                cuda_device::grid::dependency::trigger_dependents();
            }
        }

        if warp_id == MMA_WARP {
            if lane_id == 0 {
                let mut tile_iter: u32 = 0;
                let mut stage: usize = 0;
                let mut tma_parity: u32 = 0;
                let smem_a_base0 = cvta_generic_to_shared_offset(&raw const SMEM_A[0]);
                let smem_b_base0 = cvta_generic_to_shared_offset(&raw const SMEM_B[0]);
                let a_desc0 =
                    build_smem_descriptor(smem_a_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);
                let b_desc0 =
                    build_smem_descriptor(smem_b_base0, LBO_BYTES, SBO_BYTES, SWIZZLE_128B);

                let mut raw_tile_idx = cta_id;
                while raw_tile_idx < total_work {
                    let idesc = if raw_tile_idx < full_tiles {
                        SHORT_IDESC_256
                    } else {
                        SHORT_IDESC_192
                    };
                    let accum_stage = (tile_iter & 1) as usize;
                    let tmem_stage_offset = (accum_stage as u32) * 256;

                    if tile_iter >= 2 {
                        let empty_parity = ((tile_iter - 2) >> 1) & 1;
                        while !mbarrier_try_wait_parity(
                            &raw const ACCUM_EMPTY[accum_stage],
                            empty_parity,
                        ) {}
                        tcgen05_fence_after_thread_sync();
                    }

                    let mut k_idx: u32 = 0;
                    #[unroll(3)]
                    while k_idx < k_iters {
                        let a_desc_s = a_desc0 + ((stage as u64) << 10);
                        let b_desc_s = b_desc0 + ((stage as u64) << 11);
                        let tma_bar_a_const = &raw const TMA_BAR_A[stage];
                        let tma_bar_b_const = &raw const TMA_BAR_B[stage];
                        let mma_bar_mut = &raw mut MMA_BAR[stage];

                        while !mbarrier_try_wait_parity(tma_bar_a_const, tma_parity) {}
                        while !mbarrier_try_wait_parity(tma_bar_b_const, tma_parity) {}
                        tcgen05_fence_after_thread_sync();

                        let tmem_dst = tmem_addr + tmem_stage_offset;
                        tcgen05_mma_f16(tmem_dst, a_desc_s, b_desc_s, idesc, k_idx > 0);
                        tcgen05_mma_f16(tmem_dst, a_desc_s + 2, b_desc_s + 2, idesc, true);
                        tcgen05_mma_f16(tmem_dst, a_desc_s + 4, b_desc_s + 4, idesc, true);
                        tcgen05_mma_f16(tmem_dst, a_desc_s + 6, b_desc_s + 6, idesc, true);

                        tcgen05_commit_shared_cluster(mma_bar_mut.cast::<u64>());

                        stage += 1;
                        if stage == SHORT_SMEM_STAGES {
                            stage = 0;
                            tma_parity ^= 1;
                        }
                        k_idx += 1;
                    }

                    tcgen05_commit_shared_cluster(
                        (&raw mut ACCUM_FULL[accum_stage]).cast::<u64>(),
                    );
                    tile_iter += 1;
                    raw_tile_idx += grid_ctas;
                }
            }
        }

        if warp_id < 4 {
            cuda_device::grid::dependency::wait();
            let _ = n;
            let mut epi_tile_iter: u32 = 0;
            let w_base = (warp_id as usize) * EPI_WARP_PKTS;
            let l_base = (tid as usize) * EPI_ROW_PKTS;
            let swz_mask = (lane_id % 8) as usize;
            let t_row = warp_id * 32;

            let mut raw_tile_idx = cta_id;
            while raw_tile_idx < total_work {
                let (tm, col_bf16_base, chunks) = if raw_tile_idx < head_tiles {
                    let (group, in_group) = if tiles_m128 == 32 {
                        (raw_tile_idx >> 7, raw_tile_idx & 127)
                    } else {
                        let g = raw_tile_idx / group_tiles;
                        (g, raw_tile_idx - g * group_tiles)
                    };
                    let n_start = group << 2;
                    let rem_n = head_cols - n_start;
                    let (raw_m, in_band) = if rem_n >= 4 {
                        (in_group >> 2, in_group & 3)
                    } else {
                        (in_group / rem_n, in_group % rem_n)
                    };
                    let m_idx = if (group & 1) != 0 {
                        tiles_m128 - 1 - raw_m
                    } else {
                        raw_m
                    };
                    (m_idx, (n_start + in_band) * 256, 4u32)
                } else if raw_tile_idx < full_tiles {
                    let rem = raw_tile_idx - head_tiles;
                    let t = rem / 3;
                    let sub = rem - t * 3;
                    let (band, m_idx) = if tiles_m128 == 32 {
                        (t >> 5, t & 31)
                    } else {
                        let b = t / tiles_m128;
                        (b, t - b * tiles_m128)
                    };
                    (m_idx, (head_cols + band * 3 + sub) * 256, 4u32)
                } else {
                    let tail = raw_tile_idx - full_tiles;
                    let t = (full_tiles - head_tiles) / 3 + (tail >> 2);
                    let sub = tail & 3;
                    let (band, m_idx) = if tiles_m128 == 32 {
                        (t >> 5, t & 31)
                    } else {
                        let b = t / tiles_m128;
                        (b, t - b * tiles_m128)
                    };
                    (m_idx, (head_cols + band * 3) * 256 + sub * 192, 3u32)
                };

                let accum_stage = (epi_tile_iter & 1) as usize;
                let tmem_stage_offset = (accum_stage as u32) * 256;
                let full_parity = (epi_tile_iter >> 1) & 1;
                while !mbarrier_try_wait_parity(&raw const ACCUM_FULL[accum_stage], full_parity) {}
                tcgen05_fence_after_thread_sync();

                let box_row = (tm * 128 + t_row) as i32;
                let tmem_base = tmem_addr + tmem_stage_offset + (t_row << 16);

                let mut pair = 0u32;
                #[unroll]
                while pair < 2 {
                    let c0 = pair * 2;
                    {
                        let raw = tcgen05_ld_32x32b_x64_raw(tmem_base + c0 * 64);
                        tcgen05_load_wait();
                        if c0 + 1 == chunks {
                            tcgen05_fence_before_thread_sync();
                            if lane_id == 0 {
                                let _ = mbarrier_arrive(&raw const ACCUM_EMPTY[accum_stage]);
                            }
                        }

                        if lane_id == 0 {
                            cp_async_bulk_wait_group_read(1);
                        }
                        warp::sync_mask(u32::MAX);

                        let mut p = 0usize;
                        #[unroll]
                        while p < 8 {
                            let b = p * 8;
                            SMEM_EPI0[l_base + (p ^ swz_mask)] = pack_u128(
                                cvt_bf16x2_f32(f32::from_bits(raw[b]), f32::from_bits(raw[b + 1])),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 2]),
                                    f32::from_bits(raw[b + 3]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 4]),
                                    f32::from_bits(raw[b + 5]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 6]),
                                    f32::from_bits(raw[b + 7]),
                                ),
                            );
                            p += 1;
                        }

                        fence_proxy_async_shared_cta();
                        warp::sync_mask(u32::MAX);

                        if lane_id == 0 {
                            cp_async_bulk_tensor_2d_s2g(
                                (&raw const SMEM_EPI0[w_base]).cast::<u8>(),
                                c_tma,
                                (col_bf16_base + c0 * 64) as i32,
                                box_row,
                            );
                            cp_async_bulk_commit_group();
                        }
                    }

                    let c1 = pair * 2 + 1;
                    if c1 < chunks {
                        let raw = tcgen05_ld_32x32b_x64_raw(tmem_base + c1 * 64);
                        tcgen05_load_wait();
                        if c1 + 1 == chunks {
                            tcgen05_fence_before_thread_sync();
                            if lane_id == 0 {
                                let _ = mbarrier_arrive(&raw const ACCUM_EMPTY[accum_stage]);
                            }
                        }

                        if lane_id == 0 {
                            cp_async_bulk_wait_group_read(1);
                        }
                        warp::sync_mask(u32::MAX);

                        let mut p = 0usize;
                        #[unroll]
                        while p < 8 {
                            let b = p * 8;
                            SMEM_EPI1[l_base + (p ^ swz_mask)] = pack_u128(
                                cvt_bf16x2_f32(f32::from_bits(raw[b]), f32::from_bits(raw[b + 1])),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 2]),
                                    f32::from_bits(raw[b + 3]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 4]),
                                    f32::from_bits(raw[b + 5]),
                                ),
                                cvt_bf16x2_f32(
                                    f32::from_bits(raw[b + 6]),
                                    f32::from_bits(raw[b + 7]),
                                ),
                            );
                            p += 1;
                        }

                        fence_proxy_async_shared_cta();
                        warp::sync_mask(u32::MAX);

                        if lane_id == 0 {
                            cp_async_bulk_tensor_2d_s2g(
                                (&raw const SMEM_EPI1[w_base]).cast::<u8>(),
                                c_tma,
                                (col_bf16_base + c1 * 64) as i32,
                                box_row,
                            );
                            cp_async_bulk_commit_group();
                        }
                    } else if lane_id == 0 {
                        cp_async_bulk_wait_group_read(0);
                    }

                    pair += 1;
                }

                epi_tile_iter += 1;
                raw_tile_idx += grid_ctas;
            }
            if lane_id == 0 {
                cp_async_bulk_wait_group_read(0);
            }
        }

        thread::sync_threads();
        if warp_id == 0 {
            tcgen05_dealloc(tmem_addr, 512);
        }
    }
}
