/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Line-by-line `PostMem2Reg` `dialect-mir` -> `CudaOxide.Mir.Program.MirFunc` transcriber.
//!
//! Translates basic blocks, block arguments, integer/boolean SSA operations, pointer
//! offsets, loads, stores, assertions, `mbarrier`/TMA bulk copies, `cvta` SMEM
//! descriptors, Blackwell `tcgen05` / `TMEM` operations, and terminators 1-to-1
//! into Lean without any indexing-pattern recognizers in Rust.

use std::collections::{BTreeSet, HashMap, HashSet};

use dialect_mir::attributes::CompilerResultBundleAttr;
use dialect_mir::types::{
    MirArrayType, MirDisjointSliceType, MirEnumType, MirPointerKind, MirPtrType, MirSliceType,
    MirStructType, MirTupleType, MirUnionType,
};
use dialect_nvvm::ops::{
    ClusterBarrierModeAttr, ClusterBarrierOp,
    atomic::{
        AtomicScope as NvvmAtomicScope, NvvmAtomicCmpxchgOp, NvvmAtomicLoadOp,
        NvvmAtomicOpInterface, NvvmAtomicRmwOp, NvvmAtomicStoreOp,
    },
};
use pliron::{
    basic_block::BasicBlock,
    builtin::types::IntegerType,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use super::{
    TranslatedFunction,
    ir_utils::{
        BlockGraph, attribute_field_index, decode_int_constant, int_attr_u64,
        is_mbarrier_shared_alloc, mir_type_elem_bytes, op_name, parse_tcgen05_cp_shape,
        parse_tcgen05_ld_shape, parse_tcgen05_st_shape, ptr_pointee_elem_bytes,
        shared_alloc_elem_bytes,
    },
};
use crate::{
    ExportError, reject,
    spec::{KernelVerificationSpec, get_string_attr},
    symbol_name,
};

/// Parameter kind in a transcribed [`MirProgramData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirParamKind {
    /// Scalar unsigned integer parameter of `width` bits (`0` for float/opaque).
    Scalar(u32),
    /// Slice parameter `&[T]` (`false`) or `&mut [T]` (`true`).
    Slice(bool),
    /// Host-partitioned `DisjointSlice<T>` parameter.
    DisjointSlice,
}

/// Hardware PTX synchronization scope transcribed 1-to-1 into `CudaOxide.Mir.Program.AtomicScope`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirAtomicScope {
    /// Intra-CTA scope (`.cta` / `BlockAtomic*`).
    Block,
    /// Device-wide GPU scope (`.gpu` / `DeviceAtomic*`).
    Device,
    /// System-wide GPU + host scope (`.sys` / `SystemAtomic*` / `core::sync::atomic::*`).
    System,
}

impl MirAtomicScope {
    /// Convert a `dialect-nvvm` [`NvvmAtomicScope`] attribute into [`MirAtomicScope`].
    fn from_nvvm(sc: &NvvmAtomicScope) -> Self {
        match sc {
            NvvmAtomicScope::Block => Self::Block,
            NvvmAtomicScope::Device => Self::Device,
            NvvmAtomicScope::System => Self::System,
        }
    }

    /// Return the Lean constructor name (`block`, `device`, or `system`).
    pub fn lean_name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Device => "device",
            Self::System => "system",
        }
    }
}

/// Memory-consistency scope and ordering qualifier on `mbarrier_try_wait*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirWaitKind {
    /// `.acquire.cta`.
    CtaAcquire,
    /// `.acquire.cluster`.
    ClusterAcquire,
    /// `.relaxed.cluster`.
    ClusterRelaxed,
}

/// Control-flow-only hardware instruction transcribed 1-to-1 into `Stmt.cfgNote`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirCfgNote {
    /// `mbarrier_init(&BAR, count_var)`.
    MbarInit(usize, usize),
    /// `mbarrier_inval(&BAR)`.
    MbarInval(usize),
    /// `fence_proxy_async_shared_cta()`.
    ProxyFenceAsyncShared,
    /// `cp_async_bulk_commit_group()`.
    TmaCommitGroup,
    /// `cp_async_bulk_wait_group_read(max_pending_var)`.
    TmaWaitGroupRead(usize),
    /// `grid::dependency::wait()`.
    GridDepWait,
    /// `grid::dependency::trigger_dependents()`.
    GridDepTrigger,
    /// Unclaimed global-memory load/store or TMA descriptor access.
    UnverifiedGlobalAccess,
    /// `tcgen05_relinquish_alloc_permit*`.
    TmemRelinquishPermit(bool),
    /// `tcgen05_commit*(&BAR)` (`(bar_id, is_cg2, is_multicast)`).
    TmemCommit(usize, bool, bool),
    /// `tcgen05_load_wait()`.
    TmemLoadWait,
    /// Consumer read of register produced by `tcgen05_ld` site `ld_id`.
    TmemLoadUse(usize),
    /// `tcgen05_st_*` (`drains_loads = true` when consuming unretired `tcgen05_ld` results).
    TmemStore(bool),
    /// `tcgen05_store_wait()` retiring `tcgen05_st_*` (and transitively `retired_ld_ids`).
    TmemStoreWait(Vec<usize>),
    /// `tcgen05_fence_before_thread_sync()`.
    TmemFenceBeforeSync,
    /// `tcgen05_fence_after_thread_sync()`.
    TmemFenceAfterSync,
    /// Synchronous warp collective (`vote_sync_*`, `redux_sync_*`, `match_*_sync`) with `mask_var`.
    WarpVoteSync(usize),
    /// Cluster barrier arrival (`is_relaxed`).
    ClusterArrive(bool),
    /// Cluster barrier wait.
    ClusterWait,
    /// Hardware `elect.sync` with `mask_var`.
    WarpElect(usize),
    /// Named CTA barrier `barrier.cta.sync{.aligned}` `(bar_id, count_var, aligned)`.
    NamedBarrier(u64, usize, bool),
    /// Multicast CTA mask `mask_var`.
    MulticastMask(usize),
    /// Peer-CTA `mbarrier_arrive_cluster` `(bar_id, addr_var)`.
    MbarClusterAddr(usize, usize),
    /// `cp.async.commit_group`.
    CpAsyncCommitGroup,
    /// `cp.async.wait_group(max_pending_var)`.
    CpAsyncWaitGroup(usize),
}

/// Transcribed `Rhs` of a `Stmt.assign` in `CudaOxide.Mir.Program`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirRhs {
    /// Alias / copy of `src` SSA variable.
    Copy(usize),
    /// Unsigned integer literal `(width, value)`.
    ConstInt(u32, u128),
    /// Boolean literal.
    ConstBool(bool),
    /// Hardware special register name (`"tidX"`, `"tidY"`, `"ctaidX"`, ...).
    Sreg(&'static str),
    /// 64-bit 1D global thread index (`thread::index_1d`).
    Index1D,
    /// Packed 2D `u32` coordinates `((row as u64) << 32) + (col as u64)` (`thread::coords_2d_u32`).
    Coord2DU32,
    /// Base pointer of slice parameter `param`.
    SlicePtr(usize),
    /// Element length of slice parameter `param`.
    SliceLen(usize),
    /// Base pointer of `SharedArray` `shared_id`.
    SharedBase(usize),
    /// Cross-CTA DSMEM pointer `cluster::map_shared_rank(ptr_var, rank_var)`.
    MapSharedRank(usize, usize),
    /// Unsigned `width`-bit binary operator `(op_lean_name, width, lhs, rhs)`.
    BinOp(&'static str, u32, usize, usize),
    /// Unsigned `width`-bit overflow boolean `(op_lean_name, width, lhs, rhs)`.
    CheckedOvf(&'static str, u32, usize, usize),
    /// Unsigned integer comparison `(op_lean_name, lhs, rhs)`.
    CmpOp(&'static str, usize, usize),
    /// Boolean negation `!src`.
    NotBool(usize),
    /// Unsigned integer width cast `(dst_width, src)`.
    IntCast(u32, usize),
    /// Pointer element offset `base + idx`.
    PtrOffset(usize, usize),
    /// Memory load `*ptr` with optional post-`barrier.cta.sync` epoch.
    Load(usize, Option<u64>),
    /// `mbarrier_try_wait*(&BAR[slot], parity)` poll on `(bar_id, slot_var, parity_var, wait_kind)`.
    MbarTryWait(usize, usize, usize, MirWaitKind),
    /// `.shared::cta` byte offset `cvta_generic_to_shared_offset(ptr_var)`.
    CvtaShared(usize),
    /// 64-bit `tcgen05` shared-memory matrix descriptor `nvvm.tcgen05_smem_descriptor`
    /// packing `(addr_var, lbo_var, sbo_var, base_var, mode_var, swizzle_var)` 1-to-1.
    Tcgen05SmemDesc(usize, usize, usize, usize, usize, usize),
    /// Load base `TMEM` handle from shared-memory slot `ptr_var`.
    LoadTmemBase(usize, Option<u64>),
    /// Result-producing atomic memory access `(is_write, scope, ptr_var, opaque_id, uint_width)`.
    AtomicOp(bool, MirAtomicScope, usize, usize, u32),
    /// Arbitrary `width`-bit unsigned integer produced by an opaque operation `(var_id, width)`.
    OpaqueUint(usize, u32),
    /// `width`-bit unsigned integer whose CTA-uniformity follows `src` (`(var_id, width, src)`).
    CtaUint1(usize, u32, usize),
    /// Zero-operand CTA-uniform constant (`mir.float_constant`).
    CtaConst,
    /// Single-operand pure combinational / CTA-query op (`clc_query_is_canceled`).
    CtaUnary(usize),
    /// Two-operand pure combinational non-index op (floating-point comparison).
    CtaBin(usize, usize),
    /// Hardware `elect.sync` warp-leader predicate.
    WarpElectPred,
    /// Non-index float or aggregate value.
    OpaqueVal,
}

/// Transcribed statement inside a [`MirBlockData`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirStmt {
    /// SSA variable assignment `dst = rhs`.
    Assign(usize, MirRhs),
    /// Memory store `*ptr = val` (`is_cp_async = true` for `cp.async.*`).
    Store(usize, usize, bool),
    /// Atomic memory store `(scope, ptr_var, val_var)`.
    AtomicStore(MirAtomicScope, usize, usize),
    /// Assertion `mir.assert(cond)` with deterministic `assert_id`.
    AssertCond(usize, usize),
    /// CTA-wide `thread::sync_threads()` (`nvvm.barrier0`).
    SyncThreads,
    /// Cluster-wide `cluster::cluster_sync()` (`from_barrier_wait = true` for `barrier.cluster.wait`).
    ClusterSync(bool),
    /// Intra-warp `warp::sync_mask(mask_var)` (`nvvm.bar_warp_sync`).
    SyncWarp(usize),
    /// Bounds-checked slot reference on a `SharedArray<Barrier, N>` pointer `ptr_var`.
    BarrierSlotCheck(usize),
    /// Asynchronous TMA `S2G` shared-memory source read `cp_async_bulk_tensor_*_s2g(ptr_var, ...)`.
    TmaCopyS2G(usize),
    /// Bounds-checked peer CTA rank (`rank < clusterDimX`) on `cluster::map_shared_rank*`.
    ClusterRankCheck(usize),
    /// Plain arrival `mbarrier_arrive*(&BAR[slot])` on `(bar_id, slot_var, is_release, is_cluster)`.
    MbarArrive(usize, usize, bool, bool),
    /// Byte-counted `mbarrier_arrive_expect_tx*(&BAR[slot], count, tx_bytes_var)` on `(bar_id, slot_var, tx_var, is_cluster)`.
    MbarArriveExpectTx(usize, usize, usize, bool),
    /// 1-to-1 TMA copy `cp_async_bulk_tensor_*_g2s(ptr_var, bar_id, slot_var, is_cg2, is_multicast)`.
    TmaCopyG2S(usize, usize, usize, bool, bool),
    /// 1-to-1 16-byte CLC `clc_try_cancel*(ptr_var, bar_id, slot_var, is_multicast)`.
    ClcTryCancel(usize, usize, usize, bool),
    /// Warp-collective `tcgen05_alloc*(ptr_var, cols_var, is_cg2)`.
    TmemAlloc(usize, usize, bool),
    /// Warp-collective `tcgen05_dealloc*(addr_var, cols_var, is_cg2)`.
    TmemDealloc(usize, usize, bool),
    /// Asynchronous `tcgen05_mma*(tmem_var, idesc_var, desc_vars, is_cg2)`.
    Tcgen05Mma(usize, usize, Vec<usize>, bool),
    /// Asynchronous `tcgen05_cp*(tmem_var, desc_var, height_lanes, width_cols, is_cg2)`.
    Tcgen05Cp(usize, usize, u64, u64, bool),
    /// Warp-restricted `tcgen05_ld*(ld_id, tmem_var, height_lanes, width_cols)`.
    Tcgen05Ld(usize, usize, u64, u64),
    /// Blackwell `TMEM` access `(tmem_var, height_lanes, width_cols, warp_restricted)`.
    TmemAccess(usize, u64, u64, bool),
    /// Control-flow-only instruction (`mbarInit`, `proxyFence`, `tmemCommit`, `gridDep*`, etc.).
    CfgNote(MirCfgNote),
}

/// Transcribed terminator ending a [`MirBlockData`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirTerminator {
    /// `mir.return`.
    Ret,
    /// `mir.unreachable`.
    Unreachable,
    /// `mir.goto target(args)`.
    Goto(usize, Vec<usize>),
    /// `mir.cond_br cond ? then_blk(then_args) : else_blk(else_args)`.
    CondBr(usize, usize, Vec<usize>, usize, Vec<usize>),
}

/// One transcribed basic block in [`MirProgramData`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirBlockData {
    /// Formal `(var_id, bit_width)` block arguments.
    pub args: Vec<(usize, u32)>,
    /// True when targeted by at least one cyclic backedge (`dst <= src` in RPO).
    pub is_loop_header: bool,
    /// Sequential statements inside this block.
    pub stmts: Vec<MirStmt>,
    /// Block-ending terminator.
    pub term: MirTerminator,
}

/// Complete 1-to-1 `MirFunc` transcription (`ControlFlowCfg` is derived inside Lean 4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirProgramData {
    /// Entry parameter kinds.
    pub params: Vec<MirParamKind>,
    /// Static `SharedArray` `(short_name, size, elem_bytes)` declarations.
    pub shared_decls: Vec<(String, u64, u64)>,
    /// Static `Barrier` (`mbarrier`) declaration count.
    pub num_barriers: usize,
    /// `SharedArray` IDs proved race-free (`no_data_race`).
    pub race_free_shared: Vec<usize>,
    /// RPO-ordered basic blocks (`0` is the entry block).
    pub blocks: Vec<MirBlockData>,
    /// `(assert_id, op_ptr)` pairs for `mir.assert` checks guarding verified `no_oob_idx` accesses.
    pub candidate_asserts: Vec<(usize, Ptr<Operation>)>,
    /// True when at least one `cluster::map_shared_rank*` (`Stmt.clusterRankCheck`) was emitted.
    pub has_cluster_rank_checks: bool,
}

/// Return true when `ty` is an unsigned integer type (`8`, `16`, `32`, `64`), `1` for `i1`, or `0` otherwise.
fn mir_uint_width(ctx: &Context, ty: TypeHandle) -> u32 {
    let ty_ref = ty.deref(ctx);
    let Some(int_ty) = ty_ref.downcast_ref::<IntegerType>() else {
        return 0;
    };
    if int_ty.width() == 1 {
        1
    } else if int_ty.is_unsigned() {
        int_ty.width()
    } else {
        0
    }
}

/// Return true when `opid` is a pure, total, per-lane NVVM scalar or packed ALU,
/// math, conversion, dot-product, or byte-permute operation with zero memory,
/// barrier, pointer, or warp-convergence side effects.
fn is_pure_nvvm_value_op(opid: &str) -> bool {
    opid.starts_with("nvvm.cvt_")
        || matches!(
            opid,
            "nvvm.scalar_arithmetic"
                | "nvvm.scalar_math"
                | "nvvm.scalar_conversion"
                | "nvvm.extended_minmax"
                | "nvvm.prmt"
                | "nvvm.dp2a_s32"
                | "nvvm.dp2a_u32"
                | "nvvm.dp4a_s32"
                | "nvvm.dp4a_u32"
                | "nvvm.max_relu_s16x2"
                | "nvvm.max_relu_s32"
                | "nvvm.max_s16x2"
                | "nvvm.max_u16x2"
                | "nvvm.min_relu_s16x2"
                | "nvvm.min_relu_s32"
                | "nvvm.min_s16x2"
                | "nvvm.min_u16x2"
                | "nvvm.abs_bf16x2"
                | "nvvm.abs_f16x2"
                | "nvvm.neg_bf16x2"
                | "nvvm.neg_f16x2"
                | "nvvm.add_bf16x2"
                | "nvvm.add_f16x2"
                | "nvvm.add_f32x2"
                | "nvvm.add_ftz_f32x2"
                | "nvvm.sub_bf16x2"
                | "nvvm.sub_f16x2"
                | "nvvm.sub_f32x2"
                | "nvvm.sub_ftz_f32x2"
                | "nvvm.mul_bf16x2"
                | "nvvm.mul_f16x2"
                | "nvvm.mul_f32x2"
                | "nvvm.mul_ftz_f32x2"
                | "nvvm.max_bf16x2"
                | "nvvm.max_f16x2"
                | "nvvm.min_bf16x2"
                | "nvvm.min_f16x2"
                | "nvvm.fma_bf16x2"
                | "nvvm.fma_f16x2"
                | "nvvm.fma_f32x2"
                | "nvvm.fma_ftz_f16x2"
                | "nvvm.fma_ftz_f32x2"
                | "nvvm.fma_ftz_relu_f16x2"
                | "nvvm.fma_ftz_sat_f16x2"
                | "nvvm.fma_relu_bf16x2"
                | "nvvm.fma_relu_f16x2"
                | "nvvm.fma_sat_f16x2"
        )
}

/// Minimal syntactic provenance tag tracked solely to expand `extract_field` on slice
/// parameters, detect escaping pointers, pair `mir.assert` checks, and wire hardware
/// `Barrier` / `TMEM` / SMEM descriptor handles into `ControlFlowCfg` and `MirFunc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalTag {
    /// Entry slice parameter `p` (verified when `true`, unverified when `false`).
    SliceParam(usize, bool),
    /// Verified slice base or element pointer on `p`.
    GlobalPtr(usize),
    /// Unverified global/stack/view pointer (`MatrixView32`, `Tile2dMut`, `mir.alloca`).
    UnverifiedPtr,
    /// `SharedArray` base or element pointer on `shared_id` of `size`.
    SharedPtr(usize, u64),
    /// Distributed Shared Memory (`map_shared_rank`) pointer into peer `shared_id` of `size`.
    DsmemSharedPtr(usize, u64),
    /// Static 64-bit hardware `Barrier` or `SharedArray<Barrier, N>` pointer.
    BarrierPtr {
        /// Barrier group index in `barrier_decls`.
        bar_id: usize,
        /// `Some((shared_id, size))` when backed by `SharedArray<Barrier, N>`, `None` for scalar `Barrier`.
        shared_opt: Option<(usize, u64)>,
    },
    /// 64-bit cluster-shared barrier byte address produced by `cvta` on `map_shared_rank(&BAR, rank)`.
    ClusterBarrierAddr {
        /// Barrier group index in `barrier_decls`.
        bar_id: usize,
        /// `Some((shared_id, size))` when backed by `SharedArray<Barrier, N>`, `None` for scalar `Barrier`.
        shared_opt: Option<(usize, u64)>,
    },
    /// `.shared::cta` byte offset or 64-bit `tcgen05` SMEM descriptor backed by `shared_id`.
    SmemDescSource(usize),
    /// Allocated Blackwell `TMEM` address handle.
    TmemAddr,
    /// Register returned by `nvvm.tcgen05_ld_*` awaiting `tcgen05_load_wait()`.
    TmemLoadedReg(usize),
    /// Single-field scalar wrapper parameter (`Uniform<u32>`, `ThreadIndex`) carrying `src_var`.
    ScalarWrapper(usize),
    /// `thread::index_1d()` wrapper struct carrying the 64-bit global index in field `0`.
    Index1DWrapper(usize),
    /// Thread-local stack slot (`mir.alloca`).
    StackSlot,
    /// Join of incompatible pointer origins across predecessors; fails closed on load/store/call.
    ConflictingPtr,
}

/// Join `incoming` into `dst`'s provenance tag, saturating to [`LocalTag::ConflictingPtr`]
/// whenever two control-flow predecessors disagree on a pointer's origin.
fn merge_local_tag(tags: &mut HashMap<Value, LocalTag>, dst: Value, incoming: LocalTag) {
    match tags.get(&dst).copied() {
        None => {
            tags.insert(dst, incoming);
        }
        Some(cur) if cur == incoming => {}
        Some(_) => {
            tags.insert(dst, LocalTag::ConflictingPtr);
        }
    }
}

/// Sparse per-field entry tracked in Step 6: `(Lean var id, optional LocalTag)`.
type SparseFieldEntry = Option<(usize, Option<LocalTag>)>;

/// Remove trailing `None` entries from a canonical sparse field vector.
fn trim_trailing_none<T>(fields: &mut Vec<Option<T>>) {
    while matches!(fields.last(), Some(None)) {
        fields.pop();
    }
}

/// Extract the pointee type of a `MirPtrType`, or `None` for non-pointer types.
fn ptr_pointee_type(ctx: &Context, ty: TypeHandle) -> Option<TypeHandle> {
    ty.deref(ctx)
        .downcast_ref::<MirPtrType>()
        .map(|p| p.pointee)
}

/// Return the child field list of a disjoint product aggregate (`struct` or `tuple`), if any.
fn product_fields(ctx: &Context, ty: TypeHandle) -> Option<Vec<TypeHandle>> {
    let r = ty.deref(ctx);
    r.downcast_ref::<MirStructType>()
        .map(|s| s.field_types.clone())
        .or_else(|| r.downcast_ref::<MirTupleType>().map(|t| t.types.clone()))
}

/// Return `true` when `ty` is a disjoint product aggregate (`struct` or `tuple`).
fn is_disjoint_product_type(ctx: &Context, ty: TypeHandle) -> bool {
    product_fields(ctx, ty).is_some()
}

/// Return `true` when `ty` is any composite aggregate (`struct`, `tuple`, `array`, `union`, `enum`).
fn is_composite_aggregate(ctx: &Context, ty: TypeHandle) -> bool {
    let r = ty.deref(ctx);
    product_fields(ctx, ty).is_some()
        || r.downcast_ref::<MirArrayType>().is_some()
        || r.downcast_ref::<MirUnionType>().is_some()
        || r.downcast_ref::<MirEnumType>().is_some()
}

/// Return `true` when `ty` is structurally zero-sized (e.g., `PhantomData`, `()`, `[T; 0]`).
fn is_zero_sized(ctx: &Context, ty: TypeHandle) -> bool {
    if let Some(fs) = product_fields(ctx, ty) {
        fs.iter().all(|&f| is_zero_sized(ctx, f))
    } else if let Some(at) = ty.deref(ctx).downcast_ref::<MirArrayType>() {
        at.size == 0 || is_zero_sized(ctx, at.element_ty)
    } else {
        false
    }
}

/// Return `true` unless `ty` has a single non-ZST scalar leaf at field 0 (or is non-aggregate).
fn is_multi_field_aggregate(ctx: &Context, ty: TypeHandle) -> bool {
    if let Some(fs) = product_fields(ctx, ty) {
        fs.is_empty()
            || is_zero_sized(ctx, fs[0])
            || is_multi_field_aggregate(ctx, fs[0])
            || fs[1..].iter().any(|&f| !is_zero_sized(ctx, f))
    } else if let Some(at) = ty.deref(ctx).downcast_ref::<MirArrayType>() {
        at.size != 1
            || is_zero_sized(ctx, at.element_ty)
            || is_multi_field_aggregate(ctx, at.element_ty)
    } else {
        let r = ty.deref(ctx);
        r.downcast_ref::<MirUnionType>().is_some() || r.downcast_ref::<MirEnumType>().is_some()
    }
}

/// Look up a single non-multi-field entry from `alloca_map` through a direct `mir.alloca` root or
/// disjoint `mir.field_addr` pointer (skipping any `non_disjoint` slot).
fn lookup_direct_stack_field<T: Copy>(
    ctx: &Context,
    ptr_v: Value,
    stack_root_ptrs: &HashMap<Value, Value>,
    stack_field_ptrs: &HashMap<Value, (Value, usize)>,
    non_disjoint: &HashSet<Value>,
    alloca_map: &HashMap<Value, Vec<Option<T>>>,
) -> Option<T> {
    let pt = ptr_pointee_type(ctx, ptr_v.get_type(ctx))?;
    if is_multi_field_aggregate(ctx, pt) {
        return None;
    }
    if let Some(&(a, fi)) = stack_field_ptrs.get(&ptr_v) {
        (!non_disjoint.contains(&a))
            .then(|| alloca_map.get(&a)?.get(fi).copied().flatten())
            .flatten()
    } else if let Some(&r) = stack_root_ptrs.get(&ptr_v) {
        (!non_disjoint.contains(&r))
            .then(|| alloca_map.get(&r)?.first().copied().flatten())
            .flatten()
    } else {
        None
    }
}

/// Return `true` when `op` carries `mir.compiler_result_bundle = true`.
fn is_compiler_result_bundle(op: &Operation) -> bool {
    op.attributes.0.iter().any(|(_, a)| {
        matches!(
            a.downcast_ref::<CompilerResultBundleAttr>(),
            Some(CompilerResultBundleAttr(true))
        )
    })
}

/// Collect all CFG `(dest_block_arg, incoming_value)` edges across reachable blocks.
fn collect_cfg_edges(ctx: &Context, graph: &BlockGraph, rpo_old: &[usize]) -> Vec<(Value, Value)> {
    let mut edges = Vec::new();
    for &ob in rpo_old {
        for op_ptr in graph.blocks[ob].iter(ctx) {
            let (on, op) = (op_name(ctx, op_ptr), op_ptr.deref(ctx));
            if on == "mir.goto" && op.get_num_successors() == 1 {
                let dst = op.get_successor(0).deref(ctx);
                for (i, v) in op.operands().enumerate().take(dst.get_num_arguments()) {
                    edges.push((dst.get_argument(i), v));
                }
            } else if on == "mir.cond_br" && op.get_num_successors() == 2 {
                let (d0, d1) = (
                    op.get_successor(0).deref(ctx),
                    op.get_successor(1).deref(ctx),
                );
                let n0 = d0.get_num_arguments();
                for i in 0..n0.min(op.get_num_operands().saturating_sub(1)) {
                    edges.push((d0.get_argument(i), op.get_operand(1 + i)));
                }
                for i in 0..d1
                    .get_num_arguments()
                    .min(op.get_num_operands().saturating_sub(1 + n0))
                {
                    edges.push((d1.get_argument(i), op.get_operand(1 + n0 + i)));
                }
            }
        }
    }
    edges
}

/// Insert all elements of `src` into `map[key]`; return `true` if `map[key]` grew.
fn extend_tmem(
    map: &mut HashMap<Value, BTreeSet<usize>>,
    key: Value,
    src: &BTreeSet<usize>,
) -> bool {
    if src.is_empty() {
        return false;
    }
    let dst = map.entry(key).or_default();
    let before = dst.len();
    dst.extend(src.iter().copied());
    dst.len() != before
}

/// Union MAY-taint `tcgen05_ld` IDs stored in stack slots aliased by `pv` into `out`.
fn collect_slot_tmem_deps(
    pv: Value,
    stack_roots: &HashMap<Value, HashSet<Value>>,
    slot_deps: &HashMap<Value, BTreeSet<usize>>,
    unknown_slot_deps: &BTreeSet<usize>,
    tags: &HashMap<Value, LocalTag>,
    out: &mut BTreeSet<usize>,
) {
    if let Some(rs) = stack_roots.get(&pv) {
        out.extend(unknown_slot_deps.iter().copied());
        for r in rs {
            if let Some(sd) = slot_deps.get(r) {
                out.extend(sd.iter().copied());
            }
        }
    } else if matches!(tags.get(&pv), Some(LocalTag::StackSlot)) {
        out.extend(unknown_slot_deps.iter().copied());
        for sd in slot_deps.values() {
            out.extend(sd.iter().copied());
        }
    }
}

/// Monotone MAY-taint analysis for `nvvm.tcgen05_ld_*` register dependencies (`TmemLoadUse`).
///
/// Architectural separation between MUST and MAY domains:
/// - **MUST domain** (`tags`, `struct_field_tags`, `enum_payload_tags`, stack value forwarding,
///   and `tmem_st_must_deps` for `nvvm.tcgen05_st_*` retirement): requires agreement across all
///   paths and invalidates mutable/escaped stack slots across block boundaries or escapes.
/// - **MAY domain** (`TmemMayDeps`): over-approximates which `tcgen05_ld` results may reach a
///   value by monotone set union (`∪`) across SSA ops, CFG block arguments, and stack-slot
///   aliases (`mir.alloca` roots through projections, casts, offsets, enums, and aggregates),
///   with **no** invalidation at block boundaries, `storage_live`/`storage_dead`, escapes, or
///   cycles.
/// - **Unidirectional barrier**: `TmemMayDeps` feeds only `MirCfgNote::TmemLoadUse` emission
///   (and opaque-value guards on `from_bits`/`mir.extract_field`), never value forwarding and
///   never `nvvm.tcgen05_st_*` load retirement (`pending_st_retired_lds`).
struct TmemMayDeps {
    /// Over-approximated `tcgen05_ld` IDs that may flow into each SSA value.
    val_deps: HashMap<Value, BTreeSet<usize>>,
    /// Over-approximated `tcgen05_ld` IDs residing in stack slots aliased by a `mir.call` operand.
    call_slot_deps: HashMap<Value, BTreeSet<usize>>,
    /// SSA values directly produced with `mir.compiler_result_bundle = true`.
    bundle_vals: HashSet<Value>,
    /// Transitive `mir.alloca` roots reachable from each SSA pointer/carrier value.
    stack_roots: HashMap<Value, HashSet<Value>>,
    /// `mir.alloca` roots whose address escaped to `expose_provenance`, `mir.call`, memory, or `nvvm.*`.
    exposed_slots: HashSet<Value>,
}

impl TmemMayDeps {
    /// Run the monotone MAY-taint fixed point over reachable blocks (no-op when no `tcgen05_ld`
    /// is present).
    fn compute(
        ctx: &Context,
        graph: &BlockGraph,
        rpo_old: &[usize],
        tmem_ld_id_map: &HashMap<(usize, usize), usize>,
        tags: &HashMap<Value, LocalTag>,
    ) -> Self {
        if tmem_ld_id_map.is_empty() {
            return Self {
                val_deps: HashMap::new(),
                call_slot_deps: HashMap::new(),
                bundle_vals: HashSet::new(),
                stack_roots: HashMap::new(),
                exposed_slots: HashSet::new(),
            };
        }
        let edges = collect_cfg_edges(ctx, graph, rpo_old);
        let mut bundle_vals: HashSet<Value> = HashSet::new();
        let mut stack_roots: HashMap<Value, HashSet<Value>> = HashMap::new();
        let mut val_deps: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        for &ob in rpo_old {
            for (oi, op_ptr) in graph.blocks[ob].iter(ctx).enumerate() {
                let (on, op) = (op_name(ctx, op_ptr), op_ptr.deref(ctx));
                if is_compiler_result_bundle(&op) {
                    bundle_vals.extend((0..op.get_num_results()).map(|r| op.get_result(r)));
                }
                if on == "mir.alloca" && op.get_num_results() == 1 {
                    let r = op.get_result(0);
                    stack_roots.entry(r).or_default().insert(r);
                } else if on.starts_with("nvvm.tcgen05_ld_")
                    && let Some(&ld_id) = tmem_ld_id_map.get(&(ob, oi))
                {
                    for r in 0..op.get_num_results() {
                        val_deps.entry(op.get_result(r)).or_default().insert(ld_id);
                    }
                }
            }
        }
        // Monotone union of `mir.alloca` roots through pointer projections, casts, enums,
        // aggregates, and CFG block arguments (never invalidated).
        let mut changed = true;
        while changed {
            changed = false;
            for &ob in rpo_old {
                for op_ptr in graph.blocks[ob].iter(ctx) {
                    let (on, op) = (op_name(ctx, op_ptr), op_ptr.deref(ctx));
                    if matches!(
                        on.as_str(),
                        "mir.field_addr"
                            | "mir.array_element_addr"
                            | "mir.ptr_offset"
                            | "mir.cast"
                            | "mir.construct_enum"
                            | "mir.enum_payload"
                            | "mir.construct_struct"
                            | "mir.construct_tuple"
                            | "mir.construct_array"
                            | "mir.insert_field"
                            | "mir.extract_field"
                            | "mir.extract_array_element"
                    ) && op.get_num_results() == 1
                    {
                        let mut union_roots: Vec<Value> = Vec::new();
                        for ov in op.operands() {
                            if let Some(rs) = stack_roots.get(&ov) {
                                union_roots.extend(rs.iter().copied());
                            }
                        }
                        if !union_roots.is_empty() {
                            let dst = stack_roots.entry(op.get_result(0)).or_default();
                            let before = dst.len();
                            dst.extend(union_roots);
                            changed |= dst.len() != before;
                        }
                    }
                }
            }
            for &(darg, sv) in &edges {
                if let Some(src_roots) = stack_roots.get(&sv).cloned() {
                    let dst = stack_roots.entry(darg).or_default();
                    let before = dst.len();
                    dst.extend(src_roots);
                    changed |= dst.len() != before;
                }
            }
        }
        // Monotone union of `tcgen05_ld` IDs through stack stores/loads, SSA ops, and CFG edges.
        let mut slot_deps: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        let mut unknown_slot_deps: BTreeSet<usize> = BTreeSet::new();
        changed = true;
        while changed {
            changed = false;
            for &ob in rpo_old {
                for op_ptr in graph.blocks[ob].iter(ctx) {
                    let (on, op) = (op_name(ctx, op_ptr), op_ptr.deref(ctx));
                    if on == "mir.store" && op.get_num_operands() >= 2 {
                        let (pv, vv) = (op.get_operand(0), op.get_operand(1));
                        if (matches!(tags.get(&pv), Some(LocalTag::StackSlot))
                            || stack_roots.contains_key(&pv))
                            && let Some(ds) = val_deps.get(&vv).cloned()
                        {
                            if let Some(rs) = stack_roots.get(&pv) {
                                for &r in rs {
                                    changed |= extend_tmem(&mut slot_deps, r, &ds);
                                }
                            } else {
                                let before = unknown_slot_deps.len();
                                unknown_slot_deps.extend(ds);
                                changed |= unknown_slot_deps.len() != before;
                            }
                        }
                    } else if on == "mir.load"
                        && op.get_num_operands() >= 1
                        && op.get_num_results() == 1
                    {
                        let (pv, res) = (op.get_operand(0), op.get_result(0));
                        let mut load_ds = BTreeSet::new();
                        if let Some(ds) = val_deps.get(&pv) {
                            load_ds.extend(ds.iter().copied());
                        }
                        collect_slot_tmem_deps(
                            pv,
                            &stack_roots,
                            &slot_deps,
                            &unknown_slot_deps,
                            tags,
                            &mut load_ds,
                        );
                        changed |= extend_tmem(&mut val_deps, res, &load_ds);
                    } else if on.starts_with("mir.")
                        && !matches!(on.as_str(), "mir.assert" | "mir.goto" | "mir.cond_br")
                    {
                        let mut op_ds = BTreeSet::new();
                        for ov in op.operands() {
                            if let Some(ds) = val_deps.get(&ov) {
                                op_ds.extend(ds.iter().copied());
                            }
                            if on == "mir.call" {
                                collect_slot_tmem_deps(
                                    ov,
                                    &stack_roots,
                                    &slot_deps,
                                    &unknown_slot_deps,
                                    tags,
                                    &mut op_ds,
                                );
                            }
                        }
                        for r in 0..op.get_num_results() {
                            changed |= extend_tmem(&mut val_deps, op.get_result(r), &op_ds);
                        }
                    }
                }
            }
            for &(darg, sv) in &edges {
                if let Some(ds) = val_deps.get(&sv).cloned() {
                    changed |= extend_tmem(&mut val_deps, darg, &ds);
                }
            }
        }
        let mut call_slot_deps: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        for &ob in rpo_old {
            for op_ptr in graph.blocks[ob].iter(ctx) {
                if op_name(ctx, op_ptr) == "mir.call" {
                    for ov in op_ptr.deref(ctx).operands() {
                        let mut ds = BTreeSet::new();
                        collect_slot_tmem_deps(
                            ov,
                            &stack_roots,
                            &slot_deps,
                            &unknown_slot_deps,
                            tags,
                            &mut ds,
                        );
                        extend_tmem(&mut call_slot_deps, ov, &ds);
                    }
                }
            }
        }
        let mut exposed_slots: HashSet<Value> = HashSet::new();
        for &ob in rpo_old {
            for op_ptr in graph.blocks[ob].iter(ctx) {
                let (on, op) = (op_name(ctx, op_ptr), op_ptr.deref(ctx));
                if on == "mir.cast"
                    && op.get_num_operands() >= 1
                    && op.get_num_results() == 1
                    && ptr_pointee_type(ctx, op.get_result(0).get_type(ctx)).is_none()
                    && let Some(rs) = stack_roots.get(&op.get_operand(0))
                {
                    exposed_slots.extend(rs.iter().copied());
                } else if on == "mir.store"
                    && op.get_num_operands() >= 2
                    && let Some(rs) = stack_roots.get(&op.get_operand(1))
                {
                    exposed_slots.extend(rs.iter().copied());
                } else if on == "mir.call" || on.starts_with("nvvm.") {
                    for ov in op.operands() {
                        if let Some(rs) = stack_roots.get(&ov) {
                            exposed_slots.extend(rs.iter().copied());
                        }
                    }
                }
            }
        }
        Self {
            val_deps,
            call_slot_deps,
            bundle_vals,
            stack_roots,
            exposed_slots,
        }
    }

    /// Return the MAY-taint set of `tcgen05_ld` IDs that may flow into `v`.
    fn deps_of(&self, v: Value) -> Option<&BTreeSet<usize>> {
        self.val_deps.get(&v)
    }

    /// Return MAY-taint IDs stored in stack slots aliased by a `mir.call` pointer operand.
    fn call_slot_deps_of(&self, v: Value) -> Option<&BTreeSet<usize>> {
        self.call_slot_deps.get(&v)
    }

    /// Return `true` when `v` may carry a `tcgen05_ld` result on some path.
    fn is_tainted(&self, v: Value) -> bool {
        self.val_deps.contains_key(&v)
    }

    /// Return `true` only when `op` is a `mir.store` of a `mir.compiler_result_bundle = true`
    /// carrier into an unexposed, untainted verified `StackSlot` (deferring `TmemLoadUse` to
    /// subsequent `mir.load` uses only when neither the slot address is tainted nor an untracked
    /// alias to the slot exists).
    fn is_bundle_store(&self, opid: &str, op: &Operation, tags: &HashMap<Value, LocalTag>) -> bool {
        opid == "mir.store"
            && op.get_num_operands() >= 2
            && !self.is_tainted(op.get_operand(0))
            && matches!(tags.get(&op.get_operand(0)), Some(LocalTag::StackSlot))
            && self.bundle_vals.contains(&op.get_operand(1))
            && self.stack_roots.get(&op.get_operand(0)).is_some_and(|rs| {
                !rs.is_empty() && rs.iter().all(|r| !self.exposed_slots.contains(r))
            })
    }
}

/// Return `true` when `op` is a pure single-operand `core::...::from_bits` bit-reinterpretation
/// call (Rust legacy/v0 mangled `4core` path or unmangled `core::` / `core__` prefix).
fn is_core_from_bits_call(op: &Operation) -> bool {
    let callee = get_string_attr(&op.attributes, "callee").unwrap_or_default();
    op.get_num_operands() == 1
        && callee.contains("from_bits")
        && (callee.contains("4core")
            || callee.starts_with("core__")
            || callee.starts_with("core::"))
}

/// Propagate MUST-dependence `tcgen05_ld` IDs (`tmem_st_must_deps`) for `nvvm.tcgen05_st_*` load
/// retirement across pure scalar value ops and single-field wrappers only.
///
/// Multi-field aggregates, multi-element arrays, enums, `mir.load`/`mir.store`, address ops, and
/// arbitrary `mir.call`s are excluded so unrelated sibling fields can never falsely retire an
/// unawaited `tcgen05_ld`; per-field `TmemLoadedReg` provenance is tracked separately.
fn propagate_tmem_st_must_deps(
    ctx: &Context,
    opid: &str,
    op: &Operation,
    tags: &HashMap<Value, LocalTag>,
    tmem_st_must_deps: &mut HashMap<Value, BTreeSet<usize>>,
) {
    if !opid.starts_with("mir.") || op.get_num_results() == 0 {
        return;
    }
    let collect_from = |v: Value, out: &mut BTreeSet<usize>| {
        if let Some(LocalTag::TmemLoadedReg(ld_id)) = tags.get(&v).copied() {
            out.insert(ld_id);
        }
        if let Some(ds) = tmem_st_must_deps.get(&v) {
            out.extend(ds.iter().copied());
        }
    };
    let mut dep_set = BTreeSet::new();
    match opid {
        "mir.construct_struct" | "mir.construct_tuple" | "mir.construct_array" => {
            if op.get_num_results() == 1
                && op.get_num_operands() >= 1
                && !is_multi_field_aggregate(ctx, op.get_result(0).get_type(ctx))
            {
                collect_from(op.get_operand(0), &mut dep_set);
            }
        }
        "mir.insert_field" => {
            if op.get_num_results() == 1
                && op.get_num_operands() == 2
                && !is_multi_field_aggregate(ctx, op.get_result(0).get_type(ctx))
            {
                let idx_opt = attribute_field_index(&op.attributes, "insert_index")
                    .or_else(|| attribute_field_index(&op.attributes, "index"))
                    .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                if idx_opt == Some(0) {
                    collect_from(op.get_operand(1), &mut dep_set);
                } else if idx_opt.is_some() {
                    collect_from(op.get_operand(0), &mut dep_set);
                }
            }
        }
        "mir.extract_field" => {
            if op.get_num_results() == 1 && op.get_num_operands() == 1 {
                let src = op.get_operand(0);
                let fidx = attribute_field_index(&op.attributes, "index")
                    .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                if fidx == Some(0) && !is_multi_field_aggregate(ctx, src.get_type(ctx)) {
                    collect_from(src, &mut dep_set);
                }
            }
        }
        "mir.extract_array_element" => {
            if op.get_num_results() == 1
                && op.get_num_operands() >= 1
                && !is_multi_field_aggregate(ctx, op.get_operand(0).get_type(ctx))
            {
                collect_from(op.get_operand(0), &mut dep_set);
            }
        }
        "mir.call" => {
            if is_core_from_bits_call(op) {
                collect_from(op.get_operand(0), &mut dep_set);
            }
        }
        "mir.cast" => {
            if op.get_num_operands() == 1
                && op.get_num_results() == 1
                && ptr_pointee_type(ctx, op.get_operand(0).get_type(ctx)).is_none()
                && ptr_pointee_type(ctx, op.get_result(0).get_type(ctx)).is_none()
            {
                collect_from(op.get_operand(0), &mut dep_set);
            }
        }
        "mir.add" | "mir.sub" | "mir.mul" | "mir.div" | "mir.rem" | "mir.bitand" | "mir.bitor"
        | "mir.bitxor" | "mir.shl" | "mir.shr" | "mir.neg" | "mir.not" | "mir.fma" | "mir.eq"
        | "mir.ne" | "mir.lt" | "mir.le" | "mir.gt" | "mir.ge" => {
            for operand in op.operands() {
                collect_from(operand, &mut dep_set);
            }
        }
        _ => {}
    }
    if !dep_set.is_empty() {
        for r_idx in 0..op.get_num_results() {
            tmem_st_must_deps.insert(op.get_result(r_idx), dep_set.clone());
        }
    }
}

/// Candidate `mir.assert` instruction awaiting pairing with the subsequent `mir.ptr_offset`
/// on the checked slice parameter or `SharedArray` so Lean can prove it redundant via
/// `MirAssertRedundant` and elide it before LLVM/PTX lowering.
#[derive(Clone, Copy, Debug)]
struct PendingAssert {
    /// Deterministic assertion ID emitted in `Stmt.assertCond`.
    assert_id: usize,
    /// Original Pliron `mir.assert` operation handle for post-proof elision.
    op_ptr: Ptr<Operation>,
    /// Checked index SSA value (for `SharedArray` `< size` assertions).
    idx_val: Value,
    /// Target slice parameter when the assertion checks `< slice.len()`.
    slice_param: Option<usize>,
    /// Target constant array bound when the assertion checks `< SHARED.size`.
    shared_bound: Option<u64>,
}

/// Compute Reverse Post-Order (RPO) over reachable non-`unreachable` blocks from `0`.
fn compute_rpo_blocks(graph: &BlockGraph) -> Vec<usize> {
    /// Depth-first traversal pushing non-unreachable block indices in post-order.
    fn dfs(u: usize, graph: &BlockGraph, vis: &mut HashSet<usize>, post: &mut Vec<usize>) {
        if !vis.insert(u) || graph.pure_unreachable.contains(&u) {
            return;
        }
        for &s in graph.succs[u].iter().rev() {
            dfs(s, graph, vis, post);
        }
        post.push(u);
    }
    let mut vis = HashSet::new();
    let mut post = Vec::new();
    dfs(0, graph, &mut vis, &mut post);
    post.reverse();
    post
}

/// Transcribe a `PostMem2Reg` `mir.func` line by line into [`TranslatedFunction::MirProgram`].
pub(super) fn translate_mir_program(
    ctx: &Context,
    function: Ptr<Operation>,
    arity: usize,
    spec: KernelVerificationSpec,
) -> Result<TranslatedFunction, ExportError> {
    let raw_blocks: Vec<Ptr<BasicBlock>> = function
        .deref(ctx)
        .get_region(0)
        .deref(ctx)
        .iter(ctx)
        .collect();
    if raw_blocks.is_empty() {
        return Err(reject("kernel", "empty kernel region"));
    }
    let graph = BlockGraph::build(ctx, raw_blocks);
    let rpo_old = compute_rpo_blocks(&graph);
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    for (new_idx, &old_idx) in rpo_old.iter().enumerate() {
        old_to_new.insert(old_idx, new_idx);
    }

    // 1. Discover static `SharedArray`, `Barrier` (`mbarrier`), and `tcgen05_ld` sites.
    let mut shared_decls: Vec<(String, u64, u64)> = Vec::new();
    let mut barrier_decls: Vec<String> = Vec::new();
    let mut tmem_ld_id_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut alloc_short_origin: HashMap<Value, String> = HashMap::new();
    for &old_idx in &rpo_old {
        for (op_idx, op_ptr) in graph.blocks[old_idx].deref(ctx).iter(ctx).enumerate() {
            let opid = op_name(ctx, op_ptr);
            if opid.starts_with("nvvm.tcgen05_ld_") {
                let next_id = tmem_ld_id_map.len();
                tmem_ld_id_map.insert((old_idx, op_idx), next_id);
            } else if opid == "mir.shared_alloc" {
                let op = op_ptr.deref(ctx);
                let full = get_string_attr(&op.attributes, "source_name")
                    .unwrap_or_else(|| "SHARED".into());
                let short = full.rsplit("::").next().unwrap_or(&full).to_string();
                if op.get_num_results() == 1 {
                    alloc_short_origin.insert(op.get_result(0), short.clone());
                }
                if is_mbarrier_shared_alloc(ctx, &op) {
                    if !barrier_decls.contains(&short) {
                        barrier_decls.push(short);
                    }
                } else {
                    let size = int_attr_u64(&op.attributes, "size").unwrap_or(0);
                    let eb = shared_alloc_elem_bytes(ctx, &op);
                    if !shared_decls.iter().any(|(n, _, _)| n == &short) {
                        shared_decls.push((short, size, eb));
                    }
                }
            }
        }
    }
    // Propagate `alloc_short_origin` across pointer offsets/casts/field_addr so `SharedArray<Barrier, N>`
    // statics passed to `nvvm.mbarrier_*`, `nvvm.cp_async_bulk_tensor_g2s*`, or `nvvm.tcgen05_commit*`
    // are registered in both `shared_decls` and `barrier_decls`.
    for _ in 0..4 {
        for &old_idx in &rpo_old {
            for op_ptr in graph.blocks[old_idx].deref(ctx).iter(ctx) {
                let on = op_name(ctx, op_ptr);
                let op = op_ptr.deref(ctx);
                if matches!(
                    on.as_str(),
                    "mir.ptr_offset"
                        | "mir.cast"
                        | "mir.field_addr"
                        | "nvvm.mapa_shared_cluster"
                        | "nvvm.cvta_generic_to_shared_offset"
                        | "mir.bitand"
                ) && op.get_num_operands() >= 1
                    && op.get_num_results() == 1
                    && let Some(orig) = alloc_short_origin.get(&op.get_operand(0)).cloned()
                {
                    alloc_short_origin.insert(op.get_result(0), orig);
                }
            }
        }
    }
    let mut barrier_shared_names: HashSet<String> = HashSet::new();
    for &old_idx in &rpo_old {
        for op_ptr in graph.blocks[old_idx].deref(ctx).iter(ctx) {
            let on = op_name(ctx, op_ptr);
            let op = op_ptr.deref(ctx);
            let bar_val_opt =
                if on.starts_with("nvvm.mbarrier_") || on.starts_with("nvvm.tcgen05_commit") {
                    op.operands().next()
                } else if on.starts_with("nvvm.cp_async_bulk_tensor_g2s")
                    || on.starts_with("nvvm.clc_try_cancel")
                {
                    op.operands().nth(1)
                } else {
                    None
                };
            if let Some(bv) = bar_val_opt
                && let Some(short) = alloc_short_origin.get(&bv)
                && shared_decls.iter().any(|(n, _, eb)| n == short && *eb == 8)
            {
                barrier_shared_names.insert(short.clone());
                if !barrier_decls.contains(short) {
                    barrier_decls.push(short.clone());
                }
            }
        }
    }
    shared_decls.sort_by(|a, b| a.0.cmp(&b.0));
    barrier_decls.sort();

    // 2. Assign sequential `var_id`s to every block argument and SSA result across `rpo_old`.
    let mut val_ids: HashMap<Value, usize> = HashMap::new();
    let mut next_var_id = 0usize;

    let mut params = Vec::with_capacity(arity);
    let mut slice_elem_bytes: HashMap<usize, u64> = HashMap::new();
    let mut tags: HashMap<Value, LocalTag> = HashMap::new();
    let is_verified_param = |p: usize| -> bool {
        spec.no_oob_idx.contains(&p)
            || spec.disjoint_writes.contains(&p)
            || spec.writes_all_elems.contains(&p)
            || spec.mutable_slice_params.contains(&p)
            || spec.requires.iter().any(|r| r.mentions_slice(p))
    };
    // Parameters a `#[verify]` clause makes an access or coverage claim about.
    let is_claimed_param = |p: usize| -> bool {
        spec.no_oob_idx.contains(&p)
            || spec.disjoint_writes.contains(&p)
            || spec.writes_all_elems.contains(&p)
            || spec.mutable_slice_params.contains(&p)
    };
    let kernel_name = symbol_name(ctx, function).unwrap_or_else(|_| "<kernel>".to_string());
    for (idx, arg) in graph.blocks[0].deref(ctx).arguments().enumerate() {
        let arg_vid = *val_ids.entry(arg).or_insert_with(|| {
            let id = next_var_id;
            next_var_id += 1;
            id
        });
        let ty = arg.get_type(ctx);
        let ty_ref = ty.deref(ctx);
        if let Some(sl) = ty_ref.downcast_ref::<MirSliceType>() {
            params.push(MirParamKind::Slice(sl.is_mutable()));
            slice_elem_bytes.insert(idx, mir_type_elem_bytes(ctx, sl.element_type()));
            tags.insert(arg, LocalTag::SliceParam(idx, is_verified_param(idx)));
        } else if let Some(ds) = ty_ref.downcast_ref::<MirDisjointSliceType>() {
            params.push(MirParamKind::DisjointSlice);
            slice_elem_bytes.insert(idx, mir_type_elem_bytes(ctx, ds.element_type()));
            tags.insert(arg, LocalTag::SliceParam(idx, is_verified_param(idx)));
        } else if let Some(st) = ty_ref.downcast_ref::<MirStructType>()
            && st.field_types.len() == 1
        {
            let fw = mir_uint_width(ctx, st.field_types[0]);
            if fw > 1 {
                params.push(MirParamKind::Scalar(fw));
                tags.insert(arg, LocalTag::ScalarWrapper(arg_vid));
            } else {
                params.push(MirParamKind::Scalar(0));
                tags.insert(arg, LocalTag::UnverifiedPtr);
            }
        } else {
            if let Some(ptr) = ty_ref.downcast_ref::<MirPtrType>()
                && (ptr.is_mutable || ptr.kind == MirPointerKind::Erased)
            {
                return Err(reject(
                    "kernel contract",
                    format!(
                        "raw pointer parameter {idx} is forbidden in `#[verify]` kernel `{kernel_name}`"
                    ),
                ));
            }
            let w = mir_uint_width(ctx, ty);
            if w <= 1
                && (ty_ref.downcast_ref::<MirPtrType>().is_some()
                    || ty_ref.downcast_ref::<MirStructType>().is_some())
            {
                tags.insert(arg, LocalTag::UnverifiedPtr);
            }
            params.push(MirParamKind::Scalar(if w <= 1 { 0 } else { w }));
        }
    }

    // Identify loop headers (`dst <= src` backedge in RPO).
    let mut loop_headers: HashSet<usize> = HashSet::new();
    for (new_src, &old_src) in rpo_old.iter().enumerate() {
        for &old_dst in &graph.succs[old_src] {
            if let Some(&new_dst) = old_to_new.get(&old_dst)
                && new_dst <= new_src
            {
                loop_headers.insert(new_dst);
            }
        }
    }

    // 3. Pre-propagate syntactic pointer/barrier/TMEM/descriptor provenance tags (`tags`)
    //    and immediate literal constants (`const_u64_vals` solely for `mir.assert` `< sz` pairing).
    let mut const_u128_vals: HashMap<Value, u128> = HashMap::new();
    let mut const_u64_vals: HashMap<Value, u64> = HashMap::new();
    let mut enum_payload_tags: HashMap<Value, LocalTag> = HashMap::new();
    let mut tmem_slot_sids: HashSet<usize> = HashSet::new();
    let mut struct_field_tags: HashMap<Value, Vec<Option<LocalTag>>> = HashMap::new();
    let mut alloca_field_tags: HashMap<Value, Vec<Option<LocalTag>>> = HashMap::new();
    let mut stack_root_ptrs: HashMap<Value, Value> = HashMap::new();
    let mut stack_field_ptrs: HashMap<Value, (Value, usize)> = HashMap::new();
    let mut non_disjoint_allocas: HashSet<Value> = HashSet::new();
    for _ in 0..8 {
        for &old_b in &rpo_old {
            let b_ptr = graph.blocks[old_b];
            for (op_idx, op_ptr) in b_ptr.deref(ctx).iter(ctx).enumerate() {
                let on = op_name(ctx, op_ptr);
                let op = op_ptr.deref(ctx);
                if matches!(on.as_str(), "mir.constant" | "builtin.constant")
                    && op.get_num_results() == 1
                    && let Some((_, val)) = decode_int_constant(&op, &on)
                {
                    let res = op.get_result(0);
                    const_u128_vals.insert(res, val);
                    if let Ok(v64) = u64::try_from(val) {
                        const_u64_vals.insert(res, v64);
                    }
                } else if on == "mir.shl"
                    && op.get_num_operands() == 2
                    && op.get_num_results() == 1
                    && let (Some(&vl), Some(&sh)) = (
                        const_u128_vals.get(&op.get_operand(0)),
                        const_u64_vals.get(&op.get_operand(1)),
                    )
                    && sh < 64
                {
                    let res = op.get_result(0);
                    let shifted = vl << sh;
                    const_u128_vals.insert(res, shifted);
                    if let Ok(v64) = u64::try_from(shifted) {
                        const_u64_vals.insert(res, v64);
                    }
                } else if on == "mir.shared_alloc" && op.get_num_results() == 1 {
                    let res = op.get_result(0);
                    let full = get_string_attr(&op.attributes, "source_name")
                        .unwrap_or_else(|| "SHARED".into());
                    let short = full.rsplit("::").next().unwrap_or(&full).to_string();
                    if is_mbarrier_shared_alloc(ctx, &op) {
                        if let Some(bid) = barrier_decls.iter().position(|n| n == &short) {
                            tags.insert(
                                res,
                                LocalTag::BarrierPtr {
                                    bar_id: bid,
                                    shared_opt: None,
                                },
                            );
                        }
                    } else if barrier_shared_names.contains(&short) {
                        if let (Some(sid), Some(bid)) = (
                            shared_decls.iter().position(|(n, _, _)| n == &short),
                            barrier_decls.iter().position(|n| n == &short),
                        ) {
                            let sz = shared_decls[sid].1;
                            tags.insert(
                                res,
                                LocalTag::BarrierPtr {
                                    bar_id: bid,
                                    shared_opt: Some((sid, sz)),
                                },
                            );
                        }
                    } else if let Some(sid) = shared_decls.iter().position(|(n, _, _)| n == &short)
                    {
                        let sz = shared_decls[sid].1;
                        tags.insert(res, LocalTag::SharedPtr(sid, sz));
                    }
                } else if on == "mir.alloca" && op.get_num_results() == 1 {
                    let r = op.get_result(0);
                    tags.insert(r, LocalTag::StackSlot);
                    stack_root_ptrs.insert(r, r);
                } else if on == "mir.field_addr"
                    && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                {
                    let (base, res) = (op.get_operand(0), op.get_result(0));
                    let fi_opt = attribute_field_index(&op.attributes, "field_index")
                        .or_else(|| attribute_field_index(&op.attributes, "index"));
                    let pt = ptr_pointee_type(ctx, base.get_type(ctx));
                    let disj = pt.is_some_and(|t| is_disjoint_product_type(ctx, t));
                    if let Some(&(root, outer_fi)) = stack_field_ptrs.get(&base) {
                        tags.insert(res, LocalTag::StackSlot);
                        if fi_opt == Some(0)
                            && disj
                            && pt.is_some_and(|t| !is_multi_field_aggregate(ctx, t))
                            && !non_disjoint_allocas.contains(&root)
                        {
                            stack_field_ptrs.insert(res, (root, outer_fi));
                        } else {
                            non_disjoint_allocas.insert(root);
                            alloca_field_tags.remove(&root);
                        }
                    } else if let Some(&root) = stack_root_ptrs.get(&base) {
                        tags.insert(res, LocalTag::StackSlot);
                        if let Some(fi) = fi_opt
                            && disj
                            && !non_disjoint_allocas.contains(&root)
                        {
                            stack_field_ptrs.insert(res, (root, fi as usize));
                        } else {
                            non_disjoint_allocas.insert(root);
                            alloca_field_tags.remove(&root);
                        }
                    } else if let Some(t @ (LocalTag::StackSlot | LocalTag::BarrierPtr { .. })) =
                        tags.get(&base).copied()
                    {
                        tags.insert(res, t);
                    }
                } else if on == "mir.store" && op.get_num_operands() >= 2 {
                    let (pv, vv) = (op.get_operand(0), op.get_operand(1));
                    let vty = vv.get_type(ctx);
                    let vt = tags.get(&vv).copied();
                    let is_wrap = matches!(
                        vt,
                        Some(LocalTag::ScalarWrapper(_) | LocalTag::SmemDescSource(_))
                    );
                    let allow_scalar = !is_multi_field_aggregate(ctx, vty)
                        && (!is_composite_aggregate(ctx, vty) || is_wrap);
                    if let Some(&(alloca, fi)) = stack_field_ptrs.get(&pv) {
                        if !non_disjoint_allocas.contains(&alloca) {
                            let val_t = allow_scalar.then_some(vt).flatten();
                            if let Some(t) = val_t {
                                let entry = alloca_field_tags.entry(alloca).or_default();
                                if entry.len() <= fi {
                                    entry.resize(fi + 1, None);
                                }
                                entry[fi] = Some(t);
                            } else if let Some(entry) = alloca_field_tags.get_mut(&alloca) {
                                if fi < entry.len() {
                                    entry[fi] = None;
                                }
                                trim_trailing_none(entry);
                                if entry.is_empty() {
                                    alloca_field_tags.remove(&alloca);
                                }
                            }
                        }
                    } else if let Some(&root) = stack_root_ptrs.get(&pv)
                        && !non_disjoint_allocas.contains(&root)
                    {
                        if let Some(mut sft) = struct_field_tags.get(&vv).cloned() {
                            trim_trailing_none(&mut sft);
                            if sft.is_empty() {
                                alloca_field_tags.remove(&root);
                            } else {
                                alloca_field_tags.insert(root, sft);
                            }
                        } else if allow_scalar && let Some(t) = vt {
                            alloca_field_tags.insert(root, vec![Some(t)]);
                        } else {
                            alloca_field_tags.remove(&root);
                        }
                    }
                } else if matches!(
                    on.as_str(),
                    "mir.construct_struct" | "mir.construct_tuple" | "mir.construct_array"
                ) && op.get_num_results() == 1
                {
                    let res = op.get_result(0);
                    let mut fts: Vec<Option<LocalTag>> =
                        op.operands().map(|v| tags.get(&v).copied()).collect();
                    let multi = is_multi_field_aggregate(ctx, res.get_type(ctx));
                    if !multi
                        && let Some(Some(
                            t @ (LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_)),
                        )) = fts.first().copied()
                    {
                        tags.insert(res, t);
                    }
                    trim_trailing_none(&mut fts);
                    if !fts.is_empty() {
                        struct_field_tags.insert(res, fts);
                    }
                } else if matches!(
                    on.as_str(),
                    "mir.extract_array_element" | "mir.array_element_addr"
                ) && op.get_num_operands() >= 1
                    && op.get_num_results() == 1
                {
                    let src_arr = op.get_operand(0);
                    match tags.get(&src_arr).copied() {
                        Some(t @ LocalTag::TmemLoadedReg(_))
                            if !is_multi_field_aggregate(ctx, src_arr.get_type(ctx)) =>
                        {
                            tags.insert(op.get_result(0), t);
                        }
                        Some(LocalTag::StackSlot) if on == "mir.array_element_addr" => {
                            tags.insert(op.get_result(0), LocalTag::StackSlot);
                        }
                        _ => {}
                    }
                } else if on == "mir.insert_field"
                    && op.get_num_operands() == 2
                    && op.get_num_results() == 1
                {
                    let (bs, fv, res) = (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    let fi_opt = attribute_field_index(&op.attributes, "insert_index")
                        .or_else(|| attribute_field_index(&op.attributes, "index"))
                        .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                    if let Some(fi) = fi_opt
                        && is_disjoint_product_type(ctx, res.get_type(ctx))
                    {
                        let mut fts = struct_field_tags.get(&bs).cloned().unwrap_or_default();
                        let i = fi as usize;
                        if fts.len() <= i {
                            fts.resize(i + 1, None);
                        }
                        fts[i] = tags.get(&fv).copied();
                        if !is_multi_field_aggregate(ctx, res.get_type(ctx))
                            && let Some(Some(
                                t @ (LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_)),
                            )) = fts.first().copied()
                        {
                            tags.insert(res, t);
                        } else if matches!(
                            tags.get(&res),
                            Some(LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_))
                        ) {
                            tags.remove(&res);
                        }
                        trim_trailing_none(&mut fts);
                        if !fts.is_empty() {
                            struct_field_tags.insert(res, fts);
                        } else {
                            struct_field_tags.remove(&res);
                        }
                    } else {
                        struct_field_tags.remove(&res);
                    }
                } else if on == "mir.extract_field"
                    && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    let fi = attribute_field_index(&op.attributes, "index")
                        .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                    if let Some(LocalTag::SliceParam(p, _)) = tags.get(&src).copied() {
                        if fi == Some(0) {
                            tags.insert(
                                res,
                                if is_claimed_param(p) {
                                    LocalTag::GlobalPtr(p)
                                } else {
                                    LocalTag::UnverifiedPtr
                                },
                            );
                        }
                    } else if let (Some(fts), Some(idx)) = (struct_field_tags.get(&src), fi)
                        && let Some(Some(t)) = fts.get(idx as usize).copied()
                    {
                        tags.insert(res, t);
                    } else if fi == Some(0)
                        && !is_multi_field_aggregate(ctx, src.get_type(ctx))
                        && let Some(t @ (LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_))) =
                            tags.get(&src).copied()
                    {
                        tags.insert(res, t);
                    }
                } else if on == "mir.ptr_offset"
                    && op.get_num_operands() == 2
                    && op.get_num_results() == 1
                    && let Some(t) = tags.get(&op.get_operand(0)).copied()
                {
                    tags.insert(op.get_result(0), t);
                } else if on == "mir.cast"
                    && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                {
                    let cstr = format!("{:?}", op.attributes);
                    if cstr.contains("PointerExposeAddress") {
                        if let Some(t @ (LocalTag::BarrierPtr { .. } | LocalTag::UnverifiedPtr)) =
                            tags.get(&op.get_operand(0)).copied()
                        {
                            tags.insert(op.get_result(0), t);
                        }
                    } else if cstr.contains("PointerWithExposedProvenance") {
                        let src_op = op.get_operand(0);
                        if let Some(t @ LocalTag::BarrierPtr { .. }) = tags.get(&src_op).copied() {
                            tags.insert(op.get_result(0), t);
                        } else {
                            tags.insert(op.get_result(0), LocalTag::UnverifiedPtr);
                        }
                    } else if (cstr.contains("PtrToPtr")
                        || cstr.contains("StaticAddress")
                        || cstr.contains("PointerCoercionMutToConst"))
                        && let Some(t) = tags.get(&op.get_operand(0)).copied()
                    {
                        let src_is_slice = {
                            let ty = op.get_operand(0).get_type(ctx);
                            let r = ty.deref(ctx);
                            r.downcast_ref::<MirSliceType>().is_some()
                                || r.downcast_ref::<MirDisjointSliceType>().is_some()
                        };
                        let res_is_slice = {
                            let ty = op.get_result(0).get_type(ctx);
                            let r = ty.deref(ctx);
                            r.downcast_ref::<MirSliceType>().is_some()
                                || r.downcast_ref::<MirDisjointSliceType>().is_some()
                        };
                        if let LocalTag::SliceParam(p, _) = t
                            && src_is_slice
                            && !res_is_slice
                        {
                            tags.insert(
                                op.get_result(0),
                                if is_claimed_param(p) {
                                    LocalTag::GlobalPtr(p)
                                } else {
                                    LocalTag::UnverifiedPtr
                                },
                            );
                        } else {
                            tags.insert(op.get_result(0), t);
                        }
                        let (c_src, c_res) = (op.get_operand(0), op.get_result(0));
                        let same_pt = ptr_pointee_type(ctx, c_src.get_type(ctx))
                            .zip(ptr_pointee_type(ctx, c_res.get_type(ctx)))
                            .is_some_and(|(a, b)| a == b);
                        if same_pt {
                            if let Some(&sf) = stack_field_ptrs.get(&c_src) {
                                stack_field_ptrs.insert(c_res, sf);
                            }
                            if let Some(&sr) = stack_root_ptrs.get(&c_src) {
                                stack_root_ptrs.insert(c_res, sr);
                            }
                        }
                    } else if cstr.contains("IntToInt") {
                        if let Some(&c) = const_u128_vals.get(&op.get_operand(0)) {
                            let dw = {
                                let w = mir_uint_width(ctx, op.get_result(0).get_type(ctx));
                                if w > 0 {
                                    w
                                } else {
                                    op.get_result(0)
                                        .get_type(ctx)
                                        .deref(ctx)
                                        .downcast_ref::<IntegerType>()
                                        .map_or(0, IntegerType::width)
                                }
                            };
                            if dw > 1 {
                                let masked = if dw >= 128 {
                                    c
                                } else {
                                    c & ((1u128 << dw) - 1)
                                };
                                const_u128_vals.insert(op.get_result(0), masked);
                                if let Ok(v64) = u64::try_from(masked) {
                                    const_u64_vals.insert(op.get_result(0), v64);
                                }
                            }
                        }
                        if let Some(
                            t @ (LocalTag::SmemDescSource(_)
                            | LocalTag::TmemAddr
                            | LocalTag::TmemLoadedReg(_)),
                        ) = tags.get(&op.get_operand(0)).copied()
                        {
                            tags.insert(op.get_result(0), t);
                        }
                    }
                } else if on == "nvvm.mapa_shared_cluster"
                    && op.get_num_operands() == 2
                    && op.get_num_results() == 1
                {
                    match tags.get(&op.get_operand(0)).copied() {
                        Some(LocalTag::SharedPtr(sid, sz) | LocalTag::DsmemSharedPtr(sid, sz)) => {
                            tags.insert(op.get_result(0), LocalTag::DsmemSharedPtr(sid, sz));
                        }
                        Some(btag @ LocalTag::BarrierPtr { .. }) => {
                            tags.insert(op.get_result(0), btag);
                        }
                        _ => {}
                    }
                } else if on == "nvvm.tcgen05_smem_descriptor"
                    && op.get_num_operands() == 6
                    && op.get_num_results() == 1
                {
                    // The descriptor names the shared array of its address operand.
                    if let Some(LocalTag::SmemDescSource(sid)) =
                        tags.get(&op.get_operand(0)).copied()
                    {
                        tags.insert(op.get_result(0), LocalTag::SmemDescSource(sid));
                    }
                } else if matches!(
                    on.as_str(),
                    "nvvm.cvta_generic_to_shared_offset"
                        | "nvvm.cvta_generic_to_cluster_shared_offset"
                ) && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                {
                    if let Some(LocalTag::SharedPtr(sid, _)) = tags.get(&op.get_operand(0)).copied()
                        && spec.no_oob_shared.contains(&sid)
                        && spec.no_data_race.contains(&sid)
                    {
                        tags.insert(op.get_result(0), LocalTag::SmemDescSource(sid));
                    } else if let Some(LocalTag::BarrierPtr { bar_id, shared_opt }) =
                        tags.get(&op.get_operand(0)).copied()
                    {
                        tags.insert(
                            op.get_result(0),
                            LocalTag::ClusterBarrierAddr { bar_id, shared_opt },
                        );
                    }
                } else if matches!(on.as_str(), "nvvm.tcgen05_alloc" | "nvvm.tcgen05_alloc_cg2")
                    && op.get_num_operands() >= 2
                {
                    if let Some(LocalTag::SharedPtr(sid, _)) = tags.get(&op.get_operand(0)).copied()
                    {
                        tmem_slot_sids.insert(sid);
                    }
                } else if on.starts_with("nvvm.tcgen05_ld_") && op.get_num_results() >= 1 {
                    if let Some(&ld_id) = tmem_ld_id_map.get(&(old_b, op_idx)) {
                        for r_idx in 0..op.get_num_results() {
                            tags.insert(op.get_result(r_idx), LocalTag::TmemLoadedReg(ld_id));
                        }
                    }
                } else if on == "mir.load"
                    && op.get_num_operands() >= 1
                    && op.get_num_results() == 1
                {
                    let (pv, res) = (op.get_operand(0), op.get_result(0));
                    if let Some(LocalTag::SharedPtr(sid, _)) = tags.get(&pv).copied()
                        && tmem_slot_sids.contains(&sid)
                    {
                        tags.insert(res, LocalTag::TmemAddr);
                    } else if let Some(&(alloca, fi)) = stack_field_ptrs.get(&pv)
                        && !non_disjoint_allocas.contains(&alloca)
                        && ptr_pointee_type(ctx, pv.get_type(ctx))
                            .is_some_and(|pt| !is_multi_field_aggregate(ctx, pt))
                        && let Some(Some(ft)) = alloca_field_tags
                            .get(&alloca)
                            .and_then(|fs| fs.get(fi))
                            .copied()
                    {
                        tags.insert(res, ft);
                    } else if let Some(&root) = stack_root_ptrs.get(&pv)
                        && !non_disjoint_allocas.contains(&root)
                        && let Some(mut fts) = alloca_field_tags.get(&root).cloned()
                    {
                        let single = ptr_pointee_type(ctx, pv.get_type(ctx))
                            .is_some_and(|pt| !is_multi_field_aggregate(ctx, pt));
                        if single && let Some(Some(t)) = fts.first().copied() {
                            tags.insert(res, t);
                        }
                        trim_trailing_none(&mut fts);
                        if is_composite_aggregate(ctx, res.get_type(ctx)) && !fts.is_empty() {
                            struct_field_tags.insert(res, fts);
                        }
                    }
                } else if matches!(
                    on.as_str(),
                    "mir.add" | "mir.shr" | "mir.bitand" | "mir.bitor"
                ) && op.get_num_operands() == 2
                    && op.get_num_results() == 1
                {
                    let (t0, t1) = (
                        tags.get(&op.get_operand(0)).copied(),
                        tags.get(&op.get_operand(1)).copied(),
                    );
                    if let Some(LocalTag::SmemDescSource(sid)) = t0.or(t1) {
                        tags.insert(op.get_result(0), LocalTag::SmemDescSource(sid));
                    } else if on == "mir.add" && matches!(t0.or(t1), Some(LocalTag::TmemAddr)) {
                        tags.insert(op.get_result(0), LocalTag::TmemAddr);
                    } else if on == "mir.bitand"
                        && let Some(btag @ LocalTag::BarrierPtr { .. }) = t0.or(t1)
                        && (const_u64_vals
                            .get(&op.get_operand(0))
                            .is_some_and(|&m| m == 0xFEFF_FFF8)
                            || const_u64_vals
                                .get(&op.get_operand(1))
                                .is_some_and(|&m| m == 0xFEFF_FFF8))
                    {
                        tags.insert(op.get_result(0), btag);
                    }
                } else if on == "mir.call" && op.get_num_results() == 1 {
                    let res = op.get_result(0);
                    let callee = get_string_attr(&op.attributes, "callee").unwrap_or_default();
                    if callee.contains("Tcgen05SmemDescriptor") {
                        for ov in op.operands() {
                            if let Some(LocalTag::SmemDescSource(sid)) = tags.get(&ov).copied() {
                                tags.insert(res, LocalTag::SmemDescSource(sid));
                                struct_field_tags
                                    .insert(res, vec![Some(LocalTag::SmemDescSource(sid))]);
                                break;
                            }
                            if let Some(ft @ LocalTag::SmemDescSource(_)) =
                                lookup_direct_stack_field(
                                    ctx,
                                    ov,
                                    &stack_root_ptrs,
                                    &stack_field_ptrs,
                                    &non_disjoint_allocas,
                                    &alloca_field_tags,
                                )
                            {
                                tags.insert(res, ft);
                                struct_field_tags.insert(res, vec![Some(ft)]);
                                break;
                            }
                        }
                    } else if is_core_from_bits_call(&op)
                        && let Some(t @ LocalTag::TmemLoadedReg(_)) =
                            tags.get(&op.get_operand(0)).copied()
                    {
                        tags.insert(res, t);
                    }
                } else if on == "mir.construct_enum"
                    && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                    && attribute_field_index(&op.attributes, "construct_enum_variant_index")
                        == Some(1)
                    && let Some(&t) = tags.get(&op.get_operand(0))
                {
                    enum_payload_tags.insert(op.get_result(0), t);
                } else if on == "mir.enum_payload"
                    && op.get_num_operands() == 1
                    && op.get_num_results() == 1
                    && let Some(&t) = enum_payload_tags.get(&op.get_operand(0))
                {
                    tags.insert(op.get_result(0), t);
                } else if on == "mir.goto" && op.get_num_successors() == 1 {
                    let dst = op.get_successor(0);
                    for (i, v) in op.operands().enumerate() {
                        if i < dst.deref(ctx).get_num_arguments() {
                            let darg = dst.deref(ctx).get_argument(i);
                            if let Some(&pt) = enum_payload_tags.get(&v) {
                                enum_payload_tags.insert(darg, pt);
                            }
                            if let Some(&vt) = tags.get(&v) {
                                merge_local_tag(&mut tags, darg, vt);
                            }
                            if let Some(sft) = struct_field_tags.get(&v).cloned() {
                                struct_field_tags.insert(darg, sft);
                            }
                        }
                    }
                } else if on == "mir.cond_br" && op.get_num_successors() == 2 {
                    let d0 = op.get_successor(0);
                    let d1 = op.get_successor(1);
                    let n0 = d0.deref(ctx).get_num_arguments();
                    for i in 0..n0 {
                        if 1 + i < op.get_num_operands() {
                            let sv = op.get_operand(1 + i);
                            let darg = d0.deref(ctx).get_argument(i);
                            if let Some(&pt) = enum_payload_tags.get(&sv) {
                                enum_payload_tags.insert(darg, pt);
                            }
                            if let Some(&vt) = tags.get(&sv) {
                                merge_local_tag(&mut tags, darg, vt);
                            }
                            if let Some(sft) = struct_field_tags.get(&sv).cloned() {
                                struct_field_tags.insert(darg, sft);
                            }
                        }
                    }
                    for i in 0..d1.deref(ctx).get_num_arguments() {
                        if 1 + n0 + i < op.get_num_operands() {
                            let sv = op.get_operand(1 + n0 + i);
                            let darg = d1.deref(ctx).get_argument(i);
                            if let Some(&pt) = enum_payload_tags.get(&sv) {
                                enum_payload_tags.insert(darg, pt);
                            }
                            if let Some(&vt) = tags.get(&sv) {
                                merge_local_tag(&mut tags, darg, vt);
                            }
                            if let Some(sft) = struct_field_tags.get(&sv).cloned() {
                                struct_field_tags.insert(darg, sft);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Assign global `opaque_ids` and partition SSA values into persistent Tier 1 (`cross_vals`)
    //    vs. block-local Tier 2 temporaries (`val_ids`) after Step 4 has populated `tags`.
    //
    // Cross-block register lifetime invariant:
    // - Tier 1 (`0..local_base_vid`): globally unique persistent registers (entry/block args,
    //   `zero_slot_vid`, `enum_payload_ids`, and `cross_vals`), preserved across block boundaries.
    // - Tier 2 (`local_base_vid..max_local_vid`): per-block recycled temporaries, valid only
    //   inside the defining basic block.
    // - Tier 3 (`max_local_vid..next_var_id`): globally unique synthetic temporaries (`c4_vid`,
    //   `sum_vid`, `ovf_vid`) allocated during statement emission.
    // Every SSA value whose `val_ids[&v]` is persisted across blocks in a side table
    // (`struct_fields`, `alloca_vars`, `bar_slot_vars`, `enum_payload_tags` via `mir.construct_enum`,
    // or `LocalTag` wrapper IDs) must be in Tier 1 (`cross_vals`), and register-keyed side tables
    // (`smem_desc_ready`) must evict Tier-2 IDs at block boundaries.
    let mut enum_payload_ids: HashMap<Value, usize> = HashMap::new();
    let mut opaque_ids: HashMap<Value, usize> = HashMap::new();
    let mut next_opaque_id = 0usize;
    let is_enum_val = |v: Value| -> bool {
        v.get_type(ctx)
            .deref(ctx)
            .downcast_ref::<MirEnumType>()
            .is_some()
    };
    let is_aggregate_val = |v: Value| -> bool {
        let ty = v.get_type(ctx);
        let ty_ref = ty.deref(ctx);
        ty_ref.downcast_ref::<MirStructType>().is_some()
            || ty_ref.downcast_ref::<MirTupleType>().is_some()
            || ty_ref.downcast_ref::<MirArrayType>().is_some()
    };

    let mut def_block: HashMap<Value, usize> = HashMap::new();
    let mut cross_vals: HashSet<Value> = HashSet::new();
    for &old_idx in &rpo_old {
        let blk = graph.blocks[old_idx].deref(ctx);
        for arg in blk.arguments() {
            def_block.insert(arg, old_idx);
            cross_vals.insert(arg);
            opaque_ids.entry(arg).or_insert_with(|| {
                let id = next_opaque_id;
                next_opaque_id += 1;
                id
            });
        }
        for op_ptr in blk.iter(ctx) {
            let op = op_ptr.deref(ctx);
            for r_idx in 0..op.get_num_results() {
                let res = op.get_result(r_idx);
                def_block.insert(res, old_idx);
                opaque_ids.entry(res).or_insert_with(|| {
                    let id = next_opaque_id;
                    next_opaque_id += 1;
                    id
                });
                if is_enum_val(res) || is_aggregate_val(res) {
                    cross_vals.insert(res);
                }
            }
        }
    }
    for &old_idx in &rpo_old {
        let blk = graph.blocks[old_idx].deref(ctx);
        for op_ptr in blk.iter(ctx) {
            let name = op_name(ctx, op_ptr);
            let is_term = matches!(name.as_str(), "mir.goto" | "mir.cond_br");
            let op = op_ptr.deref(ctx);
            let promotes_all_operands = is_term
                || matches!(
                    name.as_str(),
                    "mir.construct_struct"
                        | "mir.construct_tuple"
                        | "mir.construct_array"
                        | "mir.construct_enum"
                        | "mir.insert_field"
                        | "nvvm.bar_warp_sync"
                        | "nvvm.mapa_shared_cluster"
                )
                || name.starts_with("nvvm.mbarrier_")
                || name.starts_with("nvvm.cp_async_bulk")
                || name.starts_with("nvvm.clc_try_cancel")
                || name.starts_with("nvvm.tcgen05_")
                || name.starts_with("nvvm.vote_sync_")
                || name.starts_with("nvvm.redux_sync_")
                || name.starts_with("nvvm.match_any_sync_")
                || name.starts_with("nvvm.match_all_sync_");
            let promotes_rhs_operand = name == "mir.store"
                || (name == "mir.ptr_offset"
                    && op.get_num_operands() >= 2
                    && matches!(
                        tags.get(&op.get_operand(0)),
                        Some(LocalTag::BarrierPtr {
                            shared_opt: Some(_),
                            ..
                        })
                    ));
            for o_idx in 0..op.get_num_operands() {
                let ov = op.get_operand(o_idx);
                if promotes_all_operands
                    || (promotes_rhs_operand && o_idx == 1)
                    || def_block.get(&ov).copied() != Some(old_idx)
                {
                    cross_vals.insert(ov);
                }
            }
        }
    }

    let mut zero_slot_vid = 0usize;
    for &old_idx in &rpo_old {
        let blk = graph.blocks[old_idx].deref(ctx);
        for arg in blk.arguments() {
            val_ids.entry(arg).or_insert_with(|| {
                let id = next_var_id;
                next_var_id += 1;
                id
            });
            if old_idx != 0 && is_enum_val(arg) {
                let pid = next_var_id;
                next_var_id += 1;
                enum_payload_ids.insert(arg, pid);
            }
        }
        if old_idx == 0 {
            zero_slot_vid = next_var_id;
            next_var_id += 1;
        }
        for op_ptr in blk.iter(ctx) {
            let op = op_ptr.deref(ctx);
            for r_idx in 0..op.get_num_results() {
                let res = op.get_result(r_idx);
                if cross_vals.contains(&res) {
                    val_ids.entry(res).or_insert_with(|| {
                        let id = next_var_id;
                        next_var_id += 1;
                        id
                    });
                    if is_enum_val(res) {
                        let pid = next_var_id;
                        next_var_id += 1;
                        enum_payload_ids.insert(res, pid);
                    }
                }
            }
        }
    }
    let local_base_vid = next_var_id;
    let mut max_local_vid = local_base_vid;
    for &old_idx in &rpo_old {
        let blk = graph.blocks[old_idx].deref(ctx);
        let mut cur_local = local_base_vid;
        for op_ptr in blk.iter(ctx) {
            let op = op_ptr.deref(ctx);
            for r_idx in 0..op.get_num_results() {
                let res = op.get_result(r_idx);
                if let std::collections::hash_map::Entry::Vacant(entry) = val_ids.entry(res) {
                    entry.insert(cur_local);
                    cur_local += 1;
                }
            }
        }
        if cur_local > max_local_vid {
            max_local_vid = cur_local;
        }
    }
    next_var_id = max_local_vid;

    let mut bar_slot_vars: HashMap<Value, usize> = HashMap::new();
    let mut slice_len_vals: HashMap<Value, usize> = HashMap::new();
    let mut idx1d_vals: HashSet<Value> = HashSet::new();
    let mut lt_slice_len: HashMap<Value, usize> = HashMap::new();
    let mut ge_slice_len: HashMap<Value, usize> = HashMap::new();
    let mut lt_const_bound: HashMap<Value, (Value, u64)> = HashMap::new();
    let mut mir_blocks: Vec<MirBlockData> = Vec::with_capacity(rpo_old.len());
    let mut accessed_params: BTreeSet<usize> = BTreeSet::new();
    let mut written_params: BTreeSet<usize> = BTreeSet::new();
    let mut accessed_shared: BTreeSet<usize> = BTreeSet::new();
    let mut has_cluster_rank_checks = false;
    let mut write_blocks_by_param: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut guard_entries_by_param: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut opt_entries_by_param: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut next_assert_id = 0usize;
    let mut ptr_assert_map: HashMap<Value, (usize, Ptr<Operation>)> = HashMap::new();
    let mut candidate_asserts: Vec<(usize, Ptr<Operation>)> = Vec::new();
    let mut struct_fields: HashMap<Value, Vec<SparseFieldEntry>> = HashMap::new();
    let mut alloca_vars: HashMap<Value, Vec<SparseFieldEntry>> = HashMap::new();
    let mut smem_desc_ready: HashSet<usize> = HashSet::new();
    let mut opt_disc_param: HashMap<Value, usize> = HashMap::new();
    let mut disc_vals: HashSet<Value> = HashSet::new();
    let mut opt_cond_true_param: HashMap<Value, usize> = HashMap::new();
    let mut opt_cond_false_param: HashMap<Value, usize> = HashMap::new();

    let expand_branch_args = |vals: &[Value],
                              val_ids: &HashMap<Value, usize>,
                              ep: &HashMap<Value, usize>|
     -> Vec<usize> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.push(val_ids[v]);
            if let Some(&pid) = ep.get(v) {
                out.push(pid);
            }
        }
        out
    };

    let mut pending_asserts: Vec<PendingAssert> = Vec::new();
    let mut blk_after_named_bar: HashMap<usize, u64> = HashMap::new();
    let mut unawaited_tmem_lds: HashSet<usize> = HashSet::new();
    let mut pending_st_retired_lds: BTreeSet<usize> = BTreeSet::new();
    // MUST-dependence map for `nvvm.tcgen05_st_*` load retirement only (never populated by MAY
    // union across discordant branches or invalidated stack slots).
    let mut tmem_st_must_deps: HashMap<Value, BTreeSet<usize>> = HashMap::new();
    // MAY-taint analysis for `MirCfgNote::TmemLoadUse` only (monotone union, never invalidated).
    let tmem_may = TmemMayDeps::compute(ctx, &graph, &rpo_old, &tmem_ld_id_map, &tags);

    // Capture `opaque_ids` directly so every fallback oracle ID is allocated from the
    // monotonic `opaque_ids` map (strictly increasing in RPO definition order) and can
    // never alias per-block `val_ids`.
    let fallback_rhs_for = |v: Value| -> MirRhs {
        let w = mir_uint_width(ctx, v.get_type(ctx));
        if w > 1 {
            MirRhs::OpaqueUint(opaque_ids[&v], w)
        } else {
            MirRhs::OpaqueVal
        }
    };

    for (new_b, &old_b) in rpo_old.iter().enumerate() {
        // Evict block-local Tier-2 register IDs (`local_base_vid..max_local_vid`) at block
        // boundaries so recycled temporary slots cannot falsely keep `smem_desc_ready` state.
        smem_desc_ready.retain(|&vid| vid < local_base_vid || vid >= max_local_vid);
        if graph.succs.iter().filter(|ss| ss.contains(&old_b)).count() != 1 {
            pending_asserts.clear();
        }
        let blk = graph.blocks[old_b].deref(ctx);
        let mut block_args: Vec<(usize, u32)> = Vec::new();
        for a in blk.arguments() {
            if let Some(&pid) = enum_payload_ids.get(&a) {
                block_args.push((val_ids[&a], 64));
                block_args.push((pid, 0));
            } else {
                let w = if old_b == 0
                    && let Some(MirParamKind::Scalar(pw)) = params.get(block_args.len()).copied()
                {
                    pw
                } else {
                    let raw = mir_uint_width(ctx, a.get_type(ctx));
                    if raw <= 1 { 0 } else { raw }
                };
                block_args.push((val_ids[&a], w));
            }
        }

        let mut stmts = Vec::new();
        let mut cur_blk_named_bar: Option<u64> = blk_after_named_bar.get(&new_b).copied();
        if new_b == 0 {
            stmts.push(MirStmt::Assign(zero_slot_vid, MirRhs::ConstInt(64, 0)));
        }
        let mut term = MirTerminator::Unreachable;

        for (op_idx, op_ptr) in blk.iter(ctx).enumerate() {
            let opid = op_name(ctx, op_ptr);
            let op = op_ptr.deref(ctx);

            // MUST-dependence propagation (`tmem_st_must_deps`) feeds `nvvm.tcgen05_st_*` load
            // retirement; MAY-taint (`tmem_may`) feeds `MirCfgNote::TmemLoadUse` over-approximation.
            let is_stack_bundle_store = tmem_may.is_bundle_store(&opid, &op, &tags);
            propagate_tmem_st_must_deps(ctx, &opid, &op, &tags, &mut tmem_st_must_deps);
            if !is_stack_bundle_store
                && !opid.starts_with("nvvm.tcgen05_st_")
                && (matches!(opid.as_str(), "mir.store" | "mir.assert")
                    || opid.starts_with("nvvm."))
            {
                let mut used_ids = BTreeSet::new();
                for operand in op.operands() {
                    if let Some(LocalTag::TmemLoadedReg(ld_id)) = tags.get(&operand).copied() {
                        used_ids.insert(ld_id);
                    }
                    if let Some(ds) = tmem_st_must_deps.get(&operand) {
                        used_ids.extend(ds.iter().copied());
                    }
                    if let Some(ds) = tmem_may.deps_of(operand) {
                        used_ids.extend(ds.iter().copied());
                    }
                }
                for ld_id in used_ids {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemLoadUse(ld_id)));
                }
            } else if opid == "mir.call" {
                let is_from_bits = is_core_from_bits_call(&op);
                let mut used_ids = BTreeSet::new();
                for operand in op.operands() {
                    if let Some(ds) = tmem_may.call_slot_deps_of(operand) {
                        used_ids.extend(ds.iter().copied());
                    }
                    if !is_from_bits && let Some(ds) = tmem_may.deps_of(operand) {
                        used_ids.extend(ds.iter().copied());
                    }
                }
                for ld_id in used_ids {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemLoadUse(ld_id)));
                }
            } else if matches!(opid.as_str(), "mir.load" | "mir.cond_br")
                && op.get_num_operands() >= 1
                && let Some(ds) = tmem_may.deps_of(op.get_operand(0))
            {
                for &ld_id in ds {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemLoadUse(ld_id)));
                }
            }

            if opid.starts_with("nvvm.tcgen05") && !spec.tmem_lifecycle {
                return Err(reject(
                    &opid,
                    "tcgen05 operations in a #[verify] kernel require `tmem_lifecycle`",
                ));
            }

            match opid.as_str() {
                "mir.storage_live" | "mir.storage_dead" | "mir.dbg_value" | "mir.dbg_declare"
                | "mir.nop" | "mir.unroll_hint" | "mir.nounroll_hint" | "nvvm.atomic_fence" => {}
                "nvvm.bar_warp_sync" if op.get_num_operands() == 1 && op.get_num_results() == 0 => {
                    let mask_v = op.get_operand(0);
                    if matches!(
                        tags.get(&mask_v),
                        Some(
                            LocalTag::SliceParam(_, true)
                                | LocalTag::GlobalPtr(_)
                                | LocalTag::SharedPtr(_, _)
                                | LocalTag::DsmemSharedPtr(_, _)
                                | LocalTag::BarrierPtr { .. }
                                | LocalTag::ClusterBarrierAddr { .. }
                        )
                    ) {
                        return Err(reject(
                            &opid,
                            "pointer handle cannot be passed to `nvvm.bar_warp_sync`",
                        ));
                    }
                    stmts.push(MirStmt::SyncWarp(val_ids[&mask_v]));
                }
                "mir.return" => {
                    term = MirTerminator::Ret;
                }
                "mir.unreachable" => {
                    term = MirTerminator::Unreachable;
                }
                "mir.goto" if op.get_num_successors() == 1 => {
                    let dst_old = graph.idx_of(op.get_successor(0)).unwrap_or(usize::MAX);
                    let Some(&dst) = old_to_new.get(&dst_old) else {
                        term = MirTerminator::Unreachable;
                        continue;
                    };
                    if dst > new_b
                        && !loop_headers.contains(&dst)
                        && graph
                            .succs
                            .iter()
                            .filter(|ss| ss.contains(&dst_old))
                            .count()
                            == 1
                        && let Some(nb) = cur_blk_named_bar
                    {
                        blk_after_named_bar.insert(dst, nb);
                    }
                    let raw_ops: Vec<Value> = op.operands().collect();
                    let args = if dst == 0 {
                        raw_ops.iter().map(|v| val_ids[v]).collect()
                    } else {
                        expand_branch_args(&raw_ops, &val_ids, &enum_payload_ids)
                    };
                    term = MirTerminator::Goto(dst, args);
                }
                "mir.cond_br" if op.get_num_operands() >= 1 && op.get_num_successors() == 2 => {
                    let cond_v = op.get_operand(0);
                    let t_old = graph.idx_of(op.get_successor(0)).unwrap_or(usize::MAX);
                    let f_old = graph.idx_of(op.get_successor(1)).unwrap_or(usize::MAX);
                    let t_len = op.get_successor(0).deref(ctx).get_num_arguments();
                    let t_raw: Vec<Value> = (0..t_len).map(|i| op.get_operand(1 + i)).collect();
                    let f_raw: Vec<Value> = ((1 + t_len)..op.get_num_operands())
                        .map(|i| op.get_operand(i))
                        .collect();
                    let t_args = expand_branch_args(&t_raw, &val_ids, &enum_payload_ids);
                    let f_args = expand_branch_args(&f_raw, &val_ids, &enum_payload_ids);
                    match (old_to_new.get(&t_old), old_to_new.get(&f_old)) {
                        (Some(&t_dst), Some(&f_dst)) => {
                            if let Some(&gp) = opt_cond_true_param.get(&cond_v) {
                                opt_entries_by_param.entry(gp).or_default().push(t_dst);
                            } else if let Some(&gp) = opt_cond_false_param.get(&cond_v) {
                                opt_entries_by_param.entry(gp).or_default().push(f_dst);
                            } else if let Some(&gp) = lt_slice_len.get(&cond_v) {
                                guard_entries_by_param.entry(gp).or_default().push(t_dst);
                            } else if let Some(&gp) = ge_slice_len.get(&cond_v) {
                                guard_entries_by_param.entry(gp).or_default().push(f_dst);
                            }
                            term = MirTerminator::CondBr(
                                val_ids[&cond_v],
                                t_dst,
                                t_args,
                                f_dst,
                                f_args,
                            );
                        }
                        (Some(&t_dst), None) => {
                            term = MirTerminator::Goto(t_dst, t_args);
                        }
                        (None, Some(&f_dst)) => {
                            term = MirTerminator::Goto(f_dst, f_args);
                        }
                        (None, None) => term = MirTerminator::Unreachable,
                    }
                }
                "nvvm.barrier0" => {
                    cur_blk_named_bar = None;
                    stmts.push(MirStmt::SyncThreads);
                }
                "nvvm.cluster_sync" => {
                    cur_blk_named_bar = None;
                    stmts.push(MirStmt::ClusterSync(false));
                }
                "nvvm.cluster_barrier" => {
                    let mode = ClusterBarrierOp::new(op_ptr)
                        .get_attr_nvvm_cluster_barrier_mode(ctx)
                        .map(|r| r.clone())
                        .unwrap_or(ClusterBarrierModeAttr::ArriveRelaxed);
                    match mode {
                        ClusterBarrierModeAttr::Arrive | ClusterBarrierModeAttr::ArriveAligned => {
                            stmts.push(MirStmt::CfgNote(MirCfgNote::ClusterArrive(false)));
                        }
                        ClusterBarrierModeAttr::ArriveRelaxed
                        | ClusterBarrierModeAttr::ArriveRelaxedAligned => {
                            stmts.push(MirStmt::CfgNote(MirCfgNote::ClusterArrive(true)));
                        }
                        ClusterBarrierModeAttr::Wait | ClusterBarrierModeAttr::WaitAligned => {
                            cur_blk_named_bar = None;
                            stmts.push(MirStmt::ClusterSync(true));
                        }
                    }
                }
                "nvvm.elect_sync" if op.get_num_operands() == 1 && op.get_num_results() == 2 => {
                    let mask_v = op.get_operand(0);
                    let lane_res = op.get_result(0);
                    let pred_res = op.get_result(1);
                    stmts.push(MirStmt::CfgNote(MirCfgNote::WarpElect(val_ids[&mask_v])));
                    stmts.push(MirStmt::Assign(
                        val_ids[&lane_res],
                        MirRhs::OpaqueUint(opaque_ids[&lane_res], 32),
                    ));
                    stmts.push(MirStmt::Assign(val_ids[&pred_res], MirRhs::WarpElectPred));
                }
                "nvvm.barrier_cta_sync_count" | "nvvm.barrier_cta_sync_aligned_count"
                    if op.get_num_operands() == 2 && op.get_num_results() == 0 =>
                {
                    let Some(&bar_id) = const_u64_vals.get(&op.get_operand(0)) else {
                        return Err(reject(
                            &opid,
                            "`barrier_cta_sync` requires a compile-time constant barrier ID",
                        ));
                    };
                    let cnt_v = op.get_operand(1);
                    let aligned = opid == "nvvm.barrier_cta_sync_aligned_count";
                    let cta_threads =
                        u64::from(spec.block_size).saturating_mul(u64::from(spec.block_y));
                    stmts.push(MirStmt::CfgNote(MirCfgNote::NamedBarrier(
                        bar_id,
                        val_ids[&cnt_v],
                        aligned,
                    )));
                    if const_u64_vals.get(&cnt_v).copied() == Some(cta_threads) {
                        cur_blk_named_bar = None;
                        stmts.push(MirStmt::SyncThreads);
                    } else if bar_id < 16 {
                        cur_blk_named_bar = Some(bar_id);
                    }
                }
                "nvvm.cp_async_commit_group"
                    if op.get_num_operands() == 0 && op.get_num_results() == 0 =>
                {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::CpAsyncCommitGroup));
                }
                "nvvm.cp_async_wait_all"
                    if op.get_num_operands() == 0 && op.get_num_results() == 0 =>
                {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::CpAsyncWaitGroup(
                        zero_slot_vid,
                    )));
                }
                "nvvm.cp_async_wait_group"
                    if op.get_num_operands() == 1 && op.get_num_results() == 0 =>
                {
                    let mp_v = op.get_operand(0);
                    if !const_u64_vals.contains_key(&mp_v) {
                        return Err(reject(
                            &opid,
                            "`cp_async_wait_group` requires a compile-time constant group count",
                        ));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::CpAsyncWaitGroup(
                        val_ids[&mp_v],
                    )));
                }
                "nvvm.cp_async_ca_4"
                | "nvvm.cp_async_ca_8"
                | "nvvm.cp_async_ca_16"
                | "nvvm.cp_async_cg_16"
                | "nvvm.cp_async_ca_shared_global_4"
                | "nvvm.cp_async_ca_shared_global_8"
                | "nvvm.cp_async_ca_shared_global_16"
                | "nvvm.cp_async_cg_shared_global_16"
                    if op.get_num_operands() >= 2 && op.get_num_results() == 0 =>
                {
                    let (dst_v, src_v) = (op.get_operand(0), op.get_operand(1));
                    let copy_bytes: u64 = if opid.ends_with("_4") {
                        4
                    } else if opid.ends_with("_8") {
                        8
                    } else {
                        16
                    };
                    let Some(LocalTag::SharedPtr(sid, _)) = tags.get(&dst_v).copied() else {
                        return Err(reject(
                            &opid,
                            "`cp.async` destination must derive from a verified `SharedArray`",
                        ));
                    };
                    if !spec.no_oob_shared.contains(&sid) {
                        return Err(reject(
                            &opid,
                            "`cp.async` destination `SharedArray` must be listed in `no_oob_idx(...)`",
                        ));
                    }
                    let elem_bytes = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                    if elem_bytes == 0 || !copy_bytes.is_multiple_of(elem_bytes) {
                        return Err(reject(
                            &opid,
                            format!(
                                "`{opid}` {copy_bytes}B transfer is not a multiple of SharedArray {sid} element size ({elem_bytes}B)"
                            ),
                        ));
                    }
                    match tags.get(&src_v).copied() {
                        Some(LocalTag::GlobalPtr(gp)) => {
                            accessed_params.insert(gp);
                            if let Some(pair) = ptr_assert_map.remove(&src_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::Assign(
                                zero_slot_vid,
                                MirRhs::Load(val_ids[&src_v], None),
                            ));
                            stmts.push(MirStmt::Assign(zero_slot_vid, MirRhs::ConstInt(64, 0)));
                        }
                        Some(LocalTag::UnverifiedPtr) => {
                            stmts.push(MirStmt::CfgNote(MirCfgNote::UnverifiedGlobalAccess));
                        }
                        _ => {
                            return Err(reject(
                                &opid,
                                "`cp.async` source must derive from a global slice or raw global pointer",
                            ));
                        }
                    }
                    accessed_shared.insert(sid);
                    if let Some(pair) = ptr_assert_map.remove(&dst_v)
                        && !candidate_asserts.contains(&pair)
                    {
                        candidate_asserts.push(pair);
                    }
                    let elems = copy_bytes / elem_bytes;
                    let base_vid = val_ids[&dst_v];
                    stmts.push(MirStmt::Store(base_vid, zero_slot_vid, true));
                    for k in 1..elems {
                        let k_vid = next_var_id;
                        next_var_id += 1;
                        let off_vid = next_var_id;
                        next_var_id += 1;
                        stmts.push(MirStmt::Assign(k_vid, MirRhs::ConstInt(64, u128::from(k))));
                        stmts.push(MirStmt::Assign(off_vid, MirRhs::PtrOffset(base_vid, k_vid)));
                        stmts.push(MirStmt::Store(off_vid, zero_slot_vid, true));
                    }
                }
                "nvvm.grid_dependency_wait" => {
                    if !spec.uniform_barriers {
                        return Err(reject(
                            &opid,
                            "`grid::dependency::wait` in a `#[verify]` kernel requires `uniform_barriers`",
                        ));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::GridDepWait));
                }
                "nvvm.grid_dependency_launch_dependents" => {
                    if !spec.uniform_barriers {
                        return Err(reject(
                            &opid,
                            "`grid::dependency::trigger_dependents` in a `#[verify]` kernel requires `uniform_barriers`",
                        ));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::GridDepTrigger));
                }
                "nvvm.fence_proxy_async_shared_cta"
                | "nvvm.fence_mbarrier_init_release_cluster"
                | "nvvm.fence_acquire_shared_cluster_cluster"
                | "nvvm.fence_proxy_async_generic_acquire_shared_cluster_cluster"
                | "nvvm.fence_proxy_async_generic_release_shared_cta_cluster" => {
                    if opid == "nvvm.fence_proxy_async_shared_cta" {
                        stmts.push(MirStmt::CfgNote(MirCfgNote::ProxyFenceAsyncShared));
                    }
                }
                "nvvm.mapa_shared_cluster"
                    if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                {
                    let (ptr_v, rank_v, res) =
                        (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    has_cluster_rank_checks = true;
                    stmts.push(MirStmt::ClusterRankCheck(val_ids[&rank_v]));
                    match tags.get(&ptr_v).copied() {
                        Some(LocalTag::SharedPtr(sid, sz) | LocalTag::DsmemSharedPtr(sid, sz)) => {
                            if !spec.no_oob_shared.contains(&sid) {
                                return Err(reject(
                                    &opid,
                                    "`map_shared_rank` target `SharedArray` must be listed in `no_oob_idx(...)`",
                                ));
                            }
                            tags.insert(res, LocalTag::DsmemSharedPtr(sid, sz));
                            if let Some(&pair) = ptr_assert_map.get(&ptr_v) {
                                ptr_assert_map.insert(res, pair);
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::MapSharedRank(val_ids[&ptr_v], val_ids[&rank_v]),
                            ));
                        }
                        Some(btag @ LocalTag::BarrierPtr { .. }) => {
                            tags.insert(res, btag);
                            if let Some(&sv) = bar_slot_vars.get(&ptr_v) {
                                bar_slot_vars.insert(res, sv);
                            }
                            if let Some(&pair) = ptr_assert_map.get(&ptr_v) {
                                ptr_assert_map.insert(res, pair);
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::MapSharedRank(val_ids[&ptr_v], val_ids[&rank_v]),
                            ));
                        }
                        _ => {
                            return Err(reject(
                                &opid,
                                "`map_shared_rank` requires a verified `SharedArray` or static `Barrier` pointer",
                            ));
                        }
                    }
                }
                "nvvm.mbarrier_init_shared" => {
                    let (
                        Some(bar_v),
                        Some(LocalTag::BarrierPtr { bar_id, shared_opt }),
                        Some(count_v),
                    ) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                        op.operands().nth(1),
                    )
                    else {
                        return Err(reject(
                            &opid,
                            "mbarrier_init requires a static Barrier pointer and arrival count operand",
                        ));
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::MbarInit(
                        bar_id,
                        val_ids[&count_v],
                    )));
                }
                "nvvm.mbarrier_inval_shared" => {
                    let (Some(bar_v), Some(LocalTag::BarrierPtr { bar_id, shared_opt })) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                    ) else {
                        return Err(reject(
                            &opid,
                            "mbarrier_inval requires a static Barrier pointer",
                        ));
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::MbarInval(bar_id)));
                }
                "nvvm.mbarrier_arrive_shared"
                | "nvvm.mbarrier_arrive_cluster"
                | "nvvm.mbarrier_arrive_cluster_relaxed" => {
                    let (Some(bar_v), Some(bar_tag)) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                    ) else {
                        return Err(reject(
                            &opid,
                            "mbarrier_arrive requires a static Barrier pointer",
                        ));
                    };
                    let (bar_id, shared_opt, is_prechecked_addr) = match bar_tag {
                        LocalTag::BarrierPtr { bar_id, shared_opt } => (bar_id, shared_opt, false),
                        LocalTag::ClusterBarrierAddr { bar_id, shared_opt } => {
                            (bar_id, shared_opt, true)
                        }
                        _ => {
                            return Err(reject(
                                &opid,
                                "mbarrier_arrive requires a static Barrier pointer",
                            ));
                        }
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if !is_prechecked_addr {
                            if let Some(pair) = ptr_assert_map.remove(&bar_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                        }
                    }
                    let slot_vid = if shared_opt.is_some() {
                        bar_slot_vars.get(&bar_v).copied().ok_or_else(|| {
                            reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` pointer requires a resolved element slot index",
                            )
                        })?
                    } else {
                        zero_slot_vid
                    };
                    let is_cluster = opid != "nvvm.mbarrier_arrive_shared";
                    let is_relaxed = opid == "nvvm.mbarrier_arrive_cluster_relaxed";
                    if is_cluster {
                        stmts.push(MirStmt::CfgNote(MirCfgNote::MbarClusterAddr(
                            bar_id,
                            val_ids[&bar_v],
                        )));
                    }
                    stmts.push(MirStmt::MbarArrive(
                        bar_id,
                        slot_vid,
                        !is_relaxed,
                        is_cluster,
                    ));
                    if op.get_num_results() == 1 {
                        stmts.push(MirStmt::Assign(
                            val_ids[&op.get_result(0)],
                            MirRhs::OpaqueVal,
                        ));
                    }
                }
                "nvvm.mbarrier_arrive_expect_tx_shared"
                | "nvvm.mbarrier_arrive_expect_tx_cluster" => {
                    let (
                        Some(bar_v),
                        Some(LocalTag::BarrierPtr { bar_id, shared_opt }),
                        Some(tx_v),
                    ) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                        op.operands().nth(1),
                    )
                    else {
                        return Err(reject(
                            &opid,
                            "mbarrier_arrive_expect_tx requires a static Barrier pointer and byte count operand",
                        ));
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    let slot_vid = if shared_opt.is_some() {
                        bar_slot_vars.get(&bar_v).copied().ok_or_else(|| {
                            reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` pointer requires a resolved element slot index",
                            )
                        })?
                    } else {
                        zero_slot_vid
                    };
                    let is_cluster = opid == "nvvm.mbarrier_arrive_expect_tx_cluster";
                    stmts.push(MirStmt::MbarArriveExpectTx(
                        bar_id,
                        slot_vid,
                        val_ids[&tx_v],
                        is_cluster,
                    ));
                    if op.get_num_results() == 1 {
                        stmts.push(MirStmt::Assign(
                            val_ids[&op.get_result(0)],
                            MirRhs::OpaqueVal,
                        ));
                    }
                }
                "nvvm.mbarrier_try_wait_parity_shared"
                | "nvvm.mbarrier_try_wait_shared"
                | "nvvm.mbarrier_test_wait_shared"
                | "nvvm.mbarrier_try_wait_parity_cluster"
                | "nvvm.mbarrier_try_wait_parity_cluster_relaxed"
                    if op.get_num_results() == 1 =>
                {
                    let (Some(bar_v), Some(LocalTag::BarrierPtr { bar_id, shared_opt })) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                    ) else {
                        return Err(reject(
                            &opid,
                            "mbarrier_try_wait requires a static Barrier pointer",
                        ));
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    let slot_vid = if shared_opt.is_some() {
                        bar_slot_vars.get(&bar_v).copied().ok_or_else(|| {
                            reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` pointer requires a resolved element slot index",
                            )
                        })?
                    } else {
                        zero_slot_vid
                    };
                    let parity_vid = op
                        .operands()
                        .nth(1)
                        .map_or(zero_slot_vid, |pv| val_ids[&pv]);
                    let wait_kind = match opid.as_str() {
                        "nvvm.mbarrier_try_wait_parity_cluster" => MirWaitKind::ClusterAcquire,
                        "nvvm.mbarrier_try_wait_parity_cluster_relaxed" => {
                            MirWaitKind::ClusterRelaxed
                        }
                        _ => MirWaitKind::CtaAcquire,
                    };
                    let res = op.get_result(0);
                    stmts.push(MirStmt::Assign(
                        val_ids[&res],
                        MirRhs::MbarTryWait(bar_id, slot_vid, parity_vid, wait_kind),
                    ));
                }
                _ if opid.starts_with("nvvm.cp_async_bulk") => {
                    if opid == "nvvm.cp_async_bulk_commit_group" && op.get_num_operands() == 0 {
                        stmts.push(MirStmt::CfgNote(MirCfgNote::TmaCommitGroup));
                    } else if matches!(
                        opid.as_str(),
                        "nvvm.cp_async_bulk_wait_group_read" | "nvvm.cp_async_bulk_wait_group"
                    ) && op.get_num_operands() == 1
                    {
                        let mp_v = op.get_operand(0);
                        stmts.push(MirStmt::CfgNote(MirCfgNote::TmaWaitGroupRead(
                            val_ids[&mp_v],
                        )));
                    } else if opid.starts_with("nvvm.cp_async_bulk_tensor_s2g") {
                        let (Some(smem_v), Some(LocalTag::SharedPtr(sid, _))) = (
                            op.operands().next(),
                            op.operands().next().and_then(|v| tags.get(&v).copied()),
                        ) else {
                            return Err(reject(
                                &opid,
                                "`cp_async_bulk_tensor_s2g` requires a verified `SharedArray` source",
                            ));
                        };
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`cp_async_bulk_tensor_s2g` source `SharedArray` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&smem_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::TmaCopyS2G(val_ids[&smem_v]));
                    } else if !opid.starts_with("nvvm.cp_async_bulk_tensor_g2s") {
                        return Err(reject(
                            &opid,
                            format!("unsupported async bulk operation `{opid}`"),
                        ));
                    } else {
                        let (
                            Some(smem_v),
                            Some(LocalTag::SharedPtr(sid, _)),
                            Some(bar_v),
                            Some(LocalTag::BarrierPtr { bar_id, shared_opt }),
                        ) = (
                            op.operands().next(),
                            op.operands().next().and_then(|v| tags.get(&v).copied()),
                            op.operands().nth(1),
                            op.operands().nth(1).and_then(|v| tags.get(&v).copied()),
                        )
                        else {
                            return Err(reject(
                                &opid,
                                "`cp_async_bulk_tensor_g2s` requires a verified `SharedArray` destination and static `Barrier`",
                            ));
                        };
                        if let Some((bar_sid, _)) = shared_opt {
                            if !spec.no_oob_shared.contains(&bar_sid) {
                                return Err(reject(
                                    &opid,
                                    "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                                ));
                            }
                            accessed_shared.insert(bar_sid);
                            if let Some(pair) = ptr_assert_map.remove(&bar_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                        }
                        let elem_bytes = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                        if elem_bytes == 0 {
                            return Err(reject(
                                &opid,
                                "cannot determine SharedArray element byte size for async bulk copy",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&smem_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        let slot_vid = if shared_opt.is_some() {
                            bar_slot_vars.get(&bar_v).copied().ok_or_else(|| {
                                reject(
                                    &opid,
                                    "`SharedArray<Barrier, ...>` pointer requires a resolved element slot index",
                                )
                            })?
                        } else {
                            zero_slot_vid
                        };
                        let is_cg2 = opid.ends_with("_cg2");
                        let is_multicast = opid.contains("multicast");
                        if is_multicast && spec.cluster_dim_x > 1 {
                            let mask_opt = op
                                .operands()
                                .skip(2)
                                .find(|&v| mir_uint_width(ctx, v.get_type(ctx)) == 16);
                            if let Some(mask_v) = mask_opt {
                                stmts.push(MirStmt::CfgNote(MirCfgNote::MulticastMask(
                                    val_ids[&mask_v],
                                )));
                            }
                        }
                        stmts.push(MirStmt::TmaCopyG2S(
                            val_ids[&smem_v],
                            bar_id,
                            slot_vid,
                            is_cg2,
                            is_multicast,
                        ));
                    }
                }
                "nvvm.clc_try_cancel" | "nvvm.clc_try_cancel_multicast" => {
                    let (
                        Some(resp_v),
                        Some(LocalTag::SharedPtr(sid, _)),
                        Some(bar_v),
                        Some(LocalTag::BarrierPtr { bar_id, shared_opt }),
                    ) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                        op.operands().nth(1),
                        op.operands().nth(1).and_then(|v| tags.get(&v).copied()),
                    )
                    else {
                        return Err(reject(
                            &opid,
                            "`clc_try_cancel` requires a verified `SharedArray` response buffer and static `Barrier`",
                        ));
                    };
                    if !spec.no_oob_shared.contains(&sid) || !spec.no_data_race.contains(&sid) {
                        return Err(reject(
                            &opid,
                            "`clc_try_cancel` response buffer must be listed in `no_oob_idx` and `no_data_race`",
                        ));
                    }
                    if let Some((bar_sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&bar_sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(bar_sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    let elem_bytes = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                    if elem_bytes == 0 {
                        return Err(reject(
                            &opid,
                            "cannot determine element byte size for `clc_try_cancel` response buffer",
                        ));
                    }
                    accessed_shared.insert(sid);
                    if let Some(pair) = ptr_assert_map.remove(&resp_v)
                        && !candidate_asserts.contains(&pair)
                    {
                        candidate_asserts.push(pair);
                    }
                    let slot_vid = if shared_opt.is_some() {
                        bar_slot_vars.get(&bar_v).copied().ok_or_else(|| {
                            reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` pointer requires a resolved element slot index",
                            )
                        })?
                    } else {
                        zero_slot_vid
                    };
                    let is_multicast = opid == "nvvm.clc_try_cancel_multicast";
                    stmts.push(MirStmt::ClcTryCancel(
                        val_ids[&resp_v],
                        bar_id,
                        slot_vid,
                        is_multicast,
                    ));
                }
                "nvvm.clc_query_is_canceled"
                | "nvvm.clc_query_get_first_ctaid_x"
                | "nvvm.clc_query_get_first_ctaid_y"
                | "nvvm.clc_query_get_first_ctaid_z"
                    if op.get_num_results() == 1 =>
                {
                    let res = op.get_result(0);
                    let w = mir_uint_width(ctx, res.get_type(ctx));
                    let rhs = if w > 1 {
                        match op.operands().next() {
                            Some(v) => MirRhs::CtaUint1(opaque_ids[&res], w, val_ids[&v]),
                            None => MirRhs::OpaqueUint(opaque_ids[&res], w),
                        }
                    } else {
                        match op.operands().next() {
                            Some(v) => MirRhs::CtaUnary(val_ids[&v]),
                            None => MirRhs::CtaConst,
                        }
                    };
                    stmts.push(MirStmt::Assign(val_ids[&res], rhs));
                }
                "nvvm.cvta_generic_to_shared_offset"
                | "nvvm.cvta_generic_to_cluster_shared_offset"
                    if op.get_num_operands() == 1 && op.get_num_results() == 1 =>
                {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    match tags.get(&src).copied() {
                        Some(LocalTag::SharedPtr(sid, _)) => {
                            if !spec.no_oob_shared.contains(&sid)
                                || !spec.no_data_race.contains(&sid)
                            {
                                return Err(reject(
                                    &opid,
                                    "`cvta_generic_to_shared_offset` must target a `SharedArray` listed in `no_oob_idx` and `no_data_race`",
                                ));
                            }
                            tags.insert(res, LocalTag::SmemDescSource(sid));
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::CvtaShared(val_ids[&src]),
                            ));
                        }
                        Some(LocalTag::BarrierPtr { bar_id, shared_opt }) => {
                            if let Some((bar_sid, _)) = shared_opt {
                                if !spec.no_oob_shared.contains(&bar_sid) {
                                    return Err(reject(
                                        &opid,
                                        "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                                    ));
                                }
                                accessed_shared.insert(bar_sid);
                                if let Some(pair) = ptr_assert_map.remove(&src)
                                    && !candidate_asserts.contains(&pair)
                                {
                                    candidate_asserts.push(pair);
                                }
                                stmts.push(MirStmt::BarrierSlotCheck(val_ids[&src]));
                            }
                            if let Some(&sv) = bar_slot_vars.get(&src) {
                                bar_slot_vars.insert(res, sv);
                            }
                            tags.insert(res, LocalTag::ClusterBarrierAddr { bar_id, shared_opt });
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::CvtaShared(val_ids[&src]),
                            ));
                        }
                        _ => {
                            return Err(reject(
                                &opid,
                                "`cvta_generic_to_shared_offset` must target a verified `SharedArray` or static `Barrier`",
                            ));
                        }
                    }
                }
                "nvvm.tcgen05_alloc" | "nvvm.tcgen05_alloc_cg2" => {
                    let is_cg2 = opid.ends_with("_cg2");
                    let (Some(ptr_v), Some(LocalTag::SharedPtr(sid, _)), Some(cols_v)) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                        op.operands().nth(1),
                    ) else {
                        return Err(reject(
                            &opid,
                            "`tcgen05_alloc` requires a verified `SharedArray<u32, ...>` slot and column count operand",
                        ));
                    };
                    if !spec.no_oob_shared.contains(&sid) || !spec.no_data_race.contains(&sid) {
                        return Err(reject(
                            &opid,
                            "`tcgen05_alloc` shared-memory address slot must be listed in `no_oob_idx` and `no_data_race`",
                        ));
                    }
                    accessed_shared.insert(sid);
                    if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                        && !candidate_asserts.contains(&pair)
                    {
                        candidate_asserts.push(pair);
                    }
                    stmts.push(MirStmt::TmemAlloc(
                        val_ids[&ptr_v],
                        val_ids[&cols_v],
                        is_cg2,
                    ));
                }
                "nvvm.tcgen05_dealloc" | "nvvm.tcgen05_dealloc_cg2" => {
                    let is_cg2 = opid.ends_with("_cg2");
                    let (Some(addr_v), Some(LocalTag::TmemAddr), Some(cols_v)) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                        op.operands().nth(1),
                    ) else {
                        return Err(reject(
                            &opid,
                            "`tcgen05_dealloc` requires the base `TMEM` address loaded from `TMEM_ADDR` and column count operand",
                        ));
                    };
                    stmts.push(MirStmt::TmemDealloc(
                        val_ids[&addr_v],
                        val_ids[&cols_v],
                        is_cg2,
                    ));
                }
                "nvvm.tcgen05_relinquish_alloc_permit"
                | "nvvm.tcgen05_relinquish_alloc_permit_cg2" => {
                    let is_cg2 = opid.ends_with("_cg2");
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemRelinquishPermit(is_cg2)));
                }
                _ if opid.starts_with("nvvm.tcgen05_mma")
                    || opid.starts_with("nvvm.tcgen05_cp") =>
                {
                    let Some(tmem_v) = op.operands().next() else {
                        return Err(reject(&opid, "missing TMEM operand"));
                    };
                    if !matches!(tags.get(&tmem_v), Some(LocalTag::TmemAddr)) {
                        return Err(reject(
                            &opid,
                            format!(
                                "`{opid}` destination operand must derive from an allocated `TMEM` base address"
                            ),
                        ));
                    }
                    let is_cg2 = opid.ends_with("_cg2");
                    let mut desc_vars = Vec::new();
                    for (arg_pos, operand) in op.operands().enumerate().skip(1) {
                        if !operand
                            .get_type(ctx)
                            .deref(ctx)
                            .downcast_ref::<IntegerType>()
                            .is_some_and(|i| i.width() == 64)
                        {
                            continue;
                        }
                        let Some(LocalTag::SmemDescSource(sid)) = tags.get(&operand).copied()
                        else {
                            return Err(reject(
                                &opid,
                                format!(
                                    "`{opid}` 64-bit SMEM descriptor operand {arg_pos} must derive from `cvta_generic_to_shared_offset` on a verified `SharedArray`"
                                ),
                            ));
                        };
                        let elem_bytes = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                        if elem_bytes == 0 {
                            return Err(reject(
                                &opid,
                                "cannot determine element byte width for `tcgen05` SMEM descriptor",
                            ));
                        }
                        accessed_shared.insert(sid);
                        desc_vars.push(val_ids[&operand]);
                    }
                    if opid.starts_with("nvvm.tcgen05_cp") {
                        let (height_lanes, width_cols) =
                            parse_tcgen05_cp_shape(&opid).ok_or_else(|| {
                                reject(&opid, format!("unrecognized `tcgen05_cp` shape `{opid}`"))
                            })?;
                        let Some(&dv) = desc_vars.first() else {
                            return Err(reject(&opid, "missing 64-bit SMEM descriptor operand"));
                        };
                        stmts.push(MirStmt::Tcgen05Cp(
                            val_ids[&tmem_v],
                            dv,
                            height_lanes,
                            width_cols,
                            is_cg2,
                        ));
                    } else {
                        let idesc_v = op
                            .operands()
                            .skip(1)
                            .find(|v| {
                                v.get_type(ctx)
                                    .deref(ctx)
                                    .downcast_ref::<IntegerType>()
                                    .is_some_and(|i| i.width() == 32)
                            })
                            .ok_or_else(|| {
                                reject(&opid, format!("`{opid}` missing 32-bit `idesc` operand"))
                            })?;
                        stmts.push(MirStmt::Tcgen05Mma(
                            val_ids[&tmem_v],
                            val_ids[&idesc_v],
                            desc_vars,
                            is_cg2,
                        ));
                    }
                }
                _ if opid.starts_with("nvvm.tcgen05_ld_") && op.get_num_results() >= 1 => {
                    let (height_lanes, width_cols) =
                        parse_tcgen05_ld_shape(&opid).ok_or_else(|| {
                            reject(&opid, format!("unrecognized `tcgen05_ld` shape `{opid}`"))
                        })?;
                    let Some(tmem_v) = op.operands().next() else {
                        return Err(reject(&opid, "missing TMEM address operand"));
                    };
                    if !matches!(tags.get(&tmem_v), Some(LocalTag::TmemAddr)) {
                        return Err(reject(
                            &opid,
                            "`tcgen05_ld` operand must derive from an allocated `TMEM` base address",
                        ));
                    }
                    let ld_id = tmem_ld_id_map.get(&(old_b, op_idx)).copied().unwrap_or(0);
                    unawaited_tmem_lds.insert(ld_id);
                    stmts.push(MirStmt::Tcgen05Ld(
                        ld_id,
                        val_ids[&tmem_v],
                        height_lanes,
                        width_cols,
                    ));
                    for r_idx in 0..op.get_num_results() {
                        let res = op.get_result(r_idx);
                        tags.insert(res, LocalTag::TmemLoadedReg(ld_id));
                        stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                    }
                }
                "nvvm.tcgen05_load_wait" => {
                    unawaited_tmem_lds.clear();
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemLoadWait));
                }
                _ if opid.starts_with("nvvm.tcgen05_commit") => {
                    let (Some(bar_v), Some(LocalTag::BarrierPtr { bar_id, shared_opt })) = (
                        op.operands().next(),
                        op.operands().next().and_then(|v| tags.get(&v).copied()),
                    ) else {
                        return Err(reject(
                            &opid,
                            "tcgen05_commit requires a static Barrier pointer",
                        ));
                    };
                    if let Some((sid, _)) = shared_opt {
                        if !spec.no_oob_shared.contains(&sid) {
                            return Err(reject(
                                &opid,
                                "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                            ));
                        }
                        accessed_shared.insert(sid);
                        if let Some(pair) = ptr_assert_map.remove(&bar_v)
                            && !candidate_asserts.contains(&pair)
                        {
                            candidate_asserts.push(pair);
                        }
                        stmts.push(MirStmt::BarrierSlotCheck(val_ids[&bar_v]));
                    }
                    let is_cg2 = opid.ends_with("_cg2");
                    let is_multicast = opid.contains("multicast");
                    if is_multicast && spec.cluster_dim_x > 1 && op.get_num_operands() >= 2 {
                        let mask_v = op.get_operand(1);
                        stmts.push(MirStmt::CfgNote(MirCfgNote::MulticastMask(
                            val_ids[&mask_v],
                        )));
                    }
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemCommit(
                        bar_id,
                        is_cg2,
                        is_multicast,
                    )));
                }
                _ if opid.starts_with("nvvm.tcgen05_st_")
                    && op.get_num_operands() >= 2
                    && op.get_num_results() == 0 =>
                {
                    let (height_lanes, width_cols) =
                        parse_tcgen05_st_shape(&opid).ok_or_else(|| {
                            reject(&opid, format!("unrecognized `tcgen05_st` shape `{opid}`"))
                        })?;
                    let tmem_v = op.get_operand(0);
                    if !matches!(tags.get(&tmem_v), Some(LocalTag::TmemAddr)) {
                        return Err(reject(
                            &opid,
                            "`tcgen05_st` destination operand must derive from an allocated `TMEM` base address",
                        ));
                    }
                    let mut consumed = BTreeSet::new();
                    for val_op in op.operands().skip(1) {
                        if let Some(LocalTag::TmemLoadedReg(ld_id)) = tags.get(&val_op).copied() {
                            consumed.insert(ld_id);
                        }
                        if let Some(ds) = tmem_st_must_deps.get(&val_op) {
                            consumed.extend(ds.iter().copied());
                        }
                    }
                    let drains_loads = consumed.iter().any(|id| unawaited_tmem_lds.contains(id));
                    pending_st_retired_lds.extend(
                        consumed
                            .into_iter()
                            .filter(|id| unawaited_tmem_lds.contains(id)),
                    );
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemStore(drains_loads)));
                    stmts.push(MirStmt::TmemAccess(
                        val_ids[&tmem_v],
                        height_lanes,
                        width_cols,
                        true,
                    ));
                }
                "nvvm.tcgen05_store_wait" => {
                    let retired: Vec<usize> = std::mem::take(&mut pending_st_retired_lds)
                        .into_iter()
                        .collect();
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemStoreWait(retired)));
                }
                "nvvm.tcgen05_fence_before_thread_sync" => {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemFenceBeforeSync));
                }
                "nvvm.tcgen05_fence_after_thread_sync" => {
                    stmts.push(MirStmt::CfgNote(MirCfgNote::TmemFenceAfterSync));
                }
                "nvvm.tcgen05_smem_descriptor"
                    if op.get_num_operands() == 6 && op.get_num_results() == 1 =>
                {
                    let src = op.get_operand(0);
                    let res = op.get_result(0);
                    let src_vid = val_ids[&src];
                    let res_vid = val_ids[&res];
                    if let Some(LocalTag::SmemDescSource(sid)) = tags.get(&src).copied()
                        && !smem_desc_ready.contains(&src_vid)
                    {
                        smem_desc_ready.insert(res_vid);
                        tags.insert(res, LocalTag::SmemDescSource(sid));
                    } else {
                        tags.remove(&res);
                    }
                    stmts.push(MirStmt::Assign(
                        res_vid,
                        MirRhs::Tcgen05SmemDesc(
                            src_vid,
                            val_ids[&op.get_operand(1)],
                            val_ids[&op.get_operand(2)],
                            val_ids[&op.get_operand(3)],
                            val_ids[&op.get_operand(4)],
                            val_ids[&op.get_operand(5)],
                        ),
                    ));
                }
                _ if opid.starts_with("nvvm.tcgen05") => {
                    return Err(reject(
                        &opid,
                        format!("unsupported `tcgen05` operation `{opid}` in verified kernel"),
                    ));
                }
                "mir.assert" if op.get_num_operands() == 1 => {
                    let aid = next_assert_id;
                    next_assert_id += 1;
                    let cv = op.get_operand(0);
                    stmts.push(MirStmt::AssertCond(aid, val_ids[&cv]));
                    let slice_gp = lt_slice_len.get(&cv).copied();
                    let shared_bnd = lt_const_bound.get(&cv).copied();
                    if let Some(gp) = slice_gp {
                        pending_asserts.push(PendingAssert {
                            assert_id: aid,
                            op_ptr,
                            idx_val: cv,
                            slice_param: Some(gp),
                            shared_bound: None,
                        });
                    } else if let Some((idx_v, bnd)) = shared_bnd {
                        pending_asserts.push(PendingAssert {
                            assert_id: aid,
                            op_ptr,
                            idx_val: idx_v,
                            slice_param: None,
                            shared_bound: Some(bnd),
                        });
                    }
                }
                "mir.store" if op.get_num_operands() >= 2 => {
                    let (ptr_v, val_v) = (op.get_operand(0), op.get_operand(1));
                    if matches!(
                        tags.get(&val_v),
                        Some(
                            LocalTag::SliceParam(_, true)
                                | LocalTag::GlobalPtr(_)
                                | LocalTag::SharedPtr(_, _)
                                | LocalTag::DsmemSharedPtr(_, _)
                                | LocalTag::BarrierPtr { .. }
                                | LocalTag::ClusterBarrierAddr { .. }
                        )
                    ) {
                        return Err(reject(
                            "mir.store",
                            "verified slice, shared-memory, or mbarrier pointer cannot escape by being stored to memory",
                        ));
                    }
                    let vty = val_v.get_type(ctx);
                    let vtag = tags.get(&val_v).copied();
                    let is_wrap = matches!(
                        vtag,
                        Some(
                            LocalTag::Index1DWrapper(_)
                                | LocalTag::ScalarWrapper(_)
                                | LocalTag::SmemDescSource(_)
                        )
                    );
                    let allow_scalar = !is_multi_field_aggregate(ctx, vty)
                        && (!is_composite_aggregate(ctx, vty) || is_wrap);
                    if let Some(&(alloca, fi)) = stack_field_ptrs.get(&ptr_v) {
                        if !non_disjoint_allocas.contains(&alloca) {
                            if allow_scalar {
                                let entry = alloca_vars.entry(alloca).or_default();
                                if entry.len() <= fi {
                                    entry.resize(fi + 1, None);
                                }
                                entry[fi] = Some((val_ids[&val_v], vtag));
                            } else if let Some(entry) = alloca_vars.get_mut(&alloca) {
                                if fi < entry.len() {
                                    entry[fi] = None;
                                }
                                trim_trailing_none(entry);
                                if entry.is_empty() {
                                    alloca_vars.remove(&alloca);
                                }
                            }
                        }
                    } else if let Some(&root) = stack_root_ptrs.get(&ptr_v)
                        && !non_disjoint_allocas.contains(&root)
                    {
                        if let Some(mut flds) = struct_fields.get(&val_v).cloned() {
                            trim_trailing_none(&mut flds);
                            if flds.is_empty() {
                                alloca_vars.remove(&root);
                            } else {
                                alloca_vars.insert(root, flds);
                            }
                        } else if allow_scalar {
                            alloca_vars.insert(root, vec![Some((val_ids[&val_v], vtag))]);
                        } else {
                            alloca_vars.remove(&root);
                        }
                    }
                    match tags.get(&ptr_v).copied() {
                        Some(LocalTag::StackSlot) => {}
                        Some(LocalTag::UnverifiedPtr) => {
                            stmts.push(MirStmt::CfgNote(MirCfgNote::UnverifiedGlobalAccess));
                        }
                        Some(LocalTag::GlobalPtr(p)) => {
                            if matches!(params.get(p), Some(MirParamKind::Slice(false))) {
                                return Err(reject(
                                    "mir.store",
                                    format!(
                                        "cannot store through read-only slice parameter {p} (`&[T]`) in verified kernel `{kernel_name}`"
                                    ),
                                ));
                            }
                            let expected_eb = slice_elem_bytes.get(&p).copied().unwrap_or(0);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.store",
                                    format!(
                                        "pointer cast changed slice parameter {p} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_params.insert(p);
                            written_params.insert(p);
                            let wb = write_blocks_by_param.entry(p).or_default();
                            if !wb.contains(&new_b) {
                                wb.push(new_b);
                            }
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::Store(val_ids[&ptr_v], val_ids[&val_v], false));
                        }
                        Some(LocalTag::SharedPtr(sid, _)) => {
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.store",
                                    format!(
                                        "pointer cast changed SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_shared.insert(sid);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::Store(val_ids[&ptr_v], val_ids[&val_v], false));
                        }
                        Some(LocalTag::DsmemSharedPtr(sid, _)) => {
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.store",
                                    format!(
                                        "pointer cast changed DSMEM SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_shared.insert(sid);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            stmts.push(MirStmt::Store(val_ids[&ptr_v], val_ids[&val_v], false));
                        }
                        _ => {
                            return Err(reject(
                                "mir.store",
                                format!(
                                    "unmodeled raw-pointer store in verified kernel `{kernel_name}`"
                                ),
                            ));
                        }
                    }
                }
                "mir.alloca" if op.get_num_results() == 1 => {
                    let res = op.get_result(0);
                    tags.insert(res, LocalTag::StackSlot);
                    stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                }
                "mir.field_addr" if op.get_num_operands() == 1 && op.get_num_results() == 1 => {
                    let base = op.get_operand(0);
                    let res = op.get_result(0);
                    if let Some(&t) = tags.get(&base) {
                        tags.insert(res, t);
                    }
                    if matches!(tags.get(&base), Some(LocalTag::BarrierPtr { .. })) {
                        if let Some(&sv) = bar_slot_vars.get(&base) {
                            bar_slot_vars.insert(res, sv);
                        }
                        if let Some(&pair) = ptr_assert_map.get(&base) {
                            ptr_assert_map.insert(res, pair);
                        }
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(val_ids[&base])));
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                    }
                }
                "mir.construct_struct" | "mir.construct_tuple" | "mir.construct_array"
                    if op.get_num_results() == 1 =>
                {
                    let res = op.get_result(0);
                    for ov in op.operands() {
                        if matches!(
                            tags.get(&ov),
                            Some(
                                LocalTag::SliceParam(_, true)
                                    | LocalTag::GlobalPtr(_)
                                    | LocalTag::SharedPtr(_, _)
                                    | LocalTag::DsmemSharedPtr(_, _)
                                    | LocalTag::BarrierPtr { .. }
                                    | LocalTag::ClusterBarrierAddr { .. }
                                    | LocalTag::ConflictingPtr
                            )
                        ) {
                            return Err(reject(
                                &opid,
                                "verified slice, shared-memory, or mbarrier pointer cannot escape into aggregate",
                            ));
                        }
                    }
                    let flds: Vec<SparseFieldEntry> = op
                        .operands()
                        .map(|v| Some((val_ids[&v], tags.get(&v).copied())))
                        .collect();
                    let multi = is_multi_field_aggregate(ctx, res.get_type(ctx));
                    if flds.iter().flatten().any(|(_, t)| {
                        matches!(
                            t,
                            Some(LocalTag::UnverifiedPtr | LocalTag::SliceParam(_, false))
                        )
                    }) {
                        tags.insert(res, LocalTag::UnverifiedPtr);
                    } else if !multi
                        && let Some(Some((
                            _,
                            Some(t @ (LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_))),
                        ))) = flds.first().copied()
                    {
                        tags.insert(res, t);
                    }
                    struct_fields.insert(res, flds);
                    stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                }
                "mir.extract_array_element" | "mir.array_element_addr"
                    if op.get_num_operands() >= 1 && op.get_num_results() == 1 =>
                {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    match tags.get(&src).copied() {
                        Some(t @ LocalTag::TmemLoadedReg(_))
                            if !is_multi_field_aggregate(ctx, src.get_type(ctx)) =>
                        {
                            tags.insert(res, t);
                        }
                        Some(LocalTag::UnverifiedPtr) => {
                            tags.insert(res, LocalTag::UnverifiedPtr);
                        }
                        Some(LocalTag::StackSlot) if opid == "mir.array_element_addr" => {
                            tags.insert(res, LocalTag::StackSlot);
                        }
                        _ => {}
                    }
                    if op.get_num_operands() >= 2 {
                        let idx_v = op.get_operand(1);
                        if let Some(pos) =
                            pending_asserts.iter().rposition(|pa| pa.idx_val == idx_v)
                        {
                            pending_asserts.remove(pos);
                        }
                    }
                    stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                }
                "mir.insert_field" if op.get_num_operands() == 2 && op.get_num_results() == 1 => {
                    let (base_s, fv, res) =
                        (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    let idx_opt = attribute_field_index(&op.attributes, "insert_index")
                        .or_else(|| attribute_field_index(&op.attributes, "index"))
                        .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                    if let Some(idx) = idx_opt
                        && is_disjoint_product_type(ctx, res.get_type(ctx))
                    {
                        let mut flds = struct_fields.get(&base_s).cloned().unwrap_or_default();
                        let i = idx as usize;
                        if flds.len() <= i {
                            flds.resize(i + 1, None);
                        }
                        flds[i] = Some((val_ids[&fv], tags.get(&fv).copied()));
                        if !is_multi_field_aggregate(ctx, res.get_type(ctx))
                            && let Some(Some((
                                _,
                                Some(
                                    t @ (LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_)),
                                ),
                            ))) = flds.first().copied()
                        {
                            tags.insert(res, t);
                        } else if matches!(
                            tags.get(&res),
                            Some(LocalTag::SmemDescSource(_) | LocalTag::TmemLoadedReg(_))
                        ) {
                            tags.remove(&res);
                        }
                        trim_trailing_none(&mut flds);
                        struct_fields.insert(res, flds);
                    } else {
                        struct_fields.remove(&res);
                    }
                    stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                }
                "mir.construct_enum" if op.get_num_results() == 1 => {
                    let res = op.get_result(0);
                    let pid = enum_payload_ids[&res];
                    match attribute_field_index(&op.attributes, "construct_enum_variant_index") {
                        Some(0) => {
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::ConstInt(64, 0)));
                            stmts.push(MirStmt::Assign(pid, MirRhs::OpaqueVal));
                        }
                        Some(1) if op.get_num_operands() == 1 => {
                            let pay_v = op.get_operand(0);
                            if let Some(&t) = tags.get(&pay_v) {
                                enum_payload_tags.insert(res, t);
                            }
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::ConstInt(64, 1)));
                            stmts.push(MirStmt::Assign(pid, MirRhs::Copy(val_ids[&pay_v])));
                        }
                        _ => {
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                            stmts.push(MirStmt::Assign(pid, MirRhs::OpaqueVal));
                        }
                    }
                }
                "mir.get_discriminant"
                    if op.get_num_operands() == 1 && op.get_num_results() == 1 =>
                {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    disc_vals.insert(res);
                    if let Some(LocalTag::GlobalPtr(p)) = enum_payload_tags.get(&src).copied() {
                        opt_disc_param.insert(res, p);
                    }
                    stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(val_ids[&src])));
                }
                "mir.enum_payload" if op.get_num_operands() == 1 && op.get_num_results() == 1 => {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    if let Some(&t) = enum_payload_tags.get(&src) {
                        tags.insert(res, t);
                    } else {
                        tags.insert(res, LocalTag::UnverifiedPtr);
                    }
                    if let Some(&pid) = enum_payload_ids.get(&src) {
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(pid)));
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                    }
                }
                "mir.constant" | "builtin.constant" if op.get_num_results() == 1 => {
                    let res = op.get_result(0);
                    let w = mir_uint_width(ctx, res.get_type(ctx));
                    let (raw_int_w, is_signless) = res
                        .get_type(ctx)
                        .deref(ctx)
                        .downcast_ref::<IntegerType>()
                        .map_or((0, false), |it| (it.width(), it.is_signless()));
                    if let Some((_, val)) = decode_int_constant(&op, &opid) {
                        if w == 1 {
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::ConstBool(val != 0)));
                        } else if w > 1
                            || (is_signless && matches!(raw_int_w, 8 | 16 | 32 | 64))
                            || (raw_int_w > 1 && val < 128)
                        {
                            let eff_w = if w > 1 {
                                w
                            } else if is_signless {
                                raw_int_w
                            } else {
                                64
                            };
                            stmts
                                .push(MirStmt::Assign(val_ids[&res], MirRhs::ConstInt(eff_w, val)));
                        } else {
                            stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                        }
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                    }
                }
                "mir.float_constant" if op.get_num_results() == 1 => {
                    stmts.push(MirStmt::Assign(
                        val_ids[&op.get_result(0)],
                        MirRhs::CtaConst,
                    ));
                }
                "nvvm.read_ptx_sreg_tid_x"
                | "nvvm.read_ptx_sreg_tid_y"
                | "nvvm.read_ptx_sreg_ctaid_x"
                | "nvvm.read_ptx_sreg_ctaid_y"
                | "nvvm.read_ptx_sreg_ntid_x"
                | "nvvm.read_ptx_sreg_ntid_y"
                | "nvvm.read_ptx_sreg_nctaid_x"
                | "nvvm.read_ptx_sreg_nctaid_y"
                | "nvvm.read_ptx_sreg_nctaid_z"
                | "nvvm.read_ptx_sreg_laneid"
                | "nvvm.read_ptx_sreg_cluster_ctaid_x"
                    if op.get_num_results() == 1 =>
                {
                    let res = op.get_result(0);
                    let reg = match opid.as_str() {
                        "nvvm.read_ptx_sreg_tid_x" => "tidX",
                        "nvvm.read_ptx_sreg_tid_y" => "tidY",
                        "nvvm.read_ptx_sreg_ctaid_x" => "ctaidX",
                        "nvvm.read_ptx_sreg_ctaid_y" => "ctaidY",
                        "nvvm.read_ptx_sreg_ntid_x" => "ntidX",
                        "nvvm.read_ptx_sreg_ntid_y" => "ntidY",
                        "nvvm.read_ptx_sreg_nctaid_x" => "nctaidX",
                        "nvvm.read_ptx_sreg_nctaid_y" => "nctaidY",
                        "nvvm.read_ptx_sreg_nctaid_z" => "nctaidZ",
                        "nvvm.read_ptx_sreg_cluster_ctaid_x" => "clusterCtaidX",
                        _ => "laneId",
                    };
                    stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Sreg(reg)));
                }
                "nvvm.read_ptx_sreg_cluster_nctaid_x" if op.get_num_results() == 1 => {
                    let res = op.get_result(0);
                    stmts.push(MirStmt::Assign(
                        val_ids[&res],
                        MirRhs::ConstInt(32, u128::from(spec.cluster_dim_x)),
                    ));
                }
                "mir.call" => {
                    for arg_v in op.operands() {
                        if let Some(tag) = tags.get(&arg_v) {
                            match tag {
                                LocalTag::SliceParam(p, true) | LocalTag::GlobalPtr(p)
                                    if is_claimed_param(*p) =>
                                {
                                    return Err(reject(
                                        "mir.call",
                                        format!(
                                            "verified slice parameter {p} cannot escape into `mir.call`"
                                        ),
                                    ));
                                }
                                LocalTag::SharedPtr(sid, _) | LocalTag::DsmemSharedPtr(sid, _)
                                    if spec.no_oob_shared.contains(sid)
                                        || spec.no_data_race.contains(sid) =>
                                {
                                    return Err(reject(
                                        "mir.call",
                                        "verified shared-memory pointer cannot escape into unmodeled operation `mir.call`",
                                    ));
                                }
                                LocalTag::BarrierPtr { .. }
                                | LocalTag::ClusterBarrierAddr { .. }
                                | LocalTag::ConflictingPtr => {
                                    return Err(reject(
                                        "mir.call",
                                        "verified mbarrier pointer cannot escape into unmodeled operation `mir.call`",
                                    ));
                                }
                                LocalTag::TmemAddr if spec.tmem_lifecycle => {
                                    return Err(reject(
                                        "mir.call",
                                        "verified TMEM address cannot escape into unmodeled operation `mir.call`",
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    let callee = get_string_attr(&op.attributes, "callee").unwrap_or_default();
                    let is_cuda_dev = callee.contains("11cuda_device")
                        || callee.starts_with("cuda_device__")
                        || callee.starts_with("cuda_device::");
                    let is_pure_core = callee.contains("4core")
                        || callee.starts_with("core__")
                        || callee.starts_with("core::");
                    let is_pure_intrinsic =
                        dialect_mir::rust_intrinsics::is_pure_total_scalar_placeholder(&callee);
                    if op.get_num_results() != 1
                        || !(is_cuda_dev || is_pure_core || is_pure_intrinsic)
                    {
                        return Err(reject(
                            "mir.call",
                            format!(
                                "unmodeled function call `{callee}` in verified kernel; remove `#[device]` so it compiles as a private `#[inline(always)] fn` helper (or inline with `macro_rules!`), or remove `#[verify]`"
                            ),
                        ));
                    }
                    {
                        let res = op.get_result(0);
                        let res_vid = val_ids[&res];
                        if is_cuda_dev && callee.contains("index_1d") {
                            tags.insert(res, LocalTag::Index1DWrapper(res_vid));
                            idx1d_vals.insert(res);
                            stmts.push(MirStmt::Assign(res_vid, MirRhs::Index1D));
                        } else if is_cuda_dev && callee.contains("coord_2d_u32") {
                            stmts.push(MirStmt::Assign(res_vid, MirRhs::Coord2DU32));
                            struct_fields.insert(res, vec![Some((res_vid, None))]);
                        } else if is_cuda_dev && callee.contains("lane_id") {
                            stmts.push(MirStmt::Assign(res_vid, MirRhs::Sreg("laneId")));
                        } else if is_cuda_dev
                            && callee.contains("Tcgen05SmemDescriptor")
                            && let Some((src_vid, sid)) = op.operands().find_map(|ov| {
                                if let Some(LocalTag::SmemDescSource(s)) = tags.get(&ov).copied() {
                                    if let Some(flds) = struct_fields.get(&ov)
                                        && let Some(Some((
                                            f_vid,
                                            Some(LocalTag::SmemDescSource(fs)),
                                        ))) = flds.first().copied()
                                    {
                                        return Some((f_vid, fs));
                                    }
                                    return Some((val_ids[&ov], s));
                                }
                                if let Some((f_vid, Some(LocalTag::SmemDescSource(fs)))) =
                                    lookup_direct_stack_field(
                                        ctx,
                                        ov,
                                        &stack_root_ptrs,
                                        &stack_field_ptrs,
                                        &non_disjoint_allocas,
                                        &alloca_vars,
                                    )
                                {
                                    return Some((f_vid, fs));
                                }
                                None
                            })
                        {
                            if smem_desc_ready.contains(&src_vid) {
                                stmts.push(MirStmt::Assign(res_vid, MirRhs::Copy(src_vid)));
                            } else {
                                let c4_vid = next_var_id;
                                next_var_id += 1;
                                stmts.push(MirStmt::Assign(c4_vid, MirRhs::ConstInt(64, 4)));
                                stmts.push(MirStmt::Assign(
                                    res_vid,
                                    MirRhs::BinOp("shr", 64, src_vid, c4_vid),
                                ));
                            }
                            smem_desc_ready.insert(res_vid);
                            tags.insert(res, LocalTag::SmemDescSource(sid));
                            struct_fields.insert(
                                res,
                                vec![Some((res_vid, Some(LocalTag::SmemDescSource(sid))))],
                            );
                        } else if is_cuda_dev
                            && (callee.contains("ThreadIndex") || callee.contains("Uniform"))
                            && callee.contains("3get")
                            && op.get_num_operands() == 1
                            && let Some((src_vid, wrap_tag)) = op.operands().next().and_then(|ov| {
                                if let Some(
                                    &t @ (LocalTag::Index1DWrapper(sv)
                                    | LocalTag::ScalarWrapper(sv)),
                                ) = tags.get(&ov)
                                {
                                    return Some((sv, t));
                                }
                                lookup_direct_stack_field(
                                    ctx,
                                    ov,
                                    &stack_root_ptrs,
                                    &stack_field_ptrs,
                                    &non_disjoint_allocas,
                                    &alloca_vars,
                                )
                                .and_then(
                                    |(sv, t_opt)| match t_opt {
                                        Some(
                                            t @ (LocalTag::Index1DWrapper(_)
                                            | LocalTag::ScalarWrapper(_)),
                                        ) => Some((sv, t)),
                                        _ => None,
                                    },
                                )
                            })
                        {
                            if matches!(wrap_tag, LocalTag::Index1DWrapper(_)) {
                                idx1d_vals.insert(res);
                            }
                            stmts.push(MirStmt::Assign(res_vid, MirRhs::Copy(src_vid)));
                        } else if let Some(&pid) = enum_payload_ids.get(&res) {
                            stmts.push(MirStmt::Assign(
                                res_vid,
                                MirRhs::OpaqueUint(opaque_ids[&res], 64),
                            ));
                            stmts.push(MirStmt::Assign(pid, MirRhs::OpaqueVal));
                        } else {
                            if !matches!(tags.get(&res), Some(LocalTag::TmemLoadedReg(_)))
                                && !(is_core_from_bits_call(&op) && tmem_may.is_tainted(res))
                            {
                                tags.insert(res, LocalTag::UnverifiedPtr);
                            }
                            stmts.push(MirStmt::Assign(res_vid, fallback_rhs_for(res)));
                        }
                    }
                }
                "mir.extract_field" if op.get_num_operands() == 1 && op.get_num_results() == 1 => {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    let fidx = attribute_field_index(&op.attributes, "index")
                        .or_else(|| attribute_field_index(&op.attributes, "field_index"));
                    match (tags.get(&src).copied(), fidx) {
                        (Some(LocalTag::SliceParam(p, _)), Some(0)) if is_claimed_param(p) => {
                            tags.insert(res, LocalTag::GlobalPtr(p));
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::SlicePtr(p)));
                        }
                        (Some(LocalTag::SliceParam(_, _)), Some(0)) => {
                            tags.insert(res, LocalTag::UnverifiedPtr);
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                        }
                        (Some(LocalTag::SliceParam(p, _)), Some(1)) => {
                            slice_len_vals.insert(res, p);
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::SliceLen(p)));
                        }
                        (Some(LocalTag::ScalarWrapper(src_id)), Some(0)) => {
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(src_id)));
                        }
                        (Some(LocalTag::Index1DWrapper(src_id)), Some(0)) => {
                            idx1d_vals.insert(res);
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(src_id)));
                        }
                        _ => {
                            if let (Some(flds), Some(idx)) = (struct_fields.get(&src), fidx)
                                && let Some(Some((f_vid, f_tag))) = flds.get(idx as usize).copied()
                            {
                                if let Some(t) = f_tag {
                                    tags.insert(res, t);
                                }
                                if smem_desc_ready.contains(&f_vid) {
                                    smem_desc_ready.insert(val_ids[&res]);
                                }
                                stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(f_vid)));
                            } else {
                                if matches!(tags.get(&src), Some(LocalTag::UnverifiedPtr)) {
                                    tags.insert(res, LocalTag::UnverifiedPtr);
                                } else if fidx == Some(0)
                                    && !is_multi_field_aggregate(ctx, src.get_type(ctx))
                                    && let Some(t @ LocalTag::TmemLoadedReg(_)) =
                                        tags.get(&src).copied()
                                {
                                    tags.insert(res, t);
                                }
                                let rhs = if matches!(
                                    tags.get(&src),
                                    Some(LocalTag::UnverifiedPtr | LocalTag::TmemLoadedReg(_))
                                ) || tmem_may.is_tainted(src)
                                {
                                    fallback_rhs_for(res)
                                } else {
                                    let w = mir_uint_width(ctx, res.get_type(ctx));
                                    if w > 1 {
                                        MirRhs::CtaUint1(opaque_ids[&res], w, val_ids[&src])
                                    } else {
                                        MirRhs::CtaUnary(val_ids[&src])
                                    }
                                };
                                stmts.push(MirStmt::Assign(val_ids[&res], rhs));
                            }
                        }
                    }
                }
                "mir.shared_alloc" if op.get_num_results() == 1 => {
                    let res = op.get_result(0);
                    let full = get_string_attr(&op.attributes, "source_name")
                        .unwrap_or_else(|| "SHARED".into());
                    let short = full.rsplit("::").next().unwrap_or(&full).to_string();
                    if is_mbarrier_shared_alloc(ctx, &op) {
                        bar_slot_vars.insert(res, zero_slot_vid);
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                    } else if barrier_shared_names.contains(&short) {
                        let sid = shared_decls
                            .iter()
                            .position(|(n, _, _)| n == &short)
                            .unwrap_or(0);
                        let sz = shared_decls.get(sid).map_or(0, |(_, s, _)| *s);
                        let bid = barrier_decls.iter().position(|n| n == &short).unwrap_or(0);
                        tags.insert(
                            res,
                            LocalTag::BarrierPtr {
                                bar_id: bid,
                                shared_opt: Some((sid, sz)),
                            },
                        );
                        bar_slot_vars.insert(res, zero_slot_vid);
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::SharedBase(sid)));
                    } else {
                        let sid = shared_decls
                            .iter()
                            .position(|(n, _, _)| n == &short)
                            .unwrap_or(0);
                        let sz = shared_decls.get(sid).map_or(0, |(_, s, _)| *s);
                        tags.insert(res, LocalTag::SharedPtr(sid, sz));
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::SharedBase(sid)));
                    }
                }
                "mir.cast" if op.get_num_operands() == 1 && op.get_num_results() == 1 => {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    let cast_str = format!("{:?}", op.attributes);
                    if cast_str.contains("PointerExposeAddress") {
                        match tags.get(&src).copied() {
                            Some(LocalTag::SliceParam(p, _)) if is_claimed_param(p) => {
                                return Err(reject(
                                    "mir.cast",
                                    format!(
                                        "pointer provenance exposure (`expose_provenance`) in kernel `{kernel_name}` is not modeled on verified slice parameter {p}"
                                    ),
                                ));
                            }
                            Some(
                                LocalTag::GlobalPtr(_)
                                | LocalTag::SharedPtr(_, _)
                                | LocalTag::DsmemSharedPtr(_, _)
                                | LocalTag::ClusterBarrierAddr { .. }
                                | LocalTag::ConflictingPtr,
                            ) => {
                                return Err(reject(
                                    "mir.cast",
                                    format!(
                                        "pointer provenance exposure (`expose_provenance`) in kernel `{kernel_name}` is not modeled on verified slice or shared-memory pointers"
                                    ),
                                ));
                            }
                            Some(t @ (LocalTag::BarrierPtr { .. } | LocalTag::UnverifiedPtr)) => {
                                tags.insert(res, t);
                                if let Some(&sv) = bar_slot_vars.get(&src) {
                                    bar_slot_vars.insert(res, sv);
                                }
                                if let Some(&pair) = ptr_assert_map.get(&src) {
                                    ptr_assert_map.insert(res, pair);
                                }
                                stmts.push(MirStmt::Assign(
                                    val_ids[&res],
                                    MirRhs::Copy(val_ids[&src]),
                                ));
                            }
                            _ => {
                                stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                            }
                        }
                    } else if cast_str.contains("PointerWithExposedProvenance") {
                        if let Some(t @ LocalTag::BarrierPtr { .. }) = tags.get(&src).copied() {
                            tags.insert(res, t);
                            if let Some(&sv) = bar_slot_vars.get(&src) {
                                bar_slot_vars.insert(res, sv);
                            }
                            if let Some(&pair) = ptr_assert_map.get(&src) {
                                ptr_assert_map.insert(res, pair);
                            }
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(val_ids[&src])));
                        } else {
                            tags.insert(res, LocalTag::UnverifiedPtr);
                            stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                        }
                    } else if cast_str.contains("PtrToPtr")
                        || cast_str.contains("StaticAddress")
                        || cast_str.contains("PointerCoercionMutToConst")
                    {
                        let src_is_slice = {
                            let ty = src.get_type(ctx);
                            let r = ty.deref(ctx);
                            r.downcast_ref::<MirSliceType>().is_some()
                                || r.downcast_ref::<MirDisjointSliceType>().is_some()
                        };
                        let res_is_slice = {
                            let ty = res.get_type(ctx);
                            let r = ty.deref(ctx);
                            r.downcast_ref::<MirSliceType>().is_some()
                                || r.downcast_ref::<MirDisjointSliceType>().is_some()
                        };
                        // `as_ptr` / `as_mut_ptr`: transcribe slice-to-thin-pointer casts 1-to-1 into
                        // `MirRhs::SlicePtr(p)` (`GlobalPtr(p)`) on claimed parameters so Lean 4 verifies
                        // safe raw pointer / `get_unchecked` offsets and rejects out-of-bounds offsets.
                        if let Some(LocalTag::SliceParam(p, _)) = tags.get(&src).copied()
                            && src_is_slice
                            && !res_is_slice
                        {
                            if is_claimed_param(p) {
                                tags.insert(res, LocalTag::GlobalPtr(p));
                                stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::SlicePtr(p)));
                            } else {
                                tags.insert(res, LocalTag::UnverifiedPtr);
                                stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                            }
                        } else {
                            if let Some(&t) = tags.get(&src) {
                                tags.insert(res, t);
                            }

                            if let Some(&sv) = bar_slot_vars.get(&src) {
                                bar_slot_vars.insert(res, sv);
                            }
                            if let Some(&pair) = ptr_assert_map.get(&src) {
                                ptr_assert_map.insert(res, pair);
                            }
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(val_ids[&src])));
                        }
                    } else if cast_str.contains("IntToInt") {
                        let sw = mir_uint_width(ctx, src.get_type(ctx));
                        let dw = mir_uint_width(ctx, res.get_type(ctx));
                        let dw_raw = res
                            .get_type(ctx)
                            .deref(ctx)
                            .downcast_ref::<IntegerType>()
                            .map_or(0, IntegerType::width);
                        if (sw > 1 || disc_vals.contains(&src))
                            && (dw > 1 || (disc_vals.contains(&src) && dw_raw > 1))
                        {
                            let eff_dw = if dw > 1 { dw } else { dw_raw };
                            if disc_vals.contains(&src) {
                                disc_vals.insert(res);
                            }
                            if let Some(&gp) = opt_disc_param.get(&src) {
                                opt_disc_param.insert(res, gp);
                            }
                            if idx1d_vals.contains(&src) && eff_dw >= sw {
                                idx1d_vals.insert(res);
                            }
                            if smem_desc_ready.contains(&val_ids[&src]) && eff_dw >= 32 {
                                smem_desc_ready.insert(val_ids[&res]);
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::IntCast(eff_dw, val_ids[&src]),
                            ));
                        } else {
                            let rhs = if dw > 1 {
                                MirRhs::CtaUint1(opaque_ids[&res], dw, val_ids[&src])
                            } else {
                                MirRhs::CtaUnary(val_ids[&src])
                            };
                            stmts.push(MirStmt::Assign(val_ids[&res], rhs));
                        }
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                    }
                }
                "mir.ptr_offset" if op.get_num_operands() == 2 && op.get_num_results() == 1 => {
                    let (base_v, idx_v, res) =
                        (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    match tags.get(&base_v).copied() {
                        Some(LocalTag::GlobalPtr(p)) => {
                            let expected_eb = slice_elem_bytes.get(&p).copied().unwrap_or(0);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, base_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.ptr_offset",
                                    format!(
                                        "pointer cast changed slice parameter {p} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            tags.insert(res, LocalTag::GlobalPtr(p));
                            if spec.no_oob_idx.contains(&p)
                                && let Some(pos) = pending_asserts
                                    .iter()
                                    .rposition(|pa| pa.slice_param == Some(p))
                            {
                                let pa = pending_asserts.remove(pos);
                                ptr_assert_map.insert(res, (pa.assert_id, pa.op_ptr));
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::PtrOffset(val_ids[&base_v], val_ids[&idx_v]),
                            ));
                        }
                        Some(
                            stag @ (LocalTag::SharedPtr(sid, sz)
                            | LocalTag::DsmemSharedPtr(sid, sz)),
                        ) => {
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, base_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.ptr_offset",
                                    format!(
                                        "pointer cast changed SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            tags.insert(res, stag);
                            if let Some(pos) = pending_asserts
                                .iter()
                                .rposition(|pa| pa.idx_val == idx_v && pa.shared_bound == Some(sz))
                            {
                                let pa = pending_asserts.remove(pos);
                                if spec.no_oob_shared.contains(&sid) {
                                    ptr_assert_map.insert(res, (pa.assert_id, pa.op_ptr));
                                }
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::PtrOffset(val_ids[&base_v], val_ids[&idx_v]),
                            ));
                        }
                        Some(
                            btag @ LocalTag::BarrierPtr {
                                shared_opt: Some((sid, sz)),
                                ..
                            },
                        ) => {
                            if !spec.no_oob_shared.contains(&sid) {
                                return Err(reject(
                                    "mir.ptr_offset",
                                    "`SharedArray<Barrier, ...>` must be listed in `no_oob_idx(...)`",
                                ));
                            }
                            tags.insert(res, btag);
                            bar_slot_vars.insert(res, val_ids[&idx_v]);
                            if let Some(pos) = pending_asserts
                                .iter()
                                .rposition(|pa| pa.idx_val == idx_v && pa.shared_bound == Some(sz))
                            {
                                let pa = pending_asserts.remove(pos);
                                ptr_assert_map.insert(res, (pa.assert_id, pa.op_ptr));
                            }
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::PtrOffset(val_ids[&base_v], val_ids[&idx_v]),
                            ));
                        }
                        _ => {
                            if matches!(tags.get(&base_v), Some(LocalTag::UnverifiedPtr)) {
                                tags.insert(res, LocalTag::UnverifiedPtr);
                            }
                            if let Some(pos) =
                                pending_asserts.iter().rposition(|pa| pa.idx_val == idx_v)
                            {
                                pending_asserts.remove(pos);
                            }
                            stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                        }
                    }
                }
                "mir.load" if op.get_num_operands() >= 1 && op.get_num_results() == 1 => {
                    let (ptr_v, res) = (op.get_operand(0), op.get_result(0));
                    match tags.get(&ptr_v).copied() {
                        Some(LocalTag::GlobalPtr(p)) => {
                            let expected_eb = slice_elem_bytes.get(&p).copied().unwrap_or(0);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.load",
                                    format!(
                                        "pointer cast changed slice parameter {p} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_params.insert(p);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            let lw = mir_uint_width(ctx, res.get_type(ctx));
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::Load(val_ids[&ptr_v], None),
                            ));
                            if lw > 1 {
                                stmts.push(MirStmt::Assign(
                                    val_ids[&res],
                                    MirRhs::OpaqueUint(opaque_ids[&res], lw),
                                ));
                            }
                        }
                        Some(LocalTag::SharedPtr(sid, _)) => {
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.load",
                                    format!(
                                        "pointer cast changed SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_shared.insert(sid);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            if tmem_slot_sids.contains(&sid) {
                                tags.insert(res, LocalTag::TmemAddr);
                                stmts.push(MirStmt::Assign(
                                    val_ids[&res],
                                    MirRhs::LoadTmemBase(val_ids[&ptr_v], cur_blk_named_bar),
                                ));
                            } else {
                                let lw = mir_uint_width(ctx, res.get_type(ctx));
                                stmts.push(MirStmt::Assign(
                                    val_ids[&res],
                                    MirRhs::Load(val_ids[&ptr_v], cur_blk_named_bar),
                                ));
                                if lw > 1 {
                                    let rhs = if spec.no_data_race.contains(&sid) {
                                        MirRhs::CtaUint1(opaque_ids[&res], lw, val_ids[&res])
                                    } else {
                                        MirRhs::OpaqueUint(opaque_ids[&res], lw)
                                    };
                                    stmts.push(MirStmt::Assign(val_ids[&res], rhs));
                                }
                            }
                        }
                        Some(LocalTag::DsmemSharedPtr(sid, _)) => {
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            let actual_eb = ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx));
                            if expected_eb > 0 && actual_eb != expected_eb {
                                return Err(reject(
                                    "mir.load",
                                    format!(
                                        "pointer cast changed DSMEM SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_shared.insert(sid);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                            let lw = mir_uint_width(ctx, res.get_type(ctx));
                            stmts.push(MirStmt::Assign(
                                val_ids[&res],
                                MirRhs::Load(val_ids[&ptr_v], None),
                            ));
                            if lw > 1 {
                                stmts.push(MirStmt::Assign(
                                    val_ids[&res],
                                    MirRhs::OpaqueUint(opaque_ids[&res], lw),
                                ));
                            }
                        }
                        _ => {
                            let field_hit = lookup_direct_stack_field(
                                ctx,
                                ptr_v,
                                &stack_root_ptrs,
                                &stack_field_ptrs,
                                &non_disjoint_allocas,
                                &alloca_vars,
                            );
                            let whole_hit = is_composite_aggregate(ctx, res.get_type(ctx))
                                .then(|| {
                                    let &r = stack_root_ptrs.get(&ptr_v)?;
                                    (!non_disjoint_allocas.contains(&r))
                                        .then(|| alloca_vars.get(&r).cloned())
                                        .flatten()
                                })
                                .flatten();
                            if let Some((sv_id, s_tag)) = field_hit {
                                if let Some(t) = s_tag {
                                    tags.insert(res, t);
                                } else {
                                    tags.remove(&res);
                                }
                                if smem_desc_ready.contains(&sv_id) {
                                    smem_desc_ready.insert(val_ids[&res]);
                                }
                                if let Some(flds) = whole_hit {
                                    struct_fields.insert(res, flds);
                                } else {
                                    struct_fields.remove(&res);
                                }
                                stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::Copy(sv_id)));
                            } else if let Some(flds) = whole_hit {
                                if !is_multi_field_aggregate(ctx, res.get_type(ctx))
                                    && let Some(Some((_, Some(t @ LocalTag::TmemLoadedReg(_))))) =
                                        flds.first().copied()
                                {
                                    tags.insert(res, t);
                                } else {
                                    tags.remove(&res);
                                }
                                struct_fields.insert(res, flds);
                                stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                            } else if matches!(
                                tags.get(&ptr_v),
                                Some(LocalTag::StackSlot | LocalTag::UnverifiedPtr)
                            ) {
                                if tags.get(&ptr_v) == Some(&LocalTag::UnverifiedPtr) {
                                    stmts
                                        .push(MirStmt::CfgNote(MirCfgNote::UnverifiedGlobalAccess));
                                    tags.insert(res, LocalTag::UnverifiedPtr);
                                } else {
                                    tags.remove(&res);
                                }
                                struct_fields.remove(&res);
                                stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                            } else {
                                return Err(reject(
                                    "mir.load",
                                    format!(
                                        "unmodeled raw-pointer load in verified kernel `{kernel_name}`"
                                    ),
                                ));
                            }
                        }
                    }
                }
                "mir.checked_add" | "mir.checked_sub" | "mir.checked_mul"
                    if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                {
                    let (l, r, res) = (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    let lw = mir_uint_width(ctx, l.get_type(ctx));
                    let rw = mir_uint_width(ctx, r.get_type(ctx));
                    if lw > 1 && rw > 1 {
                        let lean_op = match opid.as_str() {
                            "mir.checked_add" => "add",
                            "mir.checked_sub" => "sub",
                            _ => "mul",
                        };
                        let sum_vid = next_var_id;
                        next_var_id += 1;
                        let ovf_vid = next_var_id;
                        next_var_id += 1;
                        stmts.push(MirStmt::Assign(
                            sum_vid,
                            MirRhs::BinOp(lean_op, lw, val_ids[&l], val_ids[&r]),
                        ));
                        stmts.push(MirStmt::Assign(
                            ovf_vid,
                            MirRhs::CheckedOvf(lean_op, lw, val_ids[&l], val_ids[&r]),
                        ));
                        struct_fields
                            .insert(res, vec![Some((sum_vid, None)), Some((ovf_vid, None))]);
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                    } else {
                        return Err(reject(&opid, format!("unsupported `{opid}` operand types")));
                    }
                }
                "mir.fma" | "mir.neg" if op.get_num_results() == 1 => {
                    stmts.push(MirStmt::Assign(
                        val_ids[&op.get_result(0)],
                        MirRhs::OpaqueVal,
                    ));
                }
                "mir.add" | "mir.sub" | "mir.mul" | "mir.div" | "mir.rem" | "mir.bitand"
                | "mir.bitor" | "mir.bitxor" | "mir.shl" | "mir.shr"
                    if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                {
                    let (l, r, res) = (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    let w = mir_uint_width(ctx, res.get_type(ctx));
                    let r_uint_ok = mir_uint_width(ctx, r.get_type(ctx)) > 1
                        || ((opid == "mir.shl" || opid == "mir.shr")
                            && const_u64_vals.contains_key(&r));
                    if opid == "mir.bitand"
                        && let Some(btag @ LocalTag::BarrierPtr { .. }) =
                            tags.get(&l).copied().or_else(|| tags.get(&r).copied())
                        && (const_u64_vals.get(&l) == Some(&0xFEFF_FFF8)
                            || const_u64_vals.get(&r) == Some(&0xFEFF_FFF8))
                    {
                        let bar_src = if matches!(tags.get(&l), Some(LocalTag::BarrierPtr { .. })) {
                            l
                        } else {
                            r
                        };
                        tags.insert(res, btag);
                        if let Some(&sv) = bar_slot_vars.get(&bar_src) {
                            bar_slot_vars.insert(res, sv);
                        }
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::Copy(val_ids[&bar_src]),
                        ));
                    } else if w > 1 && mir_uint_width(ctx, l.get_type(ctx)) > 1 && r_uint_ok {
                        let lean_op = match opid.as_str() {
                            "mir.add" => "add",
                            "mir.sub" => "sub",
                            "mir.mul" => "mul",
                            "mir.div" => "div",
                            "mir.rem" => "rem",
                            "mir.bitand" => "bitAnd",
                            "mir.bitor" => "bitOr",
                            "mir.bitxor" => "bitXor",
                            "mir.shl" => "shl",
                            _ => "shr",
                        };
                        if (opid == "mir.shr"
                            && matches!(tags.get(&l), Some(LocalTag::SmemDescSource(_)))
                            && const_u64_vals.get(&r) == Some(&4))
                            || (matches!(opid.as_str(), "mir.add" | "mir.bitand" | "mir.bitor")
                                && (smem_desc_ready.contains(&val_ids[&l])
                                    || smem_desc_ready.contains(&val_ids[&r])))
                        {
                            smem_desc_ready.insert(val_ids[&res]);
                        }
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::BinOp(lean_op, w, val_ids[&l], val_ids[&r]),
                        ));
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                    }
                }
                "mir.lt" | "mir.le" | "mir.gt" | "mir.ge" | "mir.eq" | "mir.ne"
                    if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                {
                    let (l, r, res) = (op.get_operand(0), op.get_operand(1), op.get_result(0));
                    let l_ok = mir_uint_width(ctx, l.get_type(ctx)) > 1
                        || disc_vals.contains(&l)
                        || const_u64_vals.contains_key(&l);
                    let r_ok = mir_uint_width(ctx, r.get_type(ctx)) > 1
                        || disc_vals.contains(&r)
                        || const_u64_vals.contains_key(&r);
                    if l_ok && r_ok {
                        let lean_cmp = match opid.as_str() {
                            "mir.lt" => "lt",
                            "mir.le" => "le",
                            "mir.gt" => "gt",
                            "mir.ge" => "ge",
                            "mir.eq" => "eq",
                            _ => "ne",
                        };
                        let disc_pair = opt_disc_param
                            .get(&l)
                            .and_then(|&gp| const_u64_vals.get(&r).map(|&c| (gp, c)))
                            .or_else(|| {
                                opt_disc_param
                                    .get(&r)
                                    .and_then(|&gp| const_u64_vals.get(&l).map(|&c| (gp, c)))
                            });
                        if opid == "mir.lt" {
                            if let Some(&gp) = slice_len_vals.get(&r) {
                                lt_slice_len.insert(res, gp);
                            }
                            if let Some(&bnd) = const_u64_vals.get(&r) {
                                lt_const_bound.insert(res, (l, bnd));
                            }
                        } else if opid == "mir.gt"
                            && let Some(&gp) = slice_len_vals.get(&l)
                        {
                            lt_slice_len.insert(res, gp);
                        } else if opid == "mir.ge"
                            && let Some(&gp) = slice_len_vals.get(&r)
                        {
                            ge_slice_len.insert(res, gp);
                        } else if opid == "mir.le"
                            && let Some(&gp) = slice_len_vals.get(&l)
                        {
                            ge_slice_len.insert(res, gp);
                        } else if opid == "mir.eq"
                            && let Some((gp, c)) = disc_pair
                        {
                            if c == 1 {
                                opt_cond_true_param.insert(res, gp);
                            } else if c == 0 {
                                opt_cond_false_param.insert(res, gp);
                            }
                        } else if opid == "mir.ne"
                            && let Some((gp, c)) = disc_pair
                        {
                            if c == 0 {
                                opt_cond_true_param.insert(res, gp);
                            } else if c == 1 {
                                opt_cond_false_param.insert(res, gp);
                            }
                        }
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::CmpOp(lean_cmp, val_ids[&l], val_ids[&r]),
                        ));
                    } else {
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::CtaBin(val_ids[&l], val_ids[&r]),
                        ));
                    }
                }
                "mir.not" if op.get_num_operands() == 1 && op.get_num_results() == 1 => {
                    let (src, res) = (op.get_operand(0), op.get_result(0));
                    if mir_uint_width(ctx, src.get_type(ctx)) == 1 {
                        if let Some(&gp) = lt_slice_len.get(&src) {
                            ge_slice_len.insert(res, gp);
                        } else if let Some(&gp) = ge_slice_len.get(&src) {
                            lt_slice_len.insert(res, gp);
                        }
                        if let Some(&gp) = opt_cond_true_param.get(&src) {
                            opt_cond_false_param.insert(res, gp);
                        } else if let Some(&gp) = opt_cond_false_param.get(&src) {
                            opt_cond_true_param.insert(res, gp);
                        }
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::NotBool(val_ids[&src]),
                        ));
                    } else {
                        stmts.push(MirStmt::Assign(val_ids[&res], MirRhs::OpaqueVal));
                    }
                }
                "nvvm.atomic_load"
                | "nvvm.atomic_store"
                | "nvvm.atomic_rmw"
                | "nvvm.atomic_cmpxchg"
                | "nvvm.packed_atomic_add" => {
                    let (is_write, also_reads, scope, ptr_v, val_opds, res_opt, elem_bytes_req) =
                        match opid.as_str() {
                            "nvvm.atomic_load"
                                if op.get_num_operands() == 1 && op.get_num_results() == 1 =>
                            {
                                let aop = NvvmAtomicLoadOp::new(op_ptr);
                                (
                                    false,
                                    true,
                                    MirAtomicScope::from_nvvm(&aop.scope(ctx)),
                                    aop.ptr_operand(ctx),
                                    vec![],
                                    Some(op.get_result(0)),
                                    None,
                                )
                            }
                            "nvvm.atomic_store"
                                if op.get_num_operands() == 2 && op.get_num_results() == 0 =>
                            {
                                let aop = NvvmAtomicStoreOp::new(op_ptr);
                                (
                                    true,
                                    false,
                                    MirAtomicScope::from_nvvm(&aop.scope(ctx)),
                                    aop.address_opd(ctx),
                                    vec![aop.value_opd(ctx)],
                                    None,
                                    None,
                                )
                            }
                            "nvvm.atomic_rmw"
                                if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                            {
                                let aop = NvvmAtomicRmwOp::new(op_ptr);
                                (
                                    true,
                                    true,
                                    MirAtomicScope::from_nvvm(&aop.scope(ctx)),
                                    aop.ptr_opd(ctx),
                                    vec![aop.val_opd(ctx)],
                                    Some(op.get_result(0)),
                                    None,
                                )
                            }
                            "nvvm.atomic_cmpxchg"
                                if op.get_num_operands() == 3 && op.get_num_results() == 1 =>
                            {
                                let aop = NvvmAtomicCmpxchgOp::new(op_ptr);
                                let Some(sc_attr) = aop.get_attr_nvvm_cas_scope(ctx) else {
                                    return Err(reject(
                                        &opid,
                                        "missing `nvvm_cas_scope` attribute",
                                    ));
                                };
                                (
                                    true,
                                    true,
                                    MirAtomicScope::from_nvvm(&sc_attr),
                                    aop.ptr_opd(ctx),
                                    vec![aop.cmp_opd(ctx), aop.new_opd(ctx)],
                                    Some(op.get_result(0)),
                                    None,
                                )
                            }
                            "nvvm.packed_atomic_add"
                                if op.get_num_operands() == 2 && op.get_num_results() == 1 =>
                            {
                                (
                                    true,
                                    true,
                                    MirAtomicScope::Device,
                                    op.get_operand(0),
                                    vec![op.get_operand(1)],
                                    Some(op.get_result(0)),
                                    Some(4u64),
                                )
                            }
                            _ => {
                                return Err(reject(
                                    &opid,
                                    format!("malformed atomic operation `{opid}`"),
                                ));
                            }
                        };
                    let is_tracked_ptr = |v: Value| {
                        matches!(
                            tags.get(&v),
                            Some(
                                LocalTag::SliceParam(_, true)
                                    | LocalTag::GlobalPtr(_)
                                    | LocalTag::SharedPtr(_, _)
                                    | LocalTag::DsmemSharedPtr(_, _)
                                    | LocalTag::BarrierPtr { .. }
                                    | LocalTag::ClusterBarrierAddr { .. }
                                    | LocalTag::ConflictingPtr
                                    | LocalTag::TmemAddr
                            )
                        ) || v
                            .get_type(ctx)
                            .deref(ctx)
                            .downcast_ref::<MirPtrType>()
                            .is_some()
                    };
                    for &vv in &val_opds {
                        if is_tracked_ptr(vv) {
                            return Err(reject(
                                &opid,
                                "pointer values (`AtomicPtr`) cannot escape through atomic memory operations",
                            ));
                        }
                    }
                    if let Some(rv) = res_opt
                        && rv
                            .get_type(ctx)
                            .deref(ctx)
                            .downcast_ref::<MirPtrType>()
                            .is_some()
                    {
                        return Err(reject(
                            &opid,
                            "`AtomicPtr` loads/RMWs are unsupported in verified kernels",
                        ));
                    }
                    let actual_eb = elem_bytes_req
                        .unwrap_or_else(|| ptr_pointee_elem_bytes(ctx, ptr_v.get_type(ctx)));
                    match tags.get(&ptr_v).copied() {
                        Some(LocalTag::GlobalPtr(p)) => {
                            let expected_eb = slice_elem_bytes.get(&p).copied().unwrap_or(0);
                            if expected_eb == 0 || actual_eb != expected_eb {
                                return Err(reject(
                                    &opid,
                                    format!(
                                        "atomic pointer cast changed slice parameter {p} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_params.insert(p);
                            if is_write {
                                written_params.insert(p);
                            }
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                        }
                        Some(LocalTag::SharedPtr(sid, _)) => {
                            let _ = also_reads;
                            let expected_eb = shared_decls.get(sid).map_or(0, |&(_, _, eb)| eb);
                            if expected_eb == 0 || actual_eb != expected_eb {
                                return Err(reject(
                                    &opid,
                                    format!(
                                        "atomic pointer cast changed SharedArray {sid} element size from {expected_eb}B to {actual_eb}B"
                                    ),
                                ));
                            }
                            accessed_shared.insert(sid);
                            if let Some(pair) = ptr_assert_map.remove(&ptr_v)
                                && !candidate_asserts.contains(&pair)
                            {
                                candidate_asserts.push(pair);
                            }
                        }
                        _ => {
                            return Err(reject(
                                &opid,
                                format!(
                                    "unmodeled raw-pointer atomic `{opid}` in verified kernel `{kernel_name}`"
                                ),
                            ));
                        }
                    }
                    if let Some(res) = res_opt {
                        let rw = mir_uint_width(ctx, res.get_type(ctx));
                        stmts.push(MirStmt::Assign(
                            val_ids[&res],
                            MirRhs::AtomicOp(
                                is_write,
                                scope,
                                val_ids[&ptr_v],
                                opaque_ids[&res],
                                if rw > 1 { rw } else { 0 },
                            ),
                        ));
                    } else {
                        let vv = val_opds[0];
                        stmts.push(MirStmt::AtomicStore(scope, val_ids[&ptr_v], val_ids[&vv]));
                    }
                }
                "nvvm.activemask"
                | "nvvm.read_ptx_sreg_lanemask_eq"
                | "nvvm.read_ptx_sreg_lanemask_lt"
                | "nvvm.read_ptx_sreg_lanemask_le"
                | "nvvm.read_ptx_sreg_lanemask_gt"
                | "nvvm.read_ptx_sreg_lanemask_ge"
                    if op.get_num_operands() == 0 && op.get_num_results() == 1 =>
                {
                    let res = op.get_result(0);
                    stmts.push(MirStmt::Assign(
                        val_ids[&res],
                        MirRhs::OpaqueUint(opaque_ids[&res], 32),
                    ));
                }
                _ if (opid.starts_with("nvvm.vote_sync_")
                    || opid.starts_with("nvvm.redux_sync_")
                    || opid.starts_with("nvvm.match_any_sync_")
                    || opid.starts_with("nvvm.match_all_sync_")
                    || opid.starts_with("nvvm.shfl_sync"))
                    && op.get_num_operands() >= 2
                    && op.get_num_results() == 1 =>
                {
                    for arg_v in op.operands() {
                        if let Some(tag) = tags.get(&arg_v) {
                            match tag {
                                LocalTag::SliceParam(p, true) | LocalTag::GlobalPtr(p)
                                    if is_claimed_param(*p) =>
                                {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified slice parameter {p} cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::SharedPtr(sid, _) | LocalTag::DsmemSharedPtr(sid, _)
                                    if spec.no_oob_shared.contains(sid)
                                        || spec.no_data_race.contains(sid) =>
                                {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified shared-memory pointer cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::BarrierPtr { .. }
                                | LocalTag::ClusterBarrierAddr { .. }
                                | LocalTag::ConflictingPtr => {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified mbarrier pointer cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::TmemAddr if spec.tmem_lifecycle => {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified TMEM address cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    let mask_v = op.get_operand(0);
                    if !opid.starts_with("nvvm.shfl_sync") {
                        stmts.push(MirStmt::CfgNote(MirCfgNote::WarpVoteSync(val_ids[&mask_v])));
                    }
                    let res = op.get_result(0);
                    stmts.push(MirStmt::Assign(val_ids[&res], fallback_rhs_for(res)));
                }
                _ if is_pure_nvvm_value_op(&opid) && op.get_num_results() == 1 => {
                    for arg_v in op.operands() {
                        if let Some(tag) = tags.get(&arg_v) {
                            match tag {
                                LocalTag::SliceParam(p, true) | LocalTag::GlobalPtr(p)
                                    if is_claimed_param(*p) =>
                                {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified slice parameter {p} cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::SharedPtr(sid, _) | LocalTag::DsmemSharedPtr(sid, _)
                                    if spec.no_oob_shared.contains(sid)
                                        || spec.no_data_race.contains(sid) =>
                                {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified shared-memory pointer cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::BarrierPtr { .. }
                                | LocalTag::ClusterBarrierAddr { .. }
                                | LocalTag::ConflictingPtr => {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified mbarrier pointer cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                LocalTag::TmemAddr if spec.tmem_lifecycle => {
                                    return Err(reject(
                                        &opid,
                                        format!(
                                            "verified TMEM address cannot escape into `{opid}`"
                                        ),
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    let res = op.get_result(0);
                    let w = mir_uint_width(ctx, res.get_type(ctx));
                    let rhs = if w > 1 {
                        if op.get_num_operands() == 1 {
                            MirRhs::CtaUint1(opaque_ids[&res], w, val_ids[&op.get_operand(0)])
                        } else {
                            MirRhs::OpaqueUint(opaque_ids[&res], w)
                        }
                    } else {
                        match op.get_num_operands() {
                            0 => MirRhs::CtaConst,
                            1 => MirRhs::CtaUnary(val_ids[&op.get_operand(0)]),
                            2 => MirRhs::CtaBin(
                                val_ids[&op.get_operand(0)],
                                val_ids[&op.get_operand(1)],
                            ),
                            _ => MirRhs::OpaqueVal,
                        }
                    };
                    stmts.push(MirStmt::Assign(val_ids[&res], rhs));
                }
                _ => {
                    return Err(reject(
                        &opid,
                        format!("unsupported operation `{opid}` in verified kernel"),
                    ));
                }
            }
        }

        mir_blocks.push(MirBlockData {
            args: block_args,
            is_loop_header: loop_headers.contains(&new_b),
            stmts,
            term,
        });
    }

    // Fail closed if an obligation names a slice parameter or SharedArray that was never accessed / written.
    for &p in &spec.no_oob_idx {
        if !accessed_params.contains(&p) {
            return Err(reject(
                "no_oob_idx",
                format!("parameter {p} is listed in `no_oob_idx` but never accessed in the kernel"),
            ));
        }
    }
    for &p in &spec.disjoint_writes {
        if !written_params.contains(&p) {
            return Err(reject(
                "disjoint_writes",
                format!(
                    "parameter {p} is listed in `disjoint_writes` but never written in the kernel"
                ),
            ));
        }
    }
    for &p in &spec.no_global_race {
        if !written_params.contains(&p) {
            return Err(reject(
                "no_data_race",
                format!(
                    "parameter {p} is listed in `no_data_race` but never written in the kernel"
                ),
            ));
        }
    }
    for &sid in &spec.no_oob_shared {
        if !accessed_shared.contains(&sid) {
            return Err(reject(
                "no_oob_idx",
                format!(
                    "shared array {sid} is listed in `no_oob_idx` but never accessed in the kernel"
                ),
            ));
        }
    }
    for &sid in &spec.no_data_race {
        if !accessed_shared.contains(&sid) {
            return Err(reject(
                "no_data_race",
                format!(
                    "shared array {sid} is listed in `no_data_race` but never accessed in the kernel"
                ),
            ));
        }
    }

    for &p in &spec.writes_all_elems {
        let g_entries = opt_entries_by_param
            .remove(&p)
            .filter(|v| !v.is_empty())
            .or_else(|| guard_entries_by_param.remove(&p))
            .unwrap_or_default();
        let w_blocks = write_blocks_by_param.remove(&p).unwrap_or_default();
        if g_entries.is_empty() || w_blocks.is_empty() {
            return Err(reject(
                "writes_all_elems",
                format!(
                    "parameter {p} is listed in `writes_all_elems` without a guarded `< len` write path"
                ),
            ));
        }
    }

    let proven_assert_ops: Vec<Ptr<Operation>> =
        candidate_asserts.iter().map(|&(_, op)| op).collect();

    let race_free_shared: Vec<usize> = spec.no_data_race.to_vec();
    check_no_tier2_cross_block_escape(&mir_blocks, local_base_vid, max_local_vid, &reject)?;

    Ok(TranslatedFunction::MirProgram {
        arity,
        spec: Box::new(spec),
        program: Box::new(MirProgramData {
            params,
            shared_decls,
            num_barriers: barrier_decls.len(),
            race_free_shared,
            blocks: mir_blocks,
            candidate_asserts,
            has_cluster_rank_checks,
        }),
        proven_assert_ops,
    })
}

/// Collect the source register IDs read by `stmt` using an exhaustive match over
/// [`MirStmt`] and [`MirRhs`], pushing each register into `out`.
fn push_stmt_read_regs(stmt: &MirStmt, out: &mut Vec<usize>) {
    match stmt {
        MirStmt::Assign(_, rhs) => match rhs {
            MirRhs::Copy(src)
            | MirRhs::NotBool(src)
            | MirRhs::IntCast(_, src)
            | MirRhs::Load(src, _)
            | MirRhs::CvtaShared(src)
            | MirRhs::LoadTmemBase(src, _)
            | MirRhs::AtomicOp(_, _, src, _, _)
            | MirRhs::CtaUint1(_, _, src)
            | MirRhs::CtaUnary(src) => out.push(*src),
            MirRhs::MapSharedRank(l, r)
            | MirRhs::BinOp(_, _, l, r)
            | MirRhs::CheckedOvf(_, _, l, r)
            | MirRhs::CmpOp(_, l, r)
            | MirRhs::PtrOffset(l, r)
            | MirRhs::CtaBin(l, r)
            | MirRhs::MbarTryWait(_, l, r, _) => {
                out.push(*l);
                out.push(*r);
            }
            MirRhs::Tcgen05SmemDesc(a, lbo, sbo, base, mode, swz) => {
                out.extend_from_slice(&[*a, *lbo, *sbo, *base, *mode, *swz]);
            }
            MirRhs::ConstInt(_, _)
            | MirRhs::ConstBool(_)
            | MirRhs::Sreg(_)
            | MirRhs::Index1D
            | MirRhs::Coord2DU32
            | MirRhs::SlicePtr(_)
            | MirRhs::SliceLen(_)
            | MirRhs::SharedBase(_)
            | MirRhs::OpaqueUint(_, _)
            | MirRhs::CtaConst
            | MirRhs::WarpElectPred
            | MirRhs::OpaqueVal => {}
        },
        MirStmt::Store(p, v, _)
        | MirStmt::AtomicStore(_, p, v)
        | MirStmt::MbarArriveExpectTx(_, p, v, _)
        | MirStmt::TmaCopyG2S(p, _, v, _, _)
        | MirStmt::ClcTryCancel(p, _, v, _)
        | MirStmt::TmemAlloc(p, v, _)
        | MirStmt::TmemDealloc(p, v, _)
        | MirStmt::Tcgen05Cp(p, v, _, _, _) => {
            out.push(*p);
            out.push(*v);
        }
        MirStmt::Tcgen05Mma(tv, iv, dvs, _) => {
            out.push(*tv);
            out.push(*iv);
            out.extend_from_slice(dvs);
        }
        MirStmt::AssertCond(_, c) | MirStmt::SyncWarp(c) => out.push(*c),
        MirStmt::BarrierSlotCheck(r)
        | MirStmt::TmaCopyS2G(r)
        | MirStmt::ClusterRankCheck(r)
        | MirStmt::MbarArrive(_, r, _, _)
        | MirStmt::Tcgen05Ld(_, r, _, _)
        | MirStmt::TmemAccess(r, _, _, _) => out.push(*r),
        MirStmt::CfgNote(
            MirCfgNote::MbarInit(_, r)
            | MirCfgNote::TmaWaitGroupRead(r)
            | MirCfgNote::WarpVoteSync(r)
            | MirCfgNote::WarpElect(r)
            | MirCfgNote::NamedBarrier(_, r, _)
            | MirCfgNote::MulticastMask(r)
            | MirCfgNote::MbarClusterAddr(_, r)
            | MirCfgNote::CpAsyncWaitGroup(r),
        ) => out.push(*r),
        MirStmt::SyncThreads | MirStmt::ClusterSync(_) | MirStmt::CfgNote(_) => {}
    }
}

/// Fail closed in both debug and release builds if any basic block reads an upward-exposed
/// Tier-2 register ID (`local_base_vid..max_local_vid`) defined in another block.
fn check_no_tier2_cross_block_escape(
    blocks: &[MirBlockData],
    local_base_vid: usize,
    max_local_vid: usize,
    reject: &dyn Fn(&str, String) -> crate::ExportError,
) -> Result<(), crate::ExportError> {
    let mut read_regs = Vec::new();
    for (b_idx, blk) in blocks.iter().enumerate() {
        let mut defined_here: HashSet<usize> =
            HashSet::with_capacity(blk.args.len() + blk.stmts.len());
        for &(vid, _) in &blk.args {
            if vid >= local_base_vid {
                return Err(reject(
                    "register_allocation",
                    format!("block {b_idx} argument {vid} must be in Tier 1 (< {local_base_vid})"),
                ));
            }
            defined_here.insert(vid);
        }
        for stmt in &blk.stmts {
            read_regs.clear();
            push_stmt_read_regs(stmt, &mut read_regs);
            for &r in &read_regs {
                if !defined_here.contains(&r) && r >= local_base_vid && r < max_local_vid {
                    return Err(reject(
                        "register_allocation",
                        format!(
                            "block {b_idx} reads upward-exposed Tier-2 register {r} (in {local_base_vid}..{max_local_vid})"
                        ),
                    ));
                }
            }
            if let MirStmt::Assign(dst, _) = stmt {
                defined_here.insert(*dst);
            }
        }
        read_regs.clear();
        match &blk.term {
            MirTerminator::Ret | MirTerminator::Unreachable => {}
            MirTerminator::Goto(_, args) => read_regs.extend_from_slice(args),
            MirTerminator::CondBr(c, _, ta, _, fa) => {
                read_regs.push(*c);
                read_regs.extend_from_slice(ta);
                read_regs.extend_from_slice(fa);
            }
        }
        for &r in &read_regs {
            if !defined_here.contains(&r) && r >= local_base_vid && r < max_local_vid {
                return Err(reject(
                    "register_allocation",
                    format!(
                        "block {b_idx} terminator reads upward-exposed Tier-2 register {r} (in {local_base_vid}..{max_local_vid})"
                    ),
                ));
            }
        }
    }
    Ok(())
}
