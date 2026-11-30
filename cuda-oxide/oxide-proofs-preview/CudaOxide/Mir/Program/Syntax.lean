/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import Lean.ToExpr

/-!
# 1-to-1 `PostMem2Reg` MIR Syntax (`CudaOxide.Mir.Program.Syntax`)

Defines the data structures representing a `PostMem2Reg` `dialect-mir` GPU
kernel 1-to-1 inside Lean 4 (`MirFunc`, `BasicBlock`, `Stmt`, `Rhs`, `Terminator`)
along with fixed-width unsigned word arithmetic (`wordMod`, `evalBinOp`).

```text
  PostMem2Reg `dialect-mir`              `CudaOxide.Mir.Program.Syntax`
  ----------------------------------     --------------------------------------
  `^bb(v0: ui32, v1: fp32)`              `BasicBlock { args, stmts, term }`
  `v2 = mir.add (v0, c1)`                `Stmt.assign 2 (.binOp .add 32 0 1)`
  `p  = mir.ptr_offset (base, idx)`      `Stmt.assign p (.ptrOffset base idx)`
  `x  = mir.load (p)` / `mir.store`      `Stmt.assign x (.load p)` / `Stmt.store`
  `nvvm.barrier0`                        `Stmt.syncThreads`
  `mir.cond_br` / `mir.goto` / `return`  `Terminator.condBr` / `.goto` / `.ret`
```
-/
namespace CudaOxide.Mir.Program

/-- Memory address space of a pointer value in `dialect-mir`. -/
inductive AddrSpace where
  /-- Global device memory (`&[T]`, `&mut [T]`, `DisjointSlice<T>`). -/
  | global
  /-- CTA shared memory (`SharedArray<T, N>`). -/
  | shared
  /-- Thread-local stack slot (`mir.alloca`). -/
  | localStack
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq AddrSpace where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Hardware PTX synchronization scope on an atomic memory operation (`nvvm.atomic_scope`). -/
inductive AtomicScope where
  /-- Intra-CTA scope (`.cta` / `BlockAtomic*`). -/
  | block
  /-- Device-wide GPU scope (`.gpu` / `DeviceAtomic*`). -/
  | device
  /-- System-wide GPU + host scope (`.sys` / `SystemAtomic*` / `core::sync::atomic::*`). -/
  | system
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq AtomicScope where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Parameter kind on a kernel `mir.func` entry signature. -/
inductive ParamKind where
  /-- Scalar unsigned integer parameter of `width` bits (`0` for float/opaque scalars). -/
  | scalar (width : Nat)
  /-- Slice parameter `&[T]` (`mutable = false`) or `&mut [T]` (`mutable = true`). -/
  | slice (mutable : Bool)
  /-- Host-partitioned `DisjointSlice<T>` parameter. -/
  | disjointSlice
  deriving Repr, BEq, DecidableEq

instance : LawfulBEq ParamKind where
  rfl := by
    intro a; cases a <;> (try rfl) <;>
      (change instBEqParamKind.beq _ _ = true; simp [instBEqParamKind.beq])
  eq_of_beq := by
    intro a b h; cases a <;> cases b <;> (try contradiction) <;>
      (change instBEqParamKind.beq _ _ = true at h; simp [instBEqParamKind.beq] at h; try simp_all)

/-- Static `SharedArray` declaration inside a `mir.func`. -/
structure SharedDecl where
  /-- Element capacity of the `SharedArray`. -/
  size : Nat
  /-- Byte width of one element. -/
  elemBytes : Nat := 4
  deriving Repr, BEq, DecidableEq

/-- Hardware PTX special register read inside a kernel. -/
inductive Sreg where
  /-- `threadIdx.x` (`nvvm.read_ptx_sreg_tid_x`). -/
  | tidX
  /-- `threadIdx.y` (`nvvm.read_ptx_sreg_tid_y`). -/
  | tidY
  /-- `blockIdx.x` (`nvvm.read_ptx_sreg_ctaid_x`). -/
  | ctaidX
  /-- `blockIdx.y` (`nvvm.read_ptx_sreg_ctaid_y`). -/
  | ctaidY
  /-- `blockDim.x` (`nvvm.read_ptx_sreg_ntid_x`). -/
  | ntidX
  /-- `blockDim.y` (`nvvm.read_ptx_sreg_ntid_y`). -/
  | ntidY
  /-- `gridDim.x` (`nvvm.read_ptx_sreg_nctaid_x`). -/
  | nctaidX
  /-- `gridDim.y` (`nvvm.read_ptx_sreg_nctaid_y`). -/
  | nctaidY
  /-- `gridDim.z` (`nvvm.read_ptx_sreg_nctaid_z`). -/
  | nctaidZ
  /-- Warp lane index `(threadIdx.y * blockDim.x + threadIdx.x) % 32` (`nvvm.read_ptx_sreg_laneid`). -/
  | laneId
  /-- CTA cluster X rank `blockIdx.x % clusterDimX` (`nvvm.read_ptx_sreg_cluster_ctaid_x`). -/
  | clusterCtaidX
  deriving Repr, BEq, DecidableEq

/-- Unsigned integer binary arithmetic / bitwise operator in `dialect-mir`. -/
inductive BinOp where
  /-- Wrapping `width`-bit addition (`mir.add`). -/
  | add
  /-- Wrapping `width`-bit subtraction (`mir.sub`). -/
  | sub
  /-- Wrapping `width`-bit multiplication (`mir.mul`). -/
  | mul
  /-- Unsigned integer quotient (`mir.div`). -/
  | div
  /-- Unsigned integer remainder (`mir.rem`). -/
  | rem
  /-- Bitwise AND (`mir.bitand`). -/
  | bitAnd
  /-- Bitwise OR (`mir.bitor`). -/
  | bitOr
  /-- Bitwise XOR (`mir.bitxor`). -/
  | bitXor
  /-- Left bit-shift (`mir.shl`). -/
  | shl
  /-- Logical right bit-shift (`mir.shr`). -/
  | shr
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq BinOp where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Unsigned integer comparison operator in `dialect-mir`. -/
inductive CmpOp where
  /-- Strict less-than `<` (`mir.lt`). -/
  | lt
  /-- Less-than-or-equal `<=` (`mir.le`). -/
  | le
  /-- Strict greater-than `>` (`mir.gt`). -/
  | gt
  /-- Greater-than-or-equal `>=` (`mir.ge`). -/
  | ge
  /-- Equality `==` (`mir.eq`). -/
  | eq
  /-- Inequality `!=` (`mir.ne`). -/
  | ne
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq CmpOp where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Memory-consistency scope and ordering qualifier on an `mbarrier_try_wait*` operation. -/
inductive MirWaitKind where
  /-- `.acquire.cta` (`mbarrier_try_wait_parity`, `mbarrier_try_wait`, `mbarrier_test_wait`). -/
  | ctaAcquire
  /-- `.acquire.cluster` (`mbarrier_try_wait_parity_cluster`). -/
  | clusterAcquire
  /-- `.relaxed.cluster` (`mbarrier_try_wait_parity_cluster_relaxed`, execution-only). -/
  | clusterRelaxed
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq MirWaitKind where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Control-flow-only hardware operations transcribed 1-to-1 into `BasicBlock.stmts`
    (carrying raw SSA variable IDs so `deriveControlFlowCfg` resolves constants inside Lean 4). -/
inductive MirCfgNote where
  /-- `mbarrier_init(&BAR, countVar)` via generic proxy. -/
  | mbarInit (barId countVar : Nat)
  /-- `mbarrier_inval(&BAR)` resetting `barId` back to `.uninit`. -/
  | mbarInval (barId : Nat)
  /-- `fence_proxy_async_shared_cta()` flushing generic writes to the async proxy. -/
  | proxyFenceAsyncShared
  /-- `cp_async_bulk_commit_group()` committing prior TMA `S2G` stores as one group. -/
  | tmaCommitGroup
  /-- `cp_async_bulk_wait_group_read(maxPendingVar)` / `cp_async_bulk_wait_group(maxPendingVar)`. -/
  | tmaWaitGroupRead (maxPendingVar : Nat)
  /-- `grid::dependency::wait()` (`griddepcontrol.wait`). -/
  | gridDepWait
  /-- `grid::dependency::trigger_dependents()` (`griddepcontrol.launch_dependents`). -/
  | gridDepTrigger
  /-- Unclaimed global-memory load/store or TMA descriptor access (ordered after `gridDepWait` under PDL). -/
  | unverifiedGlobalAccess
  /-- Warp-collective `tcgen05_relinquish_alloc_permit*` (`isCg2` = 2-CTA mode). -/
  | tmemRelinquishPermit (isCg2 : Bool := false)
  /-- Single-thread `tcgen05_commit*(&BAR)` (`isCg2` = 2-CTA, `isMulticast` = `.multicast::cluster`). -/
  | tmemCommit (barId : Nat) (isCg2 : Bool := false) (isMulticast : Bool := false)
  /-- `tcgen05_load_wait()` retiring in-flight `tcgen05_ld` register loads. -/
  | tmemLoadWait
  /-- Consumer read of the register result produced by `tcgen05_ld` site `ldId`. -/
  | tmemLoadUse (ldId : Nat)
  /-- Warp-convergent async `tcgen05_st_*` writing registers into `TMEM` (`drainsLoads` = consumes unretired `tcgen05_ld`). -/
  | tmemStore (drainsLoads : Bool := false)
  /-- Warp-convergent `tcgen05_store_wait()` retiring `tcgen05_st` (and transitively `retiredLdIds`). -/
  | tmemStoreWait (retiredLdIds : List Nat := [])
  /-- `tcgen05_fence_before_thread_sync()`. -/
  | tmemFenceBeforeSync
  /-- `tcgen05_fence_after_thread_sync()`. -/
  | tmemFenceAfterSync
  /-- Synchronous warp vote/redux/match collective (`nvvm.vote_sync_*`, `redux_sync_*`, `match_*_sync`) with `maskVar`. -/
  | warpVoteSync (maskVar : Nat)
  /-- Cluster barrier arrival `barrier_cluster_arrive*` (`isRelaxed = true` for `.relaxed` arrive). -/
  | clusterArrive (isRelaxed : Bool := false)
  /-- Cluster barrier wait `barrier_cluster_wait*`. -/
  | clusterWait
  /-- Hardware warp-leader election `elect.sync` with `maskVar`. -/
  | warpElect (maskVar : Nat)
  /-- Named CTA barrier `barrier.cta.sync{.aligned}` (`barId`, `countVar`, `aligned`). -/
  | namedBarrier (barId countVar : Nat) (aligned : Bool := false)
  /-- Cluster multicast CTA mask check on `maskVar` (`cp.async.bulk...multicast` / `tcgen05.commit...multicast`). -/
  | multicastMask (maskVar : Nat)
  /-- Peer-CTA `mbarrier_arrive_cluster` address provenance check on `(barId, addrVar)`. -/
  | mbarClusterAddr (barId addrVar : Nat)
  /-- `cp.async.commit_group` sealing prior `cp.async` copies into one FIFO group. -/
  | cpAsyncCommitGroup
  /-- `cp.async.wait_group(maxPendingVar)` / `cp.async.wait_all` (`0`). -/
  | cpAsyncWaitGroup (maxPendingVar : Nat)
  deriving Repr, BEq, DecidableEq

/-- Right-hand side of a single SSA assignment statement in `PostMem2Reg` MIR. -/
inductive Rhs where
  /-- Copy / alias an existing SSA variable (`mir.cast` pointer reborrow, etc.). -/
  | copy (src : Nat)
  /-- Unsigned integer constant literal of `width` bits (`mir.constant`). -/
  | constInt (width val : Nat)
  /-- Boolean constant literal (`true` or `false`). -/
  | constBool (b : Bool)
  /-- Hardware special register read (`threadIdx`, `blockIdx`, `blockDim`, `lane_id`). -/
  | sreg (reg : Sreg)
  /-- 64-bit 1D global thread index `blockIdx.x * blockDim.x + threadIdx.x` (`thread::index_1d`). -/
  | index1D
  /-- Packed 2D `u32` coordinates `((row as u64) << 32) + (col as u64)` (`thread::coords_2d_u32`). -/
  | coord2DU32
  /-- Scalar entry parameter `param` (`0 .. params.length - 1`). -/
  | paramScalar (param : Nat)
  /-- Base pointer of slice parameter `param` (`mir.extract_field` index `0`). -/
  | slicePtr (param : Nat)
  /-- Element length of slice parameter `param` (`mir.extract_field` index `1`). -/
  | sliceLen (param : Nat)
  /-- Base pointer of static `SharedArray` `sharedId` (`mir.shared_alloc`). -/
  | sharedBase (sharedId : Nat)
  /-- Cross-CTA Distributed Shared Memory pointer `cluster::map_shared_rank(ptr, rankVar)`. -/
  | mapSharedRank (ptr rankVar : Nat)
  /-- Unsigned `width`-bit binary operation on SSA variables `lhs` and `rhs`. -/
  | binOp (op : BinOp) (width lhs rhs : Nat)
  /-- Unsigned `width`-bit overflow boolean (`true` iff `lhs op rhs` wraps/underflows `width` bits). -/
  | checkedOvf (op : BinOp) (width lhs rhs : Nat)
  /-- Unsigned integer comparison on SSA variables `lhs` and `rhs`. -/
  | cmpOp (op : CmpOp) (lhs rhs : Nat)
  /-- Boolean negation (`mir.not`). -/
  | notBool (src : Nat)
  /-- Unsigned integer width cast to `dstWidth` bits (`mir.cast IntToInt`). -/
  | intCast (dstWidth src : Nat)
  /-- Element pointer offset `base + idx` (`mir.ptr_offset`). -/
  | ptrOffset (base idx : Nat)
  /-- Memory load from pointer variable `ptr` (`mir.load`, with optional post-`barrier.cta.sync` epoch `namedOpt`). -/
  | load (ptr : Nat) (namedOpt : Option Nat := none)
  /-- Hardware `mbarrier_try_wait*(&BAR[slot], parityVar)` poll with raw `parityVar` SSA ID and `waitKind`. -/
  | mbarTryWait (barId slotVar : Nat) (parityVar : Nat := 0) (waitKind : MirWaitKind := .ctaAcquire)
  /-- `.shared::cta` byte offset `cvta_generic_to_shared_offset(ptr)` (`nvvm.cvta_generic_to_shared_offset`). -/
  | cvtaShared (ptr : Nat)
  /-- 64-bit `tcgen05` shared-memory matrix descriptor `nvvm.tcgen05_smem_descriptor`
      packing `(addr, lbo, sbo, base, mode, swizzle)` SSA variables 1-to-1. -/
  | tcgen05SmemDesc (addr lbo sbo base mode swizzle : Nat)
  /-- Load the base `TMEM` handle from shared-memory slot `ptr` (`TMEM_ADDR[0]`, `colsHint = 0` resolves from `tmemAlloc`). -/
  | loadTmemBase (ptr : Nat) (colsHint : Nat := 0) (namedOpt : Option Nat := none)
  /-- Result-producing atomic memory access (`atomic_load`, `atomic_rmw`, `atomic_cmpxchg`, `packed_atomic_add`). -/
  | atomicOp (isWrite : Bool) (scope : AtomicScope) (ptr id width : Nat)
  /-- Arbitrary `width`-bit unsigned integer produced by an opaque call/extract (`id`, `width`). -/
  | opaqueUint (id width : Nat)
  /-- Arbitrary `width`-bit unsigned integer whose CTA-uniformity follows `src` (`clc_query_*`, race-free SMEM `u32`). -/
  | ctaUint1 (id width src : Nat)
  /-- Zero-operand CTA-uniform non-index constant (`mir.float_constant`). -/
  | ctaConst
  /-- Single-operand pure combinational / CTA-query op (`clc_query_is_canceled`). -/
  | ctaUnary (src : Nat)
  /-- Two-operand pure combinational non-index op (floating-point comparison). -/
  | ctaBin (lhs rhs : Nat)
  /-- Hardware `elect.sync` warp-leader predicate (`true` on elected lane `env.electLane(warp) % 32`). -/
  | warpElectPred
  /-- Non-index floating-point or aggregate value (`fp16`, `bf16`, `fp32`, etc.). -/
  | opaqueVal
  deriving Repr, DecidableEq

/-- Non-terminating statement inside a `BasicBlock`, in exact program order. -/
inductive Stmt where
  /-- SSA variable definition `dst = rhs`. -/
  | assign (dst : Nat) (rhs : Rhs)
  /-- Memory store `*ptr = val` (`mir.store`, or `isCpAsync = true` for 1-to-1 `cp.async.*`). -/
  | store (ptr val : Nat) (isCpAsync : Bool := false)
  /-- Atomic memory store `*ptr = val` with PTX scope `scope` (`nvvm.atomic_store`). -/
  | atomicStore (scope : AtomicScope) (ptr val : Nat)
  /-- Bounds or invariant assertion (`mir.assert`), carrying a deterministic `assertId`. -/
  | assertCond (assertId cond : Nat)
  /-- CTA-wide barrier `thread::sync_threads()` (`nvvm.barrier0`). -/
  | syncThreads
  /-- Cluster-wide barrier `cluster::cluster_sync()` (`fromBarrierWait = true` for `barrier.cluster.wait`). -/
  | clusterSync (fromBarrierWait : Bool := false)
  /-- Intra-warp barrier `warp::sync_mask(mask)` (`maskVarOpt = none` for literal `u32::MAX` in model tests). -/
  | syncWarp (maskVarOpt : Option Nat := none)
  /-- Bounds-checked slot reference on a `SharedArray<Barrier, N>` pointer `ptr`. -/
  | barrierSlotCheck (ptr : Nat)
  /-- Asynchronous TMA `S2G` shared-memory source read `cp_async_bulk_tensor_*_s2g(ptr, ...)`. -/
  | tmaCopyS2G (ptr : Nat)
  /-- Bounds-checked peer CTA rank (`rank < clusterDimX`) on `cluster::map_shared_rank*`. -/
  | clusterRankCheck (rankVar : Nat)
  /-- Plain thread arrival `mbarrier_arrive*(&BAR[slot])` (`isRelease = false` for `.relaxed`, `isCluster` for remote). -/
  | mbarArrive (barId slotVar : Nat) (isRelease : Bool := true) (isCluster : Bool := false)
  /-- Byte-counted arrival `mbarrier_arrive_expect_tx*(&BAR[slot], count, txBytesVar)` carrying raw SSA `txBytesVar`. -/
  | mbarArriveExpectTx (barId slotVar txBytesVar : Nat) (isCluster : Bool := false)
  /-- 1-to-1 asynchronous TMA `g2s` copy on `ptr` and `(barId, slotVar)` (element span derived in Lean from `expect_tx`). -/
  | tmaCopyG2S (ptr barId slotVar : Nat) (spanHint : Nat := 0) (isCg2 : Bool := false) (isMulticast : Bool := false)
  /-- Asynchronous 16-byte Blackwell CLC `clc_try_cancel*` writing `ptr` on `(barId, slotVar)`. -/
  | clcTryCancel (ptr barId slotVar : Nat) (isMulticast : Bool := false)
  /-- Warp-collective `tcgen05_alloc(ptr, colsVar)` writing `TMEM` handle slot `ptr` (`colsIsLiteral` for model tests). -/
  | tmemAlloc (ptr colsVar : Nat) (isCg2 : Bool := false) (colsIsLiteral : Bool := false)
  /-- Warp-collective `tcgen05_dealloc(addrVar, colsVar)` freeing `TMEM` columns. -/
  | tmemDealloc (addrVar colsVar : Nat) (isCg2 : Bool := false)
  /-- Asynchronous `tcgen05.mma*` reading raw 32-bit `idescVar` and 64-bit SMEM descriptors `descVars` into `tmemVar`. -/
  | tcgen05Mma (tmemVar idescVar : Nat) (descVars : List Nat) (isCg2 : Bool := false)
  /-- Asynchronous `tcgen05.cp*` copying `descVar` (`heightLanes x widthCols`) into `tmemVar`. -/
  | tcgen05Cp (tmemVar descVar heightLanes widthCols : Nat) (isCg2 : Bool := false)
  /-- Warp-restricted `tcgen05.ld*` (`ldId`) reading `heightLanes x widthCols` from `tmemVar`. -/
  | tcgen05Ld (ldId tmemVar heightLanes widthCols : Nat)
  /-- Asynchronous `tcgen05` shared-memory descriptor read of `tileBytes` bytes from `descVar` (legacy/fixture form). -/
  | smemDescRead (descVar tileBytes : Nat)
  /-- Blackwell Tensor Memory (`TMEM`) access (`tmemVar`, `heightLanes`, `widthCols`, `warpRestricted`). -/
  | tmemAccess (tmemVar heightLanes widthCols : Nat) (warpRestricted : Bool)
  /-- Non-memory control-flow / lifecycle instruction (`mbarInit`, `proxyFence`, `tmemCommit`, `gridDep*`, etc.). -/
  | cfgNote (note : MirCfgNote)
  deriving Repr, DecidableEq

/-- Block terminator transferring control to successor blocks or returning. -/
inductive Terminator where
  /-- Kernel return (`mir.return`). -/
  | ret
  /-- Unreachable exhaustiveness sink (`mir.unreachable`). -/
  | unreachable
  /-- Unconditional jump passing `args` to `target`'s block parameters (`mir.goto`). -/
  | goto (target : Nat) (args : List Nat)
  /-- Conditional branch on boolean `cond` (`mir.cond_br`). -/
  | condBr (cond : Nat) (thenBlk : Nat) (thenArgs : List Nat) (elseBlk : Nat) (elseArgs : List Nat)
  deriving Repr, DecidableEq

/-- Block parameter `(varId, width)` on a `BasicBlock` (`width = 0` for opaque/float, `1` for bool). -/
structure BlockArg where
  /-- SSA variable identifier bound on entry to this block. -/
  varId : Nat
  /-- Integer bit width (`8`, `16`, `32`, `64`), `1` for `i1` bool, or `0` for opaque/float. -/
  width : Nat
  deriving Repr, DecidableEq

/-- One basic block in a transcribed `PostMem2Reg` `MirFunc`. -/
structure BasicBlock where
  /-- SSA block parameters populated by predecessor `goto` / `condBr` operands. -/
  args : List BlockArg := []
  /-- True when this block is a cyclic loop header (`dst <= src` backedge target). -/
  isLoopHeader : Bool := false
  /-- Ordered non-terminating statements inside this block. -/
  stmts : List Stmt := []
  /-- Block-ending control-flow terminator. -/
  term : Terminator := .ret
  deriving Repr, DecidableEq

/-- Comparison operator in a host-checked `#[launch_contract(requires = (...))]` relation. -/
inductive ReqCmp where
  /-- Greater than or equal (`lhs >= rhs`). -/
  | ge
  /-- Strictly greater than (`lhs > rhs`). -/
  | gt
  /-- Less than or equal (`lhs <= rhs`). -/
  | le
  /-- Strictly less than (`lhs < rhs`). -/
  | lt
  /-- Equal (`lhs == rhs`). -/
  | eq
  /-- Not equal (`lhs != rhs`). -/
  | ne
  deriving Repr, DecidableEq

/-- Arithmetic expression in a host-checked `#[launch_contract(requires = (...))]` relation. -/
inductive ReqExpr where
  /-- Unsigned 64-bit integer literal (`0 <= val < 2^64`). -/
  | const (val : Nat)
  /-- Unsigned integer scalar kernel parameter (`u8`/`u16`/`u32`/`u64`/`usize` or `Uniform<...>`). -/
  | scalar (param : Nat)
  /-- Runtime element length `<param>.len()` of a slice or `DisjointSlice` parameter. -/
  | sliceLen (param : Nat)
  /-- Checked 64-bit unsigned addition (`lhs + rhs`). -/
  | add (lhs rhs : ReqExpr)
  /-- Checked 64-bit unsigned subtraction (`lhs - rhs`). -/
  | sub (lhs rhs : ReqExpr)
  /-- Checked 64-bit unsigned multiplication (`lhs * rhs`). -/
  | mul (lhs rhs : ReqExpr)
  deriving Repr, DecidableEq

/-- Single host-checked `lhs <cmp> rhs` precondition from `#[launch_contract(requires = (...))]`. -/
structure ReqRel where
  /-- Comparison operator relating `lhs` and `rhs`. -/
  cmp : ReqCmp
  /-- Left-hand arithmetic expression. -/
  lhs : ReqExpr
  /-- Right-hand arithmetic expression. -/
  rhs : ReqExpr
  deriving Repr, DecidableEq

/-- Complete `PostMem2Reg` kernel function transcribed line by line from `dialect-mir`. -/
structure MirFunc where
  /-- Launch domain dimension (`1` or `2`). -/
  domain : Nat := 1
  /-- Static CTA X thread count (`reqntid_x`). -/
  blockDimX : Nat
  /-- Static CTA Y thread count (`reqntid_y`, `1` for 1D). -/
  blockDimY : Nat := 1
  /-- Static CTA cluster X count (`cluster_dim_x`, `1` when non-clustered). -/
  clusterDimX : Nat := 1
  /-- True when `u32_coordinates` launch contract guarantees `bx * blockDimX + tx < 2^32`. -/
  u32Coords : Bool := false
  /-- Kernel entry parameter kinds (`0 .. params.length - 1`). -/
  params : List ParamKind
  /-- Host-checked `#[launch_contract(requires = (...))]` preconditions over parameters and slice lengths. -/
  requires : List ReqRel := []
  /-- Static `SharedArray` declarations (`0 .. sharedDecls.length - 1`). -/
  sharedDecls : List SharedDecl := []
  /-- Static `Barrier` (`mbarrier`) declaration count (`0 .. numBarriers - 1`). -/
  numBarriers : Nat := 0
  /-- `SharedArray` IDs proved race-free (`no_data_race`), whose uniform-index reads are CTA-uniform. -/
  raceFreeShared : List Nat := []
  /-- Topologically ordered basic blocks (`0` is the entry block). -/
  blocks : List BasicBlock
  deriving Repr, DecidableEq

/-- Look up basic block `b` in `f` (returning an empty `unreachable` block if out of bounds). -/
def MirFunc.blockAt (f : MirFunc) (b : Nat) : BasicBlock :=
  f.blocks.getD b { term := .unreachable }

/-- Collect every valid non-entry block-argument edge `(dstBlk, paramIdx, argVarId, srcBlk, armIdx, passedVarId)`
    across `f` in a single pass (`armIdx = 0` for `goto` / `condBr` then-arm, `1` for else-arm). -/
def collectAllArgEdges (f : MirFunc) : List (Nat × Nat × Nat × Nat × Nat × Nat) :=
  let dstArgLists := f.blocks.map fun blk => blk.args.map BlockArg.varId
  let pushArgs := fun (dst src arm : Nat) (args : List Nat) (acc : List (Nat × Nat × Nat × Nat × Nat × Nat)) =>
    if dst == 0 then acc
    else
      let dArgs := dstArgLists.getD dst []
      (List.range (min dArgs.length args.length)).foldr (fun k a =>
        match dArgs[k]?, args[k]? with
        | some argId, some v => (dst, k, argId, src, arm, v) :: a
        | _, _ => a) acc
  let rec go : Nat → List BasicBlock → List (Nat × Nat × Nat × Nat × Nat × Nat)
    | _, [] => []
    | p, blk :: rest =>
        let tail := go (p + 1) rest
        match blk.term with
        | .goto dst args => pushArgs dst p 0 args tail
        | .condBr _ tBlk tArgs fBlk fArgs =>
            pushArgs tBlk p 0 tArgs (pushArgs fBlk p 1 fArgs tail)
        | .ret | .unreachable => tail
  go 0 f.blocks

/-- Wrap `n` modulo `2 ^ width` for fixed-width unsigned MIR arithmetic (`width = 0` means unbounded `Nat`). -/
def wordMod : Nat → Nat → Nat
  | 0, n => n
  | w + 1, n => n % (2 ^ (w + 1))

/-- Evaluate an unsigned `width`-bit binary MIR operator on concrete `Nat` values. -/
def evalBinOp (op : BinOp) (width a b : Nat) : Nat :=
  match op with
  | .add => wordMod width (a + b)
  | .sub =>
      if b ≤ a then wordMod width (a - b)
      else wordMod width (2 ^ width - ((b - a) % (2 ^ width)))
  | .mul => wordMod width (a * b)
  | .div => a / b
  | .rem => a % b
  | .bitAnd => a &&& b
  | .bitOr => a ||| b
  | .bitXor => a ^^^ b
  | .shl => wordMod width (a * (2 ^ (b % max 1 width)))
  | .shr => a / (2 ^ (b % max 1 width))

/-- Evaluate an unsigned integer comparison operator on concrete `Nat` values. -/
def evalCmpOp (op : CmpOp) (a b : Nat) : Bool :=
  match op with
  | .lt => decide (a < b)
  | .le => decide (a ≤ b)
  | .gt => decide (b < a)
  | .ge => decide (b ≤ a)
  | .eq => decide (a = b)
  | .ne => decide (a ≠ b)

end CudaOxide.Mir.Program
