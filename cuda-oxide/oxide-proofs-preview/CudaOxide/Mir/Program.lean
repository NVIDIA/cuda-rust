/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import Lean.ToExpr

/-!
# Line-by-Line `PostMem2Reg` MIR Program & Semantics (`CudaOxide.Mir.Program`)

Represents a `PostMem2Reg` `dialect-mir` GPU kernel function 1-to-1 as basic
blocks of SSA statements and terminators, together with its small-step per-thread
operational semantics:

```text
  PostMem2Reg `dialect-mir`              `CudaOxide.Mir.Program`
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
  /-- Warp-convergent `tcgen05_store_wait()`. -/
  | tmemStoreWait
  /-- `tcgen05_fence_before_thread_sync()`. -/
  | tmemFenceBeforeSync
  /-- `tcgen05_fence_after_thread_sync()`. -/
  | tmemFenceAfterSync
  /-- Synchronous warp vote/redux/match collective (`nvvm.vote_sync_*`, `redux_sync_*`, `match_*_sync`) with `maskVar`. -/
  | warpVoteSync (maskVar : Nat)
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
  /-- Memory load from pointer variable `ptr` (`mir.load`). -/
  | load (ptr : Nat)
  /-- Hardware `mbarrier_try_wait*(&BAR[slot], parityVar)` poll with raw `parityVar` SSA ID and `waitKind`. -/
  | mbarTryWait (barId slotVar : Nat) (parityVar : Nat := 0) (waitKind : MirWaitKind := .ctaAcquire)
  /-- `.shared::cta` byte offset `cvta_generic_to_shared_offset(ptr)` (`nvvm.cvta_generic_to_shared_offset`). -/
  | cvtaShared (ptr : Nat)
  /-- Load the base `TMEM` handle from shared-memory slot `ptr` (`TMEM_ADDR[0]`, `colsHint = 0` resolves from `tmemAlloc`). -/
  | loadTmemBase (ptr : Nat) (colsHint : Nat := 0)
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
  /-- Non-index floating-point or aggregate value (`fp16`, `bf16`, `fp32`, etc.). -/
  | opaqueVal
  deriving Repr, DecidableEq

/-- Non-terminating statement inside a `BasicBlock`, in exact program order. -/
inductive Stmt where
  /-- SSA variable definition `dst = rhs`. -/
  | assign (dst : Nat) (rhs : Rhs)
  /-- Memory store `*ptr = val` (`mir.store`). -/
  | store (ptr val : Nat)
  /-- Atomic memory store `*ptr = val` with PTX scope `scope` (`nvvm.atomic_store`). -/
  | atomicStore (scope : AtomicScope) (ptr val : Nat)
  /-- Bounds or invariant assertion (`mir.assert`), carrying a deterministic `assertId`. -/
  | assertCond (assertId cond : Nat)
  /-- CTA-wide barrier `thread::sync_threads()` (`nvvm.barrier0`). -/
  | syncThreads
  /-- Cluster-wide barrier `cluster::cluster_sync()` (`nvvm.cluster_sync` / `nvvm.cluster_barrier`). -/
  | clusterSync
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
  /-- Warp-collective `tcgen05_alloc(ptr, colsVar)` writing `TMEM` handle slot `ptr` (`colsHint > 0` for model tests). -/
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

/-- Decode a 32-bit Blackwell `tcgen05` instruction descriptor `idesc` (PTX ISA 9.7.18) into
    `(heightLanes, widthCols)` (`isCg2 = true` halves per-CTA `M` height when `mRaw ≥ 128`). -/
def decodeTcgen05Idesc (idesc : Nat) (isCg2 : Bool) : Option (Nat × Nat) :=
  if idesc < 256 then none
  else
    let nDim := ((idesc / 131072) % 64) * 8
    let mRaw := ((idesc / 16777216) % 32) * 16
    let mDim := if isCg2 && 128 ≤ mRaw then mRaw / 2 else mRaw
    if mDim == 0 || nDim == 0 then none else some (mDim, nDim)

/-- Look up key `k` in an association list `xs`. -/
def assocLookup {α : Type} (k : Nat) : List (Nat × α) → Option α
  | [] => none
  | (x, v) :: rest => if x == k then some v else assocLookup k rest

/-- Insert or overwrite `(k, v)` in `xs` without copying `xs` when `k` is not present. -/
def assocSet {α : Type} (k : Nat) (v : α) (xs : List (Nat × α)) : List (Nat × α) :=
  match assocLookup k xs with
  | none => (k, v) :: xs
  | some _ => (k, v) :: xs.filter (fun p => p.1 != k)

/-- Remove any binding for `k` from `xs` (no-op `O(|xs|)` check when `k` is absent). -/
def assocErase {α : Type} (k : Nat) (xs : List (Nat × α)) : List (Nat × α) :=
  match assocLookup k xs with
  | none => xs
  | some _ => xs.filter (fun p => p.1 != k)

/-- Fast power-of-two lookup avoiding `2 ^ 64` exponentiation in kernel WHNF. -/
def fastPow2 : Nat → Nat
  | 8 => 256
  | 16 => 65536
  | 32 => 4294967296
  | 64 => 18446744073709551616
  | w => 2 ^ w

/-- Fast unsigned modular wraparound `val mod 2^w` for static summary passes. -/
def fastWordMod (w val : Nat) : Nat :=
  if w == 0 then val else val % fastPow2 w

/-- 16-bucket `Nat` hash set for `O(1)` membership tests in kernel WHNF. -/
abbrev NatSet16 := List (List Nat)

/-- Empty 16-bucket `NatSet16`. -/
def NatSet16.empty : NatSet16 := List.replicate 16 []

/-- Membership check in `NatSet16`. -/
def NatSet16.contains (s : NatSet16) (v : Nat) : Bool :=
  (s.getD (v % 16) []).contains v

/-- Insert `v` into `NatSet16`. -/
def NatSet16.insert (s : NatSet16) (v : Nat) : NatSet16 :=
  let b := v % 16
  let bucket := s.getD b []
  if bucket.contains v then s else s.set b (v :: bucket)

/-- Compute the set of variable IDs that are `BlockArg`s or assigned more than once across `f`
    in a single linear `O(stmts)` pass (replacing quadratic `defSites.filter`). -/
def collectMultiOrArgVars (f : MirFunc) : NatSet16 :=
  let initMulti := f.blocks.foldl (fun acc blk =>
    blk.args.foldl (fun a ba => a.insert ba.varId) acc) NatSet16.empty
  let (_, multi) := f.blocks.foldl (fun (seen, mult) blk =>
    blk.stmts.foldl (fun (sn, ml) st =>
      match st with
      | .assign dst _ =>
          if ml.contains dst then (sn, ml)
          else if sn.contains dst then (sn, ml.insert dst)
          else (sn.insert dst, ml)
      | _ => (sn, ml)) (seen, mult)) (NatSet16.empty, initMulti)
  multi

/-- Coordinates of one executing GPU hardware thread. -/
structure ThreadCtx where
  /-- CTA grid X coordinate (`blockIdx.x`). -/
  bx : Nat
  /-- CTA grid Y coordinate (`blockIdx.y`). -/
  by_ : Nat
  /-- Intra-CTA thread X coordinate (`threadIdx.x`). -/
  tx : Nat
  /-- Intra-CTA thread Y coordinate (`threadIdx.y`). -/
  ty : Nat
  deriving Repr, DecidableEq

/-- True when `t` lies within the valid `(blockDimX, blockDimY)` CTA bounds and 32-bit PTX
    `ctaid` hardware range of `f` (`by_ = 0` on 1D kernels). -/
def MirFunc.validThread (f : MirFunc) (t : ThreadCtx) : Prop :=
  t.tx < f.blockDimX ∧
  t.ty < f.blockDimY ∧
  t.bx < 4294967296 ∧
  t.by_ < 4294967296 ∧
  (if f.domain == 1 then t.by_ = 0 else True) ∧
  (if f.u32Coords then t.bx * f.blockDimX + t.tx < 4294967296 else True)

/-- Uniform kernel launch arguments (`scalar` values, `sliceLen` element counts, `mbarFlag`
    completion witnesses, and per-thread opaque uints). -/
structure InputEnv where
  /-- Runtime unsigned value of scalar parameter `p`. -/
  scalar : Nat → Nat
  /-- Runtime element count `.len()` of slice parameter `p`. -/
  sliceLen : Nat → Nat
  /-- Completion witness for `mbarrier_try_wait_parity` on `(barId, slot)`. -/
  mbarFlag : Nat → Nat → Bool := fun _ _ => false
  /-- Arbitrary runtime unsigned value returned by an opaque operation `id` on thread `t`. -/
  opaqueUint : ThreadCtx → Nat → Nat := fun _ _ => 0
  /-- CTA-uniform 32-bit grid dimension `gridDim.{x, y, z}` (`dim = 0, 1, 2`). -/
  nctaid : Nat → Nat := fun _ => 1

/-- Conjunction of bit-width bounds `env.scalar i < 2 ^ w` and `env.sliceLen i < 2 ^ 64` over `params`. -/
def paramBoundsProp (env : InputEnv) : Nat → List ParamKind → Prop
  | _, [] => True
  | idx, (.scalar w) :: rest =>
      (if 0 < w then env.scalar idx < 2 ^ w else True) ∧ paramBoundsProp env (idx + 1) rest
  | idx, _ :: rest =>
      env.sliceLen idx ≤ 9223372036854775807 ∧ paramBoundsProp env (idx + 1) rest

/-- Evaluate a host-checked `ReqExpr` in `Nat` under `env`. -/
def ReqExpr.eval (env : InputEnv) : ReqExpr → Nat
  | .const v => v
  | .scalar p => env.scalar p
  | .sliceLen p => env.sliceLen p
  | .add a b => a.eval env + b.eval env
  | .sub a b => a.eval env - b.eval env
  | .mul a b => a.eval env * b.eval env

/-- Host `u64::checked_{add,sub,mul}` non-overflow and non-underflow guards for `ReqExpr`. -/
def ReqExpr.checkedOk (env : InputEnv) : ReqExpr → Prop
  | .const v => v < 18446744073709551616
  | .scalar _ | .sliceLen _ => True
  | .add a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      a.eval env + b.eval env < 18446744073709551616
  | .sub a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      b.eval env ≤ a.eval env
  | .mul a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      a.eval env * b.eval env < 18446744073709551616

/-- Propositional truth of one host-checked `ReqRel` under `env` (`u64`-checked arithmetic + comparison). -/
def ReqRel.holds (env : InputEnv) (rel : ReqRel) : Prop :=
  rel.lhs.checkedOk env ∧
  rel.rhs.checkedOk env ∧
  match rel.cmp with
  | .ge => rel.rhs.eval env ≤ rel.lhs.eval env
  | .gt => rel.rhs.eval env < rel.lhs.eval env
  | .le => rel.lhs.eval env ≤ rel.rhs.eval env
  | .lt => rel.lhs.eval env < rel.rhs.eval env
  | .eq => rel.lhs.eval env = rel.rhs.eval env
  | .ne => rel.lhs.eval env ≠ rel.rhs.eval env

/-- Conjunction of host-checked `#[launch_contract(requires = (...))]` relations over `rels`. -/
def reqRelsHold (env : InputEnv) : List ReqRel → Prop
  | [] => True
  | r :: rest => r.holds env ∧ reqRelsHold env rest

/-- True when `env` satisfies scalar/slice bit-width bounds and host `requires` relations of `f`. -/
def MirFunc.validInput (f : MirFunc) (env : InputEnv) : Prop :=
  paramBoundsProp env 0 f.params ∧ reqRelsHold env f.requires

/-- Runtime value held by an SSA variable during concrete execution of `MirFunc`. -/
inductive Val where
  /-- Unsigned machine integer value. -/
  | int (n : Nat)
  /-- Boolean predicate value (`i1`). -/
  | bool (b : Bool)
  /-- Typed element pointer `(space, bufId, elemOffset)`. -/
  | ptr (space : AddrSpace) (bufId offset : Nat)
  /-- `.shared::cta` byte offset into `SharedArray` `sharedId` (`cvta_generic_to_shared_offset`). -/
  | smemOff (sharedId byteOff : Nat)
  /-- 64-bit `tcgen05` shared-memory matrix descriptor into `SharedArray` `sharedId` at `byteOff`. -/
  | smemDesc (sharedId byteOff : Nat)
  /-- 32-bit Blackwell `TMEM` address `(lane << 16) + col` relative to an `allocCols` allocation. -/
  | tmemPtr (allocCols relAddr : Nat)
  /-- Non-index float/aggregate value. -/
  | unk
  deriving Repr, DecidableEq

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

/-- Concrete register map from SSA variable ID to its runtime `Val`. -/
abbrev RegFile := Nat → Val

/-- Update one SSA variable `dst` in `regs`. -/
def RegFile.set (regs : RegFile) (dst : Nat) (v : Val) : RegFile :=
  fun k => if k == dst then v else regs k

/-- Bind a block's formal `BlockArg` list in parallel from `callerRegs` onto `baseRegs`. -/
def bindBlockArgs (callerRegs baseRegs : RegFile) : List BlockArg → List Nat → RegFile
  | [], _ | _, [] => baseRegs
  | fa :: fas, av :: avs =>
      bindBlockArgs callerRegs (baseRegs.set fa.varId (callerRegs av)) fas avs

/-- Evaluate the unsigned `width`-bit overflow flag of `mir.checked_add` / `checked_sub` / `checked_mul`. -/
def evalCheckedOvf (op : BinOp) (width a b : Nat) : Bool :=
  if width == 0 then false
  else
    let m := 2 ^ width
    match op with
    | .add => decide (m ≤ a % m + b % m)
    | .sub => decide (a % m < b % m)
    | .mul => decide (m ≤ (a % m) * (b % m))
    | _ => true

/-- Evaluate one `Rhs` expression in `(f, env, t, regs)`. -/
def evalRhs (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (regs : RegFile) : Rhs → Val
  | .copy src => regs src
  | .constInt w val => .int (wordMod w val)
  | .constBool b => .bool b
  | .sreg .tidX => .int t.tx
  | .sreg .tidY => .int t.ty
  | .sreg .ctaidX => .int t.bx
  | .sreg .ctaidY => .int t.by_
  | .sreg .ntidX => .int f.blockDimX
  | .sreg .ntidY => .int f.blockDimY
  | .sreg .nctaidX => .int (wordMod 32 (env.nctaid 0))
  | .sreg .nctaidY => .int (wordMod 32 (env.nctaid 1))
  | .sreg .nctaidZ => .int (wordMod 32 (env.nctaid 2))
  | .sreg .laneId => .int ((t.ty * f.blockDimX + t.tx) % 32)
  | .sreg .clusterCtaidX => .int (t.bx % max 1 f.clusterDimX)
  | .index1D => .int (wordMod 64 (t.bx * f.blockDimX + t.tx))
  | .coord2DU32 =>
      let col := wordMod 64 (evalBinOp .add 32 (evalBinOp .mul 32 t.bx f.blockDimX) t.tx)
      let row := wordMod 64 (evalBinOp .add 32 (evalBinOp .mul 32 t.by_ f.blockDimY) t.ty)
      .int (evalBinOp .add 64 (evalBinOp .shl 64 row 32) col)
  | .paramScalar p => .int (env.scalar p)
  | .slicePtr p => .ptr .global p 0
  | .sliceLen p => .int (env.sliceLen p)
  | .sharedBase s => .ptr .shared s 0
  | .mapSharedRank ptr _ => regs ptr
  | .binOp op w l r =>
      match regs l, regs r with
      | .int a, .int b => .int (evalBinOp op w a b)
      | .smemOff sid base, .int d =>
          if op == .add then .smemOff sid (base + d)
          else if op == .shr && d == 4 then .smemDesc sid base
          else .unk
      | .int d, .smemOff sid base =>
          if op == .add then .smemOff sid (d + base) else .unk
      | .smemDesc sid base, .int d =>
          if op == .add then .smemDesc sid (base + d * 16)
          else if op == .bitAnd || op == .bitOr then .smemDesc sid base
          else .unk
      | .int d, .smemDesc sid base =>
          if op == .add then .smemDesc sid (d * 16 + base)
          else if op == .bitAnd || op == .bitOr then .smemDesc sid base
          else .unk
      | .tmemPtr cols rel, .int d =>
          if op == .add then .tmemPtr cols (wordMod w (rel + d)) else .unk
      | .int d, .tmemPtr cols rel =>
          if op == .add then .tmemPtr cols (wordMod w (d + rel)) else .unk
      | _, _ => .unk
  | .cmpOp op l r =>
      match regs l, regs r with
      | .int a, .int b => .bool (evalCmpOp op a b)
      | _, _ => .unk
  | .checkedOvf op w l r =>
      match regs l, regs r with
      | .int a, .int b => .bool (evalCheckedOvf op w a b)
      | _, _ => .unk
  | .notBool src =>
      match regs src with
      | .bool b => .bool (!b)
      | _ => .unk
  | .intCast dstW src =>
      match regs src with
      | .int a => .int (wordMod dstW a)
      | .smemOff sid b => if 32 ≤ dstW then .smemOff sid b else .unk
      | _ => .unk
  | .ptrOffset base idx =>
      match regs base, regs idx with
      | .ptr sp bid off, .int delta => .ptr sp bid (off + delta)
      | _, _ => .unk
  | .load _ => .unk
  | .mbarTryWait barId slotVar _ waitKind =>
      if waitKind == .clusterRelaxed then .unk
      else
        let s := match regs slotVar with | .int k => k | _ => 0
        .bool (env.mbarFlag barId s)
  | .cvtaShared ptr =>
      match regs ptr with
      | .ptr .shared sid off =>
          let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
          .smemOff sid (off * eb)
      | _ => .unk
  | .loadTmemBase _ _ => .unk
  | .atomicOp _ _ _ id w => if 1 < w then .int (wordMod w (env.opaqueUint t id)) else .unk
  | .opaqueUint id w | .ctaUint1 id w _ => .int (wordMod w (env.opaqueUint t id))
  | .ctaConst | .ctaUnary _ | .ctaBin _ _ | .opaqueVal => .unk

/-- Memory access event observed while executing a basic block. -/
structure MemEvent where
  /-- `true` for `Stmt.store` / `atomicStore` / RMW `atomicOp` / `tmaCopyG2S` / `tmemAlloc`, `false` for reads. -/
  isWrite : Bool
  /-- Target address space (`.global` or `.shared`). -/
  space : AddrSpace
  /-- Parameter index (for `.global`) or `SharedArray` ID (for `.shared`). -/
  bufId : Nat
  /-- Evaluated element offset (`0`-based). -/
  index : Nat
  /-- Monotonic CTA barrier phase (`syncThreads` count executed prior to this event). -/
  phase : Nat
  /-- Monotonic intra-warp barrier phase (`syncWarp` count executed prior to this event). -/
  warpPhase : Nat := 0
  /-- `some (barId, slot)` when released by an `mbarrier` arrival or TMA transfer on `BAR[slot]`. -/
  syncBar : Option (Nat × Nat) := none
  /-- `some scope` when executed via a PTX atomic operation, or `none` for non-atomic accesses. -/
  atomicScope : Option AtomicScope := none
  deriving Repr, DecidableEq

/-- Blackwell Tensor Memory (`TMEM`) access event observed while executing a basic block. -/
structure TmemEvent where
  /-- Dynamically allocated `TMEM` column capacity (`tcgen05_alloc`). -/
  allocCols : Nat
  /-- Evaluated 32-bit `(lane << 16) + col` address relative to the allocation base. -/
  relAddr : Nat
  /-- Number of `TMEM` lanes accessed (`4..128`). -/
  heightLanes : Nat
  /-- Number of 32-bit `TMEM` columns accessed (`1..256`). -/
  widthCols : Nat
  /-- True for `tcgen05.ld` / `tcgen05.st`, which must stay inside the warp's 32-lane slice. -/
  warpRestricted : Bool
  deriving Repr, DecidableEq

/-- Step block-local `(constMap, maxMap, id1Map, id2Map, ptrMap)` sequentially across `stmts`. -/
def stepBlockConstMax (stmts : List Stmt)
    (cMap mMap : List (Nat × Nat))
    (id1Map id2Map : List (Nat × (Nat × Nat)))
    (pMap : List (Nat × (Nat × Nat))) :
    List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
    List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat)) :=
  stmts.foldl (fun (cm, mm, i1, i2, pm) st =>
    match st with
    | .assign dst rhs =>
        let cOpt : Option Nat := match rhs with
          | .constInt w v => some (fastWordMod w v)
          | .copy s => assocLookup s cm
          | .intCast dw s => (assocLookup s cm).map (fastWordMod dw)
          | .binOp op w l r =>
              match assocLookup l cm, assocLookup r cm with
              | some cl, some cr => some (evalBinOp op w cl cr)
              | _, _ => none
          | _ => none
        let mOpt : Option Nat := match cOpt with
          | some c => some c
          | none =>
              match rhs with
              | .copy s => assocLookup s mm
              | .intCast dw s =>
                  match assocLookup s mm with
                  | some ub =>
                      let lim := fastPow2 dw
                      if dw == 0 || ub < lim then some ub else some (lim - 1)
                  | none => none
              | _ => none
        let i1Opt : Option (Nat × Nat) := match cOpt with
          | some c => decodeTcgen05Idesc c false
          | none => match rhs with | .copy s | .intCast _ s => assocLookup s i1 | _ => none
        let i2Opt : Option (Nat × Nat) := match cOpt with
          | some c => decodeTcgen05Idesc c true
          | none => match rhs with | .copy s | .intCast _ s => assocLookup s i2 | _ => none
        let pOpt : Option (Nat × Nat) := match rhs with
          | .sharedBase sid => some (sid, 0)
          | .copy s | .mapSharedRank s _ => assocLookup s pm
          | .ptrOffset base idx =>
              match assocLookup base pm, assocLookup idx cm with
              | some (sid, off0), some delta => some (sid, off0 + delta)
              | some (sid, _), none => some (sid, 0)
              | none, _ => none
          | _ => none
        let cm' := match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm
        let mm' := match mOpt with | some m => assocSet dst m mm | none => assocErase dst mm
        let i1' := match i1Opt with | some s => assocSet dst s i1 | none => assocErase dst i1
        let i2' := match i2Opt with | some s => assocSet dst s i2 | none => assocErase dst i2
        let pm' := match pOpt with | some p => assocSet dst p pm | none => assocErase dst pm
        (cm', mm', i1', i2', pm')
    | _ => (cm, mm, i1, i2, pm)) (cMap, mMap, id1Map, id2Map, pMap)

/-- Pre-summarized static tables computed purely inside Lean 4 from `f : MirFunc`. -/
structure MirStaticSummary where
  /-- Cross-block `(constMap, maxMap, id1Map, id2Map, ptrMap)` seed for unique-def & joined `BlockArg`s. -/
  seed : List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
         List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat)) := ([], [], [], [], [])
  /-- Per-`barId` worst-case `expect_tx` byte count (`0` when any site is non-constant). -/
  barTxBytes : List (Nat × Nat) := []
  /-- Per-`(ptrVar, barId)` resolved `tmaCopyG2S` element span. -/
  tmaSpanByPtrBar : List ((Nat × Nat) × Nat) := []
  /-- Resolved `tcgen05_alloc` column count (`0` when absent). -/
  allocCols : Nat := 0

/-- Compute `MirStaticSummary` from `f : MirFunc` in linear `O(stmts)` RPO passes inside Lean 4. -/
def computeMirStaticSummary (f : MirFunc) : MirStaticSummary :=
  let multiSet := collectMultiOrArgVars f
  let nonEntryArgs := (f.blocks.drop 1).flatMap fun blk => blk.args.map BlockArg.varId
  let allEdges := if nonEntryArgs.isEmpty then [] else collectAllArgEdges f
  let emptyEx : List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
                List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat)) := ([], [], [], [], [])
  let runRpoPass := fun (argSeed : List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
                                   List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat))) =>
    let argKeys := f.blocks.foldl (fun acc blk => blk.args.foldl (fun a ba => a.insert ba.varId) acc) NatSet16.empty
    let multiOnly := f.blocks.foldl (fun (_, ml) blk =>
      blk.stmts.foldl (fun (sn, m2) st =>
        match st with
        | .assign dst _ =>
            if m2.contains dst || argKeys.contains dst then (sn, m2)
            else if sn.contains dst then (sn, m2.insert dst)
            else (sn.insert dst, m2)
        | _ => (sn, m2)) (NatSet16.empty, ml)) (NatSet16.empty, NatSet16.empty)
    let _ := multiSet
    let mLoc := multiOnly.2
    -- Separate persistent `cur` (`argSeed` + unique-def regs, NEVER filtered!) from per-block `loc` (`mLoc` regs, dropped in `O(1)`!):
    let (exitsRev, acc) := f.blocks.foldl (fun (exs, cur) blk =>
      let (loc, nextCur) := blk.stmts.foldl (fun ((cm, mm, i1, i2, pm), (gc, gm, gi1, gi2, gp)) st =>
        match st with
        | .assign dst rhs =>
            let lkC := fun k => (assocLookup k cm).orElse fun _ => assocLookup k gc
            let lkM := fun k => (assocLookup k mm).orElse fun _ => assocLookup k gm
            let lkI1 := fun k => (assocLookup k i1).orElse fun _ => assocLookup k gi1
            let lkI2 := fun k => (assocLookup k i2).orElse fun _ => assocLookup k gi2
            let lkP := fun k => (assocLookup k pm).orElse fun _ => assocLookup k gp
            let cOpt : Option Nat := match rhs with
              | .constInt w v => some (fastWordMod w v)
              | .copy s => lkC s
              | .intCast dw s => (lkC s).map (fastWordMod dw)
              | .binOp op w l r => match lkC l, lkC r with | some cl, some cr => some (evalBinOp op w cl cr) | _, _ => none
              | _ => none
            let mOpt : Option Nat := match cOpt with
              | some c => some c
              | none => match rhs with
                | .copy s => lkM s
                | .intCast dw s => match lkM s with | some ub => let lim := fastPow2 dw; if dw == 0 || ub < lim then some ub else some (lim - 1) | none => none
                | _ => none
            let i1Opt : Option (Nat × Nat) := match cOpt with
              | some c => decodeTcgen05Idesc c false
              | none => match rhs with | .copy s | .intCast _ s => lkI1 s | _ => none
            let i2Opt : Option (Nat × Nat) := match cOpt with
              | some c => decodeTcgen05Idesc c true
              | none => match rhs with | .copy s | .intCast _ s => lkI2 s | _ => none
            let pOpt : Option (Nat × Nat) := match rhs with
              | .sharedBase sid => some (sid, 0)
              | .copy s | .mapSharedRank s _ => lkP s
              | .ptrOffset base idx =>
                  match lkP base, lkC idx with
                  | some (sid, off0), some delta => some (sid, off0 + delta)
                  | some (sid, _), none => some (sid, 0)
                  | none, _ => none
              | _ => none
            if mLoc.contains dst || argKeys.contains dst then
              let cm' := match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm
              let mm' := match mOpt with | some m => assocSet dst m mm | none => assocErase dst mm
              let i1' := match i1Opt with | some s => assocSet dst s i1 | none => assocErase dst i1
              let i2' := match i2Opt with | some s => assocSet dst s i2 | none => assocErase dst i2
              let pm' := match pOpt with | some p => assocSet dst p pm | none => assocErase dst pm
              ((cm', mm', i1', i2', pm'), (gc, gm, gi1, gi2, gp))
            else
              let gc' := match cOpt with | some c => (dst, c) :: gc | none => gc
              let gm' := match mOpt with | some m => (dst, m) :: gm | none => gm
              let gi1' := match i1Opt with | some s => (dst, s) :: gi1 | none => gi1
              let gi2' := match i2Opt with | some s => (dst, s) :: gi2 | none => gi2
              let gp' := match pOpt with | some p => (dst, p) :: gp | none => gp
              ((cm, mm, i1, i2, pm), (gc', gm', gi1', gi2', gp'))
        | _ => ((cm, mm, i1, i2, pm), (gc, gm, gi1, gi2, gp))) (emptyEx, cur)
      let blkExit := (loc.1 ++ nextCur.1, loc.2.1 ++ nextCur.2.1, loc.2.2.1 ++ nextCur.2.2.1,
                      loc.2.2.2.1 ++ nextCur.2.2.2.1, loc.2.2.2.2 ++ nextCur.2.2.2.2)
      (blkExit :: exs, nextCur)) ([], argSeed)
    (exitsRev.reverse, acc)
  let (exits0, sd0) := runRpoPass emptyEx
  let (finalExits, sd) :=
    if nonEntryArgs.isEmpty then (exits0, sd0)
    else
      let mkArgSeed := fun (exits : List (List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
                                          List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat)))) =>
        let argC := nonEntryArgs.filterMap fun aid =>
          let inEdges := allEdges.filter fun e => e.2.2.1 == aid
          match inEdges with
          | [] => none
          | e0 :: rest =>
              match assocLookup e0.2.2.2.2.2 (exits.getD e0.2.2.2.1 emptyEx).1 with
              | none => none
              | some c0 =>
                  if rest.all (fun e => assocLookup e.2.2.2.2.2 (exits.getD e.2.2.2.1 emptyEx).1 == some c0)
                  then some (aid, c0) else none
        let argM := nonEntryArgs.filterMap fun aid =>
          let inEdges := allEdges.filter fun e => e.2.2.1 == aid
          if inEdges.isEmpty then none
          else
            let vals := inEdges.filterMap fun e => assocLookup e.2.2.2.2.2 (exits.getD e.2.2.2.1 emptyEx).2.1
            if vals.length == inEdges.length then some (aid, vals.foldl max 0) else none
        let joinIdesc := fun (useCg2 : Bool) =>
          nonEntryArgs.filterMap fun aid =>
            let inEdges := allEdges.filter fun e => e.2.2.1 == aid
            if inEdges.isEmpty then none
            else
              let vals := inEdges.filterMap fun e =>
                let ex := exits.getD e.2.2.2.1 emptyEx
                assocLookup e.2.2.2.2.2 (if useCg2 then ex.2.2.2.1 else ex.2.2.1)
              match vals with
              | (h0, w0) :: rest =>
                  if vals.length == inEdges.length then
                    some (aid, rest.foldl (fun (ha, wa) (hb, wb) => (max ha hb, max wa wb)) (h0, w0))
                  else none
              | [] => none
        let argP := nonEntryArgs.filterMap fun aid =>
          let inEdges := allEdges.filter fun e => e.2.2.1 == aid
          match inEdges with
          | [] => none
          | e0 :: rest =>
              match assocLookup e0.2.2.2.2.2 (exits.getD e0.2.2.2.1 emptyEx).2.2.2.2 with
              | none => none
              | some (sid0, off0) =>
                  if rest.all (fun e =>
                      match assocLookup e.2.2.2.2.2 (exits.getD e.2.2.2.1 emptyEx).2.2.2.2 with
                      | some (s, _) => s == sid0
                      | none => false)
                  then
                    let sameOff := rest.all (fun e =>
                      assocLookup e.2.2.2.2.2 (exits.getD e.2.2.2.1 emptyEx).2.2.2.2 == some (sid0, off0))
                    some (aid, (sid0, if sameOff then off0 else 0))
                  else none
        (argC, argM, joinIdesc false, joinIdesc true, argP)
      let (exits1, _) := runRpoPass (mkArgSeed exits0)
      runRpoPass (mkArgSeed exits1)
  -- Extract `arriveSites`, `tmaSites`, and `allocCols` directly from `finalExits` (ZERO extra `stepBlockConstMax` passes!):
  let arriveSites : List (Nat × Option Nat) := (f.blocks.zip finalExits).flatMap fun (blk, ex) =>
    blk.stmts.filterMap fun
      | .mbarArriveExpectTx bid _ txVar _ => some (bid, assocLookup txVar ex.2.1)
      | _ => none
  let barIds := arriveSites.foldl (fun acc (bid, _) => if acc.contains bid then acc else bid :: acc) []
  let barTx : List (Nat × Nat) := barIds.map fun bid =>
    let sites := arriveSites.filter fun p => p.1 == bid
    if sites.any (fun p => p.2.isNone) then (bid, 0)
    else (bid, sites.foldl (fun acc (_, vo) => max acc (vo.getD 0)) 0)
  let tmaSites : List (Nat × Nat × Nat × Nat × Bool) := (f.blocks.zip finalExits).flatMap fun (blk, ex) =>
    blk.stmts.filterMap fun
      | .tmaCopyG2S ptr barId _ 0 isCg2 _ =>
          let (sid, cOff) := (assocLookup ptr ex.2.2.2.2).getD (0, 0)
          some (ptr, barId, sid, cOff, isCg2)
      | _ => none
  let tmaSpans : List ((Nat × Nat) × Nat) := tmaSites.map fun (ptr, barId, sid, cOff, isCg2) =>
    let decl := f.sharedDecls.getD sid { size := 1, elemBytes := 1 }
    let eb := max 1 decl.elemBytes
    match assocLookup barId barTx with
    | none => ((ptr, barId), max 1 decl.size)
    | some tx =>
        if tx == 0 then ((ptr, barId), max 1 (decl.size + 1))
        else
          let peerSites := tmaSites.filter fun (_, bid, _, _, _) => bid == barId
          let sameBufOffs := (peerSites.filter fun (_, _, s2, _, _) => s2 == sid).map fun (_, _, _, o2, _) => o2
          let posSteps := sameBufOffs.filter (· > 0)
          let perCtaTx := if isCg2 then tx / 2 else tx
          let perCallTx := match posSteps with
            | h :: t =>
                let minStep := t.foldl min h
                if cOff > 0 || sameBufOffs.any (· > 0) then minStep * eb else perCtaTx
            | [] =>
                let nonSub := peerSites.length
                if isCg2 && 2 ≤ nonSub then perCtaTx / 2 else perCtaTx
          ((ptr, barId), max 1 ((perCallTx + eb - 1) / eb))
  let allocCols : Nat := ((f.blocks.zip finalExits).flatMap fun (blk, ex) =>
    blk.stmts.filterMap fun
      | .tmemAlloc _ colsVar _ true => some colsVar
      | .tmemAlloc _ colsVar _ false => assocLookup colsVar ex.1
      | _ => none).head?.getD 0
  { seed := sd, barTxBytes := barTx, tmaSpanByPtrBar := tmaSpans, allocCols := allocCols }

/-- Resolve `tmaCopyG2S` element span from `MirStaticSummary`. -/
def MirStaticSummary.resolveTmaSpan (sum : MirStaticSummary) (ptr barId spanHint : Nat) : Nat :=
  if 0 < spanHint then spanHint
  else
    match sum.tmaSpanByPtrBar.find? (fun p => p.1 == (ptr, barId)) with
    | some (_, sp) => sp
    | none => 1

/-- Resolve `loadTmemBase` column count from `MirStaticSummary`. -/
def MirStaticSummary.resolveTmemCols (sum : MirStaticSummary) (colsHint : Nat) : Nat :=
  if 0 < colsHint then colsHint else sum.allocCols

/-- Resolve `tcgen05Mma` `(heightLanes, widthCols)` from `MirStaticSummary`. -/
def MirStaticSummary.resolveIdescShape (sum : MirStaticSummary) (idescVar : Nat) (isCg2 : Bool) : Nat × Nat :=
  let tbl := if isCg2 then sum.seed.2.2.2.1 else sum.seed.2.2.1
  (assocLookup idescVar tbl).getD (129, 513)

/-- Resolve `tmemDealloc` column count from `MirStaticSummary`. -/
def MirStaticSummary.resolveDeallocCols (sum : MirStaticSummary) (colsVar : Nat) : Nat :=
  (assocLookup colsVar sum.seed.1).getD 513

/-- True when `syncWarp maskVarOpt` specifies the full 32-lane mask (`0xffff_ffff`). -/
def MirStaticSummary.resolveSyncWarpFull (sum : MirStaticSummary) (maskVarOpt : Option Nat) : Bool :=
  match maskVarOpt with
  | none => true
  | some mv =>
      match assocLookup mv sum.seed.1 with
      | some c => (c % 4294967296) == 4294967295
      | none => false

/-- True when `f` signals `Barrier` group `barId` via release `mbarrier_arrive` or positive `mbarrier_arrive_expect_tx`. -/
def MirFunc.hasValidBarSignal (f : MirFunc) (barId : Nat) : Bool :=
  let sum := computeMirStaticSummary f
  (f.blocks.any fun blk =>
    blk.stmts.any fun
      | .mbarArrive b _ rel _ => b == barId && rel
      | _ => false) ||
  match assocLookup barId sum.barTxBytes with
  | some tx => decide (0 < tx)
  | none => false

/-- Resolve `tmaCopyG2S` element span from `spanHint` (when `> 0`) or `computeMirStaticSummary f`. -/
def MirFunc.resolveTmaSpan (f : MirFunc) (ptr barId spanHint : Nat) : Nat :=
  (computeMirStaticSummary f).resolveTmaSpan ptr barId spanHint

/-- Resolve `loadTmemBase` column count from `colsHint` (when `> 0`) or `computeMirStaticSummary f`. -/
def MirFunc.resolveTmemCols (f : MirFunc) (colsHint : Nat) : Nat :=
  (computeMirStaticSummary f).resolveTmemCols colsHint

/-- Resolve `tcgen05Mma` `(heightLanes, widthCols)` for Tier-1 `idescVar` (failing closed to `(129, 513)`). -/
def MirFunc.resolveIdescShape (f : MirFunc) (idescVar : Nat) (isCg2 : Bool) : Nat × Nat :=
  (computeMirStaticSummary f).resolveIdescShape idescVar isCg2

/-- Resolve `tmemDealloc` column count for Tier-1 `colsVar` (failing closed to `513`). -/
def MirFunc.resolveDeallocCols (f : MirFunc) (colsVar : Nat) : Nat :=
  (computeMirStaticSummary f).resolveDeallocCols colsVar

/-- True when `syncWarp maskVarOpt` specifies the full 32-lane mask (`0xffff_ffff`). -/
def MirFunc.resolveSyncWarpFull (f : MirFunc) (maskVarOpt : Option Nat) : Bool :=
  (computeMirStaticSummary f).resolveSyncWarpFull maskVarOpt

/-- Scan `stmts` within the current basic block for a release `Stmt.mbarArrive`, continuing across up
    to `hopFuel` unconditional zero-arg `.goto` blocks (`SharedArray::index` hops) if not reassigned. -/
def findBlockArriveLocal : List Stmt → Option (Nat × Nat) × Bool × List Nat
  | [] => (none, false, [])
  | .mbarArrive b s true _ :: _ => (some (b, s), false, [])
  | .syncThreads :: _ | .clusterSync :: _ => (none, true, [])
  | .assign dst _ :: rest =>
      let (res, stopped, defs) := findBlockArriveLocal rest
      match res with
      | some (b, s) => if dst == s then (none, stopped, dst :: defs) else (some (b, s), stopped, dst :: defs)
      | none => (none, stopped, dst :: defs)
  | _ :: rest => findBlockArriveLocal rest

/-- Multi-hop `.goto` extension of `findBlockArriveLocal` bounded by `hopFuel` block transitions. -/
def findTrailArrive (f : MirFunc) : Nat → Terminator → List Stmt → Option (Nat × Nat)
  | hopFuel, term, stmts =>
      let (localRes, stopped, localDefs) := findBlockArriveLocal stmts
      match localRes with
      | some bs => some bs
      | none =>
          if stopped then none
          else
            match hopFuel, term with
            | fuel + 1, .goto dst [] =>
                let dstBlk := f.blockAt dst
                if dst < f.blocks.length && dstBlk.args.isEmpty then
                  match findTrailArrive f fuel dstBlk.term dstBlk.stmts with
                  | some (b, s) => if localDefs.contains s then none else some (b, s)
                  | none => none
                else none
            | _, _ => none

/-- Execute a list of statements sequentially from `(regs, phases)`, accumulating `MemEvent`s and `TmemEvent`s. -/
def execStmts (f : MirFunc) (env : InputEnv) (t : ThreadCtx)
    (regs : RegFile) (phases : Nat × Nat) (term : Terminator) :
    List Stmt → RegFile × (Nat × Nat) × List MemEvent × List TmemEvent
  | [] => (regs, phases, [], [])
  | stmt :: rest =>
      match stmt with
      | .assign dst (.load ptr) =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2 }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst .unk) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst (.loadTmemBase ptr colsHint) =>
          let cols := f.resolveTmemCols colsHint
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2 }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst (.tmemPtr cols 0)) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst (.atomicOp isW scope ptr id w) =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := isW, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, atomicScope := some scope }]
            | _ => []
          let v := if 1 < w then .int (wordMod w (env.opaqueUint t id)) else .unk
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst v) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst rhs =>
          let v := evalRhs f env t regs rhs
          execStmts f env t (regs.set dst v) phases term rest
      | .store ptr _val =>
          let sbar := match findTrailArrive f 8 term rest with
            | some (b, sv) => match regs sv with | .int sVal => some (b, sVal) | _ => none
            | none => none
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := true, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, syncBar := if sp == .shared then sbar else none }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .atomicStore scope ptr _val =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := true, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, atomicScope := some scope }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .barrierSlotCheck ptr | .tmaCopyS2G ptr =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2 }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .assertCond _ _ | .clusterRankCheck _ | .mbarArrive _ _ _ _ | .mbarArriveExpectTx _ _ _ _ | .cfgNote _ =>
          execStmts f env t regs phases term rest
      | .syncThreads | .clusterSync =>
          execStmts f env t regs (phases.1 + 1, phases.2) term rest
      | .syncWarp maskVarOpt =>
          let nextPhases := if f.resolveSyncWarpFull maskVarOpt then (phases.1, phases.2 + 1) else phases
          execStmts f env t regs nextPhases term rest
      | .tmaCopyG2S ptr barId slotVar spanHint _ _ =>
          let span := max 1 (f.resolveTmaSpan ptr barId spanHint)
          let ev := match regs ptr, regs slotVar with
            | .ptr sp bid off, .int sVal =>
                (List.range span).map fun k =>
                  { isWrite := true, space := sp, bufId := bid, index := off + k,
                    phase := phases.1, warpPhase := phases.2, syncBar := some (barId, sVal) }
            | _, _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .clcTryCancel ptr barId slotVar _ =>
          let ev := match regs ptr, regs slotVar with
            | .ptr sp bid off, .int sVal =>
                let eb := max 1 (f.sharedDecls.getD bid { size := 0, elemBytes := 8 }).elemBytes
                let span := max 1 ((16 + eb - 1) / eb)
                (List.range span).map fun k =>
                  { isWrite := true, space := sp, bufId := bid, index := off + k,
                    phase := phases.1, warpPhase := phases.2, syncBar := some (barId, sVal) }
            | _, _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemAlloc ptr _cols _ _ =>
          let ev :=
            if t.tx % 32 == 0 then
              match regs ptr with
              | .ptr sp bid off =>
                  [{ isWrite := true, space := sp, bufId := bid, index := off,
                     phase := phases.1, warpPhase := phases.2 }]
              | _ => []
            else []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemDealloc addrVar colsVar _ =>
          let cols := f.resolveDeallocCols colsVar
          let tev := match regs addrVar with
            | .tmemPtr aCols rel =>
                [{ allocCols := aCols, relAddr := rel, heightLanes := 128,
                   widthCols := cols, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)
      | .tcgen05Mma tmemVar idescVar descVars isCg2 =>
          let (hl, wc) := f.resolveIdescShape idescVar isCg2
          let descEvs := descVars.zipIdx.flatMap fun (dv, rank) =>
            let span := max 1 (if rank == 0 then hl * 32 else (if isCg2 then wc / 2 else wc) * 32)
            match regs dv with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', descEvs ++ evs, tev ++ tevs)
      | .tcgen05Cp tmemVar descVar hl wc _ =>
          let span := max 1 (hl * wc * 4)
          let descEv := match regs descVar with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', descEv ++ evs, tev ++ tevs)
      | .tcgen05Ld _ tmemVar hl wc =>
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := true }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)
      | .smemDescRead descVar tileBytes =>
          let span := max 1 tileBytes
          let ev := match regs descVar with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemAccess tmemVar hl wc wr =>
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := wr }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)

/-- Initial register file at kernel entry (`block 0`). -/
def initialRegs (f : MirFunc) (env : InputEnv) : RegFile :=
  let b0 := f.blockAt 0
  ((List.range b0.args.length).zip b0.args).foldl (fun acc (idx, ba) =>
    match f.params[idx]? with
    | some (.scalar _) => acc.set ba.varId (.int (env.scalar idx))
    | _ => acc.set ba.varId .unk) (fun _ => .unk)

/-- Inductive small-step reachability of `(blockIdx, entryRegs, entryPhases)` for thread `t`
    executing `f` on `env` across arbitrary branches and loop iterations. -/
inductive Reachable (f : MirFunc) (env : InputEnv) (t : ThreadCtx) :
    Nat → RegFile → (Nat × Nat) → Prop where
  /-- Kernel starts at `block 0` in phases `(0, 0)` with `initialRegs f env`. -/
  | entry (hpos : 0 < f.blocks.length) :
      Reachable f env t 0 (initialRegs f env) (0, 0)
  /-- Unconditional `mir.goto target args` transition. -/
  | stepGoto {b target : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {args : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .goto target args)
      (hdst : target < f.blocks.length) :
      Reachable f env t target (bindBlockArgs outRegs outRegs (f.blockAt target).args args) outPhases
  /-- Conditional `mir.cond_br` taking `thenBlk` unless `outRegs cond = .bool false`.
      A `.unk` condition, such as a comparison on a loaded value, may take either arm. -/
  | stepCondTrue {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond ≠ .bool false)
      (hdst : tBlk < f.blocks.length) :
      Reachable f env t tBlk (bindBlockArgs outRegs outRegs (f.blockAt tBlk).args tArgs) outPhases
  /-- Conditional `mir.cond_br` taking `elseBlk` unless `outRegs cond = .bool true`.
      A `.unk` condition may take either arm. -/
  | stepCondFalse {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond ≠ .bool true)
      (hdst : fBlk < f.blocks.length) :
      Reachable f env t fBlk (bindBlockArgs outRegs outRegs (f.blockAt fBlk).args fArgs) outPhases

/-- Shorthand: `MemEvent` `ev` is emitted during some reachable execution step of `(f, env, t)`. -/
def EmitsEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (ev : MemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    Reachable f env t b regs phases ∧
    ev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.1

/-- Shorthand: `TmemEvent` `tev` is emitted during some reachable execution step of `(f, env, t)`. -/
def EmitsTmemEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (tev : TmemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    Reachable f env t b regs phases ∧
    tev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.2

/-- True when every `Stmt.assertCond _ cond` in `stmts` evaluates `cond` to `.bool true`
    (meaning no retained runtime `mir.assert` check traps while executing `stmts`). -/
def stmtsNoTrap (f : MirFunc) (env : InputEnv) (t : ThreadCtx)
    (regs : RegFile) (phases : Nat × Nat) (term : Terminator) : List Stmt → Bool
  | [] => true
  | stmt :: rest =>
      match stmt with
      | .assertCond _ cond =>
          (regs cond == .bool true) && stmtsNoTrap f env t regs phases term rest
      | .assign dst (.load _) =>
          stmtsNoTrap f env t (regs.set dst .unk) phases term rest
      | .assign dst (.loadTmemBase _ colsHint) =>
          stmtsNoTrap f env t (regs.set dst (.tmemPtr (f.resolveTmemCols colsHint) 0)) phases term rest
      | .assign dst rhs =>
          stmtsNoTrap f env t (regs.set dst (evalRhs f env t regs rhs)) phases term rest
      | .syncThreads | .clusterSync =>
          stmtsNoTrap f env t regs (phases.1 + 1, phases.2) term rest
      | .syncWarp maskVarOpt =>
          let nextPhases := if f.resolveSyncWarpFull maskVarOpt then (phases.1, phases.2 + 1) else phases
          stmtsNoTrap f env t regs nextPhases term rest
      | _ =>
          stmtsNoTrap f env t regs phases term rest

/-- Inductive small-step reachability of `(blockIdx, entryRegs, entryPhases)` where every
    `Stmt.assertCond` executed along predecessor blocks evaluated to `.bool true`. -/
inductive ReachableTrapFree (f : MirFunc) (env : InputEnv) (t : ThreadCtx) :
    Nat → RegFile → (Nat × Nat) → Prop where
  /-- Kernel starts at `block 0` in phases `(0, 0)` with `initialRegs f env`. -/
  | entry (hpos : 0 < f.blocks.length) :
      ReachableTrapFree f env t 0 (initialRegs f env) (0, 0)
  /-- Trap-free unconditional `mir.goto target args` transition. -/
  | stepGoto {b target : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {args : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .goto target args)
      (hdst : target < f.blocks.length) :
      ReachableTrapFree f env t target (bindBlockArgs outRegs outRegs (f.blockAt target).args args) outPhases
  /-- Trap-free conditional `mir.cond_br` taking `thenBlk` when `outRegs cond = .bool true`. -/
  | stepCondTrue {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond = .bool true)
      (hdst : tBlk < f.blocks.length) :
      ReachableTrapFree f env t tBlk (bindBlockArgs outRegs outRegs (f.blockAt tBlk).args tArgs) outPhases
  /-- Trap-free conditional `mir.cond_br` taking `elseBlk` when `outRegs cond = .bool false`. -/
  | stepCondFalse {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond = .bool false)
      (hdst : fBlk < f.blocks.length) :
      ReachableTrapFree f env t fBlk (bindBlockArgs outRegs outRegs (f.blockAt fBlk).args fArgs) outPhases

/-- Trap-free reachability implies general `Reachable`. -/
theorem ReachableTrapFree.toReachable {f : MirFunc} {env : InputEnv} {t : ThreadCtx}
    {b : Nat} {phases : Nat × Nat} {regs : RegFile} (h : ReachableTrapFree f env t b regs phases) :
    Reachable f env t b regs phases := by
  induction h with
  | entry hpos => exact Reachable.entry hpos                 -- Base entry block `0`
  | stepGoto _ _ hex hterm hdst ih => exact Reachable.stepGoto ih hex hterm hdst
  | stepCondTrue _ _ hex hterm hc hdst ih =>
      exact Reachable.stepCondTrue ih hex hterm (by rw [hc]; simp) hdst
  | stepCondFalse _ _ hex hterm hc hdst ih =>
      exact Reachable.stepCondFalse ih hex hterm (by rw [hc]; simp) hdst

/-- `MemEvent` `ev` is emitted on a trap-free execution path (every `Stmt.assertCond`
    along predecessor blocks and inside the emitting block evaluates to `.bool true`). -/
def EmitsTrapFreeEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (ev : MemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    ReachableTrapFree f env t b regs phases ∧
    stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true ∧
    ev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.1

/-- Every `EmitsTrapFreeEvent` is also a reachable `EmitsEvent`. -/
theorem EmitsTrapFreeEvent.toEmitsEvent {f : MirFunc} {env : InputEnv} {t : ThreadCtx} {ev : MemEvent} :
    EmitsTrapFreeEvent f env t ev → EmitsEvent f env t ev
  | ⟨b, phases, regs, hr, _, hmem⟩ => ⟨b, phases, regs, hr.toReachable, hmem⟩

/-- True when `n ≥ 32` is a power of two (`n &&& (n - 1) == 0`). -/
def isPow2AtLeast32 (n : Nat) : Bool :=
  decide (32 ≤ n) && (n &&& (n - 1) == 0)

/-- True when `rhs` produces a CTA-uniform (`allowWarpDiv = false`) or warp-uniform
    (`allowWarpDiv = true` on `f.blockDimY == 1`, allowing `tidX / 2^k` for `k ≥ 5`) value. -/
def Rhs.isUniWith (allowWarpDiv : Bool) (f : MirFunc)
    (isPureTx : Nat → Bool) (constLookup : Nat → Option Nat)
    (isUni isRfPtr : Nat → Bool) : Rhs → Bool
  | .copy src | .notBool src | .intCast _ src | .cvtaShared src | .ctaUint1 _ _ src | .ctaUnary src => isUni src
  | .mapSharedRank ptr r => isUni ptr && isUni r
  | .constInt _ _ | .constBool _ | .paramScalar _ | .slicePtr _ | .sliceLen _ | .sharedBase _ | .ctaConst => true
  | .sreg r =>
      match r with
      | .ctaidX | .ctaidY | .ntidX | .ntidY | .nctaidX | .nctaidY | .nctaidZ | .clusterCtaidX => true
      | .tidX | .tidY | .laneId => false
  | .binOp op _ l r =>
      (isUni l && isUni r) ||
      (allowWarpDiv && f.blockDimY == 1 && isPureTx l &&
        match op, constLookup r with
        | .div, some c => isPow2AtLeast32 c
        | .shr, some sh => decide (5 ≤ sh && sh ≤ 31)
        | _, _ => false)
  | .checkedOvf _ _ l r | .cmpOp _ l r | .ptrOffset l r | .ctaBin l r => isUni l && isUni r
  | .load ptr => isRfPtr ptr && isUni ptr
  | .index1D | .coord2DU32 | .mbarTryWait _ _ _ _ | .loadTmemBase _ _ | .atomicOp _ _ _ _ _ | .opaqueUint _ _ | .opaqueVal => false

/-- Backward-compatible CTA-uniformity predicate (`allowWarpDiv = false`). -/
def Rhs.isCtaUni (f : MirFunc) (isUni isRfPtr : Nat → Bool) (rhs : Rhs) : Bool :=
  rhs.isUniWith false f (fun _ => false) (fun _ => none) isUni isRfPtr

/-- True when `rhs` produces a pointer into a race-free `SharedArray` (`sid ∈ f.raceFreeShared`). -/
def Rhs.isRfSmemPtr (f : MirFunc) (isRfPtr : Nat → Bool) : Rhs → Bool
  | .sharedBase sid => f.raceFreeShared.contains sid
  | .copy src | .ptrOffset src _ => isRfPtr src
  | _ => false

/-- Step `(ok, curUni, curRf)` sequentially across `stmts` under `allowWarpDiv` (`false` = CTA-uniform,
    `true` = warp-uniform on 1D blocks), tracking local constants and pure-`tidX` copies in lockstep. -/
def checkExecUniStmtsWith (allowWarpDiv : Bool) (f : MirFunc) (globalUni globalRf : List Nat)
    (initPureTx : List Nat) (initConsts : List (Nat × Nat)) :
    List Nat → List Nat → List Stmt → Bool × List Nat × List Nat :=
  let rec go (curTx : List Nat) (cMap : List (Nat × Nat)) (curUni curRf : List Nat) :
      List Stmt → Bool × List Nat × List Nat
    | [] => (true, curUni, curRf)
    | stmt :: rest =>
        match stmt with
        | .assign dst rhs =>
            let uOk := rhs.isUniWith allowWarpDiv f curTx.contains (assocLookup · cMap) curUni.contains curRf.contains
            let rOk := rhs.isRfSmemPtr f curRf.contains
            if (globalUni.contains dst && !uOk) || (globalRf.contains dst && !rOk) then
              (false, [], [])
            else
              let txOk := match rhs with
                | .sreg .tidX => true
                | .copy s => curTx.contains s
                | .intCast dw s => decide (16 ≤ dw) && curTx.contains s
                | _ => false
              let cOpt := match rhs with
                | .constInt w v => some (fastWordMod w v)
                | .copy s => assocLookup s cMap
                | .intCast dw s => (assocLookup s cMap).map (fastWordMod dw)
                | _ => none
              let nextTx := if txOk then (if curTx.contains dst then curTx else dst :: curTx) else (if curTx.contains dst then curTx.filter (· != dst) else curTx)
              let nextC := match cOpt with | some c => assocSet dst c cMap | none => assocErase dst cMap
              let nextUni := if uOk then (if curUni.contains dst then curUni else dst :: curUni) else (if curUni.contains dst then curUni.filter (· != dst) else curUni)
              let nextRf := if rOk then (if curRf.contains dst then curRf else dst :: curRf) else (if curRf.contains dst then curRf.filter (· != dst) else curRf)
              go nextTx nextC nextUni nextRf rest
        | _ => go curTx cMap curUni curRf rest
  go initPureTx initConsts

/-- Collect single-definition cross-block pure-`tidX` variables and integer constants in `f`
    in a single linear `O(stmts)` RPO pass (`zero` `O(V^2)` scans). -/
def collectWarpUniSeeds (f : MirFunc) : List Nat × List (Nat × Nat) :=
  let multiSet := collectMultiOrArgVars f
  f.blocks.foldl (fun (pTx, cMap) blk =>
    let (locTx, locC) := blk.stmts.foldl (fun (txs, cm) st =>
      match st with
      | .assign dst rhs =>
          let tOk := match rhs with
            | .sreg .tidX => true
            | .copy s => txs.contains s
            | .intCast dw s => decide (16 ≤ dw) && txs.contains s
            | _ => false
          let cOpt := match rhs with
            | .constInt w v => some (fastWordMod w v)
            | .copy s => assocLookup s cm
            | .intCast dw s => (assocLookup s cm).map (fastWordMod dw)
            | _ => none
          let txs' := if tOk then (if txs.contains dst then txs else dst :: txs) else (if txs.contains dst then txs.filter (· != dst) else txs)
          let cm' := match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm
          (txs', cm')
      | _ => (txs, cm)) (pTx, cMap)
    (locTx.filter (fun v => !multiSet.contains v),
     locC.filter (fun (v, _) => !multiSet.contains v))) ([], [])

/-- CTA-uniformity block checker (`allowWarpDiv = false`). -/
def checkExecUniStmts (f : MirFunc) (globalUni globalRf : List Nat)
    (curUni curRf : List Nat) (stmts : List Stmt) : Bool × List Nat × List Nat :=
  checkExecUniStmtsWith false f globalUni globalRf [] [] curUni curRf stmts

end CudaOxide.Mir.Program
