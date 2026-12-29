/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import Lean

/-!
# Control-Flow CFG & Hardware State Types (`CudaOxide.Mir.ControlFlow.Types`)

Core syntax and finite lattice domain types for the Lean-derived kernel
control-flow graph (`IdxExpr`, `GuardExpr`, `BranchCond`, `CfgOp`, `ControlFlowCfg`,
`ProxyState`, `S2GProxyState`, `S2GWaitState`, `MbarState`, and `TmemPhase`).

```text
  PostMem2Reg `MirFunc`                  `CudaOxide.Mir.ControlFlow.Types`
  ----------------------------------     --------------------------------------
  Basic block `^bb`                      `CfgBlock { ops, succs, isReturn }`
  `nvvm.barrier0`                        `CfgOp.syncThreads`
  `nvvm.mbarrier_init_shared`            `CfgOp.mbarInit barId count`
  `nvvm.fence_proxy_async_shared_cta`    `CfgOp.proxyFenceAsyncShared`
  `nvvm.cp_async_bulk_tensor_*_g2s`      `CfgOp.tmaCopyG2S sharedId barId`
  `nvvm.tcgen05_alloc` / `dealloc`       `CfgOp.tmemAlloc` / `CfgOp.tmemDealloc`
  `nvvm.tcgen05_mma*` / `commit`         `CfgOp.tmemAsyncIssue` / `CfgOp.tmemCommit`
  `nvvm.tcgen05_ld_*` / `load_wait`      `CfgOp.tmemLoad` / `CfgOp.tmemLoadWait`
```
-/
namespace CudaOxide.Mir.ControlFlow

/-- Compositional coordinate expression over intra-CTA thread coordinates `(tx, ty)` and step `i`
    used to label thread-selection branch guards (`tid == 0`, `warp_id == 0`, `tid < 64`). -/
inductive IdxExpr where
  /-- Thread X coordinate (`threadIdx.x`). -/
  | tx
  /-- Thread Y coordinate (`threadIdx.y`). -/
  | ty
  /-- CTA cluster X rank (`cluster_ctaidX()`). -/
  | clusterCtaidX
  /-- Loop step index `i`. -/
  | loopVar
  /-- Constant natural-number literal. -/
  | const (n : Nat)
  /-- Sum `a + b`. -/
  | add (a b : IdxExpr)
  /-- Product `a * b`. -/
  | mul (a b : IdxExpr)
  /-- Euclidean quotient `a / d`. -/
  | div (a : IdxExpr) (d : Nat)
  /-- Euclidean remainder `a % d`. -/
  | mod (a : IdxExpr) (d : Nat)
  /-- Bitwise XOR `a ^^^ b` (e.g. `cluster_ctaidX ^ 1` peer rank). -/
  | bitXor (a b : IdxExpr)
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Evaluate an `IdxExpr` on concrete `(tx, ty, i, cr)`. -/
def IdxExpr.eval (e : IdxExpr) (tx ty i : Nat) (cr : Nat := 0) : Nat :=
  match e with
  | .tx => tx
  | .ty => ty
  | .clusterCtaidX => cr
  | .loopVar => i
  | .const n => n
  | .add a b => a.eval tx ty i cr + b.eval tx ty i cr
  | .mul a b => a.eval tx ty i cr * b.eval tx ty i cr
  | .div a d => a.eval tx ty i cr / d
  | .mod a d => a.eval tx ty i cr % d
  | .bitXor a b => a.eval tx ty i cr ^^^ b.eval tx ty i cr

/-- True when `e` references the cluster rank register `.clusterCtaidX`. -/
def IdxExpr.hasClusterRank : IdxExpr → Bool
  | .clusterCtaidX => true
  | .add a b | .mul a b | .bitXor a b => a.hasClusterRank || b.hasClusterRank
  | .div a _ | .mod a _ => a.hasClusterRank
  | _ => false

/-- True when `e` depends only on constants and `.clusterCtaidX` (independent of `tx`, `ty`, `loopVar`). -/
def IdxExpr.isClusterOnly : IdxExpr → Bool
  | .clusterCtaidX | .const _ => true
  | .add a b | .mul a b | .bitXor a b => a.isClusterOnly && b.isClusterOnly
  | .div a _ | .mod a _ => a.isClusterOnly
  | .tx | .ty | .loopVar => false

/-- Compositional thread-coordinate branch predicate over `(tx, ty, i)`. -/
inductive GuardExpr where
  /-- Unguarded (`True`). -/
  | tr
  /-- Strict upper bound `a < b` (e.g. `tid < 64`). -/
  | lt (a b : IdxExpr)
  /-- Lower bound `a ≥ b` (negation of `a < b`). -/
  | ge (a b : IdxExpr)
  /-- Equality guard `a = b` (e.g. `lane == 0` or `warp_id == 0`). -/
  | eq (a b : IdxExpr)
  /-- Inequality guard `a ≠ b` (negation of `a = b`). -/
  | ne (a b : IdxExpr)
  /-- Conjunction of two dominating branch guards (`p ∧ q`). -/
  | and (p q : GuardExpr)
  /-- Hardware warp-leader election (`elect.sync` true branch: 1 elected lane per active warp). -/
  | warpElect
  /-- Negation of `.warpElect` (`!elect.sync`: 31 non-elected lanes; negates back to `.warpElect`). -/
  | notWarpElect
  /-- Warp-convergent runtime branch (`!lane_divergent`, e.g. `if tile_kind == 0` inside `warp_id < 4`).
      Blocks CTA-wide `sync_threads()`, `isSingleLeader`, and unconditional `sharedWriterBlocks`,
      while preserving 32-lane intra-warp convergence for `tcgen05.ld` / `tcgen05.st`. -/
  | warpDiv
  /-- Per-lane data-dependent or unmodeled branch condition (`if data[tid] > 0.0`).
      Poisons both warp-collective and block-uniformity checks until reconvergence. -/
  | unknown
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Logical negation of a `GuardExpr` across a `cond_br` false arm. -/
def GuardExpr.negate (g : GuardExpr) : GuardExpr :=
  match g with
  | .tr => .tr
  | .lt a b => .ge a b
  | .ge a b => .lt a b
  | .eq a b => .ne a b
  | .ne a b => .eq a b
  | .warpElect => .notWarpElect
  | .notWarpElect => .warpElect
  | .and _ _ => .unknown
  | .warpDiv => .warpDiv
  | .unknown => .unknown

/-- Conjoin two `GuardExpr`s, simplifying `.tr` identities. -/
def GuardExpr.conj (p q : GuardExpr) : GuardExpr :=
  match p, q with
  | .tr, _ => q
  | _, .tr => p
  | _, _ => if p == q then p else .and p q

/-- True when `g` contains any runtime data-dependent (`.warpDiv` or `.unknown`) branch guard. -/
def GuardExpr.hasUnknown (g : GuardExpr) : Bool :=
  match g with
  | .warpDiv | .unknown => true
  | .and p q => p.hasUnknown || q.hasUnknown
  | _ => false

/-- True when `g` includes a hardware `elect.sync` leader guard (`.warpElect`). -/
def GuardExpr.hasWarpElect (g : GuardExpr) : Bool :=
  match g with
  | .warpElect => true
  | .and p q => p.hasWarpElect || q.hasWarpElect
  | _ => false

/-- True when `g` filters execution by CTA cluster rank (`.clusterCtaidX`). -/
def GuardExpr.hasClusterRankFilter (g : GuardExpr) : Bool :=
  match g with
  | .lt a b | .ge a b | .eq a b | .ne a b => a.hasClusterRank || b.hasClusterRank
  | .and p q => p.hasClusterRankFilter || q.hasClusterRankFilter
  | _ => false

/-- True when `g` includes an exact `tx = C` thread check. -/
def GuardExpr.hasExactTxEq (g : GuardExpr) : Bool :=
  match g with
  | .eq .tx (.const _) | .eq (.const _) .tx => true
  | .and p q => p.hasExactTxEq || q.hasExactTxEq
  | _ => false

/-- True when `g` includes an exact `ty = C` thread check. -/
def GuardExpr.hasExactTyEq (g : GuardExpr) : Bool :=
  match g with
  | .eq .ty (.const _) | .eq (.const _) .ty => true
  | .and p q => p.hasExactTyEq || q.hasExactTyEq
  | _ => false

/-- True when `g` includes an exact `tx / 32 = W` warp-selection check. -/
def GuardExpr.hasWarpEq (g : GuardExpr) : Bool :=
  match g with
  | .eq (.div .tx 32) (.const _) | .eq (.const _) (.div .tx 32) => true
  | .and p q => p.hasWarpEq || q.hasWarpEq
  | _ => false

/-- True when `g` restricts execution to a specialized warp subset (`warp_id == W`, `< W`, or `>= W`). -/
def GuardExpr.hasWarpFilter (g : GuardExpr) : Bool :=
  match g with
  | .eq (.div .tx 32) (.const _) | .eq (.const _) (.div .tx 32) => true
  | .lt (.div .tx 32) (.const _) | .ge (.div .tx 32) (.const _) => true
  | .and p q => p.hasWarpFilter || q.hasWarpFilter
  | _ => false

/-- True when `g` includes an exact `tx % 32 = L` intra-warp lane check. -/
def GuardExpr.hasLaneEq (g : GuardExpr) : Bool :=
  match g with
  | .eq (.mod .tx 32) (.const _) | .eq (.const _) (.mod .tx 32) => true
  | .and p q => p.hasLaneEq || q.hasLaneEq
  | _ => false

/-- True when `g` narrows execution to at most one thread in a CTA (`(blockDimX, blockDimY)`).
    In multi-warp CTAs (`blockDimX > 32`), bare `lane == 0` or `elect.sync` selects multiple warps'
    leader threads and is NOT accepted without `warp == W`! -/
def GuardExpr.selectsAtMostOneThread (g : GuardExpr) (blockDimX : Nat := 32) (blockDimY : Nat := 1) : Bool :=
  let intraWarpOne := g.hasLaneEq || g.hasWarpElect
  if blockDimY == 1 then
    g.hasExactTxEq || (g.hasWarpEq && intraWarpOne) || (decide (blockDimX ≤ 32) && intraWarpOne)
  else
    g.hasExactTxEq && g.hasExactTyEq

/-- True when `g` narrows execution to at most one single thread in the CTA (`{t | g(t)}` has size `≤ 1`,
    preserved under conjoining any inner runtime branch condition). -/
def GuardExpr.isSingleLeader (g : GuardExpr) (blockDimX blockDimY : Nat) : Bool :=
  g.selectsAtMostOneThread blockDimX blockDimY

/-- True when `g` narrows execution to at most one lane per 32-lane hardware warp
    (`isSingleLeader`, an explicit `tx % 32 == L` lane guard, or `elect.sync` on 32-aligned blocks). -/
def GuardExpr.isWarpLeader (g : GuardExpr) (blockDimX blockDimY : Nat) : Bool :=
  g.isSingleLeader blockDimX blockDimY ||
  ((blockDimY == 1 || blockDimX % 32 == 0) && (g.hasLaneEq || g.hasWarpElect))

/-- True when `g` splits lanes within a 32-lane hardware warp or depends on lane-divergent `.unknown`. -/
def GuardExpr.hasSubwarpDivergence (g : GuardExpr) : Bool :=
  match g with
  | .tr | .warpDiv => false
  | .lt .tx (.const k) | .ge .tx (.const k) => k % 32 != 0
  | .eq (.div .tx 32) (.const _) | .eq (.const _) (.div .tx 32) => false
  | .ne (.div .tx 32) (.const _) | .ne (.const _) (.div .tx 32) => false
  | .lt (.div .tx 32) (.const _) | .ge (.div .tx 32) (.const _) => false
  | .eq .clusterCtaidX (.const _) | .eq (.const _) .clusterCtaidX => false
  | .ne .clusterCtaidX (.const _) | .ne (.const _) .clusterCtaidX => false
  | .and p q => p.hasSubwarpDivergence || q.hasSubwarpDivergence
  | _ => true

/-- True when every active warp under `g` executes with all 32 lanes converged. -/
def GuardExpr.isWarpConvergent (g : GuardExpr) (blockDimX blockDimY : Nat) : Bool :=
  if blockDimY == 1 then
    blockDimX % 32 == 0 && !g.hasSubwarpDivergence
  else
    (blockDimX * blockDimY) % 32 == 0 && (g == .tr || g == .warpDiv)

/-- True when `g` filters lanes within a 32-lane hardware warp or depends on `.unknown`. -/
def GuardExpr.hasSubwarpLaneFilter (g : GuardExpr) : Bool :=
  match g with
  | .tr => false
  | .lt .tx (.const bound) => bound != 32
  | .eq (.div .tx 32) (.const _) | .eq (.const _) (.div .tx 32) => false
  | .ne (.div .tx 32) (.const _) | .ne (.const _) (.div .tx 32) => false
  | .lt (.div .tx 32) (.const _) | .ge (.div .tx 32) (.const _) => false
  | .eq .clusterCtaidX (.const _) | .eq (.const _) .clusterCtaidX => false
  | .and p q => p.hasSubwarpLaneFilter || q.hasSubwarpLaneFilter
  | _ => true

/-- Return `some warpIdx` when `g` selects exactly one full 32-lane hardware warp
    (`(warpIdx + 1) * 32 ≤ blockDimX` in a 1D block `blockDimY = 1`) with zero
    sub-warp lane filtering or `.unknown` branch nesting. -/
def GuardExpr.selectsSingleFullWarp (g : GuardExpr) (blockDimX blockDimY : Nat) : Option Nat :=
  if blockDimY != 1 || g.hasSubwarpLaneFilter then
    none
  else
    match g with
    | .tr => if blockDimX == 32 then some 0 else none
    | .lt .tx (.const 32) => if 32 ≤ blockDimX then some 0 else none
    | .eq (.div .tx 32) (.const w) | .eq (.const w) (.div .tx 32) =>
        if (w + 1) * 32 ≤ blockDimX then some w else none
    | .and p q =>
        match p.selectsSingleFullWarp blockDimX blockDimY,
              q.selectsSingleFullWarp blockDimX blockDimY with
        | some w1, some w2 => if w1 == w2 then some w1 else none
        | some w, none | none, some w => some w
        | none, none => none
    | _ => none

/-- Evaluate a known coordinate `GuardExpr` to a concrete `Bool` on `(tx, ty, i, cr)`,
    evaluating `.warpElect` on canonical warp-leader lane `tx % 32 = 0` and returning `none` on `.unknown`. -/
def GuardExpr.evalBool (g : GuardExpr) (tx ty i : Nat) (cr : Nat := 0) : Option Bool :=
  match g with
  | .tr => some true
  | .warpElect => some (decide (tx % 32 = 0))
  | .notWarpElect => some (decide (tx % 32 ≠ 0))
  | .lt a b => some (decide (a.eval tx ty i cr < b.eval tx ty i cr))
  | .ge a b => some (decide (a.eval tx ty i cr ≥ b.eval tx ty i cr))
  | .eq a b => some (decide (a.eval tx ty i cr = b.eval tx ty i cr))
  | .ne a b => some (decide (a.eval tx ty i cr ≠ b.eval tx ty i cr))
  | .and p q =>
      match p.evalBool tx ty i cr, q.evalBool tx ty i cr with
      | some false, _ | _, some false => some false
      | some true, some true => some true
      | _, _ => none
  | .warpDiv | .unknown => none

/-- Return `some warpIdx` when `g` restricts execution to a single warp `tx / 32 = warpIdx`. -/
def GuardExpr.exactWarpOpt (g : GuardExpr) (blockDimX blockDimY : Nat) : Option Nat :=
  if blockDimY != 1 then
    none
  else
    match g with
    | .tr | .warpElect | .notWarpElect => if blockDimX ≤ 32 then some 0 else none
    | .lt .tx (.const 32) => some 0
    | .eq .tx (.const t) | .eq (.const t) .tx => some (t / 32)
    | .eq (.div .tx 32) (.const w) | .eq (.const w) (.div .tx 32) => some w
    | .and p q =>
        match p.exactWarpOpt blockDimX blockDimY, q.exactWarpOpt blockDimX blockDimY with
        | some w1, some w2 => if w1 == w2 then some w1 else none
        | some w, none | none, some w => some w
        | none, none => none
    | _ => none

/-- Memory-consistency scope and ordering qualifier on an `mbarrier` wait edge. -/
inductive MbarWaitKind where
  /-- `.acquire.cta` (`mbarrier_try_wait_parity`, `mbarrier_try_wait`, `mbarrier_test_wait`). -/
  | ctaAcquire
  /-- `.acquire.cluster` (`mbarrier_try_wait_parity_cluster`). -/
  | clusterAcquire
  /-- `.relaxed.cluster` (`mbarrier_try_wait_parity_cluster_relaxed`, execution-only). -/
  | clusterRelaxed
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Canonical lossless key for a CTA-uniform comparison branch arm, proving two distinct
    `.uniform` splits test the exact same immutable scalar predicate without modular hashing. -/
inductive UniBranchKey where
  /-- No provably immutable comparison key (local/unstable operand or non-comparison branch). -/
  | none
  /-- Exact comparison `(isOrd, lhsIsConst, lhsVal, rhsIsConst, rhsVal, armSense)`:
      - `isOrd = false`: equality (`armSense = false` means `lhs = rhs`, `true` means `lhs ≠ rhs`),
        with operands ordered canonically so `a == b` and `b == a` match;
      - `isOrd = true`: strict order (`armSense = false` means `lhs < rhs`, `true` means `lhs ≥ rhs`,
        with `a > b` normalized to `b < a` and `a ≤ b` normalized to `b ≥ a`). -/
  | cmp (isOrd : Bool) (lhsIsConst : Bool) (lhsVal : Nat) (rhsIsConst : Bool) (rhsVal : Nat) (armSense : Bool)
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Flip the boolean polarity of a `UniBranchKey` (`.none` stays `.none`). -/
def UniBranchKey.negate : UniBranchKey → UniBranchKey
  | .none => .none
  | .cmp isOrd lc lv rc rv sense => .cmp isOrd lc lv rc rv (!sense)

/-- Branch label on an outgoing basic-block terminator edge in `PostMem2Reg` MIR. -/
inductive BranchCond where
  /-- Unconditional `mir.goto`. -/
  | always
  /-- Thread-coordinate predicate (`tid == 0`, `warp_id == 0`, `tid < 64`, `lane == 0`). -/
  | coord (g : GuardExpr)
  /-- `mbarrier_try_wait*` ready edge (`initFree` = initial parity `1`, `isLitParity1` = literal `1`, `slotParityKey` = `(slot, parity)` SSA key). -/
  | mbarReady (barId : Nat) (initFree : Bool := false) (waitKind : MbarWaitKind := .ctaAcquire)
      (isLitParity1 : Bool := false) (slotParityKey : Nat := 0)
  /-- `mbarrier_try_wait*` spin edge (`ready = false`). -/
  | mbarSpin (barId : Nat)
  /-- Exit edge of a positive-trip counted loop (`0 < bound`) whose body starts at `bodyBlk`. -/
  | posLoopExit (bodyBlk : Nat)
  /-- CTA-uniform loop bound or scalar branch (`uniKey` = canonical lossless comparison key, `.none` when unset). -/
  | uniform (uniKey : UniBranchKey := .none)
  /-- Warp-convergent runtime branch (`!lane_divergent`, all 32 lanes of each warp take same arm). -/
  | warpUniform
  /-- Per-thread data-dependent or unmodeled runtime branch (`data[tid] > 0.0`). -/
  | unknown
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Control-flow-sensitive GPU or shared-memory operation inside a basic block,
    transcribed in exact program order from `PostMem2Reg` `dialect-mir`. -/
inductive CfgOp where
  /-- CTA-wide `thread::sync_threads()` (`nvvm.barrier0`). -/
  | syncThreads
  /-- Intra-warp `warp::sync_mask(mask)` (`nvvm.bar_warp_sync`, `fullMask` = `mask == 0xffff_ffff`). -/
  | syncWarp (fullMask : Bool := true)
  /-- Cluster-wide `cluster::cluster_sync()` (`nvvm.cluster_sync`). -/
  | clusterSync
  /-- Cluster barrier arrival `barrier_cluster_arrive*` (`isRelaxed = true` for `.relaxed` execution-only arrive). -/
  | clusterArrive (isRelaxed : Bool := false)
  /-- Cluster barrier wait `barrier_cluster_wait*` (`ordered = true` when preceded by non-relaxed `clusterArrive`). -/
  | clusterWait (ordered : Bool := true)
  /-- Hardware warp-leader election `elect.sync` (`fullMask = true` when `mask == 0xffff_ffff`). -/
  | warpElect (fullMask : Bool := true)
  /-- Named CTA barrier `barrier.cta.sync{.aligned}` (`barId`, `threadCount`, `aligned`). -/
  | namedBarrier (barId threadCount : Nat) (aligned : Bool := false)
  /-- Constant/bounded cluster multicast CTA mask check (`0 < maskMax < 2 ^ clusterDimX`). -/
  | multicastMaskCheck (maskMax : Nat)
  /-- Cluster peer-rank fan-in bound on `mbarrier_arrive_cluster` (`maxFanIn` = max CTAs targeting one peer barrier). -/
  | mbarClusterFanIn (barId maxFanIn : Nat)
  /-- Ampere/Hopper `cp.async` global-to-shared issue into `sharedId`. -/
  | cpAsyncIssue (sharedId : Nat)
  /-- `cp.async.commit_group` sealing prior `cpAsyncIssue` copies into one FIFO group. -/
  | cpAsyncCommitGroup
  /-- `cp.async.wait_group N` / `wait_all` (`0`) draining older `cp.async` groups until `≤ maxPending` remain. -/
  | cpAsyncWaitGroup (maxPending : Nat)
  /-- Generic-proxy shared-memory load on `sharedId`. -/
  | sharedRead (sharedId : Nat)
  /-- Generic-proxy shared-memory store on `sharedId`. -/
  | sharedWrite (sharedId : Nat)
  /-- Cross-CTA Distributed Shared Memory (`map_shared_rank`) access on `sharedId`. -/
  | dsmemAccess (sharedId : Nat)
  /-- `mbarrier_init(&BAR, count)` via generic proxy. -/
  | mbarInit (barId count : Nat)
  /-- `mbarrier_inval(&BAR)` resetting `BAR` back to `.uninit`. -/
  | mbarInval (barId : Nat)
  /-- `fence_proxy_async_shared_cta()` bridging generic writes to the async proxy. -/
  | proxyFenceAsyncShared
  /-- Plain thread arrival `mbarrier_arrive*(&BAR)` (`isCluster` for remote cluster, `isRelaxed` for `.relaxed`). -/
  | mbarArrive (barId : Nat) (isCluster : Bool := false) (isRelaxed : Bool := false)
  /-- Byte-counted arrival `mbarrier_arrive_expect_tx*(&BAR, count, txBytes)` (`isCluster` for `.cluster` scope). -/
  | mbarArriveExpectTx (barId txBytes : Nat) (isCluster : Bool := false)
  /-- Asynchronous TMA copy `cp_async_bulk_tensor_*_g2s(SMEM, BAR, ...)` (`isCg2` = 2-CTA, `isMulticast` = cluster multicast). -/
  | tmaCopyG2S (sharedId barId : Nat) (isCg2 : Bool := false) (isMulticast : Bool := false)
  /-- Asynchronous TMA store `cp_async_bulk_tensor_*_s2g(SMEM, TMAP, ...)` reading `sharedId` to global memory. -/
  | tmaCopyS2G (sharedId : Nat)
  /-- `cp_async_bulk_commit_group()` committing prior async bulk operations as one group. -/
  | tmaBulkCommitGroup
  /-- `cp_async_bulk_wait_group_read(maxPending)` / `cp_async_bulk_wait_group(maxPending)`. -/
  | tmaBulkWaitGroupRead (maxPending : Nat)
  /-- Advance 2-stage `S2G` shared-memory ring parity (`0 <-> 1`) for `sharedId`. -/
  | s2gFlipStage (sharedId : Nat)
  /-- Reset 2-stage `S2G` shared-memory ring parity to `0` (`chunk = 0` loop entry) for `sharedId`. -/
  | s2gResetStage (sharedId : Nat)
  /-- Counted-loop exit parity invariant (`chunk == N` implies `chunk % 2 == exitParity`) for `sharedId`. -/
  | s2gExitParity (sharedId exitParity : Nat)
  /-- Asynchronous Blackwell CLC `clc_try_cancel*` writing `sharedId` on `barId` (`isMulticast` = `.multicast::cluster::all`). -/
  | clcTryCancel (sharedId barId : Nat) (isMulticast : Bool := false)
  /-- Warp-collective `tcgen05_alloc(&TMEM_ADDR[0], cols)` (`isCg2` = 2-CTA mode). -/
  | tmemAlloc (sharedId cols : Nat) (isCg2 : Bool := false)
  /-- Warp-collective `tcgen05_dealloc(tmem_addr, cols)` (`isCg2` = 2-CTA mode). -/
  | tmemDealloc (cols : Nat) (isCg2 : Bool := false)
  /-- Warp-collective `tcgen05_relinquish_alloc_permit*` (`isCg2` = 2-CTA mode). -/
  | tmemRelinquishPermit (isCg2 : Bool := false)
  /-- Single-thread async `tcgen05_mma*` or `tcgen05_cp*` reading `smemIds` into `TMEM`. -/
  | tmemAsyncIssue (smemIds : List Nat) (isCg2 : Bool := false)
  /-- Single-thread `tcgen05_commit*(&BAR)` tracking prior `tmemAsyncIssue` on `barId` (`isMulticast` = `.multicast::cluster`). -/
  | tmemCommit (barId : Nat) (isCg2 : Bool := false) (isMulticast : Bool := false)
  /-- Warp-restricted async `tcgen05_ld_*` writing register token `ldId`. -/
  | tmemLoad (ldId : Nat)
  /-- `tcgen05_load_wait()` retiring all in-flight `tmemLoad` operations in the thread. -/
  | tmemLoadWait
  /-- Consumer read of the register result produced by `tmemLoad ldId`. -/
  | tmemLoadUse (ldId : Nat)
  /-- Warp-convergent async `tcgen05_st_*` writing registers into `TMEM` (`drainsLoads = true` when consuming in-flight `tcgen05_ld` results). -/
  | tmemStore (drainsLoads : Bool := false)
  /-- Warp-convergent `tcgen05_store_wait()` retiring async `tcgen05.st` operations (and transitively `retiredLdIds`). -/
  | tmemStoreWait (retiredLdIds : List Nat := [])
  /-- `tcgen05_fence_before_thread_sync()` ordering `tcgen05` prior to thread synchronization. -/
  | tmemFenceBeforeSync
  /-- `tcgen05_fence_after_thread_sync()` ordering `tcgen05` after thread synchronization. -/
  | tmemFenceAfterSync
  /-- Full-warp (`0xFFFF_FFFF`) synchronous warp collective (`vote.sync`, `redux.sync`, `match.sync`, `bar.warp.sync`). -/
  | warpSyncFull
  /-- Programmatic Dependent Launch wait (`grid::dependency::wait`, PTX `griddepcontrol.wait`). -/
  | gridDepWait
  /-- Programmatic Dependent Launch trigger (`grid::dependency::trigger_dependents`, PTX `griddepcontrol.launch_dependents`). -/
  | gridDepTrigger
  /-- Global-memory read, write, or atomic operation (`MirMemSpace.global`). -/
  | globalMemAccess
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- One basic block in the kernel's transcribed `PostMem2Reg` control-flow graph. -/
structure CfgBlock where
  /-- Ordered GPU and shared-memory operations inside this block. -/
  ops : List CfgOp := []
  /-- Outgoing CFG edges `(branchCondition, targetBlockIndex)`. -/
  succs : List (BranchCond × Nat) := []
  /-- Optional `MirFunc` SSA condition variable ID when this block ends in `mir.cond_br`. -/
  condVarOpt : Option Nat := none
  /-- True when this block terminates in `mir.return`. -/
  isReturn : Bool := false
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Compact kernel control-flow graph transcribed from `PostMem2Reg` `dialect-mir`. -/
structure ControlFlowCfg where
  /-- Static X dimension of the thread block (`reqntid_x`). -/
  blockDimX : Nat
  /-- Static Y dimension of the thread block (`reqntid_y`). -/
  blockDimY : Nat
  /-- Static X dimension of the CTA cluster (`cluster_dim_x`, `1` when non-clustered). -/
  clusterDimX : Nat := 1
  /-- Number of static `SharedArray` allocations in the kernel. -/
  numShared : Nat
  /-- Number of static `Barrier` (`mbarrier`) allocations in the kernel. -/
  numBarriers : Nat
  /-- `SharedArray` IDs partitioned into 2 alternating `S2G` ring stages (`0` and `size / 2`). -/
  s2gTwoStageShared : List Nat := []
  /-- Basic blocks indexed `0 .. blocks.length - 1` (`0` is the entry block). -/
  blocks : List CfgBlock
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Look up basic block `b` in `cfg`, returning an empty block if out of range. -/
def ControlFlowCfg.blockAt (cfg : ControlFlowCfg) (b : Nat) : CfgBlock :=
  cfg.blocks.getD b {}

/-- Computable test for valid Blackwell `tcgen05.alloc` column counts (`32..512` powers of two). -/
def validTmemColsBool (cols : Nat) : Bool :=
  cols == 32 || cols == 64 || cols == 128 || cols == 256 || cols == 512

/-- Generic-to-async PTX proxy coherence state of a shared-memory resource. -/
inductive ProxyState where
  /-- Clean: visible to both `generic` and `async` hardware proxies. -/
  | clean
  /-- Every writing lane executed `fence_proxy_async_shared_cta()`; needs `sync_threads()`. -/
  | fencedNeedSync
  /-- Written by a single leader thread (or synchronized); requires `fence_proxy_async_shared_cta()`. -/
  | needsFence
  /-- Written across multiple threads; requires `sync_threads()` + `fence_proxy_async_shared_cta()` (either order). -/
  | needsSyncAndFence
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq ProxyState where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Join (worst-case dirty state) of two `ProxyState` values. -/
def ProxyState.merge (a b : ProxyState) : ProxyState :=
  match a, b with
  | .clean, x | x, .clean => x
  | a, b => if a == b then a else .needsSyncAndFence

/-- True when abstract proxy state `abs` is at least as conservative (dirty) as `conc`. -/
def ProxyState.subsumes (abs conc : ProxyState) : Bool :=
  match abs, conc with
  | .needsSyncAndFence, _ => true
  | _, .clean => true
  | a, c => a == c

/-- Step `ProxyState` across a CTA-wide barrier (`sync_threads()` / `cluster_sync()`). -/
def ProxyState.stepSync : ProxyState → ProxyState
  | .needsSyncAndFence => .needsFence
  | .fencedNeedSync => .clean
  | other => other

/-- Step `ProxyState` across `fence_proxy_async_shared_cta()` (`warpConv` = warp-convergent guard). -/
def ProxyState.stepFence (warpConv : Bool) : ProxyState → ProxyState
  | .needsFence => .clean
  | .needsSyncAndFence => if warpConv then .fencedNeedSync else .needsSyncAndFence
  | other => other

/-- Intra-warp / CTA generic-to-async proxy state before `cp_async_bulk_tensor_*_s2g`. -/
inductive S2GProxyState where
  /-- Clean: generic writes have been both proxy-fenced and warp/CTA-synchronized. -/
  | clean
  /-- Written by a single leader thread; a single-leader `fence_proxy_async_shared_cta()` suffices. -/
  | leaderNeedFence
  /-- Every writing lane executed `fence_proxy_async_shared_cta()`; needs `sync_mask` / `sync_threads`. -/
  | fencedNeedSync
  /-- Multi-lane writers synchronized; EVERY writing lane must still execute `fence_proxy_async_shared_cta()`. -/
  | syncedNeedFence
  /-- Unfenced, unsynchronized multi-lane generic write. -/
  | dirty
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq S2GProxyState where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Join (worst-case dirty state) of two `S2GProxyState` values. -/
def S2GProxyState.merge (a b : S2GProxyState) : S2GProxyState :=
  match a, b with
  | .clean, x | x, .clean => x
  | .syncedNeedFence, .leaderNeedFence | .leaderNeedFence, .syncedNeedFence => .syncedNeedFence
  | a, b => if a == b then a else .dirty

/-- Subsumption order on `S2GProxyState` (`.dirty` top, `.clean` bottom). -/
def S2GProxyState.subsumes (abs conc : S2GProxyState) : Bool :=
  match abs, conc with
  | .dirty, _ => true
  | _, .clean => true
  | .syncedNeedFence, .leaderNeedFence => true
  | a, c => a == c

/-- Step `S2GProxyState` across a full-warp or CTA barrier. -/
def S2GProxyState.stepSync : S2GProxyState → S2GProxyState
  | .dirty => .syncedNeedFence
  | .fencedNeedSync => .clean
  | o => o

/-- Step `S2GProxyState` across `fence_proxy_async_shared_cta()` (`warpConv` = warp-convergent guard). -/
def S2GProxyState.stepFence (warpConv : Bool) : S2GProxyState → S2GProxyState
  | .leaderNeedFence => .clean
  | .syncedNeedFence => if warpConv then .clean else .syncedNeedFence
  | .dirty => if warpConv then .fencedNeedSync else .dirty
  | o => o

/-- Read-completion state of an async TMA `S2G` transfer from a `SharedArray`. -/
inductive S2GWaitState where
  /-- No un-awaited TMA `S2G` read hazard on this `SharedArray`. -/
  | idle
  /-- Warp/CTA leader called `cp_async_bulk_wait_group_read`; needs `sync_mask` / `sync_threads` before peer writes. -/
  | waitedNeedSync
  /-- TMA `S2G` read is in flight; overwriting this `SharedArray` without `wait_group_read` + sync is a race. -/
  | inFlight
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq S2GWaitState where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Join (worst-case read hazard) of two `S2GWaitState` values. -/
def S2GWaitState.merge (a b : S2GWaitState) : S2GWaitState :=
  match a, b with
  | .inFlight, _ | _, .inFlight => .inFlight
  | .waitedNeedSync, _ | _, .waitedNeedSync => .waitedNeedSync
  | .idle, .idle => .idle

/-- Subsumption order on `S2GWaitState` (`.inFlight` top, `.idle` bottom). -/
def S2GWaitState.subsumes (abs conc : S2GWaitState) : Bool :=
  match abs, conc with
  | .inFlight, _ => true
  | .waitedNeedSync, .waitedNeedSync | .waitedNeedSync, .idle => true
  | .idle, .idle => true
  | _, _ => false

/-- Step `S2GWaitState` across a full-warp or CTA barrier. -/
def S2GWaitState.stepSync : S2GWaitState → S2GWaitState
  | .waitedNeedSync => .idle
  | o => o

/-- Step `S2GWaitState` across `cp_async_bulk_wait_group_read`. -/
def S2GWaitState.stepWait : S2GWaitState → S2GWaitState
  | .inFlight => .waitedNeedSync
  | o => o

/-- Lifecycle state of a 64-bit shared-memory `Barrier` (`mbarrier`). -/
inductive MbarState where
  /-- Uninitialized shared memory (`Barrier::UNINIT`). -/
  | uninit
  /-- Initialized by `mbarrier_init`, awaiting `sync_threads()` before cross-warp use. -/
  | initUnsynced
  /-- Synchronized across the CTA and ready to be armed. -/
  | syncedIdle
  /-- Armed by `mbarrier_arrive` or `tcgen05_commit`. -/
  | armedPlain
  /-- Armed by `mbarrier_arrive_expect_tx`. -/
  | armedTx
  /-- Awaited along an `mbarrier_try_wait*` ready edge. -/
  | completed
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq MbarState where
  rfl := by intro a; cases a <;> rfl
  eq_of_beq := by intro a b; cases a <;> cases b <;> decide

/-- Abstract join of two `MbarState` values across reconverging CFG branches. -/
def MbarState.join (a b : MbarState) : MbarState :=
  if a == b then a
  else
    match a, b with
    | .uninit, _ | _, .uninit => .uninit
    | .initUnsynced, _ | _, .initUnsynced => .initUnsynced
    | _, _ => .syncedIdle

/-- True when abstract `MbarState` `abs` safely over-approximates concrete `conc`. -/
def MbarState.subsumes (abs conc : MbarState) : Bool :=
  if abs == conc then true
  else
    match abs, conc with
    | .uninit, _ => true
    | .initUnsynced, .uninit => false
    | .initUnsynced, _ => true
    | .syncedIdle, .armedPlain | .syncedIdle, .armedTx | .syncedIdle, .completed => true
    | _, _ => false

/-- Allocation phase of CTA-wide Blackwell Tensor Memory (`TMEM`). -/
inductive TmemPhase where
  /-- Not yet allocated. -/
  | uninit
  /-- Dynamically allocated with `(cols, isCg2)`. -/
  | allocated (cols : Nat) (isCg2 : Bool)
  /-- Deallocated with `(cols, isCg2)`. -/
  | freed (cols : Nat) (isCg2 : Bool)
  /-- Incompatible `TMEM` phases joined across divergent CFG paths (rejected on use/return). -/
  | conflict
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

instance : LawfulBEq TmemPhase where
  rfl := by
    intro a; cases a <;> simp [BEq.beq, instBEqTmemPhase.beq]
  eq_of_beq := by
    intro a b h
    cases a <;> cases b <;> simp [BEq.beq, instBEqTmemPhase.beq] at h <;> simp_all

/-- Abstract join of two `TmemPhase` values. -/
def TmemPhase.join (a b : TmemPhase) : TmemPhase :=
  if a == b then a else .conflict

/-- True when abstract `TmemPhase` `abs` subsumes `conc`. -/
def TmemPhase.subsumes (abs conc : TmemPhase) : Bool :=
  abs == .conflict || abs == conc

/-- Insert `x` into an ascending `List Nat` without duplicates so set-valued `CtaState` fields are canonical. -/
def insertSortedNat (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys =>
      if x == y then y :: ys
      else if x < y then x :: y :: ys
      else y :: insertSortedNat x ys

/-- Sorted union of two `List Nat` sets. -/
def unionSortedNat (xs ys : List Nat) : List Nat :=
  xs.foldl (fun acc x => insertSortedNat x acc) ys

/-- Intersection of two `List Nat` sets. -/
def interSortedNat (xs ys : List Nat) : List Nat :=
  xs.filter (· ∈ ys)

/-- Decidable subset check `xs ⊆ ys` (`∀ x ∈ xs, x ∈ ys`). -/
def natSubset (xs ys : List Nat) : Bool :=
  xs.all (· ∈ ys)

/-- Pointwise equal-length list subsumption check. -/
def listSubsumes {α : Type} (sub : α → α → Bool) : List α → List α → Bool
  | [], [] => true
  | x :: xs, y :: ys => sub x y && listSubsumes sub xs ys
  | _, _ => false

end CudaOxide.Mir.ControlFlow
