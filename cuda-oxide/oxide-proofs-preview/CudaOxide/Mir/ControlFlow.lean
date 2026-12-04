/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.ControlFlow.Types

/-!
# Hardware CTA State Machine & Reachability (`CudaOxide.Mir.ControlFlow`)

Defines the small-step CTA hardware state (`CtaState`), CFG reachability,
dominating coordinate guards (`activeGuardAt`), and hardware lifecycle transitions
(`stepOp`, `stepEdge`, `stepBlock`) over the CFG syntax in
`CudaOxide.Mir.ControlFlow.Types`.
-/
namespace CudaOxide.Mir.ControlFlow

/-- Concrete and abstract CTA state tracked across basic blocks and control-flow edges.
    Each basic block in `Proofs/ControlFlow.lean` carries at most ONE joined `CtaState`
    (`O(blocks)` symbolic summarization, zero powerset state explosion). -/
structure CtaState where
  /-- Generic-proxy dirty state for each `SharedArray` (`0 .. numShared - 1`). -/
  sharedProxy : List ProxyState
  /-- In-flight (un-awaited) TMA/CLC `Barrier` IDs writing each `SharedArray` (`0 .. numShared - 1`). -/
  sharedPendingTma : List (List Nat)
  /-- True for each `SharedArray` when no unsynchronized local write precedes a peer `dsmemAccess`. -/
  sharedClusterSynced : List Bool
  /-- Generic-proxy dirty state for each `Barrier` (`0 .. numBarriers - 1`). -/
  barProxy : List ProxyState
  /-- Lifecycle state for each `Barrier` (`0 .. numBarriers - 1`). -/
  barState : List MbarState
  /-- Current `TMEM` allocation phase. -/
  tmemPhase : TmemPhase := .uninit
  /-- True once peer CTAs have synchronized via `cluster_sync()` (`true` for 1-CTA; required before `alloc_cg2`). -/
  clusterLaunched : Bool := true
  /-- True once `tcgen05_alloc_cg2` has been synchronized across the 2-CTA cluster (`true` for 1-CTA). -/
  allocClusterSynced : Bool := true
  /-- True when any incoming path has an uncommitted `tcgen05_mma` / `tcgen05_cp` hazard. -/
  mmaHazard : Bool := false
  /-- True when all incoming paths have issued at least one `tcgen05_mma` / `tcgen05_cp`. -/
  mmaIssued : Bool := false
  /-- `Barrier` IDs guaranteed armed by `tcgen05_commit` on all incoming paths. -/
  tmemCommitBars : List Nat := []
  /-- True once `mbarReady` has fired on a `tmemCommitBars` barrier (awaiting `tcgen05.fence::after_thread_sync`). -/
  tmemCommitReady : Bool := false
  /-- True once `tcgen05.fence::after_thread_sync` has ordered a completed `tmemCommitReady` handoff. -/
  tmemReady : Bool := false
  /-- True when an `mbarReady` edge has not yet been followed by `tcgen05.fence::after_thread_sync`. -/
  unFencedMbarWait : Bool := false
  /-- True when a `tcgen05.ld` has not yet been followed by `tcgen05.fence::before_thread_sync` (or CTA sync). -/
  unFencedTmemLoad : Bool := false
  /-- In-flight `tcgen05_ld` register IDs not yet retired by `tcgen05_load_wait()`. -/
  pendingLoads : List Nat := []
  /-- True once `sync_threads()` or `cluster_sync()` has executed after the latest `TMEM` use. -/
  syncedSinceTmemUse : Bool := false
  /-- True once `cluster_sync()` has executed after the latest `TMEM` use (required by `_cg2` dealloc). -/
  clusterSyncedSinceTmemUse : Bool := false
  /-- True once `tcgen05_relinquish_alloc_permit_cg2` has executed (required by `_cg2` dealloc). -/
  relinquishedPermitCg2 : Bool := false
  /-- Positive-trip counted loop body blocks visited along any incoming CTA path. -/
  visitedPosBodies : List Nat := []
  /-- Generic-to-async `S2G` proxy state for each `SharedArray` (`0 .. numShared - 1`). -/
  s2gProxy : List S2GProxyState := []
  /-- Async TMA `S2G` read-completion state for each `SharedArray` (`0 .. numShared - 1`). -/
  s2gWait : List S2GWaitState := []
  /-- True when a `cp_async_bulk_tensor_*_s2g` has not yet been committed by `cp_async_bulk_commit_group()`. -/
  s2gNeedsCommit : Bool := false
  /-- True when any committed TMA `S2G` group has not yet been drained to `0` (`wait_group_read(0)`). -/
  s2gPendingDrain : Bool := false
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- Initial CTA state at kernel entry (`block 0`). -/
def CtaState.initial (cfg : ControlFlowCfg) : CtaState :=
  { sharedProxy := List.replicate cfg.numShared .clean
  , sharedPendingTma := List.replicate cfg.numShared []
  , sharedClusterSynced := List.replicate cfg.numShared true
  , barProxy := List.replicate cfg.numBarriers .clean
  , barState := List.replicate cfg.numBarriers .uninit
  , clusterLaunched := decide (cfg.clusterDimX ≤ 1)
  , s2gProxy := List.replicate cfg.numShared .clean
  , s2gWait := List.replicate cfg.numShared .idle }

/-- Sound abstract join of two `CtaState`s at a CFG merge block (`1` summary per block). -/
def CtaState.join (a b : CtaState) : CtaState :=
  { sharedProxy := List.zipWith ProxyState.merge a.sharedProxy b.sharedProxy
  , sharedPendingTma := List.zipWith unionSortedNat a.sharedPendingTma b.sharedPendingTma
  , sharedClusterSynced := List.zipWith (· && ·) a.sharedClusterSynced b.sharedClusterSynced
  , barProxy := List.zipWith ProxyState.merge a.barProxy b.barProxy
  , barState := List.zipWith MbarState.join a.barState b.barState
  , tmemPhase := TmemPhase.join a.tmemPhase b.tmemPhase
  , clusterLaunched := a.clusterLaunched && b.clusterLaunched
  , allocClusterSynced := a.allocClusterSynced && b.allocClusterSynced
  , mmaHazard := a.mmaHazard || b.mmaHazard
  , mmaIssued := a.mmaIssued && b.mmaIssued
  , tmemCommitBars := interSortedNat a.tmemCommitBars b.tmemCommitBars
  , tmemCommitReady := a.tmemCommitReady && b.tmemCommitReady
  , tmemReady := a.tmemReady && b.tmemReady
  , unFencedMbarWait := a.unFencedMbarWait || b.unFencedMbarWait
  , unFencedTmemLoad := a.unFencedTmemLoad || b.unFencedTmemLoad
  , pendingLoads := unionSortedNat a.pendingLoads b.pendingLoads
  , syncedSinceTmemUse := a.syncedSinceTmemUse && b.syncedSinceTmemUse
  , clusterSyncedSinceTmemUse := a.clusterSyncedSinceTmemUse && b.clusterSyncedSinceTmemUse
  , relinquishedPermitCg2 := a.relinquishedPermitCg2 && b.relinquishedPermitCg2
  , visitedPosBodies := unionSortedNat a.visitedPosBodies b.visitedPosBodies
  , s2gProxy := List.zipWith S2GProxyState.merge a.s2gProxy b.s2gProxy
  , s2gWait := List.zipWith S2GWaitState.merge a.s2gWait b.s2gWait
  , s2gNeedsCommit := a.s2gNeedsCommit || b.s2gNeedsCommit
  , s2gPendingDrain := a.s2gPendingDrain || b.s2gPendingDrain }

/-- Decidable subsumption `abs.subsumes conc`: `abs` is at least as conservative as `conc`
    on every safety/hazard component, so `abs` passing `stepOp`/`stepEdge`/`validReturnState`
    guarantees `conc` passes too. -/
def CtaState.subsumes (abs conc : CtaState) : Bool :=
  listSubsumes ProxyState.subsumes abs.sharedProxy conc.sharedProxy &&
  listSubsumes (fun a c => natSubset c a) abs.sharedPendingTma conc.sharedPendingTma &&
  listSubsumes (fun a c => !a || c) abs.sharedClusterSynced conc.sharedClusterSynced &&
  listSubsumes ProxyState.subsumes abs.barProxy conc.barProxy &&
  listSubsumes MbarState.subsumes abs.barState conc.barState &&
  TmemPhase.subsumes abs.tmemPhase conc.tmemPhase &&
  (!abs.clusterLaunched || conc.clusterLaunched) &&
  (!abs.allocClusterSynced || conc.allocClusterSynced) &&
  (!conc.mmaHazard || abs.mmaHazard) &&
  (!abs.mmaIssued || conc.mmaIssued) &&
  natSubset abs.tmemCommitBars conc.tmemCommitBars &&
  (!abs.tmemCommitReady || conc.tmemCommitReady) &&
  (!abs.tmemReady || conc.tmemReady) &&
  (!conc.unFencedMbarWait || abs.unFencedMbarWait) &&
  (!conc.unFencedTmemLoad || abs.unFencedTmemLoad) &&
  natSubset conc.pendingLoads abs.pendingLoads &&
  (!abs.syncedSinceTmemUse || conc.syncedSinceTmemUse) &&
  (!abs.clusterSyncedSinceTmemUse || conc.clusterSyncedSinceTmemUse) &&
  (!abs.relinquishedPermitCg2 || conc.relinquishedPermitCg2) &&
  natSubset conc.visitedPosBodies abs.visitedPosBodies &&
  listSubsumes S2GProxyState.subsumes abs.s2gProxy conc.s2gProxy &&
  listSubsumes S2GWaitState.subsumes abs.s2gWait conc.s2gWait &&
  (!conc.s2gNeedsCommit || abs.s2gNeedsCommit) &&
  (!conc.s2gPendingDrain || abs.s2gPendingDrain)

/-- Partition `xs` into chunks of 16 elements for `O(n / 16 + 16)` 2-level indexed lookup in `whnf`. -/
def cfgChunk16 {α : Type} : Nat → List α → List (List α)
  | 0, _ => []
  | _, [] => []
  | fuel + 1, xs => xs.take 16 :: cfgChunk16 fuel (xs.drop 16)

/-- Memoizable 1-argument `16`-way chunked successor table `(chunks, numBlocks)` for `cfg`
    (evaluated once per `cfg` in Lean's WHNF cache with zero `CfgOp` / `BranchCond` AST retention). -/
def cfgSuccTable (cfg : ControlFlowCfg) : Nat × List (List (List Nat)) :=
  let n := cfg.blocks.length
  let raw := cfg.blocks.map fun blk => blk.succs.map Prod.snd
  (n, cfgChunk16 n raw)

/-- Look up outgoing neighbor block IDs of `u` in `chunks` (`≤ 16` list steps). -/
@[inline] def lookupSuccChunk (chunks : List (List (List Nat))) (u : Nat) : List Nat :=
  (chunks.getD (u / 16) []).getD (u % 16) []

/-- Wave-by-wave BFS over `cfgSuccTable cfg` avoiding `avoid`. -/
def bfsWaveChunks (n : Nat) (chunks : List (List (List Nat))) (avoid : List Nat) :
    Nat → List Nat → List Nat → List Nat
  | 0, _, visited => visited
  | _ + 1, [], visited => visited
  | fuel + 1, frontier, visited =>
      let valid := frontier.foldl (fun acc u =>
        if avoid.contains u || visited.contains u || acc.contains u || Nat.ble n u then acc else u :: acc) []
      if valid.isEmpty then
        visited
      else
        let visited' := valid ++ visited
        let nextFrontier := valid.foldl (fun acc u =>
          (lookupSuccChunk chunks u).foldl (fun acc2 v =>
            if avoid.contains v || visited'.contains v || acc2.contains v then acc2 else v :: acc2) acc) []
        bfsWaveChunks n chunks avoid fuel nextFrontier visited'

/-- Wave-by-wave BFS kept on `ControlFlowCfg` for callers passing `revCfg`. -/
def bfsWaveAvoiding (cfg : ControlFlowCfg) (avoid : List Nat)
    (fuel : Nat) (frontier visited : List Nat) : List Nat :=
  let tbl := cfgSuccTable cfg
  bfsWaveChunks tbl.1 tbl.2 avoid fuel frontier visited

/-- Compute all reachable block indices from `src` without stepping on any block in `avoid`. -/
def reachableNodesAvoiding (cfg : ControlFlowCfg) (src : Nat) (avoid : List Nat) : List Nat :=
  let tbl := cfgSuccTable cfg
  if avoid.contains src || Nat.ble tbl.1 src then
    []
  else
    bfsWaveChunks tbl.1 tbl.2 avoid (tbl.1 + 1) [src] []

/-- Early-exit wave BFS returning `true` as soon as `dst` is reached without stepping on `avoid`. -/
def bfsCanReachChunks (n : Nat) (chunks : List (List (List Nat))) (avoid : List Nat) (dst : Nat) :
    Nat → List Nat → List Nat → Bool
  | 0, _, _ => false
  | _ + 1, [], _ => false
  | fuel + 1, frontier, visited =>
      let valid := frontier.foldl (fun acc u =>
        if avoid.contains u || visited.contains u || acc.contains u || Nat.ble n u then acc else u :: acc) []
      if valid.contains dst then
        true
      else if valid.isEmpty then
        false
      else
        let visited' := valid ++ visited
        let nextFrontier := valid.foldl (fun acc u =>
          (lookupSuccChunk chunks u).foldl (fun acc2 v =>
            if avoid.contains v || visited'.contains v || acc2.contains v then acc2 else v :: acc2) acc) []
        if nextFrontier.contains dst then true
        else bfsCanReachChunks n chunks avoid dst fuel nextFrontier visited'

/-- Computable reachability check using a precomputed `tbl = cfgSuccTable cfg`. -/
def canReachAvoidingWith (tbl : Nat × List (List (List Nat))) (src dst : Nat) (avoid : List Nat) : Bool :=
  if avoid.contains src || Nat.ble tbl.1 src || Nat.ble tbl.1 dst then
    false
  else if src == dst then
    true
  else
    bfsCanReachChunks tbl.1 tbl.2 avoid dst (tbl.1 + 1) [src] []

/-- Computable reachability check: can `src` reach `dst` without touching `avoid`? -/
def canReachAvoiding (cfg : ControlFlowCfg) (src dst : Nat) (avoid : List Nat) : Bool :=
  canReachAvoidingWith (cfgSuccTable cfg) src dst avoid

/-- Computable dominance test: every path from entry `0` to `b` visits `dom`. -/
def dominatesBool (cfg : ControlFlowCfg) (dom b : Nat) : Bool :=
  let tbl := cfgSuccTable cfg
  canReachAvoidingWith tbl 0 b [] && !canReachAvoidingWith tbl 0 b [dom]

/-- True when basic block `b` lies on a directed cycle (`b ->+ b`). -/
def isCyclicBlockBool (cfg : ControlFlowCfg) (b : Nat) : Bool :=
  let tbl := cfgSuccTable cfg
  (lookupSuccChunk tbl.2 b).any (fun s => canReachAvoidingWith tbl s b [])

/-- True when every path from `src` to any `isReturn` block passes through `post`. -/
def postDominatesFromBool (cfg : ControlFlowCfg) (src post : Nat) : Bool :=
  let tbl := cfgSuccTable cfg
  let indices := List.range tbl.1
  indices.all fun ret =>
    if (cfg.blockAt ret).isReturn && canReachAvoidingWith tbl src ret [] then
      !canReachAvoidingWith tbl src ret [post]
    else
      true

/-- Extract the branch-guard contribution of `cond` as a `GuardExpr`. -/
def BranchCond.toGuardExpr (c : BranchCond) : GuardExpr :=
  match c with
  | .coord g => g
  | .warpUniform => .warpDiv
  | .unknown => .unknown
  | .always | .mbarReady .. | .mbarSpin _ | .posLoopExit _ | .uniform _ => .tr

/-- Memoizable 1-argument pre-extracted `(tbl, reach0, branchReachSets)` summary for `activeGuardAt`. -/
def cfgGuardSummary (cfg : ControlFlowCfg) :
    (Nat × List (List (List Nat))) × List Nat ×
    List (Nat × GuardExpr × GuardExpr × Bool × List Nat × List Nat × List Nat × List Nat × List Nat) :=
  let tbl := cfgSuccTable cfg
  let n := tbl.1
  let reach0 := if n == 0 then [] else bfsWaveChunks n tbl.2 [] (n + 1) [0] []
  let mkReach := fun (src : Nat) (av : List Nat) =>
    if av.contains src || Nat.ble n src then [] else bfsWaveChunks n tbl.2 av (n + 1) [src] []
  let brInfos := (List.range n).filterMap fun brBlk =>
    if !reach0.contains brBlk then none
    else
      match (cfg.blockAt brBlk).succs with
      | [(c0, d0), (c1, d1)] =>
          let g0e := c0.toGuardExpr
          let g1e := c1.toGuardExpr
          if d0 == d1 || (g0e == .tr && g1e == .tr) then none
          else
            let r0Av := mkReach 0 [brBlk]
            let rD0Av := mkReach d0 [brBlk]
            let rD1Av := mkReach d1 [brBlk]
            let hasUnk := c0 == .unknown || c1 == .unknown
            let rD0All := if hasUnk then mkReach d0 [] else []
            let rD1All := if hasUnk then mkReach d1 [] else []
            some (brBlk, g0e, g1e, hasUnk, r0Av, rD0Av, rD1Av, rD0All, rD1All)
      | _ => none
  (tbl, reach0, brInfos)

/-- Compute `activeGuardAt` for block `b` from a precomputed `sum = cfgGuardSummary cfg` (`O(branches)`). -/
def activeGuardAtWith (sum : (Nat × List (List (List Nat))) × List Nat ×
    List (Nat × GuardExpr × GuardExpr × Bool × List Nat × List Nat × List Nat × List Nat × List Nat))
    (b : Nat) : GuardExpr :=
  let (tbl, reach0, brInfos) := sum
  if !reach0.contains b then .tr
  else
    brInfos.foldl (fun acc (brBlk, g0e, g1e, hasUnk, r0Av, rD0Av, rD1Av, rD0All, rD1All) =>
      if brBlk == b || r0Av.contains b then
        acc
      else
        let bReachesBr := if hasUnk then canReachAvoidingWith tbl b brBlk [] else true
        let g0 :=
          if rD1Av.contains b then .tr
          else if hasUnk && !bReachesBr && rD1All.contains b then .tr
          else g0e
        let g1 :=
          if rD0Av.contains b then .tr
          else if hasUnk && !bReachesBr && rD0All.contains b then .tr
          else g1e
        acc.conj (g0.conj g1)) .tr

/-- Active dominating `GuardExpr` at basic block `b`. -/
def activeGuardAt (cfg : ControlFlowCfg) (b : Nat) : GuardExpr :=
  activeGuardAtWith (cfgGuardSummary cfg) b

/-- True when at least one valid thread `(tx < blockDimX, ty < blockDimY)` satisfies `g`
    (checks lanes `0..31` plus warp leaders `w * 32` to keep WHNF reduction compact). -/
def existsValidThread (cfg : ControlFlowCfg) (g : GuardExpr) : Bool :=
  let warpBases := (List.range ((cfg.blockDimX + 31) / 32)).map (· * 32)
  let txCandidates := (List.range (min cfg.blockDimX 32) ++ warpBases).filter (· < cfg.blockDimX)
  let tyCandidates := List.range (min cfg.blockDimY 32)
  let crCandidates := List.range (max 1 cfg.clusterDimX)
  txCandidates.any fun tx =>
    tyCandidates.any fun ty =>
      crCandidates.any fun cr =>
        g.evalBool tx ty 0 cr == some true

/-- Outgoing CTA edges from block `b`: when `b` splits on a non-empty thread-coordinate
    guard `.coord g` into `(armBlk, joinBlk)` where `armBlk` reconverges at `joinBlk`, the CTA
    always executes `armBlk` on the matching threads before reaching `joinBlk`. -/
def ctaSuccs (cfg : ControlFlowCfg) (b : Nat) : List (BranchCond × Nat) :=
  let succs := (cfg.blockAt b).succs
  match succs with
  | [(.coord g0, d0), (.coord g1, d1)] =>
      if d0 != d1 && existsValidThread cfg g0 && !g0.hasUnknown && !g0.hasClusterRankFilter
          && canReachAvoiding cfg d0 d1 [b] && postDominatesFromBool cfg d0 d1 then
        [(.coord g0, d0)]
      else if d0 != d1 && existsValidThread cfg g1 && !g1.hasUnknown && !g1.hasClusterRankFilter
          && canReachAvoiding cfg d1 d0 [b] && postDominatesFromBool cfg d1 d0 then
        [(.coord g1, d1)]
      else
        succs
  | _ => succs

/-- Outgoing CTA edges from block `b` enabled in post-block state `st`: filters out
    `.posLoopExit bodyBlk` before the positive-trip loop body `bodyBlk` has executed at least once. -/
def enabledCtaSuccs (cfg : ControlFlowCfg) (b : Nat) (st : CtaState) : List (BranchCond × Nat) :=
  (ctaSuccs cfg b).filter fun
    | (.posLoopExit bodyBlk, _) => decide (bodyBlk ∈ st.visitedPosBodies)
    | _ => true

/-- True when `cfg` contains at least one `mbarArriveExpectTx` targeting `barId`. -/
def cfgHasExpectTx (cfg : ControlFlowCfg) (barId : Nat) : Bool :=
  cfg.blocks.any fun blk =>
    blk.ops.any fun
      | .mbarArriveExpectTx b _ _ => b == barId
      | _ => false

/-- True when a distinct basic block `bi ≠ curBlk` containing `.tmemAsyncIssue` can reach `curBlk`. -/
def priorTmemIssueReaches (cfg : ControlFlowCfg) (curBlk : Nat) : Bool :=
  (List.range cfg.blocks.length).any fun bi =>
    bi != curBlk &&
    ((cfg.blockAt bi).ops.any fun | .tmemAsyncIssue _ _ => true | _ => false) &&
    canReachAvoiding cfg bi curBlk []

/-- Strip intra-warp `.unknown` / `.warpDiv` / `.warpElect` conjuncts so `activeWarpsOfGuard` extracts
    the outer 32-lane warp partition even inside per-lane runtime branches (`if lane < bias.len()`). -/
def GuardExpr.stripIntraWarpForWarps : GuardExpr → GuardExpr
  | .unknown | .warpDiv | .warpElect | .notWarpElect => .tr
  | .and p q => (p.stripIntraWarpForWarps).conj (q.stripIntraWarpForWarps)
  | g => g

/-- Active 32-lane warp indices `0 .. numWarps - 1` selected by `g` in a 1D block. -/
def activeWarpsOfGuard (cfg : ControlFlowCfg) (g : GuardExpr) : List Nat :=
  let nWarps := (cfg.blockDimX + 31) / 32
  let gw := g.stripIntraWarpForWarps
  (List.range nWarps).filter fun w =>
    gw.evalBool (w * 32) 0 0 0 == some true

/-- True when a warp-subset `namedBarrier` under `blkGuard` (`threadCount` threads) covers every warp in `cfg`
    that executes `tmemLoad` or `tmemStore`. -/
def namedBarrierCoversTmemUsers (cfg : ControlFlowCfg) (blkGuard : GuardExpr) (threadCount : Nat) : Bool :=
  let partWarps := activeWarpsOfGuard cfg blkGuard
  partWarps.length * 32 == threadCount &&
  (List.range cfg.blocks.length).all fun b =>
    let touchesTmem := (cfg.blockAt b).ops.any fun
      | .tmemLoad _ | .tmemStore _ => true
      | _ => false
    !touchesTmem || (activeWarpsOfGuard cfg (activeGuardAt cfg b)).all (· ∈ partWarps)

/-- Single-step operational semantics for one `CfgOp` inside block `curBlk`.
    Returns `none` immediately if any hardware ordering, proxy, barrier, or warp rule fails. -/
def stepOp (cfg : ControlFlowCfg) (curBlk : Nat) (blkGuard : GuardExpr) (inCycle : Bool)
    (st : CtaState) (op : CfgOp) : Option CtaState :=
  let leaderClean := blkGuard.isSingleLeader cfg.blockDimX cfg.blockDimY
  match op with
  | .syncThreads =>
      let cleanDone := !st.mmaHazard && st.pendingLoads.isEmpty
      some
        { st with
          sharedProxy := st.sharedProxy.map ProxyState.stepSync
          barProxy := st.barProxy.map ProxyState.stepSync
          barState := st.barState.map fun
            | .initUnsynced => .syncedIdle
            | other => other
          unFencedTmemLoad := if cleanDone then false else st.unFencedTmemLoad
          syncedSinceTmemUse := cleanDone
          s2gProxy := st.s2gProxy.map S2GProxyState.stepSync
          s2gWait := st.s2gWait.map S2GWaitState.stepSync }
  | .syncWarp fullMask =>
      if !fullMask || !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else
        some
          { st with
            s2gProxy := st.s2gProxy.map S2GProxyState.stepSync
            s2gWait := st.s2gWait.map S2GWaitState.stepSync }
  | .clusterSync =>
      if cfg.clusterDimX ≤ 1 then
        none
      else
        let cleanDone := !st.mmaHazard && st.pendingLoads.isEmpty
        some
          { st with
            sharedProxy := st.sharedProxy.map ProxyState.stepSync
            sharedClusterSynced := List.replicate st.sharedClusterSynced.length true
            barProxy := st.barProxy.map ProxyState.stepSync
            barState := st.barState.map fun
              | .initUnsynced => .syncedIdle
              | other => other
            clusterLaunched := true
            allocClusterSynced := true
            unFencedTmemLoad := if cleanDone then false else st.unFencedTmemLoad
            syncedSinceTmemUse := cleanDone
            clusterSyncedSinceTmemUse := cleanDone
            s2gProxy := st.s2gProxy.map S2GProxyState.stepSync
            s2gWait := st.s2gWait.map S2GWaitState.stepSync }
  | .clusterArrive _ =>
      if cfg.clusterDimX ≤ 1 || blkGuard != .tr then
        none
      else
        some st
  | .clusterWait ordered =>
      if cfg.clusterDimX ≤ 1 || blkGuard != .tr then
        none
      else if !ordered then
        some st
      else
        let cleanDone := !st.mmaHazard && st.pendingLoads.isEmpty
        some
          { st with
            sharedProxy := st.sharedProxy.map ProxyState.stepSync
            sharedClusterSynced := List.replicate st.sharedClusterSynced.length true
            barProxy := st.barProxy.map ProxyState.stepSync
            barState := st.barState.map fun
              | .initUnsynced => .syncedIdle
              | other => other
            clusterLaunched := true
            allocClusterSynced := true
            unFencedTmemLoad := if cleanDone then false else st.unFencedTmemLoad
            syncedSinceTmemUse := cleanDone
            clusterSyncedSinceTmemUse := cleanDone
            s2gProxy := st.s2gProxy.map S2GProxyState.stepSync
            s2gWait := st.s2gWait.map S2GWaitState.stepSync }
  | .warpElect fullMask =>
      if !fullMask || !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY || blkGuard.hasWarpElect then
        none
      else
        some st
  | .namedBarrier id threadCount aligned =>
      let ctaThreads := cfg.blockDimX * cfg.blockDimY
      if id ≥ 16 || threadCount == 0 || threadCount % 32 != 0 || threadCount > ctaThreads
          || !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else if aligned && (activeWarpsOfGuard cfg blkGuard).length * 32 != threadCount then
        none
      else if threadCount == ctaThreads then
        let cleanDone := !st.mmaHazard && st.pendingLoads.isEmpty
        some
          { st with
            sharedProxy := st.sharedProxy.map ProxyState.stepSync
            barProxy := st.barProxy.map ProxyState.stepSync
            barState := st.barState.map fun
              | .initUnsynced => .syncedIdle
              | other => other
            unFencedTmemLoad := if cleanDone then false else st.unFencedTmemLoad
            syncedSinceTmemUse := cleanDone
            s2gProxy := st.s2gProxy.map S2GProxyState.stepSync
            s2gWait := st.s2gWait.map S2GWaitState.stepSync }
      else if namedBarrierCoversTmemUsers cfg blkGuard threadCount then
        let cleanDone := !st.mmaHazard && st.pendingLoads.isEmpty
        some
          { st with
            unFencedTmemLoad := if cleanDone then false else st.unFencedTmemLoad
            syncedSinceTmemUse := cleanDone }
      else
        some st
  | .multicastMaskCheck maskMax =>
      if cfg.clusterDimX ≤ 1 || maskMax == 0 || maskMax ≥ (1 <<< cfg.clusterDimX) then
        none
      else
        some st
  | .mbarClusterFanIn _ _ =>
      if cfg.clusterDimX ≤ 1 then none else some st
  | .cpAsyncIssue s =>
      if s ≥ st.sharedProxy.length || s ≥ st.sharedPendingTma.length || s ≥ st.s2gWait.length then
        none
      else if !(st.sharedPendingTma.getD s []).isEmpty || st.s2gWait.getD s .inFlight != .idle then
        none
      else
        let merged := ProxyState.merge (st.sharedProxy.getD s .clean) .needsSyncAndFence
        let s2gMerged := S2GProxyState.merge (st.s2gProxy.getD s .clean) .dirty
        some
          { st with
            sharedProxy := st.sharedProxy.set s merged
            sharedClusterSynced := st.sharedClusterSynced.set s false
            s2gProxy := st.s2gProxy.set s s2gMerged }
  | .cpAsyncCommitGroup | .cpAsyncWaitGroup _ | .s2gFlipStage _ | .s2gResetStage _ | .s2gExitParity _ _ =>
      some st
  | .proxyFenceAsyncShared =>
      let warpConv := blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY
      some
        { st with
          sharedProxy := st.sharedProxy.map (ProxyState.stepFence warpConv)
          barProxy := st.barProxy.map (ProxyState.stepFence warpConv)
          s2gProxy := st.s2gProxy.map (S2GProxyState.stepFence warpConv) }
  | .sharedRead s =>
      if s ≥ st.sharedProxy.length || s ≥ st.sharedPendingTma.length then
        none
      else if !(st.sharedPendingTma.getD s []).isEmpty then
        none
      else
        some st
  | .dsmemAccess s =>
      if cfg.clusterDimX ≤ 1 || s ≥ st.sharedClusterSynced.length then
        none
      else if !st.sharedClusterSynced.getD s false then
        none
      else
        some st
  | .sharedWrite s =>
      if s ≥ st.sharedProxy.length || s ≥ st.sharedPendingTma.length || s ≥ st.s2gWait.length then
        none
      else if !(st.sharedPendingTma.getD s []).isEmpty || st.s2gWait.getD s .inFlight != .idle then
        none
      else
        let dirty : ProxyState := if leaderClean then .needsFence else .needsSyncAndFence
        let merged := ProxyState.merge (st.sharedProxy.getD s .clean) dirty
        let s2gDirty : S2GProxyState := if leaderClean then .leaderNeedFence else .dirty
        let s2gMerged := S2GProxyState.merge (st.s2gProxy.getD s .clean) s2gDirty
        some
          { st with
            sharedProxy := st.sharedProxy.set s merged
            sharedClusterSynced := st.sharedClusterSynced.set s false
            s2gProxy := st.s2gProxy.set s s2gMerged }
  | .mbarInit barId count =>
      if barId ≥ st.barState.length || count == 0 then
        none
      else
        let dirty : ProxyState := if leaderClean then .needsFence else .needsSyncAndFence
        let merged := ProxyState.merge (st.barProxy.getD barId .clean) dirty
        some
          { st with
            barProxy := st.barProxy.set barId merged
            barState := st.barState.set barId .initUnsynced }
  | .mbarInval barId =>
      if barId ≥ st.barState.length then
        none
      else
        some { st with barState := st.barState.set barId .uninit }
  | .mbarArrive barId isCluster _ =>
      if (isCluster && cfg.clusterDimX ≤ 1) || st.unFencedTmemLoad then
        none
      else
        match st.barState[barId]? with
        | some .syncedIdle | some .armedPlain | some .armedTx | some .completed =>
            some { st with barState := st.barState.set barId .armedPlain }
        | _ => none
  | .mbarArriveExpectTx barId txBytes isCluster =>
      if txBytes == 0 || (isCluster && cfg.clusterDimX ≤ 1) || st.unFencedTmemLoad then
        none
      else
        match st.barState[barId]? with
        | some .syncedIdle | some .armedPlain | some .armedTx | some .completed =>
            some { st with barState := st.barState.set barId .armedTx }
        | _ => none
  | .tmaCopyG2S sharedId barId isCg2 isMc =>
      let barArmedOk :=
        match st.barState.getD barId .uninit with
        | .armedTx => true
        | .syncedIdle | .armedPlain | .completed => isCg2 && cfgHasExpectTx cfg barId
        | _ => false
      if (isCg2 && cfg.clusterDimX != 2) || (isMc && cfg.clusterDimX ≤ 1)
          || !leaderClean || sharedId ≥ st.sharedProxy.length
          || sharedId ≥ st.sharedPendingTma.length || sharedId ≥ st.s2gWait.length
          || barId ≥ st.barState.length then
        none
      else if st.sharedProxy.getD sharedId .needsFence != .clean
          || st.s2gWait.getD sharedId .inFlight != .idle
          || st.barProxy.getD barId .needsFence != .clean then
        none
      else if !barArmedOk then
        none
      else
        some
          { st with
            sharedPendingTma := st.sharedPendingTma.set sharedId
              (insertSortedNat barId (st.sharedPendingTma.getD sharedId []))
            sharedClusterSynced := st.sharedClusterSynced.set sharedId false }
  | .tmaCopyS2G sharedId =>
      if !blkGuard.isWarpLeader cfg.blockDimX cfg.blockDimY
          || sharedId ≥ st.sharedPendingTma.length
          || sharedId ≥ st.s2gProxy.length || sharedId ≥ st.s2gWait.length then
        none
      else if st.s2gProxy.getD sharedId .dirty != .clean
          || !(st.sharedPendingTma.getD sharedId []).isEmpty then
        none
      else
        some
          { st with
            s2gWait := st.s2gWait.set sharedId .inFlight
            s2gNeedsCommit := true
            s2gPendingDrain := true }
  | .tmaBulkCommitGroup =>
      if !blkGuard.isWarpLeader cfg.blockDimX cfg.blockDimY then
        none
      else
        some { st with s2gNeedsCommit := false }
  | .tmaBulkWaitGroupRead maxPending =>
      if !blkGuard.isWarpLeader cfg.blockDimX cfg.blockDimY || st.s2gNeedsCommit then
        none
      else
        some
          { st with
            s2gWait := st.s2gWait.map S2GWaitState.stepWait
            s2gPendingDrain := if maxPending == 0 then false else st.s2gPendingDrain }
  | .clcTryCancel sharedId barId isMc =>
      if cfg.clusterDimX < 1 || (isMc && cfg.clusterDimX ≤ 1)
          || !leaderClean || sharedId ≥ st.sharedProxy.length
          || sharedId ≥ st.sharedPendingTma.length || barId ≥ st.barState.length then
        none
      else if st.barProxy.getD barId .needsFence != .clean then
        none
      else if st.barState.getD barId .uninit != .armedTx then
        none
      else
        some
          { st with
            sharedPendingTma := st.sharedPendingTma.set sharedId
              (insertSortedNat barId (st.sharedPendingTma.getD sharedId []))
            sharedClusterSynced := st.sharedClusterSynced.set sharedId false }
  | .tmemAlloc sharedId cols isCg2 =>
      if (isCg2 && cfg.clusterDimX != 2)
          || inCycle || sharedId ≥ st.sharedProxy.length || !validTmemColsBool cols then
        none
      else if (blkGuard.selectsSingleFullWarp cfg.blockDimX cfg.blockDimY).isNone then
        none
      else if (isCg2 && !st.clusterLaunched) || st.tmemPhase != .uninit then
        none
      else
        some
          { st with
            tmemPhase := .allocated cols isCg2
            allocClusterSynced := !isCg2
            syncedSinceTmemUse := false
            clusterSyncedSinceTmemUse := false
            relinquishedPermitCg2 := false }
  | .tmemRelinquishPermit isCg2 =>
      if isCg2 && cfg.clusterDimX != 2 then
        none
      else if (blkGuard.selectsSingleFullWarp cfg.blockDimX cfg.blockDimY).isNone then
        none
      else
        match st.tmemPhase with
        | .allocated _ allocCg2 =>
            if allocCg2 != isCg2 then none
            else some { st with relinquishedPermitCg2 := isCg2 }
        | _ => none
  | .tmemAsyncIssue smemIds isCg2 =>
      if (isCg2 && cfg.clusterDimX != 2) || !leaderClean
          || !st.allocClusterSynced || st.unFencedMbarWait then
        none
      else
        match st.tmemPhase with
        | .allocated _ allocCg2 =>
            if allocCg2 != isCg2 then
              none
            else
              let smemOk := smemIds.all fun s =>
                s < st.sharedProxy.length
                && s < st.sharedPendingTma.length
                && st.sharedProxy.getD s .needsFence == .clean
                && (st.sharedPendingTma.getD s []).isEmpty
              if !smemOk then
                none
              else
                some
                  { st with
                    mmaHazard := true
                    mmaIssued := true
                    tmemCommitReady := false
                    tmemReady := false
                    syncedSinceTmemUse := false
                    clusterSyncedSinceTmemUse := false }
        | _ => none
  | .tmemCommit barId isCg2 isMc =>
      let hasPriorMma := st.mmaIssued || priorTmemIssueReaches cfg curBlk
      if (isCg2 && cfg.clusterDimX != 2) || (isMc && cfg.clusterDimX ≤ 1)
          || !leaderClean || !hasPriorMma || barId ≥ st.barState.length then
        none
      else if st.barProxy.getD barId .needsFence != .clean then
        none
      else
        match st.tmemPhase, st.barState.getD barId .uninit with
        | .allocated _ allocCg2, .syncedIdle
        | .allocated _ allocCg2, .armedPlain
        | .allocated _ allocCg2, .armedTx
        | .allocated _ allocCg2, .completed =>
            if allocCg2 != isCg2 then
              none
            else
              let nextCommitBars := insertSortedNat barId st.tmemCommitBars
              some
                { st with
                  barState := st.barState.set barId .armedPlain
                  mmaHazard := false
                  tmemCommitBars := nextCommitBars
                  tmemCommitReady := false
                  tmemReady := false
                  syncedSinceTmemUse := false
                  clusterSyncedSinceTmemUse := false }
        | _, _ => none
  | .tmemLoad ldId =>
      if !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else
        match st.tmemPhase with
        | .allocated _ _ =>
            if !st.allocClusterSynced || !st.tmemReady || st.mmaHazard || st.unFencedMbarWait then
              none
            else
              let nextPending := insertSortedNat ldId st.pendingLoads
              some
                { st with
                  unFencedTmemLoad := true
                  pendingLoads := nextPending
                  syncedSinceTmemUse := false
                  clusterSyncedSinceTmemUse := false }
        | _ => none
  | .tmemLoadWait =>
      match st.tmemPhase with
      | .allocated _ _ => some { st with pendingLoads := [] }
      | _ => none
  | .tmemLoadUse ldId =>
      if ldId ∈ st.pendingLoads then none else some st
  | .tmemStore drainsLoads =>
      if !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else if st.mmaHazard || st.unFencedMbarWait
          || (!drainsLoads && (st.unFencedTmemLoad || !st.pendingLoads.isEmpty)) then
        none
      else
        match st.tmemPhase with
        | .allocated _ _ =>
            if !st.allocClusterSynced then none
            else
              some
                { st with
                  syncedSinceTmemUse := false
                  clusterSyncedSinceTmemUse := false }
        | _ => none
  | .tmemStoreWait retiredLdIds =>
      if !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else
        match st.tmemPhase with
        | .allocated _ _ =>
            let remLoads := st.pendingLoads.filter (· ∉ retiredLdIds)
            let clearedLoads := !retiredLdIds.isEmpty && remLoads.isEmpty
            some
              { st with
                pendingLoads := remLoads
                tmemCommitReady := true
                unFencedTmemLoad := if clearedLoads then false else st.unFencedTmemLoad }
        | _ => none
  | .tmemFenceBeforeSync =>
      if !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY || !st.pendingLoads.isEmpty then
        none
      else
        match st.tmemPhase with
        | .allocated _ _ => some { st with unFencedTmemLoad := false }
        | _ => none
  | .tmemFenceAfterSync =>
      match st.tmemPhase with
      | .allocated _ _ =>
          let nextReady := if st.tmemCommitReady && !st.mmaHazard then true else st.tmemReady
          some { st with tmemReady := nextReady, unFencedMbarWait := false }
      | _ => none
  | .warpSyncFull =>
      if !blkGuard.isWarpConvergent cfg.blockDimX cfg.blockDimY then
        none
      else
        some st
  | .gridDepWait | .gridDepTrigger | .globalMemAccess =>
      some st
  | .tmemDealloc cols isCg2 =>
      if (isCg2 && cfg.clusterDimX != 2)
          || inCycle || (blkGuard.selectsSingleFullWarp cfg.blockDimX cfg.blockDimY).isNone then
        none
      else if st.tmemPhase != .allocated cols isCg2 then
        none
      else if st.mmaHazard || !st.pendingLoads.isEmpty || !st.syncedSinceTmemUse then
        none
      else if isCg2 && (!st.clusterSyncedSinceTmemUse || !st.relinquishedPermitCg2) then
        none
      else
        some { st with tmemPhase := .freed cols isCg2 }

/-- All loop-body block indices referenced by `.posLoopExit` edges in `cfg`. -/
def posLoopExitBodies (cfg : ControlFlowCfg) : List Nat :=
  cfg.blocks.foldl (fun acc blk =>
    blk.succs.foldl (fun acc2 (c, _) =>
      match c with
      | .posLoopExit bodyBlk => if bodyBlk ∈ acc2 then acc2 else bodyBlk :: acc2
      | _ => acc2) acc) []

/-- Execute a block's ops using precomputed `(isPosBody, blkGuard, inCycle)` metadata. -/
def execBlockOpsWith (cfg : ControlFlowCfg) (b : Nat) (isPosBody : Bool)
    (blkGuard : GuardExpr) (inCycle : Bool)
    (st : CtaState) (ops : List CfgOp) : Option CtaState :=
  let st0 :=
    if isPosBody && !(b ∈ st.visitedPosBodies) then
      { st with visitedPosBodies := insertSortedNat b st.visitedPosBodies }
    else st
  let rec go (cur : CtaState) : List CfgOp → Option CtaState
    | [] => some cur
    | op :: rest =>
        match stepOp cfg b blkGuard inCycle cur op with
        | none => none
        | some cur' => go cur' rest
  go st0 ops

/-- Execute all operations in a basic block sequentially from `st`. -/
def execBlockOps (cfg : ControlFlowCfg) (b : Nat) (st : CtaState) (ops : List CfgOp) : Option CtaState :=
  execBlockOpsWith cfg b (decide (b ∈ posLoopExitBodies cfg)) (activeGuardAt cfg b)
    (isCyclicBlockBool cfg b) st ops

/-- Barrier IDs signaled anywhere in `cfg` by non-relaxed `mbarArrive`, `mbarArriveExpectTx`, or `tmemCommit`. -/
def signaledBarrierIds (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.numBarriers).filter fun barId =>
    cfg.blocks.any fun blk =>
      blk.ops.any fun
        | .mbarArrive b _ isRelaxed => b == barId && !isRelaxed
        | .mbarArriveExpectTx b _ _ | .tmemCommit b _ _ => b == barId
        | _ => false

/-- Basic blocks in `cfg` that signal `barId` via non-relaxed `mbarrier_arrive`, `mbarrier_arrive_expect_tx`, or `tmemCommit`. -/
def barSignalBlocks (cfg : ControlFlowCfg) (barId : Nat) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any fun
      | .mbarArrive bid _ isRelaxed => bid == barId && !isRelaxed
      | .mbarArriveExpectTx bid _ _ | .tmemCommit bid _ _ => bid == barId
      | _ => false

/-- Lossless identity of an acyclic `.uniform` branch arm dominating a block. -/
inductive UniGuardKey where
  /-- Exact canonical comparison on globally immutable operands / constants. -/
  | cmp (isOrd : Bool) (lhsIsConst : Bool) (lhsVal : Nat) (rhsIsConst : Bool) (rhsVal : Nat) (armSense : Bool)
  /-- Exact globally immutable boolean condition variable (`condVarOpt = some cv`). -/
  | condVar (varId : Nat) (armSense : Bool)
  /-- Site-local identity for an opaque or multi-assigned `.uniform` split at CFG block `blkIdx`. -/
  | block (blkIdx : Nat) (armSense : Bool)
  deriving Repr, BEq, DecidableEq

/-- Collect acyclic `.uniform` split guards (`UniGuardKey`) that strictly gate block `b`. -/
def uniformGuardsAt (cfg : ControlFlowCfg) (b : Nat) : List UniGuardKey :=
  let reach0 := reachableNodesAvoiding cfg 0 []
  if !reach0.contains b then []
  else
    (List.range cfg.blocks.length).filterMap fun u =>
      if u == b || !reach0.contains u || isCyclicBlockBool cfg u || canReachAvoiding cfg 0 b [u] then
        none
      else
        let blk := cfg.blockAt u
        match blk.succs with
        | [(.uniform uk0, d0), (.uniform uk1, d1)] =>
            if d0 == d1 then none
            else
              let pickArm (uk : UniBranchKey) (arm : Bool) : UniGuardKey :=
                match uk with
                | .cmp isOrd lc lv rc rv sense => .cmp isOrd lc lv rc rv sense
                | .none =>
                    match blk.condVarOpt with
                    | some cv => .condVar cv arm
                    | none => .block u arm
              if !canReachAvoiding cfg d1 b [u] then some (pickArm uk0 false)
              else if !canReachAvoiding cfg d0 b [u] then some (pickArm uk1 true)
              else none
        | _ => none

/-- True when `barId` is signaled either by a distinct warp outside `srcBlk`'s warp guard, or
    along an intra-warp path reachable from entry `0` strictly before `srcBlk`, with matching
    outer `.uniform` branch guards so the producer cannot skip its arrival while `srcBlk` waits. -/
def validWarpWaitSignal (cfg : ControlFlowCfg) (srcBlk barId : Nat) : Bool :=
  let waitGuard := activeGuardAt cfg srcBlk
  if !waitGuard.hasWarpFilter then
    false
  else
    let sigBlks := barSignalBlocks cfg barId
    let waitWarp := waitGuard.exactWarpOpt cfg.blockDimX cfg.blockDimY
    let waitUni := uniformGuardsAt cfg srcBlk
    sigBlks.any fun sBlk =>
      let sigGuard := activeGuardAt cfg sBlk
      let sigWarp := sigGuard.exactWarpOpt cfg.blockDimX cfg.blockDimY
      let sigUni := uniformGuardsAt cfg sBlk
      let uniAgrees := sigUni.all waitUni.contains
      let otherWarp :=
        match waitWarp, sigWarp with
        | some wW, some wS => wW != wS
        | some wW, none =>
            sigGuard.evalBool (wW * 32) 0 0 == some false ||
            existsValidThread cfg (.and sigGuard (waitGuard.negate))
        | none, some wS => waitGuard.evalBool (wS * 32) 0 0 == some false
        | none, none => false
      uniAgrees &&
      (otherWarp ||
        (sBlk != srcBlk && canReachAvoiding cfg 0 sBlk [srcBlk] && canReachAvoiding cfg sBlk srcBlk []))

/-- Barrier IDs signaled across CTAs (remote `mbarrier_arrive_cluster`, `_cg2`/multicast TMA,
    multicast `clc_try_cancel_multicast`, or `_cg2`/multicast `tcgen05_commit`), requiring a
    cluster-scoped wait (`mbarrier_try_wait_parity_cluster*`) per PTX ISA Section 8.7. -/
def clusterSignaledBarrierIds (cfg : ControlFlowCfg) : List Nat :=
  if cfg.clusterDimX ≤ 1 then []
  else
    (List.range cfg.numBarriers).filter fun barId =>
      cfg.blocks.any fun blk =>
        blk.ops.any fun
          | .mbarArrive b true _ => b == barId
          | .mbarArriveExpectTx b _ true => b == barId
          | .tmaCopyG2S _ b isCg2 isMc => b == barId && (isCg2 || isMc)
          | .clcTryCancel _ b isMc => b == barId && isMc
          | .tmemCommit b isCg2 isMc => b == barId && (isCg2 || isMc)
          | _ => false

/-- Barrier IDs signaled by `tcgen05_commit` in `cfg`. -/
def committedTmemBarrierIds (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.numBarriers).filter fun barId =>
    cfg.blocks.any fun blk =>
      blk.ops.any fun
        | .tmemCommit b _ _ => b == barId
        | _ => false

/-- Barriers where a literal-parity-`1` wait at `srcBlk` executes before any `!isLitParity1` wait on `barId`
    can reach `srcBlk` (meaning `barId` is still in hardware phase `0`, so `parity = 1` returns `true` without waiting). -/
def unpairedLitParity1BarsAt (cfg : ControlFlowCfg) (srcBlk : Nat) : List Nat :=
  let lit1Bars := ((cfg.blockAt srcBlk).succs).filterMap fun
    | (.mbarReady bid _ _ true _, _) => some bid
    | _ => none
  if lit1Bars.isEmpty then []
  else
    lit1Bars.filter fun barId =>
      let hasPriorNonLit1 := (List.range cfg.blocks.length).any fun b =>
        b != srcBlk &&
        ((cfg.blockAt b).succs.any fun
          | (.mbarReady bid _ _ isLit1 _, _) => bid == barId && !isLit1
          | _ => false) &&
        canReachAvoiding cfg b srcBlk []
      !hasPriorNonLit1

/-- Apply an outgoing terminator edge label `cond` using precomputed `(clusterBars, commitBars, warpSigBars, unpairedLit1Bars)`. -/
def stepEdgeWith (clusterBars commitBars warpSigBars unpairedLit1Bars : List Nat) (st : CtaState) (cond : BranchCond) :
    Option CtaState :=
  match cond with
  | .mbarReady barId initFree waitKind isLitParity1 _ =>
      let noWait := waitKind == .clusterRelaxed || (isLitParity1 && barId ∈ unpairedLit1Bars)
      if barId ∈ clusterBars && waitKind == .ctaAcquire then
        none
      else if noWait && st.sharedPendingTma.any (barId ∈ ·) then
        none
      else
        let crossWarpSig := barId ∈ warpSigBars
        let readyOk := match st.barState[barId]? with
          | some .armedPlain | some .armedTx | some .completed => true
          | some .syncedIdle => initFree || crossWarpSig
          | _ => false
        if !readyOk then
          none
        else
          let isCommitBar :=
            barId ∈ st.tmemCommitBars || (crossWarpSig && barId ∈ commitBars)
          let nextCommitReady :=
            if !noWait && isCommitBar && !st.mmaHazard then true else st.tmemCommitReady
          let nextPendingTma :=
            if noWait then st.sharedPendingTma
            else st.sharedPendingTma.map (·.filter (· != barId))
          some
            { st with
              sharedPendingTma := nextPendingTma
              barState := st.barState.set barId .completed
              tmemCommitReady := nextCommitReady
              unFencedMbarWait := true }
  | .mbarSpin barId =>
      match st.barState[barId]? with
      | some .syncedIdle | some .armedPlain | some .armedTx | some .completed => some st
      | _ => none
  | .posLoopExit bodyBlk =>
      if bodyBlk ∈ st.visitedPosBodies then some st else none
  | .always | .coord _ | .uniform _ | .warpUniform | .unknown => some st

/-- Precompute the list of barriers satisfying `validWarpWaitSignal cfg srcBlk` at block `srcBlk`. -/
def warpWaitSignaledBarsAt (cfg : ControlFlowCfg) (srcBlk : Nat) : List Nat :=
  (List.range cfg.numBarriers).filter (validWarpWaitSignal cfg srcBlk)

/-- Apply an outgoing terminator edge label `cond` from `srcBlk` to post-block state `st`. -/
def stepEdge (cfg : ControlFlowCfg) (srcBlk : Nat) (st : CtaState) (cond : BranchCond) : Option CtaState :=
  stepEdgeWith (clusterSignaledBarrierIds cfg) (committedTmemBarrierIds cfg)
    (warpWaitSignaledBarsAt cfg srcBlk) (unpairedLitParity1BarsAt cfg srcBlk) st cond

/-- True when `st` is a clean CTA return state (no leaked `TMEM`, no uncommitted MMA,
    and no un-awaited `tcgen05_ld` registers). -/
def validReturnState (requireTmem : Bool) (st : CtaState) : Bool :=
  let phaseOk :=
    if requireTmem then
      match st.tmemPhase with
      | .freed _ _ => true
      | _ => false
    else
      match st.tmemPhase with
      | .uninit | .freed _ _ => true
      | .allocated _ _ | .conflict => false
  phaseOk && !st.mmaHazard && st.pendingLoads.isEmpty && !st.s2gNeedsCommit && !st.s2gPendingDrain

/-- True when `cfg` contains `.tmaCopyS2G`, `.cpAsyncIssue`, or cross-CTA `.dsmemAccess` operations. -/
def hasTmaS2G (cfg : ControlFlowCfg) : Bool :=
  cfg.blocks.any fun blk =>
    blk.ops.any fun
      | .tmaCopyS2G _ | .cpAsyncIssue _ | .dsmemAccess _ => true
      | _ => false

/-- Indices of all basic blocks in `cfg` terminating in `mir.return`. -/
def returnBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b => (cfg.blockAt b).isReturn

/-- True when every outgoing edge of block `u` is CTA-uniform (`.always`, `.uniform`, or `.posLoopExit`). -/
def isCtaUniformSplit (cfg : ControlFlowCfg) (u : Nat) : Bool :=
  ((cfg.blockAt u).succs).all fun (bc, _) =>
    match bc with
    | .always | .uniform _ | .posLoopExit _ => true
    | _ => false

/-- Build the reversed CFG (`v -> u` for every edge `u -> v` in `cfg`, `u, v < cfg.blocks.length`)
    in a single `O(V + E)` pass for backward reachability walks. -/
def reverseCfg (cfg : ControlFlowCfg) : ControlFlowCfg :=
  let n := cfg.blocks.length
  let revBlocks := (List.range n).foldl (fun acc u =>
    ((cfg.blockAt u).succs).foldl (fun acc2 (_, v) =>
      if v < n then
        let cur := acc2.getD v {}
        acc2.set v { cur with succs := (.always, u) :: cur.succs }
      else acc2) acc) (List.replicate n {})
  { cfg with blocks := revBlocks }

/-- Indices of all basic blocks in `cfg` containing a CTA-wide barrier (`.syncThreads`, `.clusterSync`,
    `.clusterArrive`, `.clusterWait`, or full-CTA `.namedBarrier`). -/
def syncBarrierBlocks (cfg : ControlFlowCfg) : List Nat :=
  let ctaThreads := cfg.blockDimX * cfg.blockDimY
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any fun
      | .syncThreads | .clusterSync | .clusterArrive _ | .clusterWait _ => true
      | .namedBarrier _ cnt _ => cnt == ctaThreads
      | _ => false

/-- Indices of all basic blocks in `cfg` containing a `.syncWarp` or `.warpSyncFull` collective. -/
def warpSyncBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any fun | .warpSyncFull | .syncWarp _ => true | _ => false

/-- Indices of all basic blocks in `cfg` containing an ordered cluster synchronization (`.clusterSync` or `.clusterWait true`). -/
def clusterSyncBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any fun
      | .clusterSync | .clusterWait true => true
      | _ => false

/-- Indices of all basic blocks in `cfg` whose `.dsmemAccess` is not followed by an ordered cluster barrier in the same block. -/
def unsyncedDsmemBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.foldl (fun dirty op =>
      match op with
      | .dsmemAccess _ => true
      | .clusterSync | .clusterWait true => false
      | _ => dirty) false

/-- Cyclic basic blocks in `cfg` containing `.syncThreads` or `.clusterSync`. -/
def cyclicBarrierBlocks (cfg : ControlFlowCfg) : List Nat :=
  (syncBarrierBlocks cfg).filter (isCyclicBlockBool cfg)

/-- Pairs `(hdr, bodyStart)` for enclosing cyclic-barrier loops in `cfg`. -/
def cyclicBarrierLoopBodyStarts (cfg : ControlFlowCfg) : List (Nat × Nat) :=
  match cyclicBarrierBlocks cfg with
  | [] => []
  | sampleBar :: _ =>
      let candidates := (List.range cfg.blocks.length).filter fun h =>
        canReachAvoiding cfg h sampleBar []
        && canReachAvoiding cfg sampleBar h []
        && !canReachAvoiding cfg 0 sampleBar [h]
      let headers := candidates.filter fun h =>
        candidates.all fun other => other == h || !canReachAvoiding cfg 0 other [h]
      headers.flatMap fun hdr =>
        let bodyStarts := ((cfg.blockAt hdr).succs.map Prod.snd).filter fun s =>
          canReachAvoiding cfg s hdr []
        bodyStarts.map fun s => (hdr, s)

/-- Target blocks of CTA-uniform `.mbarReady` edges for signaled `Barrier`s in `cfg`. -/
def signaledMbarReadyBlocks (cfg : ControlFlowCfg) : List Nat :=
  let sig := signaledBarrierIds cfg
  let raw := cfg.blocks.flatMap fun blk =>
    blk.succs.filterMap fun
      | (.mbarReady barId _ _ _ _, dst) => if barId ∈ sig then some dst else none
      | _ => none
  raw.filter fun dst => activeGuardAt cfg dst == .tr

/-- Total number of `sync_threads()` / `cluster_sync()` / `sync_mask()` / `warpSyncFull` / `namedBarrier` / `gridDep*` operations plus signaled `mbarrier` wait edges in `cfg`. -/
def countEffectiveBarriers (cfg : ControlFlowCfg) : Nat :=
  let syncCount := (cfg.blocks.map fun blk =>
    (blk.ops.filter fun
      | .syncThreads | .clusterSync | .clusterArrive _ | .clusterWait _
      | .namedBarrier _ _ _ | .cpAsyncWaitGroup _
      | .warpSyncFull | .syncWarp _ | .gridDepWait | .gridDepTrigger => true
      | _ => false).length).sum
  let sig := signaledBarrierIds cfg
  let mbarCount := (cfg.blocks.flatMap fun blk =>
    blk.succs.filterMap fun
      | (.mbarReady barId _ _ _ _, dst) => if barId ∈ sig then some dst else none
      | _ => none).length
  syncCount + mbarCount

/-- Blocks containing `mbarrier_inval(&BAR)` (`CfgOp.mbarInval barId`). -/
def mbarInvalBlocks (cfg : ControlFlowCfg) (barId : Nat) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any fun | .mbarInval bid => bid == barId | _ => false

/-- Warp-convergent blocks containing `fence_proxy_async_shared_cta()`. -/
def warpConvProxyFenceBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    ((cfg.blockAt b).ops.any (· == .proxyFenceAsyncShared)) &&
    (activeGuardAt cfg b).isWarpConvergent cfg.blockDimX cfg.blockDimY

/-- True when block `b` executes a warp-convergent `proxyFenceAsyncShared` after its last `.sharedRead s`. -/
def hasIntraBlockPostReadFence (cfg : ControlFlowCfg) (b s : Nat) : Bool :=
  (activeGuardAt cfg b).isWarpConvergent cfg.blockDimX cfg.blockDimY &&
  (cfg.blockAt b).ops.foldl (fun fenced op =>
    match op with
    | .sharedRead sid => if sid == s then false else fenced
    | .proxyFenceAsyncShared => true
    | _ => fenced) false

/-- Triples `(dstBlk, srcBlk, requiredInterveningBlocks)` for cyclic async TMA/`TMEM` back-pressure
    and cross-warp / multicast / proxy / `mbarrier` re-init path-ordering invariants. -/
def loopBackpressurePairs (cfg : ControlFlowCfg) : List (Nat × Nat × List Nat) :=
  let indices := List.range cfg.blocks.length
  let syncs := syncBarrierBlocks cfg
  let cSyncs := clusterSyncBlocks cfg
  let sig := signaledBarrierIds cfg
  let committed := committedTmemBarrierIds cfg
  let fBlks := if !(cfg.blocks.any fun blk => blk.ops.any fun | .sharedRead _ => true | _ => false) then []
    else warpConvProxyFenceBlocks cfg
  let tmaPairs := (List.range cfg.numShared).flatMap fun s =>
    let cycProds := indices.filterMap fun b =>
      match (cfg.blockAt b).ops.findSome? (fun | .tmaCopyG2S sid bid _ _ => if sid == s then some (b, bid) else none | _ => none) with
      | some p => if isCyclicBlockBool cfg b then some p else none
      | none => none
    cycProds.flatMap fun (prodBlk, tmaBar) =>
      let emptyReadyBlks := cfg.blocks.flatMap fun blk =>
        blk.succs.filterMap fun
          | (.mbarReady bid _ _ _ _, dst) => if bid != tmaBar && bid ∈ sig then some dst else none
          | _ => none
      let bp := syncs ++ emptyReadyBlks
      let consumers := indices.filter fun b =>
        b != prodBlk &&
        (cfg.blockAt b).ops.any fun
          | .sharedRead sid => sid == s
          | .tmemAsyncIssue smems _ => s ∈ smems
          | _ => false
      let crossPairs := consumers.filterMap fun consBlk =>
        if canReachAvoiding cfg consBlk prodBlk [] then some (prodBlk, consBlk, bp) else none
      let ringSelfPairs :=
        if consumers.isEmpty then []
        else
          ((cfg.blockAt prodBlk).succs.map Prod.snd).filterMap fun succBlk =>
            if canReachAvoiding cfg succBlk prodBlk [] then some (prodBlk, succBlk, bp) else none
      let readBlks := indices.filter fun rBlk =>
        ((cfg.blockAt rBlk).ops.any fun | .sharedRead sid => sid == s | _ => false) &&
        isCyclicBlockBool cfg rBlk &&
        !hasIntraBlockPostReadFence cfg rBlk s
      let reuseProxyPairs :=
        if readBlks.isEmpty then []
        else
          let emptyArrBlks := indices.filter fun aBlk =>
            ((cfg.blockAt aBlk).ops.any fun | .mbarArrive bid _ _ => bid != tmaBar | _ => false) &&
            isCyclicBlockBool cfg aBlk
          readBlks.flatMap fun rBlk =>
            let targets := (prodBlk :: emptyArrBlks).filter fun t =>
              t != rBlk && canReachAvoiding cfg rBlk t []
            targets.map fun t => (t, rBlk, fBlks.filter (· != rBlk))
      crossPairs ++ ringSelfPairs ++ reuseProxyPairs
  let warpWaitToWideRead := (List.range cfg.numShared).flatMap fun s =>
    let tmaBars := cfg.blocks.flatMap fun blk =>
      blk.ops.filterMap fun
        | .tmaCopyG2S sid bid _ _ => if sid == s then some bid else none
        | _ => none
    if tmaBars.isEmpty then []
    else
      let wideReads := indices.filter fun rBlk =>
        ((cfg.blockAt rBlk).ops.any fun | .sharedRead sid => sid == s | _ => false) &&
        !(activeGuardAt cfg rBlk).hasWarpFilter &&
        !(activeGuardAt cfg rBlk).hasClusterRankFilter
      if wideReads.isEmpty then []
      else
        let subWaitDsts := indices.flatMap fun wBlk =>
          let cand := (cfg.blockAt wBlk).succs.filterMap fun
            | (.mbarReady bid _ _ _ _, dst) => if bid ∈ tmaBars then some dst else none
            | _ => none
          if cand.isEmpty || !(activeGuardAt cfg wBlk).hasWarpFilter then [] else cand
        subWaitDsts.flatMap fun wDst =>
          wideReads.filterMap fun rBlk =>
            if canReachAvoiding cfg wDst rBlk [] then some (rBlk, wDst, syncs) else none
  let mcRankWaitPairs := (List.range cfg.numShared).flatMap fun s =>
    let mcBars := cfg.blocks.flatMap fun blk =>
      blk.ops.filterMap fun
        | .tmaCopyG2S sid bid _ true => if sid == s then some bid else none
        | _ => none
    if mcBars.isEmpty then []
    else
      let reads := indices.filter fun rBlk =>
        (cfg.blockAt rBlk).ops.any fun | .sharedRead sid => sid == s | _ => false
      if reads.isEmpty then []
      else
        let unfilteredReady := indices.flatMap fun wBlk =>
          let cand := (cfg.blockAt wBlk).succs.filterMap fun
            | (.mbarReady bid _ wk _ _, dst) =>
                if bid ∈ mcBars && wk != .clusterRelaxed then some dst else none
            | _ => none
          if cand.isEmpty || (activeGuardAt cfg wBlk).hasClusterRankFilter then [] else cand
        reads.map fun rBlk => (rBlk, 0, unfilteredReady)
  let reinitPairs := (List.range cfg.numBarriers).flatMap fun barId =>
    let initBlks := indices.filter fun b =>
      (cfg.blockAt b).ops.any fun | .mbarInit bid _ => bid == barId | _ => false
    if initBlks.length ≤ 1 && !(initBlks.any (isCyclicBlockBool cfg)) then []
    else
      let invalBlks := mbarInvalBlocks cfg barId
      initBlks.flatMap fun i1 =>
        let postSyncs := syncs.filter fun sb => sb != i1 && canReachAvoiding cfg i1 sb []
        postSyncs.flatMap fun sb =>
          initBlks.filterMap fun i2 =>
            if canReachAvoiding cfg sb i2 [] then some (i2, sb, invalBlks) else none
  let mcInitPublishPairs := (clusterSignaledBarrierIds cfg).flatMap fun barId =>
    let initBlks := indices.filter fun b =>
      (cfg.blockAt b).ops.any fun | .mbarInit bid _ => bid == barId | _ => false
    let mcUseBlks := indices.filter fun b =>
      (cfg.blockAt b).ops.any fun
        | .mbarArrive bid true _ | .mbarArriveExpectTx bid _ true => bid == barId
        | .tmaCopyG2S _ bid isCg2 isMc => bid == barId && (isCg2 || isMc)
        | .clcTryCancel _ bid true => bid == barId
        | .tmemCommit bid isCg2 isMc => bid == barId && (isCg2 || isMc)
        | _ => false
    initBlks.flatMap fun iBlk =>
      mcUseBlks.filterMap fun uBlk =>
        if iBlk != uBlk && canReachAvoiding cfg iBlk uBlk [] then
          some (uBlk, iBlk, cSyncs.filter (· != iBlk))
        else none
  let tmemSeedPairs :=
    let stBlks := indices.filter fun b =>
      (cfg.blockAt b).ops.foldl (fun dirty op =>
        match op with
        | .tmemStore _ => true
        | .syncThreads | .clusterSync => false
        | _ => dirty) false
    let mmaBlks := indices.filter fun b =>
      (cfg.blockAt b).ops.any fun | .tmemAsyncIssue _ _ => true | _ => false
    stBlks.flatMap fun stBlk =>
      mmaBlks.filterMap fun mBlk =>
        if canReachAvoiding cfg stBlk mBlk [] then some (mBlk, stBlk, syncs.filter (· != stBlk)) else none
  let tmemProds := indices.filter fun b =>
    isCyclicBlockBool cfg b &&
    (cfg.blockAt b).ops.any fun
      | .tmemAsyncIssue _ _ => true
      | _ => false
  let tmemCons := indices.filter fun b =>
    (cfg.blockAt b).ops.any fun
      | .tmemLoad _ => true
      | _ => false
  let tmemEmptyReady := cfg.blocks.flatMap fun blk =>
    blk.succs.filterMap fun
      | (.mbarReady bid _ _ _ _, dst) => if !(bid ∈ committed) && bid ∈ sig then some dst else none
      | _ => none
  let tmemBp := syncs ++ tmemEmptyReady
  let tmemPairs := tmemProds.flatMap fun pBlk =>
    tmemCons.filterMap fun cBlk =>
      if pBlk != cBlk && canReachAvoiding cfg cBlk pBlk [] then some (pBlk, cBlk, tmemBp) else none
  tmaPairs ++ warpWaitToWideRead ++ mcRankWaitPairs ++ reinitPairs ++ mcInitPublishPairs ++ tmemSeedPairs ++ tmemPairs

/-- Column counts passed to all `tcgen05_alloc` operations in `cfg`. -/
def tmemAllocSites (cfg : ControlFlowCfg) : List Nat :=
  cfg.blocks.flatMap fun blk =>
    blk.ops.filterMap fun
      | .tmemAlloc _ cols _ => some cols
      | _ => none

/-- Column counts passed to all `tcgen05_dealloc` operations in `cfg`. -/
def tmemDeallocSites (cfg : ControlFlowCfg) : List Nat :=
  cfg.blocks.flatMap fun blk =>
    blk.ops.filterMap fun
      | .tmemDealloc cols _ => some cols
      | _ => none

/-- Blocks `b` whose first access to `SharedArray` `s` inside `b` is `.sharedRead s`
    (i.e. upward-exposed `.sharedRead s` not preceded by an intra-block write to `s`). -/
def exposedSharedReadBlocks (cfg : ControlFlowCfg) (s : Nat) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    let (_, exposed) := (cfg.blockAt b).ops.foldl (fun (written, exp) op =>
      match op with
      | .sharedWrite sid | .dsmemAccess sid | .cpAsyncIssue sid
      | .tmaCopyG2S sid _ _ _ | .clcTryCancel sid _ _ | .tmemAlloc sid _ _ =>
          if sid == s then (true, exp) else (written, exp)
      | .sharedRead sid =>
          if sid == s && !written then (written, true) else (written, exp)
      | _ => (written, exp)) (false, false)
    exposed

/-- Non-`.unknown`-guarded blocks in `cfg` that initialize `SharedArray` `s`. -/
def sharedWriterBlocks (cfg : ControlFlowCfg) (s : Nat) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    ((cfg.blockAt b).ops.any fun
      | .sharedWrite sid | .dsmemAccess sid | .cpAsyncIssue sid
      | .tmaCopyG2S sid _ _ _ | .clcTryCancel sid _ _ | .tmemAlloc sid _ _ => sid == s
      | _ => false) &&
    !(activeGuardAt cfg b).hasUnknown

/-- True when an acyclic reachable `.uniform` split block `u` can reach `sb` via an arm avoiding
    `writers` (meaning an entire CTA can reach `sb` without any thread in that CTA executing `writers`). -/
def hasUniformBypassTo (cfg : ControlFlowCfg) (writers : List Nat) (sb : Nat) : Bool :=
  if sb ∈ writers then false
  else
    let reach0 := reachableNodesAvoiding cfg 0 writers
    reach0.any fun u =>
      match (cfg.blockAt u).succs with
      | [(.uniform _, d0), (.uniform _, d1)] =>
          !isCyclicBlockBool cfg u &&
          ((canReachAvoiding cfg d0 sb writers && writers.any (canReachAvoiding cfg d1 · [])) ||
           (canReachAvoiding cfg d1 sb writers && writers.any (canReachAvoiding cfg d0 · [])))
      | _ => false

/-- Warp-convergent blocks (`isWarpConvergent`) in `cfg` that directly write `SharedArray` `s`. -/
def warpDirectWriterBlocks (cfg : ControlFlowCfg) (s : Nat) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    ((cfg.blockAt b).ops.any fun
      | .sharedWrite sid | .cpAsyncIssue sid
      | .tmaCopyG2S sid _ _ _ | .clcTryCancel sid _ _ | .tmemAlloc sid _ _ => sid == s
      | _ => false) &&
    (activeGuardAt cfg b).isWarpConvergent cfg.blockDimX cfg.blockDimY

/-- Blocks guaranteeing `SharedArray` `s` has been written before an upward-exposed `.sharedRead s`
    (either a direct warp-convergent writer block strictly dominating the read, or a non-`.unknown`
    CTA writer followed by a CTA/named barrier with no uniform bypass or `.mbarReady` completion edge). -/
def sharedInitDominators (cfg : ControlFlowCfg) (s : Nat) : List Nat :=
  let writers := sharedWriterBlocks cfg s
  let directWriters := warpDirectWriterBlocks cfg s
  if writers.isEmpty then directWriters
  else
    let namedSyncs := (List.range cfg.blocks.length).filter fun nb =>
      (cfg.blockAt nb).ops.any fun | .namedBarrier _ _ _ => true | _ => false
    let syncsAfterWrite := (syncBarrierBlocks cfg ++ namedSyncs).filter fun sb =>
      !hasUniformBypassTo cfg writers sb &&
      writers.any fun w => canReachAvoiding cfg 0 w [] && canReachAvoiding cfg w sb []
    let sig := signaledBarrierIds cfg
    let readyBlks := cfg.blocks.flatMap fun blk =>
      blk.succs.filterMap fun
        | (.mbarReady bid _ wk _ _, dst) => if bid ∈ sig && wk != .clusterRelaxed then some dst else none
        | _ => none
    directWriters ++ writers ++ syncsAfterWrite ++ readyBlks

/-- Pairs `(s, rBlk)` where `rBlk` has an upward-exposed `.sharedRead s`. -/
def sharedReadSites (cfg : ControlFlowCfg) : List (Nat × Nat) :=
  (List.range cfg.numShared).flatMap fun s =>
    (exposedSharedReadBlocks cfg s).map fun rBlk => (s, rBlk)

/-- True when `cfg` uses Programmatic Dependent Launch (`grid::dependency::wait` or `trigger_dependents`). -/
def hasGridDep (cfg : ControlFlowCfg) : Bool :=
  cfg.blocks.any fun blk =>
    blk.ops.any fun
      | .gridDepWait | .gridDepTrigger => true
      | _ => false

/-- Blocks in `cfg` containing `grid::dependency::wait()` (`CfgOp.gridDepWait`). -/
def pdlWaitBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.any (· == .gridDepWait)

/-- Dominator blocks establishing `grid::dependency::wait()` before an exposed PDL access at `pBlk`:
    either a direct `gridDepWait` block covering `pBlk`'s active warps, or a CTA barrier `sb`
    preceded on every CTA warp by a `gridDepWait` block. -/
def pdlDominatorsFor (cfg : ControlFlowCfg) (pBlk : Nat) : List Nat :=
  let waits := pdlWaitBlocks cfg
  let pWarps := activeWarpsOfGuard cfg (activeGuardAt cfg pBlk)
  let directWaits := waits.filter fun wBlk =>
    let wWarps := activeWarpsOfGuard cfg (activeGuardAt cfg wBlk)
    !pWarps.isEmpty && pWarps.all (· ∈ wWarps)
  let nWarps := (cfg.blockDimX + 31) / 32
  let syncedWaits := (syncBarrierBlocks cfg).filter fun sb =>
    nWarps > 0 &&
    (List.range nWarps).all fun w =>
      waits.any fun wBlk =>
        w ∈ activeWarpsOfGuard cfg (activeGuardAt cfg wBlk) &&
        canReachAvoiding cfg wBlk sb []
  directWaits ++ syncedWaits

/-- Blocks in `cfg` where a global/TMA/`cp.async` access or `gridDepTrigger` occurs before any intra-block `gridDepWait`
    when Programmatic Dependent Launch (`hasGridDep cfg`) is active. -/
def exposedPdlDepBlocks (cfg : ControlFlowCfg) : List Nat :=
  if !hasGridDep cfg then []
  else
    (List.range cfg.blocks.length).filter fun b =>
      let (_, exposed) := (cfg.blockAt b).ops.foldl (fun (waited, exp) op =>
        match op with
        | .gridDepWait => (true, exp)
        | .gridDepTrigger | .globalMemAccess | .cpAsyncIssue _
        | .tmaCopyG2S _ _ _ _ | .tmaCopyS2G _ =>
            if !waited then (waited, true) else (waited, exp)
        | _ => (waited, exp)) (false, false)
      exposed

/-- Simulate `cp.async` FIFO group queues across `cfg` and reject any `SharedArray` read/write/MMA
    while an un-drained single-stage `cp.async` group targeting that `SharedArray` remains in flight. -/
def validCpAsyncGroups (cfg : ControlFlowCfg) : Bool :=
  let hasCp := cfg.blocks.any fun blk => blk.ops.any fun | .cpAsyncIssue _ => true | _ => false
  if !hasCp then true
  else
    let stepOps (st : List Nat × List (List Nat) × List Nat) (ops : List CfgOp) :
        Option (List Nat × List (List Nat) × List Nat) :=
      ops.foldl (fun acc op =>
        match acc with
        | none => none
        | some (uncomm, grps, drained) =>
            match op with
            | .cpAsyncIssue s => some (insertSortedNat s uncomm, grps, drained.filter (· != s))
            | .cpAsyncCommitGroup => some ([], uncomm :: grps, drained)
            | .cpAsyncWaitGroup maxPending =>
                let newlyDrained := (grps.drop maxPending).foldl (fun d g => unionSortedNat g d) drained
                some (uncomm, grps.take maxPending, newlyDrained)
            | .sharedRead s =>
                if s ∈ uncomm || (grps.any (s ∈ ·) && !(s ∈ drained)) then none
                else some (uncomm, grps, drained)
            | .sharedWrite s =>
                if s ∈ uncomm then none else some (uncomm, grps, drained)
            | .tmemAsyncIssue smems _ =>
                if smems.any (fun s => s ∈ uncomm || (grps.any (s ∈ ·) && !(s ∈ drained))) then none
                else some (uncomm, grps, drained)
            | _ => some (uncomm, grps, drained)) (some st)
    let joinQ (a b : List Nat × List (List Nat) × List Nat) : List Nat × List (List Nat) × List Nat :=
      let u := unionSortedNat a.1 b.1
      let mx := max a.2.1.length b.2.1.length
      let g := (List.range mx).map fun i => unionSortedNat (a.2.1.getD i []) (b.2.1.getD i [])
      let d := interSortedNat a.2.2 b.2.2
      (u, g, d)
    let initMap : List (Option (List Nat × List (List Nat) × List Nat)) :=
      match cfg.blocks.length with
      | 0 => []
      | n + 1 => some ([], [], []) :: List.replicate n none
    let rec prop : Nat → List (Option (List Nat × List (List Nat) × List Nat)) → Bool
      | 0, m =>
          (List.range cfg.blocks.length).all fun b =>
            match m.getD b none with
            | none => true
            | some q => (stepOps q (cfg.blockAt b).ops).isSome
      | fuel + 1, m =>
          let res := (List.range cfg.blocks.length).foldl (fun (ok, curM) b =>
            if !ok then (false, curM)
            else
              match curM.getD b none with
              | none => (true, curM)
              | some q =>
                  match stepOps q (cfg.blockAt b).ops with
                  | none => (false, curM)
                  | some outQ =>
                      if (cfg.blockAt b).isReturn && !outQ.1.isEmpty then
                        (false, curM)
                      else
                        let nextM := ((cfg.blockAt b).succs).foldl (fun m2 (_, dst) =>
                          if dst ≥ cfg.blocks.length then m2
                          else
                            let merged := match m2.getD dst none with
                              | none => outQ
                              | some prev => joinQ prev outQ
                            m2.set dst (some merged)) curM
                        (true, nextM)) (true, m)
          if !res.1 then false
          else if res.2 == m then true
          else prop fuel res.2
    prop (2 * cfg.blocks.length + 2) initMap

/-- Simulate TMA `S2G` FIFO commit/wait groups along the issuing leader thread's CFG paths,
    rejecting any overwrite of an in-flight `(sharedId, stage)` slot (`wait_group_read(N)` retires
    only groups older than the `N` newest committed groups, followed by thread/warp sync). -/
def validTmaS2GGroups (cfg : ControlFlowCfg) : Bool :=
  let s2gBlks := cfg.blocks.zipIdx.filterMap fun (blk, b) =>
    if (blk.ops.any fun | .tmaCopyS2G _ => true | _ => false) then some b else none
  if s2gBlks.isEmpty then true
  else
    let numBlks := cfg.blocks.length
    let s2gSids := cfg.blocks.foldl (fun acc blk =>
      blk.ops.foldl (fun a op =>
        match op with
        | .tmaCopyS2G s => insertSortedNat s a
        | _ => a) acc) []
    let twoStage := cfg.s2gTwoStageShared
    let initSlots : List (Nat × Nat) := twoStage.map (·, 0)
    let getSlot (slots : List (Nat × Nat)) (sid : Nat) : Nat :=
      match slots.find? (fun p => p.1 == sid) with
      | some (_, bit) => bit
      | none => 0
    let flipSlot (slots : List (Nat × Nat)) (sid : Nat) : List (Nat × Nat) :=
      slots.map fun (s, bit) => if s == sid then (s, 1 - bit) else (s, bit)
    let resetSlot (slots : List (Nat × Nat)) (sid : Nat) : List (Nat × Nat) :=
      slots.map fun (s, bit) => if s == sid then (s, 0) else (s, bit)
    -- `stepOps` returns `none` on an S2G hazard, `some none` when pruned by an infeasible counted-loop
    -- exit parity (`s2gExitParity`), and `some (some q')` on a valid reachable transition.
    let stepOps (st : List (Nat × Nat) × List Nat × List (List Nat) × List Nat) (ops : List CfgOp) :
        Option (Option (List (Nat × Nat) × List Nat × List (List Nat) × List Nat)) :=
      ops.foldl (fun acc op =>
        match acc with
        | none => none
        | some none => some none
        | some (some (slots, uncomm, grps, waited)) =>
            match op with
            | .s2gFlipStage s =>
                some (some (flipSlot slots s, uncomm, grps, waited))
            | .s2gResetStage s =>
                some (some (resetSlot slots s, uncomm, grps, waited))
            | .s2gExitParity s par =>
                if getSlot slots s == par then some (some (slots, uncomm, grps, waited))
                else some none
            | .tmaCopyS2G s =>
                let k := s * 2 + getSlot slots s
                some (some (slots, insertSortedNat k uncomm, grps, waited))
            | .tmaBulkCommitGroup =>
                some (some (slots, [], (uncomm :: grps).take 8, waited))
            | .tmaBulkWaitGroupRead maxPending =>
                let popped := (grps.drop maxPending).foldl (fun w g => unionSortedNat g w) waited
                some (some (slots, uncomm, grps.take maxPending, popped))
            | .syncThreads | .syncWarp true | .clusterSync | .clusterWait true | .namedBarrier _ _ _ =>
                some (some (slots, uncomm, grps, []))
            | .sharedWrite s | .cpAsyncIssue s | .tmaCopyG2S s _ _ _ =>
                if !(s ∈ s2gSids) then
                  some (some (slots, uncomm, grps, waited))
                else
                  let k := s * 2 + getSlot slots s
                  if k ∈ uncomm || grps.any (k ∈ ·) || k ∈ waited then none
                  else some (some (slots, uncomm, grps, waited))
            | _ => some (some (slots, uncomm, grps, waited))) (some (some st))
    let joinPay (a b : List Nat × List (List Nat) × List Nat) : List Nat × List (List Nat) × List Nat :=
      let u := unionSortedNat a.1 b.1
      let mx := max a.2.1.length b.2.1.length
      let g := (List.range mx).map fun i => unionSortedNat (a.2.1.getD i []) (b.2.1.getD i [])
      let w := unionSortedNat a.2.2 b.2.2
      (u, g, w)
    let rec mergePhaseListChanged (q : List (Nat × Nat) × List Nat × List (List Nat) × List Nat) :
        List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat) →
        List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat) × Bool
      | [] => ([q], true)
      | cur :: rest =>
          if cur.1 == q.1 then
            let jp := joinPay cur.2 q.2
            let nw := (cur.1, jp.1, jp.2.1, jp.2.2)
            (nw :: rest, nw != cur)
          else
            let (r', ch) := mergePhaseListChanged q rest
            (cur :: r', ch)
    -- 16-bucket map (`b % 16`) avoids `O(blocks)` `List.getD` / `List.set` inside kernel WHNF (`:= rfl`).
    let bLookup := fun (m : List (List (Nat × List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat)))) (k : Nat) =>
      match (m.getD (k % 16) []).find? (fun p => p.1 == k) with
      | some (_, v) => v
      | none => []
    let rec assocPut {α : Type} (k : Nat) (v : α) : List (Nat × α) → List (Nat × α)
      | [] => [(k, v)]
      | (k', v') :: rest => if k == k' then (k, v) :: rest else (k', v') :: assocPut k v rest
    let bInsert := fun (m : List (List (Nat × List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat))))
                       (k : Nat) (v : List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat)) =>
      let idx := k % 16
      m.set idx (assocPut k v (m.getD idx []))
    let candTxs :=
      ((List.range ((cfg.blockDimX + 31) / 32)).map (· * 32)) ++
      (List.range (min 32 cfg.blockDimX))
    let leaders : List Nat := s2gBlks.foldl (fun acc sb =>
      let g := activeGuardAt cfg sb
      let tx := (candTxs.find? fun t => g.evalBool t 0 0 0 != some false).getD 0
      insertSortedNat tx acc) []
    let indexedBlks := cfg.blocks.zipIdx
    leaders.all fun tx0 =>
      let empty16 : List (List (Nat × List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat))) :=
        List.replicate 16 []
      let initMap := if numBlks == 0 then empty16 else bInsert empty16 0 [(initSlots, [], [], [])]
      let rec prop : Nat →
          List (List (Nat × List (List (Nat × Nat) × List Nat × List (List Nat) × List Nat))) → Bool
        | 0, m =>
            indexedBlks.all fun (blk, b) =>
              (bLookup m b).all fun q => (stepOps q blk.ops).isSome
        | fuel + 1, m =>
            let (ok, changed, nextM) := indexedBlks.foldl (fun (ok, ch, curM) (blk, b) =>
              if !ok then (false, ch, curM)
              else
                let qs := bLookup curM b
                if qs.isEmpty then (true, ch, curM)
                else
                  qs.foldl (fun (ok2, ch2, m2) q =>
                    if !ok2 then (false, ch2, m2)
                    else
                      match stepOps q blk.ops with
                      | none => (false, ch2, m2)
                      | some none => (true, ch2, m2)
                      | some (some outQ) =>
                          if blk.isReturn && (!outQ.2.1.isEmpty || outQ.2.2.1.any (!·.isEmpty)) then
                            (false, ch2, m2)
                          else
                            let (ch3, m3) := blk.succs.foldl (fun (cAcc, mAcc) (cond, dst) =>
                              if dst ≥ numBlks then (cAcc, mAcc)
                              else
                                let takeEdge := match cond with
                                  | .mbarSpin _ => false
                                  | .coord g => g.evalBool tx0 0 0 0 != some false
                                  | _ => true
                                if !takeEdge then (cAcc, mAcc)
                                else
                                  let (merged, didCh) := mergePhaseListChanged outQ (bLookup mAcc dst)
                                  if !didCh then (cAcc, mAcc)
                                  else (true, bInsert mAcc dst merged)) (ch2, m2)
                            (true, ch3, m3)) (true, ch, curM)) (true, false, m)
            if !ok then false
            else if !changed then true
            else prop fuel nextM
      prop (3 * numBlks + 4) initMap

/-- Check that every named CTA barrier ID `id` used in `cfg` has participating warps summing to `threadCount`. -/
def validNamedBarriers (cfg : ControlFlowCfg) : Bool :=
  let usedIds := (List.range 16).filter fun id =>
    cfg.blocks.any fun blk => blk.ops.any fun | .namedBarrier bid _ _ => bid == id | _ => false
  usedIds.all fun id =>
    let sites := (List.range cfg.blocks.length).filterMap fun b =>
      (cfg.blockAt b).ops.findSome? fun
        | .namedBarrier bid cnt al => if bid == id then some (b, cnt, al) else none
        | _ => none
    match sites with
    | [] => true
    | (_, cnt0, _) :: _ =>
        sites.all (fun (_, c, _) => c == cnt0) &&
        let allWarps := sites.foldl (fun acc (b, _, _) =>
          unionSortedNat (activeWarpsOfGuard cfg (activeGuardAt cfg b)) acc) []
        allWarps.length * 32 == cnt0

/-- Computable check for `mbarrier` arrival counts (1-CTA & cluster peer fan-in), 1-slot cyclic
    backpressure ordering, duplicate `(barId, slot, parity)` waits, `cp.async` FIFO groups, and named barriers. -/
def validMbarArrivalCounts (cfg : ControlFlowCfg) : Bool :=
  let indices := List.range cfg.blocks.length
  let clusterFanInOk :=
    cfg.clusterDimX ≤ 1 ||
    (List.range cfg.numBarriers).all fun barId =>
      let inits := cfg.blocks.flatMap fun blk =>
        blk.ops.filterMap fun | .mbarInit b c => if b == barId then some c else none | _ => none
      let fanIns := cfg.blocks.flatMap fun blk =>
        blk.ops.filterMap fun | .mbarClusterFanIn b f => if b == barId then some f else none | _ => none
      fanIns.isEmpty ||
      inits.all fun c => fanIns.all fun f => c ≤ f * cfg.blockDimX * cfg.blockDimY
  let ctaCountOk :=
    if cfg.clusterDimX != 1 then true
    else
      (List.range cfg.numBarriers).all fun barId =>
        let inits := cfg.blocks.flatMap fun blk =>
          blk.ops.filterMap fun
            | .mbarInit b c => if b == barId then some c else none
            | _ => none
        let arrBlks := indices.filter fun blkIdx =>
          (cfg.blockAt blkIdx).ops.any fun
            | .mbarArrive b _ _ | .mbarArriveExpectTx b _ _ | .tmemCommit b _ _ => b == barId
            | _ => false
        let count1Ok :=
          !(1 ∈ inits) ||
          arrBlks.all fun b => (activeGuardAt cfg b).isSingleLeader cfg.blockDimX cfg.blockDimY
        let countGt1Ok :=
          match arrBlks with
          | [b] =>
              inits.isEmpty || !(inits.all (· > 1)) || isCyclicBlockBool cfg b ||
              !(activeGuardAt cfg b).isSingleLeader cfg.blockDimX cfg.blockDimY
          | _ => true
        count1Ok && countGt1Ok
  let dupWaitKeyOk :=
    let keyed := indices.flatMap fun u =>
      ((cfg.blockAt u).succs).filterMap fun
        | (.mbarReady barId _ _ _ key, w) => if key == 0 then none else some (u, barId, w, key)
        | _ => none
    let dupCands := keyed.filter fun (u, b1, _, k1) =>
      keyed.any fun (v, b2, _, k2) => v != u && b1 == b2 && k1 == k2
    if dupCands.isEmpty then true
    else
      let syncs := syncBarrierBlocks cfg
      dupCands.all fun (u, barId, w, key) =>
        canReachAvoiding cfg w u [] ||
        let invals := mbarInvalBlocks cfg barId
        let postInvalSyncs := syncs.filter fun sb => invals.any fun ib => canReachAvoiding cfg ib sb []
        !(dupCands.any fun (v, bid2, _, key2) =>
          v != u && bid2 == barId && key2 == key &&
          canReachAvoiding cfg w v (invals ++ postInvalSyncs))
  let singleSlotLoopOk :=
    (List.range cfg.numBarriers).all fun barId =>
      let initSites := (cfg.blocks.map fun blk =>
        (blk.ops.filter fun | .mbarInit b _ => b == barId | _ => false).length).sum
      let hasCycInit := indices.any fun b =>
        ((cfg.blockAt b).ops.any fun | .mbarInit bid _ => bid == barId | _ => false) && isCyclicBlockBool cfg b
      if initSites != 1 || hasCycInit then true
      else
        let cycWaitSrcs := indices.filter fun w =>
          ((cfg.blockAt w).succs.any fun | (.mbarReady bid _ _ _ _, _) => bid == barId | _ => false) &&
          isCyclicBlockBool cfg w
        if cycWaitSrcs.isEmpty then true
        else
          let syncs := syncBarrierBlocks cfg
          cycWaitSrcs.all fun wBlk =>
            let wGuard := activeGuardAt cfg wBlk
            let wOpt := wGuard.exactWarpOpt cfg.blockDimX cfg.blockDimY
            if !wGuard.hasWarpFilter || wOpt.isNone then true
            else
              let candArrives := indices.filter fun aBlk =>
                aBlk < wBlk &&
                ((cfg.blockAt aBlk).ops.any fun | .mbarArrive bid _ _ => bid != barId | _ => false) &&
                isCyclicBlockBool cfg aBlk &&
                (activeGuardAt cfg aBlk).exactWarpOpt cfg.blockDimX cfg.blockDimY == wOpt
              if candArrives.isEmpty then true
              else
                let ctaCfg : ControlFlowCfg :=
                  { cfg with blocks := indices.map fun u => { cfg.blockAt u with succs := ctaSuccs cfg u } }
                let fwdCfg : ControlFlowCfg :=
                  { ctaCfg with blocks := indices.map fun u =>
                      { ctaCfg.blockAt u with succs := (ctaCfg.blockAt u).succs.filter fun (_, v) => u < v } }
                let preWaitArrives := candArrives.filter fun aBlk =>
                  canReachAvoiding fwdCfg aBlk wBlk syncs
                preWaitArrives.isEmpty ||
                let sigBlks := (barSignalBlocks cfg barId).filter (isCyclicBlockBool cfg)
                let prodWaits := indices.filter fun pw =>
                  ((cfg.blockAt pw).succs.any fun | (.mbarReady bid _ _ _ _, _) => bid != barId | _ => false) &&
                  isCyclicBlockBool cfg pw &&
                  (activeGuardAt cfg pw).exactWarpOpt cfg.blockDimX cfg.blockDimY != wOpt
                prodWaits.isEmpty ||
                prodWaits.any fun pw =>
                  ((ctaCfg.blockAt pw).succs.map Prod.snd).any fun nxt =>
                    nxt != pw && canReachAvoiding ctaCfg nxt pw (syncs ++ sigBlks)
  clusterFanInOk && ctaCountOk && dupWaitKeyOk && singleSlotLoopOk && validCpAsyncGroups cfg && validTmaS2GGroups cfg && validNamedBarriers cfg

/-- Basic blocks executing 2-CTA `tcgen05_alloc_cg2` (`isCg2 = true`) without a preceding
    same-block `clusterSync` (requiring `cluster_sync()` on all paths from kernel entry `0`). -/
def unlaunchedCg2AllocBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    let (_, bad) := (cfg.blockAt b).ops.foldl (fun (synced, err) op =>
      match op with
      | .clusterSync => (true, err)
      | .tmemAlloc _ _ true => (synced, err || !synced)
      | _ => (synced, err)) (false, false)
    bad

/-- Pairs `(initBlk, allocBlk)` where `initBlk` performs `mbarInit` or `sharedWrite` without a
    same-block `clusterSync` and reaches a 2-CTA `tcgen05_alloc_cg2` (`isCg2 = true`) at `allocBlk`. -/
def cg2PreAllocInitPairs (cfg : ControlFlowCfg) : List (Nat × Nat) :=
  let indices := List.range cfg.blocks.length
  let allocBlks := indices.filter fun b =>
    (cfg.blockAt b).ops.any fun
      | .tmemAlloc _ _ true => true
      | _ => false
  let initBlks := indices.filter fun b =>
    (cfg.blockAt b).ops.foldl (fun dirty op =>
      match op with
      | .mbarInit _ _ | .sharedWrite _ => true
      | .clusterSync => false
      | _ => dirty) false
  initBlks.flatMap fun iBlk =>
    allocBlks.filterMap fun aBlk =>
      if iBlk != aBlk && canReachAvoiding cfg iBlk aBlk [] then some (iBlk, aBlk) else none

/-- Basic blocks containing a 2-CTA `tcgen05_dealloc_cg2` (`isCg2 = true`) not followed by
    `clusterSync` in the same block (requiring `cluster_sync()` on all paths to `mir.return`). -/
def unsyncedCg2DeallocBlocks (cfg : ControlFlowCfg) : List Nat :=
  (List.range cfg.blocks.length).filter fun b =>
    (cfg.blockAt b).ops.foldl (fun dirty op =>
      match op with
      | .tmemDealloc _ true => true
      | .clusterSync => false
      | _ => dirty) false

end CudaOxide.Mir.ControlFlow
