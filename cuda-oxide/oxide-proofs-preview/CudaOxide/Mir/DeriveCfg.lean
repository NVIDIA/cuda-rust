/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.ControlFlow
import CudaOxide.Mir.Program

/-!
# Lean-Side Derivation of `ControlFlowCfg` from `MirFunc` (`CudaOxide.Mir.DeriveCfg`)

Derives and compacts `ControlFlowCfg` purely inside Lean 4 from `MirFunc` and
certified `(uniConds, warpUniConds)` lists (`zero` exporter hints in Rust):

```text
  PostMem2Reg `MirFunc` + certified `(uniConds, warpUniConds)`
       │
       ├─► 1. Intra-CTA `IdxExpr` & `GuardExpr` derivation (`tid`, `warp_id`, `lane_id`)
       ├─► 2. Loop-header `PosLoopExit` (`0 < bound`) & `mbarrier` `initFree` (`parity == 1`)
       ├─► 3. Exact `CfgOp` extraction (`expect_tx` max, `idesc` decode, `warpSyncFull`)
       └─► 4. Full fixed-point trampoline / empty-diamond compaction & BFS renumbering
```

## Note for Future Maintainers: Kernel-WHNF Computational Complexity

`deriveControlFlowCfg` is checked via `cfgDerived_eq : ... = cfgDerived := rfl`
inside Lean 4's uncompiled C++ kernel WHNF reducer. Keep two invariants intact:
1. **Use 16-bucket `Assoc16` / `NatSet16` maps** (`never` flat `List (Nat × α)`
   over 200+ SSA variables, and separate persistent single-def `Assoc16` maps
   from tiny per-block local lists so block exits are `O(1)`).
2. **Run `compactControlFlowCfg` to full fixed point** (`fixLoop (n + 2)` with
   `O(1)` `Assoc16` trampoline hops, exiting immediately when `!changed`):
   shrinking a 376-block kernel down to ~35 CFG blocks keeps downstream
   `O(blocks^2)` barrier/TMEM reachability checks under 3 seconds.
-/
namespace CudaOxide.Mir.ControlFlow

open CudaOxide.Mir.Program

/-- Convert `MirWaitKind` (`MirFunc`) into `MbarWaitKind` (`ControlFlowCfg`). -/
def mirWaitKindToCfg : MirWaitKind → MbarWaitKind
  | .ctaAcquire => .ctaAcquire
  | .clusterAcquire => .clusterAcquire
  | .clusterRelaxed => .clusterRelaxed

/-- True when `k >= 2` is an exact power of two (`k &&& (k - 1) == 0`). -/
def isExactPow2 (k : Nat) : Bool :=
  decide (2 ≤ k) && (k &&& (k - 1) == 0)

/-- Exclusive static upper bound of an intra-CTA `IdxExpr` given `(blockDimX, blockDimY)`. -/
def IdxExpr.exclusiveUpperBound (e : IdxExpr) (bx by_ : Nat) : Option Nat :=
  match e with
  | .tx => some bx
  | .ty => some by_
  | .const c => some (c + 1)
  | .add a b =>
      match a.exclusiveUpperBound bx by_, b.exclusiveUpperBound bx by_ with
      | some ua, some ub => if 0 < ua && 0 < ub then some (ua - 1 + (ub - 1) + 1) else none
      | _, _ => none
  | .mul a b =>
      match a.exclusiveUpperBound bx by_, b.exclusiveUpperBound bx by_ with
      | some ua, some ub => if 0 < ua && 0 < ub then some ((ua - 1) * (ub - 1) + 1) else none
      | _, _ => none
  | .div a d =>
      if d == 0 then none
      else (a.exclusiveUpperBound bx by_).map fun ua => if 0 < ua then (ua - 1) / d + 1 else 1
  | .mod _ d => if d == 0 then none else some d
  | .clusterCtaidX | .loopVar | .bitXor _ _ => none

/-- Compute the maximum number of CTAs in `0 .. cdx - 1` targeting the same peer rank under `rOpt`. -/
def maxPeerFanIn (cdx : Nat) (rOpt : Option IdxExpr) : Nat :=
  if cdx ≤ 1 then 1
  else
    match rOpt with
    | none => cdx
    | some e =>
        let targets := (List.range cdx).map fun cr => e.eval 0 0 0 cr
        if targets.any (· ≥ cdx) then cdx
        else
          (List.range cdx).foldl (fun mx r => max mx (targets.filter (· == r)).length) 1

/-- Pointer provenance tracked purely inside Lean 4 while deriving `CfgOp`s from `MirFunc`. -/
inductive CfgPtrOrigin where
  /-- Local CTA `SharedArray` `sharedId`. -/
  | shared (sharedId : Nat)
  /-- Peer-CTA Distributed Shared Memory `SharedArray` `sharedId` (`map_shared_rank`). -/
  | dsmem (sharedId : Nat)
  /-- Peer-CTA `Barrier` address mapped via `map_shared_rank(_, rankExpr)` (`mbarrier_arrive_cluster`). -/
  | peerBar (rankOpt : Option IdxExpr)
  /-- Global slice / `DisjointSlice` pointer. -/
  | global
  deriving Repr, BEq, DecidableEq

/-- Step one basic block's local + persistent `Assoc16` CFG maps and emit ordered `List CfgOp`. -/
def stepBlockCfgMaps16 (f : MirFunc) (hasPdl hasRelaxedArr : Bool) (isLocal : Nat → Bool)
    (hdrEntryConsts hdrRoots : Assoc16 Nat)
    (gC gM gCopy : Assoc16 Nat)
    (gPO : Assoc16 CfgPtrOrigin)
    (gCE : Assoc16 IdxExpr)
    (gCG : Assoc16 GuardExpr)
    (gMB : Assoc16 (Nat × Bool × MbarWaitKind × Bool × Bool × Nat))
    (gPM : Assoc16 Bool)
    (gUK : Assoc16 (Nat × Bool))
    (gCV : NatSet16)
    (stmts : List Stmt) :
    (List (Nat × CfgPtrOrigin) × List (Nat × IdxExpr) × List (Nat × GuardExpr) ×
     List (Nat × (Nat × Bool × MbarWaitKind × Bool × Bool × Nat)) × List (Nat × Bool) ×
     List (Nat × (Nat × Bool)) × List Nat) ×
    (Assoc16 CfgPtrOrigin × Assoc16 IdxExpr × Assoc16 GuardExpr ×
     Assoc16 (Nat × Bool × MbarWaitKind × Bool × Bool × Nat) × Assoc16 Bool ×
     Assoc16 (Nat × Bool) × NatSet16) ×
    List CfgOp :=
  let rootOf := fun (lCp : List (Nat × Nat)) (v0 : Nat) =>
    let v1 := ((assocLookup v0 lCp).orElse fun _ => gCopy.lookup v0).getD v0
    let v2 := ((assocLookup v1 lCp).orElse fun _ => gCopy.lookup v1).getD v1
    let r1 := (hdrRoots.lookup v2).getD v2
    let r2 := ((assocLookup r1 lCp).orElse fun _ => gCopy.lookup r1).getD r1
    (hdrRoots.lookup r2).getD r2
  let (locOut, gOut, opsRev) := stmts.foldl
    (fun ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), opsR) st =>
      let lkC := fun k => (assocLookup k lC).orElse fun _ => gC.lookup k
      let lkM := fun k => (assocLookup k lM).orElse fun _ => gM.lookup k
      let lkPO := fun k => (assocLookup k lPO).orElse fun _ => gp.lookup k
      let lkCE := fun k => (assocLookup k lCE).orElse fun _ => gce.lookup k
      let lkCG := fun k => (assocLookup k lCG).orElse fun _ => gcg.lookup k
      let lkMB := fun k => (assocLookup k lMB).orElse fun _ => gmb.lookup k
      let lkPM := fun k => (assocLookup k lPM).orElse fun _ => gpm.lookup k
      let lkUK := fun k => (assocLookup k lUK).orElse fun _ => guk.lookup k
      let hasCV := fun k => lCV.contains k || gcv.contains k
      match st with
      | .assign dst rhs =>
          let memOps : List CfgOp := match rhs with
            | .load ptr _ =>
                match lkPO ptr with
                | some (.shared sid) => [.sharedRead sid]
                | some (.dsmem sid) => [.dsmemAccess sid]
                | some .global => if hasPdl then [.globalMemAccess] else []
                | _ => []
            | .loadTmemBase ptr _ _ =>
                match lkPO ptr with
                | some (.shared sid) => [.sharedRead sid]
                | _ => []
            | .atomicOp isW _ ptr _ _ =>
                match lkPO ptr with
                | some (.shared sid) => [if isW then .sharedWrite sid else .sharedRead sid]
                | some (.dsmem sid) => [.dsmemAccess sid]
                | some .global => if hasPdl then [.globalMemAccess] else []
                | _ => []
            | _ => []
          let cOpt : Option Nat := match rhs with
            | .constInt w v => some (fastWordMod w v)
            | .copy s => lkC s
            | .intCast dw s => (lkC s).map (fastWordMod dw)
            | .binOp op w l r =>
                match lkC l, lkC r with
                | some cl, some cr => some (fastEvalBinOp op w cl cr)
                | _, _ => none
            | _ => none
          let mOpt : Option Nat := match cOpt with
            | some c => some c
            | none =>
                match rhs with
                | .sreg .clusterCtaidX => some (f.clusterDimX - 1)
                | .copy s => lkM s
                | .intCast dw s =>
                    match lkM s with
                    | some ub =>
                        let lim := fastPow2 dw
                        if dw == 0 || ub < lim then some ub else some (lim - 1)
                    | none => none
                | .binOp .shl w l r =>
                    match lkM l, lkM r with
                    | some ml, some mr => if mr ≤ 32 then some (fastWordMod w (ml * (2 ^ mr))) else none
                    | _, _ => none
                | .binOp .bitXor _ l r =>
                    match lkM l, lkC r with
                    | some ml, some cr => if isExactPow2 (ml + 1) && cr ≤ ml then some ml else none
                    | _, _ => none
                | .binOp .bitOr w l r =>
                    match lkM l, lkM r with
                    | some ml, some mr =>
                        let b := max ml mr
                        let p2 := if b == 0 then 1 else if b < 2 then 2 else if b < 4 then 4 else if b < 8 then 8 else if b < 16 then 16 else 65536
                        some (fastWordMod w (p2 - 1))
                    | _, _ => none
                | _ => none
          let pOpt : Option CfgPtrOrigin := match rhs with
            | .sharedBase sid => some (.shared sid)
            | .slicePtr _ => some .global
            | .copy s | .ptrOffset s _ => lkPO s
            | .mapSharedRank s rVar =>
                match lkPO s with
                | some (.shared sid) | some (.dsmem sid) => some (.dsmem sid)
                | _ => some (.peerBar (lkCE rVar))
            | .cvtaShared s | .tcgen05SmemDesc s _ _ _ _ _ => lkPO s
            | .binOp op _ l r =>
                match op with
                | .add | .bitOr | .bitAnd | .shl | .shr => (lkPO l).orElse fun _ => lkPO r
                | _ => none
            | _ => none
          let ceOpt : Option IdxExpr := match cOpt with
            | some c => some (.const c)
            | none =>
                match rhs with
                | .sreg .tidX => some .tx
                | .sreg .tidY => some .ty
                | .sreg .ntidX => some (.const f.blockDimX)
                | .sreg .ntidY => some (.const f.blockDimY)
                | .sreg .laneId =>
                    if f.blockDimY == 1 then some (.mod .tx 32)
                    else some (.mod (.add (.mul .ty (.const f.blockDimX)) .tx) 32)
                | .sreg .clusterCtaidX => some .clusterCtaidX
                | .copy s => lkCE s
                | .intCast dw s =>
                    match lkCE s with
                    | none => none
                    | some e =>
                        if 64 ≤ dw then some e
                        else
                          let lim := fastPow2 dw
                          if (e.exclusiveUpperBound f.blockDimX f.blockDimY).any (· ≤ lim)
                              || e.hasClusterRank then some e
                          else some (.mod e lim)
                | .binOp op w l r =>
                    let rawOpt : Option IdxExpr := match op with
                      | .add => match lkCE l, lkCE r with | some a, some b => some (.add a b) | _, _ => none
                      | .mul => match lkCE l, lkCE r with | some a, some b => some (.mul a b) | _, _ => none
                      | .div => match lkCE l, lkC r with | some a, some d => if 0 < d then some (.div a d) else none | _, _ => none
                      | .rem => match lkCE l, lkC r with | some a, some d => if 0 < d then some (.mod a d) else none | _, _ => none
                      | .shr => match lkCE l, lkC r with | some a, some sh => if sh ≤ 32 then some (.div a (2 ^ sh)) else none | _, _ => none
                      | .shl => match lkCE l, lkC r with | some a, some sh => if sh ≤ 32 then some (.mul a (.const (2 ^ sh))) else none | _, _ => none
                      | .bitXor => match lkCE l, lkCE r with | some a, some b => some (.bitXor a b) | _, _ => none
                      | .bitAnd =>
                          match lkCE l, lkC r with
                          | some a, some m => if isExactPow2 (m + 1) then some (.mod a (m + 1)) else none
                          | _, _ =>
                              match lkC l, lkCE r with
                              | some m, some a => if isExactPow2 (m + 1) then some (.mod a (m + 1)) else none
                              | _, _ => none
                      | _ => none
                    rawOpt.filter fun expr =>
                      decide (64 ≤ w) || expr.hasClusterRank ||
                      (expr.exclusiveUpperBound f.blockDimX f.blockDimY).any (· ≤ fastPow2 w)
                | _ => none
          let cgOpt : Option GuardExpr := match rhs with
            | .warpElectPred => some .warpElect
            | .copy s => lkCG s
            | .notBool s => (lkCG s).map GuardExpr.negate
            | .cmpOp op l r =>
                match lkCE l, lkCE r with
                | some el, some er =>
                    match op with
                    | .lt => some (.lt el er)
                    | .le => some (.lt el (.add er (.const 1)))
                    | .gt => some (.lt er el)
                    | .ge => some (.ge el er)
                    | .eq => some (.eq el er)
                    | .ne => some (.ne el er)
                | _, _ => none
            | _ => none
          let mbOpt : Option (Nat × Bool × MbarWaitKind × Bool × Bool × Nat) := match rhs with
            | .mbarTryWait barId slotVar parVar wk =>
                let litParOpt := lkC parVar
                let initParOpt := litParOpt.orElse fun _ => hdrEntryConsts.lookup parVar
                let isLit1 := litParOpt == some 1
                let sRoot := rootOf lCp slotVar
                let pRoot := rootOf lCp parVar
                let spKey := (sRoot + 1) * 65536 + (pRoot + 1)
                some (barId, initParOpt == some 1, mirWaitKindToCfg wk, false, isLit1, spKey)
            | .copy s => lkMB s
            | .notBool s => (lkMB s).map fun (b, inf, wk, inv, l1, k) => (b, inf, wk, !inv, l1, k)
            | _ => none
          let ukOpt : Option (Nat × Bool) := match rhs with
            | .copy s => lkUK s
            | .notBool s => (lkUK s).map fun (bk, inv) => (bk, !inv)
            | .cmpOp op l r =>
                let rl := rootOf lCp l
                let rr := match lkC r with | some c => 500000 + (c % 65536) | none => rootOf lCp r
                let mkK := fun kind => 1 + kind * 67108864 + (rl % 4096) * 1048576 + (rr % 1048576)
                match op with
                | .eq => some (mkK 1, false)
                | .ne => some (mkK 1, true)
                | .lt => some (mkK 2, false)
                | .ge => some (mkK 2, true)
                | .le => some (mkK 3, false)
                | .gt => some (mkK 3, true)
            | _ => none
          let pmOpt : Option Bool := match rhs with
            | .copy s => lkPM s
            | .notBool s => (lkPM s).map Bool.not
            | .cmpOp op l r =>
                match op, hdrEntryConsts.lookup l, lkC r, hdrEntryConsts.lookup r, lkC l with
                | .lt, some e0, some bnd, _, _ => if e0 < bnd then some false else none
                | .le, some e0, some bnd, _, _ => if e0 ≤ bnd then some false else none
                | .gt, _, _, some e0, some bnd => if e0 < bnd then some false else none
                | .ge, _, _, some e0, some bnd => if e0 ≤ bnd then some false else none
                | .ge, some e0, some bnd, _, _ => if e0 < bnd then some true else none
                | .gt, some e0, some bnd, _, _ => if e0 ≤ bnd then some true else none
                | .ne, some e0, some bnd, _, _ => if e0 < bnd then some false else none
                | .ne, _, _, some e0, some bnd => if e0 < bnd then some false else none
                | _, _, _, _, _ => none
            | _ => none
          let isCmpOrNot : Bool := match rhs with
            | .cmpOp .. => true
            | .copy s | .notBool s => hasCV s
            | _ => false
          let cpOpt : Option Nat := match rhs with
            | .copy s | .intCast _ s => some (rootOf lCp s)
            | _ => none
          let opsR' := memOps.foldl (fun a op => op :: a) opsR
          if isLocal dst then
            let lC' := match cOpt with | some c => assocSet dst c lC | none => assocErase dst lC
            let lM' := match mOpt with | some m => assocSet dst m lM | none => assocErase dst lM
            let lCp' := match cpOpt with | some r0 => assocSet dst r0 lCp | none => assocErase dst lCp
            let lPO' := match pOpt with | some p => assocSet dst p lPO | none => assocErase dst lPO
            let lCE' := match ceOpt with | some e => assocSet dst e lCE | none => assocErase dst lCE
            let lCG' := match cgOpt with | some g => assocSet dst g lCG | none => assocErase dst lCG
            let lMB' := match mbOpt with | some m => assocSet dst m lMB | none => assocErase dst lMB
            let lPM' := match pmOpt with | some p => assocSet dst p lPM | none => assocErase dst lPM
            let lUK' := match ukOpt with | some u => assocSet dst u lUK | none => assocErase dst lUK
            let lCV' := if isCmpOrNot then (if lCV.contains dst then lCV else dst :: lCV) else (if lCV.contains dst then lCV.filter (· != dst) else lCV)
            ((lC', lM', lCp', lPO', lCE', lCG', lMB', lPM', lUK', lCV'), (gp, gce, gcg, gmb, gpm, guk, gcv), opsR')
          else
            let gp' := match pOpt with | some p => gp.insert dst p | none => gp
            let gce' := match ceOpt with | some e => gce.insert dst e | none => gce
            let gcg' := match cgOpt with | some g => gcg.insert dst g | none => gcg
            let gmb' := match mbOpt with | some m => gmb.insert dst m | none => gmb
            let gpm' := match pmOpt with | some p => gpm.insert dst p | none => gpm
            let guk' := match ukOpt with | some u => guk.insert dst u | none => guk
            let gcv' := if isCmpOrNot then gcv.insert dst else gcv
            ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp', gce', gcg', gmb', gpm', guk', gcv'), opsR')
      | .store ptr _ isCpAsync =>
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [if isCpAsync then .cpAsyncIssue sid else .sharedWrite sid]
            | some (.dsmem sid) => [.dsmemAccess sid]
            | some .global => if hasPdl then [.globalMemAccess] else []
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .atomicStore _ ptr _ =>
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [.sharedWrite sid]
            | some (.dsmem sid) => [.dsmemAccess sid]
            | some .global => if hasPdl then [.globalMemAccess] else []
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .barrierSlotCheck _ | .assertCond _ _ | .clusterRankCheck _ =>
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), opsR)
      | .syncThreads =>
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), .syncThreads :: opsR)
      | .clusterSync fromWait =>
          let op : CfgOp := if fromWait then .clusterWait (!hasRelaxedArr) else .clusterSync
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op :: opsR)
      | .syncWarp maskOpt =>
          let full := match maskOpt with
            | none => true
            | some mv => ((lkC mv).getD 0) % 4294967296 == 4294967295
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.syncWarp full) :: opsR)
      | .tmaCopyS2G ptr =>
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [.tmaCopyS2G sid]
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .mbarArrive barId _ isRel isClust =>
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.mbarArrive barId isClust (!isRel)) :: opsR)
      | .mbarArriveExpectTx barId _ txVar isClust =>
          let tx := (lkM txVar).getD 0
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.mbarArriveExpectTx barId tx isClust) :: opsR)
      | .tmaCopyG2S ptr barId _ _ isCg2 isMc =>
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [.tmaCopyG2S sid barId isCg2 isMc]
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .clcTryCancel ptr barId _ isMc =>
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [.clcTryCancel sid barId isMc]
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .tmemAlloc ptr colsVar isCg2 isLit =>
          let cols := if isLit then colsVar else (lkC colsVar).getD 0
          let op : List CfgOp := match lkPO ptr with
            | some (.shared sid) => [.tmemAlloc sid cols isCg2]
            | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR)
      | .tmemDealloc _ colsVar isCg2 =>
          let cols := (lkC colsVar).getD 0
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.tmemDealloc cols isCg2) :: opsR)
      | .tcgen05Mma _ _ descVars isCg2 =>
          let sids := descVars.foldl (fun acc dv =>
            match lkPO dv with
            | some (.shared sid) => if acc.contains sid then acc else acc ++ [sid]
            | _ => acc) []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.tmemAsyncIssue sids isCg2) :: opsR)
      | .tcgen05Cp _ descVar _ _ isCg2 =>
          let sids := match lkPO descVar with | some (.shared sid) => [sid] | _ => []
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.tmemAsyncIssue sids isCg2) :: opsR)
      | .tcgen05Ld ldId _ _ _ =>
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), (.tmemLoad ldId) :: opsR)
      | .smemDescRead _ _ | .tmemAccess _ _ _ _ =>
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), opsR)
      | .cfgNote note =>
          let op : List CfgOp := match note with
            | .mbarInit barId countVar => [.mbarInit barId ((lkC countVar).getD 0)]
            | .mbarInval barId => [.mbarInval barId]
            | .proxyFenceAsyncShared => [.proxyFenceAsyncShared]
            | .tmaCommitGroup => [.tmaBulkCommitGroup]
            | .tmaWaitGroupRead mpVar => [.tmaBulkWaitGroupRead ((lkC mpVar).getD 999999)]
            | .gridDepWait => [.gridDepWait]
            | .gridDepTrigger => [.gridDepTrigger]
            | .unverifiedGlobalAccess => if hasPdl then [.globalMemAccess] else []
            | .tmemRelinquishPermit isCg2 => [.tmemRelinquishPermit isCg2]
            | .tmemCommit barId isCg2 isMc => [.tmemCommit barId isCg2 isMc]
            | .tmemLoadWait => [.tmemLoadWait]
            | .tmemLoadUse ldId => [.tmemLoadUse ldId]
            | .tmemStore drainsLoads => [.tmemStore drainsLoads]
            | .tmemStoreWait retIds => [.tmemStoreWait retIds]
            | .tmemFenceBeforeSync => [.tmemFenceBeforeSync]
            | .tmemFenceAfterSync => [.tmemFenceAfterSync]
            | .warpVoteSync maskVar =>
                if ((lkC maskVar).getD 0) % 4294967296 == 4294967295 then [.warpSyncFull] else []
            | .clusterArrive isRel => [.clusterArrive isRel]
            | .clusterWait => [.clusterWait (!hasRelaxedArr)]
            | .warpElect maskVar =>
                [.warpElect (((lkC maskVar).getD 0) % 4294967296 == 4294967295)]
            | .namedBarrier barId countVar aligned =>
                [.namedBarrier barId ((lkC countVar).getD 0) aligned]
            | .multicastMask maskVar =>
                let mBound := match lkM maskVar with
                  | some m => m
                  | none =>
                      match lkCE maskVar with
                      | some expr =>
                          (List.range (max 1 f.clusterDimX)).foldl
                            (fun mx cr => max mx (expr.eval 0 0 0 cr)) 0
                      | none => 18446744073709551615
                [.multicastMaskCheck mBound]
            | .mbarClusterAddr barId addrVar =>
                if f.clusterDimX ≤ 1 then []
                else
                  let rOpt := match lkPO addrVar with | some (.peerBar ro) => ro | _ => none
                  [.mbarClusterFanIn barId (maxPeerFanIn f.clusterDimX rOpt)]
            | .cpAsyncCommitGroup => [.cpAsyncCommitGroup]
            | .cpAsyncWaitGroup mpVar => [.cpAsyncWaitGroup ((lkC mpVar).getD 999999)]
          ((lC, lM, lCp, lPO, lCE, lCG, lMB, lPM, lUK, lCV), (gp, gce, gcg, gmb, gpm, guk, gcv), op.foldl (fun a x => x :: a) opsR))
    (([], [], [], [], [], [], [], [], [], []), (gPO, gCE, gCG, gMB, gPM, gUK, gCV), [])
  let (_, _, _, lPO, lCE, lCG, lMB, lPM, lUK, lCV) := locOut
  ((lPO, lCE, lCG, lMB, lPM, lUK, lCV), gOut, opsRev.reverse)

/-- Strip empty `.always` trampolines (preserving `PosLoopExit` body blocks), collapse empty
    reconverging diamonds to full fixed point (`fixLoop (n + 2)` with `O(1)` `Assoc16` hop lookup),
    and BFS-compact reachable blocks `0..K-1`. -/
def compactControlFlowCfg (cfg : ControlFlowCfg) : ControlFlowCfg :=
  let n := cfg.blocks.length
  if n == 0 then cfg
  else
    let protectedSet : NatSet16 := cfg.blocks.foldl (fun acc blk =>
      blk.succs.foldl (fun a (c, _) =>
        match c with
        | .posLoopExit bodyBlk => a.insert bodyBlk
        | _ => a) acc) NatSet16.empty
    let mkHopMap := fun (blocks : List CfgBlock) =>
      let (m, anyHop) := blocks.zipIdx.foldl (fun (acc, anyH) (blk, u) =>
        if protectedSet.contains u then (acc, anyH)
        else
          match blk.ops, blk.isReturn, blk.succs with
          | [], false, [(.always, next)] =>
              if next != u && next < n then (acc.insert u next, true) else (acc, anyH)
          | _, _, _ => (acc, anyH)) (Assoc16.empty, false)
      (m, anyHop)
    let resolveWith := fun (hopMap : Assoc16 Nat) (u0 : Nat) =>
      let rec hop : Nat → Nat → Nat
        | 0, u => u
        | fuel + 1, u =>
            match hopMap.lookup u with
            | some next => hop fuel next
            | none => u
      hop n u0
    let isSpecialEdge := fun (c : BranchCond) =>
      match c with
      | .mbarReady .. | .mbarSpin _ | .posLoopExit _ => true
      | _ => false
    -- Only track `changed` on blocks NOT already dead trampolines (`hopMap.lookup u` is `none`)
    -- AND merge straight-line single-predecessor `.always` chains (`u -> next` with `inDeg[next] == 1`)
    -- so `fixLoop` compacts 376-block kernels down to ~35 CFG blocks in ~5-10 passes!
    let rec fixLoop : Nat → List CfgBlock → List CfgBlock
      | 0, blks => blks
      | fuel + 1, blks =>
          let (hopMap, hasHops) := mkHopMap blks
          let (step1Rev, chg1) := blks.zipIdx.foldl (fun (acc, chg) (blk, u) =>
            let succs1 := if !hasHops then blk.succs else blk.succs.map fun (c, dst) => (c, resolveWith hopMap dst)
            let moved := hasHops && (hopMap.lookup u).isNone && blk.succs != succs1
            let (succs2, cvOpt2, collapsed) := match succs1 with
              | [(c0, d0), (c1, d1)] =>
                  if d0 == d1 && !isSpecialEdge c0 && !isSpecialEdge c1 then
                    ([(.always, d0)], none, true)
                  else (succs1, blk.condVarOpt, false)
              | _ => (succs1, blk.condVarOpt, false)
            ({ blk with succs := succs2, condVarOpt := cvOpt2 } :: acc, chg || moved || collapsed)) ([], false)
          let step1 := step1Rev.reverse
          -- Count exact incoming edges in `step1` (`0` and `protectedSet` start at `2` so they are never wiped):
          let initDeg := protectedSet.toList.foldl (fun acc b => acc.insert b 2) (Assoc16.empty.insert 0 2)
          let inDeg := step1.foldl (fun acc blk =>
            blk.succs.foldl (fun a (_, d) => a.insert d (((a.lookup d).getD 0) + 1)) acc) initDeg
          let s1Map := step1.zipIdx.foldl (fun acc (b, i) => acc.insert i b) Assoc16.empty
          let (_, wipedSet, step2Rev, chg2) := step1.zipIdx.foldl (fun (busySet, wSet, acc, chg) (blk, u) =>
            if wSet.contains u then
              (busySet, wSet, {} :: acc, chg)
            else
              match blk.isReturn, blk.succs with
              | false, [(.always, next)] =>
                  if next != u && next < n && !busySet.contains u && !busySet.contains next &&
                     !protectedSet.contains next &&
                     inDeg.lookup next == some 1 && (((inDeg.lookup u).getD 0) ≥ 1) then
                    let nb := (s1Map.lookup next).getD {}
                    let mergedBlk : CfgBlock :=
                      { ops := blk.ops ++ nb.ops, succs := nb.succs, condVarOpt := nb.condVarOpt, isReturn := nb.isReturn }
                    ((busySet.insert u).insert next, wSet.insert next, mergedBlk :: acc, true)
                  else (busySet, wSet, blk :: acc, chg)
              | _, _ => (busySet, wSet, blk :: acc, chg)) (NatSet16.empty, NatSet16.empty, [], false)
          let step3 := if !chg2 then step1 else
            step2Rev.reverse.zipIdx.map fun (blk, u) =>
              if wipedSet.contains u then {} else blk
          if !chg1 && !chg2 then blks else fixLoop fuel step3
    let simplified := fixLoop (n + 2) cfg.blocks
    let (finalHops, _) := mkHopMap simplified
    let simpMap : Assoc16 CfgBlock := simplified.zipIdx.foldl (fun acc (b, i) => acc.insert i b) Assoc16.empty
    let entry := resolveWith finalHops 0
    let rec bfsOrder : Nat → List Nat → NatSet16 → List Nat → List Nat
      | 0, _, _, visRev => visRev.reverse
      | _ + 1, [], _, visRev => visRev.reverse
      | fuel + 1, u :: qRest, visSet, visRev =>
          if Nat.ble n u || visSet.contains u then bfsOrder fuel qRest visSet visRev
          else
            let blk := (simpMap.lookup u).getD {}
            let dsts := (blk.succs.map Prod.snd).filter fun d => !visSet.contains d && d != u
            bfsOrder fuel (qRest ++ dsts) (visSet.insert u) (u :: visRev)
    let reachOrder := bfsOrder (n * 2 + 2) [entry] NatSet16.empty []
    let oldToNew : Assoc16 Nat := reachOrder.zipIdx.foldl (fun acc (o, nw) => acc.insert o nw) Assoc16.empty
    let newBlocks := reachOrder.map fun oldIdx =>
      let blk := (simpMap.lookup oldIdx).getD {}
      let succs' := blk.succs.filterMap fun (cond, dst) =>
        match oldToNew.lookup dst with
        | none => none
        | some newDst =>
            let cond' := match cond with
              | .posLoopExit bodyBlk =>
                  let tgt := resolveWith finalHops bodyBlk
                  .posLoopExit ((oldToNew.lookup tgt).getD bodyBlk)
              | other => other
            some (cond', newDst)
      { blk with succs := succs' }
    { cfg with blocks := newBlocks }

/-- Lightweight 2-pass constant & upper-bound scan for `deriveControlFlowCfg`
    (skips `idesc` / `ptr` / `tma` decoding that `stepBlockStatic16` performs for `MirStaticSummary`). -/
def computeCfgConstMax (f : MirFunc) (isLocal : Nat → Bool)
    (nonEntryArgs : List Nat) (allEdges : List (Nat × Nat × Nat × Nat × Nat × Nat)) :
    List (List (Nat × Nat)) × Assoc16 Nat × Assoc16 Nat :=
  let stepCM := fun (stmts : List Stmt) ((gc, gm) : Assoc16 Nat × Assoc16 Nat) =>
    stmts.foldl (fun ((cm, mm), (gC, gM)) (st : Stmt) =>
      match st with
      | .assign dst rhs =>
          let lkC := fun k => (assocLookup k cm).orElse fun _ => gC.lookup k
          let lkM := fun k => (assocLookup k mm).orElse fun _ => gM.lookup k
          let cOpt : Option Nat := match rhs with
            | .constInt w v => some (fastWordMod w v)
            | .copy s => lkC s
            | .intCast dw s => (lkC s).map (fastWordMod dw)
            | .binOp op w l r => match lkC l, lkC r with | some cl, some cr => some (fastEvalBinOp op w cl cr) | _, _ => none
            | _ => none
          let mOpt : Option Nat := match cOpt with
            | some c => some c
            | none => match rhs with
              | .sreg .clusterCtaidX => some (f.clusterDimX - 1)
              | .copy s => lkM s
              | .intCast dw s => match lkM s with | some ub => let lim := fastPow2 dw; if dw == 0 || ub < lim then some ub else some (lim - 1) | none => none
              | .binOp .shl w l r =>
                  match lkM l, lkM r with
                  | some ml, some mr => if mr ≤ 32 then some (fastWordMod w (ml * (2 ^ mr))) else none
                  | _, _ => none
              | .binOp .bitXor _ l r =>
                  match lkM l, lkC r with
                  | some ml, some cr => if isExactPow2 (ml + 1) && cr ≤ ml then some ml else none
                  | _, _ => none
              | .binOp .bitOr w l r =>
                  match lkM l, lkM r with
                  | some ml, some mr =>
                      let b := max ml mr
                      let p2 := if b == 0 then 1 else if b < 2 then 2 else if b < 4 then 4 else if b < 8 then 8 else if b < 16 then 16 else 65536
                      some (fastWordMod w (p2 - 1))
                  | _, _ => none
              | _ => none
          if isLocal dst then
            ((match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm,
              match mOpt with | some m => assocSet dst m mm | none => assocErase dst mm), (gC, gM))
          else
            ((cm, mm), (match cOpt with | some c => gC.insert dst c | none => gC,
                        match mOpt with | some m => gM.insert dst m | none => gM))
      | _ => ((cm, mm), (gC, gM))) ((([] : List (Nat × Nat)), ([] : List (Nat × Nat))), (gc, gm))
  let runCM := fun (seed : Assoc16 Nat × Assoc16 Nat) =>
    let (locsRev, gf) := f.blocks.foldl (fun (ls, gCur) blk =>
      let ((lc, lm), gNext) := stepCM blk.stmts gCur
      ((lc, lm) :: ls, gNext)) (([] : List (List (Nat × Nat) × List (Nat × Nat))), seed)
    (locsRev.reverse, gf)
  let (locs0, g0) := runCM (Assoc16.empty, Assoc16.empty)
  if nonEntryArgs.isEmpty then (locs0.map Prod.fst, g0.1, g0.2)
  else
    let locMap0 : Assoc16 (List (Nat × Nat) × List (Nat × Nat)) :=
      locs0.zipIdx.foldl (fun acc (lm, b) => acc.insert b lm) Assoc16.empty
    let lkCAt := fun b v => (assocLookup v ((locMap0.lookup b).getD ([], [])).1).orElse fun _ => g0.1.lookup v
    let lkMAt := fun b v => (assocLookup v ((locMap0.lookup b).getD ([], [])).2).orElse fun _ => g0.2.lookup v
    let argC := nonEntryArgs.filterMap fun aid =>
      let inEdges := allEdges.filter fun e => e.2.2.1 == aid
      match inEdges with
      | [] => none
      | e0 :: rest => match lkCAt e0.2.2.2.1 e0.2.2.2.2.2 with
        | none => none
        | some c0 => if rest.all (fun e => lkCAt e.2.2.2.1 e.2.2.2.2.2 == some c0) then some (aid, c0) else none
    let argM := nonEntryArgs.filterMap fun aid =>
      let inEdges := allEdges.filter fun e => e.2.2.1 == aid
      if inEdges.isEmpty then none
      else
        let vals := inEdges.filterMap fun e => lkMAt e.2.2.2.1 e.2.2.2.2.2
        if vals.length == inEdges.length then some (aid, vals.foldl max 0) else none
    if argC.isEmpty && argM.isEmpty then (locs0.map Prod.fst, g0.1, g0.2)
    else
      let (locs1, g1) := runCM (Assoc16.ofList argC, Assoc16.ofList argM)
      (locs1.map Prod.fst, g1.1, g1.2)

/-- Derive a kernel's compacted `ControlFlowCfg` purely inside Lean 4 from `f : MirFunc`
    and certified `(uniConds, warpUniConds)` condition lists (`zero` exporter hints). -/
def deriveControlFlowCfg (f : MirFunc) (uniConds warpUniConds : List Nat) : ControlFlowCfg :=
  let (argSet, mLoc) := collectArgAndMultiSets f
  let isLocal := fun dst => mLoc.contains dst || argSet.contains dst
  let nonEntryArgs := (f.blocks.drop 1).flatMap fun blk => blk.args.map BlockArg.varId
  let hasLoopHdr := f.blocks.any BasicBlock.isLoopHeader
  let allEdges := if nonEntryArgs.isEmpty && !hasLoopHdr then [] else collectAllArgEdges f
  let (locCs, gConstMap, gMaxMap) := computeCfgConstMax f isLocal nonEntryArgs allEdges
  let hdrEntryConsts : Assoc16 Nat :=
    if !hasLoopHdr then Assoc16.empty
    else
      let locCMap : Assoc16 (List (Nat × Nat)) :=
        locCs.zipIdx.foldl (fun acc (lc, b) => acc.insert b lc) Assoc16.empty
      let lkExitC := fun b v => (assocLookup v ((locCMap.lookup b).getD [])).orElse fun _ => gConstMap.lookup v
      let pairs := f.blocks.zipIdx.flatMap fun (blk, hdr) =>
        if !blk.isLoopHeader then []
        else
          blk.args.filterMap fun fa =>
            let fwd := allEdges.filter fun e => e.1 == hdr && e.2.2.1 == fa.varId && e.2.2.2.1 < hdr
            match fwd with
            | [] => none
            | e0 :: rest =>
                match lkExitC e0.2.2.2.1 e0.2.2.2.2.2 with
                | none => none
                | some c0 =>
                    if rest.all (fun e => lkExitC e.2.2.2.1 e.2.2.2.2.2 == some c0)
                    then some (fa.varId, c0) else none
      Assoc16.ofList pairs
  let initPOList : List (Nat × CfgPtrOrigin) := f.params.zipIdx.filterMap fun (pk, idx) =>
    match pk, (f.blockAt 0).args[idx]? with
    | .slice _, some ba | .disjointSlice, some ba => some (ba.varId, .global)
    | _, _ => none
  let hasPdl := f.blocks.any fun blk => blk.stmts.any fun
    | .cfgNote .gridDepWait | .cfgNote .gridDepTrigger => true
    | _ => false
  let hasRelaxedArr := f.blocks.any fun blk => blk.stmts.any fun
    | .cfgNote (.clusterArrive true) => true
    | _ => false
  let gCopy : Assoc16 Nat := f.blocks.foldl (fun acc blk =>
    blk.stmts.foldl (fun a st =>
      match st with
      | .assign dst (.copy s) | .assign dst (.intCast _ s) =>
          if isLocal dst then a else a.insert dst s
      | _ => a) acc) Assoc16.empty
  let hdrRoots : Assoc16 Nat :=
    if !hasLoopHdr then Assoc16.empty
    else
      let rPairs := f.blocks.zipIdx.flatMap fun (blk, hdr) =>
        if !blk.isLoopHeader then []
        else
          blk.args.filterMap fun fa =>
            let fwd := allEdges.filter fun e => e.1 == hdr && e.2.2.1 == fa.varId && e.2.2.2.1 < hdr
            match fwd with
            | [e0] => some (fa.varId, (gCopy.lookup e0.2.2.2.2.2).getD e0.2.2.2.2.2)
            | _ => none
      Assoc16.ofList rPairs
  let runCfgPass := fun (argPO : List (Nat × CfgPtrOrigin)) (argCE : List (Nat × IdxExpr)) =>
    let gPO0 := Assoc16.ofList (initPOList ++ argPO)
    let gCE0 := Assoc16.ofList argCE
    let (resRev, gFinal) := f.blocks.foldl (fun (outs, (gp, gce, gcg, gmb, gpm, guk, gcv)) blk =>
      let (locOut, gNext, ops) :=
        stepBlockCfgMaps16 f hasPdl hasRelaxedArr isLocal hdrEntryConsts hdrRoots gConstMap gMaxMap gCopy gp gce gcg gmb gpm guk gcv blk.stmts
      ((locOut, ops) :: outs, gNext))
      ([], (gPO0, gCE0, Assoc16.empty, Assoc16.empty, Assoc16.empty, Assoc16.empty, NatSet16.empty))
    (resRev.reverse, gFinal)
  let (pass0, g0) := runCfgPass [] []
  let (finalPerBlk, gFinal) :=
    if nonEntryArgs.isEmpty then (pass0, g0)
    else
      let locMap0 := pass0.zipIdx.foldl (fun acc ((loc, _), b) => acc.insert b loc) Assoc16.empty
      let dfltLoc := ([], [], [], [], [], [], [])
      let lkPOAt := fun b v => (assocLookup v ((locMap0.lookup b).getD dfltLoc).1).orElse fun _ => g0.1.lookup v
      let lkCEAt := fun b v => (assocLookup v ((locMap0.lookup b).getD dfltLoc).2.1).orElse fun _ => g0.2.1.lookup v
      let aPO1 := nonEntryArgs.filterMap fun aid =>
        let inEdges := allEdges.filter fun e => e.2.2.1 == aid
        match inEdges with
        | [] => none
        | e0 :: rest =>
            match lkPOAt e0.2.2.2.1 e0.2.2.2.2.2 with
            | none => none
            | some p0 =>
                if rest.all (fun e => lkPOAt e.2.2.2.1 e.2.2.2.2.2 == some p0) then some (aid, p0) else none
      let aCE1 := nonEntryArgs.filterMap fun aid =>
        let inEdges := allEdges.filter fun e => e.2.2.1 == aid
        match inEdges with
        | [] => none
        | e0 :: rest =>
            match lkCEAt e0.2.2.2.1 e0.2.2.2.2.2 with
            | none => none
            | some ce0 =>
                if rest.all (fun e => lkCEAt e.2.2.2.1 e.2.2.2.2.2 == some ce0) then some (aid, ce0) else none
      if aPO1.isEmpty && aCE1.isEmpty then (pass0, g0)
      else runCfgPass aPO1 aCE1
  let (_, _, gCG, gMB, gPM, gUK, gCV) := gFinal
  let uniSet := NatSet16.ofList uniConds
  let warpSet := NatSet16.ofList warpUniConds
  let hasTmem := f.blocks.any fun blk => blk.stmts.any fun | .tmemAlloc .. => true | _ => false
  let rawBlocks : List CfgBlock := (f.blocks.zip finalPerBlk).zipIdx.map fun ((blk, ((_, _, lCG, lMB, lPM, lUK, lCV), ops)), b) =>
    let lkCG := fun k => (assocLookup k lCG).orElse fun _ => gCG.lookup k
    let lkMB := fun k => (assocLookup k lMB).orElse fun _ => gMB.lookup k
    let lkPM := fun k => (assocLookup k lPM).orElse fun _ => gPM.lookup k
    let lkUK := fun k => (assocLookup k lUK).orElse fun _ => gUK.lookup k
    let hasCV := fun k => lCV.contains k || gCV.contains k
    match blk.term with
    | .ret => { ops := ops, isReturn := true }
    | .unreachable => { ops := ops }
    | .goto dst _ => { ops := ops, succs := [(.always, dst)] }
    | .condBr cond tBlk _ fBlk _ =>
        let isCyc := blk.isLoopHeader || decide (tBlk ≤ b) || decide (fBlk ≤ b)
        let (u0, u1) := match lkUK cond with
          | some (bk, false) => (bk * 2, bk * 2 + 1)
          | some (bk, true)  => (bk * 2 + 1, bk * 2)
          | none => (0, 0)
        let (c0, c1) : BranchCond × BranchCond :=
          match lkMB cond with
          | some (barId, initFree, wk, false, l1, k) => (.mbarReady barId initFree wk l1 k, .mbarSpin barId)
          | some (barId, initFree, wk, true, l1, k)  => (.mbarSpin barId, .mbarReady barId initFree wk l1 k)
          | none =>
              if blk.isLoopHeader && lkPM cond == some false && uniSet.contains cond then
                (.uniform 0, .posLoopExit tBlk)
              else if blk.isLoopHeader && lkPM cond == some true && uniSet.contains cond then
                (.posLoopExit fBlk, .uniform 0)
              else if isCyc && hasCV cond && uniSet.contains cond then
                (.uniform u0, .uniform u1)
              else
                match lkCG cond with
                | some g => (.coord g, .coord g.negate)
                | none =>
                    if uniSet.contains cond && (!hasTmem || isCyc) then
                      (.uniform u0, .uniform u1)
                    else if warpSet.contains cond then
                      (.warpUniform, .warpUniform)
                    else
                      (.unknown, .unknown)
        { ops := ops, condVarOpt := some cond, succs := [(c0, tBlk), (c1, fBlk)] }
  compactControlFlowCfg
    { blockDimX := f.blockDimX
    , blockDimY := f.blockDimY
    , clusterDimX := f.clusterDimX
    , numShared := f.sharedDecls.length
    , numBarriers := f.numBarriers
    , blocks := rawBlocks }

end CudaOxide.Mir.ControlFlow
