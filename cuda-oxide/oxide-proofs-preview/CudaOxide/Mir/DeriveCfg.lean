/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.ControlFlow
import CudaOxide.Mir.Program

/-!
# Pure Lean Derivation of `ControlFlowCfg` from `MirFunc` (`CudaOxide.Mir.DeriveCfg`)

Derives a kernel's compacted `ControlFlowCfg` (including `CfgOp` sequences,
intra-CTA `GuardExpr` coordinate guards, `mbarrier` `initFree` parity flags,
positive-trip `PosLoopExit` edges, and certified `.uniform` / `.warpUniform`
branch labels) directly from the 1-to-1 `MirFunc` inside Lean 4:

```text
  MirFunc (1-to-1 instructions) + certified (uniConds, warpUniConds)
        |
        +--> 1. Pointer provenance & constant/max maps (`PtrOrigin`, `hdrEntryConsts`)
        +--> 2. Intra-CTA coordinate expressions & guards (`IdxExpr`, `GuardExpr`)
        +--> 3. Raw `CfgBlock` extraction (`ops`, `BranchCond` edges)
        +--> 4. Trampoline & empty-diamond compaction (`compactControlFlowCfg`)
```
-/
namespace CudaOxide.Mir.ControlFlow
open CudaOxide.Mir.Program

/-- Convert `MirWaitKind` (`MirFunc`) into `MbarWaitKind` (`ControlFlowCfg`). -/
def mirWaitKindToCfg : MirWaitKind → MbarWaitKind
  | .ctaAcquire => .ctaAcquire
  | .clusterAcquire => .clusterAcquire
  | .clusterRelaxed => .clusterRelaxed

/-- Strict exclusive upper bound `U` (`self < U`) over all valid `(tx < bx, ty < by_)`. -/
def IdxExpr.exclusiveUpperBound (bx by_ : Nat) : IdxExpr → Option Nat
  | .tx => some bx
  | .ty => some by_
  | .clusterCtaidX => some 16
  | .loopVar => none
  | .const c => some (c + 1)
  | .mod _ m => if 0 < m then some m else none
  | .div inner d =>
      if 0 < d then
        (inner.exclusiveUpperBound bx by_).map fun ub =>
          if ub == 0 then 0 else (ub - 1) / d + 1
      else none
  | .add a b =>
      match a.exclusiveUpperBound bx by_, b.exclusiveUpperBound bx by_ with
      | some ua, some ub =>
          some (if ua == 0 || ub == 0 then 0 else (ua - 1) + (ub - 1) + 1)
      | _, _ => none
  | .mul a b =>
      match a.exclusiveUpperBound bx by_, b.exclusiveUpperBound bx by_ with
      | some ua, some ub =>
          some (if ua == 0 || ub == 0 then 0 else if ua == 1 || ub == 1 then 1 else (ua - 1) * (ub - 1) + 1)
      | _, _ => none

/-- Pointer address-space / buffer provenance tracked for `CfgOp` emission. -/
inductive CfgPtrOrigin where
  /-- Global slice pointer (`CfgOp.globalMemAccess`). -/
  | global
  /-- CTA-local `SharedArray` pointer (`sharedId`). -/
  | shared (sharedId : Nat)
  /-- Cross-CTA Distributed Shared Memory pointer (`cluster::map_shared_rank`). -/
  | dsmem (sharedId : Nat)
  /-- 64-bit `tcgen05` shared-memory matrix descriptor (`cvta_generic_to_shared_offset`). -/
  | smemDesc (sharedId : Nat)
  deriving Repr, BEq, DecidableEq

/-- True when `n > 0` is an exact power of two (`n &&& (n - 1) == 0`). -/
def isExactPow2 (n : Nat) : Bool :=
  decide (0 < n) && (n &&& (n - 1) == 0)

/-- Step block-local pointer provenance, coordinate `IdxExpr`s, `GuardExpr`s, `mbarTryWait` flags,
    and `PosLoopExit` flags sequentially across `stmts`. -/
def stepBlockCfgMaps (f : MirFunc) (hdrEntryConsts : List (Nat × Nat))
    (cMap mMap : List (Nat × Nat))
    (pOrig : List (Nat × CfgPtrOrigin))
    (cExprs : List (Nat × IdxExpr))
    (cGuards : List (Nat × GuardExpr))
    (mbarMap : List (Nat × (Nat × Bool × MbarWaitKind × Bool)))
    (posMap : List (Nat × Bool))
    (cmpVars : List Nat)
    (stmts : List Stmt) :
    List (Nat × Nat) × List (Nat × Nat) × List (Nat × CfgPtrOrigin) ×
    List (Nat × IdxExpr) × List (Nat × GuardExpr) ×
    List (Nat × (Nat × Bool × MbarWaitKind × Bool)) ×
    List (Nat × Bool) × List Nat × List CfgOp :=
  stmts.foldl (fun (cm, mm, po, ce, cg, mb, pm, cv, opsAcc) st =>
    match st with
    | .assign dst rhs =>
        let memOps : List CfgOp := match rhs with
          | .load ptr | .loadTmemBase ptr _ =>
              match assocLookup ptr po with
              | some (.shared sid) => [.sharedRead sid]
              | some (.dsmem sid) => [.dsmemAccess sid]
              | some .global => [.globalMemAccess]
              | _ => []
          | .atomicOp isW _ ptr _ _ =>
              match assocLookup ptr po with
              | some (.shared sid) => [.sharedRead sid] ++ (if isW then [.sharedWrite sid] else [])
              | some (.dsmem sid) => [.dsmemAccess sid]
              | some .global => [.globalMemAccess]
              | _ => []
          | _ => []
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
        let pOpt : Option CfgPtrOrigin := match rhs with
          | .slicePtr _ => some .global
          | .sharedBase sid => some (.shared sid)
          | .mapSharedRank ptr _ =>
              match assocLookup ptr po with
              | some (.shared sid) | some (.dsmem sid) => some (.dsmem sid)
              | _ => none
          | .cvtaShared ptr =>
              match assocLookup ptr po with
              | some (.shared sid) => some (.smemDesc sid)
              | _ => none
          | .copy s | .ptrOffset s _ | .intCast _ s => assocLookup s po
          | .binOp _ _ l r =>
              match assocLookup l po with
              | some (.smemDesc sid) => some (.smemDesc sid)
              | _ =>
                  match assocLookup r po with
                  | some (.smemDesc sid) => some (.smemDesc sid)
                  | _ => none
          | _ => none
        let ceOpt : Option IdxExpr := match rhs with
          | .sreg .tidX => some .tx
          | .sreg .tidY => some .ty
          | .sreg .clusterCtaidX => some .clusterCtaidX
          | .sreg .laneId =>
              if f.blockDimY == 1 then some (.mod .tx 32)
              else some (.mod (.add (.mul .ty (.const f.blockDimX)) .tx) 32)
          | .copy s => assocLookup s ce
          | .intCast dw s =>
              match assocLookup s ce with
              | none => none
              | some e =>
                  if 64 ≤ dw then some e
                  else
                    let lim := fastPow2 dw
                    if (e.exclusiveUpperBound f.blockDimX f.blockDimY).any (· ≤ lim) then some e
                    else some (.mod e lim)
          | .binOp op w l r =>
              let lcOpt := (assocLookup l ce).orElse fun _ => (assocLookup l cm).map IdxExpr.const
              let rcOpt := (assocLookup r ce).orElse fun _ => (assocLookup r cm).map IdxExpr.const
              let hasCoord := (assocLookup l ce).isSome || (assocLookup r ce).isSome
              let rawOpt : Option IdxExpr := match op with
                | .add => if hasCoord then match lcOpt, rcOpt with | some a, some b => some (.add a b) | _, _ => none else none
                | .mul => if hasCoord then match lcOpt, rcOpt with | some a, some b => some (.mul a b) | _, _ => none else none
                | .div => match assocLookup l ce, assocLookup r cm with | some a, some d => if 0 < d then some (.div a d) else none | _, _ => none
                | .rem => match assocLookup l ce, assocLookup r cm with | some a, some d => if 0 < d then some (.mod a d) else none | _, _ => none
                | .shr => match assocLookup l ce, assocLookup r cm with | some a, some sh => if sh ≤ 32 then some (.div a (2 ^ sh)) else none | _, _ => none
                | .shl => match assocLookup l ce, assocLookup r cm with | some a, some sh => if sh ≤ 32 then some (.mul a (.const (2 ^ sh))) else none | _, _ => none
                | .bitAnd =>
                    let pairOpt := match assocLookup l ce, assocLookup r cm with
                      | some a, some m => some (a, m)
                      | _, _ => match assocLookup r ce, assocLookup l cm with | some a, some m => some (a, m) | _, _ => none
                    match pairOpt with
                    | some (a, m) => if isExactPow2 (m + 1) then some (.mod a (m + 1)) else none
                    | none => none
                | _ => none
              rawOpt.filter fun expr =>
                decide (64 ≤ w) || (expr.exclusiveUpperBound f.blockDimX f.blockDimY).any (· ≤ fastPow2 w)
          | _ => none
        let cgOpt : Option GuardExpr := match rhs with
          | .copy s => assocLookup s cg
          | .notBool s => (assocLookup s cg).map GuardExpr.negate
          | .cmpOp op l r =>
              let lcOpt := (assocLookup l ce).orElse fun _ => (assocLookup l cm).map IdxExpr.const
              let rcOpt := (assocLookup r ce).orElse fun _ => (assocLookup r cm).map IdxExpr.const
              if (assocLookup l ce).isSome || (assocLookup r ce).isSome then
                match lcOpt, rcOpt with
                | some cl, some cr =>
                    some (match op with
                      | .lt => .lt cl cr | .ge => .ge cl cr
                      | .gt => .lt cr cl | .le => .ge cr cl
                      | .eq => .eq cl cr | .ne => .ne cl cr)
                | _, _ => none
              else none
          | _ => none
        let mbOpt : Option (Nat × Bool × MbarWaitKind × Bool) := match rhs with
          | .mbarTryWait barId _ pv wk =>
              let initFree := assocLookup pv cm == some 1 || assocLookup pv hdrEntryConsts == some 1
              some (barId, initFree, mirWaitKindToCfg wk, false)
          | .copy s => assocLookup s mb
          | .notBool s =>
              match assocLookup s mb with
              | some (b, inf, wk, neg) => some (b, inf, wk, !neg)
              | none => none
          | _ => none
        let posOpt : Option Bool := match rhs with
          | .cmpOp .lt l r =>
              match assocLookup l hdrEntryConsts, assocLookup r cm with
              | some cInit, some cBnd => if cInit < cBnd then some false else none
              | _, _ => none
          | .copy s => assocLookup s pm
          | .notBool s => (assocLookup s pm).map (!·)
          | _ => none
        let isCmpOrNot := match rhs with | .cmpOp .. | .notBool _ => true | .copy s => cv.contains s | _ => false
        let cm' := match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm
        let mm' := match mOpt with | some m => assocSet dst m mm | none => assocErase dst mm
        let po' := match pOpt with | some p => assocSet dst p po | none => assocErase dst po
        let ce' := match ceOpt with | some e => assocSet dst e ce | none => assocErase dst ce
        let cg' := match cgOpt with | some g => assocSet dst g cg | none => assocErase dst cg
        let mb' := match mbOpt with | some x => assocSet dst x mb | none => assocErase dst mb
        let pm' := match posOpt with | some x => assocSet dst x pm | none => assocErase dst pm
        let cv' := if isCmpOrNot then (if cv.contains dst then cv else dst :: cv) else (if cv.contains dst then cv.filter (· != dst) else cv)
        (cm', mm', po', ce', cg', mb', pm', cv', opsAcc ++ memOps)
    | .store ptr _ | .atomicStore _ ptr _ =>
        let op := match assocLookup ptr po with
          | some (.shared sid) => [.sharedWrite sid]
          | some (.dsmem sid) => [.dsmemAccess sid]
          | some .global => [.globalMemAccess]
          | _ => []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ op)
    | .syncThreads => (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.syncThreads])
    | .clusterSync => (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.clusterSync])
    | .syncWarp mvOpt =>
        let full := match mvOpt with
          | none => true
          | some mv => ((assocLookup mv cm).getD 0) % 4294967296 == 4294967295
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.syncWarp full])
    | .tmaCopyS2G ptr =>
        let op := match assocLookup ptr po with | some (.shared sid) => [.tmaCopyS2G sid] | _ => []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ op)
    | .mbarArrive barId _ isRel isCl =>
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.mbarArrive barId isCl (!isRel)])
    | .mbarArriveExpectTx barId _ txVar isCl =>
        let tx := (assocLookup txVar mm).getD 0
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.mbarArriveExpectTx barId tx isCl])
    | .tmaCopyG2S ptr barId _ _ isCg2 isMc =>
        let op := match assocLookup ptr po with
          | some (.shared sid) => [.tmaCopyG2S sid barId isCg2 isMc]
          | _ => []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ op)
    | .clcTryCancel ptr barId _ isMc =>
        let op := match assocLookup ptr po with
          | some (.shared sid) => [.clcTryCancel sid barId isMc]
          | _ => []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ op)
    | .tmemAlloc ptr colsVar isCg2 isLit =>
        let sid := match assocLookup ptr po with | some (.shared s) => s | _ => 0
        let cols := if isLit then colsVar else (assocLookup colsVar cm).getD 0
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.tmemAlloc sid cols isCg2])
    | .tmemDealloc _ colsVar isCg2 =>
        let cols := (assocLookup colsVar cm).getD 0
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.tmemDealloc cols isCg2])
    | .tcgen05Mma _ _ descVars isCg2 =>
        let smemIds := descVars.foldl (fun acc dv =>
          match assocLookup dv po with
          | some (.smemDesc sid) => if acc.contains sid then acc else acc ++ [sid]
          | _ => acc) []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.tmemAsyncIssue smemIds isCg2])
    | .tcgen05Cp _ dv _ _ isCg2 =>
        let smemIds := match assocLookup dv po with | some (.smemDesc sid) => [sid] | _ => []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.tmemAsyncIssue smemIds isCg2])
    | .tcgen05Ld ldId _ _ _ =>
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ [.tmemLoad ldId])
    | .cfgNote note =>
        let op : List CfgOp := match note with
          | .mbarInit barId cntVar => [.mbarInit barId ((assocLookup cntVar cm).getD 0)]
          | .mbarInval barId => [.mbarInval barId]
          | .proxyFenceAsyncShared => [.proxyFenceAsyncShared]
          | .tmaCommitGroup => [.tmaBulkCommitGroup]
          | .tmaWaitGroupRead mpVar => [.tmaBulkWaitGroupRead ((assocLookup mpVar cm).getD 999999)]
          | .gridDepWait => [.gridDepWait]
          | .gridDepTrigger => [.gridDepTrigger]
          | .unverifiedGlobalAccess => [.globalMemAccess]
          | .tmemRelinquishPermit isCg2 => [.tmemRelinquishPermit isCg2]
          | .tmemCommit barId isCg2 isMc => [.tmemCommit barId isCg2 isMc]
          | .tmemLoadWait => [.tmemLoadWait]
          | .tmemLoadUse ldId => [.tmemLoadUse ldId]
          | .tmemStoreWait => [.tmemStoreWait]
          | .tmemFenceBeforeSync => [.tmemFenceBeforeSync]
          | .tmemFenceAfterSync => [.tmemFenceAfterSync]
          | .warpVoteSync maskVar =>
              if ((assocLookup maskVar cm).getD 0) % 4294967296 == 4294967295 then [.warpSyncFull] else []
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc ++ op)
    | .barrierSlotCheck _ | .assertCond _ _ | .clusterRankCheck _ | .smemDescRead _ _ | .tmemAccess _ _ _ _ =>
        (cm, mm, po, ce, cg, mb, pm, cv, opsAcc))
    (cMap, mMap, pOrig, cExprs, cGuards, mbarMap, posMap, cmpVars, [])

/-- Strip empty `.always` trampolines (preserving `PosLoopExit` body blocks), collapse empty
    reconverging diamonds, and BFS-compact reachable blocks `0..K-1`. -/
def compactControlFlowCfg (cfg : ControlFlowCfg) : ControlFlowCfg :=
  let n := cfg.blocks.length
  if n == 0 then cfg
  else
    let protectedBlks : List Nat := cfg.blocks.foldl (fun acc blk =>
      blk.succs.foldl (fun a (c, _) =>
        match c with
        | .posLoopExit bodyBlk => if a.contains bodyBlk then a else bodyBlk :: a
        | _ => a) acc) []
    let mkHopMap := fun (blocks : List CfgBlock) =>
      blocks.zipIdx.filterMap fun (blk, u) =>
        if protectedBlks.contains u then none
        else
          match blk.ops, blk.isReturn, blk.succs with
          | [], false, [(.always, next)] => if next != u && next < n then some (u, next) else none
          | _, _, _ => none
    let resolveWith := fun (hopMap : List (Nat × Nat)) (u0 : Nat) =>
      let rec hop : Nat → Nat → Nat
        | 0, u => u
        | fuel + 1, u =>
            match assocLookup u hopMap with
            | some next => hop fuel next
            | none => u
      hop n u0
    let isSpecialEdge := fun (c : BranchCond) =>
      match c with
      | .mbarReady .. | .mbarSpin _ | .posLoopExit _ => true
      | _ => false
    let rec fixLoop : Nat → List CfgBlock → List CfgBlock
      | 0, blks => blks
      | fuel + 1, blks =>
          let hopMap := mkHopMap blks
          let (nextBlks, changed) := blks.foldr (fun blk (acc, chg) =>
            let succs1 := if hopMap.isEmpty then blk.succs else blk.succs.map fun (c, dst) => (c, resolveWith hopMap dst)
            let moved := !hopMap.isEmpty && blk.succs != succs1
            let (succs2, cvOpt2, collapsed) := match succs1 with
              | [(c0, d0), (c1, d1)] =>
                  if d0 == d1 && !isSpecialEdge c0 && !isSpecialEdge c1 then
                    ([(.always, d0)], none, true)
                  else (succs1, blk.condVarOpt, false)
              | _ => (succs1, blk.condVarOpt, false)
            ({ blk with succs := succs2, condVarOpt := cvOpt2 } :: acc, chg || moved || collapsed)) ([], false)
          if !changed then blks else fixLoop fuel nextBlks
    let simplified := fixLoop 4 cfg.blocks
    let finalHops := mkHopMap simplified
    let entry := resolveWith finalHops 0
    let rec bfsOrder : Nat → List Nat → NatSet16 → List Nat → List Nat
      | 0, _, _, visRev => visRev.reverse
      | _ + 1, [], _, visRev => visRev.reverse
      | fuel + 1, u :: qRest, visSet, visRev =>
          if Nat.ble n u || visSet.contains u then bfsOrder fuel qRest visSet visRev
          else
            let dsts := ((simplified.getD u {}).succs.map Prod.snd).filter fun d => !visSet.contains d && d != u
            bfsOrder fuel (qRest ++ dsts) (visSet.insert u) (u :: visRev)
    let reachOrder := bfsOrder (n * 2 + 2) [entry] NatSet16.empty []
    let oldToNew : List (Nat × Nat) := reachOrder.zipIdx
    let fullRemap : List (Nat × Nat) :=
      if protectedBlks.isEmpty then []
      else (List.range n).filterMap fun oldIdx =>
        let tgt := resolveWith finalHops oldIdx
        (assocLookup tgt oldToNew).map (oldIdx, ·)
    let newBlocks := reachOrder.map fun oldIdx =>
      let blk := simplified.getD oldIdx {}
      let succs' := blk.succs.filterMap fun (cond, dst) =>
        match assocLookup dst oldToNew with
        | none => none
        | some newDst =>
            let cond' := match cond with
              | .posLoopExit bodyBlk => .posLoopExit ((assocLookup bodyBlk fullRemap).getD bodyBlk)
              | other => other
            some (cond', newDst)
      { blk with succs := succs' }
    { cfg with blocks := newBlocks }

/-- Derive a kernel's compacted `ControlFlowCfg` purely inside Lean 4 from `f : MirFunc`
    and certified `(uniConds, warpUniConds)` condition lists (`zero` exporter hints). -/
def deriveControlFlowCfg (f : MirFunc) (uniConds warpUniConds : List Nat) : ControlFlowCfg :=
  let sum := computeMirStaticSummary f
  let multiSet := collectMultiOrArgVars f
  let nonEntryArgs := (f.blocks.drop 1).flatMap fun blk => blk.args.map BlockArg.varId
  let hasLoopHdr := f.blocks.any BasicBlock.isLoopHeader
  let allEdges := if nonEntryArgs.isEmpty && !hasLoopHdr then [] else collectAllArgEdges f
  let stripMulti {α : Type} (xs : List (Nat × α)) : List (Nat × α) :=
    xs.filter fun (k, _) => !multiSet.contains k
  -- Compute per-block exit constants only when loop headers exist:
  let hdrEntryConsts : List (Nat × Nat) :=
    if !hasLoopHdr then []
    else
      let constExits := f.blocks.map fun blk =>
        (stepBlockConstMax blk.stmts sum.seed.1 sum.seed.2.1 sum.seed.2.2.1 sum.seed.2.2.2.1 sum.seed.2.2.2.2).1
      f.blocks.zipIdx.flatMap fun (blk, hdr) =>
        if !blk.isLoopHeader then []
        else
          blk.args.filterMap fun fa =>
            let fwd := allEdges.filter fun e => e.1 == hdr && e.2.2.1 == fa.varId && e.2.2.2.1 < hdr
            match fwd with
            | [] => none
            | e0 :: rest =>
                match assocLookup e0.2.2.2.2.2 (constExits.getD e0.2.2.2.1 []) with
                | none => none
                | some c0 =>
                    if rest.all (fun e => assocLookup e.2.2.2.2.2 (constExits.getD e.2.2.2.1 []) == some c0)
                    then some (fa.varId, c0) else none
  let initPO : List (Nat × CfgPtrOrigin) := f.params.zipIdx.filterMap fun (pk, idx) =>
    match pk, (f.blockAt 0).args[idx]? with
    | .slice _, some ba | .disjointSlice, some ba => some (ba.varId, .global)
    | _, _ => none
  let runCfgPass := fun (argPO : List (Nat × CfgPtrOrigin)) (argCE : List (Nat × IdxExpr)) =>
    let seedPO := initPO ++ argPO
    let seedKeys := (seedPO.map Prod.fst ++ argCE.map Prod.fst).foldl NatSet16.insert NatSet16.empty
    let stripLocal {α : Type} (xs : List (Nat × α)) : List (Nat × α) :=
      xs.filter fun (k, _) => !multiSet.contains k || seedKeys.contains k
    let initAcc := (sum.seed.1, sum.seed.2.1, seedPO, argCE,
      ([] : List (Nat × GuardExpr)), ([] : List (Nat × (Nat × Bool × MbarWaitKind × Bool))),
      ([] : List (Nat × Bool)), ([] : List Nat))
    let (resRev, _) := f.blocks.foldl (fun (outs, sd) blk =>
      let loc := stepBlockCfgMaps f hdrEntryConsts sd.1 sd.2.1 sd.2.2.1 sd.2.2.2.1 sd.2.2.2.2.1 sd.2.2.2.2.2.1 sd.2.2.2.2.2.2.1 sd.2.2.2.2.2.2.2 blk.stmts
      let nextSd := (sum.seed.1, sum.seed.2.1,
        stripLocal loc.2.2.1,
        stripLocal loc.2.2.2.1,
        stripMulti loc.2.2.2.2.1,
        stripMulti loc.2.2.2.2.2.1,
        stripMulti loc.2.2.2.2.2.2.1,
        loc.2.2.2.2.2.2.2.1.filter fun v => !multiSet.contains v)
      (loc :: outs, nextSd)) ([], initAcc)
    resRev.reverse
  let pass0 := runCfgPass [] []
  let finalPerBlk :=
    if nonEntryArgs.isEmpty then pass0
    else
      let dflt := ([], [], [], [], [], [], [], [], [])
      let joinArgs := fun (perBlk : List (List (Nat × Nat) × List (Nat × Nat) × List (Nat × CfgPtrOrigin) ×
                                          List (Nat × IdxExpr) × List (Nat × GuardExpr) ×
                                          List (Nat × (Nat × Bool × MbarWaitKind × Bool)) ×
                                          List (Nat × Bool) × List Nat × List CfgOp)) =>
        let aPO := nonEntryArgs.filterMap fun aid =>
          let inEdges := allEdges.filter fun e => e.2.2.1 == aid
          match inEdges with
          | [] => none
          | e0 :: rest =>
              match assocLookup e0.2.2.2.2.2 (perBlk.getD e0.2.2.2.1 dflt).2.2.1 with
              | none => none
              | some p0 =>
                  if rest.all (fun e => assocLookup e.2.2.2.2.2 (perBlk.getD e.2.2.2.1 dflt).2.2.1 == some p0)
                  then some (aid, p0) else none
        let aCE := nonEntryArgs.filterMap fun aid =>
          let inEdges := allEdges.filter fun e => e.2.2.1 == aid
          match inEdges with
          | [] => none
          | e0 :: rest =>
              match assocLookup e0.2.2.2.2.2 (perBlk.getD e0.2.2.2.1 dflt).2.2.2.1 with
              | none => none
              | some ce0 =>
                  if rest.all (fun e => assocLookup e.2.2.2.2.2 (perBlk.getD e.2.2.2.1 dflt).2.2.2.1 == some ce0)
                  then some (aid, ce0) else none
        (aPO, aCE)
      let (aPO1, aCE1) := joinArgs pass0
      if aPO1.isEmpty && aCE1.isEmpty then pass0
      else runCfgPass aPO1 aCE1
  let hasTmem := f.blocks.any fun blk => blk.stmts.any fun | .tmemAlloc .. => true | _ => false
  let rawBlocks : List CfgBlock := (f.blocks.zip finalPerBlk).zipIdx.map fun ((blk, loc), b) =>
    let (_, _, _, _, cg, mb, pm, cv, ops) := loc
    match blk.term with
    | .ret => { ops := ops, isReturn := true }
    | .unreachable => { ops := ops }
    | .goto dst _ => { ops := ops, succs := [(.always, dst)] }
    | .condBr cond tBlk _ fBlk _ =>
        let isCyc := blk.isLoopHeader || decide (tBlk ≤ b) || decide (fBlk ≤ b)
        let (c0, c1) : BranchCond × BranchCond :=
          match assocLookup cond mb with
          | some (barId, initFree, wk, false) => (.mbarReady barId initFree wk, .mbarSpin barId)
          | some (barId, initFree, wk, true)  => (.mbarSpin barId, .mbarReady barId initFree wk)
          | none =>
              if blk.isLoopHeader && assocLookup cond pm == some false && uniConds.contains cond then
                (.uniform, .posLoopExit tBlk)
              else if blk.isLoopHeader && assocLookup cond pm == some true && uniConds.contains cond then
                (.posLoopExit fBlk, .uniform)
              else if isCyc && cv.contains cond && uniConds.contains cond then
                (.uniform, .uniform)
              else
                match assocLookup cond cg with
                | some g => (.coord g, .coord g.negate)
                | none =>
                    if uniConds.contains cond && (!hasTmem || isCyc) then
                      (.uniform, .uniform)
                    else if warpUniConds.contains cond then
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
