/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.StaticSummary

/-!
# MIR Block Uniformity Primitives (`CudaOxide.Mir.Uniformity`)

Defines the small-step block-level CTA-uniformity (`allowWarpDiv = false`) and
1D warp-uniformity (`allowWarpDiv = true`) checkers over `MirFunc` statements.

Uses 16-bucket `NatSet16` / `Assoc16` containers internally so per-statement
uniformity stepping runs in `O(1)` inside Lean 4's kernel WHNF reducer even on
kernels with `250+` cross-block SSA variables and `350+` basic blocks.
-/
namespace CudaOxide.Mir.Program

/-- True when `n >= 32` is a power of two (`n &&& (n - 1) == 0`). -/
def isPow2AtLeast32 (n : Nat) : Bool :=
  decide (32 ≤ n) && (n &&& (n - 1) == 0)

/-- True when `rhs` produces a CTA-uniform (`allowWarpDiv = false`) or warp-uniform
    (`allowWarpDiv = true` on `f.blockDimY == 1`, allowing `tidX / 2^k` for `k >= 5`) value. -/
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
  | .tcgen05SmemDesc a lbo sbo base mode swz =>
      isUni a && isUni lbo && isUni sbo && isUni base && isUni mode && isUni swz
  | .load ptr _ => isRfPtr ptr && isUni ptr
  | .index1D | .coord2DU32 | .mbarTryWait _ _ _ _ | .loadTmemBase _ _ _ | .atomicOp _ _ _ _ _ | .opaqueUint _ _ | .warpElectPred | .opaqueVal => false

/-- Backward-compatible CTA-uniformity predicate (`allowWarpDiv = false`). -/
def Rhs.isCtaUni (f : MirFunc) (isUni isRfPtr : Nat → Bool) (rhs : Rhs) : Bool :=
  rhs.isUniWith false f (fun _ => false) (fun _ => none) isUni isRfPtr

/-- True when `rhs` produces a pointer into a race-free `SharedArray` (`sid ∈ f.raceFreeShared`). -/
def Rhs.isRfSmemPtr (f : MirFunc) (isRfPtr : Nat → Bool) : Rhs → Bool
  | .sharedBase sid => f.raceFreeShared.contains sid
  | .copy src | .ptrOffset src _ => isRfPtr src
  | _ => false

/-- Step `(ok, curUni, curRf)` sequentially across `stmts` under `allowWarpDiv` (`false` = CTA-uniform,
    `true` = warp-uniform on 1D blocks), returning `NatSet16` directly with zero `.toList` allocation! -/
def checkExecUniStmtsSet (allowWarpDiv : Bool) (f : MirFunc) (gUni gRf : NatSet16)
    (initTx : NatSet16) (initConsts : Assoc16 Nat)
    (curUni0 curRf0 : NatSet16) (stmts : List Stmt) : Bool × NatSet16 × NatSet16 :=
  let rec go (curTx : NatSet16) (lConst : List (Nat × Nat)) (curUni curRf : NatSet16) :
      List Stmt → Bool × NatSet16 × NatSet16
    | [] => (true, curUni, curRf)
    | stmt :: rest =>
        match stmt with
        | .assign dst rhs =>
            let lkC := fun k => (assocLookup k lConst).orElse fun _ => initConsts.lookup k
            let uOk := rhs.isUniWith allowWarpDiv f curTx.contains lkC curUni.contains curRf.contains
            let rOk := rhs.isRfSmemPtr f curRf.contains
            if (gUni.contains dst && !uOk) || (gRf.contains dst && !rOk) then
              (false, NatSet16.empty, NatSet16.empty)
            else
              let nextTx :=
                if !allowWarpDiv then curTx
                else
                  let txOk := match rhs with
                    | .sreg .tidX => true
                    | .copy s => curTx.contains s
                    | .intCast dw s => decide (16 ≤ dw) && curTx.contains s
                    | _ => false
                  if txOk then curTx.insert dst else curTx.erase dst
              let nextC :=
                if !allowWarpDiv then lConst
                else
                  let cOpt := match rhs with
                    | .constInt w v => some (fastWordMod w v)
                    | .copy s => lkC s
                    | .intCast dw s => (lkC s).map (fastWordMod dw)
                    | _ => none
                  match cOpt with | some c => assocSet dst c lConst | none => assocErase dst lConst
              let nextUni := if uOk then curUni.insert dst else curUni.erase dst
              let nextRf := if rOk then curRf.insert dst else curRf.erase dst
              go nextTx nextC nextUni nextRf rest
        | _ => go curTx lConst curUni curRf rest
  go initTx [] curUni0 curRf0 stmts

/-- List-level wrapper around `checkExecUniStmtsSet`. -/
def checkExecUniStmtsWith (allowWarpDiv : Bool) (f : MirFunc) (globalUni globalRf : List Nat)
    (initPureTx : List Nat) (initConsts : Assoc16 Nat)
    (curUni0 curRf0 : List Nat) (stmts : List Stmt) : Bool × List Nat × List Nat :=
  let (ok, uSet, rSet) := checkExecUniStmtsSet allowWarpDiv f
    (NatSet16.ofList globalUni) (NatSet16.ofList globalRf)
    (if allowWarpDiv then NatSet16.ofList initPureTx else NatSet16.empty) initConsts
    (NatSet16.ofList curUni0) (NatSet16.ofList curRf0) stmts
  (ok, uSet.toList, rSet.toList)

/-- Collect single-definition cross-block pure-`tidX` variables and integer constants in `f`
    in a single linear `O(stmts)` RPO pass using `NatSet16` / `Assoc16`. -/
def collectWarpUniSeeds (f : MirFunc) : List Nat × Assoc16 Nat :=
  let (argSet, mLoc) := collectArgAndMultiSets f
  let isLocal := fun dst => mLoc.contains dst || argSet.contains dst
  let (gTx, gC) := f.blocks.foldl (fun (pTx, cMap) blk =>
    let (_, _, nextGTx, nextGC) := blk.stmts.foldl (fun (lTx, lC, gt, gc) st =>
      match st with
      | .assign dst rhs =>
          let hasTx := fun k => lTx.contains k || gt.contains k
          let lkC := fun k => (assocLookup k lC).orElse fun _ => gc.lookup k
          let tOk := match rhs with
            | .sreg .tidX => true
            | .copy s => hasTx s
            | .intCast dw s => decide (16 ≤ dw) && hasTx s
            | _ => false
          let cOpt := match rhs with
            | .constInt w v => some (fastWordMod w v)
            | .copy s => lkC s
            | .intCast dw s => (lkC s).map (fastWordMod dw)
            | _ => none
          if isLocal dst then
            let lTx' := if tOk then (if lTx.contains dst then lTx else dst :: lTx) else (if lTx.contains dst then lTx.filter (· != dst) else lTx)
            let lC' := match cOpt with | some c => assocSet dst c lC | none => assocErase dst lC
            (lTx', lC', gt, gc)
          else
            let gt' := if tOk then gt.insert dst else gt
            let gc' := match cOpt with | some c => gc.insert dst c | none => gc
            (lTx, lC, gt', gc')
      | _ => (lTx, lC, gt, gc)) ([], [], pTx, cMap)
    (nextGTx, nextGC)) (NatSet16.empty, Assoc16.empty)
  (gTx.toList, gC)

/-- CTA-uniformity block checker (`allowWarpDiv = false`). -/
def checkExecUniStmts (f : MirFunc) (globalUni globalRf : List Nat)
    (curUni curRf : List Nat) (stmts : List Stmt) : Bool × List Nat × List Nat :=
  checkExecUniStmtsWith false f globalUni globalRf [] Assoc16.empty curUni curRf stmts

end CudaOxide.Mir.Program
