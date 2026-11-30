/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.Program.Syntax

/-!
# Static Constant, `idesc`, and `expect_tx` Summary (`CudaOxide.Mir.StaticSummary`)

Computes cross-block integer constants, upper bounds, Blackwell `tcgen05`
instruction-descriptor (`idesc`) tile shapes, and `mbarrier_arrive_expect_tx`
TMA byte spans purely inside Lean 4 from `MirFunc`.

## Note for Future Maintainers: Kernel-WHNF Computational Complexity

Functions invoked inside `:= rfl` proofs execute inside Lean 4's **uncompiled
C++ kernel WHNF reducer** (~`100x` slower than compiled native code, with every
intermediate closure retained in `m_whnf_cache`). Always obey four rules here:

```text
  AVOID IN KERNEL WHNF (`:= rfl`)               USE INSTEAD
  --------------------------------------------  --------------------------------------------
  1. `List.getD b` inside a `0..B` loop         Pattern-match / `List.zip` in linear `O(B)`
  2. Flat `List (Nat × α)` over 200+ SSA vars   `Assoc16 α` / `NatSet16` (`k % 16` buckets)
  3. `2 ^ 64` repeated multiplication           `fastPow2` / `fastWordMod` constant table
  4. Re-running full passes in N theorems       Single hoisted pass + `16`-block `rfl` chunks
```
-/
namespace CudaOxide.Mir.Program

/-- Decode a 32-bit Blackwell `tcgen05` instruction descriptor `idesc` (PTX ISA 9.7.18) into
    `(heightLanes, widthCols)` (`isCg2 = true` halves per-CTA `M` height when `mRaw >= 128`). -/
def decodeTcgen05Idesc (idesc : Nat) (isCg2 : Bool) : Option (Nat × Nat) :=
  if idesc < 256 then none
  else
    let nDim := ((idesc / 131072) % 64) * 8
    let mRaw := ((idesc / 16777216) % 32) * 16
    let mDim := if isCg2 && 128 ≤ mRaw then mRaw / 2 else mRaw
    if mDim == 0 || nDim == 0 then none else some (mDim, nDim)

/-- Look up key `k` in a small block-local association list `xs`. -/
def assocLookup {α : Type} (k : Nat) : List (Nat × α) → Option α
  | [] => none
  | (x, v) :: rest => if x == k then some v else assocLookup k rest

/-- Insert or overwrite `(k, v)` in a small block-local association list `xs`. -/
def assocSet {α : Type} (k : Nat) (v : α) (xs : List (Nat × α)) : List (Nat × α) :=
  match assocLookup k xs with
  | none => (k, v) :: xs
  | some _ => (k, v) :: xs.filter (fun p => p.1 != k)

/-- Remove any binding for `k` from a small block-local association list `xs`. -/
def assocErase {α : Type} (k : Nat) (xs : List (Nat × α)) : List (Nat × α) :=
  match assocLookup k xs with
  | none => xs
  | some _ => xs.filter (fun p => p.1 != k)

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

/-- Remove `v` from `NatSet16` (no-op when `v` is absent). -/
def NatSet16.erase (s : NatSet16) (v : Nat) : NatSet16 :=
  let b := v % 16
  let bucket := s.getD b []
  if bucket.contains v then s.set b (bucket.filter (· != v)) else s

/-- Build a `NatSet16` from a `List Nat`. -/
def NatSet16.ofList (xs : List Nat) : NatSet16 :=
  xs.foldl NatSet16.insert NatSet16.empty

/-- Flatten a `NatSet16` back into a duplicate-free `List Nat`. -/
def NatSet16.toList (s : NatSet16) : List Nat :=
  s.foldr List.append []

/-- 16-bucket association map from `Nat` keys to `α` values (`16x` shorter bucket scans in WHNF). -/
abbrev Assoc16 (α : Type) := List (List (Nat × α))

/-- Empty 16-bucket `Assoc16`. -/
def Assoc16.empty {α : Type} : Assoc16 α := List.replicate 16 []

/-- Look up key `k` in `Assoc16`. -/
def Assoc16.lookup {α : Type} (m : Assoc16 α) (k : Nat) : Option α :=
  assocLookup k (m.getD (k % 16) [])

/-- Insert or overwrite `(k, v)` in `Assoc16`. -/
def Assoc16.insert {α : Type} (m : Assoc16 α) (k : Nat) (v : α) : Assoc16 α :=
  let b := k % 16
  m.set b (assocSet k v (m.getD b []))

/-- Erase key `k` from `Assoc16` (no-op when `k` is absent). -/
def Assoc16.erase {α : Type} (m : Assoc16 α) (k : Nat) : Assoc16 α :=
  let b := k % 16
  let bucket := m.getD b []
  match assocLookup k bucket with
  | none => m
  | some _ => m.set b (bucket.filter (fun p => p.1 != k))

/-- Build an `Assoc16` from an association list `xs` (earlier entries take precedence). -/
def Assoc16.ofList {α : Type} (xs : List (Nat × α)) : Assoc16 α :=
  xs.foldr (fun (k, v) acc => acc.insert k v) Assoc16.empty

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

/-- Fast `evalBinOp` using `fastWordMod` / `fastPow2` for static constant folding in WHNF. -/
def fastEvalBinOp (op : BinOp) (width a b : Nat) : Nat :=
  match op with
  | .add => fastWordMod width (a + b)
  | .sub =>
      if b ≤ a then fastWordMod width (a - b)
      else
        let m := fastPow2 width
        fastWordMod width (m - ((b - a) % m))
  | .mul => fastWordMod width (a * b)
  | .div => a / b
  | .rem => a % b
  | .bitAnd => a &&& b
  | .bitOr => a ||| b
  | .bitXor => a ^^^ b
  | .shl => fastWordMod width (a * (2 ^ (b % max 1 width)))
  | .shr => a / (2 ^ (b % max 1 width))

/-- Compute `(argSet, multiAssignSet)` in a single linear `O(stmts)` pass over `f`. -/
def collectArgAndMultiSets (f : MirFunc) : NatSet16 × NatSet16 :=
  let argSet := f.blocks.foldl (fun acc blk =>
    blk.args.foldl (fun a ba => a.insert ba.varId) acc) NatSet16.empty
  let (_, multiOnly) := f.blocks.foldl (fun (seen, mult) blk =>
    blk.stmts.foldl (fun (sn, ml) st =>
      match st with
      | .assign dst _ =>
          if ml.contains dst || argSet.contains dst then (sn, ml)
          else if sn.contains dst then (sn, ml.insert dst)
          else (sn.insert dst, ml)
      | _ => (sn, ml)) (seen, mult)) (NatSet16.empty, NatSet16.empty)
  (argSet, multiOnly)

/-- Compute the combined set of `BlockArg`s and multi-assigned registers across `f`. -/
def collectMultiOrArgVars (f : MirFunc) : NatSet16 :=
  let (argSet, multiOnly) := collectArgAndMultiSets f
  multiOnly.toList.foldl NatSet16.insert argSet

/-- Pre-summarized static tables computed purely inside Lean 4 from `f : MirFunc`. -/
structure MirStaticSummary where
  /-- 16-bucket constant map for unique-def & joined `BlockArg` variables. -/
  constMap : Assoc16 Nat := Assoc16.empty
  /-- 16-bucket upper-bound map for unique-def & joined `BlockArg` variables. -/
  maxMap : Assoc16 Nat := Assoc16.empty
  /-- 16-bucket 1-CTA `tcgen05` `idesc` `(heightLanes, widthCols)` map. -/
  id1Map : Assoc16 (Nat × Nat) := Assoc16.empty
  /-- 16-bucket 2-CTA `_cg2` `tcgen05` `idesc` `(heightLanes, widthCols)` map. -/
  id2Map : Assoc16 (Nat × Nat) := Assoc16.empty
  /-- Per-`barId` worst-case `expect_tx` byte count (`0` when any site is non-constant). -/
  barTxBytes : List (Nat × Nat) := []
  /-- Per-`(ptrVar, barId)` resolved `tmaCopyG2S` element span. -/
  tmaSpanByPtrBar : List ((Nat × Nat) × Nat) := []
  /-- Resolved `tcgen05_alloc` column count (`0` when absent). -/
  allocCols : Nat := 0
  deriving Repr, BEq, DecidableEq, Lean.ToExpr

/-- True when `f` contains any statement that consults `MirStaticSummary` (`tmaCopyG2S`, `tmemAlloc`,
    `tmemDealloc`, `loadTmemBase`, `tcgen05Mma`, `mbarArriveExpectTx`, or masked `syncWarp`). -/
def needsMirStaticSummary (f : MirFunc) : Bool :=
  f.blocks.any fun blk =>
    blk.stmts.any fun
      | .assign _ (.loadTmemBase _ 0 _) => true
      | .tmaCopyG2S _ _ _ 0 _ _ | .mbarArriveExpectTx .. | .tmemAlloc ..
      | .tmemDealloc .. | .tcgen05Mma .. | .syncWarp (some _) => true
      | _ => false

/-- Step one basic block's local `(cm, mm, i1, i2, pm)` alongside persistent 16-bucket `(gc, gm, gi1, gi2, gp)`. -/
def stepBlockStatic16 (isLocal : Nat → Bool) (stmts : List Stmt)
    (gMaps : Assoc16 Nat × Assoc16 Nat × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat)) :
    (List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
     List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat))) ×
    (Assoc16 Nat × Assoc16 Nat × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat)) :=
  stmts.foldl (fun ((cm, mm, i1, i2, pm), (gc, gm, gi1, gi2, gp)) st =>
    match st with
    | .assign dst rhs =>
        let lkC := fun k => (assocLookup k cm).orElse fun _ => gc.lookup k
        let lkM := fun k => (assocLookup k mm).orElse fun _ => gm.lookup k
        let lkI1 := fun k => (assocLookup k i1).orElse fun _ => gi1.lookup k
        let lkI2 := fun k => (assocLookup k i2).orElse fun _ => gi2.lookup k
        let lkP := fun k => (assocLookup k pm).orElse fun _ => gp.lookup k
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
              | .copy s => lkM s
              | .intCast dw s =>
                  match lkM s with
                  | some ub =>
                      let lim := fastPow2 dw
                      if dw == 0 || ub < lim then some ub else some (lim - 1)
                  | none => none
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
        if isLocal dst then
          let cm' := match cOpt with | some c => assocSet dst c cm | none => assocErase dst cm
          let mm' := match mOpt with | some m => assocSet dst m mm | none => assocErase dst mm
          let i1' := match i1Opt with | some s => assocSet dst s i1 | none => assocErase dst i1
          let i2' := match i2Opt with | some s => assocSet dst s i2 | none => assocErase dst i2
          let pm' := match pOpt with | some p => assocSet dst p pm | none => assocErase dst pm
          ((cm', mm', i1', i2', pm'), (gc, gm, gi1, gi2, gp))
        else
          let gc' := match cOpt with | some c => gc.insert dst c | none => gc
          let gm' := match mOpt with | some m => gm.insert dst m | none => gm
          let gi1' := match i1Opt with | some s => gi1.insert dst s | none => gi1
          let gi2' := match i2Opt with | some s => gi2.insert dst s | none => gi2
          let gp' := match pOpt with | some p => gp.insert dst p | none => gp
          ((cm, mm, i1, i2, pm), (gc', gm', gi1', gi2', gp'))
    | _ => ((cm, mm, i1, i2, pm), (gc, gm, gi1, gi2, gp))) (([], [], [], [], []), gMaps)

/-- Compute `MirStaticSummary` from `f : MirFunc` in linear `O(stmts)` RPO passes using `Assoc16`. -/
def computeMirStaticSummaryWith (forceConstSeed : Bool) (f : MirFunc) : MirStaticSummary :=
  if !forceConstSeed && !needsMirStaticSummary f then {}
  else
    let (argSet, mLoc) := collectArgAndMultiSets f
    let isLocal := fun dst => mLoc.contains dst || argSet.contains dst
    let nonEntryArgs := (f.blocks.drop 1).flatMap fun blk => blk.args.map BlockArg.varId
    let allEdges := if nonEntryArgs.isEmpty then [] else collectAllArgEdges f
    let emptyG : Assoc16 Nat × Assoc16 Nat × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat) :=
      (Assoc16.empty, Assoc16.empty, Assoc16.empty, Assoc16.empty, Assoc16.empty)
    let runPass := fun gSeed =>
      let (locsRev, finalG) := f.blocks.foldl (fun (locs, gCur) blk =>
        let (loc, gNext) := stepBlockStatic16 isLocal blk.stmts gCur
        (loc :: locs, gNext)) ([], gSeed)
      (locsRev.reverse, finalG)
    let (locs0, g0) := runPass emptyG
    let (finalLocs, gFinal) :=
      if nonEntryArgs.isEmpty then (locs0, g0)
      else
        let joinFrom := fun (locs : List (List (Nat × Nat) × List (Nat × Nat) × List (Nat × (Nat × Nat)) ×
                                          List (Nat × (Nat × Nat)) × List (Nat × (Nat × Nat))))
                            (gCur : Assoc16 Nat × Assoc16 Nat × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat) × Assoc16 (Nat × Nat)) =>
          let dfltLoc := ([], [], [], [], [])
          let lkCAt := fun b v => (assocLookup v (locs.getD b dfltLoc).1).orElse fun _ => gCur.1.lookup v
          let lkMAt := fun b v => (assocLookup v (locs.getD b dfltLoc).2.1).orElse fun _ => gCur.2.1.lookup v
          let lkI1At := fun b v => (assocLookup v (locs.getD b dfltLoc).2.2.1).orElse fun _ => gCur.2.2.1.lookup v
          let lkI2At := fun b v => (assocLookup v (locs.getD b dfltLoc).2.2.2.1).orElse fun _ => gCur.2.2.2.1.lookup v
          let lkPAt := fun b v => (assocLookup v (locs.getD b dfltLoc).2.2.2.2).orElse fun _ => gCur.2.2.2.2.lookup v
          let argC := nonEntryArgs.filterMap fun aid =>
            let inEdges := allEdges.filter fun e => e.2.2.1 == aid
            match inEdges with
            | [] => none
            | e0 :: rest =>
                match lkCAt e0.2.2.2.1 e0.2.2.2.2.2 with
                | none => none
                | some c0 =>
                    if rest.all (fun e => lkCAt e.2.2.2.1 e.2.2.2.2.2 == some c0) then some (aid, c0) else none
          let argM := nonEntryArgs.filterMap fun aid =>
            let inEdges := allEdges.filter fun e => e.2.2.1 == aid
            if inEdges.isEmpty then none
            else
              let vals := inEdges.filterMap fun e => lkMAt e.2.2.2.1 e.2.2.2.2.2
              if vals.length == inEdges.length then some (aid, vals.foldl max 0) else none
          let joinId := fun (useCg2 : Bool) =>
            nonEntryArgs.filterMap fun aid =>
              let inEdges := allEdges.filter fun e => e.2.2.1 == aid
              if inEdges.isEmpty then none
              else
                let vals := inEdges.filterMap fun e =>
                  if useCg2 then lkI2At e.2.2.2.1 e.2.2.2.2.2 else lkI1At e.2.2.2.1 e.2.2.2.2.2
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
                match lkPAt e0.2.2.2.1 e0.2.2.2.2.2 with
                | none => none
                | some (sid0, off0) =>
                    if rest.all (fun e => match lkPAt e.2.2.2.1 e.2.2.2.2.2 with | some (s, _) => s == sid0 | none => false) then
                      let sameOff := rest.all (fun e => lkPAt e.2.2.2.1 e.2.2.2.2.2 == some (sid0, off0))
                      some (aid, (sid0, if sameOff then off0 else 0))
                    else none
          (Assoc16.ofList argC, Assoc16.ofList argM, Assoc16.ofList (joinId false), Assoc16.ofList (joinId true), Assoc16.ofList argP)
        let (locs1, g1) := runPass (joinFrom locs0 g0)
        runPass (joinFrom locs1 g1)
    let arriveSites : List (Nat × Option Nat) := (f.blocks.zip finalLocs).flatMap fun (blk, loc) =>
      blk.stmts.filterMap fun
        | .mbarArriveExpectTx bid _ txVar _ =>
            some (bid, (assocLookup txVar loc.2.1).orElse fun _ => gFinal.2.1.lookup txVar)
        | _ => none
    let barIds := arriveSites.foldl (fun acc (bid, _) => if acc.contains bid then acc else bid :: acc) []
    let barTx : List (Nat × Nat) := barIds.map fun bid =>
      let sites := arriveSites.filter fun p => p.1 == bid
      if sites.any (fun p => p.2.isNone) then (bid, 0)
      else (bid, sites.foldl (fun acc (_, vo) => max acc (vo.getD 0)) 0)
    let tmaSites : List (Nat × Nat × Nat × Nat × Bool) := (f.blocks.zip finalLocs).flatMap fun (blk, loc) =>
      blk.stmts.filterMap fun
        | .tmaCopyG2S ptr barId _ 0 isCg2 _ =>
            let (sid, cOff) := ((assocLookup ptr loc.2.2.2.2).orElse fun _ => gFinal.2.2.2.2.lookup ptr).getD (0, 0)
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
    let allocCols : Nat := ((f.blocks.zip finalLocs).flatMap fun (blk, loc) =>
      blk.stmts.filterMap fun
        | .tmemAlloc _ colsVar _ true => some colsVar
        | .tmemAlloc _ colsVar _ false => (assocLookup colsVar loc.1).orElse fun _ => gFinal.1.lookup colsVar
        | _ => none).head?.getD 0
    { constMap := gFinal.1, maxMap := gFinal.2.1, id1Map := gFinal.2.2.1, id2Map := gFinal.2.2.2.1
    , barTxBytes := barTx, tmaSpanByPtrBar := tmaSpans, allocCols := allocCols }

/-- Compute `MirStaticSummary` on demand when `needsMirStaticSummary f` holds (`O(1)` no-op otherwise). -/
def computeMirStaticSummary (f : MirFunc) : MirStaticSummary :=
  computeMirStaticSummaryWith false f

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
  let tbl := if isCg2 then sum.id2Map else sum.id1Map
  (tbl.lookup idescVar).getD (129, 513)

/-- Resolve `tmemDealloc` column count from `MirStaticSummary`. -/
def MirStaticSummary.resolveDeallocCols (sum : MirStaticSummary) (colsVar : Nat) : Nat :=
  (sum.constMap.lookup colsVar).getD 513

/-- True when `syncWarp maskVarOpt` specifies the full 32-lane mask (`0xffff_ffff`). -/
def MirStaticSummary.resolveSyncWarpFull (sum : MirStaticSummary) (maskVarOpt : Option Nat) : Bool :=
  match maskVarOpt with
  | none => true
  | some mv =>
      match sum.constMap.lookup mv with
      | some c => (c % 4294967296) == 4294967295
      | none => false

/-- True when `f` signals `Barrier` group `barId` via release `mbarrier_arrive` or positive `mbarrier_arrive_expect_tx`. -/
def MirFunc.hasValidBarSignal (f : MirFunc) (barId : Nat) : Bool :=
  (f.blocks.any fun blk =>
    blk.stmts.any fun
      | .mbarArrive b _ rel _ => b == barId && rel
      | _ => false) ||
  match assocLookup barId (computeMirStaticSummary f).barTxBytes with
  | some tx => decide (0 < tx)
  | none => false

/-- True when `f` synchronizes named CTA barrier `barId` (`0 <= barId < 16`). -/
def MirFunc.hasNamedBarrier (f : MirFunc) (barId : Nat) : Bool :=
  f.blocks.any fun blk =>
    blk.stmts.any fun
      | .cfgNote (.namedBarrier b _ _) => b == barId && b < 16
      | _ => false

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

end CudaOxide.Mir.Program
