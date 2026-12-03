/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import Lean
import CudaOxide.Proofs.ControlFlow.Lattice

/-!
# Certified `ControlFlowCfg` State-Map Soundness (`CudaOxide.Proofs.ControlFlow.Soundness`)
-/
namespace CudaOxide.Proofs.ControlFlow
open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow

/-- Check whether `vis` is a closed subgraph avoiding `avoid` from which no path
    can ever reach `dst`. -/
def validUnreachWitness (cfg : ControlFlowCfg) (avoid : List Nat) (dst : Nat)
    (vis : List Nat) : Bool :=
  !(dst ∈ vis) &&
  vis.all fun u =>
    !(u ∈ avoid) &&
    ((cfg.blockAt u).succs.all fun (_, w) => decide (w ∈ avoid) || decide (w ∈ vis))

/-- If `vis` is a closed unreachability witness avoiding `avoid` and `dst`, then
    no `PathAvoiding cfg avoid u dst` can start from any `u ∈ vis`. -/
theorem pathAvoiding_false_of_witness {cfg : ControlFlowCfg} {avoid vis : List Nat} {u dst : Nat}
    (hwit : validUnreachWitness cfg avoid dst vis = true)
    (hp : PathAvoiding cfg avoid u dst)
    (hmem : u ∈ vis) : False := by
  induction hp with                                         -- Induct over the valid CFG path `u ->* dst`
  | refl _ _ =>
      unfold validUnreachWitness at hwit                    -- Expand `!(u ∈ vis) && vis.all ...`
      rcases Bool.and_eq_true_iff.mp hwit with ⟨hnotdst, _⟩ -- Extract `!(u ∈ vis) = true`
      simp [hmem] at hnotdst                                -- Contradiction with `u ∈ vis`
  | @step x w _ cond _ _ hedge hrest ih =>
      have hwit' := hwit                                    -- Preserve `validUnreachWitness` for the IH
      unfold validUnreachWitness at hwit                    -- Expand witness conjunction
      rcases Bool.and_eq_true_iff.mp hwit with ⟨_, hall⟩    -- Extract edge-closure `vis.all`
      have hx := List.all_eq_true.mp hall x hmem            -- Instantiate closure invariant at `x ∈ vis`
      rcases Bool.and_eq_true_iff.mp hx with ⟨_, hsuccs⟩    -- Extract outgoing-edge closure for `x`
      have hw := List.all_eq_true.mp hsuccs (cond, w) hedge -- Instantiate at taken CFG edge `(cond, w)`
      have hw_not_avoid : w ∉ avoid := by                   -- Extract `w ∉ avoid` from remaining path `hrest`
        cases hrest with
        | refl _ ha => exact ha
        | step _ ha _ _ => exact ha
      have hw_mem : w ∈ vis := by                           -- Since `w ∉ avoid`, `(w ∈ avoid) || (w ∈ vis)` forces `w ∈ vis`
        rcases Bool.or_eq_true_iff.mp hw with hav | hvis
        · exact False.elim (hw_not_avoid (of_decide_eq_true hav))
        · exact of_decide_eq_true hvis
      exact ih hwit' hw_mem                                 -- Apply induction hypothesis to suffix `w ->* dst`

/-- Computable certificate checker proving `¬ PathAvoiding cfg avoid src dst`. -/
def certifyUnreachable (cfg : ControlFlowCfg) (avoid : List Nat) (src dst : Nat) : Bool :=
  decide (src ∈ avoid) ||
  decide (src ≥ cfg.blocks.length) ||
  let vis := reachableNodesAvoiding cfg src avoid
  decide (src ∈ vis) && validUnreachWitness cfg avoid dst vis

/-- Soundness of `certifyUnreachable`: returning `true` guarantees no valid path
    `PathAvoiding cfg avoid src dst` exists in `cfg`. -/
theorem not_pathAvoiding_of_certify {cfg : ControlFlowCfg} {avoid : List Nat} {src dst : Nat}
    (hcert : certifyUnreachable cfg avoid src dst = true) :
    ¬ PathAvoiding cfg avoid src dst := by
  intro hp                                                  -- Assume a path `hp : PathAvoiding cfg avoid src dst` exists
  unfold certifyUnreachable at hcert                        -- Expand the three certificate branches
  rcases Bool.or_eq_true_iff.mp hcert with hleft | hright   -- Split `(src ∈ avoid || src ≥ len)` vs BFS witness
  · rcases Bool.or_eq_true_iff.mp hleft with hav | hge
    · have hna : src ∉ avoid := by                          -- First node of `hp` must satisfy `src ∉ avoid`
        cases hp with
        | refl _ ha => exact ha
        | step _ ha _ _ => exact ha
      exact hna (of_decide_eq_true hav)                     -- Contradiction with `src ∈ avoid`
    · have hlt : src < cfg.blocks.length := by              -- First node of `hp` must satisfy `src < blocks.length`
        cases hp with
        | refl hb _ => exact hb
        | step hb _ _ _ => exact hb
      have hge' : src ≥ cfg.blocks.length := of_decide_eq_true hge
      omega                                                 -- Contradiction between `src < len` and `src ≥ len`
  · rcases Bool.and_eq_true_iff.mp hright with ⟨hsrc, hwit⟩ -- Extract `src ∈ vis` and `validUnreachWitness`
    exact pathAvoiding_false_of_witness hwit hp (of_decide_eq_true hsrc) -- Discharge by inductive witness closure

/-- Abstract invariant map keeping at most one joined `CtaState` per `visitedPosBodies` phase at each block. -/
abbrev StateMap := List (List CtaState)

/-- Join `st` into `curList` whenever an entry shares `st.visitedPosBodies` (collapsing `2^k` `if/else`
    diamond states into 1 summary while keeping pre-body vs. post-body positive-trip loop states exact). -/
def joinStateInList (st : CtaState) : List CtaState → List CtaState
  | [] => [st]
  | cur :: rest =>
      if cur.visitedPosBodies == st.visitedPosBodies then
        CtaState.join cur st :: rest
      else
        cur :: joinStateInList st rest

/-- Join `st` into block `b`'s abstract summaries in `inv`. -/
def joinStateAt (inv : StateMap) (b : Nat) (st : CtaState) : StateMap :=
  let cur := inv.getD b []
  let next := joinStateInList st cur
  if next == cur then inv else inv.set b next

/-- Alias for `execBlockOpsWith` used during state-map inference and validation. -/
abbrev execBlockOpsCached := execBlockOpsWith

/-- Definitional equivalence between `execBlockOpsCached` and `execBlockOps`. -/
theorem execBlockOpsCached_eq (cfg : ControlFlowCfg) (b : Nat) (st : CtaState) (ops : List CfgOp) :
    execBlockOpsCached cfg b (decide (b ∈ posLoopExitBodies cfg)) (activeGuardAt cfg b)
      (isCyclicBlockBool cfg b) st ops = execBlockOps cfg b st ops := rfl


/-- Propagate one sweep across all blocks joining `if/else` diamonds per `visitedPosBodies` phase. -/
def propagateOnce (cfg : ControlFlowCfg) (clusterBars commitBars : List Nat)
    (metaList : List (Nat × Bool × GuardExpr × Bool × List Nat × List Nat × List (BranchCond × Nat)))
    (inv : StateMap) : StateMap :=
  metaList.foldl (fun acc (b, isPosBody, blkGuard, inCycle, warpSigBars, unpairedLit1Bars, succEdges) =>
    let cur := acc.getD b []
    let ops := (cfg.blockAt b).ops
    cur.foldl (fun acc2 st =>
      match execBlockOpsCached cfg b isPosBody blkGuard inCycle st ops with
      | none => acc2
      | some outSt =>
          succEdges.foldl (fun acc3 (cond, dst) =>
            let enabled := match cond with
              | .posLoopExit bodyBlk => decide (bodyBlk ∈ outSt.visitedPosBodies)
              | _ => true
            if !enabled then acc3
            else
              match stepEdgeWith clusterBars commitBars warpSigBars unpairedLit1Bars outSt cond with
              | none => acc3
              | some nextSt => joinStateAt acc3 dst nextSt) acc2) acc) inv

/-- Iterate `propagateOnce` `fuel` times until the abstract `StateMap` fixpoint stabilizes. -/
def propagateLoop (cfg : ControlFlowCfg) (clusterBars commitBars : List Nat)
    (metaList : List (Nat × Bool × GuardExpr × Bool × List Nat × List Nat × List (BranchCond × Nat))) :
    Nat → StateMap → StateMap
  | 0, inv => inv
  | fuel + 1, inv =>
      let next := propagateOnce cfg clusterBars commitBars metaList inv
      if next == inv then inv else propagateLoop cfg clusterBars commitBars metaList fuel next

/-- Infer the abstract inductive `StateMap` for `cfg` (`O(blocks)` space & time). -/
def inferStateMap (cfg : ControlFlowCfg) : StateMap :=
  match cfg.blocks.length with
  | 0 => []
  | n + 1 =>
      let posBodies := posLoopExitBodies cfg
      let clusterBars := clusterSignaledBarrierIds cfg
      let commitBars := committedTmemBarrierIds cfg
      let metaList := (List.range (n + 1)).map fun b =>
        (b, decide (b ∈ posBodies), activeGuardAt cfg b, isCyclicBlockBool cfg b,
         warpWaitSignaledBarsAt cfg b, unpairedLitParity1BarsAt cfg b, ctaSuccs cfg b)
      let init : StateMap := [CtaState.initial cfg] :: List.replicate n []
      propagateLoop cfg clusterBars commitBars metaList (4 * (n + 2)) init

/-- Verify in `O(blocks)` time that `inv` is an inductive abstract certificate for `cfg`. -/
def validStateMap (requireTmem : Bool) (cfg : ControlFlowCfg) (inv : StateMap) : Bool :=
  decide (0 < cfg.blocks.length) &&
  ((inv.getD 0 []).any fun s0 => s0.subsumes (CtaState.initial cfg)) &&
  let posBodies := posLoopExitBodies cfg
  let clusterBars := clusterSignaledBarrierIds cfg
  let commitBars := committedTmemBarrierIds cfg
  (List.range cfg.blocks.length).all fun b =>
    let cur := inv.getD b []
    if cur.isEmpty then true
    else
      let blkGuard := activeGuardAt cfg b
      let inCycle := isCyclicBlockBool cfg b
      let isPos := decide (b ∈ posBodies)
      let warpSigBars := warpWaitSignaledBarsAt cfg b
      let unpairedLit1Bars := unpairedLitParity1BarsAt cfg b
      let blk := cfg.blockAt b
      cur.all fun st =>
        match execBlockOpsCached cfg b isPos blkGuard inCycle st blk.ops with
        | none => false
        | some outSt =>
            (!blk.isReturn || validReturnState requireTmem outSt) &&
            ((enabledCtaSuccs cfg b outSt).all fun (cond, dst) =>
              decide (dst < cfg.blocks.length) &&
              match stepEdgeWith clusterBars commitBars warpSigBars unpairedLit1Bars outSt cond with
              | none => false
              | some nextSt => (inv.getD dst []).any fun dstSt => dstSt.subsumes nextSt)

/-- Entry-block (`block 0`) header check of `validStateMap`. -/
def validStateMapHeader (cfg : ControlFlowCfg) (inv : StateMap) : Bool :=
  decide (0 < cfg.blocks.length) &&
  ((inv.getD 0 []).any fun s0 => s0.subsumes (CtaState.initial cfg))

/-- Single-block step of `validStateMap` at basic block `b`. -/
def validStateBlockAt (requireTmem : Bool) (cfg : ControlFlowCfg) (inv : StateMap)
    (posBodies clusterBars commitBars : List Nat) (b : Nat) : Bool :=
  let cur := inv.getD b []
  if cur.isEmpty then true
  else
    let blkGuard := activeGuardAt cfg b
    let inCycle := isCyclicBlockBool cfg b
    let isPos := decide (b ∈ posBodies)
    let warpSigBars := warpWaitSignaledBarsAt cfg b
    let unpairedLit1Bars := unpairedLitParity1BarsAt cfg b
    let blk := cfg.blockAt b
    cur.all fun st =>
      match execBlockOpsCached cfg b isPos blkGuard inCycle st blk.ops with
      | none => false
      | some outSt =>
          (!blk.isReturn || validReturnState requireTmem outSt) &&
          ((enabledCtaSuccs cfg b outSt).all fun (cond, dst) =>
            decide (dst < cfg.blocks.length) &&
            match stepEdgeWith clusterBars commitBars warpSigBars unpairedLit1Bars outSt cond with
            | none => false
            | some nextSt => (inv.getD dst []).any fun dstSt => dstSt.subsumes nextSt)

/-- Check `validStateBlockAt` over the half-open block interval `[start, start + count)`. -/
def validStateBlockRange (requireTmem : Bool) (cfg : ControlFlowCfg) (inv : StateMap)
    (posBodies clusterBars commitBars : List Nat) (start count : Nat) : Bool :=
  (List.range count).all fun k =>
    validStateBlockAt requireTmem cfg inv posBodies clusterBars commitBars (start + k)

/-- Inductive step combining `validStateBlockRange ... 0 start` with `validStateBlockRange ... start count`. -/
theorem validStateBlockRange_append {requireTmem : Bool} {cfg : ControlFlowCfg} {inv : StateMap}
    {posBodies clusterBars commitBars : List Nat} {start count : Nat}
    (h1 : validStateBlockRange requireTmem cfg inv posBodies clusterBars commitBars 0 start = true)
    (h2 : validStateBlockRange requireTmem cfg inv posBodies clusterBars commitBars start count = true) :
    validStateBlockRange requireTmem cfg inv posBodies clusterBars commitBars 0 (start + count) = true := by
  unfold validStateBlockRange at *
  rw [List.all_eq_true] at *
  intro k hk
  rw [List.mem_range, Nat.zero_add] at *
  by_cases hlt : k < start
  · have h := h1 k (List.mem_range.mpr hlt)
    simpa [Nat.zero_add] using h
  · have h := h2 (k - start) (List.mem_range.mpr (by omega))
    have heq : start + (k - start) = k := by omega
    rwa [heq] at h

/-- Assemble `validStateMap requireTmem cfg inv = true` from `validStateMapHeader` and a full `[0, bound)` block range. -/
theorem validStateMap_of_range {requireTmem : Bool} {cfg : ControlFlowCfg} {inv : StateMap}
    {posBodies clusterBars commitBars : List Nat} {bound : Nat}
    (hpb : posLoopExitBodies cfg = posBodies)
    (hcb : clusterSignaledBarrierIds cfg = clusterBars)
    (hcm : committedTmemBarrierIds cfg = commitBars)
    (hhdr : validStateMapHeader cfg inv = true)
    (hge : cfg.blocks.length ≤ bound)
    (hrng : validStateBlockRange requireTmem cfg inv posBodies clusterBars commitBars 0 bound = true) :
    validStateMap requireTmem cfg inv = true := by
  subst hpb; subst hcb; subst hcm
  unfold validStateMapHeader at hhdr
  unfold validStateBlockRange at hrng
  unfold validStateMap
  dsimp only at hhdr ⊢
  have hall : ((List.range cfg.blocks.length).all fun b =>
      validStateBlockAt requireTmem cfg inv (posLoopExitBodies cfg) (clusterSignaledBarrierIds cfg) (committedTmemBarrierIds cfg) b) = true := by
    rw [List.all_eq_true] at hrng ⊢
    intro b hb
    have hb' : b < bound := Nat.lt_of_lt_of_le (List.mem_range.mp hb) hge
    have h := hrng b (List.mem_range.mpr hb')
    simpa [Nat.zero_add] using h
  unfold validStateBlockAt at hall
  rw [hall, Bool.and_true]
  exact hhdr

/-- Inductive simulation theorem: every concrete reachable state `(b, st)` (`CtaReachable cfg b st`)
    is subsumed by an abstract summary `abs ∈ inv.getD b []`. -/
theorem ctaReachable_subsumed {requireTmem : Bool} {cfg : ControlFlowCfg} {inv : StateMap}
    {b : Nat} {st : CtaState}
    (hvalid : validStateMap requireTmem cfg inv = true)
    (hreach : CtaReachable cfg b st) :
    ∃ abs ∈ inv.getD b [], abs.subsumes st = true := by
  unfold validStateMap at hvalid                          -- Unpack `validStateMap` entry & per-block checks
  rcases Bool.and_eq_true_iff.mp hvalid with ⟨h01, hallB⟩
  rcases Bool.and_eq_true_iff.mp h01 with ⟨_, hinit⟩
  induction hreach with                                   -- Induction on concrete `CtaReachable` steps
  | entry _ =>                                            -- Base case (`block 0`): `CtaState.initial` is subsumed by `inv[0]`
      exact List.any_eq_true.mp hinit
  | @step blk dst st0 outSt nextSt cond _ hblk hops hedge _ htrans ih => -- Inductive step (`blk -> dst`)
      obtain ⟨abs0, habs0, hsub0⟩ := ih                   --   Step 1: Obtain abstract `abs0` subsuming `st0` at `blk`
      have hblk_ok := List.all_eq_true.mp hallB blk (List.mem_range.mpr hblk)
      dsimp only at hblk_ok
      have hne : (inv.getD blk []).isEmpty = false := by
        cases hl : inv.getD blk [] <;> simp_all
      rw [hne] at hblk_ok; simp only [Bool.false_eq_true, ↓reduceIte] at hblk_ok
      have hst_ok := List.all_eq_true.mp hblk_ok abs0 habs0
      rw [execBlockOpsCached_eq] at hst_ok
      cases hopsA : execBlockOps cfg blk abs0 (cfg.blockAt blk).ops with
      | none => rw [hopsA] at hst_ok; contradiction
      | some outAbs =>                                    --   Step 2: `execBlockOps_mono` preserves subsumption across `blk.ops`
          rw [hopsA] at hst_ok
          obtain ⟨outConc', hopsC', hsubOut⟩ := execBlockOps_mono cfg blk (cfg.blockAt blk).ops hsub0 hopsA
          rw [hops] at hopsC'; injection hopsC' with heqOut; subst heqOut
          rcases Bool.and_eq_true_iff.mp hst_ok with ⟨_, hedges⟩
          have hedgeA := enabledCtaSuccs_mono hsubOut hedge
          have hedge_ok := List.all_eq_true.mp hedges (cond, dst) hedgeA
          rcases Bool.and_eq_true_iff.mp hedge_ok with ⟨_, hstep_ok⟩
          have hse : stepEdgeWith (clusterSignaledBarrierIds cfg) (committedTmemBarrierIds cfg)
              (warpWaitSignaledBarsAt cfg blk) (unpairedLitParity1BarsAt cfg blk) outAbs cond = stepEdge cfg blk outAbs cond := rfl
          rw [hse] at hstep_ok
          cases htrA : stepEdge cfg blk outAbs cond with
          | none => rw [htrA] at hstep_ok; contradiction
          | some nextAbs =>                               --   Step 3: `stepEdge_mono` + `ctaSubsumes_trans` cover `nextSt` at `dst`
              rw [htrA] at hstep_ok
              obtain ⟨dstAbs, hdstMem, hdstSub⟩ := List.any_eq_true.mp hstep_ok
              have hconcEn : branchCondPosEn outSt cond = true := by
                unfold enabledCtaSuccs at hedge; rw [List.mem_filter] at hedge
                cases cond <;> exact hedge.2
              obtain ⟨nextConc', htrC', hsubNext⟩ := stepEdge_mono cfg blk cond hsubOut hconcEn htrA
              rw [htrans] at htrC'; injection htrC' with heqNext; subst heqNext
              exact ⟨dstAbs, hdstMem, ctaSubsumes_trans hdstSub hsubNext⟩

/-- Soundness of `validStateMap`: any valid abstract `StateMap` proves `SafeCtaExecution`. -/
theorem safeCtaExecution_of_stateMap {requireTmem : Bool} {cfg : ControlFlowCfg} {inv : StateMap}
    (hvalid : validStateMap requireTmem cfg inv = true) :
    SafeCtaExecution requireTmem cfg := by
  have hcheck := hvalid
  unfold validStateMap at hcheck
  rcases Bool.and_eq_true_iff.mp hcheck with ⟨h01, hallB⟩
  rcases Bool.and_eq_true_iff.mp h01 with ⟨hpos, _⟩
  refine ⟨of_decide_eq_true hpos, ?_⟩
  intro b st hreach
  have hblk : b < cfg.blocks.length := by
    cases hreach with
    | entry hp => exact hp
    | step _ _ _ _ hdst _ => exact hdst
  obtain ⟨abs, habs, hsub⟩ := ctaReachable_subsumed hvalid hreach
  have hblk_ok := List.all_eq_true.mp hallB b (List.mem_range.mpr hblk)
  dsimp only at hblk_ok
  have hne : (inv.getD b []).isEmpty = false := by
    cases hl : inv.getD b [] <;> simp_all
  rw [hne] at hblk_ok; simp only [Bool.false_eq_true, ↓reduceIte] at hblk_ok
  have hst_ok := List.all_eq_true.mp hblk_ok abs habs
  rw [execBlockOpsCached_eq] at hst_ok
  cases hopsA : execBlockOps cfg b abs (cfg.blockAt b).ops with
  | none => rw [hopsA] at hst_ok; contradiction
  | some outAbs =>
      rw [hopsA] at hst_ok
      obtain ⟨outConc, hopsC, hsubOut⟩ := execBlockOps_mono cfg b (cfg.blockAt b).ops hsub hopsA
      rcases Bool.and_eq_true_iff.mp hst_ok with ⟨hret_ok, hedges_ok⟩
      refine ⟨outConc, hopsC, ?_, ?_⟩
      · intro hret
        rcases Bool.or_eq_true_iff.mp hret_ok with hnot | hv
        · rw [hret] at hnot; contradiction
        · exact validReturnState_mono hsubOut hv
      · intro cond dst hedge
        have hedgeA := enabledCtaSuccs_mono hsubOut hedge
        have he := List.all_eq_true.mp hedges_ok (cond, dst) hedgeA
        rcases Bool.and_eq_true_iff.mp he with ⟨hdst, hstep⟩
        refine ⟨of_decide_eq_true hdst, ?_⟩
        have hse : stepEdgeWith (clusterSignaledBarrierIds cfg) (committedTmemBarrierIds cfg)
            (warpWaitSignaledBarsAt cfg b) (unpairedLitParity1BarsAt cfg b) outAbs cond = stepEdge cfg b outAbs cond := rfl
        rw [hse] at hstep
        cases hsA : stepEdge cfg b outAbs cond with
        | none => rw [hsA] at hstep; contradiction
        | some nextAbs =>
            have hconcEn : branchCondPosEn outConc cond = true := by
              unfold enabledCtaSuccs at hedge; rw [List.mem_filter] at hedge
              cases cond <;> exact hedge.2
            obtain ⟨nextConc, htrC, _⟩ := stepEdge_mono cfg b cond hsubOut hconcEn hsA
            exact ⟨nextConc, htrC⟩

/-- Computable decision checker for `NoUnbackpressuredLoop cfg`. -/
def checkLoopBackpressure (cfg : ControlFlowCfg) : Bool :=
  (loopBackpressurePairs cfg).all fun (prod, cons, bp) =>
    certifyUnreachable cfg bp cons prod

/-- Soundness of `checkLoopBackpressure`: returning `true` proves `NoUnbackpressuredLoop`. -/
theorem noUnbackpressuredLoop_of_check {cfg : ControlFlowCfg}
    (hcheck : checkLoopBackpressure cfg = true) :
    NoUnbackpressuredLoop cfg := by
  intro prod cons bp hmem                                   -- Pick ANY cyclic `(prod, cons, bp)` pair
  have hcert := List.all_eq_true.mp hcheck (prod, cons, bp) hmem -- Extract its unreachability certificate
  exact not_pathAvoiding_of_certify hcert                   -- Apply `not_pathAvoiding_of_certify`

/-- Verify in `O(V + E)` that `vis` is a forward-closed superset of all blocks reachable from `0`. -/
def validForwardSuperset (cfg : ControlFlowCfg) (vis : List Nat) : Bool :=
  (decide (0 ≥ cfg.blocks.length) || vis.contains 0) &&
  ((List.range cfg.blocks.length).all fun x =>
    !vis.contains x ||
    ((cfg.blockAt x).succs.all fun (_, w) => decide (w ≥ cfg.blocks.length) || vis.contains w))

/-- Helper: forward edge-closure of `vis` propagates `vis.contains` along `PathAvoiding cfg []`. -/
theorem mem_forwardSuperset_step {cfg : ControlFlowCfg} {vis : List Nat}
    (hclosed : ((List.range cfg.blocks.length).all fun x =>
      !vis.contains x ||
      ((cfg.blockAt x).succs.all fun (_, w) => decide (w ≥ cfg.blocks.length) || vis.contains w)) = true)
    {u v : Nat} (hp : PathAvoiding cfg [] u v) (hu : vis.contains u = true) :
    vis.contains v = true := by
  induction hp with
  | refl _ _ => exact hu
  | @step x w _ cond hbx _ hedge hrest ih =>
      have hx := List.all_eq_true.mp hclosed x (List.mem_range.mpr hbx)
      rw [hu] at hx; simp only [Bool.not_true, Bool.false_or] at hx
      have hw := List.all_eq_true.mp hx (cond, w) hedge
      have hwlt : w < cfg.blocks.length := by cases hrest with | refl hb _ => exact hb | step hb _ _ _ => exact hb
      rcases Bool.or_eq_true_iff.mp hw with hge | hmem
      · have hge' : w ≥ cfg.blocks.length := of_decide_eq_true hge; omega
      · exact ih hmem

/-- Soundness of `validForwardSuperset`: every block `u` with `PathAvoiding cfg [] 0 u` satisfies `vis.contains u`. -/
theorem mem_forwardSuperset_of_pathAvoiding {cfg : ControlFlowCfg} {vis : List Nat} {u : Nat}
    (hfwd : validForwardSuperset cfg vis = true)
    (hp : PathAvoiding cfg [] 0 u) :
    vis.contains u = true := by
  rcases Bool.and_eq_true_iff.mp hfwd with ⟨h0, hclosed⟩
  have h0lt : 0 < cfg.blocks.length := by cases hp with | refl hb _ => exact hb | step hb _ _ _ => exact hb
  have h0mem : vis.contains 0 = true := by
    rcases Bool.or_eq_true_iff.mp h0 with hge | hm
    · have hge' : 0 ≥ cfg.blocks.length := of_decide_eq_true hge; omega
    · exact hm
  exact mem_forwardSuperset_step hclosed hp h0mem

/-- Verify in `O(V + E)` that `vis` is a backward-closed superset of all blocks with an `avoid`-free path into `dsts`. -/
def validBackwardSuperset (cfg : ControlFlowCfg) (avoid dsts vis : List Nat) : Bool :=
  (dsts.all fun d => avoid.contains d || decide (d ≥ cfg.blocks.length) || vis.contains d) &&
  ((List.range cfg.blocks.length).all fun x =>
    avoid.contains x ||
    ((cfg.blockAt x).succs.all fun (_, w) => !vis.contains w || vis.contains x))

/-- Soundness of `validBackwardSuperset`: any `PathAvoiding cfg avoid u dst` with `dst ∈ dsts` forces `vis.contains u`. -/
theorem mem_backwardSuperset_of_pathAvoiding {cfg : ControlFlowCfg} {avoid dsts vis : List Nat} {u dst : Nat}
    (hbwd : validBackwardSuperset cfg avoid dsts vis = true)
    (hp : PathAvoiding cfg avoid u dst)
    (hdst : dst ∈ dsts) :
    vis.contains u = true := by
  rcases Bool.and_eq_true_iff.mp hbwd with ⟨hdsts, hclosed⟩
  induction hp with
  | @refl d hbd havd =>
      have hd := List.all_eq_true.mp hdsts d hdst
      rcases Bool.or_eq_true_iff.mp hd with hleft | hmem
      · rcases Bool.or_eq_true_iff.mp hleft with hav | hge
        · exact False.elim (havd (List.contains_iff_mem.mp hav))
        · have hge' : d ≥ cfg.blocks.length := of_decide_eq_true hge; omega
      · exact hmem
  | @step x w _ cond hbx havx hedge _ ih =>
      have hwVis := ih hdst
      have hx := List.all_eq_true.mp hclosed x (List.mem_range.mpr hbx)
      rcases Bool.or_eq_true_iff.mp hx with hav | hsuccs
      · exact False.elim (havx (List.contains_iff_mem.mp hav))
      · have hw := List.all_eq_true.mp hsuccs (cond, w) hedge
        dsimp only at hw; rw [hwVis] at hw; simpa using hw

/-- Two-backward-walk `O(V + E)` checker for `NoDivergentBypass`:
    1. Walk backward once from `[target]` (`reachesTarget`),
    2. Walk backward once from `rets` avoiding `[target]` (`reachesRetAvoid`),
    3. Check that no reachable non-CTA-uniform split `u ∈ reach0` lies in both sets. -/
def checkNoDivergentBypassWith (cfg revCfg : ControlFlowCfg) (reach0 rets : List Nat) (target : Nat) : Bool :=
  let fuel := cfg.blocks.length + 1
  let reachesTarget := bfsWaveAvoiding revCfg [] fuel [target] []
  let reachesRetAvoid := bfsWaveAvoiding revCfg [target] fuel rets []
  validBackwardSuperset cfg [] [target] reachesTarget &&
  validBackwardSuperset cfg [target] rets reachesRetAvoid &&
  (reach0.all fun u =>
    isCtaUniformSplit cfg u || !reachesTarget.contains u || !reachesRetAvoid.contains u)

/-- Soundness of the 2-backward-walk `checkNoDivergentBypassWith` checker. -/
theorem noDivergentBypass_of_checkWith {cfg revCfg : ControlFlowCfg} {reach0 : List Nat} {target : Nat}
    (hfwd0 : validForwardSuperset cfg reach0 = true)
    (h : checkNoDivergentBypassWith cfg revCfg reach0 (returnBlocks cfg) target = true) :
    NoDivergentBypass cfg target := by
  unfold checkNoDivergentBypassWith at h
  dsimp only at h
  rcases Bool.and_eq_true_iff.mp h with ⟨hb12, hdisj⟩
  rcases Bool.and_eq_true_iff.mp hb12 with ⟨hbTgt, hbRet⟩
  intro u hp0u hnotUni hpuTgt ret hret hpAvoid
  have huReach0 : reach0.contains u = true := mem_forwardSuperset_of_pathAvoiding hfwd0 hp0u
  have huTgt := mem_backwardSuperset_of_pathAvoiding hbTgt hpuTgt (List.Mem.head _)
  have huRet := mem_backwardSuperset_of_pathAvoiding hbRet hpAvoid hret
  have huCheck := List.all_eq_true.mp hdisj u (List.contains_iff_mem.mp huReach0)
  rw [hnotUni, huTgt, huRet] at huCheck
  contradiction

/-- Check `UniformBarriers cfg` against a precomputed `inv : StateMap` in `O(blocks)` time. -/
def checkUniformBarriersWith (cfg : ControlFlowCfg) (inv : StateMap) : Bool :=
  let revCfg := reverseCfg cfg
  let reach0 := reachableNodesAvoiding cfg 0 []
  let rets := returnBlocks cfg
  decide (0 < countEffectiveBarriers cfg) &&
  validForwardSuperset cfg reach0 &&
  ((syncBarrierBlocks cfg).all fun b =>
    decide (activeGuardAt cfg b = .tr) &&
    (isCyclicBlockBool cfg b || checkNoDivergentBypassWith cfg revCfg reach0 rets b)) &&
  ((decide (cyclicBarrierBlocks cfg = []) || decide (cyclicBarrierLoopBodyStarts cfg ≠ [])) &&
   (cyclicBarrierLoopBodyStarts cfg).all fun (hdr, body) =>
    checkNoDivergentBypassWith cfg revCfg reach0 rets hdr &&
    ((cyclicBarrierBlocks cfg).all fun cb => certifyUnreachable cfg [cb] body hdr) &&
    (rets.all fun ret => certifyUnreachable cfg [hdr] body ret)) &&
  ((signaledMbarReadyBlocks cfg).all fun rBlk => checkNoDivergentBypassWith cfg revCfg reach0 rets rBlk) &&
  ((unsyncedDsmemBlocks cfg).all fun dBlk =>
    let postSyncs := (clusterSyncBlocks cfg).filter (· != dBlk)
    rets.all fun ret => certifyUnreachable cfg postSyncs dBlk ret) &&
  ((List.range cfg.numShared).all fun s =>
    let rBlks := exposedSharedReadBlocks cfg s
    rBlks.isEmpty ||
    let doms := sharedInitDominators cfg s
    rBlks.all fun rBlk => certifyUnreachable cfg doms 0 rBlk) &&
  ((warpSyncBlocks cfg).all fun wBlk =>
    ((cfg.blockAt wBlk).ops.all fun | .syncWarp full => full | _ => true) &&
    (activeGuardAt cfg wBlk).isWarpConvergent cfg.blockDimX cfg.blockDimY) &&
  ((exposedPdlDepBlocks cfg).all fun pBlk =>
    certifyUnreachable cfg (pdlDominatorsFor cfg pBlk) 0 pBlk) &&
  validMbarArrivalCounts cfg &&
  (!((decide (0 < cfg.numBarriers) || hasTmaS2G cfg) && decide (tmemAllocSites cfg = [])) ||
    (validStateMap false cfg inv && checkLoopBackpressure cfg))

/-- Reusable soundness theorem for `UniformBarriersCfg` using a precomputed `inv : StateMap`. -/
theorem uniform_barriers_cfg_of_stateMap {cfg : ControlFlowCfg} {inv : StateMap}
    (hcheck : checkUniformBarriersWith cfg inv = true) :
    UniformBarriersCfg cfg := by
  unfold checkUniformBarriersWith at hcheck
  dsimp only at hcheck
  rcases Bool.and_eq_true_iff.mp hcheck with ⟨h012345678, hasync⟩
  rcases Bool.and_eq_true_iff.mp h012345678 with ⟨h01234567, hmbarCnt⟩
  rcases Bool.and_eq_true_iff.mp h01234567 with ⟨h0123456, hpdl⟩
  rcases Bool.and_eq_true_iff.mp h0123456 with ⟨h012345, hwsync⟩
  rcases Bool.and_eq_true_iff.mp h012345 with ⟨h01234, hsinit⟩
  rcases Bool.and_eq_true_iff.mp h01234 with ⟨h0123, hdsmem⟩
  rcases Bool.and_eq_true_iff.mp h0123 with ⟨h012, hmbar⟩
  rcases Bool.and_eq_true_iff.mp h012 with ⟨h01, hcyc⟩
  rcases Bool.and_eq_true_iff.mp h01 with ⟨hcntFwd, hsync⟩
  rcases Bool.and_eq_true_iff.mp hcntFwd with ⟨hcnt, hfwd0⟩
  rcases Bool.and_eq_true_iff.mp hcyc with ⟨hhasHdr, hloops⟩
  refine ⟨of_decide_eq_true hcnt, ?_, ⟨?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, hmbarCnt, ?_⟩
  · intro b hb
    have hb_ok := List.all_eq_true.mp hsync b hb
    rcases Bool.and_eq_true_iff.mp hb_ok with ⟨htr, hacyc⟩
    refine ⟨of_decide_eq_true htr, ?_⟩
    intro hnotcyc
    rcases Bool.or_eq_true_iff.mp hacyc with hcyc_true | hndb
    · rw [hnotcyc] at hcyc_true; contradiction
    · exact noDivergentBypass_of_checkWith hfwd0 hndb
  · intro hne
    rcases Bool.or_eq_true_iff.mp hhasHdr with hemp | hnonemp
    · exact False.elim (hne (of_decide_eq_true hemp))
    · exact of_decide_eq_true hnonemp
  · intro hdr body hpair
    have hp_ok := List.all_eq_true.mp hloops (hdr, body) hpair
    rcases Bool.and_eq_true_iff.mp hp_ok with ⟨h12, hmid⟩
    rcases Bool.and_eq_true_iff.mp h12 with ⟨hentry, hcb⟩
    refine ⟨noDivergentBypass_of_checkWith hfwd0 hentry, ?_, ?_⟩
    · intro cb hcb_mem; exact not_pathAvoiding_of_certify (List.all_eq_true.mp hcb cb hcb_mem)
    · intro ret hret; exact not_pathAvoiding_of_certify (List.all_eq_true.mp hmid ret hret)
  · intro rBlk hrBlk
    exact noDivergentBypass_of_checkWith hfwd0 (List.all_eq_true.mp hmbar rBlk hrBlk)
  · intro dBlk hdBlk ret hret
    have hd := List.all_eq_true.mp hdsmem dBlk hdBlk
    exact not_pathAvoiding_of_certify (List.all_eq_true.mp hd ret hret)
  · intro s rBlk hsite
    unfold sharedReadSites at hsite
    rcases List.mem_flatMap.mp hsite with ⟨s', hs', hmap⟩
    rcases List.mem_map.mp hmap with ⟨rBlk', hrBlk', hpair⟩
    injection hpair with hsEq hrEq; subst hsEq hrEq
    have hsOk := List.all_eq_true.mp hsinit s' hs'
    rcases Bool.or_eq_true_iff.mp hsOk with hemp | hallR
    · rw [List.isEmpty_iff] at hemp; rw [hemp] at hrBlk'; contradiction
    · exact not_pathAvoiding_of_certify (List.all_eq_true.mp hallR rBlk' hrBlk')
  · intro wBlk hwBlk
    exact Bool.and_eq_true_iff.mp (List.all_eq_true.mp hwsync wBlk hwBlk)
  · intro pBlk hpBlk
    exact not_pathAvoiding_of_certify (List.all_eq_true.mp hpdl pBlk hpBlk)
  · intro ⟨hbarsOrS2g, hnotmem⟩
    have hor : (decide (0 < cfg.numBarriers) || hasTmaS2G cfg) = true := by
      rcases hbarsOrS2g with hbars | hs2g
      · simp [hbars]
      · simp [hs2g]
    have hcond : ((decide (0 < cfg.numBarriers) || hasTmaS2G cfg) && decide (tmemAllocSites cfg = [])) = true := by
      simp [hor, hnotmem]
    rcases Bool.or_eq_true_iff.mp hasync with hneg | hboth
    · rw [hcond] at hneg; contradiction
    · rcases Bool.and_eq_true_iff.mp hboth with ⟨hvalid, hloop⟩
      exact ⟨safeCtaExecution_of_stateMap hvalid, noUnbackpressuredLoop_of_check hloop⟩

/-- Bridge `validTmemColsBool cols = true` to the declarative `TmemValidCols cols` proposition. -/
theorem tmemValidCols_of_bool {cols : Nat}
    (h : validTmemColsBool cols = true) :
    TmemValidCols cols := by
  unfold validTmemColsBool at h                             -- Unfold `cols == 32 || ... || cols == 512`
  unfold TmemValidCols                                      -- Unfold `cols = 32 ∨ ... ∨ cols = 512`
  simp only [Bool.or_eq_true, beq_iff_eq] at h              -- Convert boolean `||` / `==` into logical `∨` / `=`
  rcases h with (((h32 | h64) | h128) | h256) | h512        -- Reassociate into right-nested `∨`
  · exact Or.inl h32
  · exact Or.inr (Or.inl h64)
  · exact Or.inr (Or.inr (Or.inl h128))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h256)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr h512)))

/-- Check all non-`validStateMap` clauses of `TmemLifecycle cfg` in `O(blocks)` time. -/
def checkTmemLifecycleRest (cfg : ControlFlowCfg) : Bool :=
  let allocOk := match tmemAllocSites cfg with
    | [cols] =>
        validTmemColsBool cols &&
        decide (tmemDeallocSites cfg ≠ []) &&
        (tmemDeallocSites cfg).all (· == cols)
    | _ => false
  let cg2LaunchOk := (unlaunchedCg2AllocBlocks cfg).all fun aBlk =>
    certifyUnreachable cfg ((clusterSyncBlocks cfg).filter (· != aBlk)) 0 aBlk
  let cg2EntryOk := (cg2PreAllocInitPairs cfg).all fun (iBlk, aBlk) =>
    certifyUnreachable cfg ((clusterSyncBlocks cfg).filter (· != iBlk)) iBlk aBlk
  let cg2ExitOk := (unsyncedCg2DeallocBlocks cfg).all fun dBlk =>
    let postSyncs := (clusterSyncBlocks cfg).filter (· != dBlk)
    (returnBlocks cfg).all fun ret => certifyUnreachable cfg postSyncs dBlk ret
  let sinitOk := (List.range cfg.numShared).all fun s =>
    let rBlks := exposedSharedReadBlocks cfg s
    rBlks.isEmpty ||
    let doms := sharedInitDominators cfg s
    rBlks.all fun rBlk => certifyUnreachable cfg doms 0 rBlk
  allocOk && cg2LaunchOk && cg2EntryOk && cg2ExitOk && sinitOk && validMbarArrivalCounts cfg && checkLoopBackpressure cfg

/-- Check `TmemLifecycle cfg` against a precomputed `inv : StateMap` in `O(blocks)` time. -/
def checkTmemLifecycleWith (cfg : ControlFlowCfg) (inv : StateMap) : Bool :=
  let allocOk := match tmemAllocSites cfg with
    | [cols] =>
        validTmemColsBool cols &&
        decide (tmemDeallocSites cfg ≠ []) &&
        (tmemDeallocSites cfg).all (· == cols)
    | _ => false
  let cg2LaunchOk := (unlaunchedCg2AllocBlocks cfg).all fun aBlk =>
    certifyUnreachable cfg ((clusterSyncBlocks cfg).filter (· != aBlk)) 0 aBlk
  let cg2EntryOk := (cg2PreAllocInitPairs cfg).all fun (iBlk, aBlk) =>
    certifyUnreachable cfg ((clusterSyncBlocks cfg).filter (· != iBlk)) iBlk aBlk
  let cg2ExitOk := (unsyncedCg2DeallocBlocks cfg).all fun dBlk =>
    let postSyncs := (clusterSyncBlocks cfg).filter (· != dBlk)
    (returnBlocks cfg).all fun ret => certifyUnreachable cfg postSyncs dBlk ret
  let sinitOk := (List.range cfg.numShared).all fun s =>
    let rBlks := exposedSharedReadBlocks cfg s
    rBlks.isEmpty ||
    let doms := sharedInitDominators cfg s
    rBlks.all fun rBlk => certifyUnreachable cfg doms 0 rBlk
  allocOk && cg2LaunchOk && cg2EntryOk && cg2ExitOk && sinitOk && validMbarArrivalCounts cfg && validStateMap true cfg inv && checkLoopBackpressure cfg

/-- Reusable soundness theorem for `tmem_lifecycle` using a precomputed `inv : StateMap`. -/
theorem tmem_lifecycle_of_stateMap {cfg : ControlFlowCfg} {inv : StateMap}
    (hcheck : checkTmemLifecycleWith cfg inv = true) :
    TmemLifecycle cfg := by
  unfold checkTmemLifecycleWith at hcheck
  rcases Bool.and_eq_true_iff.mp hcheck with ⟨ha123456, hloop⟩
  rcases Bool.and_eq_true_iff.mp ha123456 with ⟨ha12345, hvalid⟩
  rcases Bool.and_eq_true_iff.mp ha12345 with ⟨ha1234, hmbarCnt⟩
  rcases Bool.and_eq_true_iff.mp ha1234 with ⟨ha123, hsinit⟩
  rcases Bool.and_eq_true_iff.mp ha123 with ⟨ha12, hexit⟩
  rcases Bool.and_eq_true_iff.mp ha12 with ⟨ha1, hentry⟩
  rcases Bool.and_eq_true_iff.mp ha1 with ⟨halloc, hlaunch⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, hmbarCnt, safeCtaExecution_of_stateMap hvalid, noUnbackpressuredLoop_of_check hloop⟩
  · cases hs : tmemAllocSites cfg with
    | nil => rw [hs] at halloc; contradiction
    | cons cols rest =>
        cases rest with
        | cons _ _ => rw [hs] at halloc; contradiction
        | nil =>
            rw [hs] at halloc
            rcases Bool.and_eq_true_iff.mp halloc with ⟨hv1, hallDealloc⟩
            rcases Bool.and_eq_true_iff.mp hv1 with ⟨hcols, hnonempty⟩
            refine ⟨cols, tmemValidCols_of_bool hcols, rfl, of_decide_eq_true hnonempty, ?_⟩
            intro d hd
            exact beq_iff_eq.mp (List.all_eq_true.mp hallDealloc d hd)
  · intro aBlk haBlk
    exact not_pathAvoiding_of_certify (List.all_eq_true.mp hlaunch aBlk haBlk)
  · intro iBlk aBlk hpair
    exact not_pathAvoiding_of_certify (List.all_eq_true.mp hentry (iBlk, aBlk) hpair)
  · intro dBlk hdBlk ret hret
    have hd := List.all_eq_true.mp hexit dBlk hdBlk
    exact not_pathAvoiding_of_certify (List.all_eq_true.mp hd ret hret)
  · intro s rBlk hsite
    unfold sharedReadSites at hsite
    rcases List.mem_flatMap.mp hsite with ⟨s', hs', hmap⟩
    rcases List.mem_map.mp hmap with ⟨rBlk', hrBlk', hpair⟩
    injection hpair with hsEq hrEq; subst hsEq hrEq
    have hsOk := List.all_eq_true.mp hsinit s' hs'
    rcases Bool.or_eq_true_iff.mp hsOk with hemp | hallR
    · rw [List.isEmpty_iff] at hemp; rw [hemp] at hrBlk'; contradiction
    · exact not_pathAvoiding_of_certify (List.all_eq_true.mp hallR rBlk' hrBlk')

/-- Reusable soundness theorem for `tmem_lifecycle` from a chunked `validStateMap` proof and `checkTmemLifecycleRest`. -/
theorem tmem_lifecycle_of_certs {cfg : ControlFlowCfg} {inv : StateMap}
    (hvalid : validStateMap true cfg inv = true)
    (hrest : checkTmemLifecycleRest cfg = true) :
    TmemLifecycle cfg := by
  have hcheck : checkTmemLifecycleWith cfg inv = true := by
    unfold checkTmemLifecycleRest at hrest
    unfold checkTmemLifecycleWith
    dsimp only at hrest ⊢
    simp only [Bool.and_eq_true] at hrest ⊢
    rcases hrest with ⟨h123456, hloop⟩
    exact ⟨⟨h123456, hvalid⟩, hloop⟩
  exact tmem_lifecycle_of_stateMap hcheck

open Lean Elab Command Meta in
/-- Precomputes `cfgStateMap : StateMap` in compiled `MetaM` bytecode (`addDecl` certificate
    checked in Lean's kernel by `validStateMap` inside `tmem_lifecycle_of_stateMap`). -/
elab "cfg_def_state_map " c:ident : command => do
  Command.liftTermElabM do                                -- Enter Lean's term-elaboration environment
    let ns ← getCurrNamespace                             -- Read current namespace (`CudaOxide.Generated`)
    let cExpr ← Term.elabTerm (← `($c:ident)) (some (mkConst ``ControlFlowCfg)) -- Resolve `controlFlowCfg`
    let cVal ← unsafe evalExpr ControlFlowCfg (mkConst ``ControlFlowCfg) cExpr  -- Evaluate CFG in native code
    let smVal := inferStateMap cVal                       -- Compute 1-summary-per-block `StateMap` in native code
    let stListTy ← Meta.mkAppM ``List #[mkConst ``CtaState]
    let smTy ← Meta.mkAppM ``List #[stListTy]
    addDecl <| Declaration.defnDecl {                     -- Emit `cfgStateMap` constant (verified by `validStateMap` via `rfl`)
      name := ns ++ `cfgStateMap, levelParams := [], type := smTy, value := toExpr smVal,
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }

end CudaOxide.Proofs.ControlFlow
