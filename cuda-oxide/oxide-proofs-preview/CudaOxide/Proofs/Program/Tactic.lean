/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Proofs.Program.Vc

/-!
# `mir_def_sym_table`, Witness Binders & `mir_vc` Tactic (`CudaOxide.Proofs.Program.Tactic`)
-/
namespace CudaOxide.Proofs.Program
open CudaOxide.Mir.Program
open CudaOxide.Contracts.Program

open Lean Elab Tactic Meta in
/-- Collapse `@OfNat.ofNat Nat (lit n) _` wrappers into 1-node raw `Literal.natVal n` literals (`8x` smaller AST). -/
private partial def stripOfNatExpr (e : Expr) : Expr :=
  match e with
  | .app (.app (.app (.const ``OfNat.ofNat _) (.const ``Nat _)) lit@(.lit (.natVal _))) _ => lit
  | .app f a => .app (stripOfNatExpr f) (stripOfNatExpr a)
  | .lam n t b bi => .lam n (stripOfNatExpr t) (stripOfNatExpr b) bi
  | .forallE n t b bi => .forallE n (stripOfNatExpr t) (stripOfNatExpr b) bi
  | .letE n t v b nd => .letE n (stripOfNatExpr t) (stripOfNatExpr v) (stripOfNatExpr b) nd
  | .mdata m b => .mdata m (stripOfNatExpr b)
  | .proj s i b => .proj s i (stripOfNatExpr b)
  | _ => e

open Lean Elab Tactic Meta in
/-- Precomputes `symTable`, `symSummary`, `symMemEvents`, `symAssertEvents`, `symTmemEvents`,
    `symRankEvents`, `mirSummary_eq`, and chunked `mirValidWitness` (`16` blocks per kernel
    `type_checker` arena) ONCE per module.

    **Complexity guardrail for future maintainers**: Keep expensive fixed-point / summary searches
    in compiled `MetaM` (`evalExpr`) and verify them in the Lean kernel via linear `O(blocks)`
    zip passes, `Assoc16` / `NatSet16` buckets, and `16`-block `rfl` chunks so `350+`-block
    Blackwell kernels stay fast (`< 10m` cold) and under CI's `16 GB` RAM budget. -/
elab "mir_def_sym_table " f:ident : command => do
  Command.liftTermElabM do                                -- Enter Lean's term-elaboration environment
    let ns ← getCurrNamespace                             -- Read current namespace (`CudaOxide.Generated`)
    let fExpr ← Term.elabTerm (← `($f:ident)) (some (mkConst ``MirFunc)) -- Resolve `mirFunc` identifier to an `Expr`
    let fVal ← unsafe evalExpr MirFunc (mkConst ``MirFunc) fExpr -- Evaluate `mirFunc` into a native compiled value
    let tblVal := stabilizeSymTable fVal (inferSymTable fVal) -- Infer + stabilize `symTable` in compiled native code
    let invTy := mkConst ``SymBlockInv
    let mut invConsts : Array Expr := #[]
    for h : i in [0 : tblVal.length] do                   -- Emit one small `symInv_i` constant per basic block
      let invName := ns ++ Name.mkSimple s!"symInv_{i}"   -- so `symTable.getD b` unfolds only block `b` in `whnf`
      addDecl <| Declaration.defnDecl {
        name := invName, levelParams := [], type := invTy, value := stripOfNatExpr (toExpr tblVal[i]),
        hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
      invConsts := invConsts.push (mkConst invName)
    let tblTy ← Meta.mkAppM ``List #[invTy]
    let tblSpine ← Meta.mkListLit invTy invConsts.toList  -- Build `[symInv_0, symInv_1, ...]` list spine
    let symTblName := ns ++ `symTable
    addDecl <| Declaration.defnDecl {                     -- Register `symTable` in the Lean environment
      name := symTblName, levelParams := [], type := tblTy, value := tblSpine,
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let sumVal := computeMirStaticSummary fVal            -- Compute `MirStaticSummary` ONCE in compiled native code
    let sumName := ns ++ `symSummary
    addDecl <| Declaration.defnDecl {
      name := sumName, levelParams := [], type := mkConst ``MirStaticSummary,
      value := stripOfNatExpr (toExpr sumVal),
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let (memVal, assVal, tmemVal) := collectSymAllEventsWith fVal sumVal tblVal
    let memTy ← Meta.mkAppM ``List #[mkConst ``SymMemEvent]
    addAndCompile <| Declaration.defnDecl {
      name := ns ++ `symMemEvents, levelParams := [], type := memTy, value := stripOfNatExpr (toExpr memVal),
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let assTy ← Meta.mkAppM ``List #[mkConst ``SymAssertEvent]
    addAndCompile <| Declaration.defnDecl {
      name := ns ++ `symAssertEvents, levelParams := [], type := assTy, value := stripOfNatExpr (toExpr assVal),
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let tmemTy ← Meta.mkAppM ``List #[mkConst ``SymTmemEvent]
    addAndCompile <| Declaration.defnDecl {
      name := ns ++ `symTmemEvents, levelParams := [], type := tmemTy, value := stripOfNatExpr (toExpr tmemVal),
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let rankTy ← Meta.mkAppM ``List #[mkConst ``SymRankEvent]
    let rankVal := collectSymRankEvents fVal tblVal       -- Pre-collect 2-CTA `map_shared_rank` peer-rank events
    addAndCompile <| Declaration.defnDecl {
      name := ns ++ `symRankEvents, levelParams := [], type := rankTy, value := stripOfNatExpr (toExpr rankVal),
      hints := ReducibilityHints.abbrev, safety := DefinitionSafety.safe }
    let sumExpr := mkConst sumName
    let sumEqLhs ← Meta.mkAppM ``computeMirStaticSummary #[fExpr]
    let sumEqTy ← Meta.mkEq sumEqLhs sumExpr
    let sumEqName := ns ++ `mirSummary_eq
    let reflSum ← Meta.mkEqRefl sumExpr
    addDecl <| Declaration.thmDecl {
      name := sumEqName, levelParams := [], type := sumEqTy, value := reflSum }
    if validSymFuncHeader fVal tblVal then                -- When `validSymFuncHeader` holds, check `16`-block `rfl` chunks
      let tblExpr := mkConst symTblName                   -- using pre-bound `symSummary` (`ZERO` repeated summary scans!)
      let trueExpr := mkConst ``Bool.true
      let reflTrue ← Meta.mkEqRefl trueExpr
      let hdrLhs ← Meta.mkAppM ``validSymFuncHeader #[fExpr, tblExpr]
      let hdrTy ← Meta.mkEq hdrLhs trueExpr
      let hdrName := ns ++ `mirValidHdr
      addDecl <| Declaration.thmDecl {
        name := hdrName, levelParams := [], type := hdrTy, value := reflTrue }
      let chunkSz : Nat := 16
      let numChunks := (fVal.blocks.length + chunkSz - 1) / chunkSz
      let mut accBound : Nat := 0
      let mut accPf ← do
        let zExpr := mkRawNatLit 0
        let lhs0 ← Meta.mkAppM ``validSymBlockRangeWith #[fExpr, sumExpr, tblExpr, zExpr, zExpr]
        let ty0 ← Meta.mkEq lhs0 trueExpr
        let nm0 := ns ++ `mirValidChkBase
        addDecl <| Declaration.thmDecl { name := nm0, levelParams := [], type := ty0, value := reflTrue }
        pure (mkConst nm0)
      let mut allOk := true
      for c in [0 : numChunks] do
        if allOk then
          let start := c * chunkSz
          if validSymBlockRangeWith fVal sumVal tblVal start chunkSz then
            let sExpr := mkRawNatLit start
            let cExpr := mkRawNatLit chunkSz
            let chkLhs ← Meta.mkAppM ``validSymBlockRangeWith #[fExpr, sumExpr, tblExpr, sExpr, cExpr]
            let chkTy ← Meta.mkEq chkLhs trueExpr
            let chkName := ns ++ Name.mkSimple s!"mirValidChk_{c}"
            addDecl <| Declaration.thmDecl {
              name := chkName, levelParams := [], type := chkTy, value := reflTrue }
            accPf ← Meta.mkAppOptM ``validSymBlockRangeWith_append #[
              some fExpr, some sumExpr, some tblExpr, some (mkRawNatLit accBound), some cExpr,
              some accPf, some (mkConst chkName)]
            accBound := accBound + chunkSz
          else
            allOk := false
      if allOk then
        let lenLhs ← Meta.mkAppM ``List.length #[← Meta.mkAppM ``MirFunc.blocks #[fExpr]]
        let leGoal ← Meta.mkAppM ``LE.le #[lenLhs, mkRawNatLit accBound]
        let lePf ← Meta.mkDecideProof leGoal
        let fullPf ← Meta.mkAppOptM ``validSymFunc_of_range_with #[
          some fExpr, some sumExpr, some tblExpr, some (mkRawNatLit accBound),
          some (mkConst sumEqName), some (mkConst hdrName), some lePf, some accPf]
        let fullLhs ← Meta.mkAppM ``validSymFunc #[fExpr, tblExpr]
        let fullTy ← Meta.mkEq fullLhs trueExpr
        addDecl <| Declaration.thmDecl {
          name := ns ++ `mirValidWitness, levelParams := [], type := fullTy, value := fullPf }

open Lean Elab Tactic Meta in
/-- Generic `MetaM` witness binder: evaluates closed `lhs` to native value of type `α`,
    unifies `rhs` with `toExpr v`, and closes `lhs = rhs` in the kernel via `rfl`. -/
def mirBindGoal (α : Type) [ToExpr α] : TacticM Unit := withMainContext do
  let tgt ← instantiateMVars (← getMainTarget)            -- Read the current proof goal (`lhs = ?rhs`)
  let some (ty, lhs, rhs) := tgt.eq? | throwError "mir_bind: expected equality goal"
  let v ← unsafe evalExpr α ty lhs                        -- Compute the concrete list/number `v` in compiled code
  let vExpr := stripOfNatExpr (toExpr v)                  -- Strip `OfNat.ofNat` wrappers for compact proof terms
  let _ ← isDefEq rhs vExpr                               -- Assign `?rhs := vExpr` in O(1)
  closeMainGoal `mir_bind (← Meta.mkEqRefl vExpr)         -- Hand `Eq.refl` straight to Lean's C++ kernel (skipping Meta WHNF)

elab "mir_bind_nat"          : tactic => mirBindGoal Nat
elab "mir_bind_events"       : tactic => mirBindGoal (List SymMemEvent)
elab "mir_bind_pairs"        : tactic => mirBindGoal (List (SymMemEvent × SymMemEvent))
elab "mir_bind_shared_pairs" : tactic => mirBindGoal (List (SymMemEvent × SymMemEvent × Bool × Option (SymInt × SymInt)))
elab "mir_bind_asserts"      : tactic => mirBindGoal (List SymAssertEvent)
elab "mir_bind_tmem"         : tactic => mirBindGoal (List SymTmemEvent)
elab "mir_bind_ranks"        : tactic => mirBindGoal (List SymRankEvent)
elab "mir_bind_writes"       : tactic => mirBindGoal (Option (List SymWriteLeaf))

open Lean Elab Tactic Meta in
/-- Close a ground equality goal `lhs = rhs` by constructing `@Eq.refl _ rhs` in `O(1)`
    so Lean's C++ kernel checks `lhs ≡ rhs` asynchronously on a parallel worker thread
    without running a duplicate interpreted `MetaM` `isDefEq` pass during elaboration. -/
elab "mir_refl_rhs" : tactic => withMainContext do
  let tgt ← instantiateMVars (← getMainTarget)
  let some (_, _, rhs) := tgt.eq? | throwError "mir_refl_rhs: expected equality goal"
  closeMainGoal `mir_refl_rhs (← Meta.mkEqRefl rhs)

theorem pow2_8       : (2 : Nat) ^ 8        = 256 := rfl
theorem pow2_16      : (2 : Nat) ^ 16       = 65536 := rfl
theorem pow2_32      : (2 : Nat) ^ 32       = 4294967296 := rfl
theorem pow2_64      : (2 : Nat) ^ 64       = 18446744073709551616 := rfl
theorem pow2_succ_8  : (2 : Nat) ^ (7 + 1)  = 256 := rfl
theorem pow2_succ_16 : (2 : Nat) ^ (15 + 1) = 65536 := rfl
theorem pow2_succ_32 : (2 : Nat) ^ (31 + 1) = 4294967296 := rfl
theorem pow2_succ_64 : (2 : Nat) ^ (63 + 1) = 18446744073709551616 := rfl

/-- Power-of-two bitmask identities (`x &&& (2^k - 1) = x % 2^k`) unfolded in `O(1)` by `mir_vc`. -/
theorem land_mask_1          (a : Nat) : a &&& 1          = a % 2          := Nat.and_two_pow_sub_one_eq_mod a 1
theorem land_mask_3          (a : Nat) : a &&& 3          = a % 4          := Nat.and_two_pow_sub_one_eq_mod a 2
theorem land_mask_7          (a : Nat) : a &&& 7          = a % 8          := Nat.and_two_pow_sub_one_eq_mod a 3
theorem land_mask_15         (a : Nat) : a &&& 15         = a % 16         := Nat.and_two_pow_sub_one_eq_mod a 4
theorem land_mask_31         (a : Nat) : a &&& 31         = a % 32         := Nat.and_two_pow_sub_one_eq_mod a 5
theorem land_mask_63         (a : Nat) : a &&& 63         = a % 64         := Nat.and_two_pow_sub_one_eq_mod a 6
theorem land_mask_127        (a : Nat) : a &&& 127        = a % 128        := Nat.and_two_pow_sub_one_eq_mod a 7
theorem land_mask_255        (a : Nat) : a &&& 255        = a % 256        := Nat.and_two_pow_sub_one_eq_mod a 8
theorem land_mask_511        (a : Nat) : a &&& 511        = a % 512        := Nat.and_two_pow_sub_one_eq_mod a 9
theorem land_mask_1023       (a : Nat) : a &&& 1023       = a % 1024       := Nat.and_two_pow_sub_one_eq_mod a 10
theorem land_mask_4095       (a : Nat) : a &&& 4095       = a % 4096       := Nat.and_two_pow_sub_one_eq_mod a 12
theorem land_mask_16383      (a : Nat) : a &&& 16383      = a % 16384      := Nat.and_two_pow_sub_one_eq_mod a 14
theorem land_mask_65535      (a : Nat) : a &&& 65535      = a % 65536      := Nat.and_two_pow_sub_one_eq_mod a 16
theorem land_mask_1073741823 (a : Nat) : a &&& 1073741823 = a % 1073741824 := Nat.and_two_pow_sub_one_eq_mod a 30
theorem land_mask_4294967295 (a : Nat) : a &&& 4294967295 = a % 4294967296 := Nat.and_two_pow_sub_one_eq_mod a 32
theorem land_mask_1_rev      (a : Nat) : 1          &&& a = a % 2          := by rw [Nat.and_comm, land_mask_1]
theorem land_mask_3_rev      (a : Nat) : 3          &&& a = a % 4          := by rw [Nat.and_comm, land_mask_3]
theorem land_mask_7_rev      (a : Nat) : 7          &&& a = a % 8          := by rw [Nat.and_comm, land_mask_7]
theorem land_mask_15_rev     (a : Nat) : 15         &&& a = a % 16         := by rw [Nat.and_comm, land_mask_15]
theorem land_mask_31_rev     (a : Nat) : 31         &&& a = a % 32         := by rw [Nat.and_comm, land_mask_31]
theorem land_mask_63_rev     (a : Nat) : 63         &&& a = a % 64         := by rw [Nat.and_comm, land_mask_63]
theorem land_mask_127_rev    (a : Nat) : 127        &&& a = a % 128        := by rw [Nat.and_comm, land_mask_127]
theorem land_mask_255_rev    (a : Nat) : 255        &&& a = a % 256        := by rw [Nat.and_comm, land_mask_255]
theorem land_mask_65535_rev  (a : Nat) : 65535      &&& a = a % 65536      := by rw [Nat.and_comm, land_mask_65535]

/-- Disjoint bitwise-OR identity: when `a` is a multiple of `2^k` (low `k` bits zero) and
    `b < 2^k` (bits `≥ k` zero), `a ||| b = a + b`. Used by `mir_mul_mono` on bit-split indices. -/
theorem or_eq_add_of_mod_two_pow {a b : Nat} (k : Nat) (ha : a % (2 ^ k) = 0) (hb : b < 2 ^ k) :
    a ||| b = a + b := by
  let q := a / 2 ^ k                                      -- Factor `a` as `q * 2^k` using `a % 2^k = 0`
  have ha1 : a = 2 ^ k * q := by
    have hd := Nat.div_add_mod a (2 ^ k)                  -- Standard Euclidean identity `2^k * (a / 2^k) + a % 2^k = a`
    rw [ha, Nat.add_zero] at hd                           -- Remainder `a % 2^k` is `0`
    exact hd.symm
  have ha2 : a = q * 2 ^ k := by rw [ha1, Nat.mul_comm]
  apply Nat.eq_of_testBit_eq                              -- Prove `a ||| b = a + b` bit-by-bit across all bit indices `j`
  intro j
  have lhs_eq : (a ||| b).testBit j = ((q * 2 ^ k).testBit j || b.testBit j) := by
    rw [← ha2, Nat.testBit_or]                            -- Bit `j` of `a ||| b` is the boolean OR of bit `j` of each
  have rhs_eq : (a + b).testBit j = if j < k then b.testBit j else q.testBit (j - k) := by
    rw [ha1, Nat.testBit_two_pow_mul_add q hb j]          -- Adding `b < 2^k` to `2^k * q` never carries across bit `k`
  rw [lhs_eq, rhs_eq, Nat.testBit_mul_two_pow]
  by_cases hjk : j < k                                    -- Split: low bit `j < k` vs. high bit `k ≤ j`
  · have hnk : ¬(k ≤ j) := by omega                       -- Low bit `j < k`: `(q * 2^k).testBit j` is `false`
    simp [hjk, hnk]
  · have hkj : k ≤ j := by omega                          -- High bit `k ≤ j`: `b.testBit j` is `false` since `b < 2^k ≤ 2^j`
    have hbj : b.testBit j = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by omega) hkj))
    simp [hjk, hkj, hbj]

/-- Symmetric disjoint bitwise-OR identity when `a < 2^k` and `b % 2^k = 0`. -/
theorem or_eq_add_of_lt_two_pow {a b : Nat} (k : Nat) (ha : a < 2 ^ k) (hb : b % (2 ^ k) = 0) :
    a ||| b = a + b := by
  rw [Nat.or_comm, or_eq_add_of_mod_two_pow k hb ha, Nat.add_comm] -- Commute operands and reuse `or_eq_add_of_mod_two_pow`

/-- Tight upper bound `(2^32 - 1)^2` on the product of any two 32-bit quantities, leaving
    `≥ 2^32` headroom below `2^64` so `a * b + c < 2^64` holds for every 32-bit offset `c`. -/
theorem mul_lt_u64_of_u32 {a b : Nat} (ha : a < 4294967296) (hb : b < 4294967296) :
    a * b ≤ 18446744065119617025 := by
  have ha' : a ≤ 4294967295 := by omega                   -- Convert strict `< 2^32` to `≤ 2^32 - 1`
  have hb' : b ≤ 4294967295 := by omega                   -- Same for `b`
  exact Nat.mul_le_mul ha' hb'                            -- Multiply both upper bounds via `Nat.mul_le_mul`

/-- Strict right-multiplication step: `a₁ < a₂` implies `a₁ * b + b ≤ a₂ * b` (`(a₁ + 1) * b ≤ a₂ * b`). -/
theorem mul_add_le_mul_right {a₁ a₂ : Nat} (b : Nat) (h : a₁ < a₂) :
    a₁ * b + b ≤ a₂ * b := by
  have h1 : a₁ + 1 ≤ a₂ := h                              -- `a₁ < a₂` is definitionally `a₁ + 1 ≤ a₂` in `Nat`
  have hm := Nat.mul_le_mul_right b h1                    -- Multiply both sides on the right by `b`
  rwa [Nat.add_mul, Nat.one_mul] at hm                    -- Expand `(a₁ + 1) * b` into `a₁ * b + b`

/-- Strict left-multiplication step: `b₁ < b₂` implies `a * b₁ + a ≤ a * b₂` (`a * (b₁ + 1) ≤ a * b₂`). -/
theorem mul_add_le_mul_left (a : Nat) {b₁ b₂ : Nat} (h : b₁ < b₂) :
    a * b₁ + a ≤ a * b₂ := by
  have h1 : b₁ + 1 ≤ b₂ := h                              -- `b₁ < b₂` is definitionally `b₁ + 1 ≤ b₂` in `Nat`
  have hm := Nat.mul_le_mul_left a h1                     -- Multiply both sides on the left by `a`
  rwa [Nat.mul_add, Nat.mul_one] at hm                    -- Expand `a * (b₁ + 1)` into `a * b₁ + a`

/-- Right-factor equality bridge for strict `<` (`b₁ = b₂` across `% 2^64` casts, `a₁ < a₂`). -/
theorem mul_lt_right_of_eq {a₁ a₂ b₁ b₂ : Nat} (hb : b₁ = b₂) (ha : a₁ < a₂) :
    a₁ * b₁ + b₁ ≤ a₂ * b₂ := by
  subst hb                                                -- Unify `b₂` with `b₁`
  exact mul_add_le_mul_right b₁ ha                        -- Apply strict right-multiplication step

/-- Right-factor equality bridge for `≤` (`b₁ = b₂`, `a₁ ≤ a₂`). -/
theorem mul_le_right_of_eq {a₁ a₂ b₁ b₂ : Nat} (hb : b₁ = b₂) (ha : a₁ ≤ a₂) :
    a₁ * b₁ ≤ a₂ * b₂ := by
  subst hb                                                -- Unify `b₂` with `b₁`
  exact Nat.mul_le_mul_right b₁ ha                        -- Apply monotone right multiplication

/-- Left-factor equality bridge for strict `<` (`a₁ = a₂`, `b₁ < b₂`). -/
theorem mul_lt_left_of_eq {a₁ a₂ b₁ b₂ : Nat} (ha : a₁ = a₂) (hb : b₁ < b₂) :
    a₁ * b₁ + a₁ ≤ a₂ * b₂ := by
  subst ha                                                -- Unify `a₂` with `a₁`
  exact mul_add_le_mul_left a₁ hb                         -- Apply strict left-multiplication step

/-- Left-factor equality bridge for `≤` (`a₁ = a₂`, `b₁ ≤ b₂`). -/
theorem mul_le_left_of_eq {a₁ a₂ b₁ b₂ : Nat} (ha : a₁ = a₂) (hb : b₁ ≤ b₂) :
    a₁ * b₁ ≤ a₂ * b₂ := by
  subst ha                                                -- Unify `a₂` with `a₁`
  exact Nat.mul_le_mul_left a₁ hb                         -- Apply monotone left multiplication

/-- Commuted cross-factor bridge (`b₁ = a₂`, `a₁ < b₂` -> `a₁ * b₁ + b₁ ≤ a₂ * b₂`). -/
theorem mul_lt_comm_right {a₁ b₁ a₂ b₂ : Nat} (hb : b₁ = a₂) (ha : a₁ < b₂) :
    a₁ * b₁ + b₁ ≤ a₂ * b₂ := by
  subst hb                                                -- Unify `a₂` with `b₁`
  rw [Nat.mul_comm b₁ b₂]                                 -- Commute `b₁ * b₂` into `b₂ * b₁`
  exact mul_add_le_mul_right b₁ ha                        -- Apply strict right-multiplication step

/-- Commuted cross-factor bridge for `≤` (`b₁ = a₂`, `a₁ ≤ b₂` -> `a₁ * b₁ ≤ a₂ * b₂`). -/
theorem mul_le_comm_right {a₁ b₁ a₂ b₂ : Nat} (hb : b₁ = a₂) (ha : a₁ ≤ b₂) :
    a₁ * b₁ ≤ a₂ * b₂ := by
  subst hb                                                -- Unify `a₂` with `b₁`
  rw [Nat.mul_comm b₁ b₂]                                 -- Commute `b₁ * b₂` into `b₂ * b₁`
  exact Nat.mul_le_mul_right b₁ ha                        -- Apply monotone right multiplication

/-- Symmetric commuted cross-factor bridge (`a₁ = b₂`, `b₁ < a₂` -> `a₁ * b₁ + a₁ ≤ a₂ * b₂`). -/
theorem mul_lt_comm_left {a₁ b₁ a₂ b₂ : Nat} (ha : a₁ = b₂) (hb : b₁ < a₂) :
    a₁ * b₁ + a₁ ≤ a₂ * b₂ := by
  subst ha                                                -- Unify `b₂` with `a₁`
  rw [Nat.mul_comm a₂ a₁]                                 -- Commute `a₂ * a₁` into `a₁ * a₂`
  exact mul_add_le_mul_left a₁ hb                         -- Apply strict left-multiplication step

/-- Symmetric commuted cross-factor bridge for `≤` (`a₁ = b₂`, `b₁ ≤ a₂` -> `a₁ * b₁ ≤ a₂ * b₂`). -/
theorem mul_le_comm_left {a₁ b₁ a₂ b₂ : Nat} (ha : a₁ = b₂) (hb : b₁ ≤ a₂) :
    a₁ * b₁ ≤ a₂ * b₂ := by
  subst ha                                                -- Unify `b₂` with `a₁`
  rw [Nat.mul_comm a₂ a₁]                                 -- Commute `a₂ * a₁` into `a₁ * a₂`
  exact Nat.mul_le_mul_left a₁ hb                         -- Apply monotone left multiplication

/-- Direct product congruence across `% 2^64` casts (`a₁ = a₂`, `b₁ = b₂` -> `a₁ * b₁ = a₂ * b₂`). -/
theorem mul_eq_of_eq {a₁ b₁ a₂ b₂ : Nat} (ha : a₁ = a₂) (hb : b₁ = b₂) :
    a₁ * b₁ = a₂ * b₂ := by
  subst ha; subst hb; rfl

/-- Commuted product congruence across `% 2^64` casts (`a₁ = b₂`, `b₁ = a₂` -> `a₁ * b₁ = a₂ * b₂`). -/
theorem mul_eq_of_comm_eq {a₁ b₁ a₂ b₂ : Nat} (ha : a₁ = b₂) (hb : b₁ = a₂) :
    a₁ * b₁ = a₂ * b₂ := by
  subst ha; subst hb; exact Nat.mul_comm a₁ b₁

/-- One row's exclusive end is at or before the next row's start. -/
theorem mul_row_gap_of_lt {r₁ r₂ width : Nat} (h : r₁ < r₂) :
    r₁ * width + width ≤ r₂ * width := by
  have hstep : r₁ + 1 ≤ r₂ := by omega                          -- Strict `<` on `Nat` implies `r₁ + 1 ≤ r₂`
  have hmul := Nat.mul_le_mul_right width hstep                  -- Multiply both sides by non-negative `width`
  have hrow : (r₁ + 1) * width = r₁ * width + width := by       -- Expand `(r₁ + 1) * width` for linear arithmetic
    rw [Nat.add_mul, Nat.one_mul]
  omega                                                          -- Close `r₁ * width + width ≤ r₂ * width`

/-- Commuted form of `mul_row_gap_of_lt`. -/
theorem mul_row_gap_comm_of_lt {r₁ r₂ width : Nat} (h : r₁ < r₂) :
    width * r₁ + width ≤ width * r₂ := by
  simpa only [Nat.mul_comm width r₁, Nat.mul_comm width r₂] using
    (mul_row_gap_of_lt h : r₁ * width + width ≤ r₂ * width)

/-- Crossed product form of `mul_row_gap_of_lt` for a right-side row stride. -/
theorem mul_row_gap_cross_of_lt {r₁ r₂ width : Nat} (h : r₁ < r₂) :
    r₁ * width + width ≤ width * r₂ := by
  calc
    r₁ * width + width ≤ r₂ * width := mul_row_gap_of_lt h
    _ = width * r₂ := Nat.mul_comm r₂ width

/-- Bound a row extent when the index stride does not exceed the logical width. -/
theorem nat_mul_extent_of_factor_le {stride width height len : Nat}
    (hstride : stride ≤ width) (hbound : width * height ≤ len) :
    height * stride ≤ len := by
  calc
    height * stride ≤ height * width := Nat.mul_le_mul_left height hstride
    _ = width * height := Nat.mul_comm height width
    _ ≤ len := hbound

/-- Commute the factors in a product bound. -/
theorem nat_mul_bound_comm {a b len : Nat} (hbound : a * b ≤ len) :
    b * a ≤ len := by
  simpa [Nat.mul_comm] using hbound

/-- Convert the padded-width contract into a bound for a ceil-half row stride. -/
theorem nat_mul_half_extent_bound {width height len : Nat}
    (hbound : (width + 1) * height ≤ 2 * len) :
    height * ((width + 1) / 2) ≤ len := by
  have hdiv : 2 * ((width + 1) / 2) ≤ width + 1 := by omega
  have hscaled : 2 * (height * ((width + 1) / 2)) ≤ (width + 1) * height := by
    calc
      2 * (height * ((width + 1) / 2)) = height * (2 * ((width + 1) / 2)) := by ac_rfl
      _ ≤ height * (width + 1) := Nat.mul_le_mul_left height hdiv
      _ = (width + 1) * height := Nat.mul_comm height (width + 1)
  omega

theorem nat_mul_wrapped_half_extent_bound {width height len : Nat}
    (hbound : (width + 1) * height ≤ 2 * len)
    (hwidth : width + 1 < 2^64) :
    height * (((width + 1) % 2^64) / 2) ≤ len := by
  rw [Nat.mod_eq_of_lt hwidth]
  exact nat_mul_half_extent_bound hbound

/-- Bound a word-wrapped half-stride index under the padded-width contract. -/
private theorem checkerboard_half_index_oob_bound
    {row col width height len : Nat}
    (hrow : row < height) (hcol : col < width)
    (hlen : len < 2^64)
    (hbound : (width + 1) * height ≤ 2 * len) :
    ((row * ((width + 1) / 2) % 2^64 + col / 2) % 2^64) < len := by
  let stride := (width + 1) / 2
  have hExtent : height * stride ≤ len :=
    nat_mul_half_extent_bound (by simpa [stride] using hbound)
  have hcolHalf : col / 2 < stride := by
    dsimp [stride]
    omega
  have hrowProduct : row * stride < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow (by omega : 0 < stride)
    have hmul' : row * stride < height * stride := hmul
    omega
  have hindex : row * stride + col / 2 < len := by
    have hstep : row + 1 ≤ height := by omega
    have hrowGap : row * stride + stride ≤ height * stride := by
      calc
        row * stride + stride = (row + 1) * stride := by
          rw [Nat.add_mul, Nat.one_mul]
        _ = stride * (row + 1) := Nat.mul_comm _ _
        _ ≤ stride * height := Nat.mul_le_mul_left stride hstep
        _ = height * stride := Nat.mul_comm _ _
    omega
  rw [Nat.mod_eq_of_lt hrowProduct, Nat.mod_eq_of_lt (by omega : row * stride + col / 2 < 2^64)]
  exact hindex

/-- Bound a half-stride index from an explicit stride and row-extent bound. -/
private theorem checkerboard_stride_index_oob_bound
    {row col stride height len : Nat}
    (hrow : row < height) (hcolHalf : col / 2 < stride)
    (hlen : len < 2^64)
    (hbound : height * stride ≤ len) :
    ((row * stride % 2^64 + col / 2) % 2^64) < len := by
  have hrowProduct : row * stride < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow (by omega : 0 < stride)
    have hmul' : row * stride < height * stride := hmul
    omega
  have hindex : row * stride + col / 2 < len := by
    have hstep : row + 1 ≤ height := by omega
    have hrowGap : row * stride + stride ≤ height * stride := by
      calc
        row * stride + stride = (row + 1) * stride := by
          rw [Nat.add_mul, Nat.one_mul]
        _ = stride * (row + 1) := Nat.mul_comm _ _
        _ ≤ stride * height := Nat.mul_le_mul_left stride hstep
        _ = height * stride := Nat.mul_comm _ _
    omega
  rw [Nat.mod_eq_of_lt hrowProduct, Nat.mod_eq_of_lt (by omega : row * stride + col / 2 < 2^64)]
  exact hindex

/-- Bound a wrapped half-stride index using the ordinary width-times-height contract. -/
private theorem checkerboard_half_index_oob_product
    {row col width height len : Nat}
    (hrow : row < height) (hcol : col < width)
    (hlen : len < 2^64) (hwidth : width + 1 < 2^64)
    (hbound : width * height ≤ len) :
    ((row * (((width + 1) % 2^64) / 2) % 2^64 + col / 2) % 2^64) < len := by
  rw [Nat.mod_eq_of_lt hwidth]
  let stride := (width + 1) / 2
  have hstride : stride ≤ width := by
    dsimp [stride]
    omega
  have hExtent : height * stride ≤ len :=
    nat_mul_extent_of_factor_le hstride hbound
  have hcolHalf : col / 2 < stride := by
    dsimp [stride]
    omega
  simpa [stride] using
    (checkerboard_stride_index_oob_bound hrow hcolHalf hlen hExtent)

/-- Include the zero-stride wrap case when `width + 1` is a word-sized overflow. -/
private theorem checkerboard_half_index_oob_product_word
    {row col width height len : Nat}
    (hrow : row < height) (hcol : col < width)
    (hlen : len < 2^64) (hbound : width * height ≤ len) :
    ((row * (((width + 1) % 2^64) / 2) % 2^64 + (col % 2^64) / 2) % 2^64) < len := by
  have hheight : 0 < height := by omega
  have hwidthLe : width ≤ len := by
    have hmul := Nat.mul_le_mul_left width hheight
    simp only [Nat.mul_one] at hmul
    omega
  have hcolWord : col % 2^64 = col := Nat.mod_eq_of_lt (by omega)
  rw [hcolWord]
  have hwidthLt : width < 2^64 := by omega
  by_cases hplus : width + 1 < 2^64
  · exact checkerboard_half_index_oob_product hrow hcol hlen hplus hbound
  · have hplusEq : width + 1 = 2^64 := by omega
    have hcolHalf : col / 2 < len := by omega
    have hcolHalfWord : col / 2 < 2^64 := by omega
    have hwrapped : (width + 1) % 2^64 = 0 := by
      calc
        (width + 1) % 2^64 = (2^64) % 2^64 := by rw [hplusEq]
        _ = 0 := Nat.mod_self _
    rw [hwrapped]
    simp only [Nat.zero_div, Nat.mul_zero, Nat.zero_mod, Nat.zero_add]
    rw [Nat.mod_eq_of_lt hcolHalfWord]
    exact hcolHalf

/-- Preserve the word-wrapped ceil-half stride used by MIR indices. -/
private theorem checkerboard_half_index_oob_word
    {row col width height len : Nat}
    (hrow : row < height) (hcol : col < width)
    (hlen : len < 2^64)
    (hwidth : width + 1 < 2^64)
    (hbound : (width + 1) * height ≤ 2 * len) :
    ((row * (((width + 1) % 2^64) / 2) % 2^64 + (col % 2^64) / 2) % 2^64) < len := by
  have hcolWord : col % 2^64 = col := Nat.mod_eq_of_lt (by omega)
  rw [Nat.mod_eq_of_lt hwidth, hcolWord]
  exact checkerboard_half_index_oob_bound hrow hcol hlen hbound

/-- Prove the wrapped ceil-half index from the equivalent explicit half-stride contract. -/
private theorem checkerboard_half_index_oob_div2
    {row col width height len half : Nat}
    (hrow : row < height) (hcol : col < width)
    (hlen : len < 2^64) (hlenSmall : len ≤ 2^63 - 1)
    (hlower : width ≤ 2 * half) (hupper : 2 * half < width + 2)
    (hbound : half * height ≤ len) :
    ((row * (((width + 1) % 2^64) / 2) % 2^64 + (col % 2^64) / 2) % 2^64) < len := by
  have hstride : (width + 1) / 2 = half := by omega
  have hcolHalf : col / 2 < half := by omega
  have hheight : 1 ≤ height := by omega
  have hhalfLe : half ≤ len := by
    calc
      half = half * 1 := by omega
      _ ≤ half * height := Nat.mul_le_mul_left half hheight
      _ ≤ len := hbound
  have hwidth : width + 1 < 2^64 := by omega
  have hExtent : height * half ≤ len := by
    calc
      height * half = half * height := Nat.mul_comm _ _
      _ ≤ len := hbound
  have hcolWord : col % 2^64 = col := Nat.mod_eq_of_lt (by omega)
  rw [Nat.mod_eq_of_lt hwidth, hcolWord, hstride]
  exact checkerboard_stride_index_oob_bound hrow hcolHalf hlen hExtent

/-- A row's largest half-index is below the next row's first half-index. -/
theorem nat_mul_div_half_row_gap {r₁ r₂ width y : Nat}
    (hrow : r₁ < r₂) (hy : y < width) :
    r₁ * (width + 1) / 2 + y / 2 < r₂ * (width + 1) / 2 := by
  have hstep : r₁ + 1 ≤ r₂ := by omega
  have hprod := Nat.mul_le_mul_right (width + 1) hstep
  have hmul : r₁ * (width + 1) + (width + 1) ≤ r₂ * (width + 1) := by
    simpa [Nat.add_mul, Nat.one_mul] using hprod
  omega

/-- A checkerboard index uniquely identifies a cell inside its rectangular extent. -/
theorem checkerboard_index_injective {x₁ y₁ x₂ y₂ width : Nat}
    (hy₁ : y₁ < width) (hy₂ : y₂ < width)
    (hpar₁ : (x₁ + y₁) % 2 = 0) (hpar₂ : (x₂ + y₂) % 2 = 0)
    (hidx : x₁ * (width + 1) / 2 + y₁ / 2 =
      x₂ * (width + 1) / 2 + y₂ / 2) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  by_cases h₁₂ : x₁ < x₂
  · have hgap := nat_mul_div_half_row_gap h₁₂ hy₁
    omega
  · by_cases h₂₁ : x₂ < x₁
    · have hgap := nat_mul_div_half_row_gap h₂₁ hy₂
      omega
    · have hx : x₁ = x₂ := by omega
      subst x₂
      constructor
      · rfl
      · omega

/-- Checkerboard indices are injective when both cells have the same parity. -/
theorem checkerboard_index_injective_of_same_parity {x₁ y₁ x₂ y₂ width : Nat}
    (hy₁ : y₁ < width) (hy₂ : y₂ < width)
    (hpar : (x₁ + y₁) % 2 = (x₂ + y₂) % 2)
    (hidx : x₁ * (width + 1) / 2 + y₁ / 2 =
      x₂ * (width + 1) / 2 + y₂ / 2) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  by_cases h₁₂ : x₁ < x₂
  · have hgap := nat_mul_div_half_row_gap h₁₂ hy₁
    omega
  · by_cases h₂₁ : x₂ < x₁
    · have hgap := nat_mul_div_half_row_gap h₂₁ hy₂
      omega
    · have hx : x₁ = x₂ := by omega
      subst x₂
      have hpar' : y₁ % 2 = y₂ % 2 := by omega
      constructor
      · rfl
      · omega

/-- A row-major linear index uniquely identifies its row and in-row column. -/
theorem row_major_index_injective {row₁ col₁ row₂ col₂ width : Nat}
    (hcol₁ : col₁ < width) (hcol₂ : col₂ < width)
    (hidx : row₁ * width + col₁ = row₂ * width + col₂) :
    row₁ = row₂ ∧ col₁ = col₂ := by
  by_cases h₁₂ : row₁ < row₂
  · have hstep : row₁ + 1 ≤ row₂ := by omega
    have hmul := Nat.mul_le_mul_right width hstep
    have hgap : row₁ * width + width ≤ row₂ * width := by
      simpa [Nat.add_mul, Nat.one_mul] using hmul
    omega
  · by_cases h₂₁ : row₂ < row₁
    · have hstep : row₂ + 1 ≤ row₁ := by omega
      have hmul := Nat.mul_le_mul_right width hstep
      have hgap : row₂ * width + width ≤ row₁ * width := by
        simpa [Nat.add_mul, Nat.one_mul] using hmul
      omega
    · have hrow : row₁ = row₂ := by omega
      subst row₂
      have hcol : col₁ = col₂ := by omega
      exact ⟨rfl, hcol⟩

/-- A word-wrapped row-major index is injective within a bounded rectangle. -/
private theorem row_major_word_index_injective
    {row₁ col₁ row₂ col₂ width height : Nat}
    (hrow₁ : row₁ < height) (hrow₂ : row₂ < height)
    (hcol₁ : col₁ < width) (hcol₂ : col₂ < width)
    (hprod : width * height ≤ 2^63 - 1)
    (hidx :
      ((row₁ * width % 2^64 + col₁) % 2^64) =
      ((row₂ * width % 2^64 + col₂) % 2^64)) :
    row₁ = row₂ ∧ col₁ = col₂ := by
  have hwidth : 0 < width := by omega
  have hrowProduct₁ : row₁ * width < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow₁ hwidth
    have hmul' : row₁ * width < width * height := by
      simpa [Nat.mul_comm] using hmul
    omega
  have hrowProduct₂ : row₂ * width < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow₂ hwidth
    have hmul' : row₂ * width < width * height := by
      simpa [Nat.mul_comm] using hmul
    omega
  have hindex₁ : row₁ * width + col₁ < 2^64 := by
    have hbound : row₁ * width + width ≤ width * height := by
      have hstep : row₁ + 1 ≤ height := by omega
      calc
        row₁ * width + width = (row₁ + 1) * width := by
          rw [Nat.add_mul, Nat.one_mul]
        _ = width * (row₁ + 1) := Nat.mul_comm _ _
        _ ≤ width * height := Nat.mul_le_mul_left width hstep
    omega
  have hindex₂ : row₂ * width + col₂ < 2^64 := by
    have hbound : row₂ * width + width ≤ width * height := by
      have hstep : row₂ + 1 ≤ height := by omega
      calc
        row₂ * width + width = (row₂ + 1) * width := by
          rw [Nat.add_mul, Nat.one_mul]
        _ = width * (row₂ + 1) := Nat.mul_comm _ _
        _ ≤ width * height := Nat.mul_le_mul_left width hstep
    omega
  simp only [Nat.mod_eq_of_lt hrowProduct₁, Nat.mod_eq_of_lt hrowProduct₂,
    Nat.mod_eq_of_lt hindex₁, Nat.mod_eq_of_lt hindex₂] at hidx
  exact row_major_index_injective hcol₁ hcol₂ hidx

/-- A half-column row-major index is injective on checkerboard cells. -/
theorem checkerboard_half_index_injective {row₁ col₁ row₂ col₂ stride : Nat}
    (hcol₁ : col₁ / 2 < stride) (hcol₂ : col₂ / 2 < stride)
    (hpar : (row₁ + col₁) % 2 = (row₂ + col₂) % 2)
    (hidx : row₁ * stride + col₁ / 2 = row₂ * stride + col₂ / 2) :
    row₁ = row₂ ∧ col₁ = col₂ := by
  have hinj := row_major_index_injective hcol₁ hcol₂ hidx
  obtain ⟨hrow, hhalf⟩ := hinj
  subst row₂
  have hrem : col₁ % 2 = col₂ % 2 := by omega
  constructor
  · rfl
  · omega

/-- Bound a row-plus-column sum when its rectangular half-stride extent fits. -/
private theorem checkerboard_half_sum_lt_word {row col stride height : Nat}
    (hrow : row < height) (hcol : col < 2 * stride)
    (hstride : 0 < stride) (hheight : 0 < height)
    (hprod : height * stride ≤ 2^63 - 1) :
    row + col < 2^64 := by
  by_cases hheightOne : height = 1
  · have hrowZero : row = 0 := by omega
    have hstrideBound : stride ≤ 2^63 - 1 := by simpa [hheightOne] using hprod
    omega
  · have hheightTwo : 2 ≤ height := by omega
    have hheightBound : height ≤ height * stride := by
      have h := Nat.mul_le_mul_left height (by omega : 1 ≤ stride)
      simpa using h
    have hstrideDouble : 2 * stride ≤ height * stride :=
      Nat.mul_le_mul_right stride hheightTwo
    omega

/-- Bound the wrapped row-major half-column index by its rectangular extent. -/
private theorem checkerboard_half_index_lt_word {row col stride height : Nat}
    (hrow : row < height) (hcol : col < 2 * stride)
    (hprod : height * stride ≤ 2^63 - 1) :
    row * stride + col / 2 < 2^64 := by
  have hstep : row + 1 ≤ height := by omega
  have hmul := Nat.mul_le_mul_right stride hstep
  have hgap : row * stride + stride ≤ height * stride := by
    simpa [Nat.add_mul, Nat.one_mul] using hmul
  have hhalf : col / 2 < stride := by omega
  omega

/-- Positivity of a half-stride follows from a positive full width bounded by twice it. -/
private theorem checkerboard_stride_pos_of_width {width stride : Nat}
    (hwidth : 0 < width) (hbound : width ≤ 2 * stride) : 0 < stride := by omega

/-- A product bound keeps the increment used by a ceil-half stride inside a machine word. -/
private theorem checkerboard_width_succ_lt_word {width height : Nat}
    (hheight : 0 < height) (hprod : width * height ≤ 2^63 - 1) :
    width + 1 < 2^64 := by
  have hwidth : width ≤ width * height := by
    have h := Nat.mul_le_mul_left width (by omega : 1 ≤ height)
    simpa using h
  omega

/-- Convert a wrapped ceil-half expression into its full-width bound. -/
private theorem checkerboard_width_le_double_wrapped_half {width numerator : Nat}
    (hplus : numerator = width + 1) (hnumerator : numerator < 2^64) :
    width ≤ 2 * ((numerator % 2^64) / 2) := by
  rw [Nat.mod_eq_of_lt hnumerator, hplus]
  omega

/-- A guarded row-end index bounds every in-range column in the same row. -/
theorem row_block_index_lt_of_end_bound {row width col len : Nat}
    (hrow : row < 16) (hwidth : width < 2^32)
    (hcol : col < width)
    (hend : ((row * width % 2^64 + (width - 1)) % 2^64) < len) :
    ((row * width % 2^64 + col) % 2^64) < len := by
  have hrowLe : row ≤ 15 := by omega
  have hwidthLe : width ≤ 2^32 - 1 := by omega
  have hprod : row * width ≤ 15 * (2^32 - 1) :=
    Nat.mul_le_mul hrowLe hwidthLe
  have hsum : row * width + (width - 1) < 2^64 := by omega
  have hprodLt : row * width < 2^64 := by omega
  rw [Nat.mod_eq_of_lt hprodLt, Nat.mod_eq_of_lt hsum] at hend
  have hcolLe : col ≤ width - 1 := by omega
  have hidxLe : row * width + col ≤ row * width + (width - 1) :=
    Nat.add_le_add_left hcolLe _
  have hidxLt : row * width + col < len := Nat.lt_of_le_of_lt hidxLe hend
  have hidxWord : row * width + col < 2^64 := by omega
  rw [Nat.mod_eq_of_lt hprodLt, Nat.mod_eq_of_lt hidxWord]
  exact hidxLt

/-- A checked final row also bounds earlier rows with a fixed column offset. -/
theorem row_offset_index_lt_of_end_bound {row maxRow width col len : Nat}
    (hrow : row ≤ maxRow) (hmaxRow : maxRow < 2^32)
    (hwidth : width < 2^32) (hcol : col < 16)
    (hend : ((maxRow * width % 2^64 + col) % 2^64) < len) :
    ((col + row * width % 2^64) % 2^64) < len := by
  have hmaxLe : maxRow ≤ 2^32 - 1 := by omega
  have hwidthLe : width ≤ 2^32 - 1 := by omega
  have hprodBound : maxRow * width ≤ (2^32 - 1) * (2^32 - 1) :=
    Nat.mul_le_mul hmaxLe hwidthLe
  have hrowProdLe : row * width ≤ maxRow * width :=
    Nat.mul_le_mul_right width hrow
  have hprodLt : maxRow * width < 2^64 := by omega
  have hrowProdLt : row * width < 2^64 := by omega
  have hendIndexLt : maxRow * width + col < 2^64 := by omega
  have hrowIndexLt : row * width + col < 2^64 := by omega
  rw [Nat.mod_eq_of_lt hprodLt, Nat.mod_eq_of_lt hendIndexLt] at hend
  have hindexLe : row * width + col ≤ maxRow * width + col :=
    Nat.add_le_add_right hrowProdLe col
  have hindexLt : row * width + col < len :=
    Nat.lt_of_le_of_lt hindexLe hend
  have htarget :
      (col + row * width % 2^64) % 2^64 = row * width + col := by
    rw [Nat.mod_eq_of_lt hrowProdLt, Nat.add_comm col (row * width)]
    exact Nat.mod_eq_of_lt hrowIndexLt
  rw [htarget]
  exact hindexLt

/-- Lift an unwrapped row-end bound to its equivalent wrapped word index. -/
theorem row_offset_end_bound_of_plain {maxRow width col len : Nat}
    (hmaxRow : maxRow < 2^32) (hwidth : width < 2^32) (hcol : col < 16)
    (hend : maxRow * width + col < len) :
    ((maxRow * width % 2^64 + col) % 2^64) < len := by
  have hmaxLe : maxRow ≤ 2^32 - 1 := by omega
  have hwidthLe : width ≤ 2^32 - 1 := by omega
  have hprodBound : maxRow * width ≤ (2^32 - 1) * (2^32 - 1) :=
    Nat.mul_le_mul hmaxLe hwidthLe
  have hprodLt : maxRow * width < 2^64 := by omega
  have hsumLt : maxRow * width + col < 2^64 := by omega
  rw [Nat.mod_eq_of_lt hprodLt, Nat.mod_eq_of_lt hsumLt]
  exact hend

/-- Transport a strict upper bound across an equality. -/
private theorem checkerboard_lt_of_eq_right {a b c : Nat}
    (hab : a = b) (hbc : b < c) : a < c := by omega

/-- Reducing a word-wrapped sum modulo two preserves its parity. -/
private theorem checkerboard_word_mod_parity (n : Nat) :
    (n % 2^64) % 2 = n % 2 := by omega

/-- The generated parity formula may reverse the two summands. -/
private theorem checkerboard_word_mod_parity_add_comm (a b : Nat) :
    ((a + b) % 2^64) % 2 = (b + a) % 2 := by
  calc
    ((a + b) % 2^64) % 2 = (a + b) % 2 :=
      checkerboard_word_mod_parity (a + b)
    _ = (b + a) % 2 := by rw [Nat.add_comm]

/-- Reversing the checkerboard summands also preserves the wrapped parity form. -/
private theorem checkerboard_word_mod_parity_add_comm_wrapped (a b : Nat) :
    ((a + b) % 2^64) % 2 = ((b + a) % 2^64) % 2 := by omega

/-- Transport nonzeroness through an equality. -/
private theorem checkerboard_ne_zero_of_eq {a b : Nat}
    (hab : a = b) (hb : b ≠ 0) : a ≠ 0 := by omega

private theorem checkerboard_ne_zero_of_zero_ne {a : Nat}
    (ha : 0 ≠ a) : a ≠ 0 := by omega

/-- Reorient a product bound for the checkerboard injectivity theorem. -/
private theorem checkerboard_mul_comm_le {a b limit : Nat}
    (hbound : a * b ≤ limit) : b * a ≤ limit := by
  simpa [Nat.mul_comm] using hbound

/-- A wrapped half-column index is injective within a bounded checkerboard extent. -/
theorem checkerboard_half_word_index_injective {row₁ col₁ row₂ col₂ stride height : Nat}
    (hrow₁ : row₁ < height) (hrow₂ : row₂ < height)
    (hcol₁ : col₁ < 2 * stride) (hcol₂ : col₂ < 2 * stride)
    (hstride : 0 < stride) (hheight : 0 < height)
    (hprod : height * stride ≤ 2^63 - 1)
    (hpar : ((row₁ + col₁) % 2^64) % 2 =
      ((row₂ + col₂) % 2^64) % 2)
    (hidx :
      ((row₁ * stride % 2^64 + col₁ / 2) % 2^64) =
      ((row₂ * stride % 2^64 + col₂ / 2) % 2^64)) :
    row₁ = row₂ ∧ col₁ = col₂ := by
  have hsum₁ := checkerboard_half_sum_lt_word hrow₁ hcol₁ hstride hheight hprod
  have hsum₂ := checkerboard_half_sum_lt_word hrow₂ hcol₂ hstride hheight hprod
  have hhalf₁ : col₁ / 2 < stride := by omega
  have hhalf₂ : col₂ / 2 < stride := by omega
  have hindex₁ := checkerboard_half_index_lt_word hrow₁ hcol₁ hprod
  have hindex₂ := checkerboard_half_index_lt_word hrow₂ hcol₂ hprod
  have hrowProduct₁ : row₁ * stride < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow₁ hstride
    omega
  have hrowProduct₂ : row₂ * stride < 2^64 := by
    have hmul := Nat.mul_lt_mul_of_pos_right hrow₂ hstride
    omega
  have hpar' : (row₁ + col₁) % 2 = (row₂ + col₂) % 2 := by
    rw [Nat.mod_eq_of_lt hsum₁, Nat.mod_eq_of_lt hsum₂] at hpar
    exact hpar
  have hidx' := hidx
  simp only [Nat.mod_eq_of_lt hrowProduct₁, Nat.mod_eq_of_lt hrowProduct₂,
    Nat.mod_eq_of_lt hindex₁, Nat.mod_eq_of_lt hindex₂] at hidx'
  exact checkerboard_half_index_injective hhalf₁ hhalf₂ hpar' hidx'

/-- A nonzero remainder modulo two is the odd parity class. -/
theorem nat_mod_two_ne_zero_eq_one {n : Nat} (h : n % 2 ≠ 0) : n % 2 = 1 := by
  omega

/-- The row stride used by a checkerboard index cannot wrap when the rectangle fits a slice. -/
theorem checkerboard_row_product_bound {x y width height : Nat}
    (hx : x < height) (hy : y < width)
    (hprod : width * height ≤ 2^63 - 1) :
    x * (width + 1) < 2^64 := by
  have hw : 1 ≤ width := by omega
  have hbound : height ≤ width * height := by
    have := Nat.mul_le_mul_right height hw
    simpa using this
  have hmul : x * (width + 1) < height * (width + 1) :=
    Nat.mul_lt_mul_of_pos_right hx (by omega)
  have hstride : height * (width + 1) = width * height + height := by
    calc
      height * (width + 1) = height * width + height := by rw [Nat.mul_add, Nat.mul_one]
      _ = width * height + height := by rw [Nat.mul_comm height width]
  omega

/-- A nonempty rectangle fitting in the signed slice range has a non-wrapping row stride. -/
theorem checkerboard_stride_bound {width height : Nat}
    (hh : 0 < height) (_hy : 0 < width)
    (hprod : width * height ≤ 2^63 - 1) :
    width + 1 < 2^64 := by
  have hbound : width ≤ width * height := by
    have := Nat.mul_le_mul_left width (by omega : 1 ≤ height)
    simpa using this
  omega

/-- Checkerboard indices remain injective when their machine-word wraps are explicit. -/
theorem checkerboard_word_index_injective {x₁ y₁ x₂ y₂ width height : Nat}
    (hx₁ : x₁ < height) (hy₁ : y₁ < width)
    (hx₂ : x₂ < height) (hy₂ : y₂ < width)
    (hprod : width * height ≤ 2^63 - 1)
    (hpar : ((y₁ + x₁) % 2^64) % 2 =
      ((y₂ + x₂) % 2^64) % 2)
    (hidx :
      ((x₁ * ((width + 1) % 2^64) % 2^64) / 2 + y₁ / 2) % 2^64 =
      ((x₂ * ((width + 1) % 2^64) % 2^64) / 2 + y₂ / 2) % 2^64) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  have hheight : 0 < height := by omega
  have hwidth : 0 < width := by omega
  have hstride := checkerboard_stride_bound hheight hwidth hprod
  have hrow₁ := checkerboard_row_product_bound hx₁ hy₁ hprod
  have hrow₂ := checkerboard_row_product_bound hx₂ hy₂ hprod
  have hheightBound : height ≤ width * height := by
    have := Nat.mul_le_mul_right height (by omega : 1 ≤ width)
    simpa using this
  have hwidthBound : width ≤ width * height := by
    have := Nat.mul_le_mul_left width (by omega : 1 ≤ height)
    simpa using this
  have hsum₁ : y₁ + x₁ < 2^64 := by omega
  have hsum₂ : y₂ + x₂ < 2^64 := by omega
  have hpar' :
      (x₁ + y₁) % 2 = (x₂ + y₂) % 2 := by
    have hp := hpar
    rw [Nat.mod_eq_of_lt hsum₁, Nat.mod_eq_of_lt hsum₂] at hp
    simpa [Nat.add_comm] using hp
  have hidx' := hidx
  simp only [Nat.mod_eq_of_lt hstride, Nat.mod_eq_of_lt hrow₁,
    Nat.mod_eq_of_lt hrow₂] at hidx'
  have hindex₁ : x₁ * (width + 1) / 2 + y₁ / 2 < 2^64 := by omega
  have hindex₂ : x₂ * (width + 1) / 2 + y₂ / 2 < 2^64 := by omega
  rw [Nat.mod_eq_of_lt hindex₁, Nat.mod_eq_of_lt hindex₂] at hidx'
  exact checkerboard_index_injective_of_same_parity hy₁ hy₂ hpar' hidx'

open Lean Elab Tactic Meta in
/-- Recover the two coordinates from a checkerboard index equality. -/
elab "mir_checkerboard" : tactic => withMainContext do
  let binaryArgs (e : Expr) (op : Name) : Option (Expr × Expr) :=
    if e.isAppOfArity ``HAdd.hAdd 6 && op == ``Nat.add then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMul.hMul 6 && op == ``Nat.mul then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HDiv.hDiv 6 && op == ``Nat.div then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMod.hMod 6 && op == ``Nat.mod then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity op 2 then
      let args := e.getAppArgs
      some (args[0]!, args[1]!)
    else
      none
  let stripWordMod (e : Expr) : Expr :=
    match binaryArgs e ``Nat.mod with
    | some (n, m) =>
        if m.nat? == some 18446744073709551616 then n else e
    | none =>
        match binaryArgs e ``HMod.hMod with
        | some (n, m) => if m.nat? == some 18446744073709551616 then n else e
        | none => e
  let divByTwo (e : Expr) : Option Expr := do
    let (n, d) ← binaryArgs e ``Nat.div
    if d.nat? == some 2 then some n else none
  let addOne (e : Expr) : Option Expr := do
    let (a, b) ← binaryArgs e ``Nat.add
    if b.nat? == some 1 then some a
    else if a.nat? == some 1 then some b
    else none
  let decodeIndex (e : Expr) : Option (Expr × Expr × Expr) := do
    let (row, col) ← binaryArgs (stripWordMod e) ``Nat.add
    let rowNumerator ← divByTwo row
    let y ← divByTwo col
    let (x, stride) ← binaryArgs (stripWordMod rowNumerator) ``Nat.mul
    let stride := stripWordMod stride
    let width ← addOne stride
    some (x, y, width)
  let decodeHalfIndex (e : Expr) : Option (Expr × Expr × Expr) := do
    let (rowProduct, colDiv) ← binaryArgs (stripWordMod e) ``Nat.add
    let col ← divByTwo colDiv
    let (row, stride) ← binaryArgs (stripWordMod rowProduct) ``Nat.mul
    some (row, col, stripWordMod stride)
  let prove (prop : Expr) : TacticM (Option Expr) := do
    let directProof ← withMainContext do
      let mut found : Option Expr := none
      for decl in (← getLCtx) do
        if found.isNone then
          let ty ← instantiateMVars decl.type
          if ← isDefEq ty prop then
            found := some decl.toExpr
      pure found
    if let some proof := directProof then
      return some proof
    let parityGoal ← IO.mkRef false
    prop.forEach fun sub => do
      if sub.isAppOfArity ``HMod.hMod 6 &&
          sub.getAppArgs[5]!.nat? == some 2 then parityGoal.set true
      if sub.isAppOfArity ``Nat.mod 2 &&
          sub.getAppArgs[1]!.nat? == some 2 then parityGoal.set true
    let saved ← getGoals
    try
      let goal ← mkFreshExprMVar prop
      let mut mvarId := goal.mvarId!
      let mut dropIds : Array FVarId := #[]
      for decl in (← mvarId.getDecl).lctx do
        if !decl.isImplementationDetail then
          let ty ← instantiateMVars decl.type
          let hasIte ← IO.mkRef false
          let hasNontrivialMod ← IO.mkRef false
          let hasParityMod ← IO.mkRef false
          ty.forEach fun sub => do
            if sub.isAppOfArity ``ite 5 then hasIte.set true
            if sub.isAppOfArity ``HMod.hMod 6 then
              let divisor := sub.getAppArgs[5]!
              if divisor.nat? != some 2 then hasNontrivialMod.set true
              else hasParityMod.set true
            if sub.isAppOfArity ``Nat.mod 2 then
              let divisor := sub.getAppArgs[1]!
              if divisor.nat? != some 2 then hasNontrivialMod.set true
              else hasParityMod.set true
          let isComplexEquality := ty.isAppOfArity ``Eq 3 &&
            (← hasNontrivialMod.get) &&
            !((← parityGoal.get) && (← hasParityMod.get))
          if (← hasIte.get) || ty.isAppOfArity ``Or 2 || isComplexEquality then
            dropIds := dropIds.push decl.fvarId
      mvarId ← mvarId.tryClearMany dropIds
      setGoals [mvarId]
      withOptions (fun opts => opts.set `maxHeartbeats 5000) do
        evalTactic (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      let pf ← instantiateMVars goal
      setGoals saved
      if solved then pure (some pf) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let proveProductBound (width height : Expr) : TacticM (Option Expr) := withMainContext do
    let product ← mkAppM ``Nat.mul #[width, height]
    let limit := toExpr (2^63 - 1)
    let mut lower? : Option (Expr × Expr) := none
    let mut result? : Option Expr := none
    for decl in (← getLCtx) do
      let ty ← instantiateMVars decl.type
      if ty.isAppOfArity ``LE.le 4 then
        let args := ty.getAppArgs
        let lhs := args[2]!
        let rhs := args[3]!
        if ← isDefEq lhs product then
          if ← isDefEq rhs limit then
            result? := some decl.toExpr
          else
            lower? := some (rhs, decl.toExpr)
    if result?.isNone then
      if let some (middle, lowerProof) := lower? then
        for decl in (← getLCtx) do
          if result?.isNone then
            let ty ← instantiateMVars decl.type
            if ty.isAppOfArity ``LE.le 4 then
              let args := ty.getAppArgs
              if (← isDefEq args[2]! middle) && (← isDefEq args[3]! limit) then
                result? := some (← mkAppM ``Nat.le_trans #[lowerProof, decl.toExpr])
    if result?.isNone then
      for decl in (← getLCtx) do
        if result?.isNone then
          let ty ← whnfR (← instantiateMVars decl.type)
          if ty.isAppOfArity ``LE.le 4 then
            let args := ty.getAppArgs
            let boundProduct := args[2]!
            let boundLimit := args[3]!
            if let some (left, right) := binaryArgs boundProduct ``Nat.mul then
              let boundWidth? ←
                if (← isDefEq right height) then pure (some (left, false))
                else if (← isDefEq left height) then pure (some (right, true))
                else pure none
              if let some (boundWidth, reversed) := boundWidth? then
                let hwidth ← prove (← mkAppM ``LE.le #[width, boundWidth])
                if let some hwidth := hwidth then
                  let hmul ← mkAppM ``Nat.mul_le_mul_right #[height, hwidth]
                  let hboundProduct ←
                    if reversed then
                      mkAppM ``nat_mul_bound_comm #[decl.toExpr]
                    else
                      pure decl.toExpr
                  let hbound ← mkAppM ``Nat.le_trans #[hmul, hboundProduct]
                  let hlimit ←
                    if ← isDefEq boundLimit limit then
                      pure (some (← mkAppM ``Nat.le_refl #[limit]))
                    else
                      prove (← mkAppM ``LE.le #[boundLimit, limit])
                  if let some hlimit := hlimit then
                    result? := some (← mkAppM ``Nat.le_trans #[hbound, hlimit])
    pure result?
  let provePaddedHalfProductBound (width height stride : Expr) :
      TacticM (Option Expr) := withMainContext do
    let limit := toExpr (2^63 - 1)
    for decl in (← getLCtx) do
      let ty ← whnfR (← instantiateMVars decl.type)
      if ty.isAppOfArity ``LE.le 4 then
        let args := ty.getAppArgs
        let lhs := args[2]!
        let rhs := args[3]!
        let lhsParts := binaryArgs lhs ``Nat.mul
        if let some (paddedWidth, boundHeight) := lhsParts then
          if let some boundWidth := addOne paddedWidth then
            if (← isDefEq boundWidth width) && (← isDefEq boundHeight height) then
              let rhsParts := binaryArgs rhs ``Nat.mul
              if let some (two, len) := rhsParts then
                if ← isDefEq two (toExpr (2 : Nat)) then
                  let widthPlusOne ← mkAppM ``Nat.add #[width, toExpr (1 : Nat)]
                  let hwidth ← prove (← mkAppM ``LT.lt
                    #[widthPlusOne, toExpr (2^64)])
                  let hlen ← prove (← mkAppM ``LE.le #[len, limit])
                  if let (some hwidth, some hlen) := (hwidth, hlen) then
                    let extent ← mkAppM ``nat_mul_wrapped_half_extent_bound
                      #[decl.toExpr, hwidth]
                    let target ← mkAppM ``LE.le
                      #[← mkAppM ``Nat.mul #[height, stride], len]
                    if ← isDefEq (← inferType extent) target then
                      let extentComm ← mkAppM ``nat_mul_bound_comm #[extent]
                      return some (← mkAppM ``Nat.le_trans #[extentComm, hlen])
    pure none
  let parityValueProof (parity input : Expr) : TacticM (Option (Nat × Expr)) := withMainContext do
    let zero := toExpr (0 : Nat)
    let one := toExpr (1 : Nat)
    let rawInput := stripWordMod input
    let rawParity ← mkAppM ``Nat.mod #[rawInput, toExpr (2 : Nat)]
    let wrapParity ← mkAppOptM ``checkerboard_word_mod_parity #[some rawInput]
    let reversedParity? ←
      if let some (a, b) := binaryArgs rawInput ``Nat.add then
        let reversedInput ← mkAppM ``Nat.add #[b, a]
        let reversedParity ← mkAppM ``Nat.mod #[reversedInput, toExpr (2 : Nat)]
        let reversedWrap ← mkAppOptM ``checkerboard_word_mod_parity_add_comm
          #[some a, some b]
        pure (some (reversedParity, reversedWrap))
      else
        pure none
    let reversedWordParity? ←
      if let some (a, b) := binaryArgs rawInput ``Nat.add then
        let reversedInput ← mkAppM ``Nat.add #[b, a]
        let reversedWordSum ← mkAppM ``HMod.hMod #[reversedInput, toExpr (2^64)]
        let reversedWordParity ← mkAppM ``HMod.hMod #[reversedWordSum, toExpr (2 : Nat)]
        let reversedWrap ← mkAppOptM ``checkerboard_word_mod_parity_add_comm_wrapped
          #[some a, some b]
        pure (some (reversedWordParity, reversedWrap))
      else
        pure none
    let mut nonzero? : Option Expr := none
    for decl in (← getLCtx) do
      let ty ← whnfR (← instantiateMVars decl.type)
      if ty.isAppOfArity ``Eq 3 then
        let args := ty.getAppArgs
        if (← isDefEq args[1]! parity) && (← isDefEq args[2]! zero) then
          return some (0, decl.toExpr)
        if (← isDefEq args[1]! parity) && (← isDefEq args[2]! one) then
          return some (1, decl.toExpr)
        if (← isDefEq args[2]! parity) && (← isDefEq args[1]! zero) then
          return some (0, ← mkAppM ``Eq.symm #[decl.toExpr])
        if (← isDefEq args[2]! parity) && (← isDefEq args[1]! one) then
          return some (1, ← mkAppM ``Eq.symm #[decl.toExpr])
        if (← isDefEq args[1]! rawParity) && (← isDefEq args[2]! zero) then
          let proof ← mkAppM ``Eq.trans #[wrapParity, decl.toExpr]
          return some (0, proof)
        if (← isDefEq args[2]! rawParity) && (← isDefEq args[1]! zero) then
          let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
          let proof ← mkAppM ``Eq.trans #[wrapParity, rawProof]
          return some (0, proof)
        if (← isDefEq args[1]! rawParity) && (← isDefEq args[2]! one) then
          let proof ← mkAppM ``Eq.trans #[wrapParity, decl.toExpr]
          return some (1, proof)
        if (← isDefEq args[2]! rawParity) && (← isDefEq args[1]! one) then
          let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
          let proof ← mkAppM ``Eq.trans #[wrapParity, rawProof]
          return some (1, proof)
        if let some (reversedWordParity, reversedWrap) := reversedWordParity? then
          if (← isDefEq args[1]! reversedWordParity) && (← isDefEq args[2]! zero) then
            let proof ← mkAppM ``Eq.trans #[reversedWrap, decl.toExpr]
            return some (0, proof)
          if (← isDefEq args[2]! reversedWordParity) && (← isDefEq args[1]! zero) then
            let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
            let proof ← mkAppM ``Eq.trans #[reversedWrap, rawProof]
            return some (0, proof)
          if (← isDefEq args[1]! reversedWordParity) && (← isDefEq args[2]! one) then
            let proof ← mkAppM ``Eq.trans #[reversedWrap, decl.toExpr]
            return some (1, proof)
          if (← isDefEq args[2]! reversedWordParity) && (← isDefEq args[1]! one) then
            let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
            let proof ← mkAppM ``Eq.trans #[reversedWrap, rawProof]
            return some (1, proof)
        if let some (reversedParity, reversedWrap) := reversedParity? then
          if (← isDefEq args[1]! reversedParity) && (← isDefEq args[2]! zero) then
            let proof ← mkAppM ``Eq.trans #[reversedWrap, decl.toExpr]
            return some (0, proof)
          if (← isDefEq args[2]! reversedParity) && (← isDefEq args[1]! zero) then
            let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
            let proof ← mkAppM ``Eq.trans #[reversedWrap, rawProof]
            return some (0, proof)
          if (← isDefEq args[1]! reversedParity) && (← isDefEq args[2]! one) then
            let proof ← mkAppM ``Eq.trans #[reversedWrap, decl.toExpr]
            return some (1, proof)
          if (← isDefEq args[2]! reversedParity) && (← isDefEq args[1]! one) then
            let rawProof ← mkAppM ``Eq.symm #[decl.toExpr]
            let proof ← mkAppM ``Eq.trans #[reversedWrap, rawProof]
            return some (1, proof)
      if ty.isAppOfArity ``Not 1 then
        let negated := ty.getAppArgs[0]!
        if negated.isAppOfArity ``Eq 3 then
          let args := negated.getAppArgs
          if (← isDefEq args[1]! parity) && (← isDefEq args[2]! zero) then
            nonzero? := some decl.toExpr
          if (← isDefEq args[2]! parity) && (← isDefEq args[1]! zero) then
            nonzero? := some decl.toExpr
          if let some (reversedParity, reversedWrap) := reversedWordParity? then
            if (← isDefEq args[1]! reversedParity) && (← isDefEq args[2]! zero) then
              nonzero? := some (← mkAppOptM ``checkerboard_ne_zero_of_eq
                #[some parity, some reversedParity, some reversedWrap, some decl.toExpr])
            if (← isDefEq args[2]! reversedParity) && (← isDefEq args[1]! zero) then
              let negatedProof ← mkAppOptM ``checkerboard_ne_zero_of_zero_ne
                #[some reversedParity, some decl.toExpr]
              nonzero? := some (← mkAppOptM ``checkerboard_ne_zero_of_eq
                #[some parity, some reversedParity, some reversedWrap, some negatedProof])
    for (value, numeral) in #[(0, zero), (1, one)] do
      let proposition ← mkAppM ``Eq #[parity, numeral]
      if let some proof ← prove proposition then
        return some (value, proof)
    if let some proof := nonzero? then
      let oddProof ← mkAppOptM ``nat_mod_two_ne_zero_eq_one #[some input, some proof]
      return some (1, oddProof)
    pure none
  let mut result? : Option (Expr × Expr) := none
  let ltArgs (ty : Expr) : Option (Expr × Expr) :=
    if ty.isAppOfArity ``LT.lt 4 then
      let args := ty.getAppArgs
      some (args[2]!, args[3]!)
    else if ty.isAppOfArity ``Nat.lt 2 then
      let args := ty.getAppArgs
      some (args[0]!, args[1]!)
    else
      none
  for decl in (← getLCtx) do
    if result?.isNone && !decl.isImplementationDetail then
      let ty ← instantiateMVars decl.type
      if ty.isAppOfArity ``Eq 3 then
        let args := ty.getAppArgs
        if let (some (row₁, col₁, stride₁), some (row₂, col₂, stride₂)) :=
            (decodeHalfIndex args[1]!, decodeHalfIndex args[2]!) then
          if ← isDefEq stride₁ stride₂ then
            let half₁ ← mkAppM ``Nat.div #[col₁, toExpr (2 : Nat)]
            let half₂ ← mkAppM ``Nat.div #[col₂, toExpr (2 : Nat)]
            let mut extent? : Option (Expr × Expr × Expr) := none
            for boundDecl in (← getLCtx) do
              if extent?.isNone then
                let boundTy ← whnfR (← instantiateMVars boundDecl.type)
                if let some (lhs, height) := ltArgs boundTy then
                  if (← isDefEq lhs row₁) || (← isDefEq lhs row₂) then
                    let hrow₁ ← prove (← mkAppM ``LT.lt #[row₁, height])
                    let hrow₂ ← prove (← mkAppM ``LT.lt #[row₂, height])
                    if let (some hrow₁, some hrow₂) := (hrow₁, hrow₂) then
                      extent? := some (height, hrow₁, hrow₂)
            if let some (height, hrow₁, hrow₂) := extent? then
              let hheight ← prove (← mkAppM ``LT.lt #[toExpr (0 : Nat), height])
              let doubleStride ← mkAppM ``Nat.mul #[toExpr (2 : Nat), stride₁]
              let mut halfBounds? : Option (Expr × Expr × Expr × Expr) := none
              let colNumerator₁ := (divByTwo col₁).getD col₁
              let colNumerator₂ := (divByTwo col₂).getD col₂
              for boundDecl in (← getLCtx) do
                if halfBounds?.isNone then
                  let boundTy ← whnfR (← instantiateMVars boundDecl.type)
                  if let some (lhs, width) := ltArgs boundTy then
                      if (← isDefEq (stripWordMod lhs) (stripWordMod colNumerator₁)) ||
                          (← isDefEq (stripWordMod lhs) (stripWordMod colNumerator₂)) then
                      let hcol₁Width ← prove (← mkAppM ``LT.lt #[col₁, width])
                      let hcol₂Width ← prove (← mkAppM ``LT.lt #[col₂, width])
                      let hwidthPos ← prove (← mkAppM ``LT.lt #[toExpr (0 : Nat), width])
                      let mut hwidthDouble? ← prove (← mkAppM ``LE.le #[width, doubleStride])
                      if hwidthDouble?.isNone then
                        if let some (numerator, denominator) :=
                            binaryArgs stride₁ ``Nat.div then
                          if denominator.nat? == some 2 then
                            let numerator := stripWordMod numerator
                            if let some halfWidth := addOne numerator then
                              let widthMatches ← isDefEq halfWidth width
                              if widthMatches then
                                let expectedPlus ← mkAppM ``Nat.add
                                  #[width, toExpr (1 : Nat)]
                                let hplus ←
                                  if ← isDefEq numerator expectedPlus then
                                    pure (some (← mkEqRefl numerator))
                                  else
                                    match binaryArgs numerator ``Nat.add with
                                    | some (a, b) =>
                                        if b.nat? == some 1 && (← isDefEq a width) then
                                          pure (some (← mkEqRefl numerator))
                                        else if a.nat? == some 1 && (← isDefEq b width) then
                                          pure (some (← mkAppM ``Nat.add_comm #[a, b]))
                                        else
                                          prove (← mkAppM ``Eq #[numerator, expectedPlus])
                                    | none =>
                                        prove (← mkAppM ``Eq #[numerator, expectedPlus])
                                let hnumBound ← prove
                                  (← mkAppM ``LT.lt #[numerator, toExpr (2^64)])
                                if let (some hplus, some hnumBound) := (hplus, hnumBound) then
                                  hwidthDouble? ← try
                                    pure (some (← mkAppOptM
                                      ``checkerboard_width_le_double_wrapped_half
                                      #[some width, some numerator, some hplus, some hnumBound]))
                                  catch e =>
                                    rethrowIfAbort e
                                    pure none
                                else if let (some hplus, some hheight) := (hplus, hheight) then
                                  let hwidthProd ← proveProductBound width height
                                  if let some hwidthProd := hwidthProd then
                                    let hwidthSucc ← mkAppOptM
                                      ``checkerboard_width_succ_lt_word
                                      #[some width, some height, some hheight, some hwidthProd]
                                    let hnumBound ← mkAppOptM ``checkerboard_lt_of_eq_right
                                      #[some numerator, some expectedPlus, some (toExpr (2^64)),
                                        some hplus, some hwidthSucc]
                                    hwidthDouble? ← try
                                      pure (some (← mkAppOptM
                                        ``checkerboard_width_le_double_wrapped_half
                                        #[some width, some numerator, some hplus, some hnumBound]))
                                    catch e =>
                                      rethrowIfAbort e
                                      pure none
                      if let (some hcol₁Width, some hcol₂Width, some hwidthDouble, some hwidthPos) :=
                          (hcol₁Width, hcol₂Width, hwidthDouble?, hwidthPos) then
                        let hcol₁ ← mkAppM ``Nat.lt_of_lt_of_le #[hcol₁Width, hwidthDouble]
                        let hcol₂ ← mkAppM ``Nat.lt_of_lt_of_le #[hcol₂Width, hwidthDouble]
                        let hstride ← mkAppOptM ``checkerboard_stride_pos_of_width
                          #[some width, some stride₁, some hwidthPos, some hwidthDouble]
                        halfBounds? := some (hcol₁, hcol₂, hstride, width)
              let mut hprod? ← proveProductBound stride₁ height
              if hprod?.isNone then
                if let some (_, _, _, width) := halfBounds? then
                  let hstrideWidth ← prove (← mkAppM ``LE.le #[stride₁, width])
                  let hwidthProd ← proveProductBound width height
                  if let (some hstrideWidth, some hwidthProd) := (hstrideWidth, hwidthProd) then
                    let hmul ← mkAppM ``Nat.mul_le_mul_right #[height, hstrideWidth]
                    hprod? ←
                      try
                        pure (some (← mkAppM ``Nat.le_trans #[hmul, hwidthProd]))
                      catch e =>
                        rethrowIfAbort e
                        pure none
                  if hprod?.isNone then
                    hprod? ← provePaddedHalfProductBound width height stride₁
              if let (some (hcol₁, hcol₂, hstride, _), some hheight, some hprod) :=
                  (halfBounds?, hheight, hprod?) then
                let sum₁ ← mkAppM ``Nat.add #[row₁, col₁]
                let sum₂ ← mkAppM ``Nat.add #[row₂, col₂]
                let wordSum₁ ← mkAppM ``HMod.hMod #[sum₁, toExpr (2^64)]
                let wordSum₂ ← mkAppM ``HMod.hMod #[sum₂, toExpr (2^64)]
                let parityEq₁ ← mkAppM ``Eq
                  #[← mkAppM ``HMod.hMod #[wordSum₁, toExpr (2 : Nat)], toExpr (0 : Nat)]
                let parityEq₂ ← mkAppM ``Eq
                  #[← mkAppM ``HMod.hMod #[wordSum₂, toExpr (2 : Nat)], toExpr (0 : Nat)]
                let parity₁ := parityEq₁.getAppArgs[1]!
                let parity₂ := parityEq₂.getAppArgs[1]!
                let value₁ ← parityValueProof parity₁ wordSum₁
                let value₂ ← parityValueProof parity₂ wordSum₂
                if let (some (value₁, proof₁), some (value₂, proof₂)) :=
                    (value₁, value₂) then
                  if value₁ == value₂ then
                    let hpar ← mkAppM ``Eq.trans #[proof₁, ← mkAppM ``Eq.symm #[proof₂]]
                    let product₁ ← mkAppM ``Nat.mul #[row₁, stride₁]
                    let product₂ ← mkAppM ``Nat.mul #[row₂, stride₁]
                    let wordProduct₁ ← mkAppM ``HMod.hMod
                      #[product₁, toExpr (2^64)]
                    let wordProduct₂ ← mkAppM ``HMod.hMod
                      #[product₂, toExpr (2^64)]
                    let index₁ ← mkAppM ``HMod.hMod
                      #[← mkAppM ``Nat.add #[wordProduct₁, half₁], toExpr (2^64)]
                    let index₂ ← mkAppM ``HMod.hMod
                      #[← mkAppM ``Nat.add #[wordProduct₂, half₂], toExpr (2^64)]
                    let expectedIdx ← mkAppM ``Eq #[index₁, index₂]
                    let indexMatches ← isDefEq (← inferType decl.toExpr) expectedIdx
                    if indexMatches then
                      let hprodForInjectivity ← mkAppOptM ``checkerboard_mul_comm_le
                        #[some stride₁, some height, some (toExpr (2^63 - 1)), some hprod]
                      let inj? ← try
                        pure (some (← mkAppOptM ``checkerboard_half_word_index_injective
                          #[some row₁, some col₁, some row₂, some col₂, some stride₁,
                            some height, some hrow₁, some hrow₂, some hcol₁, some hcol₂,
                              some hstride, some hheight, some hprodForInjectivity, some hpar, some decl.toExpr]))
                      catch e =>
                        rethrowIfAbort e
                        pure none
                      if let some inj := inj? then
                        let inj ← instantiateMVars inj
                        if !inj.hasMVar then
                          result? := some (← mkAppM ``And.left #[inj], ← mkAppM ``And.right #[inj])
  let addFact (name : Name) (proof : Expr) : TacticM Unit := do
    let goal ← getMainGoal
    let g ← goal.assert (← mkFreshUserName name) (← inferType proof) proof
    let (_, g) ← g.intro1P
    replaceMainGoal [g]
  for decl in (← getLCtx) do
    if result?.isNone && !decl.isImplementationDetail then
      let ty ← instantiateMVars decl.type
      if ty.isAppOfArity ``Eq 3 then
        let args := ty.getAppArgs
        let lhs := args[1]!
        let rhs := args[2]!
        if let some (x₁, y₁, width₁) := decodeIndex lhs then
          if let some (x₂, y₂, width₂) := decodeIndex rhs then
            if width₁ == width₂ then
              let mulPairs ← IO.mkRef (#[] : Array (Expr × Expr))
              let collectMul (root : Expr) : MetaM Unit := do
                root.forEach fun sub => do
                  let args? :=
                    if sub.isAppOfArity ``HMul.hMul 6 then
                      let args := sub.getAppArgs
                      some (args[4]!, args[5]!)
                    else if sub.isAppOfArity ``Nat.mul 2 then
                      let args := sub.getAppArgs
                      some (args[0]!, args[1]!)
                    else
                      none
                  if let some pair := args? then
                    mulPairs.modify fun pairs =>
                      if pairs.contains pair then pairs else pairs.push pair
              for localDecl in (← getLCtx) do
                if !localDecl.isImplementationDetail then
                  collectMul (← instantiateMVars localDecl.type)
              let products ← mulPairs.get
              let mut selectedHeight? : Option Expr := none
              let mut selectedProduct? : Option Expr := none
              for (x, y, width) in #[(x₁, y₁, width₁), (x₂, y₂, width₂)] do
                for (a, b) in products do
                  let height? :=
                    if a == width then some b
                    else if b == width then some a
                    else none
                  if let some height := height? then
                    let hx ← prove (← mkAppM ``LT.lt #[x, height])
                    let hy ← prove (← mkAppM ``LT.lt #[y, width])
                    let hprod ← proveProductBound width height
                    if let (some hx, some hy, some hprod) := (hx, hy, hprod) then
                      if selectedHeight?.isNone then
                        selectedHeight? := some height
                        selectedProduct? := some hprod
                      let pf ← mkAppOptM ``checkerboard_row_product_bound
                        #[some x, some y, some width, some height, some hx, some hy, some hprod]
                      addFact `hcheckerboard_row_bound pf
                      let row ← mkAppM ``Nat.mul #[x, ← mkAppM ``Nat.add #[width, toExpr (1 : Nat)]]
                      let rowHalf ← mkAppM ``Nat.div #[row, toExpr (2 : Nat)]
                      let colHalf ← mkAppM ``Nat.div #[y, toExpr (2 : Nat)]
                      let indexBound ← prove
                        (← mkAppM ``LT.lt
                          #[← mkAppM ``Nat.add #[rowHalf, colHalf], toExpr (2^64)])
                      if let some indexBound := indexBound then
                        addFact `hcheckerboard_index_bound indexBound
                      let hheight ← prove (← mkAppM ``LT.lt #[toExpr (0 : Nat), height])
                      let hwidth ← prove (← mkAppM ``LT.lt #[toExpr (0 : Nat), width])
                      if let (some hheight, some hwidth) := (hheight, hwidth) then
                        let stridePf ← mkAppOptM ``checkerboard_stride_bound
                          #[some width, some height, some hheight, some hwidth, some hprod]
                        addFact `hcheckerboard_stride_bound stridePf
              let hy₁ ← prove (← mkAppM ``LT.lt #[y₁, width₁])
              let hy₂ ← prove (← mkAppM ``LT.lt #[y₂, width₂])
              let sum₁ ← mkAppM ``Nat.add #[y₁, x₁]
              let sum₂ ← mkAppM ``Nat.add #[y₂, x₂]
              let wordSum₁ ← mkAppM ``HMod.hMod #[sum₁, toExpr (2^64)]
              let wordSum₂ ← mkAppM ``HMod.hMod #[sum₂, toExpr (2^64)]
              let par₁ ← mkAppM ``Eq
                #[← mkAppM ``HMod.hMod #[wordSum₁, toExpr (2 : Nat)], toExpr (0 : Nat)]
              let par₂ ← mkAppM ``Eq
                #[← mkAppM ``HMod.hMod #[wordSum₂, toExpr (2 : Nat)], toExpr (0 : Nat)]
              let parity₁ := par₁.getAppArgs[1]!
              let parity₂ := par₂.getAppArgs[1]!
              let parityValue₁ ← parityValueProof parity₁ wordSum₁
              let parityValue₂ ← parityValueProof parity₂ wordSum₂
              let hpar ←
                if let (some (value₁, proof₁), some (value₂, proof₂)) :=
                    (parityValue₁, parityValue₂) then
                  if value₁ == value₂ then
                    pure (some (← mkAppM ``Eq.trans #[proof₁, ← mkAppM ``Eq.symm #[proof₂]]))
                  else
                    pure none
                else
                  pure none
              let hx₁ ←
                if let some height := selectedHeight? then prove (← mkAppM ``LT.lt #[x₁, height])
                else pure none
              let hx₂ ←
                if let some height := selectedHeight? then prove (← mkAppM ``LT.lt #[x₂, height])
                else pure none
              if let (some height, some hprod, some hx₁, some hy₁, some hx₂, some hy₂,
                      some hpar) :=
                  (selectedHeight?, selectedProduct?, hx₁, hy₁, hx₂, hy₂, hpar) then
                let hidx := decl.toExpr
                let direct? ← try
                  let direct ← mkAppOptM ``checkerboard_index_injective_of_same_parity
                    #[some x₁, some y₁, some x₂, some y₂, some width₁,
                    some hy₁, some hy₂, some hpar, some hidx]
                  let direct ← instantiateMVars direct
                  if direct.hasMVar then pure none else pure (some direct)
                catch e =>
                  rethrowIfAbort e
                  pure none
                let inj ←
                  if let some proof := direct? then
                    pure proof
                  else
                    mkAppOptM ``checkerboard_word_index_injective
                      #[some x₁, some y₁, some x₂, some y₂, some width₁, some height,
                        some hx₁, some hy₁, some hx₂, some hy₂, some hprod,
                        some hpar, some hidx]
                let inj ← instantiateMVars inj
                if !inj.hasMVar then
                  result? := some (← mkAppM ``And.left #[inj], ← mkAppM ``And.right #[inj])
  if let some (hx, hy) := result? then
    let goal ← getMainGoal
    let hxName ← mkFreshUserName `hcheckerboard_x
    let gx ← goal.assert hxName (← inferType hx) hx
    let (_, gx) ← gx.intro1P
    let hyName ← mkFreshUserName `hcheckerboard_y
    let gy ← gx.assert hyName (← inferType hy) hy
    let (_, gy) ← gy.intro1P
    replaceMainGoal [gy]
/-- Product bound when both factors grow in opposite order. -/
theorem mul_le_cross_of_le {a b c d : Nat} (ha : a ≤ d) (hb : b ≤ c) :
    a * b ≤ c * d := by
  calc
    a * b ≤ d * c := Nat.mul_le_mul ha hb
    _ = c * d := Nat.mul_comm d c

/-- Bound a checkerboard row product plus its half-step gap by the full 2D extent. -/
theorem nat_mul_le_double_cross_gap {a b c d : Nat} (ha : a < d) (hb : b ≤ 2 * c) :
    a * b + 2 * c ≤ 2 * (c * d) := by
  have hstep : a ≤ d - 1 := by omega
  have hprod : a * b ≤ (d - 1) * (2 * c) := Nat.mul_le_mul hstep hb
  have hfactor : (d - 1) * (2 * c) = 2 * ((d - 1) * c) := by
    calc
      (d - 1) * (2 * c) = ((d - 1) * 2) * c := by rw [← Nat.mul_assoc]
      _ = (2 * (d - 1)) * c := by rw [Nat.mul_comm (d - 1) 2]
      _ = 2 * ((d - 1) * c) := by rw [Nat.mul_assoc]
  have hdEq : d - 1 + 1 = d := by omega
  calc
    a * b + 2 * c ≤ (d - 1) * (2 * c) + 2 * c := Nat.add_le_add_right hprod _
    _ = 2 * ((d - 1) * c) + 2 * c := by rw [hfactor]
    _ = 2 * ((d - 1) * c + c) := by rw [← Nat.mul_add]
    _ = 2 * ((d - 1 + 1) * c) := by
      congr 1
      rw [Nat.add_mul]
      simp
    _ = 2 * (c * d) := by rw [hdEq, Nat.mul_comm d c]

open Lean Elab Tactic Meta in
/-- Keep speculative tactic searches from consuming the full VC heartbeat budget. -/
private def runSpeculativeTactic (heartbeats : Nat) (tac : TSyntax `tactic) : TacticM Unit := do
  withOptions (fun opts => opts.set `maxHeartbeats heartbeats) do
    evalTactic tac

open Lean Elab Tactic Meta in
/-- Re-raise deterministic `maxHeartbeats` and interrupt exceptions so speculative
    `try ... catch` blocks never swallow step-limit timeouts. -/
private def rethrowIfAbort (e : Lean.Exception) : TacticM Unit := do
  if e.isMaxHeartbeat || e.isInterrupt then               -- Preserve deterministic step limits and Ctrl-C interrupts
    throw e

open Lean Elab Tactic Meta in
/-- Prune hypotheses that blow up speculative scratch `omega` probes (`ite` and `Or`;
    all `Eq`/`Not` on the fast pass when `dropEq` is `true`, and `/`- or `%`-bearing
    `Eq`/`Not` hypotheses on the comparison fallback when `dropEq` is `false`). -/
private def pruneScratchOmegaGoal (mvid : MVarId) (dropEq : Bool) : MetaM MVarId := do
  let mut dropIds : Array FVarId := #[]
  for decl in (← mvid.getDecl).lctx do
    if !decl.isImplementationDetail then
      let dTy ← instantiateMVars decl.type
      let isEqOrNot := dTy.isAppOfArity ``Eq 3 || dTy.isAppOfArity ``Not 1
      let mut heavy := dTy.isAppOfArity ``Or 2 || (dropEq && isEqOrNot)
      if !heavy then
        let r ← IO.mkRef false
        dTy.forEach fun sub => do
          if sub.isAppOfArity ``ite 5 then r.set true     -- Drop branchy `if/then/else` terms
          if isEqOrNot && (sub.isAppOfArity ``HMod.hMod 6 || sub.isAppOfArity ``Nat.mod 2
              || sub.isAppOfArity ``HDiv.hDiv 6 || sub.isAppOfArity ``Nat.div 2) then
            r.set true                                    -- Never feed `%`/`/` equalities into scratch `omega`
        heavy ← r.get
      if heavy then
        dropIds := dropIds.push decl.fvarId
  if dropIds.isEmpty then pure mvid else mvid.tryClearMany dropIds

open Lean Elab Tactic Meta in
/-- Injects `Nat.mul_le_mul_right` / `Nat.mul_le_mul_left` monotonicity facts, 32x32->64
    non-overflow bounds (`mul_lt_u64_of_u32`), `Nat.and_le_left`/`right` bounds on residual
    `&&&` terms, and disjoint `a ||| b = a + b` identities (`or_eq_add_of_mod_two_pow`) for `omega`. -/
elab "mir_mul_mono" : tactic => withMainContext do
  let mulRef ← IO.mkRef (#[] : Array (Expr × Expr))       -- Mutable buckets collecting nonlinear subterms (`*`, `&`, `|`, `^`)
  let andRef ← IO.mkRef (#[] : Array (Expr × Expr))       -- because `omega` only reasons over linear `+` and constant `*`
  let orRef  ← IO.mkRef (#[] : Array (Expr × Expr))
  let xorRef ← IO.mkRef (#[] : Array (Expr × Expr))
  let halfDivRef ← IO.mkRef (#[] : Array Expr)
  let pushUniq (ref : IO.Ref (Array (Expr × Expr))) (a b : Expr) : IO Unit :=
    ref.modify fun acc =>
      if acc.any (fun (x, y) => x == a && y == b) then acc else acc.push (a, b)
  let collect (e : Expr) : MetaM Unit := do               -- Walk an expression tree recording unique `*`, `&`, `|`, `^` apps
    e.forEach fun sub => do
      if !sub.hasLooseBVars then
        let mulArgs :=
          if sub.isAppOfArity ``HMul.hMul 6 then
            let args := sub.getAppArgs
            some (args[4]!, args[5]!)
          else if sub.isAppOfArity ``Nat.mul 2 then
            let args := sub.getAppArgs
            some (args[0]!, args[1]!)
          else
            none
        if let some (a, b) := mulArgs then
          if !a.hasLooseBVars && !b.hasLooseBVars && a.nat?.isNone && b.nat?.isNone then
            pushUniq mulRef a b
        if sub.isAppOfArity ``HDiv.hDiv 6 then
          let args := sub.getAppArgs
          if args[5]!.nat? == some 2 && !args[4]!.hasLooseBVars then
            halfDivRef.modify fun acc =>
              if acc.contains args[4]! then acc else acc.push args[4]!
        else if sub.isAppOfArity ``Nat.div 2 then
          let args := sub.getAppArgs
          if args[1]!.nat? == some 2 && !args[0]!.hasLooseBVars then
            halfDivRef.modify fun acc =>
              if acc.contains args[0]! then acc else acc.push args[0]!
        if sub.isAppOfArity ``HAnd.hAnd 6 then
          let args := sub.getAppArgs
          if !args[4]!.hasLooseBVars && !args[5]!.hasLooseBVars then
            pushUniq andRef args[4]! args[5]!
        else if sub.isAppOfArity ``HOr.hOr 6 then
          let args := sub.getAppArgs
          if !args[4]!.hasLooseBVars && !args[5]!.hasLooseBVars then
            pushUniq orRef args[4]! args[5]!
        else if sub.isAppOfArity ``HXor.hXor 6 then
          let args := sub.getAppArgs
          if !args[4]!.hasLooseBVars && !args[5]!.hasLooseBVars then
            pushUniq xorRef args[4]! args[5]!
  collect (← instantiateMVars (← getMainTarget))          -- Scan the target proposition
  for decl in (← getLCtx) do                              -- Scan all hypotheses in scope
    if !decl.isImplementationDetail then
      collect (← instantiateMVars decl.type)
  let mulTerms ← mulRef.get
  let halfDivTerms ← halfDivRef.get
  let andTerms ← andRef.get
  let orTerms  ← orRef.get
  let xorTerms ← xorRef.get
  let proveByOmega (prop : Expr) : TacticM (Option Expr) := do -- Helper: speculatively try proving `prop` with `omega`
    Lean.Core.checkSystem "mir_mul_mono"
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar prop
      let mvid ← pruneScratchOmegaGoal sg.mvarId! true
      setGoals [mvid]
      runSpeculativeTactic 1000 (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let proveByOmegaCmp (prop : Expr) : TacticM (Option Expr) := do
    match ← proveByOmega prop with
    | some pf => pure (some pf)
    | none =>
        let saved ← getGoals
        try
          let sg ← mkFreshExprMVar prop
          let mvid ← pruneScratchOmegaGoal sg.mvarId! false
          setGoals [mvid]
          runSpeculativeTactic 1000 (← `(tactic| omega))
          let solved := (← getGoals).isEmpty
          setGoals saved
          if solved then pure (some (← instantiateMVars sg)) else pure none
        catch e =>
          setGoals saved
          rethrowIfAbort e
          pure none
  let proveEq (lhs rhs : Expr) : TacticM (Option Expr) := do
    if lhs == rhs then
      pure (some (← Meta.mkEqRefl lhs))
    else
      proveByOmega (← mkAppM ``Eq #[lhs, rhs])
  let mut k := 0
  for i in [:andTerms.size] do                            -- Pass 1 (`a &&& b`): add `a &&& b ≤ a` and `a &&& b ≤ b`
    let (a, b) := andTerms[i]!
    k := k + 1
    let pfL ← mkAppOptM ``Nat.and_le_left #[some a, some b]
    let g1 ← (← getMainGoal).assert (Name.mkSimple s!"handL_{k}") (← inferType pfL) pfL
    let (_, g1') ← g1.intro1P
    let pfR ← mkAppOptM ``Nat.and_le_right #[some a, some b]
    let g2 ← g1'.assert (Name.mkSimple s!"handR_{k}") (← inferType pfR) pfR
    let (_, g2') ← g2.intro1P
    replaceMainGoal [g2']
  let zeroNat := toExpr (0 : Nat)
  let proveReduced (pr : Expr) : TacticM (Option Expr) := do
    Lean.Core.checkSystem "mir_mul_mono"
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar pr
      let mvid ← pruneScratchOmegaGoal sg.mvarId! false
      setGoals [mvid]
      runSpeculativeTactic 1000 (← `(tactic| (simp only [Nat.reducePow]; omega)))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  for i in [:orTerms.size] do                             -- Pass 2 (`a ||| b`): add `a ||| b = a + b` when bits are disjoint
    let (a, b) := orTerms[i]!
    let mut matched := false
    for shift in ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 30, 32] : List Nat) do
      if !matched then
        let powVal : Nat := 2 ^ shift
        let powExpr := toExpr powVal
        let shiftExpr := toExpr shift
        let modA ← mkAppM ``HMod.hMod #[a, powExpr]
        if (← proveByOmega (← mkAppM ``Eq #[modA, zeroNat])).isSome then
          if (← proveByOmega (← mkAppM ``LT.lt #[b, powExpr])).isSome then
            let pModGoal ← mkAppM ``Eq #[← mkAppM ``HMod.hMod #[a, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]], zeroNat]
            let pLtGoal  ← mkAppM ``LT.lt #[b, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]]
            if let some h1 ← proveReduced pModGoal then
              if let some h2 ← proveReduced pLtGoal then
                k := k + 1
                let pf ← mkAppOptM ``or_eq_add_of_mod_two_pow #[some a, some b, some shiftExpr, some h1, some h2]
                let g' ← (← getMainGoal).assert (Name.mkSimple s!"hor_{k}") (← inferType pf) pf
                let (_, g'') ← g'.intro1P
                replaceMainGoal [g'']
                matched := true
        if !matched then
          let modB ← mkAppM ``HMod.hMod #[b, powExpr]
          if (← proveByOmega (← mkAppM ``LT.lt #[a, powExpr])).isSome then
            if (← proveByOmega (← mkAppM ``Eq #[modB, zeroNat])).isSome then
              let pLtGoal  ← mkAppM ``LT.lt #[a, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]]
              let pModGoal ← mkAppM ``Eq #[← mkAppM ``HMod.hMod #[b, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]], zeroNat]
              if let some h1 ← proveReduced pLtGoal then
                if let some h2 ← proveReduced pModGoal then
                  k := k + 1
                  let pf ← mkAppOptM ``or_eq_add_of_lt_two_pow #[some a, some b, some shiftExpr, some h1, some h2]
                  let g' ← (← getMainGoal).assert (Name.mkSimple s!"hor_{k}") (← inferType pf) pf
                  let (_, g'') ← g'.intro1P
                  replaceMainGoal [g'']
                  matched := true
  for i in [:xorTerms.size] do                            -- Pass 3 (`a ^^^ b`): add `a ^^^ b < 2^k` when `a, b < 2^k` (e.g. `rank ^ 1 < 2`)
    let (a, b) := xorTerms[i]!
    for shift in ([1, 2, 3, 4, 8, 16, 32] : List Nat) do
      let powVal : Nat := 2 ^ shift
      let powExpr := toExpr powVal
      let shiftExpr := toExpr shift
      if (← proveByOmega (← mkAppM ``LT.lt #[a, powExpr])).isSome then
        if (← proveByOmega (← mkAppM ``LT.lt #[b, powExpr])).isSome then
          let pA ← mkAppM ``LT.lt #[a, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]]
          let pB ← mkAppM ``LT.lt #[b, ← mkAppM ``HPow.hPow #[toExpr (2 : Nat), shiftExpr]]
          if let some h1 ← proveReduced pA then
            if let some h2 ← proveReduced pB then
              k := k + 1
              let pf ← mkAppM ``Nat.xor_lt_two_pow #[h1, h2]
              let g' ← (← getMainGoal).assert (Name.mkSimple s!"hxor_{k}") (← inferType pf) pf
              let (_, g'') ← g'.intro1P
              replaceMainGoal [g'']
  let u32Bound := toExpr (4294967296 : Nat)
  for i in [:mulTerms.size] do                            -- Pass 4 (`a * b`): add 32x32->64 bounds & `a1 ≤ a2 -> a1 * b ≤ a2 * b`
    let (a1, b1) := mulTerms[i]!
    if let some pa ← proveByOmega (← mkAppM ``LT.lt #[a1, u32Bound]) then
      if let some pb ← proveByOmega (← mkAppM ``LT.lt #[b1, u32Bound]) then
        k := k + 1
        let pf ← mkAppM ``mul_lt_u64_of_u32 #[pa, pb]
        let pfTy ← inferType pf
        let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmul64_{k}") pfTy pf
        let (_, g'') ← g'.intro1P
        replaceMainGoal [g'']
    for j in [:mulTerms.size] do
      let (a2, b2) := mulTerms[j]!
      if i != j && (a1 == a2 || b1 == b2 || a1 == b2 || b1 == a2) then
        let assertFact (pfx : String) (idx : Nat) (pf : Expr) : TacticM Unit := do
          let g' ← (← getMainGoal).assert (Name.mkSimple s!"{pfx}_{idx}") (← inferType pf) pf
          let (_, g'') ← g'.intro1P
          replaceMainGoal [g'']
        if let some eqB ← proveEq b1 b2 then
          if let some eqA ← proveEq a1 a2 then
            if i < j then
              k := k + 1; assertFact "hmulEq" k (← mkAppM ``mul_eq_of_eq #[eqA, eqB])
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, a2]) then
            k := k + 1
            assertFact "hmulLt" k (← mkAppM ``mul_lt_right_of_eq #[eqB, plt])
            assertFact "hmulGap" k
              (← mkAppOptM ``mul_row_gap_of_lt #[some a1, some a2, some b1, some plt])
            let width? :=
              if b1.isAppOfArity ``HAdd.hAdd 6 then
                let args := b1.getAppArgs
                if args[5]!.nat? == some 1 then some args[4]!
                else if args[4]!.nat? == some 1 then some args[5]!
                else none
              else if b1.isAppOfArity ``Nat.add 2 then
                let args := b1.getAppArgs
                if args[1]!.nat? == some 1 then some args[0]!
                else if args[0]!.nat? == some 1 then some args[1]!
                else none
              else
                none
            if let some width := width? then
              for y in halfDivTerms do
                if let some hy ← proveByOmegaCmp (← mkAppM ``LT.lt #[y, width]) then
                  let pf ← mkAppOptM ``nat_mul_div_half_row_gap
                    #[some a1, some a2, some width, some y, some plt, some hy]
                  k := k + 1
                  assertFact "hmulHalfGap" k pf
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a2, a1]) then
            k := k + 1
            let eqBRev ← mkAppM ``Eq.symm #[eqB]
            assertFact "hmulLt" k (← mkAppM ``mul_lt_right_of_eq #[eqBRev, plt])
            assertFact "hmulGap" k
              (← mkAppOptM ``mul_row_gap_of_lt #[some a2, some a1, some b2, some plt])
            let width? :=
              if b2.isAppOfArity ``HAdd.hAdd 6 then
                let args := b2.getAppArgs
                if args[5]!.nat? == some 1 then some args[4]!
                else if args[4]!.nat? == some 1 then some args[5]!
                else none
              else if b2.isAppOfArity ``Nat.add 2 then
                let args := b2.getAppArgs
                if args[1]!.nat? == some 1 then some args[0]!
                else if args[0]!.nat? == some 1 then some args[1]!
                else none
              else
                none
            if let some width := width? then
              for y in halfDivTerms do
                if let some hy ← proveByOmegaCmp (← mkAppM ``LT.lt #[y, width]) then
                  let pf ← mkAppOptM ``nat_mul_div_half_row_gap
                    #[some a2, some a1, some width, some y, some plt, some hy]
                  k := k + 1
                  assertFact "hmulHalfGap" k pf
          else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, a2]) then
            k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_right_of_eq #[eqB, ple])
        if let some eqA ← proveEq a1 a2 then
          if !(← proveEq b1 b2).isSome then
            if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[b1, b2]) then
              k := k + 1
              assertFact "hmulLt" k (← mkAppM ``mul_lt_left_of_eq #[eqA, plt])
              assertFact "hmulGap" k
                (← mkAppOptM ``mul_row_gap_comm_of_lt #[some b1, some b2, some a1, some plt])
            else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, b2]) then
              k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_left_of_eq #[eqA, ple])
        if let some eqBA ← proveEq b1 a2 then
          if let some eqAB ← proveEq a1 b2 then
            if i < j then
              k := k + 1; assertFact "hmulComm" k (← mkAppM ``mul_eq_of_comm_eq #[eqAB, eqBA])
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, b2]) then
            k := k + 1; assertFact "hmulLt" k (← mkAppM ``mul_lt_comm_right #[eqBA, plt])
          else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, b2]) then
            k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_comm_right #[eqBA, ple])
        if let some eqAB ← proveEq a1 b2 then
          if !(← proveEq b1 a2).isSome then
            if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[b1, a2]) then
              k := k + 1; assertFact "hmulLt" k (← mkAppM ``mul_lt_comm_left #[eqAB, plt])
            else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, a2]) then
              k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_comm_left #[eqAB, ple])
  let mut threadCtxCount := 0
  for decl in (← getLCtx) do
    if decl.type.isConstOf ``CudaOxide.Mir.Program.ThreadCtx then
      threadCtxCount := threadCtxCount + 1
  let containsExpr (root needle : Expr) : MetaM Bool := do
    if !needle.isApp || needle.nat?.isSome then
      return false
    let found ← IO.mkRef false
    root.forEach fun sub => do
      if sub == needle then found.set true
    found.get
  for i in [:mulTerms.size] do
    let (a1, b1) := mulTerms[i]!
    for j in [i + 1:mulTerms.size] do
      let (a2, b2) := mulTerms[j]!
      let related ← if threadCtxCount <= 1 then do
        let c1 ← containsExpr a1 a2
        let c2 ← containsExpr a2 a1
        let c3 ← containsExpr a1 b2
        let c4 ← containsExpr b2 a1
        let c5 ← containsExpr b1 a2
        let c6 ← containsExpr a2 b1
        let c7 ← containsExpr b1 b2
        let c8 ← containsExpr b2 b1
        pure (c1 || c2 || c3 || c4 || c5 || c6 || c7 || c8)
      else
        pure false
      if related then
        let productBound (ha hb : Expr) (crossed : Bool) : TacticM Expr := do
          if crossed then
            mkAppM ``mul_le_cross_of_le #[ha, hb]
          else
            mkAppM ``Nat.mul_le_mul #[ha, hb]
        let sameA ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, a2])
        let sameB ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, b2])
        if let some ha := sameA then
          if let some hb := sameB then
            let pf ← productBound ha hb false
            k := k + 1
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulBoth_{k}")
              (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
        let crossA ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, b2])
        let crossB ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, a2])
        if let some ha := crossA then
          if let some hb := crossB then
            let pf ← productBound ha hb true
            k := k + 1
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulBoth_{k}")
              (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
        let two := toExpr (2 : Nat)
        let twiceA2 ← mkAppM ``HMul.hMul #[two, a2]
        if let some hScaled ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, twiceA2]) then
          if let some hStrict ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, b2]) then
            let pf ← mkAppM ``nat_mul_le_double_cross_gap #[hStrict, hScaled]
            k := k + 1
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulGap_{k}")
              (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
        if b1 == a2 then
          if let some hStrict ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, b2]) then
            let pf ← mkAppOptM ``mul_row_gap_cross_of_lt
              #[some a1, some b2, some b1, some hStrict]
            k := k + 1
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulCrossGap_{k}")
              (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
        if a1 == b2 then
          if let some hStrict ← proveByOmegaCmp (← mkAppM ``LT.lt #[b1, a2]) then
            let pf ← mkAppOptM ``mul_row_gap_comm_of_lt
              #[some b1, some a2, some a1, some hStrict]
            k := k + 1
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulCrossGap_{k}")
              (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
/-- Unpack `(row * 65536 + col) / 65536 = row + col / 65536` for 32-bit packed `TMEM` `(lane << 16) + col` addresses. -/
theorem tmem_pack_div (a b : Nat) : (a * 65536 + b) / 65536 = a + b / 65536 := by
  omega

/-- Unpack `(col + row * 65536) / 65536 = row + col / 65536` for commuted 32-bit packed `TMEM` addresses. -/
theorem tmem_pack_div_comm (a b : Nat) : (b + a * 65536) / 65536 = a + b / 65536 := by
  omega

/-- Unpack `(row * 65536 + col) % 65536 = col % 65536` for 32-bit packed `TMEM` `(lane << 16) + col` addresses. -/
theorem tmem_pack_mod (a b : Nat) : (a * 65536 + b) % 65536 = b % 65536 := by
  omega

/-- Unpack `(col + row * 65536) % 65536 = col % 65536` for commuted 32-bit packed `TMEM` addresses. -/
theorem tmem_pack_mod_comm (a b : Nat) : (b + a * 65536) % 65536 = b % 65536 := by
  omega

/-- Pure `(row * 65536) / 65536 = row` identity for zero-column `TMEM` addresses. -/
theorem tmem_pack_div_zero (a : Nat) : (a * 65536) / 65536 = a := by
  omega

/-- Pure `(row * 65536) % 65536 = 0` identity for zero-column `TMEM` addresses. -/
theorem tmem_pack_mod_zero (a : Nat) : (a * 65536) % 65536 = 0 := by
  omega

/-- Left-associated `((row * 65536 + b) + c) / 65536 = row + (b + c) / 65536` identity. -/
theorem tmem_pack_div_assoc (a b c : Nat) : ((a * 65536 + b) + c) / 65536 = a + (b + c) / 65536 := by
  omega

/-- Left-associated `((row * 65536 + b) + c) % 65536 = (b + c) % 65536` identity. -/
theorem tmem_pack_mod_assoc (a b c : Nat) : ((a * 65536 + b) + c) % 65536 = (b + c) % 65536 := by
  omega

open Lean Elab Tactic Meta in
/-- Rewrite innermost `% 2^32` / `% 2^64` subterms to identity when `a < 2^w` holds linearly. -/
elab "mir_word_mod" : tactic => withMainContext do
  let proveByOmega (prop : Expr) : TacticM (Option Expr) := do
    Lean.Core.checkSystem "mir_word_mod"
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar prop
      let mvid ← pruneScratchOmegaGoal sg.mvarId! true
      setGoals [mvid]
      runSpeculativeTactic 1000 (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let mut k := 0
  for _ in [:12] do
    if (← getGoals).isEmpty then break
    let modRef ← IO.mkRef (#[] : Array (Expr × Expr))
    let pushMod (a m : Expr) : IO Unit :=
      modRef.modify fun acc =>
        if acc.any (fun (x, y) => x == a && y == m) then acc else acc.push (a, m)
    let hasIte (root : Expr) : Bool :=
      let rec go (e : Expr) : Bool :=
        if e.isAppOfArity ``ite 5 then true
        else match e with | .app f a => go f || go a | _ => false
      go root
    let scanExpr (root : Expr) : MetaM Unit := do
      root.forEach fun sub => do
        if !sub.hasLooseBVars && sub.isAppOfArity ``HMod.hMod 6 then
          let args := sub.getAppArgs
          let a := args[4]!
          let m := args[5]!
          if (m.nat? == some 4294967296 || m.nat? == some 18446744073709551616)
              && !a.hasLooseBVars && !m.hasLooseBVars then
            pushMod a m
    withMainContext do
      let tgt ← instantiateMVars (← getMainTarget)
      if !hasIte tgt then scanExpr tgt
      for decl in (← getLCtx) do
        let nm := decl.userName.toString
        if !decl.isImplementationDetail && !(nm.startsWith "hmod_") then
          let dTy ← instantiateMVars decl.type
          if !hasIte dTy then
            scanExpr dTy
    let cands := (← modRef.get).reverse
    let mut layerIds : Array (TSyntax `Lean.Parser.Tactic.simpLemma) := #[]
    for (a, m) in cands do
      let pfOpt ← withMainContext do proveByOmega (← mkAppM ``LT.lt #[a, m])
      if let some pfLt := pfOpt then
        k := k + 1
        let hName := Name.mkSimple s!"hmod_{k}"
        let hId := mkIdent hName
        let g'' ← withMainContext do
          let pf ← mkAppOptM ``Nat.mod_eq_of_lt #[some a, some m, some pfLt]
          let g' ← (← getMainGoal).assert hName (← inferType pf) pf
          let (_, g'') ← g'.intro1P
          pure g''
        replaceMainGoal [g'']
        layerIds := layerIds.push (← `(Lean.Parser.Tactic.simpLemma| $hId:ident))
    if layerIds.isEmpty then
      break
    else
      try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$layerIds,*])) catch e => rethrowIfAbort e
      let decls ← withMainContext do pure (← getLCtx).decls.toList
      let mut locIds : Array Ident := #[]
      for dOpt in decls do
        if let some d := dOpt then
          let nm := d.userName.toString
          if !d.isImplementationDetail && !(nm.startsWith "hmod_") then
            let dTy ← withMainContext do instantiateMVars d.type
            if !hasIte dTy then
              locIds := locIds.push (mkIdent d.userName)
      if !locIds.isEmpty then
        try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$layerIds,*] at $locIds*)) catch e => rethrowIfAbort e
      let mut gClr ← getMainGoal
      let mut hmodIds : Array FVarId := #[]
      for decl in (← gClr.getDecl).lctx do
        if !decl.isImplementationDetail && decl.userName.toString.startsWith "hmod_" then
          hmodIds := hmodIds.push decl.fvarId
      if !hmodIds.isEmpty then
        gClr ← gClr.tryClearMany hmodIds
        replaceMainGoal [gClr]
  let d1 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_div
  let d2 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_div_comm
  let d3 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_div_zero
  let d4 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_div_assoc
  let m1 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_mod
  let m2 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_mod_comm
  let m3 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_mod_zero
  let m4 := mkIdent ``CudaOxide.Proofs.Program.tmem_pack_mod_assoc
  try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$d1:ident, $d2:ident, $d3:ident, $d4:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident] at *)) catch e => rethrowIfAbort e

open Lean Elab Tactic Meta in
/-- Add row-gap inequalities for 2D indices before the general nonlinear VC search. -/
elab "mir_2d_row_gaps" : tactic => withMainContext do
  let mulArgs? (e : Expr) : Option (Expr × Expr) :=
    if e.isAppOfArity ``HMul.hMul 6 then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``Nat.mul 2 then
      let args := e.getAppArgs
      some (args[0]!, args[1]!)
    else
      none
  let target ← instantiateMVars (← getMainTarget)
  let targetProducts ← do
    let products ← IO.mkRef (#[] : Array (Expr × Expr))
    target.forEach fun sub => do
      if let some pair := mulArgs? sub then
        products.modify fun xs => if xs.contains pair then xs else xs.push pair
    products.get
  let boundedProducts ← do
    let products ← IO.mkRef (#[] : Array (Expr × Expr))
    for decl in (← getLCtx) do
      let ty ← whnfR (← instantiateMVars decl.type)
      if ty.isAppOfArity ``LE.le 4 then
        if let some pair := mulArgs? ty.getAppArgs[2]! then
          products.modify fun xs => if xs.contains pair then xs else xs.push pair
    products.get
  let boundFacts ← do
    let facts ← IO.mkRef (#[] : Array (Expr × Expr × Expr × Expr))
    for decl in (← getLCtx) do
      let ty ← whnfR (← instantiateMVars decl.type)
      if ty.isAppOfArity ``LE.le 4 then
        let args := ty.getAppArgs
        if let some (a, b) := mulArgs? args[2]! then
          facts.modify fun xs => xs.push (a, b, args[3]!, decl.toExpr)
    facts.get
  let proveByOmega (prop : Expr) : TacticM (Option Expr) := do
    let saved ← getGoals
    try
      let goal ← mkFreshExprMVar prop
      setGoals [goal.mvarId!]
      runSpeculativeTactic 1000 (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      let proof ← instantiateMVars goal
      setGoals saved
      if solved then pure (some proof) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let addFact (baseName : Name) (proof : Expr) : TacticM Unit := do
    let goal ← getMainGoal
    let g ← goal.assert (← mkFreshUserName baseName) (← inferType proof) proof
    let (_, g) ← g.intro1P
    replaceMainGoal [g]
  for (row, stride) in targetProducts do
    for (a, b) in boundedProducts do
      if stride == b then
        if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[row, a]) then
          addFact `h2dRowGap (← mkAppOptM ``mul_row_gap_of_lt
            #[some row, some a, some stride, some hrow])
      if stride == a then
        if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[row, b]) then
          addFact `h2dCrossRowGap (← mkAppOptM ``mul_row_gap_cross_of_lt
            #[some row, some b, some stride, some hrow])
      if row == a then
        if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[stride, b]) then
          addFact `h2dLeftRowGap (← mkAppOptM ``mul_row_gap_comm_of_lt
            #[some stride, some b, some row, some hrow])
      if row == b then
        if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[stride, a]) then
          addFact `h2dCrossLeftRowGap (← mkAppOptM ``mul_row_gap_comm_of_lt
            #[some stride, some a, some row, some hrow])
  let hasHalfDiv ← do
    let found ← IO.mkRef false
    target.forEach fun sub => do
      if sub.isAppOfArity ``HDiv.hDiv 6 then
        if sub.getAppArgs[5]!.nat? == some 2 then found.set true
      else if sub.isAppOfArity ``Nat.div 2 then
        if sub.getAppArgs[1]!.nat? == some 2 then found.set true
    found.get
  if hasHalfDiv then
    let stripWordMod (e : Expr) : Expr :=
      if e.isAppOfArity ``HMod.hMod 6 then
        let args := e.getAppArgs
        if args[5]!.nat? == some 18446744073709551616 then args[4]! else e
      else if e.isAppOfArity ``Nat.mod 2 then
        let args := e.getAppArgs
        if args[1]!.nat? == some 18446744073709551616 then args[0]! else e
      else e
    let isAddOne (e : Expr) : Bool :=
      let e := stripWordMod e
      let args? :=
        if e.isAppOfArity ``HAdd.hAdd 6 then
          let args := e.getAppArgs
          some (args[4]!, args[5]!)
        else if e.isAppOfArity ``Nat.add 2 then
          let args := e.getAppArgs
          some (args[0]!, args[1]!)
        else
          none
      match args? with
      | some (_, rhs) => rhs.nat? == some 1
      | none => false
    let addOneBase? (e : Expr) : Option Expr :=
      let e := stripWordMod e
      let args? :=
        if e.isAppOfArity ``HAdd.hAdd 6 then
          let args := e.getAppArgs
          some (args[4]!, args[5]!)
        else if e.isAppOfArity ``Nat.add 2 then
          let args := e.getAppArgs
          some (args[0]!, args[1]!)
        else
          none
      match args? with
      | some (lhs, rhs) =>
        if rhs.nat? == some 1 then some lhs
        else if lhs.nat? == some 1 then some rhs
        else none
      | none => none
    let halfWidth? (e : Expr) : Option Expr := do
      let e := stripWordMod e
      let numerator ←
        if e.isAppOfArity ``HDiv.hDiv 6 then
          let args := e.getAppArgs
          if args[5]!.nat? == some 2 then some args[4]! else none
        else if e.isAppOfArity ``Nat.div 2 then
          let args := e.getAppArgs
          if args[1]!.nat? == some 2 then some args[0]! else none
        else
          none
      addOneBase? numerator
    let targetLen? ← do
      let target ← instantiateMVars (← getMainTarget)
      if target.isAppOfArity ``LT.lt 4 then
        pure (some target.getAppArgs[3]!)
      else if target.isAppOfArity ``Nat.lt 2 then
        pure (some target.getAppArgs[1]!)
      else
        pure none
    for (row, width) in targetProducts do
      if isAddOne width then
        for (stride, height) in boundedProducts do
          let twiceStride ← mkAppM ``HMul.hMul #[toExpr (2 : Nat), stride]
          if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[row, height]) then
            if let some hwidth ← proveByOmega (← mkAppM ``LE.le #[width, twiceStride]) then
              addFact `h2dHalfRowGap (← mkAppOptM ``nat_mul_le_double_cross_gap
                #[some row, some width, some stride, some height, some hrow, some hwidth])
    if let some len := targetLen? then
      for (row, stride) in targetProducts do
        let halfWidth := halfWidth? stride
        for (a, b, rhs, hbound) in boundFacts do
          let mut candidate? : Option (Expr × Expr × Bool × Bool) := none
          if ← isDefEq stride a then
            candidate? := some (a, b, false, false)
          else if ← isDefEq stride b then
            candidate? := some (b, a, false, true)
          else if let some width := halfWidth then
            if ← isDefEq width a then
              candidate? := some (a, b, false, false)
            else if ← isDefEq width b then
              candidate? := some (b, a, false, true)
            else if let some base := addOneBase? a then
              if ← isDefEq width base then
                candidate? := some (width, b, true, false)
            if candidate?.isNone then
              if let some base := addOneBase? b then
                if ← isDefEq width base then
                  candidate? := some (width, a, true, true)
          if candidate?.isNone then
            if (← proveByOmega (← mkAppM ``Eq #[stride, a])).isSome then
              candidate? := some (a, b, false, false)
            else if (← proveByOmega (← mkAppM ``Eq #[stride, b])).isSome then
              candidate? := some (b, a, false, true)
          if let some (width, height, padded, reversed) := candidate? then
            let boundRhsTarget ←
              if padded then mkAppM ``Nat.mul #[toExpr (2 : Nat), len]
              else pure len
            if let some hrhs ← proveByOmega (← mkAppM ``LE.le #[rhs, boundRhsTarget]) then
              let hboundAtTarget ← mkAppM ``Nat.le_trans #[hbound, hrhs]
              let hboundTarget ←
                if reversed then mkAppM ``nat_mul_bound_comm #[hboundAtTarget]
                else pure hboundAtTarget
              if let some hrow ← proveByOmega (← mkAppM ``LT.lt #[row, height]) then
                let hExtent? ←
                  if padded then
                    pure (some (← mkAppM ``nat_mul_half_extent_bound #[hboundTarget]))
                  else do
                    if let some hstride ← proveByOmega (← mkAppM ``LE.le #[stride, width]) then
                      pure (some (← mkAppM ``nat_mul_extent_of_factor_le #[hstride, hboundTarget]))
                    else
                      pure none
                if let some hExtent := hExtent? then
                  addFact `h2dIndexExtent hExtent
                  addFact `h2dIndexRowGap (← mkAppOptM ``mul_row_gap_of_lt
                    #[some row, some height, some stride, some hrow])

/-- Classical double-negation elimination as an unconditional equality for `simp only` (`0` typeclass search). -/
theorem prop_not_not (p : Prop) : (¬¬p) = p := propext Classical.not_not

open Lean Elab Tactic Meta in
/-- Discharge a wrapped ceil-half-stride bounds check from the padded-width contract. -/
elab "mir_half_index_oob" : tactic => withMainContext do
  let binaryArgs (e : Expr) (op : Name) : Option (Expr × Expr) :=
    if e.isAppOfArity ``HAdd.hAdd 6 && op == ``Nat.add then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMul.hMul 6 && op == ``Nat.mul then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HDiv.hDiv 6 && op == ``Nat.div then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMod.hMod 6 && op == ``Nat.mod then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity op 2 then
      let args := e.getAppArgs
      some (args[0]!, args[1]!)
    else
      none
  let stripWordMod (e : Expr) : Expr :=
    match binaryArgs e ``Nat.mod with
    | some (n, m) => if m.nat? == some (2^64) then n else e
    | none => e
  let prove (prop : Expr) : TacticM (Option Expr) := do
    let saved ← getGoals
    try
      let goal ← mkFreshExprMVar prop
      setGoals [goal.mvarId!]
      runSpeculativeTactic 2000 (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      let proof ← instantiateMVars goal
      setGoals saved
      if solved then pure (some proof) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let findFact (prop : Expr) : TacticM (Option Expr) := do
    for decl in (← getLCtx) do
      let mut pending := #[decl.toExpr]
      while !pending.isEmpty do
        let proof := pending.back!
        pending := pending.pop
        let ty ← whnfR (← instantiateMVars (← inferType proof))
        if ← isDefEq ty prop then
          return some proof
        if ty.isAppOfArity ``And 2 then
          pending := pending.push (← mkAppM ``And.left #[proof])
          pending := pending.push (← mkAppM ``And.right #[proof])
    pure none
  let target ← getMainTarget
  let targetArgs ←
    if target.isAppOfArity ``LT.lt 4 then pure target.getAppArgs
    else if target.isAppOfArity ``Nat.lt 2 then pure target.getAppArgs
    else return
  let targetIndex := if target.isAppOfArity ``LT.lt 4 then targetArgs[2]! else targetArgs[0]!
  let len := if target.isAppOfArity ``LT.lt 4 then targetArgs[3]! else targetArgs[1]!
  if !(len.getAppFn.isConstOf ``CudaOxide.Mir.Program.InputEnv.sliceLen) then return
  let some (rowProduct, colHalf) := binaryArgs (stripWordMod targetIndex) ``Nat.add |
    return
  let some (row, stride) := binaryArgs (stripWordMod rowProduct) ``Nat.mul |
    return
  let some (colWrapped, divisor) := binaryArgs colHalf ``Nat.div |
    return
  if divisor.nat? != some 2 then return
  let col := stripWordMod colWrapped
  let some (width, one) := binaryArgs (← match binaryArgs stride ``Nat.div with
      | some (numerator, half) =>
          if half.nat? == some 2 then pure (stripWordMod numerator) else return
      | none => return) ``Nat.add | return
  if one.nat? != some 1 then return
  let height? : Option (Expr × Expr) ← do
    let mut found : Option (Expr × Expr) := none
    for decl in (← getLCtx) do
      let mut pending := #[decl.toExpr]
      while !pending.isEmpty && found.isNone do
        let proof := pending.back!
        pending := pending.pop
        let ty ← whnfR (← instantiateMVars (← inferType proof))
        if ty.isAppOfArity ``And 2 then
          let left ← mkAppM ``And.left #[proof]
          let right ← mkAppM ``And.right #[proof]
          pending := pending.push left |>.push right
        else
          let boundArgs? ←
            if ty.isAppOfArity ``LE.le 4 then
              let args := ty.getAppArgs
              pure (some (args[2]!, args[3]!))
            else
              pure (binaryArgs ty ``Nat.le)
          if let some (boundLhs, boundRhs) := boundArgs? then
            if let some (lhs, height) := binaryArgs boundLhs ``Nat.mul then
              if let some (numerator, one) := binaryArgs lhs ``Nat.add then
                if one.nat? == some 1 && (← isDefEq numerator width) then
                  let targetRhs ← mkAppM ``Nat.mul #[toExpr (2 : Nat), len]
                  let rhsBound ←
                    if ← isDefEq boundRhs targetRhs then
                      pure (some (← mkAppM ``Nat.le_refl #[boundRhs]))
                    else
                      match binaryArgs boundRhs ``Nat.mul, binaryArgs targetRhs ``Nat.mul with
                      | some (boundFactor, boundLen), some (targetFactor, targetLen) =>
                        if ← isDefEq boundFactor targetFactor then
                          let lenEq ← findFact (← mkAppM ``Eq #[boundLen, targetLen])
                          let lenEq ←
                            if let some lenEq := lenEq then
                              pure (some lenEq)
                            else do
                              let reverseEq ← findFact (← mkAppM ``Eq #[targetLen, boundLen])
                              if let some reverseEq := reverseEq then
                                pure (some (← mkAppM ``Eq.symm #[reverseEq]))
                              else
                                pure none
                          if let some lenEq := lenEq then
                            let lenLe ← mkAppM ``Nat.le_of_eq #[lenEq]
                            pure (some (← mkAppM ``Nat.mul_le_mul_left #[boundFactor, lenLe]))
                          else
                            prove (← mkAppM ``LE.le #[boundRhs, targetRhs])
                        else
                          prove (← mkAppM ``LE.le #[boundRhs, targetRhs])
                      | _, _ =>
                        prove (← mkAppM ``LE.le #[boundRhs, targetRhs])
                  if let some rhsBound := rhsBound then
                    let hbound ← mkAppM ``Nat.le_trans #[proof, rhsBound]
                    found := some (height, hbound)
    pure found
  if let some (height, hbound) := height? then
    let hrow ← prove (← mkAppM ``LT.lt #[row, height])
    let hcol ← prove (← mkAppM ``LT.lt #[col, width])
    let hlen ← prove (← mkAppM ``LT.lt #[len, toExpr (2^64)])
    let widthPlusOne ← mkAppM ``Nat.add #[width, toExpr (1 : Nat)]
    let widthBound ← mkAppM ``LT.lt #[widthPlusOne, toExpr (2^64)]
    let hwidth ← findFact widthBound
    if let (some hrow, some hcol, some hlen, some hwidth) := (hrow, hcol, hlen, hwidth) then
      let proof ← mkAppOptM ``checkerboard_half_index_oob_word
        #[some row, some col, some width, some height, some len,
          some hrow, some hcol, some hlen, some hwidth, some hbound]
      (← getMainGoal).assign proof
      replaceMainGoal []
  if !(← getGoals).isEmpty then
    let productHeight? : Option (Expr × Expr) ← do
      let mut found : Option (Expr × Expr) := none
      for decl in (← getLCtx) do
        let mut pending := #[decl.toExpr]
        while !pending.isEmpty && found.isNone do
          let proof := pending.back!
          pending := pending.pop
          let ty ← whnfR (← instantiateMVars (← inferType proof))
          if ty.isAppOfArity ``And 2 then
            pending := pending.push (← mkAppM ``And.left #[proof])
            pending := pending.push (← mkAppM ``And.right #[proof])
          else if ty.isAppOfArity ``LE.le 4 then
            let args := ty.getAppArgs
            let lhs := args[2]!
            let rhs := args[3]!
            let rhsBound? ←
              if ← isDefEq rhs len then
                pure (some (← mkAppM ``Nat.le_refl #[len]))
              else
                let forward ← findFact (← mkAppM ``Eq #[rhs, len])
                if let some equality := forward then
                  pure (some (← mkAppM ``Nat.le_of_eq #[equality]))
                else
                  let reverse ← findFact (← mkAppM ``Eq #[len, rhs])
                  if let some equality := reverse then
                    let equality ← mkAppM ``Eq.symm #[equality]
                    pure (some (← mkAppM ``Nat.le_of_eq #[equality]))
                  else
                    pure none
            if let some rhsBound := rhsBound? then
              if let some (factor₁, factor₂) := binaryArgs lhs ``Nat.mul then
                if ← isDefEq factor₁ width then
                  found := some (factor₂, ← mkAppM ``Nat.le_trans #[proof, rhsBound])
                else if ← isDefEq factor₂ width then
                  let hbound ← mkAppM ``Nat.le_trans #[proof, rhsBound]
                  let commuted ← mkAppM ``nat_mul_bound_comm #[hbound]
                  found := some (factor₁, commuted)
      pure found
    if let some (height, hbound) := productHeight? then
      let hrow ← prove (← mkAppM ``LT.lt #[row, height])
      let hcol ← prove (← mkAppM ``LT.lt #[col, width])
      let hlen ← prove (← mkAppM ``LT.lt #[len, toExpr (2^64)])
      if let (some hrow, some hcol, some hlen) := (hrow, hcol, hlen) then
        let proof ← mkAppOptM ``checkerboard_half_index_oob_product_word
          #[some row, some col, some width, some height, some len,
            some hrow, some hcol, some hlen, some hbound]
        (← getMainGoal).assign proof
        replaceMainGoal []
  if !(← getGoals).isEmpty then
    let div2Bound? : Option (Expr × Expr × Expr × Expr × Expr) ← do
      let mut found : Option (Expr × Expr × Expr × Expr × Expr) := none
      for decl in (← getLCtx) do
        let mut pending := #[decl.toExpr]
        while !pending.isEmpty && found.isNone do
          let proof := pending.back!
          pending := pending.pop
          let ty ← whnfR (← instantiateMVars (← inferType proof))
          if ty.isAppOfArity ``And 2 then
            pending := pending.push (← mkAppM ``And.left #[proof])
            pending := pending.push (← mkAppM ``And.right #[proof])
          else
            let boundArgs? ←
              if ty.isAppOfArity ``LE.le 4 then
                let args := ty.getAppArgs
                pure (some (args[2]!, args[3]!))
              else
                pure (binaryArgs ty ``Nat.le)
            if let some (boundLhs, boundRhs) := boundArgs? then
              if (← isDefEq boundRhs len) then
                if let some (half, height) := binaryArgs boundLhs ``Nat.mul then
                  let twiceHalf ← mkAppM ``Nat.mul #[toExpr (2 : Nat), half]
                  let widthPlusTwo ← mkAppM ``Nat.add #[width, toExpr (2 : Nat)]
                  let lowerProp ← mkAppM ``LE.le #[width, twiceHalf]
                  let upperProp ← mkAppM ``LT.lt #[twiceHalf, widthPlusTwo]
                  let lower ← prove lowerProp
                  let upper ← prove upperProp
                  if let (some lower, some upper) := (lower, upper) then
                    found := some (half, height, proof, lower, upper)
      pure found
    if let some (half, height, hbound, hlower, hupper) := div2Bound? then
      let hrow ← prove (← mkAppM ``LT.lt #[row, height])
      let hcol ← prove (← mkAppM ``LT.lt #[col, width])
      let hlen ← prove (← mkAppM ``LT.lt #[len, toExpr (2^64)])
      let lenUpper ← mkAppM ``LE.le #[len, toExpr (2^63 - 1)]
      let hlenSmall ← findFact lenUpper
      if let (some hrow, some hcol, some hlen, some hlenSmall) := (hrow, hcol, hlen, hlenSmall) then
        let proof ← mkAppOptM ``checkerboard_half_index_oob_div2
          #[some row, some col, some width, some height, some len, some half,
            some hrow, some hcol, some hlen, some hlenSmall, some hlower, some hupper, some hbound]
        (← getMainGoal).assign proof
        replaceMainGoal []

open Lean Elab Tactic Meta in
/-- Bound a wrapped element index by the checked final element of its row. -/
elab "mir_row_end_oob" : tactic => withMainContext do
  let binaryArgs (e : Expr) (op : Name) : Option (Expr × Expr) :=
    if e.isAppOfArity ``HAdd.hAdd 6 && op == ``Nat.add then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMul.hMul 6 && op == ``Nat.mul then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity ``HMod.hMod 6 && op == ``Nat.mod then
      let args := e.getAppArgs
      some (args[4]!, args[5]!)
    else if e.isAppOfArity op 2 then
      let args := e.getAppArgs
      some (args[0]!, args[1]!)
    else
      none
  let stripWordMod (e : Expr) : Expr :=
    match binaryArgs e ``Nat.mod with
    | some (n, m) => if m.nat? == some (2^64) then n else e
    | none => e
  let target ← instantiateMVars (← getMainTarget)
  let (index, len) ←
    if target.isAppOfArity ``LT.lt 4 then
      pure (target.getAppArgs[2]!, target.getAppArgs[3]!)
    else if target.isAppOfArity ``Nat.lt 2 then
      pure (target.getAppArgs[0]!, target.getAppArgs[1]!)
    else
      return
  let some (left, right) := binaryArgs (stripWordMod index) ``Nat.add | return
  let (rowProduct, col) ←
    if let some _ := binaryArgs (stripWordMod left) ``Nat.mul then
      pure (left, right)
    else if let some _ := binaryArgs (stripWordMod right) ``Nat.mul then
      pure (right, left)
    else
      return
  let some (row, width) := binaryArgs (stripWordMod rowProduct) ``Nat.mul | return
  let findFact (prop : Expr) : TacticM (Option Expr) := do
    for decl in (← getLCtx) do
      let ty ← whnfR (← instantiateMVars decl.type)
      if ← isDefEq ty prop then
        return some decl.toExpr
    pure none
  let proveByOmega (prop : Expr) : TacticM (Option Expr) := do
    let saved ← getGoals
    try
      let goal ← mkFreshExprMVar prop
      setGoals [goal.mvarId!]
      runSpeculativeTactic 2000 (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      let proof ← instantiateMVars goal
      setGoals saved
      if solved then pure (some proof) else pure none
    catch e =>
      setGoals saved
      rethrowIfAbort e
      pure none
  let rowBound ← findFact (← mkAppM ``LT.lt #[row, toExpr (16 : Nat)])
  let widthBound ← findFact (← mkAppM ``LT.lt #[width, toExpr (2^32 : Nat)])
  let colBound ← findFact (← mkAppM ``LT.lt #[col, width])
  let product ← mkAppM ``Nat.mul #[row, width]
  let wrappedProduct ← mkAppM ``Nat.mod #[product, toExpr (2^64 : Nat)]
  let lastCol ← mkAppM ``Nat.sub #[width, toExpr (1 : Nat)]
  let rowEnd ← mkAppM ``Nat.add #[wrappedProduct, lastCol]
  let wrappedEnd ← mkAppM ``Nat.mod #[rowEnd, toExpr (2^64 : Nat)]
  let endBound ← findFact (← mkAppM ``LT.lt #[wrappedEnd, len])
  if let (some hrow, some hwidth, some hcol, some hend) :=
      (rowBound, widthBound, colBound, endBound) then
    let proof ← mkAppOptM ``row_block_index_lt_of_end_bound
      #[some row, some width, some col, some len, some hrow, some hwidth, some hcol, some hend]
    (← getMainGoal).assign proof
    replaceMainGoal []
  if !(← getGoals).isEmpty then
    let hwidth ← findFact (← mkAppM ``LT.lt #[width, toExpr (2^32 : Nat)])
    let hcol ← proveByOmega (← mkAppM ``LT.lt #[col, toExpr (16 : Nat)])
    if let (some hwidth, some hcol) := (hwidth, hcol) then
      for decl in (← getLCtx) do
        let ty ← whnfR (← instantiateMVars decl.type)
        let bound? ←
          if ty.isAppOfArity ``LT.lt 4 then
            let args := ty.getAppArgs
            pure (some (args[2]!, args[3]!, decl.toExpr))
          else if ty.isAppOfArity ``Nat.lt 2 then
            let args := ty.getAppArgs
            pure (some (args[0]!, args[1]!, decl.toExpr))
          else
            pure none
        if let some (lhs, rhs, _proof) := bound? then
          if ← isDefEq rhs len then
            if let some (sumL, sumR) := binaryArgs (stripWordMod lhs) ``Nat.add then
              for (endProduct, endCol) in #[(sumL, sumR), (sumR, sumL)] do
                if ← isDefEq endCol col then
                  if let some (maxRow, endWidth) :=
                      binaryArgs (stripWordMod endProduct) ``Nat.mul then
                    if ← isDefEq endWidth width then
                      let hrow ← proveByOmega (← mkAppM ``LE.le #[row, maxRow])
                      let hmaxRow ← proveByOmega
                        (← mkAppM ``LT.lt #[maxRow, toExpr (2^32 : Nat)])
                      if let (some hrow, some hmaxRow) := (hrow, hmaxRow) then
                        let endProduct ← mkAppM ``Nat.mul #[maxRow, width]
                        let endWrappedProduct ← mkAppM ``Nat.mod
                          #[endProduct, toExpr (2^64 : Nat)]
                        let endSum ← mkAppM ``Nat.add #[endProduct, col]
                        let endWrappedSum ← mkAppM ``Nat.add #[endWrappedProduct, col]
                        let endWrapped ← mkAppM ``Nat.mod
                          #[endWrappedSum, toExpr (2^64 : Nat)]
                        let wrappedBound ← findFact
                          (← mkAppM ``LT.lt #[endWrapped, len])
                        let hend ←
                          if let some wrappedBound := wrappedBound then
                            pure (some wrappedBound)
                          else do
                            let plainBound ← proveByOmega
                              (← mkAppM ``LT.lt #[endSum, len])
                            if let some plainBound := plainBound then
                              pure (some (← mkAppOptM ``row_offset_end_bound_of_plain
                                #[some maxRow, some width, some col, some len,
                                  some hmaxRow, some hwidth, some hcol, some plainBound]))
                            else
                              pure none
                        if let some hend := hend then
                          let proof ← mkAppOptM ``row_offset_index_lt_of_end_bound
                            #[some row, some maxRow, some width, some col, some len,
                              some hrow, some hmaxRow, some hwidth, some hcol, some hend]
                          (← getMainGoal).assign proof
                          replaceMainGoal []
                          return

open Lean Elab Tactic Meta in
/-- Use row-major linear-index injectivity when a disjoint-write VC equates two block coordinates. -/
elab "mir_row_major" : tactic => do
  let saved ← saveState
  let attempt : TacticM Bool := do
    let shouldTry ← withMainContext do
      let target ← getMainTarget
      if !target.isAppOfArity ``Eq 3 then return false
      let mut threadCount := 0
      for decl in (← getLCtx) do
        if (← inferType decl.toExpr).isConstOf ``CudaOxide.Mir.Program.ThreadCtx then
          threadCount := threadCount + 1
      pure (threadCount == 2)
    if !shouldTry then return false
    let binaryArgs (e : Expr) (op : Name) : Option (Expr × Expr) :=
      if e.isAppOfArity ``HAdd.hAdd 6 && op == ``Nat.add then
        let args := e.getAppArgs
        some (args[4]!, args[5]!)
      else if e.isAppOfArity ``HMul.hMul 6 && op == ``Nat.mul then
        let args := e.getAppArgs
        some (args[4]!, args[5]!)
      else if e.isAppOfArity op 2 then
        let args := e.getAppArgs
        some (args[0]!, args[1]!)
      else
        none
    let stripWordMod (e : Expr) : Expr :=
      if e.isAppOfArity ``HMod.hMod 6 then
        let args := e.getAppArgs
        if args[5]!.nat? == some 18446744073709551616 then args[4]! else e
      else if e.isAppOfArity ``Nat.mod 2 then
        let args := e.getAppArgs
        if args[1]!.nat? == some 18446744073709551616 then args[0]! else e
      else e
    let decode (e : Expr) : Option (Expr × Expr × Expr) := do
      let (rowProduct, col) ← binaryArgs (stripWordMod e) ``Nat.add
      let (row, width) ← binaryArgs (stripWordMod rowProduct) ``Nat.mul
      some (row, col, stripWordMod width)
    let hasCandidate ← withMainContext do
      let mut found := false
      for decl in (← getLCtx) do
        if decl.type.isAppOfArity ``Eq 3 then
          let ty ← whnfR (← instantiateMVars decl.type)
          let args := ty.getAppArgs
          if (decode args[1]!).isSome && (decode args[2]!).isSome then
            found := true
      pure found
    if !hasCandidate then return false
    withMainContext do
      let findLtProof (lhs rhs : Expr) : TacticM (Option Expr) := do
        for decl in (← getLCtx) do
          if decl.type.isAppOfArity ``LT.lt 4 then
            let ty ← whnfR (← instantiateMVars decl.type)
            let args := ty.getAppArgs
            if (← isDefEq args[2]! lhs) && (← isDefEq args[3]! rhs) then
              return some decl.toExpr
        pure none
      let findProductBound (width height : Expr) : TacticM (Option Expr) := do
        let product ← mkAppM ``Nat.mul #[width, height]
        let limit := toExpr (2^63 - 1)
        let mut intermediate? : Option (Expr × Expr) := none
        let mut result? : Option Expr := none
        for decl in (← getLCtx) do
          if result?.isNone && decl.type.isAppOfArity ``LE.le 4 then
            let ty ← whnfR (← instantiateMVars decl.type)
            let args := ty.getAppArgs
            let boundProof? ←
              if ← isDefEq args[2]! product then
                pure (some decl.toExpr)
              else
                match binaryArgs args[2]! ``Nat.mul with
                | some (left, right) =>
                  if (← isDefEq left height) && (← isDefEq right width) then
                    pure (some (← mkAppM ``nat_mul_bound_comm #[decl.toExpr]))
                  else
                    pure none
                | none =>
                  pure none
            if let some boundProof := boundProof? then
              if ← isDefEq args[3]! limit then
                result? := some boundProof
              else
                intermediate? := some (args[3]!, boundProof)
        if result?.isNone then
          if let some (middle, lowerProof) := intermediate? then
            for decl in (← getLCtx) do
              if result?.isNone && decl.type.isAppOfArity ``LE.le 4 then
                let ty ← whnfR (← instantiateMVars decl.type)
                let args := ty.getAppArgs
                if (← isDefEq args[2]! middle) && (← isDefEq args[3]! limit) then
                  result? := some (← mkAppM ``Nat.le_trans #[lowerProof, decl.toExpr])
        pure result?
      let mut found? :
        Option (Expr × Expr × Expr × Expr × Expr × Expr × Expr × Expr × Expr × Expr × Expr × Expr) := none
      for decl in (← getLCtx) do
        if found?.isNone then
          if decl.type.isAppOfArity ``Eq 3 then
            let ty ← whnfR (← instantiateMVars decl.type)
            let args := ty.getAppArgs
            if let (some (row₁, col₁, width₁), some (row₂, col₂, width₂)) :=
                (decode args[1]!, decode args[2]!) then
              if ← isDefEq width₁ width₂ then
                if let some hcol₁ ← findLtProof col₁ width₁ then
                  if let some hcol₂ ← findLtProof col₂ width₁ then
                    for rowBound in (← getLCtx) do
                      if found?.isNone && rowBound.type.isAppOfArity ``LT.lt 4 then
                        let boundTy ← whnfR (← instantiateMVars rowBound.type)
                        let boundArgs := boundTy.getAppArgs
                        if ← isDefEq boundArgs[2]! row₁ then
                          let height := boundArgs[3]!
                          if let some hrow₂ ← findLtProof row₂ height then
                            if let some hprod ← findProductBound width₁ height then
                              found? := some (row₁, col₁, row₂, col₂, width₁, height,
                                hrow₂, hcol₁, hcol₂, hprod, decl.toExpr, rowBound.toExpr)
      if let some (row₁, col₁, row₂, col₂, width, height, hrow₂, hcol₁,
          hcol₂, hprod, hidx, hrow₁) := found? then
        let inj ← mkAppOptM ``row_major_word_index_injective
          #[some row₁, some col₁, some row₂, some col₂, some width, some height,
            some hrow₁, some hrow₂, some hcol₁, some hcol₂, some hprod, some hidx]
        let hrow ← mkAppM ``And.left #[inj]
        let hcol ← mkAppM ``And.right #[inj]
        let goal ← getMainGoal
        let g₁ ← goal.assert (← mkFreshUserName `hrow_major_row) (← inferType hrow) hrow
        let (_, g₁) ← g₁.intro1P
        let g₂ ← g₁.assert (← mkFreshUserName `hrow_major_col) (← inferType hcol) hcol
        let (_, g₂) ← g₂.intro1P
        replaceMainGoal [g₂]
        evalTactic (← `(tactic| omega))
        return (← getGoals).isEmpty
      return false
  try
    if !(← attempt) then restoreState saved
  catch e =>
    restoreState saved
    rethrowIfAbort e

open Lean Elab Tactic Meta in
/-- Recursively discharges structured VC goals (`∧`, `→`, `ite` splits via native `MVarId.byCases`,
    and `omega` / `mir_mul_mono`) with bounded `iteFuel` (`≤ 16`) and zero `delab` fragility. -/
partial def solveVcGoals (fuel iteFuel orderFuel : Nat) : TacticM Unit := do
  Lean.Core.checkSystem "solveVcGoals"                    -- Enforce deterministic `maxHeartbeats` and interrupt checks
  if fuel == 0 then return
  if (← getGoals).isEmpty then return
  let runToCompletion (heartbeats : Nat) (tac : TSyntax `tactic) : TacticM Bool := do
    let saved ← saveState
    try
      runSpeculativeTactic heartbeats tac
      if (← getGoals).isEmpty then
        pure true
      else
        restoreState saved
        pure false
    catch e =>
      restoreState saved
      rethrowIfAbort e
      pure false
  let getCurrentLCtx : TacticM LocalContext := do
    let goal ← getMainGoal
    return (← goal.getDecl).lctx
  let rawTgt ← withMainContext do instantiateMVars (← getMainTarget)
  if rawTgt.isConstOf ``True then
    evalTactic (← `(tactic| exact True.intro))
    return
  for d in (← withMainContext getLCtx) do
    if !d.isImplementationDetail && d.type.isConstOf ``False then
      let pf ← withMainContext do mkAppOptM ``False.elim #[some rawTgt, some d.toExpr]
      (← getMainGoal).assign pf
      replaceMainGoal []
      return
  let tgt ← withMainContext do whnfR rawTgt
  if tgt.isAppOfArity ``And 2 then                        -- Step 1: Split `P ∧ Q` goals first so each event is solved in isolation
    evalTactic (← `(tactic| constructor))
    let gs ← getGoals
    let mut remaining := #[]
    for g in gs do
      setGoals [g]
      solveVcGoals (fuel - 1) iteFuel orderFuel
      remaining := remaining ++ (← getGoals).toArray
    setGoals remaining.toList
    return
  if tgt.isForall then                                    -- Step 2: Introduce `∀` variables and `→` premises into context
    let (_, g') ← (← getMainGoal).intro (Name.mkSimple s!"hvc_{fuel}")
    replaceMainGoal [g']
    solveVcGoals (fuel - 1) iteFuel orderFuel
    return
  try evalTactic (← `(tactic| dsimp only [List.foldr]))
  catch e =>
    rethrowIfAbort e
    pure ()
  if (← getGoals).isEmpty then return
  let mut gRen ← getMainGoal                              -- Step 3: Normalize hypothesis names so generated proofs never collide
  let mut rIdx := 0
  for d in (← gRen.getDecl).lctx do
    let nm := d.userName.toString
    if !d.isImplementationDetail && !(nm.startsWith "hvc_") && !(nm.startsWith "hacc_") && !(nm.startsWith "hite_") then
      rIdx := rIdx + 1
      gRen ← gRen.rename d.fvarId (Name.mkSimple s!"hacc_{fuel}_{rIdx}")
  replaceMainGoal [gRen]
  try evalTactic (← `(tactic|                             -- Step 4: Unfold `SymInt.eval` / `SymBool.holds` / `reqRelsHold` into plain `Nat` math
    simp only [CudaOxide.Mir.Program.paramBoundsProp, CudaOxide.Mir.Program.reqRelsHold,
               CudaOxide.Mir.Program.ReqRel.holds, CudaOxide.Mir.Program.ReqExpr.checkedOk,
               CudaOxide.Mir.Program.ReqExpr.eval, SymInt.eval, SymBool.holds,
               SymBool.normDisc, extractIteOneCond, SymBool.holdsRaw,
               SymBool.eval, symSpanInBounds, symRankInBounds, symWriteLeafOblig, symPairRaceOblig,
               symSharedAtomicOrdered, Option.isSome, Option.isNone, symSlotGuardOpt,
               Nat.reduceLT,
               evalCmpOp_eq_true, evalCmpOp_eq_false, evalCmpProp,
               CudaOxide.Mir.Program.evalBinOp, CudaOxide.Mir.Program.wordMod, Option.getD,
               ↓reduceIte, eq_self, ne_eq, Nat.not_lt_zero,
               Nat.zero_add, Nat.add_zero, Nat.zero_mul, Nat.mul_zero, Nat.one_mul, Nat.mul_one,
               Nat.reduceAdd, Nat.reduceLT, Nat.lt_irrefl,
               Nat.max_def, Nat.reduceLeDiff, Nat.reduceMod, Nat.reducePow,
               pow2_8, pow2_16, pow2_32, pow2_64,
               pow2_succ_8, pow2_succ_16, pow2_succ_32, pow2_succ_64,
               land_mask_1, land_mask_3, land_mask_7, land_mask_15, land_mask_31,
               land_mask_63, land_mask_127, land_mask_255, land_mask_511, land_mask_1023,
               land_mask_4095, land_mask_16383, land_mask_65535, land_mask_1073741823,
               land_mask_4294967295,
               land_mask_1_rev, land_mask_3_rev, land_mask_7_rev, land_mask_15_rev,
               land_mask_31_rev, land_mask_63_rev, land_mask_127_rev, land_mask_255_rev,
               land_mask_65535_rev,
               tmem_pack_div_assoc, tmem_pack_mod_assoc,
               tmem_pack_div, tmem_pack_div_comm, tmem_pack_mod, tmem_pack_mod_comm,
               tmem_pack_div_zero, tmem_pack_mod_zero,
               and_true, true_and, and_false, false_and,
               or_true, true_or, or_false, false_or, not_true_eq_false, not_false_eq_true,
               false_implies, true_implies, Bool.false_eq_true, Bool.true_eq_false,
               not_or, prop_not_not,
               List.mem_cons, List.not_mem_nil, forall_eq_or_imp, forall_eq,
               Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
               Bool.and_eq_false_iff, Bool.or_eq_false_iff, Bool.not_eq_false',
               Bool.not_false, Bool.not_true, Bool.not_eq_false, Bool.not_eq_true,
               decide_false, decide_true, decide_eq_true_eq, decide_eq_true_iff,
               decide_eq_false_iff_not, beq_iff_eq, bne_iff_ne] at *))
  catch e => rethrowIfAbort e
  if (← getGoals).isEmpty then return
  withMainContext do
    let tgtSimp ← instantiateMVars (← getMainTarget)
    if tgtSimp.isAppOfArity ``And 2 || tgtSimp.isForall then
      solveVcGoals (fuel - 1) iteFuel orderFuel
      return
    let hasDeepWordMod (root : Expr) : MetaM Bool := do
      let cnt ← IO.mkRef (0 : Nat)
      let has64 ← IO.mkRef false
      root.forEach fun sub => do
        if !sub.hasLooseBVars && sub.isAppOfArity ``HMod.hMod 6 then
          let m := sub.getAppArgs[5]!.nat?
          if m == some 4294967296 then cnt.modify (· + 1)
          else if m == some 18446744073709551616 then
            cnt.modify (· + 1)
            has64.set true
        else if !sub.hasLooseBVars && sub.isAppOfArity ``Nat.mod 2 then
          let m := sub.getAppArgs[1]!.nat?
          if m == some 4294967296 then cnt.modify (· + 1)
          else if m == some 18446744073709551616 then
            cnt.modify (· + 1)
            has64.set true
      pure ((← has64.get) && (← cnt.get) ≥ 1)
    let mut needsMod ← hasDeepWordMod tgtSimp
    if !needsMod then
      for decl in (← getCurrentLCtx) do
        if !decl.isImplementationDetail && !needsMod then
          let dTy ← instantiateMVars decl.type
          if dTy.isAppOfArity ``Eq 3 then
            needsMod ← hasDeepWordMod dTy
    if needsMod && (tgtSimp.isAppOfArity ``LT.lt 4 || tgtSimp.isAppOfArity ``Nat.lt 2) then
      evalTactic (← `(tactic| mir_row_end_oob))
      if (← getGoals).isEmpty then
        return
      evalTactic (← `(tactic| mir_half_index_oob))
      if (← getGoals).isEmpty then
        return
      evalTactic (← `(tactic| mir_2d_row_gaps))
      evalTactic (← `(tactic| mir_word_mod))
      evalTactic (← `(tactic| mir_2d_row_gaps))
      if (← runToCompletion 10000 (← `(tactic| omega))) then
        return
    let tryCheckerboard : TacticM Bool := do
      let saved ← saveState
      try
        let contextSizeBefore ← getCurrentLCtx
        evalTactic (← `(tactic| mir_checkerboard))
        let contextSizeAfter ← getCurrentLCtx
        evalTactic (← `(tactic| mir_word_mod))
        if contextSizeBefore.decls.size == contextSizeAfter.decls.size then
          evalTactic (← `(tactic| mir_checkerboard))
        if (← runToCompletion 100000 (← `(tactic| omega))) then
          pure true
        else
          restoreState saved
          pure false
      catch e =>
        restoreState saved
        rethrowIfAbort e
        pure false
    if !needsMod && tgtSimp.isAppOfArity ``Eq 3 then
      evalTactic (← `(tactic| mir_row_major))
      if (← getGoals).isEmpty then return
    if !needsMod && !tgtSimp.isAppOfArity ``Eq 3 then
      if (← runToCompletion 1000 (← `(tactic| omega))) then return -- Step 5: Fast-path linear `omega` before `And` splitting
    for d in (← getCurrentLCtx) do                         -- Step 6: Split any `P ∧ Q` hypothesis into separate facts
      if !d.isImplementationDetail then
        let dTy ← whnfR (← instantiateMVars d.type)
        if dTy.isAppOfArity ``And 2 then
          let subs ← (← getMainGoal).cases d.fvarId
          let mut remaining := #[]
          for sub in subs do
            setGoals [sub.mvarId]
            solveVcGoals (fuel - 1) iteFuel orderFuel
            remaining := remaining ++ (← getGoals).toArray
          setGoals remaining.toList
          return
    if needsMod && (tgtSimp.isAppOfArity ``LT.lt 4 || tgtSimp.isAppOfArity ``Nat.lt 2) then
      evalTactic (← `(tactic| mir_row_end_oob))
      if (← getGoals).isEmpty then
        return
      evalTactic (← `(tactic| mir_half_index_oob))
      if (← getGoals).isEmpty then
        return
      evalTactic (← `(tactic| mir_2d_row_gaps))
      if (← runToCompletion 10000 (← `(tactic| omega))) then
        return
    let findInnerIte (root : Expr) : Option Expr :=
      let rec go (e : Expr) : Option Expr :=
        if e.isAppOfArity ``ite 5 then
          let args := e.getAppArgs
          (go args[1]!).orElse fun _ =>
          (go args[3]!).orElse fun _ =>
          (go args[4]!).orElse fun _ => some args[1]!
        else
          match e with
          | .app f a => (go f).orElse fun _ => go a
          | _ => none
      go root
    let splitIteCond (condExpr : Expr) : TacticM Unit := do
      let hName := Name.mkSimple s!"hite_{fuel}_{iteFuel}"
      let hIte := mkIdent hName
      let (sPos, sNeg) ← (← getMainGoal).byCases condExpr hName
      let simpExcept (thmStx : TSyntax `Lean.Parser.Tactic.simpLemma) : TacticM Unit := do
        if (← getGoals).isEmpty then return
        let decls := (← getCurrentLCtx).decls.toList
        let mut locIds : Array Ident := #[]
        for dOpt in decls do
          if let some d := dOpt then
            if !d.isImplementationDetail && d.userName != hName then
              locIds := locIds.push (mkIdent d.userName)
        try
          if locIds.isEmpty then
            evalTactic (← `(tactic| simp only [$thmStx, ↓reduceIte, eq_self, Nat.not_lt_zero, and_false, false_and, or_false, false_or, and_true, true_and, or_true, true_or]))
          else
            evalTactic (← `(tactic| simp only [$thmStx, ↓reduceIte, eq_self, Nat.not_lt_zero, and_false, false_and, or_false, false_or, and_true, true_and, or_true, true_or] at $locIds* ⊢))
        catch e => rethrowIfAbort e
      setGoals [sPos.mvarId]
      simpExcept (← `(Lean.Parser.Tactic.simpLemma| eq_true $hIte:ident))
      solveVcGoals (fuel - 1) (iteFuel - 1) orderFuel
      let mut remaining := (← getGoals).toArray
      setGoals [sNeg.mvarId]
      simpExcept (← `(Lean.Parser.Tactic.simpLemma| eq_false $hIte:ident))
      solveVcGoals (fuel - 1) (iteFuel - 1) orderFuel
      remaining := remaining ++ (← getGoals).toArray
      setGoals remaining.toList
    if iteFuel > 0 then                                   -- Step 7: Split `ite` in target first before running `mir_mul_mono`
      if let some condExpr := findInnerIte (← instantiateMVars (← getMainTarget)) then
        splitIteCond condExpr
        return
    if needsMod then
      if (← tryCheckerboard) then return
    if false && needsMod && orderFuel > 0 then
      let candidate ← withMainContext do
        let mulRef ← IO.mkRef (#[] : Array (Expr × Expr))
        let pushUniq (a b : Expr) : MetaM Unit :=
          mulRef.modify fun acc =>
            if acc.any (fun (x, y) => x == a && y == b) then acc else acc.push (a, b)
        let collect (e : Expr) : MetaM Unit := do
          e.forEach fun sub => do
            let args? :=
              if sub.isAppOfArity ``HMul.hMul 6 then
                let args := sub.getAppArgs
                some (args[4]!, args[5]!)
              else if sub.isAppOfArity ``Nat.mul 2 then
                let args := sub.getAppArgs
                some (args[0]!, args[1]!)
              else
                none
            if let some (a, b) := args? then
              if !a.hasLooseBVars && !b.hasLooseBVars then
                pushUniq a b
        collect (← instantiateMVars (← getMainTarget))
        for decl in (← getCurrentLCtx) do
          if !decl.isImplementationDetail then
            collect (← instantiateMVars decl.type)
        let threadCtxRefs (root : Expr) : MetaM (Array FVarId) := do
          let refs ← IO.mkRef (#[] : Array FVarId)
          root.forEach fun sub => do
            if let .fvar id := sub then
              if (← inferType sub).isConstOf ``CudaOxide.Mir.Program.ThreadCtx then
                refs.modify fun xs => if xs.contains id then xs else xs.push id
          refs.get
        let mulTerms ← mulRef.get
        let mut candidate : Option (Expr × Expr) := none
        let mut candidateSize := 0
        let exprSize (e : Expr) : MetaM Nat := do
          let size ← IO.mkRef 0
          e.forEach fun _ => size.modify (· + 1)
          size.get
        for i in [:mulTerms.size] do
          let (a1, b1) := mulTerms[i]!
          for j in [i + 1:mulTerms.size] do
            let (a2, b2) := mulTerms[j]!
            let pair? ←
              if b1 == b2 && a1 != a2 && b1.nat?.isNone then
                pure (some (a1, a2))
              else if a1 == a2 && b1 != b2 && a1.nat?.isNone then
                pure (some (b1, b2))
              else
                pure none
            if let some (x, y) := pair? then
              if (← inferType x).isConstOf ``Nat then
                let xRefs ← threadCtxRefs x
                let yRefs ← threadCtxRefs y
                if xRefs.size == 1 && yRefs.size == 1 && xRefs != yRefs then
                  let xSize ← exprSize x
                  let ySize ← exprSize y
                  let size := xSize + ySize
                  if size > candidateSize then
                    candidate := some (x, y)
                    candidateSize := size
        pure candidate
      if let some (x, y) := candidate then
        let hxy ← withMainContext do mkAppM ``LT.lt #[x, y]
        let hyx ← withMainContext do mkAppM ``LT.lt #[y, x]
        let (gLt, gNotLt) ← (← getMainGoal).byCases hxy (Name.mkSimple s!"hmul_lt_{fuel}")
        setGoals [gLt.mvarId]
        solveVcGoals (fuel - 1) iteFuel 0
        let mut remaining := (← getGoals).toArray
        let (gGt, gEq) ← gNotLt.mvarId.byCases hyx (Name.mkSimple s!"hmul_gt_{fuel}")
        setGoals [gGt.mvarId]
        solveVcGoals (fuel - 1) iteFuel 0
        remaining := remaining ++ (← getGoals).toArray
        setGoals [gEq.mvarId]
        solveVcGoals (fuel - 1) iteFuel 0
        remaining := remaining ++ (← getGoals).toArray
        setGoals remaining.toList
        return
    if needsMod then                                      -- Step 8: Fast modulo-rewrite path (avoids splitting context `ite`s)
      let tryPrunedMulOmega : TacticM Bool := do
        let saved ← saveState
        try
          let mut g ← getMainGoal
          let mut dropIds : Array FVarId := #[]
          for decl in (← g.getDecl).lctx do
            if !decl.isImplementationDetail then
              let dTy ← instantiateMVars decl.type
              let dropRef ← IO.mkRef (dTy.isAppOfArity ``Or 2)
              dTy.forEach fun sub => do
                if sub.isAppOfArity ``ite 5 then dropRef.set true
                if sub.isAppOfArity ``LE.le 4 || sub.isAppOfArity ``LT.lt 4 then
                  let lhs := sub.getAppArgs[2]!
                  let rhs := sub.getAppArgs[3]!
                  if let some n := lhs.nat? then
                    if n ≥ 281474976710656 then dropRef.set true
                  if let some n := rhs.nat? then
                    if n ≥ 281474976710656 then dropRef.set true
              if (← dropRef.get) then
                dropIds := dropIds.push decl.fvarId
          if !dropIds.isEmpty then
            g ← g.tryClearMany dropIds
            replaceMainGoal [g]
          if (← runToCompletion 1000 (← `(tactic| (mir_word_mod; omega)))) then
            pure true
          else
            restoreState saved
            pure false
        catch e =>
          restoreState saved
          throw e
      if (← tryPrunedMulOmega) then return
    if iteFuel > 0 then                                   -- Step 9: Case-split `ite` in hypotheses when needed
      let mut iteCondOpt : Option Expr := none
      for decl in (← getCurrentLCtx) do
        if !decl.isImplementationDetail && iteCondOpt.isNone then
          iteCondOpt := findInnerIte (← instantiateMVars decl.type)
      if let some condExpr := iteCondOpt then
        splitIteCond condExpr
        return
    if needsMod then
      if (← tryCheckerboard) then return
    if needsMod && tgtSimp.isAppOfArity ``Eq 3 then
      let targetHasBitwiseOr ← withMainContext do
        let found ← IO.mkRef false
        let scan (root : Expr) := root.forEach fun sub => do
          if sub.isAppOfArity ``HOr.hOr 6 then found.set true
        scan (← instantiateMVars (← getMainTarget))
        for decl in (← getLCtx) do
          if !decl.isImplementationDetail then
            scan (← instantiateMVars decl.type)
        found.get
      if targetHasBitwiseOr then
        evalTactic (← `(tactic| mir_mul_mono))
      evalTactic (← `(tactic| mir_word_mod))
      if targetHasBitwiseOr then
        evalTactic (← `(tactic| mir_mul_mono))
      evalTactic (← `(tactic| mir_row_major))
      if (← getGoals).isEmpty then return
    for d in (← getCurrentLCtx) do                         -- Step 10: Fallback `P ∨ Q` disjunction split
      if !d.isImplementationDetail then
        let dTy ←
          if d.type.isAppOfArity ``Or 2 then
            instantiateMVars d.type
          else if needsMod then
            pure d.type
          else
            whnfR (← instantiateMVars d.type)
        if dTy.isAppOfArity ``Or 2 then
          let subs ← (← getMainGoal).cases d.fvarId
          let mut remaining := #[]
          for sub in subs do
            setGoals [sub.mvarId]
            solveVcGoals (fuel - 1) iteFuel orderFuel
            remaining := remaining ++ (← getGoals).toArray
          setGoals remaining.toList
          return
    if needsMod then
      if (← runToCompletion 1000 (← `(tactic| (mir_word_mod; omega)))) then return
    else
      if (← runToCompletion 1000 (← `(tactic| (mir_mul_mono; omega)))) then return
      if (← runToCompletion 1000 (← `(tactic| (mir_word_mod; omega)))) then return
    let combinedFallback ← `(tactic| (mir_mul_mono; mir_word_mod; mir_mul_mono; omega))
    if !needsMod then
      if (← runToCompletion 1000 combinedFallback) then
        return
    if needsMod then
      let _ ← runToCompletion 10000 (← `(tactic| omega))
    else
      let _ ← runToCompletion 100000 combinedFallback

open Lean Elab Tactic Meta
/-- Invoke `solveVcGoals` with structural, `ite`, and one multiplication-order split. -/
elab "mir_solve_vc" : tactic => do
  solveVcGoals 512 16 1
  if !(← getGoals).isEmpty then
    evalTactic (← `(tactic| omega))

/-- Primary proof tactic for `MirFunc` arithmetic obligations (`no_oob_idx`, `disjoint_writes`,
    `no_data_race`, `MirAssertRedundant`). Unfolds `List.foldr` into per-event subgoals first
    (avoiding monolithic `simp` congruence proofs across large event-pair lists), then unfolds
    symbolic evaluators into `Nat` arithmetic and closes every leaf with `omega`. -/
macro "mir_vc" f:ident : tactic =>
  `(tactic| (
      unfold CudaOxide.Mir.Program.MirFunc.validInput CudaOxide.Mir.Program.MirFunc.validThread
      dsimp only [$f:ident, CudaOxide.Mir.Program.reqRelsHold, CudaOxide.Mir.Program.ReqRel.holds, CudaOxide.Mir.Program.ReqExpr.checkedOk, CudaOxide.Mir.Program.ReqExpr.eval, List.foldr, List.all, Option.isSome, Option.isNone, buildWriteWitnessSym, symSlotGuardOpt, symPairRaceOblig, symSharedAtomicOrdered, Option.getD, eq_self, Nat.reduceBEq, Bool.and_self, Bool.and_true, Bool.true_and, Bool.and_false, Bool.false_and, Bool.false_eq_true, Bool.true_eq_false, false_implies, true_implies, and_true, true_and, ↓reduceIte]
      mir_solve_vc))

end CudaOxide.Proofs.Program
