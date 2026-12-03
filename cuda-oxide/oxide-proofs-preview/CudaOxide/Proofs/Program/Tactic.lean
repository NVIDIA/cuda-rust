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
    let tblVal := inferSymTable fVal                      -- Run `inferSymTable` once in compiled native code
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

/-- Product bound when both factors grow in opposite order. -/
theorem mul_le_cross_of_le {a b c d : Nat} (ha : a ≤ d) (hb : b ≤ c) :
    a * b ≤ c * d := by
  calc
    a * b ≤ d * c := Nat.mul_le_mul ha hb
    _ = c * d := Nat.mul_comm d c

/-- Integer product bound when both factors grow in opposite order. -/
theorem int_mul_le_cross_of_le {a b c d : Int} (ha : a ≤ d) (hb : b ≤ c)
    (hb0 : 0 ≤ b) (hd0 : 0 ≤ d) : a * b ≤ c * d := by
  calc
    a * b ≤ d * c := Int.mul_le_mul ha hb hb0 hd0
    _ = c * d := Int.mul_comm d c

/-- Bound a product when the right factor is at most twice its counterpart. -/
theorem nat_mul_le_double_cross {a b c d : Nat} (ha : a ≤ d) (hb : b ≤ 2 * c) :
    a * b ≤ 2 * (c * d) := by
  calc
    a * b ≤ d * (2 * c) := Nat.mul_le_mul ha hb
    _ = 2 * (c * d) := by
      calc
        d * (2 * c) = (d * 2) * c := by rw [← Nat.mul_assoc]
        _ = (2 * d) * c := by rw [Nat.mul_comm d 2]
        _ = 2 * (d * c) := by rw [Nat.mul_assoc]
        _ = 2 * (c * d) := by rw [Nat.mul_comm d c]

/-- Integer counterpart of `nat_mul_le_double_cross`. -/
theorem int_mul_le_double_cross {a b c d : Int} (ha : a ≤ d) (hb : b ≤ 2 * c)
    (hb0 : 0 ≤ b) (hd0 : 0 ≤ d) : a * b ≤ 2 * (c * d) := by
  calc
    a * b ≤ d * (2 * c) := Int.mul_le_mul ha hb hb0 hd0
    _ = 2 * (c * d) := by
      calc
        d * (2 * c) = (d * 2) * c := by rw [← Int.mul_assoc]
        _ = (2 * d) * c := by rw [Int.mul_comm d 2]
        _ = 2 * (d * c) := by rw [Int.mul_assoc]
        _ = 2 * (c * d) := by rw [Int.mul_comm d c]

/-- Strictly bounded row factors leave room for the second half of a 2D index. -/
theorem int_mul_le_double_cross_gap {a b c d : Int} (ha : a < d) (hb : b ≤ 2 * c)
    (ha0 : 0 ≤ a) (hb0 : 0 ≤ b) (hd0 : 0 ≤ d) :
    a * b + 2 * c ≤ 2 * (c * d) := by
  have hstep : a ≤ d - 1 := by omega
  have hprod : a * b ≤ (d - 1) * (2 * c) :=
    Int.mul_le_mul hstep hb hb0 (by omega)
  have hfactor : (d - 1) * (2 * c) = 2 * ((d - 1) * c) := by
    calc
      (d - 1) * (2 * c) = ((d - 1) * 2) * c := by rw [← Int.mul_assoc]
      _ = (2 * (d - 1)) * c := by rw [Int.mul_comm (d - 1) 2]
      _ = 2 * ((d - 1) * c) := by rw [Int.mul_assoc]
  have hdEq : d - 1 + 1 = d := by omega
  calc
    a * b + 2 * c ≤ (d - 1) * (2 * c) + 2 * c :=
      Int.add_le_add_right hprod (2 * c)
    _ = 2 * ((d - 1) * c) + 2 * c := by rw [hfactor]
    _ = 2 * ((d - 1) * c + c) := by rw [← Int.mul_add]
    _ = 2 * ((d - 1 + 1) * c) := by
      congr 1
      rw [Int.add_mul]
      simp
    _ = 2 * (c * d) := by rw [hdEq, Int.mul_comm d c]

/-- Natural-number counterpart of `int_mul_le_double_cross_gap`. -/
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
  have hstep : r₁ + 1 ≤ r₂ := by omega
  have hmul := Nat.mul_le_mul_right width hstep
  have hrow : (r₁ + 1) * width = r₁ * width + width := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Integer counterpart of `mul_row_gap_of_lt` for nonnegative strides. -/
theorem int_mul_row_gap_of_lt {r₁ r₂ width : Int} (h : r₁ < r₂) (hw : 0 ≤ width) :
    r₁ * width + width ≤ r₂ * width := by
  have hstep : r₁ + 1 ≤ r₂ := by omega
  have hmul := Int.mul_le_mul_of_nonneg_right hstep hw
  rw [Int.add_mul, Int.one_mul] at hmul
  exact hmul

/-- Same-factor bridge for strict row gaps when products have distinct stride expressions. -/
theorem int_mul_gap_right_of_eq {r₁ r₂ w₁ w₂ : Int} (hw : w₁ = w₂) (h : r₁ < r₂)
    (hw0 : 0 ≤ w₁) : r₁ * w₁ + w₁ ≤ r₂ * w₂ := by
  subst hw
  exact int_mul_row_gap_of_lt h hw0

/-- Commuted form of `mul_row_gap_of_lt`. -/
theorem mul_row_gap_comm_of_lt {r₁ r₂ width : Nat} (h : r₁ < r₂) :
    width * r₁ + width ≤ width * r₂ := by
  simpa only [Nat.mul_comm width r₁, Nat.mul_comm width r₂] using
    (mul_row_gap_of_lt h : r₁ * width + width ≤ r₂ * width)

/-- Checkerboard index bound with a step bounded by twice the row extent. -/
theorem checkerboard_index_step_lt_int {x row dx dy len step : Int}
    (hx : x < dy) (hrow : row < dx) (hprod : dx * dy ≤ len)
    (hstep : step ≤ 2 * dx) (hx0 : 0 ≤ x) (hrow0 : 0 ≤ row)
    (hdx0 : 0 ≤ dx) (hdy0 : 0 ≤ dy) (hstep0 : 0 ≤ step)
    (hlen : len ≤ 9223372036854775807) :
    x * step < 18446744073709551616 ∧ x * step / 2 + row / 2 < len := by
  have hdx : 0 < dx := by omega
  have hdy : 0 < dy := by omega
  have hprodX : x * step ≤ (dy - 1) * (2 * dx) :=
    Int.mul_le_mul (by omega) hstep hstep0 (by omega)
  have hrow' : row ≤ dx - 1 := by omega
  have hbase : (dy - 1) * dx = dx * dy - dx := by
    calc
      (dy - 1) * dx = dx * (dy - 1) := by rw [Int.mul_comm]
      _ = dx * dy - dx := by rw [Int.mul_sub]; simp
  have hfactor : (dy - 1) * (2 * dx) = 2 * ((dy - 1) * dx) := by
    calc
      (dy - 1) * (2 * dx) = ((dy - 1) * 2) * dx := by rw [← Int.mul_assoc]
      _ = (2 * (dy - 1)) * dx := by rw [Int.mul_comm (dy - 1) 2]
      _ = 2 * ((dy - 1) * dx) := by rw [Int.mul_assoc]
  have hlarge : (dy - 1) * (2 * dx) + (dx - 1) + 2 ≤ 2 * (dx * dy) := by
    calc
      _ = 2 * ((dy - 1) * dx) + (dx - 1) + 2 := by rw [hfactor]
      _ = 2 * (dx * dy - dx) + (dx - 1) + 2 := by rw [hbase]
      _ = 2 * (dx * dy) - dx + 1 := by rw [Int.mul_sub]; omega
      _ ≤ 2 * (dx * dy) := by omega
  have hupper : x * step + row ≤ (dy - 1) * (2 * dx) + (dx - 1) :=
    Int.add_le_add hprodX hrow'
  have hnum : x * step + row + 2 ≤ 2 * (dx * dy) := by omega
  have hdiv : 2 * (x * step / 2 + row / 2) ≤ x * step + row := by omega
  have hstepProd0 : 0 ≤ x * step := Int.mul_nonneg hx0 hstep0
  have hwrapped : x * step < 18446744073709551616 := by omega
  have hidx : x * step / 2 + row / 2 < len := by omega
  exact ⟨hwrapped, hidx⟩

open Lean Elab Tactic Meta in
/-- Keep speculative tactic searches from consuming the full VC heartbeat budget. -/
private def runSpeculativeTactic (tac : TSyntax `tactic) : TacticM Unit := do
  withOptions (fun opts => opts.set `maxHeartbeats 1000) do
    evalTactic tac

open Lean Elab Tactic Meta in
/-- Injects `Nat.mul_le_mul_right` / `Nat.mul_le_mul_left` monotonicity facts, 32x32->64
    non-overflow bounds (`mul_lt_u64_of_u32`), `Nat.and_le_left`/`right` bounds on residual
    `&&&` terms, and disjoint `a ||| b = a + b` identities (`or_eq_add_of_mod_two_pow`) for `omega`. -/
elab "mir_mul_mono" : tactic => withMainContext do
  let mulRef ← IO.mkRef (#[] : Array (Expr × Expr))       -- Mutable buckets collecting nonlinear subterms (`*`, `&`, `|`, `^`)
  let andRef ← IO.mkRef (#[] : Array (Expr × Expr))       -- because `omega` only reasons over linear `+` and constant `*`
  let orRef  ← IO.mkRef (#[] : Array (Expr × Expr))
  let xorRef ← IO.mkRef (#[] : Array (Expr × Expr))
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
  let andTerms ← andRef.get
  let orTerms  ← orRef.get
  let xorTerms ← xorRef.get
  let proveByOmega (prop : Expr) : TacticM (Option Expr) := do -- Helper: speculatively try proving `prop` with `omega`
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar prop
      let mut mvid := sg.mvarId!
      let mut dropIds : Array FVarId := #[]
      for decl in (← mvid.getDecl).lctx do
        if !decl.isImplementationDetail then
          let dTy ← instantiateMVars decl.type
          let mut heavy := dTy.isAppOfArity ``Eq 3 || dTy.isAppOfArity ``Or 2
          if !heavy then
            let r ← IO.mkRef false
            dTy.forEach fun sub => do
              if sub.isAppOfArity ``ite 5 then r.set true
            heavy ← r.get
          if heavy then
            dropIds := dropIds.push decl.fvarId
      mvid ← mvid.tryClearMany dropIds
      setGoals [mvid]
      runSpeculativeTactic (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch _ =>
      setGoals saved
      pure none
  let proveByOmegaCmp (prop : Expr) : TacticM (Option Expr) := do
    match ← proveByOmega prop with
    | some pf => pure (some pf)
    | none =>
        let saved ← getGoals
        try
          let sg ← mkFreshExprMVar prop
          setGoals [sg.mvarId!]
          runSpeculativeTactic (← `(tactic| omega))
          let solved := (← getGoals).isEmpty
          setGoals saved
          if solved then pure (some (← instantiateMVars sg)) else pure none
        catch _ =>
          setGoals saved
          pure none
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
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar pr
      setGoals [sg.mvarId!]
      runSpeculativeTactic (← `(tactic| (simp only [Nat.reducePow]; omega)))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch _ =>
      setGoals saved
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
    let target ← instantiateMVars (← getMainTarget)
    if !(target.isAppOfArity ``LE.le 4 || target.isAppOfArity ``LT.lt 4
        || target.isAppOfArity ``Eq 3) then
      continue
    for j in [:mulTerms.size] do
      if i != j then
        let (a2, b2) := mulTerms[j]!
        let assertFact (pfx : String) (idx : Nat) (pf : Expr) : TacticM Unit := do
          let g' ← (← getMainGoal).assert (Name.mkSimple s!"{pfx}_{idx}") (← inferType pf) pf
          let (_, g'') ← g'.intro1P
          replaceMainGoal [g'']
        if let some eqB ← proveByOmega (← mkAppM ``Eq #[b1, b2]) then
          if let some eqA ← proveByOmega (← mkAppM ``Eq #[a1, a2]) then
            if i < j then
              k := k + 1; assertFact "hmulEq" k (← mkAppM ``mul_eq_of_eq #[eqA, eqB])
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, a2]) then
            k := k + 1
            if (← inferType a1).isConstOf ``Int then
              if let some hb0 ← proveByOmega (← mkAppM ``LE.le #[toExpr (0 : Int), b1]) then
                let gapPf ← mkAppM ``int_mul_gap_right_of_eq #[eqB, plt, hb0]
                assertFact "hmulGap" k gapPf
            else
              assertFact "hmulLt" k (← mkAppM ``mul_lt_right_of_eq #[eqB, plt])
              assertFact "hmulGap" k
                (← mkAppOptM ``mul_row_gap_of_lt #[some a1, some a2, some b1, some plt])
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a2, a1]) then
            k := k + 1
            let eqBRev ← mkAppM ``Eq.symm #[eqB]
            if (← inferType a2).isConstOf ``Int then
              if let some hb0 ← proveByOmega (← mkAppM ``LE.le #[toExpr (0 : Int), b2]) then
                assertFact "hmulGap" k
                  (← mkAppM ``int_mul_gap_right_of_eq #[eqBRev, plt, hb0])
            else
              assertFact "hmulLt" k (← mkAppM ``mul_lt_right_of_eq #[eqBRev, plt])
              assertFact "hmulGap" k
                (← mkAppOptM ``mul_row_gap_of_lt #[some a2, some a1, some b2, some plt])
          else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, a2]) then
            k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_right_of_eq #[eqB, ple])
        if let some eqA ← proveByOmega (← mkAppM ``Eq #[a1, a2]) then
          if !(← proveByOmega (← mkAppM ``Eq #[b1, b2])).isSome then
            if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[b1, b2]) then
              k := k + 1
              assertFact "hmulLt" k (← mkAppM ``mul_lt_left_of_eq #[eqA, plt])
              assertFact "hmulGap" k
                (← mkAppOptM ``mul_row_gap_comm_of_lt #[some b1, some b2, some a1, some plt])
            else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, b2]) then
              k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_left_of_eq #[eqA, ple])
        if let some eqBA ← proveByOmega (← mkAppM ``Eq #[b1, a2]) then
          if let some eqAB ← proveByOmega (← mkAppM ``Eq #[a1, b2]) then
            if i < j then
              k := k + 1; assertFact "hmulComm" k (← mkAppM ``mul_eq_of_comm_eq #[eqAB, eqBA])
          else if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, b2]) then
            k := k + 1; assertFact "hmulLt" k (← mkAppM ``mul_lt_comm_right #[eqBA, plt])
          else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, b2]) then
            k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_comm_right #[eqBA, ple])
        if let some eqAB ← proveByOmega (← mkAppM ``Eq #[a1, b2]) then
          if !(← proveByOmega (← mkAppM ``Eq #[b1, a2])).isSome then
            if let some plt ← proveByOmegaCmp (← mkAppM ``LT.lt #[b1, a2]) then
              k := k + 1; assertFact "hmulLt" k (← mkAppM ``mul_lt_comm_left #[eqAB, plt])
            else if let some ple ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, a2]) then
              k := k + 1; assertFact "hmul" k (← mkAppM ``mul_le_comm_left #[eqAB, ple])
  let target ← instantiateMVars (← getMainTarget)
  if !(target.isAppOfArity ``LE.le 4 || target.isAppOfArity ``LT.lt 4
      || target.isAppOfArity ``Eq 3) then
    return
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
      let related ← do
        let c1 ← containsExpr a1 a2
        let c2 ← containsExpr a2 a1
        let c3 ← containsExpr a1 b2
        let c4 ← containsExpr b2 a1
        let c5 ← containsExpr b1 a2
        let c6 ← containsExpr a2 b1
        let c7 ← containsExpr b1 b2
        let c8 ← containsExpr b2 b1
        pure (c1 || c2 || c3 || c4 || c5 || c6 || c7 || c8)
      if related then
        let assertProductBound (ha hb : Expr) (crossed : Bool) : TacticM Unit := do
          let ty ← inferType a1
          let pfOpt ← if ty.isConstOf ``Int then do
            let zero := toExpr (0 : Int)
            let second := if crossed then b2 else a2
            match ← proveByOmega (← mkAppM ``LE.le #[zero, b1]),
                ← proveByOmega (← mkAppM ``LE.le #[zero, second]) with
            | some hb0, some hs0 =>
              if crossed then
                pure (some (← mkAppM ``int_mul_le_cross_of_le #[ha, hb, hb0, hs0]))
              else
                pure (some (← mkAppM ``Int.mul_le_mul #[ha, hb, hb0, hs0]))
            | _, _ => pure none
          else if crossed then
            pure (some (← mkAppM ``mul_le_cross_of_le #[ha, hb]))
          else
            pure (some (← mkAppM ``Nat.mul_le_mul #[ha, hb]))
          if let some pf := pfOpt then
            let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulBoth_{k}") (← inferType pf) pf
            let (_, g'') ← g'.intro1P
            replaceMainGoal [g'']
        let sameA ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, a2])
        let sameB ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, b2])
        if let some ha := sameA then
          if let some hb := sameB then
            k := k + 1
            assertProductBound ha hb false
        let crossA ← proveByOmegaCmp (← mkAppM ``LE.le #[a1, b2])
        let crossB ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, a2])
        if let some ha := crossA then
          if let some hb := crossB then
            k := k + 1
            assertProductBound ha hb true
        let ty ← inferType a2
        let two := if ty.isConstOf ``Int then toExpr (2 : Int) else toExpr (2 : Nat)
        let twiceA2 ← mkAppM ``HMul.hMul #[two, a2]
        let scaledB ← proveByOmegaCmp (← mkAppM ``LE.le #[b1, twiceA2])
        if let some ha := crossA then
          if let some hb := scaledB then
            let bound ← if ty.isConstOf ``Int then do
              match ← proveByOmega (← mkAppM ``LE.le #[toExpr (0 : Int), b1]),
                  ← proveByOmega (← mkAppM ``LE.le #[toExpr (0 : Int), b2]) with
              | some hb0, some hd0 =>
                  pure (some (← mkAppM ``int_mul_le_double_cross #[ha, hb, hb0, hd0]))
              | _, _ => pure none
            else
              pure (some (← mkAppM ``nat_mul_le_double_cross #[ha, hb]))
            if let some pf := bound then
              k := k + 1
              let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulDouble_{k}") (← inferType pf) pf
              let (_, g'') ← g'.intro1P
              replaceMainGoal [g'']
            let strictA ← proveByOmegaCmp (← mkAppM ``LT.lt #[a1, b2])
            if let some haStrict := strictA then
              if ty.isConstOf ``Int then
                let zero := toExpr (0 : Int)
                let nonnegA ← proveByOmega (← mkAppM ``LE.le #[zero, a1])
                let nonnegB ← proveByOmega (← mkAppM ``LE.le #[zero, b1])
                let nonnegD ← proveByOmega (← mkAppM ``LE.le #[zero, b2])
                match nonnegA, nonnegB, nonnegD with
                | some ha0, some hb0, some hd0 =>
                    let pf ← mkAppM ``int_mul_le_double_cross_gap
                      #[haStrict, hb, ha0, hb0, hd0]
                    k := k + 1
                    let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulGap_{k}") (← inferType pf) pf
                    let (_, g'') ← g'.intro1P
                    replaceMainGoal [g'']
                | _, _, _ => pure ()
              else
                let pf ← mkAppM ``nat_mul_le_double_cross_gap #[haStrict, hb]
                k := k + 1
                let g' ← (← getMainGoal).assert (Name.mkSimple s!"hmulGap_{k}") (← inferType pf) pf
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
    let saved ← getGoals
    try
      let sg ← mkFreshExprMVar prop
      let mut mvid := sg.mvarId!
      let mut dropIds : Array FVarId := #[]
      for decl in (← mvid.getDecl).lctx do
        if !decl.isImplementationDetail then
          let dTy ← instantiateMVars decl.type
          let mut heavy := dTy.isAppOfArity ``Eq 3 || dTy.isAppOfArity ``Or 2
          if !heavy then
            let r ← IO.mkRef false
            dTy.forEach fun sub => do
              if sub.isAppOfArity ``ite 5 then r.set true
            heavy ← r.get
          if heavy then
            dropIds := dropIds.push decl.fvarId
      mvid ← mvid.tryClearMany dropIds
      setGoals [mvid]
      runSpeculativeTactic (← `(tactic| omega))
      let solved := (← getGoals).isEmpty
      setGoals saved
      if solved then pure (some (← instantiateMVars sg)) else pure none
    catch _ =>
      setGoals saved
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
      try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$layerIds,*])) catch _ => pure ()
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
        try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$layerIds,*] at $locIds*)) catch _ => pure ()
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
  try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) only [$d1:ident, $d2:ident, $d3:ident, $d4:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident] at *)) catch _ => pure ()

/-- Classical double-negation elimination as an unconditional equality for `simp only` (`0` typeclass search). -/
theorem prop_not_not (p : Prop) : (¬¬p) = p := propext Classical.not_not

open Lean Elab Tactic Meta in
/-- Recursively discharges structured VC goals (`∧`, `→`, `ite` splits via native `MVarId.byCases`,
    and `omega` / `mir_mul_mono`) with bounded `iteFuel` (`≤ 16`) and zero `delab` fragility. -/
partial def solveVcGoals (fuel iteFuel : Nat) : TacticM Unit := do
  if fuel == 0 then return
  if (← getGoals).isEmpty then return
  let runToCompletion (tac : TSyntax `tactic) : TacticM Bool := do
    let saved ← saveState
    try
      runSpeculativeTactic tac
      if (← getGoals).isEmpty then
        pure true
      else
        restoreState saved
        pure false
    catch _ =>
      restoreState saved
      pure false
  let rawTgt ← withMainContext do instantiateMVars (← getMainTarget)
  if rawTgt.isConstOf ``True then
    evalTactic (← `(tactic| exact True.intro))
    return
  for d in (← withMainContext getLCtx) do
    if !d.isImplementationDetail && (← withMainContext do instantiateMVars d.type).isConstOf ``False then
      let pf ← withMainContext do mkAppOptM ``False.elim #[some rawTgt, some d.toExpr]
      (← getMainGoal).assign pf
      replaceMainGoal []
      return
  let tgt ← withMainContext do whnfR rawTgt
  if tgt.isAppOfArity ``And 2 then                        -- Step 1: Split `P ∧ Q` goals first so each event is solved in isolation
    evalTactic (← `(tactic| constructor))
    let gs ← getGoals
    for g in gs do
      setGoals [g]
      solveVcGoals (fuel - 1) iteFuel
    setGoals []
    return
  if tgt.isForall then                                    -- Step 2: Introduce `∀` variables and `→` premises into context
    let (_, g') ← (← getMainGoal).intro (Name.mkSimple s!"hvc_{fuel}")
    replaceMainGoal [g']
    solveVcGoals (fuel - 1) iteFuel
    return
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
               Nat.zero_add, Nat.add_zero, Nat.zero_mul, Nat.mul_zero,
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
  catch _ => pure ()
  if (← getGoals).isEmpty then return
  withMainContext do
    let tgtSimp ← instantiateMVars (← getMainTarget)
    if tgtSimp.isAppOfArity ``And 2 || tgtSimp.isForall then
      solveVcGoals (fuel - 1) iteFuel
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
      pure ((← has64.get) && (← cnt.get) ≥ 3)
    let mut needsMod ← hasDeepWordMod tgtSimp
    if !needsMod then
      for decl in (← getLCtx) do
        if !decl.isImplementationDetail && !needsMod then
          let dTy ← instantiateMVars decl.type
          if dTy.isAppOfArity ``Eq 3 then
            needsMod ← hasDeepWordMod dTy
    if !needsMod then
      if (← runToCompletion (← `(tactic| omega))) then return -- Step 5: Fast-path linear `omega` before `And` splitting
    for d in (← getLCtx) do                               -- Step 6: Split any `P ∧ Q` hypothesis into separate facts
      if !d.isImplementationDetail then
        let dTy ← whnfR (← instantiateMVars d.type)
        if dTy.isAppOfArity ``And 2 then
          let subs ← (← getMainGoal).cases d.fvarId
          for sub in subs do
            setGoals [sub.mvarId]
            solveVcGoals (fuel - 1) iteFuel
          setGoals []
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
        let decls ← withMainContext do pure (← getLCtx).decls.toList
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
        catch _ => pure ()
      setGoals [sPos.mvarId]
      simpExcept (← `(Lean.Parser.Tactic.simpLemma| eq_true $hIte:ident))
      solveVcGoals (fuel - 1) (iteFuel - 1)
      setGoals [sNeg.mvarId]
      simpExcept (← `(Lean.Parser.Tactic.simpLemma| eq_false $hIte:ident))
      solveVcGoals (fuel - 1) (iteFuel - 1)
      setGoals []
    if iteFuel > 0 then                                   -- Step 7: Split `ite` in target first before running `mir_mul_mono`
      if let some condExpr := findInnerIte (← instantiateMVars (← getMainTarget)) then
        splitIteCond condExpr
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
          if (← runToCompletion (← `(tactic| (mir_word_mod; omega)))) then
            pure true
          else if (← runToCompletion (← `(tactic| (mir_mul_mono; mir_word_mod; mir_mul_mono; omega)))) then
            pure true
          else
            restoreState saved
            pure false
        catch _ =>
          restoreState saved
          pure false
      if (← tryPrunedMulOmega) then return
    if iteFuel > 0 then                                   -- Step 9: Case-split `ite` in hypotheses when needed
      let mut iteCondOpt : Option Expr := none
      for decl in (← getLCtx) do
        if !decl.isImplementationDetail && iteCondOpt.isNone then
          iteCondOpt := findInnerIte (← instantiateMVars decl.type)
      if let some condExpr := iteCondOpt then
        splitIteCond condExpr
        return
    for d in (← getLCtx) do                               -- Step 10: Fallback `P ∨ Q` disjunction split
      if !d.isImplementationDetail then
        let dTy ← whnfR (← instantiateMVars d.type)
        if dTy.isAppOfArity ``Or 2 then
          let subs ← (← getMainGoal).cases d.fvarId
          for sub in subs do
            setGoals [sub.mvarId]
            solveVcGoals (fuel - 1) iteFuel
          setGoals []
          return
    if (← runToCompletion (← `(tactic| (mir_mul_mono; omega)))) then return
    if (← runToCompletion (← `(tactic| (mir_word_mod; omega)))) then return
    if (← runToCompletion (← `(tactic| (mir_mul_mono; mir_word_mod; mir_mul_mono; omega)))) then
      return
    if needsMod then
      let tryMulOrderSplit : TacticM Bool := withMainContext do
        let mulRef ← IO.mkRef (#[] : Array (Expr × Expr))
        let pushUniq (a b : Expr) : MetaM Unit :=
          mulRef.modify fun acc =>
            if acc.any (fun (x, y) => x == a && y == b) then acc else acc.push (a, b)
        let collect (e : Expr) : MetaM Unit := do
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
                if !a.hasLooseBVars && !b.hasLooseBVars
                    && a.nat?.isNone && b.nat?.isNone then
                  pushUniq a b
        collect (← instantiateMVars (← getMainTarget))
        for decl in (← getLCtx) do
          if !decl.isImplementationDetail then
            collect (← instantiateMVars decl.type)
        let mulTerms ← mulRef.get
        let proveByOmega (prop : Expr) : TacticM Bool := do
          let sg ← mkFreshExprMVar prop
          let saved := (← getGoals)
          setGoals [sg.mvarId!]
          let solved ← try
            runSpeculativeTactic (← `(tactic| omega))
            pure (← getGoals).isEmpty
          catch _ =>
            pure false
          setGoals saved
          pure solved
        let hasHypothesis (prop : Expr) : MetaM Bool := do
          for decl in (← getLCtx) do
            if !decl.isImplementationDetail then
              if (← isDefEq (← inferType decl.toExpr) prop) then
                return true
          return false
        let threadCtxRefs (root : Expr) : MetaM (Array FVarId) := do
          let refs ← IO.mkRef (#[] : Array FVarId)
          root.forEach fun sub => do
            if let .fvar id := sub then
              let ty ← inferType sub
              if ty.isConstOf ``CudaOxide.Mir.Program.ThreadCtx then
                refs.modify fun xs => if xs.contains id then xs else xs.push id
          refs.get
        for i in [:mulTerms.size] do
          let (a1, b1) := mulTerms[i]!
          for j in [i + 1:mulTerms.size] do
            let (a2, b2) := mulTerms[j]!
            let candidate ←
              if b1 == b2 && a1 != a2 && b1.nat?.isNone
                  && (← threadCtxRefs a1).size == 1
                  && (← threadCtxRefs a2).size == 1
                  && (← threadCtxRefs a1) != (← threadCtxRefs a2) then
                pure (some (a1, a2))
              else if a1 == a2 && b1 != b2 && a1.nat?.isNone
                  && (← threadCtxRefs b1).size == 1
                  && (← threadCtxRefs b2).size == 1
                  && (← threadCtxRefs b1) != (← threadCtxRefs b2) then
                pure (some (b1, b2))
              else
                pure none
            if let some (x, y) := candidate then
              let hxy ← mkAppM ``LT.lt #[x, y]
              let hyx ← mkAppM ``LT.lt #[y, x]
              let heq ← mkAppM ``Eq #[x, y]
              if !(← hasHypothesis hxy) && !(← hasHypothesis hyx) && !(← hasHypothesis heq)
                  && !(← proveByOmega hxy) && !(← proveByOmega hyx) && !(← proveByOmega heq) then
                let orderProof ← mkAppM ``Nat.lt_trichotomy #[x, y]
                let orderType ← inferType orderProof
                let g ← getMainGoal
                let g' ← g.assert (Name.mkSimple s!"hmul_order_{fuel}") orderType orderProof
                let (_, g'') ← g'.intro1P
                replaceMainGoal [g'']
                return true
        pure false
      if (← tryMulOrderSplit) then
        solveVcGoals (fuel - 1) iteFuel
        return
    evalTactic (← `(tactic| (mir_mul_mono; mir_word_mod; mir_mul_mono; omega)))

/-- Invoke `solveVcGoals` with structural fuel `512` and `ite` case-split fuel `16`. -/
elab "mir_solve_vc" : tactic => solveVcGoals 512 16

/-- Primary proof tactic for `MirFunc` arithmetic obligations (`no_oob_idx`, `disjoint_writes`,
    `no_data_race`, `MirAssertRedundant`). Unfolds `List.foldr` into per-event subgoals first
    (avoiding monolithic `simp` congruence proofs across large event-pair lists), then unfolds
    symbolic evaluators into `Nat` arithmetic and closes every leaf with `omega`. -/
macro "mir_vc" f:ident : tactic =>
  `(tactic| (
      unfold CudaOxide.Mir.Program.MirFunc.validInput CudaOxide.Mir.Program.MirFunc.validThread
      dsimp only [$f:ident, CudaOxide.Mir.Program.reqRelsHold, CudaOxide.Mir.Program.ReqRel.holds, CudaOxide.Mir.Program.ReqExpr.checkedOk, CudaOxide.Mir.Program.ReqExpr.eval, List.foldr, List.all, Option.isSome, Option.isNone, buildWriteWitnessSym, symSlotGuardOpt, symPairRaceOblig, symSharedAtomicOrdered, Option.getD, eq_self, Bool.and_self, Bool.and_true, Bool.true_and, Bool.and_false, Bool.false_and, Bool.false_eq_true, Bool.true_eq_false, false_implies, true_implies, and_true, true_and, ↓reduceIte]
      mir_solve_vc))

end CudaOxide.Proofs.Program
