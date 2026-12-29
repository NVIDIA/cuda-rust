/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.ControlFlow
import CudaOxide.Mir.DeriveCfg

/-!
# Soundness Lemmas for CFG Derivation (`CudaOxide.Proofs.ControlFlow.DeriveCfg`)

Reusable mathematical soundness theorems for `nextPow2Gt64`, `IdxExpr.exclusiveUpperBound`,
and `UniBranchKey.negate`.
-/
namespace CudaOxide.Proofs.ControlFlow

open CudaOxide.Mir.ControlFlow

/-- Every power-of-two upper bound returned by `nextPow2Gt64 m` equals `2 ^ k` and strictly exceeds `m`. -/
theorem nextPow2Gt64_sound (m p : Nat) (h : nextPow2Gt64 m = some p) :
    ∃ k, p = 2 ^ k ∧ m < p := by
  dsimp only [nextPow2Gt64] at h
  by_cases h0 : (m == 0) = true
  · rw [if_pos h0] at h; cases h; exact ⟨0, rfl, by simp_all⟩
  rw [if_neg h0] at h
  by_cases h1 : m < 2
  · rw [if_pos h1] at h; cases h; exact ⟨1, rfl, h1⟩
  rw [if_neg h1] at h
  by_cases h2 : m < 4
  · rw [if_pos h2] at h; cases h; exact ⟨2, rfl, h2⟩
  rw [if_neg h2] at h
  by_cases h3 : m < 8
  · rw [if_pos h3] at h; cases h; exact ⟨3, rfl, h3⟩
  rw [if_neg h3] at h
  by_cases h4 : m < 16
  · rw [if_pos h4] at h; cases h; exact ⟨4, rfl, h4⟩
  rw [if_neg h4] at h
  by_cases h5 : m < 32
  · rw [if_pos h5] at h; cases h; exact ⟨5, rfl, h5⟩
  rw [if_neg h5] at h
  by_cases h6 : m < 64
  · rw [if_pos h6] at h; cases h; exact ⟨6, rfl, h6⟩
  rw [if_neg h6] at h
  by_cases h7 : m < 128
  · rw [if_pos h7] at h; cases h; exact ⟨7, rfl, h7⟩
  rw [if_neg h7] at h
  by_cases h8 : m < 256
  · rw [if_pos h8] at h; cases h; exact ⟨8, rfl, h8⟩
  rw [if_neg h8] at h
  by_cases h9 : m < 512
  · rw [if_pos h9] at h; cases h; exact ⟨9, rfl, h9⟩
  rw [if_neg h9] at h
  by_cases h10 : m < 1024
  · rw [if_pos h10] at h; cases h; exact ⟨10, rfl, h10⟩
  rw [if_neg h10] at h
  by_cases h11 : m < 2048
  · rw [if_pos h11] at h; cases h; exact ⟨11, rfl, h11⟩
  rw [if_neg h11] at h
  by_cases h12 : m < 4096
  · rw [if_pos h12] at h; cases h; exact ⟨12, rfl, h12⟩
  rw [if_neg h12] at h
  by_cases h13 : m < 8192
  · rw [if_pos h13] at h; cases h; exact ⟨13, rfl, h13⟩
  rw [if_neg h13] at h
  by_cases h14 : m < 16384
  · rw [if_pos h14] at h; cases h; exact ⟨14, rfl, h14⟩
  rw [if_neg h14] at h
  by_cases h15 : m < 32768
  · rw [if_pos h15] at h; cases h; exact ⟨15, rfl, h15⟩
  rw [if_neg h15] at h
  by_cases h16 : m < 65536
  · rw [if_pos h16] at h; cases h; exact ⟨16, rfl, h16⟩
  rw [if_neg h16] at h
  by_cases h32 : m < 4294967296
  · rw [if_pos h32] at h; cases h; exact ⟨32, rfl, h32⟩
  rw [if_neg h32] at h
  by_cases h64 : m < 18446744073709551616
  · rw [if_pos h64] at h; cases h; exact ⟨64, rfl, h64⟩
  rw [if_neg h64] at h
  cases h

/-- Soundness of `IdxExpr.exclusiveUpperBound`: for every in-bounds `(tx, ty, cr)` coordinate,
    evaluating `e` yields a value strictly below the computed exclusive upper bound `u`. -/
theorem idxExpr_eval_lt_exclusiveUpperBound
    (e : IdxExpr) (bx by_ cdx tx ty i cr u : Nat)
    (htx : tx < bx) (hty : ty < by_) (hcr : cr < max 1 cdx)
    (hu : e.exclusiveUpperBound bx by_ cdx = some u) :
    e.eval tx ty i cr < u := by
  induction e generalizing u with
  | tx =>
      simp only [IdxExpr.exclusiveUpperBound, Option.some.injEq] at hu
      subst hu; exact htx
  | ty =>
      simp only [IdxExpr.exclusiveUpperBound, Option.some.injEq] at hu
      subst hu; exact hty
  | clusterCtaidX =>
      simp only [IdxExpr.exclusiveUpperBound, Option.some.injEq] at hu
      subst hu; exact hcr
  | loopVar =>
      simp [IdxExpr.exclusiveUpperBound] at hu
  | const c =>
      simp only [IdxExpr.exclusiveUpperBound, Option.some.injEq] at hu
      subst hu; simp [IdxExpr.eval]
  | add a b iha ihb =>
      simp only [IdxExpr.exclusiveUpperBound] at hu
      cases ha : a.exclusiveUpperBound bx by_ cdx with
      | none => simp [ha] at hu
      | some ua =>
          cases hb : b.exclusiveUpperBound bx by_ cdx with
          | none => simp [ha, hb] at hu
          | some ub =>
              simp only [ha, hb] at hu
              split at hu
              · injection hu with hu; subst hu
                have eva := iha ua ha
                have evb := ihb ub hb
                simp only [IdxExpr.eval]; omega
              · cases hu
  | mul a b iha ihb =>
      simp only [IdxExpr.exclusiveUpperBound] at hu
      cases ha : a.exclusiveUpperBound bx by_ cdx with
      | none => simp [ha] at hu
      | some ua =>
          cases hb : b.exclusiveUpperBound bx by_ cdx with
          | none => simp [ha, hb] at hu
          | some ub =>
              simp only [ha, hb] at hu
              split at hu
              · injection hu with hu; subst hu
                have eva := iha ua ha
                have evb := ihb ub hb
                simp only [IdxExpr.eval]
                have h1 : a.eval tx ty i cr ≤ ua - 1 := by omega
                have h2 : b.eval tx ty i cr ≤ ub - 1 := by omega
                have hmul := Nat.mul_le_mul h1 h2
                omega
              · cases hu
  | div a d iha =>
      simp only [IdxExpr.exclusiveUpperBound] at hu
      split at hu
      · cases hu
      · cases ha : a.exclusiveUpperBound bx by_ cdx with
        | none => simp [ha] at hu
        | some ua =>
            simp only [ha, Option.map_some, Option.some.injEq] at hu
            subst hu
            have eva := iha ua ha
            simp only [IdxExpr.eval]
            split
            · have hle : a.eval tx ty i cr ≤ ua - 1 := by omega
              have hdiv := Nat.div_le_div_right (c := d) hle
              omega
            · omega
  | mod a d _ =>
      simp only [IdxExpr.exclusiveUpperBound] at hu
      split at hu
      · cases hu
      · injection hu with hu; subst hu
        simp only [IdxExpr.eval]
        exact Nat.mod_lt _ (Nat.pos_of_ne_zero (by simp_all))
  | bitXor a b iha ihb =>
      simp only [IdxExpr.exclusiveUpperBound] at hu
      cases ha : a.exclusiveUpperBound bx by_ cdx with
      | none => simp [ha] at hu
      | some ua =>
          cases hb : b.exclusiveUpperBound bx by_ cdx with
          | none => simp [ha, hb] at hu
          | some ub =>
              simp only [ha, hb] at hu
              split at hu
              · obtain ⟨k, rfl, hlt⟩ := nextPow2Gt64_sound _ u hu
                have eva := iha ua ha
                have evb := ihb ub hb
                simp only [IdxExpr.eval]
                exact Nat.xor_lt_two_pow (by omega) (by omega)
              · cases hu

/-- Negating a `UniBranchKey` twice restores the original key. -/
theorem uniBranchKey_negate_involutive (k : UniBranchKey) :
    k.negate.negate = k := by
  cases k <;> simp [UniBranchKey.negate]

end CudaOxide.Proofs.ControlFlow
