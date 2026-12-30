/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Regression tests for `CudaOxide.Proofs.Program.Tactic.pruneScratchOmegaGoal`:
`if row >= rows { return; }` leaves `¬ rows ≤ row` in context, which must bound
`row * width` even when `row` is a quotient or a remainder.
-/
namespace EarlyReturnDividedIndexTests
open CudaOxide.Proofs.Program

/-- `if row < rows { .. a[row * width] .. }` with `row = t / 32`. -/
theorem positiveGuard_div (t width rows len : Nat) (hw : 1 ≤ width) (hlen : rows * width ≤ len)
    (h : t / 32 < rows) : t / 32 * width < len := by
  mir_solve_vc

/-- `if row >= rows { return; } .. a[row * width] ..` with `row = t / 32`. -/
theorem earlyReturn_div (t width rows len : Nat) (hw : 1 ≤ width) (hlen : rows * width ≤ len)
    (h : ¬ rows ≤ t / 32) : t / 32 * width < len := by
  mir_solve_vc

/-- The same guard on a remainder. -/
theorem earlyReturn_mod (t width rows len : Nat) (hw : 1 ≤ width) (hlen : rows * width ≤ len)
    (h : ¬ rows ≤ t % 32) : t % 32 * width < len := by
  mir_solve_vc

#print axioms positiveGuard_div
#print axioms earlyReturn_div
#print axioms earlyReturn_mod

end EarlyReturnDividedIndexTests
