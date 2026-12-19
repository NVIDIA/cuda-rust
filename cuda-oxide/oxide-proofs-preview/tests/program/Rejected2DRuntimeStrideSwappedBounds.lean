-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

/-!
Negative test for 2D runtime-stride indexing:
Indexing `col * dim_x + row` while guarding `row < dim_y && col < dim_x` (swapped bounds)
allows two distinct threads `(row=2, col=0)` and `(row=0, col=1)` under `dim_x=2, dim_y=4`
to collide at linear index `2`, so `MirDisjointWrites` must fail.
-/

namespace Swapped2DBounds

/-- Buggy 2D kernel indexing `col * dim_x + row` under swapped bounds `row < dim_y && col < dim_x`. -/
def swapped2DMirFunc : CudaOxide.Mir.Program.MirFunc :=
  { domain := 2
  , blockDimX := 32
  , blockDimY := 16
  , params := [(.slice true), (.scalar 64), (.scalar 64)]
  , requires := [
      { cmp := .ge
      , lhs := .sliceLen 0
      , rhs := .mul (.scalar 1) (.scalar 2) } ]
  , blocks := [
      { args := [⟨0, 0⟩, ⟨1, 64⟩, ⟨2, 64⟩], stmts := [
          (.assign 3 (.sreg .ctaidY)),
          (.assign 4 (.sreg .tidY)),
          (.assign 5 (.constInt 64 16)),
          (.assign 6 (.binOp .mul 64 3 5)),
          (.assign 7 (.binOp .add 64 6 4)),
          (.assign 8 (.sreg .ctaidX)),
          (.assign 9 (.sreg .tidX)),
          (.assign 10 (.constInt 64 32)),
          (.assign 11 (.binOp .mul 64 8 10)),
          (.assign 12 (.binOp .add 64 11 9)),
          -- Swapped bounds: `row < dim_y` (param 2) and `col < dim_x` (param 1)
          (.assign 13 (.cmpOp .lt 7 2)),
          (.assign 14 (.cmpOp .lt 12 1))
        ], term := (.condBr 13 1 [] 3 []) },
      { stmts := [], term := (.condBr 14 2 [] 3 []) },
      { stmts := [
          -- Index still strides `col` by `dim_x` (param 1): `col * dim_x + row`
          (.assign 15 (.binOp .mul 64 12 1)),
          (.assign 16 (.binOp .add 64 15 7)),
          (.assign 19 (.slicePtr 0)),
          (.assign 20 (.ptrOffset 19 16)),
          (.assign 21 .opaqueVal),
          (.store 20 21)
        ], term := (.goto 3 []) },
      { stmts := [], term := .ret }
    ] }

mir_def_sym_table swapped2DMirFunc

/-- Symbolic invariant table for `swapped2DMirFunc`. -/
theorem swapped2D_valid :
    CudaOxide.Proofs.Program.validSymFunc swapped2DMirFunc symTable = true := rfl

/-- Memory-event extraction on `swapped2DMirFunc`. -/
theorem swapped2D_events :
    CudaOxide.Proofs.Program.collectSymMemEvents swapped2DMirFunc symTable = symMemEvents := rfl

set_option maxHeartbeats 500000 in
/-- False claim: swapped coordinate guards do NOT ensure disjoint writes. -/
theorem false_swapped2D_disjoint_writes :
    CudaOxide.Contracts.Program.MirDisjointWrites swapped2DMirFunc 0 := by
  apply CudaOxide.Proofs.Program.vcDisjointWrites_of_table swapped2D_valid swapped2D_events (by mir_bind_pairs)
  mir_vc swapped2DMirFunc

end Swapped2DBounds
