-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

/-!
Negative test for 2D parity-guarded checkerboard indexing with 64-bit word wraparound:
Indexing `(col * (dim_x + 1)) / 2 + row / 2` under `(row + col) % 2 == 0` with swapped
coordinate bounds `row < dim_y && col < dim_x` allows distinct even-parity threads
`(row=3, col=1)` and `(row=4, col=0)` under `dim_x=2, dim_y=5` to collide at index `2`.

Also serves as a non-hang regression test: `Tactic.lean` must strip `% 2^64` on 32-bit
coordinates before product comparison so Lean's integer solver never enters an unbounded
branch-and-bound search over `% 2^64` mixed with `% 2 = 0`.
-/

namespace Swapped2DParityBounds

/-- Buggy 2D parity-guarded kernel with swapped `row < dim_y && col < dim_x` bounds. -/
def swappedParity2DMirFunc : CudaOxide.Mir.Program.MirFunc :=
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
          (.assign 4 (.intCast 64 3)),
          (.assign 5 (.constInt 64 16)),
          (.assign 6 (.binOp .mul 64 4 5)),
          (.assign 7 (.sreg .tidY)),
          (.assign 8 (.intCast 64 7)),
          (.assign 9 (.binOp .add 64 6 8)),
          (.assign 10 (.sreg .ctaidX)),
          (.assign 11 (.intCast 64 10)),
          (.assign 12 (.constInt 64 32)),
          (.assign 13 (.binOp .mul 64 11 12)),
          (.assign 14 (.sreg .tidX)),
          (.assign 15 (.intCast 64 14)),
          (.assign 16 (.binOp .add 64 13 15)),
          -- Swapped bounds: `row < dim_y` (param 2) and `col < dim_x` (param 1)
          (.assign 17 (.cmpOp .lt 9 2)),
          (.assign 18 (.cmpOp .lt 16 1))
        ], term := (.condBr 17 1 [] 4 []) },
      { stmts := [], term := (.condBr 18 2 [] 4 []) },
      { stmts := [
          -- Even parity guard: `(row + col) % 2 == 0`
          (.assign 19 (.binOp .add 64 9 16)),
          (.assign 20 (.constInt 64 2)),
          (.assign 21 (.binOp .rem 64 19 20)),
          (.assign 22 (.constInt 64 0)),
          (.assign 23 (.cmpOp .eq 21 22))
        ], term := (.condBr 23 3 [] 4 []) },
      { stmts := [
          -- Checkerboard half-stride index: `(col * (dim_x + 1)) / 2 + row / 2`
          (.assign 24 (.constInt 64 1)),
          (.assign 25 (.binOp .add 64 1 24)),
          (.assign 26 (.binOp .mul 64 16 25)),
          (.assign 27 (.constInt 64 2)),
          (.assign 28 (.binOp .div 64 26 27)),
          (.assign 29 (.binOp .div 64 9 27)),
          (.assign 30 (.binOp .add 64 28 29)),
          (.assign 31 (.slicePtr 0)),
          (.assign 32 (.ptrOffset 31 30)),
          (.assign 33 .opaqueVal),
          (.store 32 33)
        ], term := (.goto 4 []) },
      { stmts := [], term := .ret }
    ] }

mir_def_sym_table swappedParity2DMirFunc

/-- Symbolic invariant table for `swappedParity2DMirFunc`. -/
theorem swappedParity2D_valid :
    CudaOxide.Proofs.Program.validSymFunc swappedParity2DMirFunc symTable = true := rfl

/-- Memory-event extraction on `swappedParity2DMirFunc`. -/
theorem swappedParity2D_events :
    CudaOxide.Proofs.Program.collectSymMemEvents swappedParity2DMirFunc symTable = symMemEvents := rfl

set_option maxHeartbeats 20000000 in
/-- False claim: swapped coordinate guards do NOT ensure disjoint writes on even-parity cells. -/
theorem false_swappedParity2D_disjoint_writes :
    CudaOxide.Contracts.Program.MirDisjointWrites swappedParity2DMirFunc 0 := by
  apply CudaOxide.Proofs.Program.vcDisjointWrites_of_table swappedParity2D_valid swappedParity2D_events (by mir_bind_pairs)
  mir_vc swappedParity2DMirFunc

end Swapped2DParityBounds
