/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: distinct uniform branch predicates whose operands reuse the same
multi-assigned Tier-2 local scratch register (and condition variable) must never alias in
`uniformGuardsAt` / `validWarpWaitSignal`. Here warp 0 arrives only when `p0 + 1 == 0`,
while warp 1 waits when `p1 + 2 == 0` — a hardware deadlock that `UniformBarriers` must reject.
-/
namespace RejectedUniformKeyCollision

open CudaOxide.Mir.Program CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.Program CudaOxide.Contracts.ControlFlow

def tier2CollisionMir : MirFunc :=
  { domain := 1, blockDimX := 64, blockDimY := 1, numBarriers := 1
  , params := [.scalar 32, .scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩, ⟨1, 0⟩]
      , stmts := [.assign 2 (.sreg .tidX), .assign 3 (.constInt 32 0),
                  .assign 4 (.cmpOp .eq 2 3)]
      , term := .condBr 4 1 [] 2 [] },
      { stmts := [.assign 5 (.constInt 32 1), .cfgNote (.mbarInit 0 5)]
      , term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 6 (.constInt 32 32), .assign 7 (.binOp .div 32 2 6),
                  .assign 8 (.cmpOp .eq 7 3)]
      , term := .condBr 8 3 [] 5 [] },
      { stmts := [.assign 50 (.binOp .add 32 0 5), .assign 51 (.cmpOp .eq 50 3)]
      , term := .condBr 51 4 [] 10 [] },
      { stmts := [.assign 10 (.constInt 32 32), .assign 11 (.binOp .rem 32 2 10),
                  .assign 12 (.cmpOp .eq 11 3)]
      , term := .condBr 12 9 [] 10 [] },
      { stmts := [.assign 15 (.cmpOp .eq 7 5)]
      , term := .condBr 15 6 [] 10 [] },
      { stmts := [.assign 13 (.constInt 32 2), .assign 50 (.binOp .add 32 1 13),
                  .assign 51 (.cmpOp .eq 50 3)]
      , term := .condBr 51 7 [] 10 [] },
      { stmts := [.assign 14 (.mbarTryWait 0 3 3 .ctaAcquire)]
      , term := .condBr 14 8 [] 7 [] },
      { stmts := [], term := .goto 10 [] },
      { stmts := [.mbarArrive 0 3 true false], term := .goto 10 [] },
      { stmts := [], term := .ret }
    ] }

cfg_def_mir_control_flow tier2CollisionMir

theorem tier2Uni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false tier2CollisionMir cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true := rfl

theorem tier2WarpUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith true tier2CollisionMir cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true := rfl

-- Intentionally false: `p0 + 1 == 0` and `p1 + 2 == 0` are unrelated uniform conditions.
theorem rejected_uniform_key_collision :
    UniformBarriers tier2CollisionMir :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs tier2Uni_valid tier2WarpUni_valid
    (cfgDerived := cfgDerived) (inv := cfgStateMap) (by decide) rfl rfl rfl rfl rfl rfl rfl

end RejectedUniformKeyCollision
