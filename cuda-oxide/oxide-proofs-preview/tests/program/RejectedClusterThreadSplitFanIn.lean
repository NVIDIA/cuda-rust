/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: thread-dependent peer expression `peer = cluster_ctaidX ^ (tidX % 2)`
across `2` CTAs x `32` threads sends `16` threads from CTA `0` and `16` threads from CTA `1`
to each barrier (`32` total arrivals per barrier). Initializing `mbarrier` with count `64`
leaves `32` slots permanently unfilled, so `mbarrier_wait` deadlocks and must be rejected.
-/
namespace RejectedClusterThreadSplitFanIn

open CudaOxide.Mir.Program CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.Program CudaOxide.Contracts.ControlFlow

/-- 2-CTA x 32-thread cluster kernel with `peer = rank ^ (tid % 2)` and `mbarrier_init(64)`. -/
def clusterThreadSplitMir : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.sreg .tidX),
                  .assign 6 (.constInt 32 2),
                  .assign 7 (.binOp .rem 32 5 6),
                  .assign 8 (.binOp .bitXor 32 4 7),
                  .assign 9 (.mapSharedRank 1 8),
                  .cfgNote (.mbarClusterAddr 0 9),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

cfg_def_mir_control_flow clusterThreadSplitMir

/-- CTA-uniformity witness certificate for `clusterThreadSplitMir`. -/
theorem clusterThreadSplitUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false clusterThreadSplitMir cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true := rfl

/-- Warp-uniformity witness certificate for `clusterThreadSplitMir`. -/
theorem clusterThreadSplitWarpUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith true clusterThreadSplitMir cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true := rfl

/-- Intentionally false: thread-dependent peer routing only guarantees 1-CTA fan-in (`32 < 64`). -/
theorem rejected_cluster_thread_split_fan_in :
    UniformBarriers clusterThreadSplitMir :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs clusterThreadSplitUni_valid clusterThreadSplitWarpUni_valid
    (cfgDerived := cfgDerived) (inv := cfgStateMap) (by decide) rfl rfl rfl rfl rfl rfl rfl

end RejectedClusterThreadSplitFanIn
