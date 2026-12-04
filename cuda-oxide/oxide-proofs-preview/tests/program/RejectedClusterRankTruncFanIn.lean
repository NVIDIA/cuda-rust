/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: narrowing `((cluster_ctaidX + 255) as u8) / 255` wraps modulo 256 at
`cluster_ctaidX = 1`, yielding bijection `[1, 0]` (fan-in `1`, max `32` arrivals per CTA).
Initializing `mbarrier` with count `64` deadlocks and must be rejected by `UniformBarriers`.
-/
namespace RejectedClusterRankTruncFanIn

open CudaOxide.Mir.Program CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.Program CudaOxide.Contracts.ControlFlow

def clusterTruncFanInMir : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.constInt 32 255),
                  .assign 6 (.binOp .add 32 4 5),
                  .assign 7 (.intCast 8 6),
                  .assign 8 (.constInt 8 255),
                  .assign 9 (.binOp .div 8 7 8),
                  .assign 10 (.mapSharedRank 1 9),
                  .cfgNote (.mbarClusterAddr 0 10),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

cfg_def_mir_control_flow clusterTruncFanInMir

theorem clusterTruncUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false clusterTruncFanInMir cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true := rfl

theorem clusterTruncWarpUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith true clusterTruncFanInMir cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true := rfl

-- Intentionally false: after `u8` truncation, peer fan-in is `1` (`32 < 64`).
theorem rejected_cluster_rank_trunc_fan_in :
    UniformBarriers clusterTruncFanInMir :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs clusterTruncUni_valid clusterTruncWarpUni_valid
    (cfgDerived := cfgDerived) (inv := cfgStateMap) (by decide) rfl rfl rfl rfl rfl rfl rfl

end RejectedClusterRankTruncFanIn
