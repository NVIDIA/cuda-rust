/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: multicast CTA mask `((cluster_ctaidX + 255) as u8) / 128` evaluates to
`1` on CTA 0 and `0` on CTA 1 (`0` is an invalid empty multicast mask in PTX). `UniformBarriers`
must reject it.
-/
namespace RejectedMulticastZeroMask

open CudaOxide.Mir.Program CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.Program CudaOxide.Contracts.ControlFlow

def multicastZeroMir : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .assign 1 (.constInt 32 255),
                  .assign 2 (.binOp .add 32 0 1),
                  .assign 3 (.intCast 8 2),
                  .assign 4 (.constInt 8 128),
                  .assign 5 (.binOp .div 8 3 4),
                  .cfgNote (.multicastMask 5),
                  .clusterSync false]
      , term := .ret }
    ] }

cfg_def_mir_control_flow multicastZeroMir

theorem multicastZeroUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false multicastZeroMir cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true := rfl

theorem multicastZeroWarpUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith true multicastZeroMir cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true := rfl

-- Intentionally false: CTA rank 1 computes mask `0` after `u8` truncation.
theorem rejected_multicast_zero_mask :
    UniformBarriers multicastZeroMir :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs multicastZeroUni_valid multicastZeroWarpUni_valid
    (cfgDerived := cfgDerived) (inv := cfgStateMap) (by decide) rfl rfl rfl rfl rfl rfl rfl

end RejectedMulticastZeroMask
