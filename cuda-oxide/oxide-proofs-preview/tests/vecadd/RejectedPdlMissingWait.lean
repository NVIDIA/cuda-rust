-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

/-!
Negative test: a Programmatic Dependent Launch (`PDL`) kernel that issues a global/TMA operation
or `grid::dependency::trigger_dependents()` without first calling `grid::dependency::wait()` on
every path from entry `0` must be rejected by `UniformBarriersCfg`.
-/

def missingPdlWaitCfg : ControlFlowCfg :=
  { blockDimX := 128
  , blockDimY := 1
  , clusterDimX := 1
  , numShared := 0
  , numBarriers := 0
  , blocks := [
      { ops := [.globalMemAccess, .gridDepTrigger], succs := [], isReturn := true }
    ] }

cfg_def_state_map missingPdlWaitCfg

theorem rejected_pdl_missing_wait :
    UniformBarriersCfg missingPdlWaitCfg := by
  exact uniform_barriers_cfg_of_stateMap (cfg := missingPdlWaitCfg) (inv := cfgStateMap) (by decide)
