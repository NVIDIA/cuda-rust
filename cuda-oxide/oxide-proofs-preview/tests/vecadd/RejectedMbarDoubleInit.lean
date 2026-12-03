-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

/-!
Negative test: calling `mbarrier_init` a second time on an already-initialized scalar `Barrier`
without an intervening `mbarrier_inval` is undefined behavior in PTX and must be rejected.
-/

def mbarDoubleInitCfg : ControlFlowCfg :=
  { blockDimX := 32
  , blockDimY := 1
  , clusterDimX := 1
  , numShared := 0
  , numBarriers := 1
  , blocks := [
      { ops := [], succs := [(.coord (.eq .tx (.const 0)), 1), (.coord (.ne .tx (.const 0)), 2)] },
      { ops := [.mbarInit 0 1], succs := [(.always, 2)] },
      { ops := [.syncThreads], succs := [(.coord (.eq .tx (.const 0)), 3), (.coord (.ne .tx (.const 0)), 4)] },
      { ops := [.mbarInit 0 1], succs := [(.always, 4)] },
      { ops := [.syncThreads], succs := [], isReturn := true }
    ] }

cfg_def_state_map mbarDoubleInitCfg

theorem rejected_mbar_double_init :
    UniformBarriersCfg mbarDoubleInitCfg := by
  exact uniform_barriers_cfg_of_stateMap (cfg := mbarDoubleInitCfg) (inv := cfgStateMap) (by decide)
