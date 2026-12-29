-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

/-!
Negative test: an unpaired literal `parity = 1` wait on Lap 0 returns `true` immediately in hardware
without waiting on the in-flight TMA copy, so reading `TILE` (`shared 0`) must be rejected.
-/

def parity1WaitCfg : ControlFlowCfg :=
  { blockDimX := 32
  , blockDimY := 1
  , clusterDimX := 1
  , numShared := 1
  , numBarriers := 1
  , blocks := [
      { ops := [], succs := [(.coord (.eq .tx (.const 0)), 1), (.coord (.ne .tx (.const 0)), 2)] },
      { ops := [.mbarInit 0 1, .proxyFenceAsyncShared], succs := [(.always, 2)] },
      { ops := [.syncThreads], succs := [(.coord (.eq .tx (.const 0)), 3), (.coord (.ne .tx (.const 0)), 4)] },
      { ops := [.mbarArriveExpectTx 0 128 false, .tmaCopyG2S 0 0 false false], succs := [(.always, 4)] },
      { ops := [], succs := [(.mbarSpin 0, 4), (.mbarReady 0 true .ctaAcquire true 0, 5)] },
      { ops := [.sharedRead 0, .syncThreads], succs := [], isReturn := true }
    ] }

cfg_def_state_map parity1WaitCfg

theorem rejected_parity1_wait :
    UniformBarriersCfg parity1WaitCfg := by
  exact uniform_barriers_cfg_of_stateMap (cfg := parity1WaitCfg) (inv := cfgStateMap) (by decide)
