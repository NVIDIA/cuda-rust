-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

/-!
Negative test: `cp_async_wait_group(1)` with only 1 group committed leaves `shared 0` in flight,
so reading `shared 0` before `cp_async_wait_group(0)` must be rejected.
-/

def cpAsyncUndrainedCfg : ControlFlowCfg :=
  { blockDimX := 32
  , blockDimY := 1
  , clusterDimX := 1
  , numShared := 1
  , numBarriers := 0
  , blocks := [
      { ops := [.cpAsyncIssue 0, .cpAsyncCommitGroup, .cpAsyncWaitGroup 1, .syncThreads, .sharedRead 0],
        succs := [], isReturn := true }
    ] }

cfg_def_state_map cpAsyncUndrainedCfg

theorem rejected_cp_async_undrained_read :
    UniformBarriersCfg cpAsyncUndrainedCfg := by
  exact uniform_barriers_cfg_of_stateMap (cfg := cpAsyncUndrainedCfg) (inv := cfgStateMap) (by decide)
