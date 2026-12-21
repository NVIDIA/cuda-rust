/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: threads write `SMEM_EPI0` (`CfgOp.sharedWrite 0`), fence + sync, and `lane 0`
issues `tmaCopyS2G 0` + `tmaBulkCommitGroup`, then immediately calls `tmaBulkWaitGroupRead 1`
(leaving 1 group in flight!) + `syncWarp` and overwrites `SMEM_EPI0` (`CfgOp.sharedWrite 0`) BEFORE
draining to `0` at exit. Because zero newer commit groups were pushed after `SMEM_EPI0`'s group,
`wait_group_read(1)` does NOT retire `SMEM_EPI0`, so `UniformBarriersCfg` must refuse the kernel.
-/
open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

namespace RejectedTmaS2GUndrainedWrite

def cfg : ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 1, numBarriers := 0
  , blocks := [
      { ops := [.sharedWrite 0, .proxyFenceAsyncShared, .syncWarp true]
      , succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 1),
                  (.coord (.ne (.mod .tx 32) (.const 0)), 2)] },
      { ops := [.tmaCopyS2G 0, .tmaBulkCommitGroup, .tmaBulkWaitGroupRead 1]
      , succs := [(.always, 2)] },
      { ops := [.syncWarp true, .sharedWrite 0, .proxyFenceAsyncShared, .syncWarp true]
      , succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 3),
                  (.coord (.ne (.mod .tx 32) (.const 0)), 4)] },
      { ops := [.tmaCopyS2G 0, .tmaBulkCommitGroup, .tmaBulkWaitGroupRead 0]
      , succs := [(.always, 4)] },
      { ops := [.syncThreads], isReturn := true } ] }

-- Intentionally false: `tmaBulkWaitGroupRead 1` leaves `SMEM_EPI0` in flight during the second write!
theorem false_claim : UniformBarriersCfg cfg :=
  uniform_barriers_cfg_of_stateMap (cfg := cfg) (inv := inferStateMap cfg) (by decide)

end RejectedTmaS2GUndrainedWrite
