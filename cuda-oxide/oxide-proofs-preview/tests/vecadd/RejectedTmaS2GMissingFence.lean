/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: threads write `TILE` (`CfgOp.sharedWrite 0`), synchronize via
`warp::sync_mask(u32::MAX)` (`CfgOp.syncWarp true`), and `lane 0` issues a TMA `S2G` store
(`CfgOp.tmaCopyS2G 0`) WITHOUT `fence_proxy_async_shared_cta()`. Because generic shared-memory
writes are not visible to the async TMA proxy without a proxy fence, `UniformBarriersCfg`
must refuse the kernel (`checkUniformBarriersWith` evaluates to `false`).
-/
open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

namespace RejectedTmaS2GMissingFence

def cfg : ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 1, numBarriers := 0
  , blocks := [
      { ops := [.sharedWrite 0, .syncWarp true]
      , succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 1),
                  (.coord (.ne (.mod .tx 32) (.const 0)), 2)] },
      { ops := [.tmaCopyS2G 0, .tmaBulkCommitGroup, .tmaBulkWaitGroupRead 0]
      , succs := [(.always, 2)] },
      { ops := [.syncThreads], isReturn := true } ] }

-- Intentionally false: `tmaCopyS2G 0` is issued without `proxyFenceAsyncShared`.
theorem false_claim : UniformBarriersCfg cfg :=
  uniform_barriers_cfg_of_stateMap (cfg := cfg) (inv := inferStateMap cfg) (by decide)

end RejectedTmaS2GMissingFence
