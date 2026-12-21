-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import CudaOxide

open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

/-!
Negative test: `barrier.cluster.arrive.relaxed.aligned` + `barrier.cluster.wait.aligned`
provides rendezvous without memory visibility (`ordered = false`), so cross-CTA `dsmemAccess`
must be rejected.
-/

def relaxedClusterDsmemCfg : ControlFlowCfg :=
  { blockDimX := 32
  , blockDimY := 1
  , clusterDimX := 2
  , numShared := 1
  , numBarriers := 0
  , blocks := [
      { ops := [.sharedWrite 0, .clusterArrive true, .clusterWait false, .dsmemAccess 0, .clusterSync],
        succs := [], isReturn := true }
    ] }

cfg_def_state_map relaxedClusterDsmemCfg

theorem rejected_relaxed_cluster_dsmem :
    UniformBarriersCfg relaxedClusterDsmemCfg := by
  exact uniform_barriers_cfg_of_stateMap (cfg := relaxedClusterDsmemCfg) (inv := cfgStateMap) (by decide)
