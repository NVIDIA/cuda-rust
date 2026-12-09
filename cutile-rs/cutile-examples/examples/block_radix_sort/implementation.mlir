// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

cuda_tile.module @cub_sort {
  // One key in a register per thread. All 128 threads participate in CUB's barriers.
  preview$extern_impl @cub_sort_128 implements @block_radix_sort_i32(
      %keys: preview$fragment<1xi32, local, mem_layout = <(1):(1)>,
                              fragmap = <(1, 128, 1):(0, 1, 0)>>
        {cuda_tile.preview$access = #cuda_tile<preview$access<inout>>}
    ) -> ()
    synchronization = #cuda_tile<preview$synchronization<cta>>
    scratch {smem.size = 4640, smem.alignment = 16}
}
