// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

cuda_tile.module @cub_sort {
  preview$func extern @block_radix_sort_i32(
      %keys: tile<128xi32> {cuda_tile.preview$access = #cuda_tile<preview$access<inout>>}
    ) -> (tile<128xi32>)
}
