/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cub/block/block_radix_sort.cuh>

using BlockSort = cub::BlockRadixSort<int, 128, 1>;
// Keep the scratch request in implementation.mlir large enough for this CUB specialization.
static_assert(sizeof(BlockSort::TempStorage) <= 4640);
static_assert(alignof(BlockSort::TempStorage) <= 16);

extern "C" __device__ void cub_sort_128(int* fragment, unsigned scratch_addr) {
    // The tile-library ABI passes the CTA scratch address in shared address space.
    auto* scratch = static_cast<BlockSort::TempStorage*>(__cvta_shared_to_generic(scratch_addr));
    int keys[1] = {*fragment};
    BlockSort(*scratch).Sort(keys);
    // All threads finish reading CUB's temporary storage before the caller reuses it.
    __syncthreads();
    *fragment = keys[0];
}
