/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cub/block/block_radix_sort.cuh>

template <int N, int ScratchBytes>
__device__ void sort_block(int* fragment, unsigned scratch_addr) {
    using BlockSort = cub::BlockRadixSort<int, N, 1>;
    using TempStorage = typename BlockSort::TempStorage;
    static_assert(sizeof(TempStorage) <= ScratchBytes);
    static_assert(alignof(TempStorage) <= 16);

    // The tile-library ABI passes the CTA scratch address in shared address space.
    auto* scratch = static_cast<TempStorage*>(__cvta_shared_to_generic(scratch_addr));
    int keys[1] = {*fragment};
    BlockSort(*scratch).Sort(keys);
    // All threads finish reading CUB's temporary storage before the caller reuses it.
    __syncthreads();
    *fragment = keys[0];
}

#define BLOCK_SORT(N, BYTES)                                                    \
    extern "C" __device__ void cub_sort_##N(int* fragment, unsigned scratch) {  \
        sort_block<N, BYTES>(fragment, scratch);                                \
    }
#include "block_sort_sizes.inc"
