// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cub/block/block_radix_sort.cuh>
#include <cuda/std/limits>

template <typename T, int N, int Items>
__device__ __forceinline__ void sort_block(const T* input, T* output, size_t len) {
    using Sort = cub::BlockRadixSort<T, N, Items>;
    __shared__ typename Sort::TempStorage temp;
    size_t base = (size_t(blockIdx.x) * N + threadIdx.x) * Items;
    T keys[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        keys[i] = base + i < len ? input[base+i] : cuda::std::numeric_limits<T>::max();
    Sort(temp).Sort(keys);
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        if (base + i < len) output[base+i] = keys[i];
}
#define ENTRY(name, T, N, I) \
    extern "C" __global__ void cub_##name##_##N##_##I(const T* input, T* output, size_t len) { \
        sort_block<T, N, I>(input, output, len); \
    }
ENTRY(i32, int, 128, 1)
ENTRY(i32, int, 256, 1)
ENTRY(i32, int, 128, 2)
ENTRY(i32, int, 128, 4)
ENTRY(u32, unsigned, 128, 4)
ENTRY(u32, unsigned, 256, 2)
