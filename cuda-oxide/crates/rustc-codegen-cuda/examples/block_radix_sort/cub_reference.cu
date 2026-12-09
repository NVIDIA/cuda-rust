// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cub/block/block_radix_sort.cuh>
#include <climits>

template <int N>
__device__ __forceinline__ void sort_block(const int* input, int* output, size_t len) {
    using Sort = cub::BlockRadixSort<int, N, 1>;
    __shared__ typename Sort::TempStorage temp;
    size_t i = size_t(blockIdx.x) * N + threadIdx.x;
    int keys[1] = {i < len ? input[i] : INT_MAX};
    Sort(temp).Sort(keys);
    if (i < len) output[i] = keys[0];
}
extern "C" __global__ void cub_128(const int* input, int* output, size_t len) {
    sort_block<128>(input, output, len);
}
extern "C" __global__ void cub_256(const int* input, int* output, size_t len) {
    sort_block<256>(input, output, len);
}
