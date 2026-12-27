#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace basalt::kernels {

inline int tiles_per_group(int tiles, int64_t tile_bytes, int64_t budget) {
    return (int) std::clamp<int64_t>(budget / tile_bytes, 1, tiles);
}

// Sweep Y for each group of X tiles. X runs fastest, including in the last partial group.
__device__ __forceinline__ int2 grouped_tile(int index, int nx, int ny, int group) {
    const int first = index / (group * ny) * group;
    const int width = min(group, nx - first), local = index - first * ny;
    return make_int2(first + local % width, local / width);
}

// Find the last expert starting at or before key, skipping empty experts with equal offsets.
// A warp probes the plan (up to 1024 experts) first by groups of 32, then within one group.
__device__ __forceinline__ int expert_for(const int32_t* offsets, int n, int key, int tiles = 1) {
#if BASALT_CUDA_CC == 110
    const int lane = threadIdx.x & 31;
    int i = lane * 32;
    const int start = __reduce_max_sync(0xffffffffu, i < n && offsets[i] * tiles <= key ? i : 0);
    i = start + lane;
    return __reduce_max_sync(0xffffffffu, i < n && offsets[i] * tiles <= key ? i : 0);
#else
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (offsets[mid] * tiles <= key) lo = mid; else hi = mid;
    }
    return lo;
#endif
}

}  // namespace basalt::kernels
