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

}  // namespace basalt::kernels
