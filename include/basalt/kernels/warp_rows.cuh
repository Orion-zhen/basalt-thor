#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {

// A full warp sums Rows independent vectors in the usual XOR order (16, 8, 4, 2, 1).
// Each pair keeps two different rows instead of duplicate sums. Row r ends in the
// 32 / Rows consecutive lanes starting at r * (32 / Rows).
template <int Rows>
__device__ __forceinline__ float warp_row_sum(float (&v)[Rows], int lane) {
    static_assert(Rows > 0 && 32 % Rows == 0);
#pragma unroll
    for (int n = Rows / 2; n > 0; n >>= 1) {
        const int offset = n * (32 / Rows);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float a = v[i], b = v[i + n];
            v[i] = ((lane & offset) ? b : a) + __shfl_xor_sync(0xffffffffu, (lane & offset) ? a : b, offset);
        }
    }
#pragma unroll
    for (int offset = 16 / Rows; offset > 0; offset >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], offset);
    return v[0];
}

}  // namespace basalt::kernels
