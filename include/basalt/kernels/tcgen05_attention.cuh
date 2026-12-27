#pragma once

#include "basalt/kernels/tcgen05.cuh"
#include <cuda_fp16.h>

namespace basalt::kernels::tc05::attention64 {

// One 64-query by 64-key block. Q, K and V are K-major panels of 64 x 64 halves with a 128-byte swizzle.
template <int D>
__device__ __forceinline__ void qk(unsigned dst, const void* q, const void* k, uint64_t& done) {
    const uint64_t a = descriptor<128>(q), b = descriptor<128>(k);
    constexpr unsigned id = (4 << 24) | (8 << 17) | (1 << 4);
    after_sync();
#pragma unroll
    for (int i = 0; i < D / 16; ++i) {
        const int off = (i / 4) * 512 + (i % 4) * 2;
        mma_f16(dst, a + off, b + off, id, i);
    }
    commit(done);
}

// Four lanes share each row. The caller masks scores before the update and reduces the eight
// partial sums per row after the last block. Only the probabilities used by PV round to FP16.
struct Softmax {
    float mx[2] = {-INFINITY, -INFINITY}, sums[2][2] = {};

    static __device__ __forceinline__ float exp2(float x) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }

    __device__ __forceinline__ void update(const float (&x)[32], float scale_log2, int row, int col,
                                           float* alpha, uint16_t* prob) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float m = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                m = fmaxf(m, x[i * 4 + u * 2]);
                m = fmaxf(m, x[i * 4 + u * 2 + 1]);
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float prev = mx[u];
            mx[u] = fmaxf(prev, m);
            const float smx = mx[u] == -INFINITY ? 0.f : mx[u] * scale_log2;
            const float a = m == -INFINITY ? 1.f : exp2(__fmaf_rn(prev, scale_log2, -smx));
            const int h = row + u * 8;
            if (col == 0) alpha[h] = a;
            float part[2] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float lo = exp2(__fmaf_rn(x[i * 4 + u * 2], scale_log2, -smx));
                const float hi = exp2(__fmaf_rn(x[i * 4 + u * 2 + 1], scale_log2, -smx));
                const int offset = h * 64 + ((i * 8 + col) ^ ((h & 7) << 3));
                *reinterpret_cast<__half2*>(prob + offset) = __floats2half2_rn(lo, hi);
                part[0] += lo;
                part[1] += hi;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) sums[u][j] = __fmaf_rn(sums[u][j], a, part[j]);
        }
    }
};

// Read V transposed. Start each PV from zero so the previous block can be merged during the next QK.
template <int D>
__device__ __forceinline__ void pv(unsigned dst, const void* prob, const void* v, uint64_t& done) {
    const uint64_t a = descriptor<128>(prob), b = descriptor<128>(v) + (511ull << 16);
    constexpr int cols = D > 256 ? 256 : D;
    static_assert(D % cols == 0);
    constexpr unsigned id = (4 << 24) | (cols / 8 << 17) | (1 << 16) | (1 << 4);
    after_sync();
#pragma unroll
    for (int j = 0; j < D; j += cols) {
#pragma unroll
        for (int k = 0; k < 4; ++k) mma_f16(dst + j, a + k * 2, b + j * 8 + k * 128, id, k);
    }
    commit(done);
}

__device__ __forceinline__ void merge(unsigned src, float (&y)[32], float a0, float a1) {
    float z[32];
    load_16x256(src, z);
    wait_load();
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i] = __fmaf_rn(y[i], (i & 2) ? a1 : a0, z[i]);
}

}  // namespace basalt::kernels::tc05::attention64
