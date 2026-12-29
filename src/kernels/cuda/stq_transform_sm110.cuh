#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// One warp per Hadamard block. Each lane owns four adjacent elements, so the
// first two butterflies are local and the remaining five use warp shuffles.
struct StqBlock {
    float v[4];

    __device__ void read(const float* p) {
        const float4 a = *reinterpret_cast<const float4*>(p);
        v[0] = a.x;
        v[1] = a.y;
        v[2] = a.z;
        v[3] = a.w;
    }

    __device__ void scale(const __half* p) {
        const auto h = *reinterpret_cast<const uint2*>(p);
        const auto* s = reinterpret_cast<const __half*>(&h);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= __half2float(s[i]);
    }

    __device__ void rotate() {
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int h = 1; h <= 2; h *= 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i & h) continue;
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
#pragma unroll
            for (float& x : v) {
                const float y = __shfl_xor_sync(0xffffffff, x, h);
                x = lane & h ? y - x : x + y;
            }
        }
        for (float& x : v) x *= 0.08838834764831845f;
    }

    __device__ void swiglu(const float* gu, size_t stride, const __half* sv, int delta,
                           float gate_scale, float up_scale, float limit) {
        StqBlock up;
        read(gu);
        up.read(gu + stride);
        rotate();
        up.rotate();
        for (int j = 0; j < 4; ++j) {
            v[j] *= gate_scale;
            up.v[j] *= up_scale;
        }
        scale(sv);
        up.scale(sv + delta);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = v[j], u = up.v[j];
            if (limit > 0) {
                g = fminf(g, limit);
                u = fmaxf(fminf(u, limit), -limit);
            }
            v[j] = g / (1.f + expf(-g)) * u;
        }
    }

    __device__ float max_abs() const {
        return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    }
};

}  // namespace
}  // namespace basalt::kernels
