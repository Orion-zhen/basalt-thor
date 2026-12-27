// The two activation planes of moe_mxfp8.hpp and the power-of-two scale of each 32-value block.
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {

__host__ __device__ inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ uint8_t block_scale(float amax, float& inv) {
    uint8_t sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    return sb;
}

__device__ __forceinline__ unsigned pack_e4m3x4(float4 v, float inv) {
    const auto lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const auto hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    return (unsigned) lo | ((unsigned) hi << 16);
}

#if BASALT_CUDA_CC == 110
// One lane owns a complete block in two TMEM fragments. Write one aligned sector and its UE8M0 scale.
__device__ __forceinline__ void put_block32(const float v[2][16], uint8_t* codes, uint8_t* scale) {
    float m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float* p = v[i / 4] + (i % 4) * 4;
        m[i] = fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3])));
    }
#pragma unroll
    for (int d = 4; d; d >>= 1)
#pragma unroll
        for (int i = 0; i < d; ++i) m[i] = fmaxf(m[i], m[i + d]);
    float inv;
    *scale = block_scale(m[0], inv);
    unsigned q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float* p = v[i / 4] + (i % 4) * 4;
        q[i] = pack_e4m3x4(make_float4(p[0], p[1], p[2], p[3]), inv);
    }
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(codes), "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]),
                    "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]) : "memory");
}
#endif

// A warp writes one aligned block of 32 consecutive values to the activation planes.
__device__ __forceinline__ void put_block(float v, void* planes, size_t col, int rows, int width) {
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float scale;
    const uint8_t code = block_scale(amax, scale);
    auto* dst = static_cast<uint8_t*>(planes);
    dst[col] = (uint8_t) __nv_cvt_float_to_fp8(v * scale, __NV_SATFINITE, __NV_E4M3);
    if ((col & 31) == 0) dst[scale_off(rows, width) + col / 32] = code;
}

}  // namespace basalt::prefill::mxfp8
