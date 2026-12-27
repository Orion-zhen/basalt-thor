#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {

// Flip the sign bits, then insert each byte into the unit-spaced FP16 range [1024, 1280).
__device__ __forceinline__ unsigned dequant_i8x2(unsigned word, int pair, __half2 scale) {
    const unsigned bits = __byte_perm(word ^ 0x80808080u, 0x64646464u, pair ? 0x4342 : 0x4140);
    const __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(1152.f));
    const __half2 w = __hmul2(q, scale);
    return *reinterpret_cast<const unsigned*>(&w);
}

__device__ __forceinline__ unsigned pack_bf16x2(float x, float y) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* x) {
    return make_uint4(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]),
                      pack_bf16x2(x[4], x[5]), pack_bf16x2(x[6], x[7]));
}

// A dense row may start halfway through a sector. Aligned rows take a single 32-byte store.
__device__ __forceinline__ void store_bf16x16(uint16_t* dst, const float* v) {
    const uint4 x = pack_bf16x8(v), y = pack_bf16x8(v + 8);
    if (reinterpret_cast<uintptr_t>(dst) & 16) {
        reinterpret_cast<uint4*>(dst)[0] = x;
        reinterpret_cast<uint4*>(dst)[1] = y;
        return;
    }
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(dst), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w),
                    "r"(y.x), "r"(y.y), "r"(y.z), "r"(y.w) : "memory");
}

}  // namespace basalt::kernels
