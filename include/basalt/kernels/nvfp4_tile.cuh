#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {

// One decode CTA reads a whole stripe. Prefill takes its K128 panels in Tensor Core order.
struct alignas(16) Nvfp4Tile {
    static constexpr int Rows = 16, K = 1536;
    uint8_t codes[K / 128][Rows][64];
    uint8_t scales[Rows][K / 16];

    __device__ uint2 block(int row, int k16) const {
        const int col = (k16 % 8) * 8 ^ ((row / 2 % 4) * 16);
        return *reinterpret_cast<const uint2*>(&codes[k16 / 8][row][col]);
    }

    // Packing has already cleared the sign and mapped 0x7f to zero. Integer dots use doubled codes.
    __device__ float scale(int row, int k16) const {
        const __half2 d = __nv_cvt_fp8x2_to_halfraw2(scales[row][k16], __NV_E4M3);
        return __low2float(d) * 0.5f;
    }
};
static_assert(sizeof(Nvfp4Tile) == Nvfp4Tile::Rows * (Nvfp4Tile::K / 64) * 36);

}  // namespace basalt::kernels
