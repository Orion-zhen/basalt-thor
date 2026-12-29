// Thor: at four bits per weight a lane owns exactly one word of a PAIR1 tile.
#pragma once

#include "exl3_band_pair.cuh"

namespace basalt::kernels {
namespace {

// Load two bands directly into registers and reuse the same activation fragment.
// At N64 only a shuffle is needed to close each tile's bit ring. Keep the K128
// scales and the four warps' reduction order identical to the grouped kernel.
template<int Blocks>
__global__ void __launch_bounds__(128, 4) stq_rows_4bit(const __grid_constant__ PairV8Args a) {
    pdl_launch_dependents();
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.z, band = blockIdx.x * 2;
    const int g = a.grp_idx[a.buckets[0].idx_off + blockIdx.y];
    const int first = a.grp_start[g], end = a.grp_start[g + 1];
    const size_t off = a.grp_mat_off ? a.grp_mat_off[g] : m * a.buckets[0].up_off;
    const int nb = a.n_in / kHad;
    const auto* tiles = reinterpret_cast<const uint32_t*>(a.grp_ptr[g] + off) + band_words<0, 64>(band, nb * 8);
    const FastPairLaneWin<64, 18> lw(lane);
    const int t = lane & 3, r = lane >> 2;
    const int stripe = Blocks ? Blocks : nb / 4;
    __shared__ float part[4][4][32];
    for (int e = first; e < end; e += 4) {
        const int nc = min(4, end - e);
        const size_t i = m * a.cap + e;
        const auto* in = (r < 4 ? a.x.hi : a.x.lo) + (i + min(r & 3, nc - 1)) * a.n_in;
        const auto* inv = a.x.inv + i * nb;
        float run[2][4]{};
#pragma unroll
        for (int bb = 0; bb < stripe; ++bb) {
            const int b = warp * stripe + bb;
            uint32_t words[8][2][lw.NW];
            uint2 h[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
#pragma unroll
                for (int d = 0; d < 2; ++d) lw.load(tiles + (8 * b + k) * 64 + d * 32, words[k][d]);
                h[k] = __ldg(reinterpret_cast<const uint2*>(in) + 32 * b + k * 4 + t);
            }
            const float s0 = inv[min(2 * (t & 1), nc - 1) * nb + b];
            const float s1 = inv[min(2 * (t & 1) + 1, nc - 1) * nb + b];
            float dot[2][4]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    uint32_t w[4];
                    lw.frag(words[k][d], w);
                    mma16816(dot[d], w, h[k].x, h[k].y);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int d = 0; d < 2; ++d) run[d][j] = fmaf(dot[d][j], j & 1 ? s1 : s0, run[d][j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                const float val = run[d][j] + __shfl_xor_sync(0xffffffff, run[d][j], 2);
                if (t < 2) part[warp][2 * t + (j & 1)][r + (j >> 1) * 8 + d * 16] = val;
            }
        }
        __syncthreads();
        if (warp < nc) {
            float sum = part[0][warp][lane];
#pragma unroll
            for (int w = 1; w < 4; ++w) sum += part[w][warp][lane];
            a.out[(i + warp) * a.n_out + band * 16 + lane] = sum;
        }
        if (e + 4 < end) __syncthreads();
    }
}

}  // namespace
}  // namespace basalt::kernels
