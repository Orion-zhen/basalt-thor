// STQ PAIR1 expert products on Thor. Rotate activations instead of expanding both
// axes of every weight matrix. The decoded FP16 tiles live only in shared memory.
#include "basalt/kernels/stq_expert_prompt.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/tcgen05.cuh"
#include "exl3_band_pair.cuh"
#include "exl3_common.cuh"
#include "stq_transform_sm110.cuh"

#include <algorithm>

namespace basalt::kernels {
namespace {

struct Group {
    const uint32_t* w;
    const __half* vec;
    int first, end, tile;
    int gu, down, gu_window, down_window;
};

struct Batch {
    Group group[kStqPromptGroups];
    int count, rows, hidden, ff;
    __half* act;
    float* scale;
    float* gu;

    template<bool Tiles>
    __device__ const Group& find(int i) const {
        int lo = 0, hi = count;
        while (lo + 1 < hi) {
            const int m = (lo + hi) / 2;
            if ((Tiles ? group[m].tile : group[m].first) <= i) lo = m;
            else hi = m;
        }
        return group[lo];
    }
};

// One block normalizes a complete row so the ordered FP32 product needs no
// intermediate rescaling. Keep the rotated values in registers across the reduction.
template<bool Mid, int Strips>
__global__ void rotate_in(const __grid_constant__ Batch a, const int32_t* tokens, const float* x, float limit) {
    const int t = threadIdx.x, lane = t % 32, row = blockIdx.x, m = blockIdx.y;
    const Group& g = a.find<false>(row);
    const int k = Mid ? a.ff : a.hidden;
    const __half* vec = g.vec + (Mid ? 2 : m) * (a.hidden + a.ff);
    __shared__ unsigned maxima[32];
    StqBlock block[Strips];
    float vmax = 0;
#pragma unroll
    for (int b = 0; b < Strips; ++b) {
        const int i = 4 * (t + b * blockDim.x);
        if (i >= k) continue;
        auto& v = block[b];
        if constexpr (Mid) {
            v.swiglu(a.gu + row * k + i, a.rows * k, g.vec + a.hidden + i, a.hidden + k,
                     a.scale[row], a.scale[a.rows + row], limit);
        } else {
            v.read(x + (size_t) tokens[row] * k + i);
        }
        v.scale(vec + i);
        v.rotate();
        vmax = fmaxf(vmax, v.max_abs());
    }
    const unsigned mx = __reduce_max_sync(0xffffffff, __float_as_uint(vmax));
    if (!lane) maxima[t / 32] = mx;
    __syncthreads();
    const unsigned bits = __reduce_max_sync(0xffffffff, lane < blockDim.x / 32 ? maxima[lane] : 0u);
    const int shift = min(126, 140 - int(bits >> 23));
    const float scale = __uint_as_float((127 + shift) << 23);
    if (t == 0) a.scale[m * a.rows + row + (Mid ? 2 * a.rows : 0)] = __uint_as_float((127 - shift) << 23);
    // K64 panels. Each run starts in swizzle phase zero, so a partial tile needs no padding.
#pragma unroll
    for (int b = 0; b < Strips; ++b) {
        const int i = 4 * (t + b * blockDim.x);
        if (i >= k) continue;
        const auto& v = block[b].v;
        const __half2 lo = __floats2half2_rn(v[0] * scale, v[1] * scale);
        const __half2 hi = __floats2half2_rn(v[2] * scale, v[3] * scale);
        const int to = (i / 64 * a.rows + row) * 64 + ((i % 64) ^ ((row - g.first) % 8 * 8));
        *reinterpret_cast<uint2*>(a.act + m * a.rows * k + to) =
            make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    }
}

__global__ void rotate_out(const __grid_constant__ Batch a, float* out) {
    const int row = blockIdx.y, i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= a.hidden) return;
    const Group& g = a.find<false>(row);
    float* p = out + row * a.hidden + i;
    StqBlock b;
    b.read(p);
    b.rotate();
    for (float& x : b.v) x *= a.scale[2 * a.rows + row];
    b.scale(g.vec + 2 * (a.hidden + a.ff) + a.ff + i);
    *reinterpret_cast<float4*>(p) = make_float4(b.v[0], b.v[1], b.v[2], b.v[3]);
}

namespace tc = tc05;
namespace ft = fp8_tma;
constexpr int kStages = 3;
constexpr int kWorkers = 512;
template<int kTile>
struct Stage {
    __half w[128][64], x[kTile][64];
};

// The four 8x8 quadrants of a trellis tile are already in stmatrix register order.
template<int kTile>
__device__ __forceinline__ void store_tile(Stage<kTile>& stage, int band, int kt, int lane, const uint32_t (&w)[4]) {
    const int row = 16 * band + lane % 16;
    const int col = 16 * kt + (lane / 16) * 8;
    const unsigned addr = tc::addr(&stage.w[row][col ^ (row % 8 * 8)]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(addr), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
}

template<bool Full, int kTile>
__global__ void __launch_bounds__(kWorkers + 64) stq_product(const __grid_constant__ Batch a, float* out) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const Group& g = a.find<true>(blockIdx.y);
    const int first = g.first + (blockIdx.y - g.tile) * kTile;
    const int rows = min(kTile, g.end - first);
    const int col = 128 * blockIdx.x, m = blockIdx.z;
    const bool down = gridDim.z == 1;
    const int k = down ? a.ff : a.hidden, width = down ? a.hidden : a.ff;
    const int n = down ? g.down : g.gu, window = down ? g.down_window : g.gu_window;
    const int steps = k / 64;
    const uint32_t* w = g.w + (down ? 2 : m) * (a.hidden * a.ff / 512 * g.gu);
    const __half* x = a.act + m * a.rows * k + first * 64;
    extern __shared__ __align__(1024) unsigned char sm[];
    auto* stage = reinterpret_cast<Stage<kTile>*>(sm);
    __shared__ tc::State acc;
    __shared__ uint64_t ready[kStages], free_slot[kStages];
    if (t < 32) tc::allocate<kTile>(acc);
    if (!t) {
        for (int s = 0; s < kStages; ++s) {
            ft::cta_mbarrier_init(ready + s, kWorkers + 1);
            ft::cta_mbarrier_init(free_slot + s, 1);
        }
        ft::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (t == kWorkers) {
        for (int i = 0; i < steps; ++i) {
            const int s = i % kStages, bytes = rows * 128;
            ft::cta_mbarrier_wait(free_slot + s, 1 ^ (i / kStages % 2));
            ft::cta_mbarrier_arrive_expect_tx(ready + s, bytes);
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(tc::addr(stage[s].x)), "l"(x + i * a.rows * 64), "r"(bytes), "r"(tc::addr(ready + s)) : "memory");
        }
    } else if (t == kWorkers + 32) {
        constexpr unsigned id = (8u << 24) | ((kTile / 8) << 17) | (1u << 4);
        for (int i = 0; i < steps; ++i) {
            const int s = i % kStages;
            ft::cta_mbarrier_wait(ready + s, i / kStages % 2);
            tc::after_sync();
            const auto wa = tc::descriptor<128>(stage[s].w), xb = tc::descriptor<128>(stage[s].x);
#pragma unroll
            for (int j = 0; j < 4; ++j) tc::mma_f16(acc.base, wa + j * 2, xb + j * 2, id, i | j);
            tc::commit(free_slot[s]);
        }
        tc::commit(acc.done);
    } else if (t < kWorkers) {
        const int band = warp / 2, kt = (warp & 1) * 2;
        const int stride = Full ? 64 : n;
        const uint32_t* tiles = w + ((col / 32 + band / 2) * (k / 16) + kt) * stride + (band % 2) * (stride / 2);
        const FastPairLaneWin<64, 18> fast(lane);
        const PairLaneWin<2, 16> dyn(lane, n);
        const PairRow pr = Full ? pair_row(64) : pair_row_dyn(n);
        // Fetch two K64 panels ahead. At four bits a warp can hold both in four registers per lane.
        uint32_t panel[2][2];
        auto fetch = [&](int step, int slot) {
#pragma unroll
            for (int j = 0; j < 2; ++j) panel[slot][j] = __ldg(tiles + (4 * step + j) * 64 + lane);
        };
        if constexpr (Full) {
            fetch(0, 0);
            fetch(1, 1);
        }
#pragma unroll 3
        for (int i = 0; i < steps; ++i) {
            uint32_t f[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto* p = tiles + (4 * i + j) * stride;
                if constexpr (Full) {
                    const uint32_t word = panel[0][j];
                    const uint32_t words[2] = {word, __shfl_sync(0xffffffff, word, fast.idx[1])};
                    fast.frag(words, f[j]);
                    panel[0][j] = panel[1][j];
                } else {
                    uint32_t words[4];
                    dyn.load(p, words);
                    const unsigned mask = (1u << window) - 1;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned v = __funnelshift_r(words[2 * h], words[2 * h + 1], dyn.sh[h]);
                        f[j][h] = pair_bits_rot3((v >> dyn.d[h]) & mask, pr.mult, pr.mask0, pair_mask1_rot3(pr));
                        f[j][h + 2] = pair_bits_rot3(v & mask, pr.mult, pr.mask0, pair_mask1_rot3(pr));
                    }
                }
            }
            if constexpr (Full) {
                if (i + 2 < steps) fetch(i + 2, 1);
            }
            const int s = i % kStages;
            ft::cta_mbarrier_wait(free_slot + s, 1 ^ (i / kStages % 2));
            store_tile(stage[s], band, kt, lane, f[0]);
            store_tile(stage[s], band, kt + 1, lane, f[1]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            ft::cta_mbarrier_arrive(ready + s);
        }
    }
    if (t < kWorkers) {
        tc::wait(acc, 0);
        const int r = t % 128, c = (t / 128) * (kTile / 4);
        float* y = out + (m * a.rows + first) * width + col + r;
#pragma unroll
        for (int j = 0; j < kTile / 4; j += 16) {
            float v[16];
            tc::load16(acc.base + ((r & 96) << 16) + c + j, v);
            tc::wait_load();
#pragma unroll
            for (int u = 0; u < 16; ++u) if (c + j + u < rows) y[(c + j + u) * width] = v[u];
        }
    }
    __syncthreads();
    if (t < 32) tc::release<kTile>(acc);
}

}  // namespace

bool stq_expert_prompt(int hidden, int ff, const StqPromptGroup* groups, int count, const int32_t* tokens,
                       const float* x, void* scratch, size_t bytes, float* out, void* stream, float limit) {
    if (hidden <= 0 || ff <= 0 || hidden % kHad || ff % kHad || hidden > 8192 || ff > 8192) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int act = std::max(2 * hidden, ff);
    const int cap = std::min<size_t>(1536, bytes / (act * sizeof(__half) + (2 * ff + 3) * sizeof(float)));
    if (!scratch || !cap || count <= 0 || !groups || !tokens || !x || !out) return false;
    for (int i = 0; i < count; ++i) {
        const auto& g = groups[i];
        if (!g.blob || g.rows <= 0 || !cpu::stq_pair_supported(g.gu_type) || !cpu::stq_pair_supported(g.d_type)) return false;
    }
    Batch a;
    a.hidden = hidden;
    a.ff = ff;
    a.act = static_cast<__half*>(scratch);
    a.gu = reinterpret_cast<float*>(a.act + cap * act);
    a.scale = a.gu + cap * 2 * ff;
    int taken = 0;
    while (count) {
        a.count = a.rows = 0;
        int tiles = 0, wide_tiles = 0;
        bool full = true;
        while (count && a.count < kStqPromptGroups && a.rows < cap) {
            const auto& b = *groups;
            const int rows = std::min(cap - a.rows, b.rows - taken);
            const int gu = cpu::stq_pair_n(b.gu_type), dn = cpu::stq_pair_n(b.d_type);
            const int gw = cpu::stq_pair_window(b.gu_type), dw = cpu::stq_pair_window(b.d_type);
            full &= gu == 64 && dn == 64 && gw == 18 && dw == 18;
            const auto* w = static_cast<const uint32_t*>(b.blob);
            const auto* vec = reinterpret_cast<const __half*>(w + hidden * ff / 512 * (2 * gu + dn));
            a.group[a.count++] = {w, vec, a.rows, a.rows + rows, tiles, gu, dn, gw, dw};
            a.rows += rows;
            tiles += (rows + 127) / 128;
            wide_tiles += (rows + 255) / 256;
            taken += rows;
            if (taken == b.rows) {
                taken = 0;
                ++groups;
                --count;
            }
        }
        // Decode the weights once per 256 rows only when most pairs of 128-row tiles are occupied.
        const bool wide = full && 5 * wide_tiles <= 3 * tiles;
        if (wide) {
            tiles = 0;
            for (int i = 0; i < a.count; ++i) {
                auto& g = a.group[i];
                g.tile = tiles;
                tiles += (g.end - g.first + 255) / 256;
            }
        }
        auto kernel = wide ? stq_product<true, 256> : full ? stq_product<true, 128> : stq_product<false, 128>;
        const int smem = (wide ? sizeof(Stage<256>) : sizeof(Stage<128>)) * kStages;
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        auto rotate = [&]<bool Mid>(int k) {
            const dim3 grid(a.rows, Mid ? 1 : 2);
            if (k <= 4096) rotate_in<Mid, 1><<<grid, k / 4, 0, s>>>(a, tokens, x, limit);
            else rotate_in<Mid, 2><<<grid, 1024, 0, s>>>(a, tokens, x, limit);
        };
        rotate.template operator()<false>(hidden);
        kernel<<<dim3(ff / 128, tiles, 2), kWorkers + 64, smem, s>>>(a, a.gu);
        rotate.template operator()<true>(ff);
        kernel<<<dim3(hidden / 128, tiles), kWorkers + 64, smem, s>>>(a, out);
        rotate_out<<<dim3((hidden + 1023) / 1024, a.rows), 256, 0, s>>>(a, out);
        out += a.rows * hidden;
        tokens += a.rows;
    }
    check("stq_expert_prompt");
    return true;
}

}  // namespace basalt::kernels
