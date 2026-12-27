#pragma once

#include "basalt/kernels/tcgen05_attention.cuh"

namespace basalt::models::hy4flash {
namespace {
namespace thor {
namespace tc = basalt::kernels::tc05;
namespace attn = tc::attention64;

// Q and the two KV slots use the same 64 x 64 panels. PV reads the first eight KV panels transposed.
struct Tile {
    alignas(1024) uint16_t q[64 * 576], kv[2][64 * 576], prob[64 * 64];
    float alpha[64], norm[64];
    tc::State mma;
};

__device__ __forceinline__ int offset(int row, int d) {
    return (d / 64) * 4096 + row * 64 + ((d % 64) ^ ((row & 7) * 8));
}

template<class T>
__global__ __launch_bounds__(512) void attend(const T* q, const uint16_t* cache, RowSpans spans,
                                               const float* sinks, MlaArgs a, int ring, T* out) {
    extern __shared__ __align__(1024) unsigned char storage[];
    auto& s = *reinterpret_cast<Tile*>(storage);
    const int t = threadIdx.x, token = blockIdx.y, h0 = blockIdx.x * 64;
    const int heads = min(64, a.heads - h0), n = spans.counts[token], first = spans.firsts[token];
    const int* cells = spans.cells && !(spans.fill && spans.fill[token] > 0) ? spans.cells + size_t(token) * spans.cells_stride : nullptr;
    const int base = token * a.heads + h0;
    if (t < 32) tc::allocate<512>(s.mma);
    auto stage = [&](int start) {
        const int r = t / 8, j = start + r, d = t % 8 * 8;
        const int cell = j >= n ? 0 : cells ? cells[j] : ring ? (first + j) % ring : first + j;
        auto* dst = s.kv[start / 64 % 2] + offset(r, d);
        const auto* src = cache + size_t(cell) * 576 + d;
#pragma unroll
        for (int i = 0; i < 9; ++i)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(tc::addr(dst + i * 4096)), "l"(src + i * 64), "r"(j < n ? 16 : 0) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (n) stage(0);
    if constexpr (std::is_same_v<T, uint16_t>) {
        const int r = t / 8, d = t % 8 * 8;
        const auto* src = q + size_t(base + r % heads) * 576 + d;
#pragma unroll
        for (int i = 0; i < 9; ++i)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(tc::addr(s.q + offset(r, d) + i * 4096)), "l"(src + i * 64), "r"(r < heads ? 16 : 0) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else for (int i = t; i < 64 * 576 / 4; i += 512) {
        const int r = i / 144, d = i % 144 * 4;
        const float4 v = r < heads ? reinterpret_cast<const float4*>(q + size_t(base) * 576)[i] : float4{};
        auto* dst = reinterpret_cast<__half2*>(s.q + offset(r, d));
        dst[0] = __floats2half2_rn(v.x * a.scale, v.y * a.scale);
        dst[1] = __floats2half2_rn(v.z * a.scale, v.w * a.scale);
    }
    // Four warps compute the softmax. Only the first two own live rows on 32-head layers.
    const int row = (t / 32 % 4) * 16 + (t % 32) / 4, col = t % 4 * 2;
    const bool soft = t < 128 && row < heads;
    attn::Softmax sm;
    if (soft) {
        // Each head starts with one sink, counted by just one of its four lanes.
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            sm.mx[u] = sinks[h0 + row + u * 8];
            sm.sums[u][0] = col == 0 ? 1.f : 0.f;
        }
    }
    float y[2][32] = {};
    for (int j = 0; j < n; j += 64) {
        const auto* kv = s.kv[j / 64 % 2];
        asm volatile("cp.async.wait_group 0;\n fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        const unsigned frag = s.mma.base + ((t & 96) << 16);
        if (t == 0) attn::qk<576>(s.mma.base, s.q, kv, s.mma.done);
        if (j + 64 < n) stage(j + 64);
        if (soft) {
            tc::wait(s.mma, 0);
            float x[32];
            tc::load_16x256(frag, x);
            tc::wait_load();
#pragma unroll
            for (int i = 0; i < 32; ++i)
                if (j + i / 4 * 8 + col + (i & 1) >= n) x[i] = -INFINITY;
            sm.update(x, 1.4426950408889634f, row, col, s.alpha, s.prob);
        }
        // The score tile is dead. PV can now use all 512 TMEM columns.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (t == 0) attn::pv<512>(s.mma.base, s.prob, kv, s.mma.done);
        tc::wait(s.mma, 1);
        if (row < heads) {
#pragma unroll
            for (int k = 0; k < 2; ++k)
                attn::merge(frag + k * 256 + t / 128 * 64, y[k], s.alpha[row], s.alpha[row + 8]);
        }
    }
    if (soft) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float sum = sm.sums[u][0] + sm.sums[u][1];
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (col == 0) s.norm[row + u * 8] = 1.f / sum;
        }
    }
    __syncthreads();
    if (t < 32) tc::release<512>(s.mma);
    if (row >= heads) return;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const int r = row + (i & 2) * 4, d = k * 256 + t / 128 * 64 + i / 4 * 8 + col;
            const float inv = s.norm[r];
            T* dst = out + size_t(base + r) * 512 + d;
            if constexpr (std::is_same_v<T, uint16_t>)
                *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(y[k][i] * inv, y[k][i + 1] * inv);
            else *reinterpret_cast<float2*>(dst) = make_float2(y[k][i] * inv, y[k][i + 1] * inv);
        }
    }
}

}  // namespace thor
}  // namespace
}  // namespace basalt::models::hy4flash
