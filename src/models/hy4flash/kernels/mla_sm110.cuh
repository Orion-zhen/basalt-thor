#pragma once

#include "basalt/kernels/tcgen05_attention.cuh"

namespace basalt::models::hy4flash {
namespace {
namespace thor {
namespace tc = basalt::kernels::tc05;
namespace attn = tc::attention64;

// QK reads nine panels. Once it finishes, softmax replaces the RoPE panel with P.
// PV reads the first eight panels transposed.
struct Tile {
    alignas(1024) uint16_t q[64 * 576], kv[2][64 * 576];
    float alpha[2][64], norm[64];
    tc::State mma[2];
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
    const int n0 = spans.counts[token], first = spans.firsts[token];
    const auto dense = [&](int i) { return !spans.cells || (spans.fill && spans.fill[i] > 0); };
    const int* cells = dense(token) ? nullptr : spans.cells + size_t(token) * spans.cells_stride;
    // Adjacent dense queries can fill one 64-row tile. Keep each query's own last-tile mask.
    const int peer = token ^ 1;
    const bool joined = a.heads == 32 && peer < gridDim.y && !cells && dense(peer) &&
                        first == spans.firsts[peer] && (n0 + 63) / 64 == (spans.counts[peer] + 63) / 64;
    if (joined && (token & 1)) return;
    const int heads = joined ? 64 : min(64, a.heads - h0), base = token * a.heads + h0;
    const int n1 = joined ? spans.counts[peer] : n0, n = max(n0, n1);
    const bool issuer = t / 32 == 4;
    if (issuer) {
        // One allocation, two completion barriers. allocate's init fence covers both.
        if (t == 128) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(tc::addr(&s.mma[1].done)) : "memory");
        tc::allocate<512>(s.mma[0]);
    }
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
        const auto* src = q + size_t(base + (r < heads ? r : 0)) * 576 + d;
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
    const int row = (t / 32 % 4) * 16 + (t % 32) / 4, col = t % 4 * 2;
    const int count = row < 32 ? n0 : n1;
    const bool soft = t < 128 && row < heads;
    attn::Softmax sm;
    if (soft) {
        // Each head starts with one sink, counted by just one of its four lanes.
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            sm.mx[u] = sinks[h0 + (a.heads == 32 ? row % 32 : row) + u * 8];
            sm.sums[u][0] = col == 0 ? 1.f : 0.f;
        }
    }
    // Layout F uses 16 of each partition's 32 lanes. Give each KV slot all 512 columns in its half.
    constexpr unsigned half = 16u << 16;
    const unsigned lane = (t & 96) << 16;
    float y[2][32] = {};
    auto ready = [&] {
        asm volatile("cp.async.wait_group 0;\n fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    };
    auto leader = [] {
        int elected;
        asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.b32 %0, 1, 0, p; }" : "=r"(elected));
        return elected;
    };
    auto score = [&](int slot) {
        if (issuer && leader()) attn::qk<576>(s.mma[0].base + slot * half, s.q, s.kv[slot], s.mma[slot].done);
    };
    auto softmax_pv = [&](int slot, int start) {
        auto* prob = s.kv[slot] + 64 * 512;
        const unsigned dst = s.mma[0].base + slot * half;
        if (soft) {
            tc::wait(s.mma[slot], 0);
            float x[32];
            tc::load_16x256(dst + lane, x);
            tc::wait_load();
            if (start + 64 > count) {
#pragma unroll
                for (int i = 0; i < 32; ++i)
                    if (start + i / 4 * 8 + col + (i & 1) >= count) x[i] = -INFINITY;
            }
            sm.update(x, 1.4426950408889634f, row, col, s.alpha[slot], prob);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (issuer && leader()) attn::pv<512>(dst, prob, s.kv[slot], s.mma[slot].done);
    };
    auto merge = [&](int slot) {
        if (row >= heads) return;
        const unsigned frag = s.mma[0].base + slot * half + lane + t / 128 * 64;
#pragma unroll
        for (int k = 0; k < 2; ++k)
            attn::merge(frag + k * 256, y[k], s.alpha[slot][row], s.alpha[slot][row + 8]);
    };
    for (int j = 0; j < n; j += 128) {
        const bool pair = j + 64 < n;
        ready();
        if (pair) stage(j + 64);
        score(0);
        // Drain the previous PV1 under QK0, before ready() frees its TMEM half for QK1.
        if (j) merge(1);
        // Warp 4 issues QK1 alongside softmax0, then PV0 alongside softmax1.
        if (pair) {
            ready();
            score(1);
        }
        softmax_pv(0, j);
        if (pair) softmax_pv(1, j + 64);
        tc::wait(s.mma[0], 1);
        if (j + 128 < n) stage(j + 128);
        merge(0);
        if (pair) {
            tc::wait(s.mma[1], 1);
            if (j + 128 >= n) merge(1);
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
    if (issuer) tc::release<512>(s.mma[0]);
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
