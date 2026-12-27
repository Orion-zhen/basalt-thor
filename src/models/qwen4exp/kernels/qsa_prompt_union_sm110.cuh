// Thor Q8: 64 query heads x 64 keys, then 64 query heads x 256 output dimensions.
#pragma once

#include "basalt/kernels/packed.cuh"
#include "basalt/kernels/tcgen05_attention.cuh"

namespace basalt::kernels {
namespace {

template <bool Q8>
struct UnionSmem;

template <>
struct UnionSmem<true> {
    static constexpr int N = 64, NG = N / 16;
    union {
        struct {
            alignas(16) uint16_t dec[2 * N * 256];
            // K is decoded before the next copy. Packed V needs two slots while the current V decodes.
            alignas(16) uint8_t codes[3 * N * 256];
            alignas(16) uint16_t scales[3 * N * 4];
        } c;
        float out[64][256];
    };
    // Q stays in shared memory across all stages. Each operand starts on a 1024-byte swizzle boundary.
    alignas(1024) uint16_t queries[64 * 256], prob[64 * 64];
    float alpha[64], partial[64][8];
    tc05::State tile;
    float pair_m[UQ][2][UHEADS], pair_pmax[UQ][2];
    int rows[UCAP * 4];
    unsigned mask[UCAP];

    // Each octet reads 64 bytes from each of two rows. Swap bank halves on odd rows.
    static __device__ __forceinline__ int code_offset(int row, int d) {
        return row * 256 + (d ^ ((row & 1) * 64));
    }

    // Panels of 64 rows x 64 halves with a 128-byte swizzle for Q, K and transposed V.
    static __device__ __forceinline__ int offset(int row, int d) {
        return (row / 64 * 4 + d / 64) * 4096 + row % 64 * 64 + swz(row, d % 64);
    }
};

namespace union_tc {

namespace attn = tc05::attention64;

__device__ __forceinline__ void attend(UnionSmem<true>& s, const QsaAttnPools& p, const UnionTile& tile,
                                       int head, int n_kv_heads, int page_size, float (&acc)[8][4], float (&sum)[2]) {
    constexpr int N = UnionSmem<true>::N;
    const int end = tile.count * 4;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, gid = lane / 4, lid = lane % 4;
    __builtin_assume(t < 512);
    if (t < 32) tc05::allocate<512>(s.tile);

    // One page lookup per four-cell block for the model's four-cell pages. Include the last stage's padding.
    const int blocks = ((tile.count + 15) / 16) * 16;
    for (int i = t; i < blocks; i += 512) {
        const UnionBlock b = i < tile.count ? tile.blocks[i] : UnionBlock{-1, 0};
        s.mask[i] = b.membership;
        if (page_size == 4) {
            const int page = b.id >= 0 ? __ldg(p.page_table + b.id) : 0;
            const int base = (page * n_kv_heads + head) * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[i * 4 + r] = ((b.membership >> (8 * r)) & 0xffu) ? base + r : -1;
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row_val = -1;
                if ((b.membership >> (8 * r)) & 0xffu) {
                    const int cell = b.id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    row_val = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
                s.rows[i * 4 + r] = row_val;
            }
        }
    }
    __syncthreads();

    // Share the row lookups. Commit K first so its decode can start while V is still in flight.
    auto stage = [&](int start) {
        const int* rows = s.rows + start;
        const int src[2] = {rows[t / 16], rows[t / 16 + 32]};
        const int scale_row = t < N ? rows[t] : -1;
        auto copy = [&](int slot, const int8_t* codes, const uint16_t* sc) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = t / 16 + i * 32, d = (t % 16) * 16;
                const int r = src[i];
                cp_zfill<16>(s.c.codes + UnionSmem<true>::code_offset(slot + row, d),
                             codes + (size_t) max(0, r) * 256 + d, r >= 0);
            }
            if (t < N) {
                cp_zfill<8>(s.c.scales + (slot + t) * 4, sc + (size_t) max(0, scale_row) * 4, scale_row >= 0);
            }
            cp_commit();
        };
        copy(0, p.k_q, p.k_scale);
        copy(N + (start & N), p.v_q, p.v_scale);
    };
    if (end) {
        stage(0);
        cp_wait1();
        __syncthreads();
    }

    auto prepare = [&](bool key, int idx, int start) {
        auto decode = [&](int row, int d, uint2 packed, uint16_t bits) {
            bits = (bits & 0x7c00u) == 0x7c00u ? 0 : bits;
            const __half2 sc = __half2half2(__ushort_as_half(bits));
            *reinterpret_cast<uint4*>(s.c.dec + UnionSmem<true>::offset(row, d)) =
                make_uint4(dequant_i8x2(packed.x, 0, sc), dequant_i8x2(packed.x, 1, sc),
                           dequant_i8x2(packed.y, 0, sc), dequant_i8x2(packed.y, 1, sc));
        };
        // Read both 16-byte code vectors before writing dec. Each vector shares one scale.
        const int row = (key ? 0 : N) + idx / 4 % 32, d = idx / 128 * 64 + (idx % 4) * 16;
        uint4 packed[2];
        uint16_t bits[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int src = row + i * 32 + (key ? 0 : (start & N));
            const int off = UnionSmem<true>::code_offset(src, d);
            packed[i] = *reinterpret_cast<const uint4*>(s.c.codes + off);
            bits[i] = s.c.scales[src * 4 + d / 64];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 v = packed[i];
            decode(row + i * 32, d, make_uint2(v.x, v.y), bits[i]);
            decode(row + i * 32, d + 8, make_uint2(v.z, v.w), bits[i]);
        }
    };

    const int q = warp % 4 * 2, row = q * 8 + gid, col = lid * 2;
    const unsigned base = s.tile.base, score = base + ((t & 96) << 16), output = score + 64 + warp / 4 * 64;
    constexpr float scale = 1.4426950408889634f / 16.0f;
    attn::Softmax softmax;
    float y[32] = {};
    float a0, a1;
    for (int start = 0; start < end; start += N) {
        prepare(true, t, start);
        cp_wait0();
        // The PV wait also fences the decoded K stores for the next QK.
        if (start) tc05::wait(s.tile, 1);
        else asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (t == 128) attn::qk<256>(base, s.queries, s.c.dec, s.tile.done);
        if (start + N < end) stage(start + N);
        if (start) attn::merge(output, y, a0, a1);
        // Only softmax needs QK. The CTA barrier below orders K reuse after these warps finish.
        if (t < 128) {
            unsigned bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                bits[i] = s.mask[start / 4 + i * 2 + lid / 2] >> ((lid % 2) * 16 + q);
            tc05::wait(s.tile, 0);
            float x[32];
            tc05::load_16x256(score, x);
            tc05::wait_load();
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        if (!(bits[i] & (1u << (u + j * 8)))) x[i * 4 + u * 2 + j] = -INFINITY;
            softmax.update(x, scale, row, col, s.alpha, s.prob);
        } else if (t >= 256) {
            prepare(false, t, start);
            prepare(false, t - 256, start);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cp_wait1();
        __syncthreads();
        a0 = s.alpha[row];
        a1 = s.alpha[row + 8];
        if (t == 128) attn::pv<256>(base + 64, s.prob, s.c.dec + 64 * 256, s.tile.done);
    }
    if (end) {
        tc05::wait(s.tile, 1);
        attn::merge(output, y, a0, a1);
    }
    // Reuse the decoded slots to hand both results back to the warp-pair epilogue.
    if (t < 128) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            s.partial[row + 8 * u][col] = softmax.sums[u][0];
            s.partial[row + 8 * u][col + 1] = softmax.sums[u][1];
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int r = row + (i & 2) * 4, d = warp / 4 * 64 + 8 * (i / 4) + col + (i & 1);
        s.out[r][d ^ ((r & 7) * 4)] = y[i];
    }
    __syncthreads();
    if (t < 32) tc05::release<512>(s.tile);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = warp / 2 * 8 + lid * 2 + u;
        sum[u] = s.partial[r][gid];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = (warp % 2) * 128 + i * 8 + gid;
            acc[i / 2][(i % 2) * 2 + u] = s.out[r][d ^ ((r & 7) * 4)];
        }
    }
}

}  // namespace union_tc
}  // namespace
}  // namespace basalt::kernels
