// Thor consumers of q8_gemm.cu's persistent TMA ring.
#pragma once

namespace tc = basalt::kernels::tc05;

// Each K64 stage yields two independent s32 tiles. Two pairs occupy all 512 TMEM columns.
// The last consumer releases stage n to both the MMA warp (n+2) and the TMA producer (n+4).
struct Q8Pipe {
    tc::State tile;
    uint64_t ready[2];

    __device__ void init() {
        if (threadIdx.x < 32) tc::allocate<512>(tile);
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) mb_init(reinterpret_cast<unsigned long long*>(ready + i), 1);
        }
    }

    __device__ void issue(unsigned char* raw, unsigned long long* full, unsigned n) {
        const int st = n % PST, pair = n & 1;
        mb_wait(full + st, (n / PST) & 1);
        // Before overwriting this pair, wait for the consumers of n-2, not the entire TMA ring.
        unsigned long long* empty = full + PST;
        const unsigned prev = n + PST - 2;
        mb_wait(empty + prev % PST, 1 ^ ((prev / PST) & 1));
        tc::after_sync();
        const uint64_t a = tc::descriptor<64>(raw + st * P_STAGE);
        const uint64_t b = tc::descriptor<64>(raw + st * P_STAGE + P_ACT);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const unsigned dst = tile.base + pair * 256 + kb * 128;
            tc::mma_s8(dst, a + kb * 2, b + kb * 2);
        }
        tc::commit(ready[pair]);
    }

    __device__ void scale(unsigned char* raw, unsigned long long* empty, unsigned n, unsigned base, int row, int col,
                          float (&acc)[8][4]) {
        const int st = n % PST, pair = n & 1;
        const float* sa = reinterpret_cast<float*>(raw + st * P_STAGE + P_ACT + P_WGT);
        const float* sb = sa + 2 * PBT;
        mb_wait(reinterpret_cast<unsigned long long*>(ready + pair), (n / 2) & 1);
        tc::after_sync();
        // A 16x64 warp tile in store_tile's native layout. Each lane reuses a weight scale
        // across two tokens, with a separate dot and FP32 update for each K32 block.
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const unsigned src = base + pair * 256 + kb * 128;
            const float x0 = sa[kb * PBT + row], x1 = sa[kb * PBT + row + 8];
#pragma unroll
            for (int h = 0; h < 64; h += 32) {
                int v[16];
                tc::load_16x256(src + h, v);
                tc::wait_load();
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 w = *reinterpret_cast<const float2*>(sb + kb * PBR + col + h + i * 8);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float f = (j & 2 ? x1 : x0) * (j & 1 ? w.y : w.x);
                        float& y = acc[h / 8 + i][j];
                        y = __fmaf_rn(__int2float_rn(v[i * 4 + j]), f, y);
                    }
                }
            }
        }
        mb_arrive(empty + st);
    }
};
