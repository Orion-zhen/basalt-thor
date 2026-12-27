#pragma once

// Each warpgroup scores 64 queries against two 32-key tiles. Keep PV in registers
// so each tile rescales the FP32 accumulator before its first K16 product.
namespace thor {
namespace tc = bk::tc05;

struct Pipe {
    static constexpr int Groups = 3, Stages = 2, Consumers = Groups * 4;
    static constexpr int Threads = (Consumers + 2) * 32;

    struct alignas(1024) Stage {
        __half k[64 * HD], v[2][32 * HD];
        uint64_t full, scored[Groups], free;
    };
    alignas(1024) __half q[Groups][64 * HD];
    Stage stages[Stages];
    tc::State scores;

    __device__ void init(const PromptArgs& a, int active, const int (&row)[2], const int (&head)[2]) {
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        if (warp == 0) tc::allocate<512>(scores);
        if (tid == 0) {
            for (auto& s : stages) {
                bar_init(&s.full, 1);
                for (auto& b : s.scored) bar_init(&b, 1);
                bar_init(&s.free, active);
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        if (warp >= Consumers) return;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r = (warp % 4) * 16 + lane / 4 + e * 8;
            const float* src = a.q + ((size_t) row[e] * a.sh.n_head + head[e]) * HD;
#pragma unroll
            for (int d = (lane % 4) * 8; d < HD; d += 32) {
                const float4 lo = *reinterpret_cast<const float4*>(src + d);
                const float4 hi = *reinterpret_cast<const float4*>(src + d + 4);
                *reinterpret_cast<uint4*>(q[warp / 4] + sw<64>(r, d)) =
                    make_uint4(h2(lo.x, lo.y), h2(lo.z, lo.w), h2(hi.x, hi.y), h2(hi.z, hi.w));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    template <class Cell>
    __device__ void produce(const PromptArgs& a, int h, int active, int t0, int t1, Cell cell) {
        if (threadIdx.x & 31) return;
        for (int i = 0; t0 + 2 * i <= t1; ++i) {
            const int slot = i % Stages, phase = (i / Stages) & 1;
            Stage& s = stages[slot];
            if (threadIdx.x == Consumers * 32) {
                bar_wait(&s.free, phase ^ 1);
                bar_expect(&s.full, sizeof(s.k) + sizeof(s.v));
                // A ring can wrap between the two halves of a QK tile.
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int tile = t0 + i * 2 + j;
                    const int c = tile <= t1 ? cell(tile) : -32;   // TMA zero-fills an unpaired half
#pragma unroll
                    for (int d = 0; d < HD; d += 64) {
                        tma3(s.k + d * 64 + j * 32 * 64, &a.kmap, d, h, c, &s.full);
                        tma3(s.v[j] + d * 32, &a.vmap, d, h, c, &s.full);
                    }
                }
            } else {
                bar_wait(&s.full, phase);
#pragma unroll
                for (int g = 0; g < Groups; ++g)
                    if (g * 4 < active)
                        tc::attention64::qk<HD>(scores.base + (slot * Groups + g) * 64, q[g], s.k, s.scored[g]);
            }
        }
    }

    template <class SoftPV>
    __device__ void consume(int t0, int t1, SoftPV soft_pv) {
        const int tid = threadIdx.x, group = tid / 128;
        const unsigned base = scores.base + ((tid & 96) << 16) + group * 64;
        for (int i = 0; t0 + 2 * i <= t1; ++i) {
            const int slot = i % Stages, phase = (i / Stages) & 1;
            Stage& s = stages[slot];
            bar_wait(&s.scored[group], phase);
            tc::after_sync();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int tile = t0 + i * 2 + j;
                if (tile > t1) break;
                int bits[16];
                tc::load_16x256(base + slot * Groups * 64 + j * 32, bits);
                tc::wait_load();
                float x[4][4];
#pragma unroll
                for (int k = 0; k < 16; ++k) x[k / 4][k % 4] = __int_as_float(bits[k]);
                if (j == 0) bar_wait(&s.full, phase);
                soft_pv(tile, x, s.v[j], nullptr);
            }
            // Release both the KV stage and its TMEM columns after the last V read.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!(tid & 31)) bar_arrive(&s.free);
        }
        __syncthreads();
        if (tid < 32) tc::release<512>(scores);
    }
};
}  // namespace thor
