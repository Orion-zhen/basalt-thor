#pragma once

#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/tcgen05.cuh"

namespace basalt::kernels::tc05 {

// Two issuing lanes in separate warps advance the same stage counter across output tiles.
// A swizzled row holds four MMA steps: K64 for FP16/BF16, K128 for INT8/E4M3.
template <int N, int Stages, class In, int Cluster = 1>
struct GemmPipe {
    static constexpr int M = 128, StageBytes = (M + N) * 128, Bytes = Stages * StageBytes;
    uint64_t full[Stages], empty[Stages];

    __device__ void init() {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            fp8_tma::cta_mbarrier_init(full + s, 1);
            fp8_tma::cta_mbarrier_init(empty + s, Cluster);
        }
    }

    __device__ void load(unsigned char* buf, const fp8_tma::TmaMap& x, const fp8_tma::TmaMap& w,
                         int row, int col, int k, unsigned it, int x_byte = 0) {
        const int s = it % Stages;
        auto* a = buf + s * StageBytes;
        fp8_tma::cta_mbarrier_wait(empty + s, 1 ^ ((it / Stages) & 1));
        fp8_tma::cta_mbarrier_arrive_expect_tx(full + s, StageBytes);
        fp8_tma::tma_load_2d(a, x.get(), x_byte + k * 128, row, full + s);
        auto* b = a + M * 128;
        if constexpr (Cluster == 2) {
            // Both CTAs expect the full box. Only the first issues the shared weight transfer.
            if ((blockIdx.x & 1) == 0)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
                             "[%0], [%1, {%2, %3}], [%4], %5;"
                             :: "r"(addr(b)), "l"(w.get()), "r"(k * 128), "r"(col), "r"(addr(full + s)), "h"(uint16_t(3)) : "memory");
        } else {
            fp8_tma::tma_load_2d(b, w.get(), k * 128, col, full + s);
        }
    }

    __device__ void mma(unsigned dst, const unsigned char* buf, int k, unsigned it) {
        const int s = it % Stages;
        const uint64_t a = descriptor<128>(buf + s * StageBytes);
        const uint64_t b = descriptor<128>(buf + s * StageBytes + M * 128);
        fp8_tma::cta_mbarrier_wait(full + s, (it / Stages) & 1);
        after_sync();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (std::is_same_v<In, int8_t>) {
                mma_s8<N>(dst, a + 2 * i, b + 2 * i, k | i);
            } else if constexpr (std::is_same_v<In, uint8_t>) {
                constexpr unsigned id = (M / 16 << 24) | (N / 8 << 17) | (1 << 4);
                asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                             "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                             :: "r"(dst), "l"(a + 2 * i), "l"(b + 2 * i), "r"(id), "r"(k | i) : "memory");
            } else {
                constexpr bool bf = std::is_same_v<In, __nv_bfloat16>;
                constexpr unsigned id = (M / 16 << 24) | (N / 8 << 17) | (bf << 10) | (bf << 7) | (1 << 4);
                mma_f16(dst, a + 2 * i, b + 2 * i, id, k | i);
            }
        }
        if constexpr (Cluster == 2) {
            // Neither CTA can refill this stage until both MMAs have consumed it.
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                         :: "r"(addr(empty + s)), "h"(uint16_t(3)) : "memory");
        } else {
            commit(empty[s]);
        }
    }

    // One CTA per output tile. Each group of 128 threads drains 64 columns.
    __device__ void tile(unsigned char* buf, const fp8_tma::Fp8TmaDescriptors& maps, int row, int col,
                         int steps, float (&v)[4][16], int x_byte = 0) {
        __shared__ State acc;
        const int t = threadIdx.x;
        if (t < 32) allocate<N>(acc);
        if (t == 0) {
            init();
            fp8_tma::cta_mbarrier_fence_init();
        }
        __syncthreads();
        if (t == 0) {
#pragma unroll (Stages)
            for (int k = 0; k < steps; ++k) load(buf, maps.activation, maps.weight, row, col, k, k, x_byte);
        } else if (t == 32) {
#pragma unroll (Stages)
            for (int k = 0; k < steps; ++k) mma(acc.base, buf, k, k);
            commit(acc.done);
        }
        wait(acc, 0);
        read64(acc.base, t % M, t / M * 64, v);
        __syncthreads();
        if (t < 32) release<N>(acc);
    }
};

// The MMA warp alternates between two TMEM tiles. Each consumer releases its slot as soon as
// the values are in registers, before conversion or global stores.
template <int N>
struct AccumulatorPair {
    State tile;
    uint64_t ready[2], free_slot[2];

    __device__ void init(int consumers) {
        if (threadIdx.x < 32) allocate<2 * N>(tile);
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                fp8_tma::cta_mbarrier_init(ready + i, 1);
                fp8_tma::cta_mbarrier_init(free_slot + i, consumers);
            }
        }
    }

    __device__ unsigned acquire(unsigned i) {
        fp8_tma::cta_mbarrier_wait(free_slot + (i & 1), 1 ^ ((i / 2) & 1));
        return tile.base + (i & 1) * N;
    }

    __device__ void publish(unsigned i) { commit(ready[i & 1]); }

    __device__ void read(unsigned i, int row, int col, float (&v)[4][16]) {
        fp8_tma::cta_mbarrier_wait(ready + (i & 1), (i / 2) & 1);
        after_sync();
        read64(tile.base + (i & 1) * N, row, col, v);
        fp8_tma::cta_mbarrier_arrive(free_slot + (i & 1));
    }
};

}  // namespace basalt::kernels::tc05
