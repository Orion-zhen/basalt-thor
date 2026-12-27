#pragma once

#include "basalt/kernels/gemm_tiles.cuh"
#include "basalt/kernels/packed.cuh"
#include "basalt/kernels/tcgen05_gemm.cuh"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill::dense_tc {
namespace tc = kernels::tc05;
namespace tm = kernels::fp8_tma;
constexpr int N = 256, Stages = 4, Workers = N * 2;
template <class In, int Cluster = 1> using Pipe = tc::GemmPipe<N, Stages, In, Cluster>;

// Expanded FP16 weights occupy one contiguous map. INT8 segments keep their own maps and row scales.
template <class In, class Y = uint16_t> struct Params {
    tm::TmaMap x, w[std::is_same_v<In, int8_t> ? i8::kMaxSegments : 1];
    struct Out { Y* y; int64_t ld; int first; const float* scale; } out[i8::kMaxSegments];
    const float* x_scale;
    int tokens, mt, nt, count, steps, group;
};

template <int Cluster>
__device__ __forceinline__ void sync_tiles() {
    if constexpr (Cluster == 2) asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
    else __syncthreads();
}

template <class In, int Cluster, class Y>
__global__ void __cluster_dims__(Cluster, 1, 1) gemm_kernel(const __grid_constant__ Params<In, Y> p) {
    constexpr bool I8 = std::is_same_v<In, int8_t>;
    extern __shared__ __align__(1024) unsigned char buf[];
    __shared__ Pipe<In, Cluster> pipe;
    __shared__ tc::AccumulatorPair<N> acc;
    const int t = threadIdx.x;
    acc.init(Workers);
    if (t == 0) {
        pipe.init();
        tm::cta_mbarrier_fence_init();
    }
    sync_tiles<Cluster>();
    const int tiles = p.mt * p.nt;
    unsigned it = 0, j = 0;
    for (int b = blockIdx.x / Cluster; b < tiles; b += gridDim.x / Cluster, ++j) {
        if (t == Workers + 32) {
            const unsigned dst = acc.acquire(j);
#pragma unroll (Stages)
            for (int k = 0; k < p.steps; ++k, ++it) pipe.mma(dst, buf, k, it);
            acc.publish(j);
        } else {
            const int2 tile = kernels::grouped_tile(b, p.nt, p.mt, p.group);
            const int row0 = (tile.y * Cluster + blockIdx.x % Cluster) * pipe.M, col0 = tile.x * N;
            int seg = 0;
            for (int i = 1; i < p.count; ++i) if (col0 >= p.out[i].first) seg = i;
            const auto& o = p.out[seg];
            const int local = col0 - o.first;
            if (t == Workers) {
#pragma unroll (Stages)
                for (int k = 0; k < p.steps; ++k, ++it)
                    pipe.load(buf, p.x, p.w[I8 ? seg : 0], row0, I8 ? local : col0, k, it);
            } else if (t < Workers) {
                const int row = t & 127, col = (t / 128) * 64;
                const int token = row0 + row;
                float sa, sw[2];
                if constexpr (I8) {
                    sa = token < p.tokens ? p.x_scale[token] : 0.0f;
                    for (int i = 0; i < 2; ++i) sw[i] = o.scale[local + col + 32 * i + (t & 31)];
                }
                float v[4][16];
                acc.read(j, row, col, v);
                if constexpr (I8) {
                    // All lanes participate in the row-scale broadcasts, including the final partial tile.
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            const float w = __shfl_sync(0xffffffffu, sw[i / 2], (i % 2) * 16 + l);
                            v[i][l] = __fmul_rn(__fmul_rn(float(__float_as_int(v[i][l])), sa), w);
                        }
                    }
                }
                if (token >= p.tokens) continue;
                if constexpr (std::is_same_v<Y, float>) {
                    if (local + col >= o.ld) continue;
                    float* dst = o.y + token * o.ld + local + col;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 16; j += 8) {
                            const float* a = v[i] + j;
                            asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                         :: "l"(dst + 16 * i + j), "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
                                            "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]) : "memory");
                        }
                    }
                } else {
                    uint16_t* dst = o.y + token * o.ld + local + col;
#pragma unroll
                    for (int i = 0; i < 4; ++i) kernels::store_bf16x16(dst + 16 * i, v[i]);
                }
            }
        }
    }
    sync_tiles<Cluster>();
    if (t < 32) tc::release<2 * N>(acc.tile);
}

template <int Cluster, class In, class Y>
void launch_grid(Params<In, Y>& p, int tokens, int rows, int k, cudaStream_t stream) {
    using P = Pipe<In, Cluster>;
    p.tokens = tokens;
    p.mt = tm::div_up(tokens, Cluster * P::M);
    p.nt = tm::div_up(rows, N);
    p.steps = k / (128 / sizeof(In));
    int dev, sms, l2;
    FP8_TMA_CUDA_CHECK(cudaGetDevice(&dev));
    FP8_TMA_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    FP8_TMA_CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    // Budget a quarter of L2 for INT8 weights. Activations, scales and wider BF16 stores share the cache.
    const int budget = std::is_same_v<In, int8_t> ? l2 / 4 : l2 / 2;
    p.group = kernels::tiles_per_group(p.nt, int64_t(N) * k * sizeof(In), budget);
    // With two token tiles per cluster, 12 weight tiles keep a little over one Thor wave in flight.
    if constexpr (Cluster == 2) p.group = std::min(p.group, 12);
    const int blocks = std::min(sms / Cluster, p.mt * p.nt) * Cluster;
    FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute((gemm_kernel<In, Cluster, Y>), cudaFuncAttributeMaxDynamicSharedMemorySize, P::Bytes));
    gemm_kernel<In, Cluster, Y><<<blocks, 64 + Workers, P::Bytes, stream>>>(p);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

template <class In, class Y>
void launch(Params<In, Y>& p, int tokens, int rows, int k, cudaStream_t stream) {
    // Short K chains cannot amortize the cluster barriers.
    if (k >= 2048 && tokens > Pipe<In>::M) return launch_grid<2>(p, tokens, rows, k, stream);
    launch_grid<1>(p, tokens, rows, k, stream);
}
}  // namespace basalt::prefill::dense_tc
