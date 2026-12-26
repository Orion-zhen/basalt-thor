// src/models/mistral5/kernels/bench_mma_peak.cu - throughput probe of the block-scaled W4A8 MMA.
#include "bench_mma_peak.hpp"
#if BASALT_CUDA_CC == 110
#include "basalt/kernels/tcgen05.cuh"
#endif

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::mma_peak_detail {
namespace {

#if BASALT_CUDA_CC == 110
namespace tc05 = basalt::kernels::tc05;
constexpr int kThreads = 128;
constexpr int kMmaPerIter = 4;   // one CTA issues four K32 steps per mx<true>
constexpr double kFlopPerMma = 2.0 * 128.0 * 128.0 * 32.0;
constexpr unsigned long long kIters = 128;   // same FLOPs per block as the warp MMA probe

__global__ void __launch_bounds__(kThreads) mma_peak_kernel(float* __restrict__ out, unsigned long long iters) {
    __shared__ __align__(1024) uint4 a[128 * 8], b[128 * 8];
    __shared__ __align__(16) unsigned sa[128], sb[128];
    __shared__ tc05::State state;
    const int tid = threadIdx.x;
    if (tid < 32) tc05::allocate(state);
    // E4M3 and E2M1 ones. Each 16-element E2M1 group occupies the low 64 bits of a 128-bit vector.
    for (int i = tid; i < 128 * 8; i += kThreads) {
        a[i] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
        b[i] = make_uint4(0x22222222u, 0x22222222u, 0, 0);
    }
    sa[tid] = 0x807f807fu;   // 1, 2, 1, 2
    sb[tid] = 0x80807f7fu;   // 1, 1, 2, 2
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (unsigned long long it = 0; it < iters; ++it) tc05::mx<true>(state.base, a, b, sa, sb, it != 0);
        tc05::commit(state.done);
    }
    tc05::wait(state, 0);
    float v[16];
    tc05::load16(state.base + ((tid & 96) << 16), v);
    tc05::wait_load();
    out[(size_t) blockIdx.x * kThreads + tid] = v[0];
    __syncthreads();
    if (tid < 32) tc05::release(state);
}
#else
constexpr int kChains = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMmaPerIter = kWarps * kChains;
constexpr double kFlopPerMma = 2.0 * 16.0 * 8.0 * 32.0;
constexpr unsigned long long kIters = 1024;

__device__ __forceinline__ void mma_w4a8(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1, unsigned sfa, unsigned sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb),
                   "h"(kBid), "h"(kTid));
}

__global__ void __launch_bounds__(kThreads) mma_peak_kernel(float* __restrict__ out, unsigned long long iters) {
    float c[kChains][4] = {};
    const unsigned a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    const unsigned b0 = 0x08080808u, b1 = 0x08080808u;
    const unsigned sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
    for (unsigned long long it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < kChains; ++k) mma_w4a8(c[k], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kChains; ++k) sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
    out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
#endif

}  // namespace

void run_mma_peak_bench() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) throw std::runtime_error("cudaGetDevice failed");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) throw std::runtime_error("cudaGetDeviceProperties failed");
    const int max_blocks = prop.multiProcessorCount * 8;
    float* d_out = nullptr;
    if (cudaMalloc(&d_out, (size_t) max_blocks * kThreads * sizeof(float)) != cudaSuccess)
        throw std::runtime_error("cudaMalloc failed");
    const int reps = 64;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
        throw std::runtime_error("cudaEventCreate failed");
    for (int per_sm : {1, 2, 4, 8}) {
        const int blocks = prop.multiProcessorCount * per_sm;
        for (int i = 0; i < 3; ++i) mma_peak_kernel<<<blocks, kThreads>>>(d_out, kIters);
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("mma peak warmup failed");
#if BASALT_CUDA_CC == 110
        float sample;
        if (cudaMemcpy(&sample, d_out, sizeof(sample), cudaMemcpyDeviceToHost) != cudaSuccess ||
            sample != 32.f * (1 + 2 + 2 + 4) * kIters)
            throw std::runtime_error("mma peak tcgen05 W4A8 result mismatch");
#endif
        if (cudaEventRecord(e0) != cudaSuccess) throw std::runtime_error("cudaEventRecord failed");
        for (int i = 0; i < reps; ++i) mma_peak_kernel<<<blocks, kThreads>>>(d_out, kIters);
        if (cudaEventRecord(e1) != cudaSuccess) throw std::runtime_error("cudaEventRecord failed");
        if (cudaEventSynchronize(e1) != cudaSuccess) throw std::runtime_error("mma peak synchronize failed");
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) throw std::runtime_error("cudaEventElapsedTime failed");
        const double mma_ops = (double) blocks * kMmaPerIter * kIters * reps;
        const double tflops = mma_ops * kFlopPerMma / ((double) ms * 1e-3) / 1e12;
#if BASALT_CUDA_CC == 110
        std::printf("MMA PEAK tcgen05 mxf8f6f4 e4m3xe2m1 m128n128k32 blocks/SM=%d: %.1f TFLOPS  "
                    "(%.2f ms, %d SMs, %d blocks, %.2f M-mma)\n",
                    per_sm, tflops, (double) ms, prop.multiProcessorCount, blocks, mma_ops / 1e6);
#else
        std::printf("MMA PEAK mxf8f6f4 e4m3xe2m1 m16n8k32 blocks/SM=%d: %.1f TFLOPS  (%.2f ms, %d SMs, %d blocks x "
                    "%d warps, %d chains, %.2f G-mma)\n",
                    per_sm, tflops, (double) ms, prop.multiProcessorCount, blocks, kWarps, kChains, mma_ops / 1e9);
#endif
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_out);
}

}  // namespace basalt::models::mistral5::mma_peak_detail
