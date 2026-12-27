// A3B's BF16 HC down product: keep the entire ordered K chain in TMEM.
#include "basalt/kernels/tcgen05_gemm.cuh"

namespace basalt::prefill {
namespace {
namespace tc = kernels::tc05;
namespace tma = kernels::fp8_tma;
constexpr int N = 64, K = 8192, stages = 4;
using Pipe = tc::GemmPipe<N, stages, __nv_bfloat16>;
constexpr int M = Pipe::M;

__global__ void hc_down_kernel(const __grid_constant__ tma::Fp8TmaDescriptors maps, float* y, int tokens, int64_t ld) {
    extern __shared__ __align__(1024) unsigned char tiles[];
    __shared__ Pipe pipe;
    const int t = threadIdx.x, row = blockIdx.y * M, col = blockIdx.x * N;
    float v[N / 16][16];
    pipe.tile(tiles, maps, row, col, K / 64, v);
    if (row + t < tokens) {
        float* dst = y + (row + t) * ld + col;
#pragma unroll
        for (int i = 0; i < N / 16; ++i)
#pragma unroll
            for (int j = 0; j < 16; j += 4)
                *reinterpret_cast<float4*>(dst + i * 16 + j) = make_float4(v[i][j], v[i][j + 1], v[i][j + 2], v[i][j + 3]);
    }
}
}  // namespace

void hc_down_sm110(const uint16_t* x, const uint16_t* w, float* y, int tokens, int64_t ld, cudaStream_t stream) {
    // TMA transports the raw bytes, with a 128-byte swizzle on both operands.
    const tma::Fp8TmaDescriptors maps{tma::fp8_tma_map((const uint8_t*) x, tokens, K * 2, M, 128),
                                     tma::fp8_tma_map((const uint8_t*) w, 256, K * 2, N, 128)};
    const int smem = tma::prepare_shared<Pipe::Bytes, hc_down_kernel>();
    hc_down_kernel<<<dim3(256 / N, (tokens + M - 1) / M), M, smem, stream>>>(maps, y, tokens, ld);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}
}  // namespace basalt::prefill
