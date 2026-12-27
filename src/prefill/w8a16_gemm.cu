#include "basalt/prefill/w8a16_gemm.hpp"
#include "dense_tcgen05.cuh"

namespace basalt::prefill::w8a16 {
namespace {
namespace tm = kernels::fp8_tma;

// Four lanes share a 34-byte Q8_0 block. The codes are only halfword-aligned.
__global__ void unpack(const uint16_t* blocks, uint4* dst, int vectors) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= vectors) return;
    const uint16_t* p = blocks + (t / 4) * 17;
    const __half2 scale = __half2half2(__ushort_as_half(*p));
    p += 1 + 4 * (t & 3);
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = kernels::dequant_i8x2(p[i], 0, scale);
    dst[t] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ void unpack_planes(const uint2* codes, const uint16_t* scales, uint4* dst) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint2 q = codes[t];
    const __half2 d = __half2half2(__ushort_as_half(scales[t / 4]));
    dst[t] = make_uint4(kernels::dequant_i8x2(q.x, 0, d), kernels::dequant_i8x2(q.x, 1, d),
                        kernels::dequant_i8x2(q.y, 0, d), kernels::dequant_i8x2(q.y, 1, d));
}

template<bool SwiGLU>
__global__ void pack_x(const float2* x, const float2* gate, __half2* dst, int pairs) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pairs) return;
    float2 a = x[t];
    if (gate) {
        const float2 g = gate[t];
        a.x *= (SwiGLU ? g.x : 1.f) / (1.f + expf(-g.x));
        a.y *= (SwiGLU ? g.y : 1.f) / (1.f + expf(-g.y));
    }
    dst[t] = __float22half2_rn(a);
}

// One map spans all groups. The activation and output strides may include a suffix not used by the product.
template<bool Gated>
__global__ void grouped_kernel(const __grid_constant__ tm::Fp8TmaDescriptors maps, int tokens, int steps,
                               int xs, int ys, float scale, const float* gate, uint16_t* y) {
    __shared__ kernels::tc05::GemmPipe<256, 3, __half> pipe;
    extern __shared__ __align__(1024) unsigned char buf[];
    const int group = blockIdx.z, row = blockIdx.x * 128;
    const int tile = group * gridDim.y + blockIdx.y;
    float v[4][16];
    pipe.tile(buf, maps, row, tile * 256, steps, v, group * xs * 2);
    const int token = row + (threadIdx.x & 127);
    if (token >= tokens) return;
    const int off = (token * gridDim.z + group) * ys + blockIdx.y * 256 + (threadIdx.x >> 7) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 p[2];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = v[i][2 * j], b = v[i][2 * j + 1];
            if constexpr (Gated) {
                const float2 g = *reinterpret_cast<const float2*>(gate + off + 16 * i + 2 * j);
                a *= 1.f / (1.f + expf(-g.x));
                b *= 1.f / (1.f + expf(-g.y));
            } else {
                a *= scale;
                b *= scale;
            }
            reinterpret_cast<__half2*>(p)[j] = __floats2half2_rn(a, b);
        }
        *reinterpret_cast<uint4*>(y + off + 16 * i) = p[0];
        *reinterpret_cast<uint4*>(y + off + 16 * i + 8) = p[1];
    }
}

template <class Y>
void project(dense_tc::Params<__half, Y>& p, const uint16_t* x, const uint16_t* w, int tokens, int total, int k, cudaStream_t s) {
    p.x = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(x), tokens, k * 2, dense_tc::Pipe<__half>::M, 128);
    p.w[0] = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(w), total, k * 2, dense_tc::N, 128);
    dense_tc::launch(p, tokens, total, k, s);
}

}  // namespace

void gemm_segmented(const uint16_t* x, int tokens, int k, const q8::Projection* out, int count,
                    uint16_t* scratch, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    dense_tc::Params<__half> p{};
    p.count = count;
    // One TMA map spans all expanded weights. Each tile writes to exactly one segment.
    int total = 0;
    for (int i = 0; i < count; ++i) {
        const auto& o = out[i];
        const int vectors = (int) (o.N * k / 8);
        auto* w = reinterpret_cast<uint4*>(scratch + int64_t(total) * k);
        unpack<<<tm::div_up(vectors, 256), 256, 0, s>>>(static_cast<const uint16_t*>(o.W_blocks), w, vectors);
        p.out[i] = {static_cast<uint16_t*>(o.Y), o.ldy > 0 ? o.ldy : o.N, total, nullptr};
        total += (int) o.N;
    }
    project(p, x, scratch, tokens, total, k, s);
}

void gemm_packed(const uint16_t* x16, int tokens, int k, std::initializer_list<Plane> out,
                 uint16_t* w16, bool expand, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    dense_tc::Params<__half, float> p{};
    int total = 0;
    for (const auto& o : out) {
        if (expand) {
            const auto* codes = static_cast<const uint2*>(o.codes);
            const int vectors = o.n * k / 8;
            const auto* scales = o.scales ? o.scales : reinterpret_cast<const uint16_t*>(codes + vectors);
            unpack_planes<<<vectors / 256, 256, 0, s>>>(codes, scales, reinterpret_cast<uint4*>(w16 + total * k));
        }
        p.out[p.count++] = {o.y, o.n, total, nullptr};
        total += o.n;
    }
    project(p, x16, w16, tokens, total, k, s);
}

void pack(const float* x, uint16_t* x16, int elements, void* stream, const float* gate, bool swiglu) {
    const int pairs = elements / 2;
    auto kernel = swiglu ? pack_x<true> : pack_x<false>;
    kernel<<<tm::div_up(pairs, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float2*>(x), reinterpret_cast<const float2*>(gate), reinterpret_cast<__half2*>(x16), pairs);
}

void gemm_planes(const float* x, int tokens, int k, std::initializer_list<Plane> out, uint16_t* x16,
                 uint16_t* w16, bool expand, void* stream, const float* gate) {
    pack(x, x16, tokens * k, stream, gate);
    gemm_packed(x16, tokens, k, out, w16, expand, stream);
}

void gemm_grouped(const uint16_t* x, const void* blocks, int tokens, int groups, int k, int n, int xs, int ys,
                  uint16_t* y, uint16_t* w16, bool expand, float scale, const float* gate, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (expand) {
        const int vectors = groups * n * k / 8;
        unpack<<<vectors / 256, 256, 0, s>>>(static_cast<const uint16_t*>(blocks), reinterpret_cast<uint4*>(w16), vectors);
    }
    const tm::Fp8TmaDescriptors maps{tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(x), tokens, groups * xs * 2, 128, 128),
                                     tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(w16), groups * n, k * 2, 256, 128)};
    auto kernel = gate ? grouped_kernel<true> : grouped_kernel<false>;
    constexpr int bytes = kernels::tc05::GemmPipe<256, 3, __half>::Bytes;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    kernel<<<dim3(tm::div_up(tokens, 128), n / 256, groups), 512, bytes, s>>>(maps, tokens, k / 64, xs, ys, scale, gate, y);
}
}  // namespace basalt::prefill::w8a16
