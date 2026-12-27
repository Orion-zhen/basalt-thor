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
    // A second grid dimension interleaves 32-row stripes of gate and up.
    const int stripe = blockIdx.y * gridDim.x * blockDim.x;
    const int t = stripe + blockIdx.x * blockDim.x + threadIdx.x;
    const uint2 q = codes[t];
    const __half2 d = __half2half2(__ushort_as_half(scales[t / 4]));
    dst[t + stripe] = make_uint4(kernels::dequant_i8x2(q.x, 0, d), kernels::dequant_i8x2(q.x, 1, d),
                                 kernels::dequant_i8x2(q.y, 0, d), kernels::dequant_i8x2(q.y, 1, d));
}

__global__ void pack_x(const float2* x, const float2* gate, __half2* dst, int pairs) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pairs) return;
    float2 a = x[t];
    if (gate) {
        const float2 g = gate[t];
        a.x *= 1.f / (1.f + expf(-g.x));
        a.y *= 1.f / (1.f + expf(-g.y));
    }
    dst[t] = __float22half2_rn(a);
}

__device__ void store_half16(uint16_t* dst, const float* v) {
    ulonglong4_32a p;
#pragma unroll
    for (int j = 0; j < 8; ++j) reinterpret_cast<__half2*>(&p)[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
    *reinterpret_cast<ulonglong4_32a*>(dst) = p;
}

template<bool SwiGLU> struct Projection {
    float* y;
    int n, first;
    uint16_t* packed;

    __device__ void store(int token, int col, float v[4][16]) const {
        if (col >= n) return;
        const int64_t off = int64_t(token) * n + col;
        if constexpr (SwiGLU) {
            if (packed) {
                // Each 64-column TMEM fragment holds 32 gate values followed by their up values.
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float g = v[i][j];
                        v[i + 2][j] *= g / (1.f + expf(-g));
                    }
                    store_half16(packed + off / 2 + 16 * i, v[i + 2]);
                }
                return;
            }
        } else if (packed && col % 256 < 192) {
            auto* dst = packed + off / 256 * 192 + col % 256;
#pragma unroll
            for (int i = 0; i < 4; ++i) store_half16(dst + 16 * i, v[i]);
            return;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 16; j += 8) {
                const float* a = v[i] + j;
                asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                             :: "l"(y + off + 16 * i + j), "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
                                "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]) : "memory");
            }
        }
    }
};

// One map spans all groups. The activation and output strides may include a suffix not used by the product.
template<bool Gated> struct Grouped {
    uint16_t* y;
    const float* gate;
    float scale;
    int groups, n, xs, ys;
    static constexpr int first = 0;

    __device__ int x_byte(int col) const { return (col / n) * xs * 2; }
    __device__ void store(int token, int col, const float v[4][16]) const {
        const int off = (token * groups + col / n) * ys + col % n;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ulonglong4_32a gates[2], p;
            if constexpr (Gated) {
                const auto* src = reinterpret_cast<const ulonglong4_32a*>(gate + off + 16 * i);
                gates[0] = src[0];
                gates[1] = src[1];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = v[i][2 * j], b = v[i][2 * j + 1];
                if constexpr (Gated) {
                    const float2 g = reinterpret_cast<const float2*>(gates)[j];
                    a *= 1.f / (1.f + expf(-g.x));
                    b *= 1.f / (1.f + expf(-g.y));
                } else {
                    a *= scale;
                    b *= scale;
                }
                reinterpret_cast<__half2*>(&p)[j] = __floats2half2_rn(a, b);
            }
            *reinterpret_cast<ulonglong4_32a*>(y + off + 16 * i) = p;
        }
    }
};

template <class Y>
void project(dense_tc::Params<__half, Y>& p, const uint16_t* x, const uint16_t* w, int tokens, int total, int k, cudaStream_t s) {
    p.x = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(x), tokens, k * 2, dense_tc::Pipe<__half>::M, 128);
    p.w[0] = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(w), total, k * 2, dense_tc::N, 128);
    dense_tc::launch(p, tokens, total, k, s);
}

template<bool SwiGLU>
void project_planes(const uint16_t* x16, int tokens, int k, std::initializer_list<Plane> out,
                    uint16_t* w16, bool expand, void* stream, uint16_t* h16) {
    const auto s = static_cast<cudaStream_t>(stream);
    dense_tc::Params<__half, Projection<SwiGLU>> p{};
    auto unpack_plane = [&](const Plane& o, int row, int stripe) {
        const auto* codes = static_cast<const uint2*>(o.codes);
        const auto* scales = o.scales ? o.scales : reinterpret_cast<const uint16_t*>(codes + o.n * k / 8);
        dim3 grid(stripe * k / (8 * 256), o.n / stripe);
        unpack_planes<<<grid, 256, 0, s>>>(codes, scales, reinterpret_cast<uint4*>(w16 + row * k));
    };
    int total = 0;
    for (auto it = out.begin(); it != out.end(); ++it) {
        if (SwiGLU && out.end() - it == 2) {
            if (expand) {
                unpack_plane(it[0], total, 32);
                unpack_plane(it[1], total + 32, 32);
            }
            p.out[p.count++] = {nullptr, 2 * it->n, total, h16};
            total += 2 * it->n;
            break;
        }
        if (expand) unpack_plane(*it, total, it->n);
        p.out[p.count++] = {it->y, it->n, total, it->prefix};
        total += it->n;
    }
    project(p, x16, w16, tokens, total, k, s);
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
    project_planes<false>(x16, tokens, k, out, w16, expand, stream, nullptr);
}

void pack(const float* x, uint16_t* x16, int elements, void* stream, const float* gate) {
    const int pairs = elements / 2;
    pack_x<<<tm::div_up(pairs, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float2*>(x), reinterpret_cast<const float2*>(gate), reinterpret_cast<__half2*>(x16), pairs);
}

void gemm_planes(const float* x, int tokens, int k, std::initializer_list<Plane> out, uint16_t* x16,
                 uint16_t* w16, bool expand, void* stream) {
    pack(x, x16, tokens * k, stream);
    gemm_packed(x16, tokens, k, out, w16, expand, stream);
}

void gemm_swiglu(const float* x, int tokens, int k, std::initializer_list<Plane> out, uint16_t* h16,
                 uint16_t* x16, uint16_t* w16, bool expand, void* stream) {
    pack(x, x16, tokens * k, stream);
    project_planes<true>(x16, tokens, k, out, w16, expand, stream, h16);
}

void gemm_grouped(const uint16_t* x, const void* blocks, int tokens, int groups, int k, int n, int xs, int ys,
                  uint16_t* y, uint16_t* w16, bool expand, float scale, const float* gate, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (expand) {
        const int vectors = groups * n * k / 8;
        unpack<<<vectors / 256, 256, 0, s>>>(static_cast<const uint16_t*>(blocks), reinterpret_cast<uint4*>(w16), vectors);
    }
    auto run = [&]<bool Gated>() {
        dense_tc::Params<__half, Grouped<Gated>> p{};
        p.count = 1;
        p.out[0] = {y, gate, scale, groups, n, xs, ys};
        p.x = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(x), tokens, groups * xs * 2, 128, 128);
        p.w[0] = tm::fp8_tma_map(reinterpret_cast<const uint8_t*>(w16), groups * n, k * 2, dense_tc::N, 128);
        p.group = n / dense_tc::N;
        dense_tc::launch_grid<1>(p, tokens, groups * n, k, s);
    };
    if (gate) run.template operator()<true>();
    else run.template operator()<false>();
}
}  // namespace basalt::prefill::w8a16
