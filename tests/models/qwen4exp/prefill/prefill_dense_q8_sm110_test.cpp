// Thor's grouped Q8_0 projections, including the final partial tile and a short prefix.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "models/qwen4exp/prefill/layout.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T> T* device(const std::vector<T>& src) {
    T* dst;
    check(cudaMalloc((void**) &dst, src.size() * sizeof(T)));
    check(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}
}  // namespace

// One signed weight per output row exposes both segment offsets and any rounding of X to int8.
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    using namespace basalt::kernels;
    namespace q4 = basalt::models::qwen4exp;
    namespace pf = basalt::prefill;
    q4::active_shape_index_ref() = q4::kA3bShape;
    pf::detail::g_dims = pf::detail::Dims(q4::kA3b);
    constexpr int K = 2048, T = 257, width[] = {8192, 512, 512};
    std::vector<uint16_t> x(T * K);
    for (int i = 0; i < T * K; ++i) x[i] = f16_from_f32(((i * 17 % 257) - 128) / 128.f);
    auto* dx = device(x);
    pf::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, pf::detail::GEMM_SCRATCH, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    basalt::core::WeightTable table;
    basalt::core::LayerView layer(table, 3);
    basalt::core::WeightRef w[3];
    pf::detail::DenseOut out[3];
    auto col = [](int s, int r) { return (r * 67 + 31 * s) % K; };
    auto code = [](int s, int r) { return (r + s * 11) % 256 - 128; };
    for (int s = 0; s < 3; ++s) {
        std::vector<uint8_t> blocks(width[s] * K / 32 * 34);
        for (int r = 0; r < width[s]; ++r) {
            int k = col(s, r);
            auto* p = blocks.data() + ((r * K + k) / 32) * 34;
            p[1] = 0x20;   // FP16 1/128
            p[2 + k % 32] = (uint8_t) code(s, r);
        }
        w[s].ne0 = K;
        w[s].ne1 = width[s];
        w[s].native_type = 8;
        w[s].native_data = device(blocks);
        out[s] = {"qkv", &w[s], device(std::vector<uint16_t>(T * width[s]))};
    }
    int bad = 0;
    for (int rows : {17, T}) {
        if (!pf::detail::dense_proj(gm, true, layer, dx, rows, {out[0], out[1], out[2]}, err, pf::i8::Epilogue::StoreBF16)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        for (int s = 0; s < 3; ++s) {
            std::vector<uint16_t> y(rows * width[s]);
            check(cudaMemcpy(y.data(), out[s].Y, y.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < rows; ++t)
                for (int r = 0; r < width[s]; ++r) {
                    const float v = f32_from_f16(x[t * K + col(s, r)]) * (code(s, r) / 128.f);
                    bad += y[t * width[s] + r] != bf16_from_f32(0.f + v);   // FP32 accumulator starts at +0
                }
        }
    }
    for (int s = 0; s < 3; ++s) {
        check(cudaFree((void*) w[s].native_data));
        check(cudaFree(out[s].Y));
    }
    check(cudaFree(dx));
    std::printf("A3B FP16 x Q8_0 grouped projections: %d differences\n", bad);
    return bad != 0;
}
