#pragma once

#include "basalt/prefill/q8_gemm.hpp"

#include <initializer_list>

namespace basalt::prefill::w8a16 {

/// Thor: FP16 X[tokens][k] times up to five Q8_0 matrices. Expand the weights once into scratch
/// (k * sum(N) FP16 elements), accumulate in FP32 in K order and store separate BF16 outputs.
/// k is a multiple of 64, each N a multiple of 256. X, scratch and each output row are 16-byte aligned.
void gemm_segmented(const uint16_t* x, int tokens, int k, const q8::Projection* out, int count,
                    uint16_t* scratch, void* stream);

struct Plane {
    const void* codes;
    const uint16_t* scales;   // [n][k/32], immediately after the codes when null
    int n;
    float* y;
    uint16_t* prefix = nullptr;  // If set, pack columns [0,192) of each 256 into FP16. Leave [192,256) in y.
};

// FP32 X and 32-byte aligned, packed FP32 outputs.
// K is a multiple of 64, each N a multiple of 256 except the last, which may be a multiple of 64.
// Expand into w16[k * sum(N)] on the first step only. Each step refills x16[tokens * k].
void gemm_planes(const float* x, int tokens, int k, std::initializer_list<Plane> out, uint16_t* x16,
                 uint16_t* w16, bool expand, void* stream);

// The last two planes are equal-width gate and up weights. Store SwiGLU directly in h16[tokens][n]
// instead of writing their FP32 outputs. Any preceding projection still writes FP32.
void gemm_swiglu(const float* x, int tokens, int k, std::initializer_list<Plane> out, uint16_t* h16,
                 uint16_t* x16, uint16_t* w16, bool expand, void* stream);

// FP16 [tokens, groups, x_stride] times Q8_0 [groups, n, k] into FP16 [tokens, groups, y_stride].
// k is a multiple of 64, n a multiple of 256. The optional FP32 sigmoid gate has the same layout as y.
// Each row of y and gate starts on a 32-byte boundary.
void gemm_grouped(const uint16_t* x, const void* blocks, int tokens, int groups, int k, int n, int x_stride, int y_stride,
                  uint16_t* y, uint16_t* w16, bool expand, float scale, const float* gate, void* stream);
void pack(const float* x, uint16_t* x16, int elements, void* stream, const float* gate = nullptr);
void gemm_packed(const uint16_t* x16, int tokens, int k, std::initializer_list<Plane> out,
                 uint16_t* w16, bool expand, void* stream);

}  // namespace basalt::prefill::w8a16
