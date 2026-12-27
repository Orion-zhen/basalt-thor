// src/prefill/moe_fp4_tcgen05.cuh - NVFP4 expert products with TMEM accumulators, included by moe_fp4.cu.
#pragma once

#include "basalt/kernels/packed.cuh"
#include "basalt/kernels/nvfp4_tile.cuh"
#include "basalt/kernels/ptx_async.cuh"
#include "basalt/kernels/tcgen05.cuh"

#include <type_traits>

namespace basalt::prefill::fp4 {
namespace {
namespace thor {
namespace tc = basalt::kernels::tc05;

static_assert(kThreads == 256 && kRowsPerBlock == 128 && kBlockTiles * kTileTokens == 128);
static_assert(kKTile == 128 && tma::kStep == 2 * kKTile);

// Two successive K64 instructions share one 64-byte swizzled row. The tiled planes
// already use this swizzle, but their two scale words per row must be separated.
struct Operand {
    uint8_t code[128 * 64];
    unsigned scale[2][128];
};
static_assert(sizeof(Operand) % 1024 == 0);

// TMA pairs two K128 stages per box. The other pair holds the next box's activations.
constexpr int kAhead = 2;
constexpr int kDepth = kAhead + 2;
template <int Terms> struct Stage {
    Operand a[Terms], b;
};

template <bool Gate, int Terms>
__device__ __forceinline__ void activations(Stage<Terms>& st, int kt, const uint8_t* const* codes,
                                             const uint8_t* scales, int rr, bool full) {
    const int t = threadIdx.x, r = t >> 1, h = t & 1;
#pragma unroll
    for (int u = 0; u < Terms; ++u) {
        const int ka = Terms * kt + u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = Gate ? (t / 32 * 16 + t / 4 % 8 + i * 8) : r;
            const int lb = Gate ? (t % 4) * 16 : h * 32 + i * 16;
            const int off = Gate ? ka * 64 + lb : ka * kAStage + swz(rr, lb);
            if (full || lb < 32) cp_async16(st.a[u].code + row * 64 + swz(row, lb), codes[i] + off);
        }
        if (!full && h) continue;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                     :: "r"(smem_addr(&st.a[u].scale[h][tc::scale_index(r)])),
                        "l"(scales + ka * (Gate ? 8 : kAStage)) : "memory");
    }
}

// A TMA box covers two K128 stages. The next box can land while the CTA unpacks
// the current one. Non-TMA products read the same 36-byte blocks directly.
struct NoMaps {};
using Stripe = kernels::Nvfp4Tile;
struct Stream1536 { static constexpr int K = Stripe::K; };
struct Tiled1536 : Stream1536 {};
constexpr int kBoxBytes = kRowsPerBlock * tma::kStepBytes;

template <bool Gate>
__device__ __forceinline__ void fetch(uint8_t* dst, const CUtensorMap* map, uint64_t* ready, int box, int rb, int half) {
    using S = tma::Shape<Gate>;
    tma::mbar_expect_tx(ready, kBoxBytes);
#pragma unroll
    for (int b = 0; b < S::branches; ++b)
        tma::tma_load_2d(dst + b * S::features * tma::kStepBytes, map, box * tma::kStepBytes,
                         (b ? half : 0) + rb * S::features, ready);
}

__device__ __forceinline__ unsigned scale_word(unsigned x) {
    const unsigned v = x & 0x7f7f7f7fu;
    return v & ~__vcmpeq4(v, 0x7f7f7f7fu);
}

// Each CTA owns the same rows before and after conversion. Leave the FP32 tail untouched.
__global__ void tile_in_place(const __grid_constant__ GemmArgs a) {
    extern __shared__ __align__(16) uint4 raw[];
    auto* stripe = reinterpret_cast<Stripe*>(const_cast<uint8_t*>(a.blob[blockIdx.y])) + blockIdx.x;
    for (int i = threadIdx.x; i < sizeof(Stripe) / sizeof(uint4); i += kThreads)
        raw[i] = reinterpret_cast<const uint4*>(stripe)[i];
    __syncthreads();
    const auto* src = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
    for (int i = threadIdx.x; i < Stripe::Rows * 24; i += kThreads) {
        const int row = i / 24, k = i % 24;
        *reinterpret_cast<unsigned*>(stripe->scales[row] + k * 4) = scale_word(src[i * 9]);
    }
    for (int i = threadIdx.x; i < Stripe::Rows * 24 * 8; i += kThreads) {
        const int row = i / 192, k = i / 16 % 12;
        *reinterpret_cast<unsigned*>(stripe->codes[k][row] + swz(row, i % 16 * 4)) = src[i + i / 8 + 1];
    }
}

template <bool Gate, bool Tma, bool Async = false>
__device__ __forceinline__ void weights(Operand& b, const uint8_t* src, int rb, int half, int cols, int kt, bool full) {
    // The K256 TMA box strides by 36 words. Whole rows use eight lanes instead.
    constexpr int lanes = Tma ? 4 : 8;
    const int tid = threadIdx.x, q = tid % lanes;
    const size_t stride = Tma ? tma::kStepBytes : (size_t) (cols / 64) * 36;
    const int off = (Tma ? kt & 1 : kt) * kBRowBytes;
#pragma unroll
    for (int i = 0; i < kRowsPerBlock; i += kThreads / lanes) {
        const int r = tid / lanes + i;
        const auto* p = src + (Tma ? r : b_row<Gate>(rb, r, half)) * stride + off;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!Tma && h && !full) break;
#pragma unroll
            for (int x = 0; x < 8; x += lanes) {
                const int lb = (q + x) * 4;
                auto* dst = reinterpret_cast<unsigned*>(b.code + r * 64 + swz(r, h * 32 + lb));
                const auto* word = reinterpret_cast<const unsigned*>(p + h * 36 + 4 + lb);
                if constexpr (Async) kernels::ptx::cp_async_ca_4(dst, word);
                else *dst = *word;
            }
        }
    }
    const int r = tid >> 1, h = tid & 1;
    if (Tma || full || !h) {
        const auto* p = src + (Tma ? r : b_row<Gate>(rb, r, half)) * stride + off + h * 36;
        auto& scale = b.scale[h][tc::scale_index(r)];
        if constexpr (Async) kernels::ptx::cp_async_ca_4(&scale, p);
        else scale = scale_word(*reinterpret_cast<const unsigned*>(p));
    }
}

template <int Count, int Terms>
__device__ __forceinline__ void issue(tc::State& state, Stage<Terms>* stage, int kt, bool full) {
    tc::after_sync();
#pragma unroll
    for (int j = 0; j < Count; ++j) {
        auto& st = stage[(kt + j) % kDepth];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s && !full) break;
            tc::nvfp4(state.base, st.a[0].code + s * 32, st.b.code + s * 32,
                      st.a[0].scale[s], st.b.scale[s], kt || j || s);
            if constexpr (Terms == 2)
                tc::nvfp4<true>(state.base, st.a[1].code + s * 32, st.b.code + s * 32,
                                st.a[1].scale[s], st.b.scale[s], true);
        }
    }
    tc::commit(state.done);
}

// Read matched gate and up slices in the same lane. Resident tiles reuse the TMEM allocation.
template <bool Gate, bool Release = true, class Args>
__device__ __forceinline__ void store16(tc::State& state, const Args& a, const uint8_t* blob,
                                        const float* gs, int rb, int64_t row0, int rows) {
    constexpr int width = Gate ? 32 : 64;
    const int row = threadIdx.x & 127, col = (threadIdx.x >> 7) * width;
    float v[4][16];
    tc::read64<Gate ? 32 : 0>(state.base, row, col, v);
    __syncthreads();
    if (Release && threadIdx.x < 32) tc::release(state);
    if (row >= rows) return;
    constexpr bool Flat = std::is_same_v<Args, GemmArgs>;
    int64_t dst_row = row0 + row;
    uint16_t* dst;
    float inv_cg = 0.f, inv_cu = 0.f;
    if constexpr (Flat) {
        dst = a.dst_f16;
        if constexpr (Gate) {
            if (a.cg > 0.f) inv_cg = 1.f / a.cg;
            if (a.cu > 0.f) inv_cu = 1.f / a.cu;
        } else if (a.dst_ids) dst_row = a.dst_ids[dst_row];
    } else dst = a.dst_bf16;
    dst += dst_row * a.ld_dst + rb * (2 * width) + col;
    const float scale = gs[row];
    float4 tail{};
    if constexpr (Gate) tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
    for (int i = 0; i < width / 16; ++i) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[i][j] = __fmul_rn(v[i][j], scale);
            if constexpr (Gate && Flat)
                v[i][j] = flat_gate(a, v[i][j], v[i + 2][j] * scale, tail, inv_cg, inv_cu);
            else if constexpr (Gate) v[i][j] = swiglu_tail(v[i][j], __fmul_rn(v[i + 2][j], scale), tail);
        }
        if constexpr (Flat) {
            uint32_t p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(p[j]) : "f"(v[i][2 * j + 1]), "f"(v[i][2 * j]));
            asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                         :: "l"(dst + 16 * i), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]),
                            "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]) : "memory");
        } else kernels::store_bf16x16(dst + 16 * i, v[i]);
    }
}

template <bool Gate, bool Flat, class Args>
__device__ __forceinline__ void store(const Args& a, const uint8_t* blob, const float* out, const float* gs,
                                      int rb, int64_t row0, int rows) {
    constexpr int width = Gate ? 64 : 128;
    float4 tail{};
    float inv_cg = 0.0f, inv_cu = 0.0f;
    if constexpr (Gate) tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
    if constexpr (Gate && Flat) {
        if (a.cg > 0.0f) inv_cg = 1.0f / a.cg;
        if (a.cu > 0.0f) inv_cu = 1.0f / a.cu;
    }
#pragma unroll 4
    for (int i = threadIdx.x; i < rows * (width / 2); i += kThreads) {
        const int r = i / (width / 2), c = i % (width / 2) * 2;
        const int64_t row = row0 + r;
        const float g = gs[r];
        float2 v = *reinterpret_cast<const float2*>(out + tc::index(r, c));
        v.x = __fmul_rn(v.x, g);
        v.y = __fmul_rn(v.y, g);
        if constexpr (Gate) {
            const float2 u = *reinterpret_cast<const float2*>(out + tc::index(r, c + 64));
            if constexpr (Flat) {
                v.x = flat_gate(a, v.x, u.x * g, tail, inv_cg, inv_cu);
                v.y = flat_gate(a, v.y, u.y * g, tail, inv_cg, inv_cu);
            } else {
                v.x = swiglu_tail(v.x, __fmul_rn(u.x, g), tail);
                v.y = swiglu_tail(v.y, __fmul_rn(u.y, g), tail);
            }
        }
        int64_t dst = row;
        if constexpr (Flat && !Gate) {
            if (a.dst_ids) dst = a.dst_ids[row];
        }
        const int64_t idx = dst * a.ld_dst + rb * width + c;
        if constexpr (Flat) {
            if (a.dst_f16) {
                *reinterpret_cast<__half2*>(a.dst_f16 + idx) = __floats2half2_rn(v.x, v.y);
                continue;
            }
        }
        *reinterpret_cast<float2*>(a.dst + idx) = v;
    }
}

template <bool Gate, bool Flat, bool Two, class Args, class Maps>
__global__ __launch_bounds__(kThreads, 2) void kernel(const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
    constexpr bool Batch = std::is_same_v<Args, BatchGemmArgs>;
    constexpr bool Tma = std::is_same_v<Maps, tma::Maps>;
    constexpr bool Stream = std::is_base_of_v<Stream1536, Maps>;
    constexpr bool Tiled = std::is_same_v<Maps, Tiled1536>;
    constexpr int Terms = Two ? 2 : 1;
    const int tid = threadIdx.x;
    // Traverse all columns of a batch token block together while keeping large grids on x.
    int j = blockIdx.z, tp = blockIdx.x, rb = blockIdx.y;
    if constexpr (Batch || Stream) {
        const int key = blockIdx.y * gridDim.x + blockIdx.x;
        tp = key / gridDim.y;
        rb = key % gridDim.y;
    }
    if constexpr (Flat || Batch) {
        const int y = tp + (Batch ? a.blk_off[0] : 0);
        if (y >= a.blk_off[a.n]) return;
        if constexpr (Batch) {
            // Scan the bounded batch in parallel. Equal offsets skip empty experts.
            int match = 0;
#pragma unroll
            for (int k = 0; k < kMaxBatch; k += 32) {
                const int e = k + (tid & 31);
                if (e < a.n && a.blk_off[e] <= y) match = e;
            }
            j = __reduce_max_sync(0xffffffffu, match);
        } else {
            int lo = 0, hi = a.n;
            while (hi - lo > 1) {
                const int mid = (lo + hi) >> 1;
                if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
            }
            j = lo;
        }
        tp = y - a.blk_off[j];
        if constexpr (Stream) {
            // Schedule adjacent token blocks together to reuse each weight stripe in L2.
            if ((tp | 1) < a.blk_off[j + 1] - a.blk_off[j]) {
                const int idx = (tp & 1) * gridDim.y + rb;
                tp = (tp & ~1) + (idx & 1);
                rb = idx / 2;
            }
        }
    }
    const int64_t row0 = a.bounds[j] + (int64_t) tp * 128;
    const int rows = min(128, (int) (a.bounds[j + 1] - row0));
    if (rows <= 0) return;
    const uint8_t* blob;
    if constexpr (Flat) blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    else blob = a.blob[j];

    extern __shared__ __align__(1024) uint8_t smem[];
    auto* stage = reinterpret_cast<Stage<Terms>*>(smem);
    uint8_t* boxes = smem + kDepth * sizeof(Stage<Terms>);
    __shared__ float gs[128];
    __shared__ tc::State state;
    __shared__ uint64_t ready[2];
    const CUtensorMap* map = nullptr;
    if constexpr (Tma) {
        map = reinterpret_cast<const CUtensorMap*>(&maps.w[j]);
        if (tid == 0) {
            tma::mbar_init(ready, 1);
            tma::mbar_init(ready + 1, 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            fetch<Gate>(boxes, map, ready, 0, rb, a.half);
            if (a.w_cols > tma::kStep) fetch<Gate>(boxes + kBoxBytes, map, ready + 1, 1, rb, a.half);
        }
    }
    if (tid < 32) tc::allocate(state);
    const int cols = Stream ? Stream1536::K : a.w_cols;
    const int nkt = (cols + kKTile - 1) / kKTile;
    const int64_t tile0 = Gate ? 0 : a.tile_off[j] + kBlockTiles * tp;
    // Lane pairs load scales. For the gather, four lanes read a full 64-byte code row together.
    const int r = tid >> 1, h = tid & 1, rr = r < rows ? r : 0;
    const uint8_t *codes[2], *scales;
    const size_t tok = Gate ? a.ids[row0 + rr] : tile0 * kTileTokens + rr;
    if constexpr (Gate) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = __shfl_sync(0xffffffffu, (int) tok, (tid / 4 % 8 + i * 8) * 2);
            codes[i] = a.a4 + (size_t) id * (Terms * a.w_cols / 2);
        }
        scales = a.a4s + tok * (Terms * a.w_cols / 16) + h * 4;
    } else {
        const auto* tile = a.a4 + (tile0 + rr / kTileTokens) * Terms * nkt * kAStage;
        codes[0] = codes[1] = tile + (rr % kTileTokens) * 64;
        scales = tile + kACodeBytes + (rr % kTileTokens) * 8 + h * 4;
    }
    if (!h && r < rows) gs[r] = a.gs[tok];
    auto prefetch = [&](int k) {
        if (k < nkt) {
            auto& st = stage[k % kDepth];
            // Stream both operands into their MMA layout so two CTAs fit on an SM.
            if constexpr (Tiled) {
                const auto* w = reinterpret_cast<const Stripe*>(blob + a.w_off);
                const auto& stripe = w[b_row<Gate>(rb, r, a.half) / Stripe::Rows];
                kernels::ptx::cp_async_ca_4(&st.b.scale[h][tc::scale_index(r)], stripe.scales[r % Stripe::Rows] + k * 8 + h * 4);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int row = tid / 4 + i * 64, lb = tid % 4 * 16;
                    const auto& src = w[b_row<Gate>(rb, row, a.half) / Stripe::Rows];
                    cp_async16(st.b.code + row * 64 + lb, src.codes[k][row % Stripe::Rows] + lb);
                }
            } else if constexpr (Stream) weights<Gate, false, true>(st.b, blob + a.w_off, rb, a.half, cols, k, true);
            if (!Stream || (r & ~15) < rows)
                activations<Gate>(st, k, codes, scales, rr, Tma || (k + 1) * kKTile <= cols);
        }
        cp_commit();
    };
#pragma unroll
    for (int k = 0; k < (Tma ? kDepth : kAhead); ++k) prefetch(k);
    __syncthreads();
    if constexpr (Tma && !Gate) {
        // The full K chain fits in the four stages. Keep A while sweeping the output columns.
        if (a.dst_bf16 && nkt == kDepth) {
            const int tiles = a.half * 2 / kRowsPerBlock;
            cp_wait<0>();
            for (int col = 0; col < tiles; ++col) {
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    tma::mbar_wait(ready + x, col & 1);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        weights<false, true>(stage[2 * x + i].b, boxes + x * kBoxBytes, col, a.half, a.w_cols, i, true);
                }
                tma::fence_reads();
                __syncthreads();
                if (tid == 0) {
                    if (col + 1 < tiles) {
                        fetch<false>(boxes, map, ready, 0, col + 1, a.half);
                        fetch<false>(boxes + kBoxBytes, map, ready + 1, 1, col + 1, a.half);
                    }
                    issue<kDepth>(state, stage, 0, true);
                }
                tc::wait(state, col & 1);
                store16<false, false>(state, a, blob, gs, col, row0, rows);
            }
            if (tid < 32) tc::release(state);
            return;
        }
    }
    constexpr int Step = Tma ? 2 : 1;
    const int steps = nkt / Step;
#pragma unroll (Stream ? kDepth : 1)
    for (int i = 0; i < steps; ++i) {
        const int kt = i * Step;
        const bool full = Tma || (kt + 1) * kKTile <= cols;
        const uint8_t* src = blob + a.w_off;
        if constexpr (Tma) {
            const int slot = i & 1;
            if (tid == 0 && i && i + 1 < steps)
                fetch<Gate>(boxes + (slot ^ 1) * kBoxBytes, map, ready + (slot ^ 1), i + 1, rb, a.half);
            tma::mbar_wait(ready + slot, (i / 2) & 1);
            src = boxes + slot * kBoxBytes;
        } else prefetch(kt + kAhead);
        if constexpr (!Stream) {
#pragma unroll
            for (int j = 0; j < Step; ++j)
                weights<Gate, Tma>(stage[(kt + j) % kDepth].b, src, rb, a.half, cols, kt + j, full);
        }
        kernels::ptx::cp_async_wait<Tma ? 0 : kAhead>();
        if constexpr (Stream && !Tiled) {
            auto& scale = stage[kt % kDepth].b.scale[h][tc::scale_index(r)];
            scale = scale_word(scale);
        }
        // Retire the previous MMA before refilling its slots.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (i) tc::wait(state, (i - 1) & 1);
        __syncthreads();
        if (tid == 0) issue<Step>(state, stage, kt, full);
        if (Tma && i && kt + 2 < nkt) {
            prefetch(kt + 2);
            prefetch(kt + 3);
        }
    }
    tc::wait(state, (steps - 1) & 1);
    if constexpr (Batch) {
        if (Gate || a.dst_bf16) return store16<Gate>(state, a, blob, gs, rb, row0, rows);
    } else if constexpr (Stream) {
        if (a.dst_f16 && !(a.ld_dst & 15) && !(reinterpret_cast<uintptr_t>(a.dst_f16) & 31))
            return store16<Gate>(state, a, blob, gs, rb, row0, rows);
    }
    float* out = reinterpret_cast<float*>(smem);
    tc::drain_and_release(state, out, tid);
    store<Gate, Flat>(a, blob, out, gs, rb, row0, rows);
}

template <bool Gate, bool Flat, bool Two, class Args, class Maps = NoMaps>
void launch(const Args& a, dim3 grid, cudaStream_t s, const Maps& maps = {}) {
    constexpr int bytes = kDepth * sizeof(Stage<Two ? 2 : 1>) +
                          (std::is_same_v<Maps, tma::Maps> ? 2 * kBoxBytes : 0);
    static_assert(bytes >= 128 * 128 * sizeof(float) && bytes + 1024 <= 232448 / 2);
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<Gate, Flat, Two, Args, Maps>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    kernel<Gate, Flat, Two><<<dim3(grid.y, grid.x, grid.z), kThreads, bytes, s>>>(a, maps);
    ck(cudaGetLastError(), "tcgen05 expert gemm");
}

}  // namespace thor

// Both products use blk_off's 128-token blocks, including batches with TMA weights.
template <bool Gather, bool Gate> void launch_batch(const BatchGemmArgs& a, dim3 grid, cudaStream_t s) {
    static_assert(Gather == Gate);
    const int rows = a.half * 2;
    if (Gate ? tma::fits(a.w_cols, a.half) : tma::fits(rows, a.w_cols)) {
        const auto& maps = tma::encode_maps<Gate>(a.blob, a.n, a.w_cols, rows, a.w_off);
        if (!Gate && a.dst_bf16 && a.w_cols == thor::kDepth * kKTile) grid.x = 1;
        thor::launch<Gate, false, false>(a, grid, s, maps);
    } else {
        thor::launch<Gate, false, false>(a, grid, s);
    }
}

}  // namespace
}  // namespace basalt::prefill::fp4
