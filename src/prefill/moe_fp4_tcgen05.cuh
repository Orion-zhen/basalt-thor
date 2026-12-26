// src/prefill/moe_fp4_tcgen05.cuh - NVFP4 expert products with TMEM accumulators, included by moe_fp4.cu.
#pragma once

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

// Keep two stages of activations in flight alongside the MMA and the stage
// being prepared. A slot is free only after the previous MMA on it completed.
constexpr int kAhead = 2;
constexpr int kDepth = kAhead + 2;
template <int Terms> struct Stage {
    Operand a[Terms], b;
};

template <bool Gate, int Terms>
__device__ __forceinline__ void activations(Stage<Terms>& st, int kt, const uint8_t* codes,
                                             const uint8_t* scales, int rr, bool full) {
    const int r = threadIdx.x >> 1, h = threadIdx.x & 1;
    if (!full && h) return;
#pragma unroll
    for (int u = 0; u < Terms; ++u) {
        const int ka = Terms * kt + u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int lb = h * 32 + i * 16;
            const int off = Gate ? ka * 64 + i * 16 : ka * kAStage + swz(rr, lb);
            cp_async16(st.a[u].code + r * 64 + swz(r, lb), codes + off);
        }
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                     :: "r"(smem_addr(&st.a[u].scale[h][tc::scale_index(r)])),
                        "l"(scales + ka * (Gate ? 8 : kAStage)) : "memory");
    }
}

// A TMA box covers two K128 stages. The next box can land while the CTA unpacks
// the current one. Non-TMA products read the same 36-byte blocks directly.
struct NoMaps {};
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

template <bool Gate, bool Tma>
__device__ __forceinline__ void weights(Operand& b, const uint8_t* src, int rb, int half, int cols, int kt, bool full) {
    const int tid = threadIdx.x, q = tid & 7;
    const size_t stride = Tma ? tma::kStepBytes : (size_t) (cols / 64) * 36;
    const int off = (Tma ? kt & 1 : kt) * kBRowBytes;
    // Eight lanes copy a K64 block's 32 code bytes. No aligned-down loads across
    // a row boundary, including the final 36 bytes of a half K tile.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const auto* p = src + (Tma ? r : b_row<Gate>(rb, r, half)) * stride + off;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!Tma && h && !full) break;
            *reinterpret_cast<unsigned*>(b.code + r * 64 + swz(r, h * 32 + q * 4)) =
                *reinterpret_cast<const unsigned*>(p + h * 36 + 4 + q * 4);
        }
    }
    const int r = tid >> 1, h = tid & 1;
    if (Tma || full || !h) {
        const auto* p = src + (Tma ? r : b_row<Gate>(rb, r, half)) * stride + off + h * 36;
        const unsigned v = *reinterpret_cast<const unsigned*>(p) & 0x7f7f7f7fu;
        b.scale[h][tc::scale_index(r)] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
    }
}

template <bool Gate, bool Flat, class Args>
__device__ __forceinline__ void store(const Args& a, const uint8_t* blob, const float* out, const float* gs,
                                      int rb, int64_t row0, int rows) {
    constexpr bool Batch = std::is_same_v<Args, BatchGemmArgs>;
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
        if constexpr (Batch) {
            if (Gate || a.dst_bf16) {
                *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + idx) = __floats2bfloat162_rn(v.x, v.y);
                continue;
            }
        } else if constexpr (Flat) {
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
    constexpr int Terms = Two ? 2 : 1;
    const int tid = threadIdx.x, rb = blockIdx.y;
    int j = blockIdx.z, tp = blockIdx.x;
    if constexpr (Flat || Batch) {
        const int y = tp + (Batch ? a.blk_off[0] : 0);
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[j];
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
        }
    }
    if (tid < 32) tc::allocate(state);
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const int64_t tile0 = Gate ? 0 : a.tile_off[j] + kBlockTiles * tp;
    // Each lane pair loads one activation row. Padded rows duplicate a live row,
    // so no thread leaves the CTA between TMEM allocation and the drain.
    const int r = tid >> 1, h = tid & 1, rr = r < rows ? r : 0;
    const uint8_t *codes, *scales;
    const size_t tok = Gate ? a.ids[row0 + rr] : tile0 * kTileTokens + rr;
    if constexpr (Gate) {
        codes = a.a4 + tok * (Terms * a.w_cols / 2) + h * 32;
        scales = a.a4s + tok * (Terms * a.w_cols / 16) + h * 4;
    } else {
        const auto* tile = a.a4 + (tile0 + rr / kTileTokens) * Terms * nkt * kAStage;
        codes = tile + (rr % kTileTokens) * 64;
        scales = tile + kACodeBytes + (rr % kTileTokens) * 8 + h * 4;
    }
    auto prefetch = [&](int k) {
        if (k < nkt) activations<Gate>(stage[k % kDepth], k, codes, scales, rr, Tma || (k + 1) * kKTile <= a.w_cols);
        cp_commit();
    };
#pragma unroll
    for (int k = 0; k < kAhead; ++k) prefetch(k);
    __syncthreads();
    for (int kt = 0; kt < nkt; ++kt) {
        auto& st = stage[kt % kDepth];
        const bool full = Tma || (kt + 1) * kKTile <= a.w_cols;
        prefetch(kt + kAhead);
        const uint8_t* src = blob + a.w_off;
        if constexpr (Tma) {
            const int box = kt / 2, slot = box & 1;
            if (!(kt & 1)) {
                if (tid == 0 && kt + 2 < nkt)
                    fetch<Gate>(boxes + (slot ^ 1) * kBoxBytes, map, ready + (slot ^ 1), box + 1, rb, a.half);
                tma::mbar_wait(ready + slot, (box / 2) & 1);
            }
            src = boxes + slot * kBoxBytes;
        }
        weights<Gate, Tma>(st.b, src, rb, a.half, a.w_cols, kt, full);
        cp_wait<kAhead>();
        // Publish the operands to the async proxy and finish reading a TMA box
        // before its refill. All threads observe completion before reusing a stage
        // or advancing the shared completion barrier to the next phase.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (kt) tc::wait(state, (kt - 1) & 1);
        __syncthreads();
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s && !full) break;
#pragma unroll
                for (int u = 0; u < Terms; ++u)
                    tc::nvfp4(state.base, st.a[u].code + s * 32, st.b.code + s * 32,
                                   st.a[u].scale[s], st.b.scale[s], kt || s || u);
            }
            tc::commit(state.done);
        }
    }
    if (!h && r < rows) gs[r] = a.gs[tok];
    tc::wait(state, (nkt - 1) & 1);
    float* out = reinterpret_cast<float*>(smem);
    tc::drain_and_release(state, out, tid);
    store<Gate, Flat>(a, blob, out, gs, rb, row0, rows);
}

template <bool Gate, bool Flat, bool Two, class Args, class Maps = NoMaps>
void launch(const Args& a, dim3 grid, cudaStream_t s, const Maps& maps = {}) {
    constexpr int bytes = kDepth * sizeof(Stage<Two ? 2 : 1>) + (std::is_same_v<Maps, tma::Maps> ? 2 * kBoxBytes : 0);
    static_assert(bytes >= 128 * 128 * sizeof(float) && bytes + 1024 <= 232448 / 2);
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<Gate, Flat, Two, Args, Maps>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    // The token-block count can exceed grid.y's limit. Keep consecutive blocks on the same weight tile.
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
        thor::launch<Gate, false, false>(a, grid, s, maps);
    } else {
        thor::launch<Gate, false, false>(a, grid, s);
    }
}

}  // namespace
}  // namespace basalt::prefill::fp4
