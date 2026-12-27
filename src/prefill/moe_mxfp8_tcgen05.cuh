// Thor MXFP8 and MXFP4 expert tiles, included in moe_mxfp8.cu after load_stage.
#pragma once

// A quad handles all four blocks of a row. Each 16-element group occupies the low 64 bits of a 128-bit vector.
__device__ __forceinline__ uint16_t pack4(unsigned x) {
    const unsigned pairs = (x & 0x000f000fu) | ((x >> 4) & 0x00f000f0u);
    return (uint16_t) (pairs | (pairs >> 8));
}

template <bool CM, bool Sectors>
__device__ __forceinline__ void unpack_mx4(const uint8_t* src, int kt, int pitch, uint8_t* b, unsigned* sb) {
    const int tid = threadIdx.x, q = tid & 3;
    if constexpr (!Sectors) {
        // One lane separates a block's low and high nibbles into two eight-byte stores.
#pragma unroll
        for (int row = tid >> 2; row < kBR; row += 64) {
            const int pad = (row * pitch + kt * kB4Row) & 15;
            const int off = row * kB4RowStride + pad + q * kB4Block;
            const unsigned sc = CM ? src[8192 + (row >> 5) * 128 + q * 32 + (row & 31)] : src[off];
            const unsigned mask = sc == 255 ? 0 : 0x0f0f0f0fu;
            reinterpret_cast<uint8_t*>(sb)[4 * tc05::scale_index(row) + q] = sc == 255 ? 0 : sc;
            uint2 lo, hi;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int shift = 8 * (q + 1);
                const int pos = CM ? q * 2048 + cm_row_off(row, 2 * i) : (off & ~3) + 8 * i;
                const auto* w = reinterpret_cast<const unsigned*>(src + pos);
                const unsigned a = CM ? w[0] : __funnelshift_rc(w[0], w[1], shift);
                const unsigned c = CM ? w[1] : __funnelshift_rc(w[1], w[2], shift);
                const unsigned l = __byte_perm(a, c, 0x6420), h = __byte_perm(a, c, 0x7531);
                (i ? lo.y : lo.x) = (l & mask) | ((h & mask) << 4);
                (i ? hi.y : hi.x) = ((l >> 4) & mask) | (h & (mask << 4));
            }
            *reinterpret_cast<uint2*>(b + swa(row, 32 * q)) = lo;
            *reinterpret_cast<uint2*>(b + swa(row, 32 * q + 16)) = hi;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (tid >> 2) + 64 * (i >> 2), ks = i & 3;
            const int group = row >> 5;
            const unsigned sc = src[8192 + group * 128 + (row & 31) + ks * 32];
            const auto* w = reinterpret_cast<const unsigned*>(src + group * 2048 + ks * 512 +
                                                              32 * (q ^ ((group & 1) * 2)) + 4 * (row & 7));
            const int perm = row & 8 ? 0x7632 : 0x5410;
            const unsigned lo = __byte_perm(w[0], w[32], perm) >> ((row & 16) >> 2);
            const unsigned hi = __byte_perm(w[64], w[96], perm) >> ((row & 16) >> 2);
            if (q == 0) reinterpret_cast<uint8_t*>(sb)[4 * tc05::scale_index(row) + ks] = sc == 255 ? 0 : sc;
            *reinterpret_cast<uint16_t*>(b + swa(row, 32 * ks + q * 2)) = sc == 255 ? 0 : pack4(lo);
            *reinterpret_cast<uint16_t*>(b + swa(row, 32 * ks + 16 + q * 2)) = sc == 255 ? 0 : pack4(hi);
        }
    }
}

// A warp copies 16 whole rows, all on the same side of the gate/up split. A 132-byte
// block is word-aligned, so the lanes can copy codes straight into the MMA swizzle.
template <bool SWIGLU>
__device__ __forceinline__ void load_mx8_weights(uint8_t* b, const uint8_t* w, size_t pitch, int kt, int rb, int half) {
    static_assert(kThreads == 256 && kBR == 128 && kBK == 128);
    const int row0 = (threadIdx.x >> 5) * 16, lane = threadIdx.x & 31;
    const auto* src = w + (size_t) b_row<SWIGLU>(rb, row0, half) * pitch + (size_t) kt * kBlockBytes;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        cp_async4(b + swa(row0 + j, lane * 4), src + j * pitch + 4 + lane * 4);
    if (lane < 16) cp_async4(b + kBR * kBK + 4 * tc05::scale_index(row0 + lane), src + lane * pitch);
}

// UE8M0 zero still represents 2^-127. Clear the codes too, but only for 0xff blocks.
__device__ __forceinline__ void zero_mx8_blocks(uint8_t* b, unsigned* sb) {
    const int lane = threadIdx.x & 31;
    if (lane >= 16) return;
    const int row = (threadIdx.x >> 5) * 16 + lane;
    unsigned& scale = sb[tc05::scale_index(row)];
    const unsigned mask = __vcmpeq4(scale, 0xffffffffu);
    if (!mask) return;
    scale &= ~mask;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((mask >> (8 * j)) & 1) {
            *reinterpret_cast<uint4*>(b + swa(row, j * 32)) = {};
            *reinterpret_cast<uint4*>(b + swa(row, j * 32 + 16)) = {};
        }
    }
}

// Both weight formats use the same 128-row activation stage and TMEM tile.
template <bool W4, bool CM, bool Sectors>
__device__ __forceinline__ void tc_stage(tc05::State& state, uint8_t* smem, int kt, int pitch) {
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    const int st = kt % kNS;
    const uint8_t* a = smem + st * kAStage;
    uint8_t* raw = smem + kNS * kAStage + st * BStage;
    uint8_t* b = W4 ? smem + kNS * (kAStage + BStage) + st * kRepack : raw;
    auto* sb = reinterpret_cast<unsigned*>(b + kBR * kBK);
    if constexpr (W4) unpack_mx4<CM, Sectors>(raw, kt, pitch, b, sb);
    else zero_mx8_blocks(b, sb);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) tc05::issue_mx<W4>(state.base, a, b, a + kACodeBytes, sb, kt != 0, state.done);
}

__host__ __device__ __forceinline__ bool direct_mx8_output(const GemmArgs& a) {
    return !a.dst_ids && !a.dst_f16 && !a.dst_weights && !a.mx_codes && !a.gelu &&
           a.gate_softcap == 0 && a.up_softcap == 0 && a.ld_dst % 8 == 0 && (uintptr_t) a.dst % 32 == 0;
}

template <int Width>
__device__ __forceinline__ void store_f32(float* dst, const float v[4][16]) {
#pragma unroll
    for (int i = 0; i < Width / 16; ++i) {
#pragma unroll
        for (int j = 0; j < 16; j += 8) {
            const float* p = v[i] + j;
            asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                         :: "l"(dst + 16 * i + j), "f"(p[0]), "f"(p[1]), "f"(p[2]), "f"(p[3]),
                            "f"(p[4]), "f"(p[5]), "f"(p[6]), "f"(p[7]) : "memory");
        }
    }
}

__device__ __forceinline__ void store_w4(const GemmArgs& a, int i, int j, float v[4][16]) {
    const int64_t dst = a.dst_ids ? a.dst_ids[i] : i;
    if (a.mx_codes) {
        const float cap = a.relu2_cap;
        const int64_t off = dst * a.row_tiles * kBR + j;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                float& x = v[2 * b + k / 16][k % 16];
                const float c = fmaxf(cap * fast_tanh(cap == 16.0f ? x * 0.0625f : x / cap), 0.0f);
                x = c * c;
            }
            put_block32(v + 2 * b, a.mx_codes + off + 32 * b, a.mx_scales + off / 32 + b);
        }
    } else if (a.dst_weights) {
        float* out = a.dst + (int64_t) a.dst_tok[i] * a.ld_dst + j;
        const float weight = a.dst_weights[dst];
#pragma unroll
        for (int k = 0; k < 64; ++k) atomicAdd(out + k, v[k / 16][k % 16] * weight);
    } else {
        const int64_t off = dst * a.ld_dst + j;
        if (!a.dst_f16 && a.ld_dst % 8 == 0 && (uintptr_t) a.dst % 32 == 0) {
            store_f32<64>(a.dst + off, v);
            return;
        }
#pragma unroll
        for (int k = 0; k < 64; k += 2) {
            const float* p = v[k / 16] + k % 16;
            if (a.dst_f16) *reinterpret_cast<__half2*>(a.dst_f16 + off + k) = __floats2half2_rn(p[0], p[1]);
            else *reinterpret_cast<float2*>(a.dst + off + k) = make_float2(p[0], p[1]);
        }
    }
}

// Each warp group owns half the output columns. Load matching gate and up columns into the same lane
// so the FP32 epilogue can store full 32-byte sectors without a round trip through shared memory.
template <bool SWIGLU, bool W4, bool Release = true>
__device__ __forceinline__ void store_tile(tc05::State& state, const GemmArgs& a, int rb, int brow0, int rows) {
    constexpr int width = SWIGLU ? 32 : 64;
    const int row = threadIdx.x & 127;
    const int col = (threadIdx.x >> 7) * width;
    float v[4][16];
    tc05::read64<SWIGLU ? 32 : 0>(state.base, row, col, v);
    __syncthreads();
    if (Release && threadIdx.x < 32) tc05::release(state);

    if (row >= rows) return;
    if constexpr (W4) return store_w4(a, brow0 + row, rb * kBR + col, v);
    if constexpr (SWIGLU) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float g = v[i][j];
                v[i][j] = __fmul_rn(__fmul_rn(g, fast_sigmoid(g)), v[i + 2][j]);
            }
        }
        if (a.mx_codes) {
            const int64_t offset = (brow0 + row) * a.ld_dst + rb * 64 + col;
            put_block32(v, a.mx_codes + offset, a.mx_scales + offset / 32);
            return;
        }
    }
    float* dst = a.dst + (brow0 + row) * a.ld_dst + rb * (2 * width) + col;
    store_f32<width>(dst, v);
}

// Keep the TMEM allocation across down tiles. The four 128-wide stages return the barrier to phase zero.
__global__ __launch_bounds__(kThreads, 2) void down_512_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ tc05::State state;
    constexpr int row_tiles = 2048 / kBR, stages = 512 / kBK;
    const int tasks = a.blk_off[a.n] * row_tiles;
    if (blockIdx.x >= tasks) return;
    if (threadIdx.x < 32) tc05::allocate(state);
    for (int key = blockIdx.x; key < tasks; key += gridDim.x) {
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] * row_tiles <= key) lo = mid; else hi = mid;
        }
        const int nb = a.blk_off[lo + 1] - a.blk_off[lo];
        const int local = key - a.blk_off[lo] * row_tiles;
        const int rb = local / nb;
        const int row = a.bounds[lo] + (local - rb * nb) * kBT;
        const int rows = a.bounds[lo + 1] - row;
        const auto* w = reinterpret_cast<const uint8_t*>(a.blobs[lo]) + a.w_off;
        auto load = [&](int kt) {
            load_stage<false, false, false>(kt % kNS, kt, smem, nullptr, rows > kTileTokens ? 2 : 1, row, rows, 0,
                                           a.a_codes, a.a_scales, 512, w, stages * kBlockBytes, rb, 0, 2048);
            cp_commit();
        };
        load(0);
#pragma unroll
        for (int kt = 0; kt < stages; ++kt) {
            cp_wait<0>();
            __syncwarp();
            if (kt) tc05::wait(state, (kt - 1) & 1);
            if (kt + 1 < stages) load(kt + 1);
            tc_stage<false, false, false>(state, smem, kt, stages * kBlockBytes);
        }
        tc05::wait(state, 1);
        store_tile<false, false, false>(state, a, rb, row, rows);
    }
    if (threadIdx.x < 32) tc05::release(state);
}
