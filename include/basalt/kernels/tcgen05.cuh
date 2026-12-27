#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::tc05 {

// One CTA owns 128 rows of accumulators. The next columns hold packed scale words,
// replicated across the four 32-lane partitions by tcgen05.cp.
struct State {
    uint64_t done;
    unsigned base;
};

__device__ __forceinline__ unsigned addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

// One full warp allocates and releases. Synchronize all users before reading base and before release.
template <int Columns = 256>
__device__ __forceinline__ void allocate(State& s) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(addr(&s.base)), "n"(Columns) : "memory");
    if ((threadIdx.x & 31) == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "fence.mbarrier_init.release.cluster;" :: "r"(addr(&s.done)) : "memory");
    }
}

template <int Columns = 256>
__device__ __forceinline__ void release(State& s) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(s.base), "n"(Columns) : "memory");
}

// K-major descriptors, in 16-byte units. The swizzled tiles start at a swizzle period boundary.
template <int Bytes>
__device__ __forceinline__ uint64_t descriptor(const void* p) {
    static_assert(Bytes == 64 || Bytes == 128);
    constexpr uint64_t swizzle = Bytes == 128 ? 2 : 4;
    return (swizzle << 61) | (1ull << 46) | (uint64_t(8 * Bytes / 16) << 32) | (1ull << 16) | (addr(p) >> 4);
}

__device__ __forceinline__ void after_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// Q8_0 scales each K32 product separately. Row-scaled INT8 keeps the S32 sum across K.
template <int N = 128>
__device__ __forceinline__ void mma_s8(unsigned dest, uint64_t a, uint64_t b, int add = 0) {
    constexpr unsigned id = (8u << 24) | ((N / 8) << 17) | (1u << 10) | (1u << 7) | (2u << 4);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p; }"
                 :: "r"(dest), "l"(a), "l"(b), "r"(id), "r"(add) : "memory");
}

// The instruction descriptor selects FP16 or BF16 inputs and the layout of each operand.
__device__ __forceinline__ void mma_f16(unsigned dest, uint64_t a, uint64_t b, unsigned id, int add) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(dest), "l"(a), "l"(b), "r"(id), "r"(add) : "memory");
}

// A word for each of 128 rows: lane r holds rows r, r+32, r+64 and r+96.
__device__ __forceinline__ int scale_index(int row) { return (row & 31) * 4 + (row >> 5); }

// Eight warps turn 144-byte aligned-down slices of the pack's 132-byte blocks
// into a 128-byte-swizzled operand. A row pitch not divisible by 16 rotates the padding.
__device__ __forceinline__ void unpack_mx8(int tid, const unsigned char* weights, int offset, unsigned char* b,
                                           unsigned* sb, int pitch = 0) {
    const int warp = tid >> 5, lane = tid & 31;
    const int pad = (offset + warp * pitch) & 15;
    const auto* src = reinterpret_cast<const unsigned*>(weights + warp * 144 + pad);
    auto* dst = reinterpret_cast<unsigned*>(b) + warp * 32 + (lane ^ (warp * 4));
    // One lane handles the scales for a whole row. A 0xff block must contribute zero even at large A scales.
    const unsigned scale = src[(lane & 15) * 8 * 36];
    const unsigned mask = __vcmpeq4(scale, 0xffffffffu);
    if (lane < 16) sb[scale_index(warp + lane * 8)] = scale & ~mask;
    // Test all 16 scale words once, outside the unrolled copy.
    if (__any_sync(0xffffffffu, mask)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned zero = __shfl_sync(0xffffffffu, mask, j);
            dst[j * 8 * 32] = (zero & (1u << ((lane >> 3) * 8))) ? 0u : src[j * 8 * 36 + 1 + lane];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j * 8 * 32] = src[j * 8 * 36 + 1 + lane];
    }
}

__device__ __forceinline__ void copy_scales(unsigned dst, const void* src) {
    const uint64_t desc = (1ull << 46) | (8ull << 32) | (1ull << 16) | (addr(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(dst), "l"(desc) : "memory");
}

// The same thread issues the copies, the ordered K chain and its completion arrival.
template <bool W4 = false>
__device__ __forceinline__ void mx(unsigned d, const void* a, const void* b, const void* sa, const void* sb, bool add) {
    const unsigned ta = d + 128, tb = ta + 4;
    copy_scales(ta, sa);
    copy_scales(tb, sb);
    const uint64_t da = descriptor<128>(a), db = descriptor<128>(b);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        // M=N=128, UE8M0, E4M3 x (E4M3 or unpacked E2M1). Select scale byte i for both operands.
        const unsigned id = (8u << 24) | (16u << 17) | (1u << 23) | ((W4 ? 5u : 0u) << 10) | (i << 29) | (i << 4);
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p; }"
                     :: "r"(d), "l"(da + 2 * i), "l"(db + 2 * i), "r"(id), "r"(ta), "r"(tb), "r"(int(add || i)) : "memory");
    }
}

// 128 x N x 128 packed E2M1. Each K64 step uses two UE8M0 scales per row.
template <int N>
__device__ __forceinline__ void mxfp4(unsigned d, const void* a, const void* b, const void* sa, const void* sb) {
    const unsigned ta = d + N, tb = ta + 4;
    copy_scales(ta, sa);
    copy_scales(tb, sb);
    const uint64_t da = descriptor<64>(a), db = descriptor<64>(b);
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned id = (8u << 24) | ((N / 8) << 17) | (1u << 23) | (1u << 10) | (1u << 7) | (i << 30) | (i << 5);
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p; }"
                     :: "r"(d), "l"(da + 2 * i), "l"(db + 2 * i), "r"(id), "r"(ta), "r"(tb), "r"(i) : "memory");
    }
}

// 128 x 128 x 64, packed E2M1 and four UE4M3 scales per row. Code tiles have a 64-byte swizzle.
template <bool ReuseB = false>
__device__ __forceinline__ void nvfp4(unsigned d, const void* a, const void* b, const void* sa, const void* sb, bool add) {
    const unsigned ta = d + 128, tb = ta + 4;
    copy_scales(ta, sa);
    if constexpr (!ReuseB) copy_scales(tb, sb);
    constexpr unsigned id = (8u << 24) | (16u << 17) | (1u << 10) | (1u << 7);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d), "l"(descriptor<64>(a)), "l"(descriptor<64>(b)), "r"(id), "r"(ta), "r"(tb), "r"(int(add)) : "memory");
}

__device__ __forceinline__ void commit(uint64_t& done) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(addr(&done)) : "memory");
}

// Issue from one thread after the operand barrier. Completion can release a TMA slot directly.
template <bool W4 = false>
__device__ __forceinline__ void issue_mx(unsigned d, const void* a, const void* b, const void* sa, const void* sb,
                                          bool add, uint64_t& done) {
    after_sync();
    mx<W4>(d, a, b, sa, sb, add);
    commit(done);
}

__device__ __forceinline__ void wait(State& s, unsigned phase) {
    // Observe the MMA completion before reusing its shared operands through the generic proxy.
    asm volatile("{ .reg .pred p; again_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra again_%=; }\n"
                 "fence.proxy.async.shared::cta;" :: "r"(addr(&s.done)), "r"(phase) : "memory");
    after_sync();
}

__device__ __forceinline__ void load16(unsigned t, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                   "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
                 : "r"(t) : "memory");
}

// Layout F: each octet of columns gives a lane two adjacent values from rows r and r+8.
__device__ __forceinline__ void load_16x256(unsigned t, int (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                   "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
                 : "r"(t) : "memory");
}

__device__ __forceinline__ void load_16x256(unsigned t, float (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
                   "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
                   "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]), "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
                   "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
                 : "r"(t) : "memory");
}

// Order every warp's last TMEM read before the barrier preceding reuse or deallocation.
__device__ __forceinline__ void wait_load() {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n"
                 "tcgen05.fence::before_thread_sync;" ::: "memory");
}

// Four warps read 64 columns per row, or a pair of 32-column slices separated by Gap columns.
template <int Gap = 0>
__device__ __forceinline__ void read64(unsigned d, int row, int col, float (&v)[4][16]) {
    const unsigned src = d + ((row & 96) << 16) + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) load16(src + j * 16 + (j >= 2 ? Gap : 0), v[j]);
    wait_load();
}

// Transfer a 128 x 128 tile to the warp epilogues. Each group of four warps drains 64 columns.
// The XOR keeps 16-byte stores on distinct banks.
__device__ __forceinline__ int index(int row, int col) { return row * 128 + (col ^ ((row & 7) << 2)); }

__device__ __forceinline__ void drain(unsigned d, float* out, int tid) {
    const int row = tid & 127, col = (tid >> 7) * 64;
    float v[4][16];
    read64(d, row, col, v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 16; i += 4)
            *reinterpret_cast<float4*>(out + index(row, col + j * 16 + i)) =
                make_float4(v[j][i], v[j][i + 1], v[j][i + 2], v[j][i + 3]);
}

// All eight warps participate. Persistent kernels with a separate producer synchronize consumers only.
__device__ __forceinline__ void drain_and_release(State& s, float* out, int tid) {
    drain(s.base, out, tid);
    __syncthreads();
    if (tid < 32) release(s);
}

__device__ __forceinline__ void fragment(float (&v)[4], const float* out, int row, int col) {
    const float2 lo = *reinterpret_cast<const float2*>(out + index(row, col));
    const float2 hi = *reinterpret_cast<const float2*>(out + index(row + 8, col));
    v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
}

}  // namespace basalt::kernels::tc05
