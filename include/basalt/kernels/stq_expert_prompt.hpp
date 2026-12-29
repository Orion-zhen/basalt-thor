#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kStqPromptGroups = 128;

// Consecutive runs of token rows in expert order. The blob is already on the device.
struct StqPromptGroup {
    const void* blob;
    int rows, gu_type, d_type;
};

// The caller supplies the token gather indices on device and one output row per pair.
// Reuse the workspace across groups and hot-expert slices. Unsupported plans return false before launch.
bool stq_expert_prompt(int hidden, int ff, const StqPromptGroup* groups, int count, const int32_t* tokens,
                       const float* x, void* scratch, size_t bytes, float* out, void* stream, float limit);

// Take the resident prefix of the caller's plan without moving the token map or changing router order.
template<class Expert, class Layout>
size_t stq_prompt_run(int hidden, int ff, const Expert* list, size_t count, Layout layout, const int32_t* tokens,
                      const float* x, void* scratch, size_t bytes, float* out, void* stream, float limit) {
    StqPromptGroup groups[kStqPromptGroups];
    size_t n = 0;
    while (n < count && n < kStqPromptGroups && list[n].src.dev) {
        // File prefetch can reorder the launches after the token and output offsets are assigned.
        if (n && list[n].pos != list[n - 1].pos + list[n - 1].ne) break;
        const auto& l = layout(list[n]);
        if (!cpu::stq_pair_supported(l.gu_type) || !cpu::stq_pair_supported(l.d_type)) break;
        groups[n] = {list[n].src.dev, (int) list[n].ne, l.gu_type, l.d_type};
        ++n;
    }
    return n && stq_expert_prompt(hidden, ff, groups, (int) n, tokens, x, scratch, bytes, out, stream, limit) ? n : 0;
}

}  // namespace basalt::kernels
