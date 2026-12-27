#include "basalt/core/weight_memory.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace basalt::core {
namespace {
// Limit each physical allocation on Thor without splitting the addresses passed to kernels.
constexpr size_t kPiece = 256ull << 20;

// The loaders own raw pointers. Remember only VMM reservations, never hold the lock across driver calls.
std::mutex ranges_mutex;
std::unordered_map<void*, size_t> ranges;

bool unmap_weights(uint8_t* base, size_t mapped, size_t reserved) {
    bool ok = true;
    for (size_t off = 0; off < mapped;) {
        const size_t n = std::min(kPiece, mapped - off);
        if (!vmm::unmap_only(base + off, n)) ok = false;
        off += n;
    }
    return ok && vmm::release_range(base, reserved);
}
}  // namespace

cudaError_t alloc_weights(void** out, size_t bytes) {
    if (kCudaCC != 110 || bytes <= kPiece) return cudaMalloc(out, bytes);
    // vmm::map grants access only to the current device. Keep CUDA's peer access for multi-GPU loads.
    *out = nullptr;
    int count = 0;
    if (const auto rc = cudaGetDeviceCount(&count); rc != cudaSuccess) return rc;
    if (count > 1) return cudaMalloc(out, bytes);
    const size_t g = vmm::granularity();
    if (!g || kPiece % g) return cudaErrorNotSupported;
    if (bytes > SIZE_MAX - (g - 1)) return cudaErrorInvalidValue;
    const size_t total = (bytes + g - 1) / g * g;
    if (total >= (1ull << 30))
        log::info("basalt memory", "mapping %.2f GiB of weights in %zu VMM pieces of up to %zu MiB",
                  (double) total / 1073741824.0, 1 + (total - 1) / kPiece, kPiece >> 20);
    uint8_t* base = vmm::reserve(total);
    if (!base) return cudaErrorMemoryAllocation;
    for (size_t off = 0; off < total;) {
        const size_t n = std::min(kPiece, total - off);
        bool oom = false;
        const auto handle = vmm::map(base + off, n, &oom);
        if (!handle) {
            log::warn("basalt memory", "weight mapping failed at %zu of %zu MiB", off >> 20, total >> 20);
            unmap_weights(base, off, total);
            return oom ? cudaErrorMemoryAllocation : cudaErrorUnknown;
        }
        off += n;
        if (!vmm::release(handle)) {   // the mapping holds the remaining reference
            unmap_weights(base, off, total);
            return cudaErrorUnknown;
        }
    }
    try {
        const std::lock_guard lock(ranges_mutex);
        ranges.emplace(base, total);
    } catch (const std::bad_alloc&) {
        unmap_weights(base, total, total);
        return cudaErrorMemoryAllocation;
    }
    *out = base;
    return cudaSuccess;
}

cudaError_t free_weights(void* ptr) {
    if (kCudaCC != 110 || !ptr) return cudaFree(ptr);
    size_t total = 0;
    {
        const std::lock_guard lock(ranges_mutex);
        if (const auto it = ranges.find(ptr); it != ranges.end()) total = it->second;
    }
    if (!total) return cudaFree(ptr);
    // cuMemUnmap does not wait for pending copies or kernels like cudaFree does.
    if (const auto rc = cudaDeviceSynchronize(); rc != cudaSuccess) return rc;
    {
        const std::lock_guard lock(ranges_mutex);
        ranges.erase(ptr);
    }
    return unmap_weights(static_cast<uint8_t*>(ptr), total, total) ? cudaSuccess : cudaErrorUnknown;
}

}  // namespace basalt::core
