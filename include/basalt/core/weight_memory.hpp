// Fixed device weights. Unlike elastic caches these ranges never shrink or move.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace basalt::core {

/// Pair with free_weights on the owning device. Large Thor allocations have one address range but multiple backings.
cudaError_t alloc_weights(void** out, size_t bytes);
cudaError_t free_weights(void* ptr);

}  // namespace basalt::core
