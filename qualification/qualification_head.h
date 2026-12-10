#pragma once

#include "core/tensor.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <functional>

namespace ninfer::qualification {
// The single-card scoring executable consumes head tiles while the full hidden stack is live.
inline thread_local std::function<void(const Tensor&, int, cudaStream_t)> tile_sink;
inline thread_local int first_row = 0;
}
