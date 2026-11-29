#pragma once

// Single-source MIR builder for per-row exact top-k selection and
// segment softmax statistics across FP32, FP16, and BF16 inputs.

#include "mir_common.h"

namespace brotensor::kernels {

// Mode 4 (small-k selection) holds a segment of up to this many columns in
// shared memory, and is the choice for k up to kTopkSelectMaxK; past it the
// rank kernel (mode 3) is.
constexpr std::uint32_t kTopkSelectSeg = 1024;
constexpr int kTopkSelectMaxK = 32;

// Params: (x, vals, idx, off, rows, cols, k, nseg).
brass::Function* build_topk_mir(brass::Module& mod, std::uint32_t mode, Dtype dt);

}  // namespace brotensor::kernels
