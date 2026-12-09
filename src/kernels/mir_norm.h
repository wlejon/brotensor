#pragma once

// Backend-neutral brass MIR kernel for row normalizations, row softmax,
// and their column reductions (LayerNorm/RMSNorm/L2/Softmax fwd+bwd + col sums).

#include "mir_key.h"

#include <brotensor/tensor.h>

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>

#include <cstdint>

namespace brotensor::kernels {

constexpr std::uint32_t kNormBlock = 256;

// Params (11): (ptr x, ptr y, ptr g, ptr b, ptr xh, ptr s0, ptr s1,
//               i32 rows, i32 d, f32 eps, f32 rstd).
brass::Function* build_norm_mir(brass::Module& mod, std::uint32_t mode, Dtype dt_x, Dtype dt_y,
                                Dtype dt_g, NormMirFlags flags, int lanes);

}  // namespace brotensor::kernels
