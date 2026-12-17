#pragma once

// Backend-neutral brass MIR kernels for row/column reductions (`sum_rows`,
// `argmax_rows`, `sum_cols`).

#include <brotensor/tensor.h>

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>

#include <cstdint>

namespace brotensor::kernels {

constexpr std::uint32_t kReduceBlock = 256;

// Builds row reduction: op_mode 0 = sum, 1 = mean, 2 = max, 3 = min. Params (ptr x, ptr y, i32 m, i32 n).
brass::Function* build_sum_rows_mir(brass::Module& mod, Dtype dt, int lanes, std::uint32_t op_mode = 0);

// Builds `argmax_rows`: params (ptr x, ptr y, i32 m, i32 n).
brass::Function* build_argmax_rows_mir(brass::Module& mod, Dtype dt, bool out_i32, int lanes);

// Builds `sum_cols` (or `mean_cols` when mean=true): params (ptr x, ptr y, i32 m, i32 n).
brass::Function* build_sum_cols_mir(brass::Module& mod, Dtype dt, int lanes, bool mean = false);

}  // namespace brotensor::kernels
