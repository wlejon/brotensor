#pragma once

// Vulkan's quantised-weight prefill kernel (ops_quant.cpp): the
// cooperative-matrix GEMM decoding the weight to FP16 as each B chunk is
// stored to the shared tile. The quantised ops and the GEMV for a few rows
// are src/gpu/ops_quant.cpp.

#include "device.h"

#include "../../gpu/quant.h"

namespace brotensor::detail::vulkan {

bool quant_entry(const gpu::QuantLinear& q);
bool quant_grouped_entry(const gpu::QuantLinear& q);

// Which kernel gpu::quant_linear uses for B rows: "gemv", "coopmat" or
// "dequant" (expand to FP16 once, then the dense GEMM: devices without
// cooperative matrix).
const char* quant_linear_path(DeviceCtx& d, int B);

}  // namespace brotensor::detail::vulkan
