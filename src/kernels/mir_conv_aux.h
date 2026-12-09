#pragma once

// Small convolution-side kernels (MirKind::ConvAux):
//   op 3: conv3d_int8w_fp16
//   op 5: resblock_add_nc_shift
//   op 6: resblock_sum_hw_per_nc
//   op 7: conv2d_splitk_fold        (accumulates += sum_s part[s, i] into dst[i])

#include <brotensor/tensor.h>

#include <brass/mir/module.hpp>

#include <cstdint>

namespace brotensor::kernels {

brass::Function* build_conv_aux_mir(brass::Module& mod, std::uint32_t op, Dtype dt, std::uint8_t flags);

}  // namespace brotensor::kernels
