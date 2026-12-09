#pragma once

// Vulkan's internal convolution entry, for the op files that compose it
// (ops_diffusion.cpp's ResBlock, ops_audio.cpp, ops_quant.cpp's INT8
// convolution) and the tests / benchmark.

#include "device.h"

#include <brotensor/tensor.h>

#include <cstdint>

namespace brotensor::detail::vulkan {

// One 2D convolution, NCHW / OIHW, all operands in `dt`. y is written
// (accum = false) or accumulated into (y += conv, accum = true).
struct Conv2dArgs {
    std::uint64_t x = 0, w = 0, bias = 0, y = 0;   // device addresses; bias 0 = none
    ::brotensor::Dtype dt = ::brotensor::Dtype::FP32;
    int n = 1, cin = 0, h = 0, wd = 0, cout = 0, kh = 1, kw = 1;
    int sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, groups = 1;
    bool accum = false;
    int act = 0;               // LACT_* (op_codes.h)
    std::uint64_t scale = 0;   // nonzero: w is INT8 (C_out, K) with these per-channel FP32 scales (dt FP16)
    const char* op = "conv2d_forward";
};

void conv2d(DeviceCtx& d, const Conv2dArgs& a);

// Which kernel conv2d() uses for `a`: "coopmat", "simt" or "direct".
const char* conv2d_path(DeviceCtx& d, const Conv2dArgs& a);

// gpu::set_conv_override (src/gpu/conv.h), for the Vulkan tests and benches.
void set_conv_override(int mode);

}  // namespace brotensor::detail::vulkan
