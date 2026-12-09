// Vulkan's gpu::conv2d entry: the shared cooperative-matrix implicit GEMM
// (src/gpu/conv_igemm.cpp) for FP16 / BF16 and FP16 over INT8 weights on a
// device with 16-bit cooperative matrix, the shared SIMT implicit GEMM
// otherwise; narrow convolutions (fewer than 16 output channels per group or
// K < 16) fall to the shared direct kernel. conv2d(DeviceCtx&, Conv2dArgs)
// and conv2d_path are the internal forms the Vulkan tests and benchmark call.
// The convolution ops are src/gpu/ops_conv.cpp.

#include "detail/spatial.h"

#include "../gpu/conv.h"

#include <cstdint>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;

namespace {

bool coopmat(DeviceCtx& d, const gpu::Conv2d& p) { return d.info().coopmat_f16 && p.dt != Dtype::FP32; }

gpu::Conv2d problem(DeviceCtx& d, const Conv2dArgs& a) {
    gpu::Conv2d p;
    p.op = a.op;
    p.dev = Device::vulkan(d.index());
    p.dt = a.dt;
    p.x = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.x));
    p.w = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.w));
    p.y = reinterpret_cast<void*>(static_cast<std::uintptr_t>(a.y));
    p.bias = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.bias));
    p.scale = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.scale));
    p.n = a.n; p.cin = a.cin; p.h = a.h; p.wd = a.wd; p.cout = a.cout; p.kh = a.kh; p.kw = a.kw;
    p.sh = a.sh; p.sw = a.sw; p.ph = a.ph; p.pw = a.pw; p.dh = a.dh; p.dw = a.dw; p.groups = a.groups;
    p.act = a.act;
    p.accum = a.accum;
    return p;
}

}  // namespace

bool conv_entry(const gpu::Conv2d& p) {
    DeviceCtx& d = device(p.dev.index);
    if (coopmat(d, p) && gpu::conv2d_cm(p)) return true;
    return gpu::conv2d_simt(p);
}

void set_conv_override(int mode) { gpu::set_conv_override(mode); }

const char* conv2d_path(DeviceCtx& d, const Conv2dArgs& a) {
    const gpu::Conv2d p = problem(d, a);
    const bool igemm = p.cout / p.groups >= 16 && p.cin / p.groups * p.kh * p.kw >= 16;
    const int mode = gpu::conv_override();
    if (igemm && mode == 0 && coopmat(d, p)) return "coopmat";
    if (igemm && mode != 2 && !p.scale) return "simt";
    return "direct";
}

void conv2d(DeviceCtx& d, const Conv2dArgs& a) {
    if (a.n == 0) return;
    gpu::conv2d(problem(d, a));
}

}  // namespace brotensor::detail::vulkan
