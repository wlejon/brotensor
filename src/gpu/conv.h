#pragma once

// One 2D convolution for every GPU backend. Y (n, cout, ho, wo) = conv(X (n,
// cin, h, wd), W (cout, cin / groups, kh, kw)) + bias, then the activation
// (LACT_*), stored or (accum) added to Y; all operands in dt, FP32
// accumulation. With scale nonzero W is INT8 with per-output-channel FP32
// scales and dt is FP16.
//
// gpu::conv2d tries the backend's registered entry first (a pointwise GEMM,
// the shared implicit GEMMs below, CUDA's FP32 and INT8-weight kernels); an
// entry returns false for a problem it has no kernel for, and gpu::conv2d
// then runs the direct kernel (MirKind::ConvDirect).

#include <brotensor/tensor.h>

#include <cstdint>

namespace brotensor::gpu {

struct Conv2d {
    const char* op = "conv2d_forward";
    Device dev{};
    Dtype dt = Dtype::FP32;
    const void* x = nullptr;
    const void* w = nullptr;
    void* y = nullptr;
    const void* bias = nullptr;   // cout elements in dt, or null
    const void* scale = nullptr;  // INT8 W: cout FP32 scales
    int n = 1, cin = 0, h = 0, wd = 0, cout = 0, kh = 1, kw = 1;
    int sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, groups = 1;
    int ho = 0, wo = 0;  // filled by gpu::conv2d
    int act = 0;         // LACT_* (op_codes.h)
    bool accum = false;
};

using ConvFn = bool (*)(const Conv2d& p);

void register_conv(DeviceType type, ConvFn fn);
ConvFn conv_entry(Device dev);  // null when the backend registered none

// Validates the geometry, fills ho / wo and records the convolution on p.dev.
void conv2d(Conv2d p);

// The shared implicit-GEMM convolutions (conv_igemm.cpp) a backend's entry
// hands a filled-in problem (ho / wo set) to: conv2d_cm on 16-bit cooperative
// / simdgroup matrix / wmma tiles (and FP16 over INT8 weights), conv2d_simt
// on FMA tiles for any dtype. Each returns false when it has no kernel for
// the problem (fewer than 16 output channels per group or K < 16, a window
// dimension over 255, a grid too large, or the override excluding it).
bool conv2d_cm(const Conv2d& p);
bool conv2d_simt(const Conv2d& p);

// Test / benchmark hook, process-wide: 0 = automatic, 1 = no cooperative /
// simdgroup matrix kernels (the SIMT implicit GEMM), 2 = always the direct
// kernel (and conv_transpose2d's direct gather instead of its GEMM form).
void set_conv_override(int mode);
int conv_override();

}  // namespace brotensor::gpu
