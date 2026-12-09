// Metal's gpu::conv2d entry: a pointwise convolution as one batched GEMM,
// the shared simdgroup-matrix implicit GEMM (src/gpu/conv_igemm.cpp) for FP16
// and FP16 over INT8 weights, the shared SIMT implicit GEMM; everything else
// falls to the shared direct kernel. The convolution ops are
// src/gpu/ops_conv.cpp.

#include "mtl_mir_cache.h"

#include "../gpu/conv.h"
#include "../gpu/launch.h"

#include <cstddef>

namespace brotensor::detail::metal {

namespace {

// The simdgroup-matrix kernel runs FP16 without a fused activation, on
// output rows whole 8-pixel chunks, and only once the output is big enough
// to fill a few tiles.
bool cm_shape(const gpu::Conv2d& p) {
    const std::size_t P = static_cast<std::size_t>(p.ho) * p.wo;
    return p.dt == Dtype::FP16 && p.act == 0 && P % 8 == 0 &&
           static_cast<std::size_t>(p.cout / p.groups) * P >= 1024u;
}

}  // namespace

bool conv_entry(const gpu::Conv2d& p) {
    if (!p.bias && !p.scale && !p.accum && p.act == 0 && p.groups == 1 && p.kh == 1 && p.kw == 1 && p.sh == 1 &&
        p.sw == 1 && p.ph == 0 && p.pw == 0) {
        const int HW = p.h * p.wd;
        gpu::Gemm g;
        g.op = p.op;
        g.dev = p.dev;
        g.a = p.w; g.lda = p.cin;
        g.b = p.x; g.nb = true; g.ldb = HW;
        g.c = p.y; g.ldc = HW;
        g.da = g.db = g.dc = p.dt;
        g.m = p.cout; g.n = HW; g.k = p.cin;
        g.batch = p.n;
        g.sb = static_cast<long long>(p.cin) * HW;
        g.sc = static_cast<long long>(p.cout) * HW;
        gpu::gemm(g);
        return true;
    }
    if (cm_shape(p) && gpu::conv2d_cm(p)) return true;
    return gpu::conv2d_simt(p);
}

}  // namespace brotensor::detail::metal
