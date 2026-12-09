// Vulkan's gpu::quant_linear entry: more than 8 rows of X on a device with
// cooperative matrix run gemm_cm with QB, the weight decoded to FP16 as each
// B chunk is stored to the shared tile. The ops are src/gpu/ops_quant.cpp.

#include "detail/gemm.h"
#include "detail/quant.h"

namespace brotensor::detail::vulkan {

const char* quant_linear_path(DeviceCtx& d, int B) {
    if (B <= 8) return "gemv";
    return d.info().coopmat_f16 ? "coopmat" : "dequant";
}

bool quant_entry(const gpu::QuantLinear& q) {
    DeviceCtx& d = device(q.dev.index);
    if (q.b <= 8 || !d.info().coopmat_f16) return false;
    GemmArgs g;
    g.op = q.op;
    g.a = gpu::addr(q.x);
    g.b = gpu::addr(q.w);
    g.c = gpu::addr(q.y);
    g.bias = gpu::addr(q.bias);
    g.scale = gpu::addr(q.scale);
    g.da = g.db = g.dc = q.dt;
    g.qb = q.fmt;
    g.m = q.b;
    g.n = q.rows;
    g.k = q.k;
    g.lda = q.ldx;
    g.ldb = static_cast<int>(q.rowbytes);
    g.ldc = q.ldy;
    g.act = q.act;
    g.epi = q.epi;
    gemm(d, g);
    return true;
}

}  // namespace brotensor::detail::vulkan
