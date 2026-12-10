// Vulkan's gpu::quant_linear entry: more than 8 rows of X on a device with
// cooperative matrix run gemm_cm with QB, the weight decoded to FP16 as each
// B chunk is stored to the shared tile. The ops are src/gpu/ops_quant.cpp.

#include "detail/gemm.h"
#include "detail/quant.h"

#include "../kernels/mir_gemm_cm.h"
#include "../kernels/op_codes.h"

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

bool quant_grouped_entry(const gpu::QuantLinear& q) {
    static_assert(gpu::kGroupedTileRows == static_cast<int>(kernels::kGemmCmTiles[3].bm));
    DeviceCtx& d = device(q.dev.index);
    if (!d.info().coopmat_f16) return false;
    if (q.dt != Dtype::FP16 && q.dt != Dtype::BF16) return false;
    if (q.fmt != QF_Q4K && q.fmt != QF_Q6K && q.fmt != QF_Q8_0) return false;
    if (q.k <= 0 || q.k % 8 != 0) return false;
    if (!q.x) return true;
    if (q.tiles <= 0 || q.b <= 0 || q.rows <= 0) return true;
    GemmArgs g;
    g.op = q.op;
    g.a = gpu::addr(q.x);
    g.b = gpu::addr(q.w);
    g.c = gpu::addr(q.y);
    g.scale = gpu::addr(q.tile_table);
    g.da = g.db = g.dc = q.dt;
    g.qb = q.fmt;
    g.m = q.b;
    g.n = q.rows;
    g.k = q.k;
    g.lda = q.ldx;
    g.ldb = static_cast<int>(q.rowbytes);
    g.ldc = q.ldy;
    g.epi = EPI_STORE;
    g.grouped = true;
    g.tiles = q.tiles;
    gemm(d, g);
    return true;
}

}  // namespace brotensor::detail::vulkan
