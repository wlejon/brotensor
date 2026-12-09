// The gpu::gemm entry on Metal: one descriptor onto launch_matmul_abt_mixed
// (fp16_matmul.mm), which picks the GEMV, the cooperative simdgroup GEMM or
// the FP32-accumulate tiled GEMM by shape and dtype. Every epilogue but the
// residual add.

#include "mtl_mir_cache.h"

#include "../vulkan/shaders/op_codes.h"

#import "fp16_matmul.h"
#import "internal.h"

#include <stdexcept>
#include <string>

namespace brotensor::detail::metal {

void gemm_entry(const gpu::Gemm& s) {
    if (s.m <= 0 || s.n <= 0 || s.batch <= 0) return;
    if (s.residual) {
        throw std::runtime_error(std::string("brotensor: ") + s.op + ": the residual-add epilogue has no Metal kernel");
    }
    metal_impl::AbtMixed g;
    g.A = metal_impl::pool_require(s.a, g.ofs_A, s.op, "A");
    g.B = metal_impl::pool_require(s.b, g.ofs_B, s.op, "B");
    g.C = metal_impl::pool_require(s.c, g.ofs_C, s.op, "C");
    g.bias = metal_impl::pool_require(s.bias, g.ofs_bias, s.op, "bias");
    g.lda = static_cast<std::uint64_t>(s.lda);
    g.ldb = static_cast<std::uint64_t>(s.ldb);
    g.ldc = static_cast<std::uint64_t>(s.ldc);
    g.transA = s.ta;
    g.transB = s.nb;
    g.M = s.m;
    g.N = s.n;
    g.K = s.k;
    g.in = metal_impl::abt_type(s.da);
    g.out = metal_impl::abt_type(s.dc);
    if (s.db != s.da) g.in_B = metal_impl::abt_type(s.db);
    g.act = s.act;
    switch (s.epi) {
        case EPI_STORE: g.epilogue = metal_impl::kAbtStore; break;
        case EPI_ACCUM: g.epilogue = metal_impl::kAbtAccumulate; break;
        case EPI_GEGLU: g.epilogue = metal_impl::kAbtGeglu; break;
        case EPI_SWIGLU: g.epilogue = metal_impl::kAbtSwiglu; break;
        default: throw std::runtime_error(std::string("brotensor: ") + s.op + ": unknown GEMM epilogue");
    }
    g.batch = s.batch;
    g.strideA = static_cast<std::uint64_t>(s.sa);
    g.strideB = static_cast<std::uint64_t>(s.sb);
    g.strideC = static_cast<std::uint64_t>(s.sc);
    metal_impl::launch_matmul_abt_mixed(g);
}

}  // namespace brotensor::detail::metal
