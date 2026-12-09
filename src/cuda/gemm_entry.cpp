// The CUDA device Caps, and the gpu::gemm entry on CUDA: one descriptor onto
// the CUDA GEMM kernels.
//   * GEMV (MirKind::Gemv): one batch, NT layout, at most 8 rows of A;
//   * tensor-core MMA: FP16 / BF16 operands of one dtype, NT store with bias /
//     activation into that dtype (fp16_internal::launch_matmul_ABT_*), or a
//     plain store into that dtype or FP32 at any pitch (the strided NT / NN
//     kernels, which decline unaligned shapes);
//   * SIMT (MirKind::GemmSimt) for everything else, every epilogue but the
//     residual add.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "fp16_internal.h"
#include "ops_gemm_mir.h"
#include "ops_gemm_mma_mir.h"
#include "../vulkan/shaders/op_codes.h"

#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>

namespace brotensor::detail::cuda {

namespace {

[[noreturn]] void fail(const gpu::Gemm& g, const char* why) {
    throw std::runtime_error(std::string("brotensor: ") + g.op + ": " + why);
}

bool is16(Dtype dt) { return dt == Dtype::FP16 || dt == Dtype::BF16; }

bool fits_i32(long long v) { return v >= 0 && v <= std::numeric_limits<std::int32_t>::max(); }

}  // namespace

gpu::Caps mir_caps(Device dev) {
    static std::atomic<std::uint32_t> sms[16] = {};
    const int i = dev.index >= 0 && dev.index < 16 ? dev.index : 0;
    std::uint32_t n = sms[i].load(std::memory_order_relaxed);
    if (n == 0) {
        const int v = device_attribute(i, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        n = v > 0 ? static_cast<std::uint32_t>(v) : 1u;
        sms[i].store(n, std::memory_order_relaxed);
    }
    gpu::Caps c;
    c.resident_groups = n;
    return c;
}

void gemm_entry(const gpu::Gemm& g) {
    if (g.m <= 0 || g.n <= 0 || g.batch <= 0) return;
    if (g.residual) fail(g, "the residual-add epilogue has no CUDA kernel");
    const bool h16 = is16(g.da) && g.db == g.da;
    const bool nt = !g.ta && !g.nb;

    if (g.batch == 1 && nt && g.m <= 8 && g.k > 0 && (!g.bias || g.dc == g.da)) {
        dispatch_mir_gemv(g.a, g.da, g.b, g.db, g.c, g.dc, g.bias, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.epi, g.act);
        return;
    }
    if (h16 && nt && g.dc == g.da && g.epi == EPI_STORE && g.lda == g.k && g.ldb == g.k && g.ldc == g.n &&
        fits_i32(g.sa) && fits_i32(g.sb) && fits_i32(g.sc)) {
        const auto sa = static_cast<std::size_t>(g.sa), sb = static_cast<std::size_t>(g.sb),
                   sc = static_cast<std::size_t>(g.sc);
        if (g.da == Dtype::FP16) {
            fp16_internal::launch_matmul_ABT_batched_impl(
                static_cast<const Fp16*>(g.a), static_cast<const Fp16*>(g.b), static_cast<Fp16*>(g.c), g.batch,
                g.m, g.n, g.k, sa, sb, sc, static_cast<const Fp16*>(g.bias), g.act);
        } else {
            fp16_internal::launch_matmul_ABT_batched_impl(
                static_cast<const Bf16*>(g.a), static_cast<const Bf16*>(g.b), static_cast<Bf16*>(g.c), g.batch,
                g.m, g.n, g.k, sa, sb, sc, static_cast<const Bf16*>(g.bias), g.act);
        }
        return;
    }
    if (h16 && !g.ta && !g.bias && g.epi == EPI_STORE && g.act == 0 && (g.dc == g.da || g.dc == Dtype::FP32) &&
        g.k > 0) {
        const bool f32 = g.dc == Dtype::FP32;
        const bool ran =
            g.nb ? mma_gemm::launch_mir_gemm_mma_nn_strided(g.da, g.a, g.lda, g.b, g.ldb, g.c, g.ldc, f32, g.batch,
                                                            g.m, g.n, g.k, g.sa, g.sb, g.sc, sm_count())
                 : mma_gemm::launch_mir_gemm_mma_strided(g.da, g.a, g.lda, g.b, g.ldb, g.c, g.ldc, f32, g.batch, g.m,
                                                         g.n, g.k, g.sa, g.sb, g.sc, sm_count());
        if (ran) return;
    }
    // The bias shares C's dtype, except for 16-bit operands into FP32, where
    // it shares the operands'.
    const Dtype dt_bias = (is16(g.da) && g.dc == Dtype::FP32) ? g.da : g.dc;
    dispatch_mir_gemm_simt(g.a, g.da, g.b, g.db, g.c, g.dc, g.bias, dt_bias, g.batch, g.m, g.n, g.k, g.lda, g.ldb,
                           g.ldc, g.sa, g.sb, g.sc, g.ta, g.nb, g.epi, g.act, g.dev);
}

}  // namespace brotensor::detail::cuda
