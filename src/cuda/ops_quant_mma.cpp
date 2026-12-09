// CUDA's quantised-weight tensor-core kernels: the gpu::quant_linear entry
// (MirKind::GemmQuantMma for the GGUF formats from 4 rows of X and for INT8
// from 1024 outputs) and the INT8-weight implicit-GEMM convolution
// (MirKind::Conv2dInt8wMma) behind conv_entry. The ops themselves are
// src/gpu/ops_quant.cpp.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "cuda_profile.h"
#include "../gpu/conv.h"
#include "../gpu/quant.h"
#include "../kernels/mir_gemm_quant_mma.h"
#include "../kernels/op_codes.h"

#include <atomic>
#include <cstdint>

namespace brotensor::detail::cuda {

namespace {

std::atomic<unsigned long long> g_q4k_mma_calls{0};
std::atomic<unsigned long long> g_q6k_mma_calls{0};
std::atomic<unsigned long long> g_q8_0_mma_calls{0};

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

void launch_quant_gemm_mma(const gpu::QuantLinear& q) {
    const int B = q.b, M = q.rows, K = q.k;
    const std::uint8_t cfg = (B > 64) ? 1u : 0u;
    const int bm = static_cast<int>(kernels::kGemmQuantMmaCfgs[cfg].bm);
    const int bn = static_cast<int>(kernels::kGemmQuantMmaCfgs[cfg].bn);
    const int gx = (M + bn - 1) / bn;
    const int gy = (B + bm - 1) / bm;
    const bool aligned_mnk = (B % bm == 0) && (M % bn == 0) && ((K & 31) == 0);
    const bool swizzle_l2 = (gx >= 4 && gy >= 4);
    const std::uint32_t op = static_cast<std::uint32_t>(q.fmt & 0x0f) | (static_cast<std::uint32_t>(cfg) << 4);
    const std::uint8_t flags = static_cast<std::uint8_t>((q.bias ? 1u : 0u) | (aligned_mnk ? 2u : 0u) |
                                                         (swizzle_l2 ? 4u : 0u));
    CUfunction fn = mir_function({MirKind::GemmQuantMma, op, q.dt, Dtype::FP32, 1, Dtype::FP32, flags});
    const std::uintptr_t ptrs[] = {addr(q.x), addr(q.w), addr(q.scale), addr(q.bias), addr(q.y)};
    const std::int32_t ints[] = {B, M, K, static_cast<std::int32_t>(q.rowbytes), gy};
    if (prof::active()) {
        const double b = B, m = M, k = K;
        prof::work(2.0 * b * m * k, m * q.rowbytes + 2.0 * b * (k + m), true);
    }
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), 1u,
                         kernels::kGemmQuantMmaCfgs[cfg].threads, ptrs, ints, {});
}

}  // namespace

bool quant_entry(const gpu::QuantLinear& q) {
    if (!supports_sm80()) return false;
    if (q.act != 0 || q.epi != EPI_STORE || q.ldx != q.k || q.ldy != q.rows) return false;
    switch (q.fmt) {
        case QF_INT8:
            if ((q.k & 7) != 0 || q.k < 32 || static_cast<std::size_t>(q.b) * q.rows < 1024u) return false;
            break;
        case QF_Q4K:
        case QF_Q6K:
        case QF_Q8_0:
            if (q.dt != Dtype::FP16 || q.b < 4) return false;
            (q.fmt == QF_Q4K ? g_q4k_mma_calls : q.fmt == QF_Q6K ? g_q6k_mma_calls : g_q8_0_mma_calls)
                .fetch_add(1ull, std::memory_order_relaxed);
            break;
        default:
            return false;
    }
    launch_quant_gemm_mma(q);
    return true;
}

// The grouped GEMM: cfg 0's 64-row tiles, each its expert's rows of W.
bool quant_grouped_entry(const gpu::QuantLinear& q) {
    static_assert(gpu::kGroupedTileRows == static_cast<int>(kernels::kGemmQuantMmaCfgs[0].bm));
    if (!supports_sm80() || q.dt != Dtype::FP16) return false;
    if (q.fmt != QF_Q4K && q.fmt != QF_Q6K && q.fmt != QF_Q8_0) return false;
    if (!q.x) return true;
    const int M = q.rows, K = q.k;
    const int bn = static_cast<int>(kernels::kGemmQuantMmaCfgs[0].bn);
    const std::uint32_t op = static_cast<std::uint32_t>(q.fmt & 0x0f);
    CUfunction fn = mir_function({MirKind::GemmQuantMma, op, q.dt, Dtype::FP32, 1, Dtype::FP32, 8u});
    const std::uintptr_t ptrs[] = {addr(q.x), addr(q.w), addr(q.tile_table), addr(nullptr), addr(q.y)};
    const std::int32_t ints[] = {q.b, M, K, static_cast<std::int32_t>(q.rowbytes), q.tiles};
    if (prof::active()) {
        const double b = q.b, m = M, k = K;
        prof::work(2.0 * b * m * k, 2.0 * b * (k + m), true);
    }
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>((M + bn - 1) / bn), static_cast<std::uint32_t>(q.tiles), 1u,
                         kernels::kGemmQuantMmaCfgs[0].threads, ptrs, ints, {});
    return true;
}

// The INT8-weight implicit GEMM for the 3x3 (stride 1 or 2) and 1x1 shapes.
bool conv2d_int8w_mma(const gpu::Conv2d& p) {
    if (p.dt != Dtype::FP16 || p.groups != 1 || p.act != 0 || p.accum || p.dh != 1 || p.dw != 1) return false;
    const int M = p.n * p.ho * p.wo;
    if (static_cast<std::size_t>(M) * static_cast<std::size_t>(p.cout) < 1024u) return false;
    std::uint32_t cfg_id = 0u;
    if (p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.sh == 1 && p.sw == 1) cfg_id = 0u;
    else if (p.kh == 1 && p.kw == 1 && p.ph == 0 && p.pw == 0 && p.sh == 1 && p.sw == 1) cfg_id = 1u;
    else if (p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.sh == 2 && p.sw == 2) cfg_id = 2u;
    else return false;
    const int HW_out = p.ho * p.wo;
    const int K_tot = p.cin * p.kh * p.kw;
    const std::uint8_t flags = static_cast<std::uint8_t>((p.bias ? 1u : 0u) | ((K_tot & 7) == 0 ? 2u : 0u));
    CUfunction fn = mir_function({MirKind::Conv2dInt8wMma, cfg_id, Dtype::FP16, Dtype::FP32, 1, Dtype::FP32, flags});
    const std::uint32_t gx = static_cast<std::uint32_t>((p.cout + 63) / 64);
    const std::uint32_t gy = static_cast<std::uint32_t>((M + 63) / 64);
    const std::uintptr_t ptrs[] = {addr(p.x), addr(p.w), addr(p.scale), addr(p.bias), addr(p.y)};
    const std::int32_t ints[] = {p.n, p.cin, p.h, p.wd, p.cout, p.ho, p.wo, M, HW_out, K_tot};
    mir_dispatch_args_3d(fn, gx, gy, 1u, 128u, ptrs, ints, {});
    return true;
}

}  // namespace brotensor::detail::cuda

extern "C" unsigned long long brotensor_q4k_wmma_calls_consume() {
    return brotensor::detail::cuda::g_q4k_mma_calls.exchange(0ull, std::memory_order_relaxed);
}

extern "C" unsigned long long brotensor_q6k_wmma_calls_consume() {
    return brotensor::detail::cuda::g_q6k_mma_calls.exchange(0ull, std::memory_order_relaxed);
}

extern "C" unsigned long long brotensor_q8_0_wmma_calls_consume() {
    return brotensor::detail::cuda::g_q8_0_mma_calls.exchange(0ull, std::memory_order_relaxed);
}
