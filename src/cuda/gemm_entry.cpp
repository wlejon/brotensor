// The CUDA device Caps, and the gpu::gemm entry on CUDA: one descriptor onto
// the CUDA GEMM kernels, chosen by layout, dtype and shape.
//   * GEMV (MirKind::Gemv): one batch, NT layout, at most 8 rows of A;
//   * FP16 / BF16 operands of one dtype (tensor-core MMA on sm_80+):
//       NT, one batch, C in their dtype: the weight-streaming skinny kernel
//         up to 64 rows, else the MMA GEMM (split-K into the workspace, the
//         hybrid accumulator with fast_accum), every epilogue;
//       NT, batched, plain store: the batched MMA GEMM;
//       NN, contiguous, plain store: the NN MMA GEMM;
//       NT / NN at any pitch, plain store into their dtype or FP32: the
//         strided MMA kernels;
//       TN (A and B both stored K-major), plain or accumulating store: both
//         transposed to K-minor (K padded to 8) and the strided NT kernel;
//   * an FP32 A against a 16-bit B with round_a: A rounded to B's dtype and
//     the FP32-out MMA GEMM;
//   * SIMT (MirKind::GemmSimt) for everything else, every epilogue but the
//     residual add.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "cuda_profile.h"
#include "fp16_internal.h"
#include "gemm_mma.h"
#include "gemm_skinny.h"
#include "ops_gemm_mir.h"
#include "ops_gemm_mma_mir.h"
#include "../gpu/common.h"
#include "../kernels/mir_gemm_mma.h"

#include <brotensor/ops.h>

#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>

namespace brotensor {
void* cuda_current_stream();
}

namespace brotensor::detail::cuda {

namespace {

[[noreturn]] void fail(const gpu::Gemm& g, const char* why) {
    throw std::runtime_error(std::string("brotensor: ") + g.op + ": " + why);
}

bool is16(Dtype dt) { return dt == Dtype::FP16 || dt == Dtype::BF16; }
bool fits_i32(long long v) { return v >= 0 && v <= std::numeric_limits<std::int32_t>::max(); }
bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; }
int cdiv_i(int a, int b) { return (a + b - 1) / b; }
CUstream cur_stream() { return reinterpret_cast<CUstream>(::brotensor::cuda_current_stream()); }

int sms_of(Device dev) { return static_cast<int>(mir_caps(dev).resident_groups); }

// Tile config for the NN MMA GEMM: the largest tile that still fills the SMs.
std::uint8_t choose_nn_cfg(int m, int n, int sms) {
    const long long tiles0 = static_cast<long long>(cdiv_i(m, 128)) * cdiv_i(n, 128);
    if (tiles0 >= static_cast<long long>(sms)) return 0u;
    const long long tiles1 = static_cast<long long>(cdiv_i(m, 64)) * cdiv_i(n, 128);
    if (tiles1 >= 2LL * sms) return 1u;
    const long long tiles2 = static_cast<long long>(cdiv_i(m, 64)) * cdiv_i(n, 64);
    if (tiles2 >= static_cast<long long>(sms)) return 2u;
    const long long tiles3 = static_cast<long long>(cdiv_i(m, 32)) * cdiv_i(n, 64);
    return (tiles3 > tiles2) ? 3u : 2u;
}

// C(m, n) = A(m, k) B(k, n), all contiguous, FP16 / BF16 (MirKind::GemmMmaNn).
bool launch_nn_mma(Dtype dt, const void* a, const void* b, void* c, int m, int n, int k) {
    if (!is16(dt)) return false;
    if (static_cast<std::size_t>(m) * static_cast<std::size_t>(n) < 256u) return false;
    if (k < 16 || (k & 7) != 0 || (n & 7) != 0) return false;
    if (!aligned16(a) || !aligned16(b) || (reinterpret_cast<std::uintptr_t>(c) & 3u) != 0u) return false;
    if (!supports_sm80()) return false;
    const int sms = sms_of(Device::cuda(current_device()));
    const std::uint8_t cfg = choose_nn_cfg(m, n, sms);
    const kernels::GemmMmaCfg& tcfg = kernels::kGemmMmaCfgs[cfg];
    const int bm = static_cast<int>(tcfg.bm), bn = static_cast<int>(tcfg.bn);
    const int gx = cdiv_i(n, bn), gy = cdiv_i(m, bm);
    const bool aligned = (m % bm == 0) && (n % bn == 0) && (k % 32 == 0);
    const bool swizzle = (gy >= 8 && gx >= 4);
    const std::uint8_t flags = static_cast<std::uint8_t>((aligned ? 1u : 0u) | (swizzle ? 2u : 0u));
    CUfunction fn = mir_function({MirKind::GemmMmaNn, cfg, dt, dt, 1u, dt, flags});
    const std::uintptr_t ptrs[] = {reinterpret_cast<std::uintptr_t>(a), reinterpret_cast<std::uintptr_t>(b),
                                   reinterpret_cast<std::uintptr_t>(c)};
    const std::int32_t ints[] = {m, n, k, gy};
    prof::gemm_work(1, m, n, k, 2.0, 2.0, 2.0, true);
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy), 1u, tcfg.threads, ptrs,
                         ints, {});
    return true;
}

// Grows the workspace to `need` floats; null when there is none to grow.
float* workspace(const gpu::Gemm& g, std::size_t need, std::size_t& have) {
    have = 0;
    if (!g.workspace || need == 0) return nullptr;
    Tensor& ws = *g.workspace;
    if (ws.data == nullptr) ws.device = g.dev;
    if (ws.dtype != Dtype::FP32 || static_cast<std::size_t>(ws.rows) * ws.cols < need) {
        ws.resize(1, static_cast<int>(need), Dtype::FP32);
    }
    have = static_cast<std::size_t>(ws.rows) * ws.cols;
    return static_cast<float*>(ws.data);
}

// NT, one batch, C in the operands' 16-bit dtype, contiguous: skinny / MMA.
template <typename T>
bool nt16(const gpu::Gemm& g) {
    const auto* a = static_cast<const T*>(g.a);
    const auto* b = static_cast<const T*>(g.b);
    auto* c = static_cast<T*>(g.c);
    const auto* bias = static_cast<const T*>(g.bias);
    std::size_t have = 0;
    if (g.m <= 64) {
        float* ws = workspace(g, gemm_skinny::workspace_floats(g.m, g.n, g.k, g.epi), have);
        if (gemm_skinny::launch(a, b, c, g.m, g.n, g.k, bias, g.act, g.epi, ws, have, cur_stream())) return true;
    }
    float* ws = workspace(g, mma_gemm::workspace_floats(g.m, g.n, g.k), have);
    return mma_gemm::launch(a, b, c, g.m, g.n, g.k, bias, g.act, g.epi, ws, have, cur_stream(),
                            g.fast_accum ? mma_gemm::kAccHybrid : mma_gemm::kAccF32);
}

// FP32 A rounded to B's 16-bit dtype, then the FP32-out MMA GEMM.
bool rounded_a(const gpu::Gemm& g) {
    Tensor a32 = Tensor::view(g.dev, const_cast<void*>(g.a), g.m, g.k, Dtype::FP32);
    Tensor a16;
    gpu::cast(a32, a16, g.db);
    const bool ok = g.db == Dtype::FP16
                        ? mma_gemm::launch_f32out(static_cast<const Fp16*>(a16.data), static_cast<const Fp16*>(g.b),
                                                  static_cast<float*>(g.c), g.m, g.n, g.k, cur_stream())
                        : mma_gemm::launch_f32out(static_cast<const Bf16*>(a16.data), static_cast<const Bf16*>(g.b),
                                                  static_cast<float*>(g.c), g.m, g.n, g.k, cur_stream());
    if (ok && g.bias) {
        Tensor y = Tensor::view(g.dev, g.c, g.m, g.n, Dtype::FP32);
        Tensor bias = Tensor::view(g.dev, const_cast<void*>(g.bias), g.n, 1, Dtype::FP32);
        ::brotensor::add_row_bias_inplace(y, bias);
    }
    return ok;
}

// (rows, cols) contiguous -> (cols, kp) with rows zero-padded to kp.
Tensor k_minor(Device dev, const void* src, int rows, int cols, int kp, Dtype dt) {
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(dt));
    Tensor padded;
    if (kp != rows) {
        padded = Tensor::zeros_on(dev, kp, cols, dt);
        gpu::copy_bytes(dev, padded.data, src, static_cast<std::size_t>(rows) * cols * es);
    } else {
        padded = Tensor::view(dev, const_cast<void*>(src), rows, cols, dt);
    }
    Tensor out = Tensor::empty_on(dev, cols, kp, dt);
    ::brotensor::nchw_to_sequence(padded, 1, kp, cols, 1, out);
    return out;
}

// TN: A stored (k, m), B stored (k, n), both contiguous.
bool tn16(const gpu::Gemm& g) {
    const int kp = (g.k + 7) & ~7;
    Tensor at = k_minor(g.dev, g.a, g.k, g.m, kp, g.da);
    Tensor bt = k_minor(g.dev, g.b, g.k, g.n, kp, g.db);
    const bool f32 = g.dc == Dtype::FP32;
    const int sms = sms_of(g.dev);
    if (g.epi == EPI_STORE) {
        return mma_gemm::launch_mir_gemm_mma_strided(g.da, at.data, kp, bt.data, kp, g.c, g.ldc, f32, 1, g.m, g.n,
                                                     kp, 0, 0, 0, sms);
    }
    Tensor tmp = Tensor::empty_on(g.dev, g.m, g.n, g.dc);
    if (!mma_gemm::launch_mir_gemm_mma_strided(g.da, at.data, kp, bt.data, kp, tmp.data, g.n, f32, 1, g.m, g.n, kp,
                                               0, 0, 0, sms)) {
        return false;
    }
    Tensor c = Tensor::view(g.dev, g.c, g.m, g.n, g.dc);
    gpu::add_inplace(c, tmp);
    return true;
}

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
    c.shared_bytes = 49152;  // without the opt-in dynamic carve-out
    return c;
}

void gemm_entry(const gpu::Gemm& g) {
    if (g.m <= 0 || g.n <= 0 || g.batch <= 0) return;
    if (g.residual) fail(g, "the residual-add epilogue has no CUDA kernel");
    const bool h16 = is16(g.da) && g.db == g.da;
    const bool nt = !g.ta && !g.nb;
    const bool plain = !g.bias && g.epi == EPI_STORE && g.act == 0;
    const bool one = g.batch == 1;

    if (one && nt && g.m <= 8 && g.k > 0 && (!g.bias || g.dc == g.da)) {
        dispatch_mir_gemv(g.a, g.da, g.b, g.db, g.c, g.dc, g.bias, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.epi, g.act);
        return;
    }
    if (h16 && g.k > 0) {
        const bool ld_nt = g.lda == g.k && g.ldb == g.k;
        const int nout = (g.epi == EPI_GEGLU || g.epi == EPI_SWIGLU) ? g.n / 2 : g.n;
        if (one && nt && g.dc == g.da && ld_nt && g.ldc == nout && g.epi <= EPI_SWIGLU) {
            if (g.da == Dtype::FP16 ? nt16<Fp16>(g) : nt16<Bf16>(g)) return;
        }
        if (!one && nt && g.dc == g.da && ld_nt && g.ldc == g.n && g.epi == EPI_STORE && fits_i32(g.sa) &&
            fits_i32(g.sb) && fits_i32(g.sc)) {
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
        if (one && !g.ta && g.nb && plain && g.dc == g.da && g.lda == g.k && g.ldb == g.n && g.ldc == g.n &&
            launch_nn_mma(g.da, g.a, g.b, g.c, g.m, g.n, g.k)) {
            return;
        }
        if (!g.ta && plain && (g.dc == g.da || g.dc == Dtype::FP32)) {
            const bool f32 = g.dc == Dtype::FP32;
            const int sms = sms_of(g.dev);
            const bool ran =
                g.nb ? mma_gemm::launch_mir_gemm_mma_nn_strided(g.da, g.a, g.lda, g.b, g.ldb, g.c, g.ldc, f32,
                                                                g.batch, g.m, g.n, g.k, g.sa, g.sb, g.sc, sms)
                     : mma_gemm::launch_mir_gemm_mma_strided(g.da, g.a, g.lda, g.b, g.ldb, g.c, g.ldc, f32, g.batch,
                                                             g.m, g.n, g.k, g.sa, g.sb, g.sc, sms);
            if (ran) return;
        }
        if (one && g.ta && g.nb && !g.bias && g.act == 0 && (g.epi == EPI_STORE || g.epi == EPI_ACCUM) &&
            (g.dc == g.da || g.dc == Dtype::FP32) && g.lda == g.m && g.ldb == g.n && g.ldc == g.n && g.m >= 16 &&
            g.n >= 16 && g.k >= 16 && (g.m & 7) == 0 && (g.n & 7) == 0 && supports_sm80() && tn16(g)) {
            return;
        }
    }
    if (g.round_a && one && nt && g.da == Dtype::FP32 && is16(g.db) && g.dc == Dtype::FP32 && g.epi == EPI_STORE &&
        g.act == 0 && g.lda == g.k && g.ldb == g.k && g.ldc == g.n && g.k > 0 && rounded_a(g)) {
        return;
    }
    // The bias shares C's dtype, except for 16-bit operands into FP32, where
    // it shares the operands'.
    const Dtype dt_bias = (is16(g.da) && g.dc == Dtype::FP32) ? g.da : g.dc;
    dispatch_mir_gemm_simt(g.a, g.da, g.b, g.db, g.c, g.dc, g.bias, dt_bias, g.batch, g.m, g.n, g.k, g.lda, g.ldb,
                           g.ldc, g.sa, g.sb, g.sc, g.ta, g.nb, g.epi, g.act, g.dev);
}

namespace matmul_rm_internal {

int rm_wmma_grid_ctas(int M, int N) { return cdiv_i(N, 64) * cdiv_i(M, 64); }

bool launch_matmul_rm_wmma(const Fp16* A, const Fp16* B, Fp16* C, int M, int N, int K) {
    return launch_nn_mma(Dtype::FP16, A, B, C, M, N, K);
}

bool launch_matmul_rm_wmma_bf16(const Bf16* A, const Bf16* B, Bf16* C, int M, int N, int K) {
    return launch_nn_mma(Dtype::BF16, A, B, C, M, N, K);
}

}  // namespace matmul_rm_internal

}  // namespace brotensor::detail::cuda
