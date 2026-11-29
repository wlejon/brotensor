// Pure C++ Brass MIR dispatcher for FP32 implicit-GEMM conv2d and conv_transpose2d,
// replacing src/cuda/conv2d_igemm_f32.cu.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "cuda_profile.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace brotensor::detail::cuda {

void* cuda_alloc(std::size_t bytes);
void  cuda_free(void* ptr);

namespace {

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

std::uint32_t grid1d_blocks(long long n, int block) {
    long long b = (n + block - 1) / block;
    if (b > 65535LL * 32) b = 65535LL * 32;
    return static_cast<std::uint32_t>(b < 1 ? 1 : b);
}

// The profiler's work for an implicit-GEMM conv (gemm: X is (M, K)): 2 M Cout
// K flops, and X, Wt and Y each crossing DRAM once.
void note_igemm_work(long long M, long long K, int Cout, int Cin, int H, int W, int HWo, bool gemm, bool tc) {
    if (!prof::active()) return;
    const double x = gemm ? static_cast<double>(M) * K
                          : static_cast<double>(M / (HWo > 0 ? HWo : 1)) * Cin * H * W;
    const double bytes = 4.0 * (x + static_cast<double>(Cout) * K + static_cast<double>(M) * Cout);
    prof::work(2.0 * static_cast<double>(M) * Cout * K, bytes, tc);
}

// The split-K fold: reads the splits - 1 partial sums and Y, writes Y.
void note_fold_work(long long n_out, long long splits) {
    prof::work(static_cast<double>(n_out) * (splits - 1), 4.0 * static_cast<double>(n_out) * (splits + 1), false);
}

// Compute-bound FP32 convs and GEMMs (the 1x1 conv of H = W = 1) go to the
// tensor cores, products accumulating in FP32. Convs round operands to FP16
// as they are staged (the precision cuDNN's default TF32 convolutions keep;
// they are MMA-bound, and three MMAs cost Kokoro 40% of its time). GEMMs
// split each operand into BF16 hi + lo (split): FP32's range and ~17 bits,
// nearly free there, since a GEMM this path takes is bound by occupancy.
// False when the shape is too small to gain or does not fit the grid.
bool launch_igemm_mma(const float* X, const float* Wt, const float* bias, float* Y, int Cin, int H,
                      int W, int Cout, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw,
                      int Ho, int Wo, long long M, long long K, bool gemm, bool split) {
    const long long n_out = M * Cout;
    if (!supports_sm80() || Cout < 16 || M * Cout * K < (1LL << 24) || n_out >= 65535LL * 32 * 256) {
        return false;
    }
    const long long sms = sm_count();
    const int cfg = ((M + 127) / 128) * ((Cout + 63) / 64) >= 2 * sms ? 1 : 0;
    const long long bm = cfg == 1 ? 128 : 64;
    const long long gx = (M + bm - 1) / bm;
    const long long gy = (Cout + 63) / 64;
    if (gx > 0x7fffffffLL || gy > 65535) return false;
    const long long slots = sms * (cfg == 1 ? 2 : 3);
    long long splits = 1;
    if (gx * gy < slots) splits = std::clamp(std::min((slots + gx * gy - 1) / (gx * gy), K / 256), 1LL, 16LL);
    const long long kz = ((K + splits - 1) / splits + 31) / 32 * 32;
    splits = (K + kz - 1) / kz;
    float* part = splits > 1
        ? static_cast<float*>(cuda_alloc(static_cast<std::size_t>((splits - 1) * n_out) * sizeof(float)))
        : nullptr;
    const bool aligned_k4 = (K % 4 == 0) && (addr(Wt) % 16u == 0u) && (!gemm || addr(X) % 16u == 0u);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (bias != nullptr ? 1u : 0u) | (aligned_k4 ? 2u : 0u) | (cfg == 1 ? 8u : 0u) | (gemm ? 16u : 0u) |
        (split ? 32u : 0u));
    CUfunction fn = mir_function({MirKind::Conv2dIgemmF32, 1u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags});
    const std::uintptr_t ptrs[] = {addr(X), addr(Wt), addr(bias), addr(Y), addr(part)};
    const std::int32_t ints[] = {
        Cin, H, W, Cout, kH, kW, sh, sw, ph, pw, dh, dw, Ho, Wo,
        static_cast<int>(M), static_cast<int>(K), kH * kW, Ho * Wo,
        static_cast<int>(kz), static_cast<int>(splits > 1 ? n_out : 0)};
    note_igemm_work(M, K, Cout, Cin, H, W, Ho * Wo, gemm, true);
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy),
                         static_cast<std::uint32_t>(splits), cfg == 1 ? 256u : 128u, ptrs, ints, {});
    if (part) {
        CUfunction ffn = mir_function({MirKind::ConvAux, 7u, Dtype::FP32});
        const std::uintptr_t fptrs[] = {addr(part), addr(Y)};
        const std::int32_t fints[] = {static_cast<int>(n_out), static_cast<int>(splits - 1)};
        note_fold_work(n_out, splits);
        mir_dispatch_args_3d(ffn, grid1d_blocks(n_out, 256), 1u, 1u, 256u, fptrs, fints, {});
        cuda_free(part);
    }
    return true;
}

}  // namespace

bool gemm_f32_nt_mma(const float* A, const float* W, const float* bias, float* C, int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (static_cast<long long>(m) * k >= 0x7fffffffLL) return false;
    return launch_igemm_mma(A, W, bias, C, k, 1, 1, n, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, m, k, true, true);
}

bool conv2d_igemm_f32(const float* X, const float* Wt, const float* bias, float* Y, int N,
                      int Cin, int H, int W, int Cout, int kH, int kW, int sh, int sw, int ph,
                      int pw, int dh, int dw, int Ho, int Wo, CUstream /*stream*/) {
    const long long M = static_cast<long long>(N) * Ho * Wo;
    const long long K = static_cast<long long>(Cin) * kH * kW;
    if (M <= 0 || K <= 0 || M > 0x7fffffffLL || K > 0x7fffffffLL) return false;
    if (static_cast<long long>(N) * Cin * H * W > 0x7fffffffLL * 4LL) return false;
    const int HWo = Ho * Wo;
    const bool vec_store = (HWo % 4 == 0) && (addr(Y) % 16u == 0u);
    const bool idx32 = static_cast<long long>(N) * Cin * H * W < 0x7fffffffLL;
    const long long n_out = static_cast<long long>(N) * Cout * HWo;

    if (idx32 && launch_igemm_mma(X, Wt, bias, Y, Cin, H, W, Cout, kH, kW, sh, sw, ph, pw, dh, dw,
                                  Ho, Wo, M, K, false, false)) {
        return true;
    }
    const long long gx = (M + 127) / 128;
    const long long gy = (Cout + 63) / 64;
    if (gx > 0x7fffffffLL || gy > 65535) return false;

    // Split K when the grid leaves SMs idle (two blocks fit an SM), keeping
    // at least 8 K tiles a split. Split 0 writes Y; the rest go to a
    // workspace the fold adds into Y.
    const long long slots = 2LL * sm_count();
    long long splits = 1;
    if (gx * gy < slots && n_out < 65535LL * 32 * 256) {  // the fold's grid is not strided
        splits = std::min((slots + gx * gy - 1) / (gx * gy), K / 128);
        splits = std::clamp(splits, 1LL, 16LL);
    }
    long long kz = ((K + splits - 1) / splits + 15) / 16 * 16;
    splits = (K + kz - 1) / kz;
    float* part = splits > 1
        ? static_cast<float*>(cuda_alloc(static_cast<std::size_t>((splits - 1) * n_out) * sizeof(float)))
        : nullptr;

    const std::uint8_t flags = static_cast<std::uint8_t>(
        (bias != nullptr ? 1u : 0u) | (vec_store ? 2u : 0u) | (idx32 ? 4u : 0u));
    CUfunction fn = mir_function(
        {MirKind::Conv2dIgemmF32, 0u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags});
    const std::uintptr_t ptrs[] = {addr(X), addr(Wt), addr(bias), addr(Y), addr(part)};
    const std::int32_t ints[] = {
        Cin, H, W, Cout, kH, kW, sh, sw, ph, pw, dh, dw, Ho, Wo,
        static_cast<int>(M), static_cast<int>(K), kH * kW, HWo,
        static_cast<int>(kz), static_cast<int>(splits > 1 ? n_out : 0)};
    note_igemm_work(M, K, Cout, Cin, H, W, HWo, false, false);
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy),
                         static_cast<std::uint32_t>(splits), 256u, ptrs, ints, {});
    if (part) {
        CUfunction ffn = mir_function({MirKind::ConvAux, 7u, Dtype::FP32});
        const std::uintptr_t fptrs[] = {addr(part), addr(Y)};
        const std::int32_t fints[] = {static_cast<int>(n_out), static_cast<int>(splits - 1)};
        note_fold_work(n_out, splits);
        mir_dispatch_args_3d(ffn, grid1d_blocks(n_out, 256), 1u, 1u, 256u, fptrs, fints, {});
        cuda_free(part);
    }
    return true;
}

bool conv_transpose2d_f32_gemm(const float* X, const float* Wt, const float* bias, float* Y,
                               int N, int Cin, int H, int W, int Cout, int kH, int kW, int sh,
                               int sw, int ph, int pw, int dh, int dw, int Ho, int Wo,
                               CUstream stream) {
    const long long R = static_cast<long long>(Cout) * kH * kW;
    if (R > 0x7fffffffLL || static_cast<long long>(N) * R * H * W > 0x7fffffffLL * 4LL) return false;
    float* wT = static_cast<float*>(cuda_alloc(static_cast<std::size_t>(R) * Cin * sizeof(float)));
    float* cols = static_cast<float*>(cuda_alloc(static_cast<std::size_t>(N) * R * H * W * sizeof(float)));

    {
        const std::uint32_t r = static_cast<std::uint32_t>(Cin);
        const std::uint32_t c = static_cast<std::uint32_t>(R);
        const std::uint32_t gx = (std::max)((c + 31u) / 32u, 1u);
        const std::uint32_t gy = std::clamp((r + 31u) / 32u, 1u, 65535u);
        CUfunction tfn = mir_function({MirKind::Transpose, 4u});
        mir_dispatch_transpose(tfn, gx, gy, 1u, Wt, wT, 1u, r, c);
    }

    const bool ok = conv2d_igemm_f32(X, wT, nullptr, cols, N, Cin, H, W, static_cast<int>(R), 1, 1,
                                     1, 1, 0, 0, 1, 1, H, W, stream);
    if (ok) {
        const long long total = static_cast<long long>(N) * Cout * Ho * Wo;
        const bool idx32 = total <= 0x7fffffffLL && static_cast<long long>(N) * R * H * W <= 0x7fffffffLL;
        CUfunction cfn = mir_function(
            {MirKind::ConvAux, 4u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32,
             static_cast<std::uint8_t>((bias != nullptr ? 1u : 0u) | (idx32 ? 2u : 0u))});
        const std::uintptr_t ptrs[] = {addr(cols), addr(bias), addr(Y)};
        const std::int32_t ints[] = {N, Cout, H, W, kH, kW, sh, sw, ph, pw, dh, dw, Ho, Wo};
        mir_dispatch_args_3d(cfn, grid1d_blocks(total, 256), 1u, 1u, 256u, ptrs, ints, {});
    }
    cuda_free(cols);
    cuda_free(wT);
    return ok;
}

}  // namespace brotensor::detail::cuda
