// CUDA's gpu::conv2d entry: a tensor-core GEMM for a pointwise convolution
// with enough tiles, the shared wmma implicit GEMM (src/gpu/conv_igemm.cpp)
// for FP16 / BF16, the FP32 implicit GEMM (Conv2dIgemmF32) for an ungrouped
// convolution without an activation or accumulation, the shared SIMT
// implicit GEMM for the rest, and for INT8 weights the INT8 implicit GEMM
// (ops_quant_mma.cpp); narrow convolutions fall to the shared direct kernel.
// The convolution ops themselves are src/gpu/ops_conv.cpp.

#include "cu_mir_cache.h"
#include "cuda_driver.h"

#include "../gpu/conv.h"

#include <brotensor/tensor.h>

#include <cstddef>
#include <cstdint>

namespace brotensor {

void* cuda_current_stream();

using detail::cuda::Bf16;
using detail::cuda::Fp16;

namespace detail::cuda::matmul_rm_internal {
bool launch_matmul_rm_wmma(const Fp16* A, const Fp16* B, Fp16* C, int M, int N, int K);
bool launch_matmul_rm_wmma_bf16(const Bf16* A, const Bf16* B, Bf16* C, int M, int N, int K);
int rm_wmma_grid_ctas(int M, int N);
}  // namespace detail::cuda::matmul_rm_internal

namespace detail::cuda {

bool conv2d_igemm_f32(const float* X, const float* Wt, const float* bias, float* Y, int N, int Cin, int H, int W,
                      int Cout, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw, int Ho, int Wo,
                      CUstream stream);

bool conv2d_int8w_mma(const gpu::Conv2d& p);  // ops_quant_mma.cpp

bool conv_entry(const gpu::Conv2d& p) {
    if (p.scale) return conv2d_int8w_mma(p);
    const bool plain = p.groups == 1 && p.act == 0 && !p.accum;
    const bool half = p.dt == Dtype::FP16 || p.dt == Dtype::BF16;
    constexpr int kMinGemmCtas = 128;
    if (plain && !p.bias && half && p.kh == 1 && p.kw == 1 && p.ph == 0 && p.pw == 0 && p.sh == 1 && p.sw == 1 &&
        matmul_rm_internal::rm_wmma_grid_ctas(p.cout, p.h * p.wd) >= kMinGemmCtas) {
        const int HW = p.h * p.wd;
        const std::size_t xs = static_cast<std::size_t>(p.cin) * HW, ys = static_cast<std::size_t>(p.cout) * HW;
        bool taken = true;
        for (int n = 0; n < p.n && taken; ++n) {
            if (p.dt == Dtype::FP16) {
                taken = matmul_rm_internal::launch_matmul_rm_wmma(static_cast<const Fp16*>(p.w),
                                                                  static_cast<const Fp16*>(p.x) + n * xs,
                                                                  static_cast<Fp16*>(p.y) + n * ys, p.cout, HW, p.cin);
            } else {
                taken = matmul_rm_internal::launch_matmul_rm_wmma_bf16(static_cast<const Bf16*>(p.w),
                                                                       static_cast<const Bf16*>(p.x) + n * xs,
                                                                       static_cast<Bf16*>(p.y) + n * ys, p.cout, HW,
                                                                       p.cin);
            }
        }
        if (taken) return true;
    }
    if (half && gpu::conv2d_cm(p)) return true;
    if (plain && p.dt == Dtype::FP32 &&
        conv2d_igemm_f32(static_cast<const float*>(p.x), static_cast<const float*>(p.w),
                         static_cast<const float*>(p.bias), static_cast<float*>(p.y), p.n, p.cin, p.h, p.wd, p.cout,
                         p.kh, p.kw, p.sh, p.sw, p.ph, p.pw, p.dh, p.dw, p.ho, p.wo,
                         reinterpret_cast<CUstream>(cuda_current_stream()))) {
        return true;
    }
    return gpu::conv2d_simt(p);
}

}  // namespace detail::cuda
}  // namespace brotensor
