// Batched linear forward & backward ops backed by Brass MIR kernels.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "detail/cuda_check.h"
#include "fp16_internal.h"
#include "gemm_mma.h"
#include "ops_gemm_mir.h"
#include "ops_gemm_mma_mir.h"
#include "../vulkan/shaders/op_codes.h"

#include <brotensor/ops/elementwise.h>
#include <brotensor/ops/spatial.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace brotensor {
void* cuda_current_stream();
}

namespace brotensor::detail::cuda {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

void linear_forward_batched(const Tensor& W, const Tensor& bias,
                            const Tensor& X_BD, Tensor& Y_BD) {
    const bool w16 = (W.dtype == Dtype::FP16 || W.dtype == Dtype::BF16);
    if ((W.dtype != Dtype::FP32 && !w16) || X_BD.dtype != Dtype::FP32 ||
        bias.dtype != Dtype::FP32) {
        throw std::runtime_error(
            "linear_forward_batched: X and bias must be FP32, W FP32/FP16/BF16 "
            "(use linear_forward_batched_fp16 for 16-bit activations)");
    }
    const int out_dim = W.rows;
    const int in_dim = W.cols;
    const int B = X_BD.rows;
    if (Y_BD.rows != B || Y_BD.cols != out_dim || Y_BD.dtype != Dtype::FP32) {
        Y_BD.resize(B, out_dim, Dtype::FP32);
    }
    if (B == 0 || out_dim == 0) return;

    const void* bias_p = bias.size() > 0 ? bias.data : nullptr;
    if (B <= 8 && in_dim > 0) {
        dispatch_mir_gemv(X_BD.data, Dtype::FP32, W.data, W.dtype, Y_BD.data, Dtype::FP32,
                          bias_p, B, out_dim, in_dim, in_dim, in_dim, out_dim, 0, 0);
        return;
    }
    // A 16-bit weight against more rows than a GEMV takes: round X to the
    // weight's dtype once and run the tensor-core GEMM (FP32 accumulation,
    // FP32 out) rather than the SIMT kernel widening W element by element.
    if (w16 && in_dim > 0 && (in_dim & 7) == 0 && (out_dim & 7) == 0) {
        Tensor xh;
        ::brotensor::cast(X_BD, xh, W.dtype);
        const auto s = reinterpret_cast<CUstream>(::brotensor::cuda_current_stream());
        const bool ok = W.dtype == Dtype::FP16
            ? mma_gemm::launch_f32out(static_cast<const Fp16*>(xh.data), static_cast<const Fp16*>(W.data),
                                      static_cast<float*>(Y_BD.data), B, out_dim, in_dim, s)
            : mma_gemm::launch_f32out(static_cast<const Bf16*>(xh.data), static_cast<const Bf16*>(W.data),
                                      static_cast<float*>(Y_BD.data), B, out_dim, in_dim, s);
        if (ok) {
            if (bias_p) ::brotensor::add_row_bias_inplace(Y_BD, bias);
            return;
        }
    }
    dispatch_mir_gemm_simt(X_BD.data, Dtype::FP32, W.data, W.dtype, Y_BD.data, Dtype::FP32,
                           bias_p, Dtype::FP32, 1, B, out_dim, in_dim,
                           in_dim, in_dim, out_dim, 0, 0, 0,
                           false, false, 0, 0, W.device);
}

void linear_backward_batched(const Tensor& W, const Tensor& X_BD,
                             const Tensor& dY_BD,
                             Tensor& dX_BD,
                             Tensor& dW, Tensor& dB) {
    if (W.dtype != Dtype::FP16 && W.dtype != Dtype::FP32 && W.dtype != Dtype::BF16) {
        throw std::runtime_error("linear_backward_batched: W must be FP16, BF16, or FP32");
    }
    if (X_BD.dtype != W.dtype || dY_BD.dtype != W.dtype ||
        dW.dtype != W.dtype || dB.dtype != W.dtype) {
        throw std::runtime_error("linear_backward_batched: all tensors must share dtype");
    }
    const Dtype dt = W.dtype;
    const int out_dim = W.rows;
    const int in_dim = W.cols;
    const int B = X_BD.rows;

    if (dX_BD.rows != B || dX_BD.cols != in_dim || dX_BD.dtype != dt) {
        dX_BD.resize(B, in_dim, dt);
    }
    if (B == 0) return;

    if (in_dim > 0 && out_dim > 0) {
        const bool is_16 = (dt == Dtype::FP16 || dt == Dtype::BF16);
        bool dx_done = false;
        bool dw_done = false;
        if (is_16 && supports_sm80() && B >= 16 && in_dim >= 16 && out_dim >= 16 &&
            (in_dim & 7) == 0 && (out_dim & 7) == 0) {
            const int sms = sm_count();
            dx_done = mma_gemm::launch_mir_gemm_mma_nn_strided(
                dt, dY_BD.data, out_dim, W.data, in_dim,
                dX_BD.data, in_dim, /*c_f32=*/false, 1, B, in_dim, out_dim, 0, 0, 0, sms);
            const int B_pad = (B + 7) & ~7;
            Tensor dy_pad, x_pad;
            const auto s = reinterpret_cast<CUstream>(::brotensor::cuda_current_stream());
            if (B_pad != B) {
                dy_pad = Tensor::empty_on(W.device, B_pad, out_dim, dt);
                x_pad  = Tensor::empty_on(W.device, B_pad, in_dim, dt);
                BROTENSOR_CUDA_CHECK(drv::cuMemcpyDtoDAsync(
                    reinterpret_cast<CUdeviceptr>(dy_pad.data), reinterpret_cast<CUdeviceptr>(dY_BD.data), dY_BD.bytes(), s));
                BROTENSOR_CUDA_CHECK(memset_zero_async(
                    static_cast<std::uint8_t*>(dy_pad.data) + dY_BD.bytes(), dy_pad.bytes() - dY_BD.bytes(), s));
                BROTENSOR_CUDA_CHECK(drv::cuMemcpyDtoDAsync(
                    reinterpret_cast<CUdeviceptr>(x_pad.data), reinterpret_cast<CUdeviceptr>(X_BD.data), X_BD.bytes(), s));
                BROTENSOR_CUDA_CHECK(memset_zero_async(
                    static_cast<std::uint8_t*>(x_pad.data) + X_BD.bytes(), x_pad.bytes() - X_BD.bytes(), s));
            }
            const Tensor& dy_src = (B_pad != B) ? dy_pad : dY_BD;
            const Tensor& x_src  = (B_pad != B) ? x_pad  : X_BD;
            Tensor dy_t, x_t;
            ::brotensor::nchw_to_sequence(dy_src, 1, B_pad, out_dim, 1, dy_t);
            ::brotensor::nchw_to_sequence(x_src,  1, B_pad, in_dim,  1, x_t);
            Tensor dw_tmp = Tensor::empty_on(W.device, out_dim, in_dim, dt);
            dw_done = mma_gemm::launch_mir_gemm_mma_strided(
                dt, dy_t.data, B_pad, x_t.data, B_pad,
                dw_tmp.data, in_dim, /*c_f32=*/false, 1, out_dim, in_dim, B_pad, 0, 0, 0, sms);
            if (dw_done) ::brotensor::add_inplace(dW, dw_tmp);
        }
        if (!dx_done) {
            dispatch_mir_gemm_simt(dY_BD.data, dt, W.data, dt, dX_BD.data, dt,
                                   nullptr, dt, 1, B, in_dim, out_dim,
                                   out_dim, in_dim, in_dim, 0, 0, 0,
                                   /*ta=*/false, /*nb=*/true, EPI_STORE, 0, W.device);
        }
        if (!dw_done) {
            dispatch_mir_gemm_simt(dY_BD.data, dt, X_BD.data, dt, dW.data, dt,
                                   nullptr, dt, 1, out_dim, in_dim, B,
                                   out_dim, in_dim, in_dim, 0, 0, 0,
                                   /*ta=*/true, /*nb=*/true, EPI_ACCUM, 0, W.device);
        }
    }

    if (out_dim > 0) {
        const std::uint8_t flags = pack_norm_flags(true, false, false, false, false);
        CUfunction fn = mir_function(
            {MirKind::Norm, std::uint32_t(NORM_COL_SUM), dt, dt, 1, dt, flags});
        const std::uint32_t groups = std::min<std::uint32_t>(
            (static_cast<std::uint32_t>(out_dim) + 31u) / 32u, 65535u);
        mir_dispatch_norm(fn, groups, dY_BD.data, nullptr, dB.data, nullptr, nullptr, nullptr, nullptr,
                          static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(out_dim), 0.0f, 0.0f);
    }
}

void linear_forward_batched_amp(const Tensor& W, const Tensor& bias,
                                const Tensor& X_BD, Dtype compute_dtype,
                                Tensor& Y_BD) {
    if (compute_dtype == Dtype::FP32) {
        linear_forward_batched(W, bias, X_BD, Y_BD);
        return;
    }
    const bool c16 = (compute_dtype == Dtype::BF16 || compute_dtype == Dtype::FP16);
    if (!c16) {
        throw std::runtime_error("linear_forward_batched_amp: compute_dtype must be FP32, BF16, or FP16");
    }
    const int out_dim = W.rows;
    const int in_dim  = W.cols;
    const int B       = X_BD.rows;
    if (supports_sm80() && B >= 16 && in_dim >= 16 && out_dim >= 16 &&
        (in_dim & 7) == 0 && (out_dim & 7) == 0) {
        if (W.dtype == compute_dtype) {
            linear_forward_batched(W, bias, X_BD, Y_BD);
            return;
        }
        Tensor w16;
        ::brotensor::cast(W, w16, compute_dtype);
        linear_forward_batched(w16, bias, X_BD, Y_BD);
        return;
    }
    linear_forward_batched(W, bias, X_BD, Y_BD);
}

void linear_backward_batched_amp(const Tensor& W, const Tensor& X_BD,
                                 const Tensor& dY_BD, Dtype compute_dtype,
                                 Tensor& dX_BD, Tensor& dW, Tensor& dB) {
    if (X_BD.dtype != Dtype::FP32 || dY_BD.dtype != Dtype::FP32 ||
        dW.dtype != Dtype::FP32 || dB.dtype != Dtype::FP32) {
        throw std::runtime_error("linear_backward_batched_amp: X_BD, dY_BD, dW, dB must be FP32");
    }
    const int out_dim = W.rows;
    const int in_dim  = W.cols;
    const int B       = X_BD.rows;
    if (dX_BD.rows != B || dX_BD.cols != in_dim || dX_BD.dtype != Dtype::FP32) {
        dX_BD.resize(B, in_dim, Dtype::FP32);
    }
    if (B == 0) return;

    const bool c16 = (compute_dtype == Dtype::BF16 || compute_dtype == Dtype::FP16);
    const bool use_tc = c16 && supports_sm80() && B >= 16 && in_dim >= 16 && out_dim >= 16 &&
                        (in_dim & 7) == 0 && (out_dim & 7) == 0;
    if (!use_tc) {
        if (W.dtype != Dtype::FP32) {
            Tensor wf;
            ::brotensor::cast(W, wf, Dtype::FP32);
            linear_backward_batched(wf, X_BD, dY_BD, dX_BD, dW, dB);
        } else {
            linear_backward_batched(W, X_BD, dY_BD, dX_BD, dW, dB);
        }
        return;
    }

    Tensor w16_buf, x16, dy16;
    if (W.dtype != compute_dtype) ::brotensor::cast(W, w16_buf, compute_dtype);
    const Tensor& w16 = (W.dtype == compute_dtype) ? W : w16_buf;
    ::brotensor::cast(X_BD,  x16,  compute_dtype);
    ::brotensor::cast(dY_BD, dy16, compute_dtype);

    const int sms = sm_count();
    bool dx_ok = mma_gemm::launch_mir_gemm_mma_nn_strided(
        compute_dtype, dy16.data, out_dim, w16.data, in_dim,
        dX_BD.data, in_dim, /*c_f32=*/true, 1, B, in_dim, out_dim, 0, 0, 0, sms);
    if (!dx_ok) {
        Tensor wf_buf;
        if (W.dtype != Dtype::FP32) ::brotensor::cast(W, wf_buf, Dtype::FP32);
        const Tensor& wf = (W.dtype == Dtype::FP32) ? W : wf_buf;
        dispatch_mir_gemm_simt(dY_BD.data, Dtype::FP32, wf.data, Dtype::FP32, dX_BD.data, Dtype::FP32,
                               nullptr, Dtype::FP32, 1, B, in_dim, out_dim,
                               out_dim, in_dim, in_dim, 0, 0, 0,
                               /*ta=*/false, /*nb=*/true, EPI_STORE, 0, W.device);
    }

    const int B_pad = (B + 7) & ~7;
    Tensor dy_pad, x_pad;
    const auto s = reinterpret_cast<CUstream>(::brotensor::cuda_current_stream());
    if (B_pad != B) {
        dy_pad = Tensor::empty_on(W.device, B_pad, out_dim, compute_dtype);
        x_pad  = Tensor::empty_on(W.device, B_pad, in_dim,  compute_dtype);
        BROTENSOR_CUDA_CHECK(drv::cuMemcpyDtoDAsync(
            reinterpret_cast<CUdeviceptr>(dy_pad.data), reinterpret_cast<CUdeviceptr>(dy16.data), dy16.bytes(), s));
        BROTENSOR_CUDA_CHECK(memset_zero_async(
            static_cast<std::uint8_t*>(dy_pad.data) + dy16.bytes(), dy_pad.bytes() - dy16.bytes(), s));
        BROTENSOR_CUDA_CHECK(drv::cuMemcpyDtoDAsync(
            reinterpret_cast<CUdeviceptr>(x_pad.data), reinterpret_cast<CUdeviceptr>(x16.data), x16.bytes(), s));
        BROTENSOR_CUDA_CHECK(memset_zero_async(
            static_cast<std::uint8_t*>(x_pad.data) + x16.bytes(), x_pad.bytes() - x16.bytes(), s));
    }
    const Tensor& dy_src = (B_pad != B) ? dy_pad : dy16;
    const Tensor& x_src  = (B_pad != B) ? x_pad  : x16;
    Tensor dy_t, x_t;
    ::brotensor::nchw_to_sequence(dy_src, 1, B_pad, out_dim, 1, dy_t);
    ::brotensor::nchw_to_sequence(x_src,  1, B_pad, in_dim,  1, x_t);

    Tensor dw_tmp = Tensor::empty_on(W.device, out_dim, in_dim, Dtype::FP32);
    bool dw_ok = mma_gemm::launch_mir_gemm_mma_strided(
        compute_dtype, dy_t.data, B_pad, x_t.data, B_pad,
        dw_tmp.data, in_dim, /*c_f32=*/true, 1, out_dim, in_dim, B_pad, 0, 0, 0, sms);
    if (dw_ok) {
        ::brotensor::add_inplace(dW, dw_tmp);
    } else {
        dispatch_mir_gemm_simt(dY_BD.data, Dtype::FP32, X_BD.data, Dtype::FP32, dW.data, Dtype::FP32,
                               nullptr, Dtype::FP32, 1, out_dim, in_dim, B,
                               out_dim, in_dim, in_dim, 0, 0, 0,
                               /*ta=*/true, /*nb=*/true, EPI_ACCUM, 0, W.device);
    }

    if (out_dim > 0) {
        const std::uint8_t flags = pack_norm_flags(true, false, false, false, false);
        CUfunction fn = mir_function(
            {MirKind::Norm, std::uint32_t(NORM_COL_SUM), Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags});
        const std::uint32_t groups = std::min<std::uint32_t>(
            (static_cast<std::uint32_t>(out_dim) + 31u) / 32u, 65535u);
        mir_dispatch_norm(fn, groups, dY_BD.data, nullptr, dB.data, nullptr, nullptr, nullptr, nullptr,
                          static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(out_dim), 0.0f, 0.0f);
    }
}

}  // namespace brotensor::detail::cuda
