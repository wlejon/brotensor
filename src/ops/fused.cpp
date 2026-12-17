// The fused norm ops. A GPU backend runs each as one MIR kernel (gpu/ops_norm);
// the CPU runs the AVX2 JIT kernels for FP32, otherwise the two separate ops.

#include "brotensor/ops/fused.h"
#include "brotensor/ops.h"
#include "brotensor/tensor.h"

#include <brotensor/detail/dispatch.h>

#include "../cpu/cpu_jit.h"

#include <initializer_list>
#include <stdexcept>

namespace brotensor {

namespace {

void ensure_like(Tensor& out, const Tensor& like) {
    if (out.device != like.device) {
        out = Tensor::empty_on(like.device, like.rows, like.cols, like.dtype);
    } else if (out.rows != like.rows || out.cols != like.cols || out.dtype != like.dtype) {
        out.resize(like.rows, like.cols, like.dtype);
    }
}

bool all_fp32(std::initializer_list<const Tensor*> ts) {
    for (const Tensor* t : ts) {
        if (t->dtype != Dtype::FP32) return false;
    }
    return true;
}

}  // namespace

void fused_residual_rmsnorm(Tensor& h, const Tensor& proj, const Tensor& gamma, float eps, Tensor& out) {
    if (h.device != proj.device || h.device != gamma.device) {
        throw std::runtime_error("fused_residual_rmsnorm: device mismatch between operands");
    }
    if (h.size() != proj.size()) throw std::runtime_error("fused_residual_rmsnorm: h and proj size mismatch");
    const int D = gamma.size();
    if (D <= 0 || h.size() % D != 0) throw std::runtime_error("fused_residual_rmsnorm: invalid hidden dimension");
    ensure_like(out, h);

    const auto& v = detail::dispatch(h, proj, gamma, out);
    if (v.residual_rms_norm_forward) {
        v.residual_rms_norm_forward(h, proj, gamma, eps, out);
        return;
    }
    if (h.device.type == DeviceType::CPU && all_fp32({&h, &proj, &gamma}) && detail::cpu::jit::is_jit_available()) {
        detail::cpu::jit::fused_residual_rmsnorm(static_cast<float*>(h.data), static_cast<const float*>(proj.data),
                                                 static_cast<const float*>(gamma.data), eps,
                                                 static_cast<float*>(out.data), h.size() / D, D);
        return;
    }
    add_inplace(h, proj);
    rms_norm_forward(h, gamma, eps, out);
}

void fused_residual_layernorm(Tensor& x, const Tensor& res, const Tensor& gamma, const Tensor& beta, float eps,
                              Tensor& out) {
    if (x.device != res.device || x.device != gamma.device || x.device != beta.device) {
        throw std::runtime_error("fused_residual_layernorm: device mismatch between operands");
    }
    if (x.size() != res.size()) throw std::runtime_error("fused_residual_layernorm: x and res size mismatch");
    const int D = gamma.size();
    if (D <= 0 || beta.size() != D || x.size() % D != 0) {
        throw std::runtime_error("fused_residual_layernorm: invalid hidden dimension");
    }
    ensure_like(out, x);

    const auto& v = detail::dispatch(x, res, gamma, beta, out);
    if (v.residual_layernorm_forward) {
        v.residual_layernorm_forward(x, res, gamma, beta, eps, out);
        return;
    }
    if (x.device.type == DeviceType::CPU && all_fp32({&x, &res, &gamma, &beta}) &&
        detail::cpu::jit::is_jit_available() && D >= 8) {
        detail::cpu::jit::fused_residual_layernorm(static_cast<float*>(x.data), static_cast<const float*>(res.data),
                                                   static_cast<const float*>(gamma.data),
                                                   static_cast<const float*>(beta.data), eps,
                                                   static_cast<float*>(out.data), x.size() / D, D);
        return;
    }
    add_inplace(x, res);
    layernorm_forward_inference_batched(x, gamma, beta, out, eps);
}

void fused_layernorm_modulate(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Tensor& scale,
                              const Tensor& shift, float eps, Tensor& out) {
    const bool has_g = gamma.size() > 0 && gamma.data != nullptr;
    const bool has_b = beta.size() > 0 && beta.data != nullptr;
    if ((has_g && x.device != gamma.device) || (has_b && x.device != beta.device) ||
        x.device != scale.device || x.device != shift.device) {
        throw std::runtime_error("fused_layernorm_modulate: device mismatch between operands");
    }
    const int D = scale.size();
    if (D <= 0 || (has_g && gamma.size() != D) || (has_b && beta.size() != D) ||
        shift.size() != D || x.size() % D != 0) {
        throw std::runtime_error("fused_layernorm_modulate: dimension mismatch");
    }
    ensure_like(out, x);

    const auto& v = detail::dispatch(x, gamma, beta, scale, shift, out);
    if (v.layernorm_modulate_forward) {
        v.layernorm_modulate_forward(x, gamma, beta, scale, shift, eps, out);
        return;
    }
    if (x.device.type == DeviceType::CPU &&
        (!has_g || gamma.dtype == Dtype::FP32) && (!has_b || beta.dtype == Dtype::FP32) &&
        x.dtype == Dtype::FP32 && scale.dtype == Dtype::FP32 && shift.dtype == Dtype::FP32) {
        detail::cpu::jit::fused_layernorm_modulate(
            static_cast<const float*>(x.data), has_g ? static_cast<const float*>(gamma.data) : nullptr,
            has_b ? static_cast<const float*>(beta.data) : nullptr, static_cast<const float*>(scale.data),
            static_cast<const float*>(shift.data), eps, static_cast<float*>(out.data), x.size() / D, D);
        return;
    }
    Tensor temp = Tensor::empty_on(x.device, x.rows, x.cols, x.dtype);
    layernorm_forward_inference_batched(x, gamma, beta, temp, eps);
    modulate(temp, scale, shift, out);
}

}  // namespace brotensor
