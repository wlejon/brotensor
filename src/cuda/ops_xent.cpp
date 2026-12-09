// CUDA softmax_xent_segment (raw device pointers on the current device, so it
// cannot route through a Tensor's device) and mse_scalar. The Tensor loss
// heads are shared with every GPU backend in src/gpu/ops_loss.cpp.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "detail/cuda_check.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace brotensor::detail::cuda {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

float softmax_xent_segment(const float* logits, const float* target, float* probs, float* dLogits,
                           int n, const float* mask) {
    constexpr const char* op = "softmax_xent_segment";
    if (n <= 0) return 0.0f;
    const ::brotensor::Device dev = ::brotensor::Device::cuda(current_device());
    Tensor loss = Tensor::empty_on(dev, 1, 1, Dtype::FP32);
    const std::uint8_t flags = mask ? 1u : 0u;
    gpu::Launch l;
    l.op = op;
    l.dev = dev;
    l.key = {MirKind::Xent, 0u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags};
    gpu::launch(l, {logits, target, mask, nullptr, probs, dLogits, loss.data, 1u, static_cast<std::uint32_t>(n), 1u,
                    1.0f});
    float v = 0.0f;
    loss.copy_to_host_raw(&v, sizeof v);
    return v;
}

float mse_scalar(float pred, float target, float& dPred) {
    const float d = pred - target;
    dPred = d;
    return 0.5f * d * d;
}

void fill_cuda_vtable_loss_legacy(::brotensor::detail::OpsVTable& v) {
    v.softmax_xent_segment = &softmax_xent_segment;
    v.mse_scalar = &mse_scalar;
}

}  // namespace brotensor::detail::cuda
