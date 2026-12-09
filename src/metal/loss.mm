// Metal softmax_xent_segment (raw device pointers, so it cannot route through
// a Tensor's device; MirKind::Xent) and mse_scalar. The Tensor loss heads are
// shared in src/gpu/ops_loss.cpp and src/gpu/ops_misc.cpp.

#include "mtl_mir_cache.h"

#include <brotensor/runtime.h>

#import "internal.h"

#include <cstdint>

namespace brotensor::detail::metal {

namespace {

void require_ptr(const void* p, const char* op, const char* name) {
    if (!p) return;
    NSUInteger ofs = 0;
    metal_impl::pool_require(p, ofs, op, name);
}

}  // namespace

float mse_scalar(float pred, float target, float& dPred) {
    const float d = pred - target;
    dPred = d;
    return 0.5f * d * d;
}

float softmax_xent_segment(const float* logits, const float* target,
                           float* probs, float* dLogits, int n,
                           const float* mask) {
    constexpr const char* op = "softmax_xent_segment";
    if (n <= 0) return 0.0f;
    require_ptr(logits, op, "logits");
    require_ptr(target, op, "target");
    require_ptr(probs, op, "probs");
    require_ptr(dLogits, op, "dLogits");
    require_ptr(mask, op, "mask");
    Tensor loss = Tensor::empty_on(Device::Metal, 1, 1, Dtype::FP32);
    const MirKernel mk = mir_kernel(
        {MirKind::Xent, 0u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, static_cast<std::uint8_t>(mask ? 1u : 0u)});
    mir_dispatch_xent(mk, 1u, op, logits, target, mask, nullptr, probs, dLogits, loss.data,
                      1u, static_cast<std::uint32_t>(n), 1u, 1.0f);
    float v = 0.0f;
    loss.copy_to_host_raw(&v, sizeof v);
    return v;
}

}  // namespace brotensor::detail::metal
