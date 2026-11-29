// Vulkan per-row selection ops next to attention: top_k_rows (an exact rank
// count, any k up to the row length) and segment_softmax_stats (Laya's
// per-segment softmax features). Kernel: shaders/topk_seg.comp. Contracts
// follow the CPU reference (src/cpu/top_k.cpp, packed_encoder.cpp): Vals and
// the stats are FP32, Idx INT32; X may also be FP16 / BF16 here.

#include "detail/kernels.h"
#include "vk_mir_cache.h"
#include "../kernels/select_plan.h"

#include <brotensor/detail/dispatch.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

namespace {

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

}  // namespace

kernels::TopkDispatch topk_dispatch(DeviceCtx& d) {
    return [&d](std::uint32_t mode, Dtype dt, std::uint32_t gx, std::uint32_t gy, const void* x, void* vals,
                void* idx, const void* off, std::uint32_t rows, std::uint32_t cols, std::uint32_t k,
                std::uint32_t nseg) {
        mir_dispatch_topk(d, mir_kernel(d, {MirKind::Topk, mode, dt}), gx, gy, addr(x), addr(vals), addr(idx),
                          addr(off), rows, cols, k, nseg);
    };
}

void top_k_rows(const Tensor& X, int k, Tensor& Vals, Tensor& Idx) {
    constexpr const char* op = "top_k_rows";
    dt_code(X.dtype, op);
    const int R = X.rows, C = X.cols;
    if (k < 1) fail(op, "k must be >= 1");
    if (k > C) fail(op, "k must be <= C (per-row length)");
    if (Vals.rows != R || Vals.cols != k || Vals.dtype != Dtype::FP32) Vals.resize(R, k, Dtype::FP32);
    if (Idx.rows != R || Idx.cols != k || Idx.dtype != Dtype::INT32) Idx.resize(R, k, Dtype::INT32);
    if (R == 0) return;
    kernels::plan_top_k_rows(X, k, Vals, Idx, topk_dispatch(device_of(X)));
}

void segment_softmax_stats(const Tensor& logits, const Tensor& seg_offsets, Tensor& out) {
    constexpr const char* op = "segment_softmax_stats";
    dt_code(logits.dtype, op);
    if (seg_offsets.dtype != Dtype::INT32 || seg_offsets.rows < 1) fail(op, "seg_offsets must be (S+1, 1) INT32");
    const int S = seg_offsets.rows - 1;
    // In the logits' dtype, as CUDA (the CPU reference is FP32-only).
    if (out.rows != S || out.cols != 4 || out.dtype != logits.dtype) out.resize(S, 4, logits.dtype);
    if (S == 0) return;
    // Offsets are device data: the kernel clamps them to the logits (the CPU
    // reference throws on a bad table instead).
    DeviceCtx& d = device_of(logits);
    const MirKernel mk = mir_kernel(d, {MirKind::Topk, 1u, logits.dtype});
    const long long total = logits.size();
    if (total > 0x7fffffffLL) fail(op, "logits too large");
    mir_dispatch_topk(d, mk, static_cast<std::uint32_t>(std::min(S, 65535)), 1u,
                      addr(logits.data), addr(out.data), 0, addr(seg_offsets.data), 0,
                      static_cast<std::uint32_t>(total), 0, static_cast<std::uint32_t>(S));
}

void fill_vulkan_vtable_topk(::brotensor::detail::OpsVTable& v) {
    v.top_k_rows = &top_k_rows;
    v.segment_softmax_stats = &segment_softmax_stats;
}

}  // namespace brotensor::detail::vulkan
