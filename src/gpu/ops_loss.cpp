// Loss heads and their scatter-add gradients on every GPU backend.
//
// softmax_xent, softmax_xent_fused (one segment; the loss is returned to the
// host, which syncs), softmax_xent_fused_batched (per-row heads from a device
// offset table, a loss per row) and bce_with_logits_fused_batched: FP32,
// MirKind::Xent, one workgroup per row.
//
// scatter_rows_add (dX = 0, dX[Idx[m], :] += dY[m, :]) and
// embedding_lookup_backward (dTable[idx[b], :] += dOut[b, :]) are
// deterministic (MirKind::ScatterAdd): (row, m) pairs are bitonic-sorted on
// the device, then each destination row sums its run in increasing m in FP32
// with one rounding into the output dtype. Out-of-range indices are skipped.

#include "common.h"
#include "ops.h"

#include <algorithm>
#include <utility>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

// ─── scatter-add ────────────────────────────────────────────────────────────

void scatter_add(const char* op, Device dev, const void* idx, int M, int R, int C, const void* src, void* dst,
                 Dtype dt) {
    if (M <= 0 || R <= 0 || C <= 0) return;
    if (static_cast<long long>(R) * C > 0xffffffffLL || static_cast<long long>(M) * C > 0xffffffffLL) {
        fail(op, "tensor too large");
    }
    std::uint32_t P = 1;
    while (P < static_cast<std::uint32_t>(M)) P <<= 1;
    Tensor keys = Tensor::empty_on(dev, static_cast<int>(P), 2, Dtype::FP32);
    Tensor keys2;
    const void* keys_a = keys.data;
    const void* keys_b = nullptr;
    const std::uint32_t m = static_cast<std::uint32_t>(M), r = static_cast<std::uint32_t>(R),
                        c = static_cast<std::uint32_t>(C);
    auto step = [&](std::uint32_t mode, std::uint32_t gx, std::uint32_t gy, std::uint32_t k, std::uint32_t j) {
        Launch l = launch_1d(op, dev, {MirKind::ScatterAdd, mode, dt}, gx);
        l.grid.y = gy;
        launch(l, {idx, keys_a, keys_b, src, dst, m, r, c, P, k, j});
    };

    step(SA_KEYS, kernels::groups_1d(P, 1), 1, 0, 0);
    if (P <= 512) {
        step(SA_LOCAL, 1, 1, 0, 0);
    } else {
        keys2 = Tensor::empty_on(dev, static_cast<int>(P), 2, Dtype::FP32);
        keys_b = keys2.data;
        const std::uint32_t gs = kernels::groups_1d(P, 1);
        for (std::uint32_t k = 2; k <= P; k <<= 1) {
            for (std::uint32_t j = k >> 1; j > 0; j >>= 1) {
                step(SA_STEP, gs, 1, k, j);
                std::swap(keys_a, keys_b);
            }
        }
    }
    step(SA_SUM, static_cast<std::uint32_t>((C + 255) / 256), static_cast<std::uint32_t>(std::min(M, 65535)), 0, 0);
}

void need_float(const Tensor& t, const char* op, const char* what) {
    if (!is_float(t.dtype)) fail(op, std::string(what) + " must be FP32, FP16 or BF16");
}

void scatter_rows_add(const Tensor& dY, const Tensor& Idx, int R, Tensor& dX) {
    constexpr const char* op = "scatter_rows_add";
    need_float(dY, op, "dY");
    if (Idx.dtype != Dtype::INT32) fail(op, "Idx must be INT32");
    if (Idx.cols != 1) fail(op, "Idx must be shaped (M, 1)");
    if (R < 0) fail(op, "R must be >= 0");
    const int M = Idx.rows;
    if (dY.rows != M) fail(op, "dY.rows must equal Idx.rows");
    const int C = dY.cols;
    if (dX.data == nullptr) dX.device = dY.device;
    ensure(dX, R, C, dY.dtype);
    if (R == 0 || C == 0) return;
    dX.zero();
    scatter_add(op, dY.device, Idx.data, M, R, C, dY.data, dX.data, dY.dtype);
}

void embedding_lookup_backward(const Tensor& dOut, const int32_t* d_idx, int B, Tensor& dTable) {
    constexpr const char* op = "embedding_lookup_backward";
    need_float(dTable, op, "dTable");
    if (dOut.dtype != dTable.dtype) fail(op, "dOut/dTable dtype must match");
    const int D = dTable.cols;
    if (B <= 0 || D == 0) return;
    if (dOut.size() < static_cast<long long>(B) * D) fail(op, "dOut is smaller than B x D");
    scatter_add(op, dTable.device, d_idx, B, dTable.rows, D, dOut.data, dTable.data, dTable.dtype);
}

// ─── cross-entropy ──────────────────────────────────────────────────────────

void need_f32(const Tensor& t, const char* op, const char* what) {
    if (t.dtype != Dtype::FP32) fail(op, std::string(what) + " must be FP32");
}

void like(const Tensor& src, Tensor& dst) { ensure(dst, src.rows, src.cols, Dtype::FP32); }

void xent(const char* op, const Tensor& logits, const Tensor& target, const float* mask, const int* off, int rows,
          int n, int heads, Tensor& probs, Tensor& dlog, void* loss, std::uint32_t mode = 0,
          float pos_weight = 1.0f) {
    need_f32(logits, op, "logits");
    need_f32(target, op, "target");
    if (target.size() != logits.size()) fail(op, "target shape");
    const std::uint8_t flags = static_cast<std::uint8_t>((mask ? 1u : 0u) | (off ? 2u : 0u));
    Launch l = launch_1d(op, logits.device, {MirKind::Xent, mode, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags},
                         static_cast<std::uint32_t>(std::min(rows, 65535)));
    launch(l, {logits.data, target.data, mask, off, probs.data, dlog.data, loss, static_cast<std::uint32_t>(rows),
               static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(heads), pos_weight});
}

float single(const char* op, const Tensor& logits, const Tensor& target, const float* mask, Tensor& probs,
             Tensor& dlog) {
    like(logits, probs);
    like(logits, dlog);
    const long long n = logits.size();
    if (n == 0) return 0.0f;
    if (n > 0x7fffffffLL) fail(op, "too large");
    Tensor loss = Tensor::empty_on(logits.device, 1, 1, Dtype::FP32);
    xent(op, logits, target, mask, nullptr, 1, static_cast<int>(n), 1, probs, dlog, loss.data);
    float v = 0.0f;
    loss.copy_to_host_raw(&v, sizeof v);
    return v;
}

float softmax_xent(const Tensor& logits, const Tensor& target, Tensor& probs, Tensor& dLogits, const float* mask) {
    return single("softmax_xent", logits, target, mask, probs, dLogits);
}

float softmax_xent_fused(const Tensor& logits, const Tensor& target, const float* d_mask, Tensor& probs,
                         Tensor& dLogits) {
    return single("softmax_xent_fused", logits, target, d_mask, probs, dLogits);
}

void softmax_xent_fused_batched(const Tensor& logits_BL, const Tensor& target_BL, const float* d_mask_BL,
                                const int* d_head_offsets, int n_heads, Tensor& probs_BL, Tensor& dLogits_BL,
                                Tensor& loss_per_sample) {
    constexpr const char* op = "softmax_xent_fused_batched";
    like(logits_BL, probs_BL);
    like(logits_BL, dLogits_BL);
    ensure(loss_per_sample, logits_BL.rows, 1, Dtype::FP32);
    if (logits_BL.rows == 0 || logits_BL.cols == 0 || n_heads <= 0) return;
    if (!d_head_offsets) fail(op, "d_head_offsets is null");
    xent(op, logits_BL, target_BL, d_mask_BL, d_head_offsets, logits_BL.rows, logits_BL.cols, n_heads, probs_BL,
         dLogits_BL, loss_per_sample.data);
}

// Per-element sigmoid cross-entropy with a positive-class weight (brosoundml
// BC-ResNet training): Xent mode 1, one workgroup per row.
void bce_with_logits_fused_batched(const Tensor& logits_BL, const Tensor& target_BL, const float* d_mask_BL,
                                   float pos_weight, Tensor& probs_BL, Tensor& dLogits_BL, Tensor& loss_per_sample) {
    like(logits_BL, probs_BL);
    like(logits_BL, dLogits_BL);
    ensure(loss_per_sample, logits_BL.rows, 1, Dtype::FP32);
    if (logits_BL.rows == 0 || logits_BL.cols == 0) return;
    xent("bce_with_logits_fused_batched", logits_BL, target_BL, d_mask_BL, nullptr, logits_BL.rows, logits_BL.cols,
         1, probs_BL, dLogits_BL, loss_per_sample.data, 1, pos_weight);
}

}  // namespace

void fill_vtable_loss(detail::OpsVTable& v) {
    fill(v.scatter_rows_add, &scatter_rows_add);
    fill(v.embedding_lookup_backward, &embedding_lookup_backward);
    fill(v.softmax_xent, &softmax_xent);
    fill(v.softmax_xent_fused, &softmax_xent_fused);
    fill(v.softmax_xent_fused_batched, &softmax_xent_fused_batched);
    fill(v.bce_with_logits_fused_batched, &bce_with_logits_fused_batched);
}

}  // namespace brotensor::gpu
