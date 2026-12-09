// Token selection on every GPU backend: sample_logits / sample_logits_into
// (temperature, top-k, top-p, Philox draw) and the masked-diffusion step
// (masked_diffusion_scores / _commit). Contracts follow the CPU backend
// (src/cpu/sample_logits.cpp, masked_diffusion.cpp): FP32 logits, INT32
// indices, the same Philox / splitmix64 streams, so a draw selects the same
// token as the CPU unless the uniform lands within a few ulp of a
// probability boundary. One workgroup per row (MirKind::SelectSample /
// SelectMd). sample_logits_into reads its base counter on the device and
// advances it there, so it records into a graph without a host round trip.

#include "common.h"
#include "ops.h"
#include "../kernels/mir_select.h"

#include <algorithm>
#include <cmath>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::uint32_t wg_rows(std::uint64_t rows, const char* op) {
    if (rows > 0x7fffffffULL) fail(op, "too many rows");
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(rows, 65535)));
}

std::int32_t lo32(std::uint64_t v) { return static_cast<std::int32_t>(static_cast<std::uint32_t>(v)); }
std::int32_t hi32(std::uint64_t v) { return static_cast<std::int32_t>(static_cast<std::uint32_t>(v >> 32)); }

void check_sampling(const char* op, const Tensor& logits, float temperature, int top_k, float top_p) {
    need(op, logits.dtype == Dtype::FP32, "logits must be FP32");
    need(op, temperature >= 0.0f, "temperature must be >= 0");
    need(op, top_k >= 0, "top_k must be >= 0");
    need(op, top_p >= 0.0f, "top_p must be >= 0");
    need(op, !(logits.rows > 0 && logits.cols == 0), "vocabulary size (logits.cols) must be > 0");
}

void sample(const char* op, const Tensor& logits, float temperature, int top_k, float top_p, std::uint64_t key,
            std::uint64_t counter, const void* counter_ptr, void* scratch, Tensor& indices) {
    const int N = logits.rows, V = logits.cols;
    Tensor tmp;
    if (!scratch && temperature != 0.0f) {
        tmp = Tensor::empty_on(logits.device, N, V, Dtype::FP32);
        scratch = tmp.data;
    }
    launch_args(launch_1d(op, logits.device,
                          MirKey{MirKind::SelectSample, 0, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32,
                                 static_cast<std::uint8_t>(counter_ptr ? 1u : 0u)},
                          wg_rows(static_cast<std::uint64_t>(N), op)),
                {logits.data, scratch, indices.data, counter_ptr},
                {lo32(key), hi32(key), V, lo32(counter), hi32(counter), top_k, N}, {temperature, top_p});
}

void sample_logits(const Tensor& logits, float temperature, int top_k, float top_p, std::uint64_t key,
                   std::uint64_t counter, Tensor& indices) {
    constexpr const char* op = "sample_logits";
    check_sampling(op, logits, temperature, top_k, top_p);
    ensure(indices, logits.rows, 1, Dtype::INT32);
    if (logits.rows == 0) return;
    sample(op, logits, temperature, top_k, top_p, key, counter, nullptr, nullptr, indices);
}

void sample_logits_into(const Tensor& logits, float temperature, int top_k, float top_p, std::uint64_t key,
                        Tensor& counter, Tensor& scratch, Tensor& indices) {
    constexpr const char* op = "sample_logits_into";
    check_sampling(op, logits, temperature, top_k, top_p);
    const int N = logits.rows, V = logits.cols;
    need(op, counter.dtype == Dtype::INT32 && counter.size() >= 1, "counter must be an INT32 tensor with >= 1 element");
    need(op, scratch.dtype == Dtype::FP32 && scratch.size() >= 3LL * N * V,
         "scratch must be FP32 with at least 3*N*V elements");
    need(op, indices.rows == N && indices.cols == 1 && indices.dtype == Dtype::INT32,
         "indices must be a pre-sized (N,1) INT32 tensor");
    if (N == 0) return;
    sample(op, logits, temperature, top_k, top_p, key, 0, counter.data, scratch.data, indices);
    if (temperature != 0.0f) {  // greedy consumes no draws
        launch_args(launch_1d(op, logits.device, MirKey{MirKind::SelectCounter}, 1), {counter.data}, {N});
    }
}

void masked_diffusion_scores(const Tensor& logits, const Tensor& tokens, int T, int C, int V, int mask_id,
                             float guidance_scale, float layer_penalty, float position_temperature,
                             float class_temperature, float class_top_frac, std::uint64_t seed, Tensor& pred,
                             Tensor& scores, Tensor& confidence) {
    constexpr const char* op = "masked_diffusion_scores";
    need(op, logits.dtype == Dtype::FP32, "logits must be FP32");
    need(op, tokens.dtype == Dtype::INT32, "tokens must be INT32");
    need(op, T >= 1 && C >= 1 && V >= 1, "T, C and V must be >= 1");
    need(op, mask_id >= 0 && mask_id < V, "mask_id must be in [0, V)");
    const bool guided = guidance_scale != 0.0f;
    const int R = guided ? 2 * T : T;
    if (logits.rows != R || logits.cols != static_cast<long long>(C) * V) {
        fail(op, "logits must be (" + std::to_string(R) + ", C*V=" + std::to_string(C * V) + ") for T=" +
                     std::to_string(T) + (guided ? " with" : " without") + " guidance");
    }
    need(op, tokens.rows == C && tokens.cols == T, "tokens must be (C, T)");
    ensure(pred, C, T, Dtype::INT32);
    ensure(scores, C, T, Dtype::FP32);
    ensure(confidence, C, T, Dtype::FP32);
    int k_keep = V;
    if (class_temperature > 0.0f) {
        const double kd = std::ceil(static_cast<double>(class_top_frac) * V);
        k_keep = kd < 1.0 ? 1 : (kd > V ? V : static_cast<int>(kd));
    }
    Tensor lp = Tensor::empty_on(logits.device, C * T, V, Dtype::FP32);
    const std::uint8_t flags = static_cast<std::uint8_t>((guided ? 1u : 0u) | (class_temperature > 0.0f ? 2u : 0u) |
                                                         (position_temperature > 0.0f ? 4u : 0u));
    launch_args(launch_1d(op, logits.device,
                          MirKey{MirKind::SelectMd, 0, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags},
                          wg_rows(static_cast<std::uint64_t>(C) * T, op)),
                {logits.data, tokens.data, lp.data, pred.data, scores.data, confidence.data},
                {lo32(seed), hi32(seed), T, C, V, mask_id, k_keep},
                {guidance_scale, layer_penalty, position_temperature, class_temperature});
}

void masked_diffusion_commit(const Tensor& pred, const Tensor& idx, int k, int step, Tensor& tokens,
                             Tensor& unmask_step) {
    constexpr const char* op = "masked_diffusion_commit";
    for (const Tensor* t : {&pred, &idx}) need(op, t->dtype == Dtype::INT32, "pred and idx must be INT32");
    need(op, tokens.dtype == Dtype::INT32 && unmask_step.dtype == Dtype::INT32, "tokens and unmask_step must be INT32");
    need(op, tokens.rows == pred.rows && tokens.cols == pred.cols && unmask_step.rows == pred.rows &&
                 unmask_step.cols == pred.cols,
         "pred, tokens and unmask_step must share one (C, T) shape");
    need(op, k >= 0, "k must be >= 0");
    need(op, k <= idx.size(), "idx must hold at least k entries");
    if (k == 0) return;
    launch_args(launch_1d(op, pred.device, MirKey{MirKind::SelectCommit},
                          kernels::groups_1d(static_cast<std::uint32_t>(k), 1, kernels::kSelectBlock)),
                {pred.data, idx.data, tokens.data, unmask_step.data},
                {k, static_cast<std::int32_t>(pred.size()), step});
}

}  // namespace

void fill_vtable_sampling(detail::OpsVTable& v) {
    fill(v.sample_logits, &sample_logits);
    fill(v.sample_logits_into, &sample_logits_into);
    fill(v.masked_diffusion_scores, &masked_diffusion_scores);
    fill(v.masked_diffusion_commit, &masked_diffusion_commit);
}

}  // namespace brotensor::gpu
