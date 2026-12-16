// The gated delta rule (Qwen3.5's linear-attention layers) on every GPU
// backend: gated_delta_rule_step (decode) and gated_delta_rule_chunked
// (prefill) share one kernel (MirKind::DeltaRule). The recurrence is
// serial in tokens but every row of a head's (d_v, d_k) state evolves on its
// own, so a 32-lane group per (head, row) keeps that row in registers across
// the whole sequence: the state is read and written once per call whatever L
// is. Contract: FP32 throughout, state (num_heads, d_v * d_k) updated in
// place, O resized to (L, num_heads * d_v).

#include "common.h"
#include "ops.h"

#include <cstdint>
#include <initializer_list>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

void scan(const char* op, const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& a_raw, const Tensor& beta,
          const Tensor& log_A, int H, int dk, int dv, Tensor& state, Tensor& O) {
    for (const Tensor* t : std::initializer_list<const Tensor*>{&Q, &K, &V, &a_raw, &beta, &log_A, &state}) {
        if (t->dtype != Dtype::FP32) fail(op, "Q, K, V, a_raw, beta, log_A and state must be FP32");
    }
    if (H <= 0 || dk <= 0 || dv <= 0) fail(op, "num_heads, d_k, d_v must be positive");
    const std::int64_t qk_cols = static_cast<std::int64_t>(H) * static_cast<std::int64_t>(dk);
    const std::int64_t v_cols = static_cast<std::int64_t>(H) * static_cast<std::int64_t>(dv);
    const std::int64_t state_cols = static_cast<std::int64_t>(dv) * static_cast<std::int64_t>(dk);
    if (static_cast<std::int64_t>(Q.cols) != qk_cols || static_cast<std::int64_t>(K.cols) != qk_cols)
        fail(op, "Q/K cols must equal num_heads * d_k");
    if (static_cast<std::int64_t>(V.cols) != v_cols) fail(op, "V.cols must equal num_heads * d_v");
    if (K.rows != Q.rows || V.rows != Q.rows) fail(op, "Q/K/V row count mismatch");
    if (a_raw.rows != Q.rows || a_raw.cols != H) fail(op, "a_raw must be (L, num_heads)");
    if (beta.rows != Q.rows || beta.cols != H) fail(op, "beta must be (L, num_heads)");
    if (log_A.rows != H || log_A.cols != 1) fail(op, "log_A must be (num_heads, 1)");
    if (state.rows != H || static_cast<std::int64_t>(state.cols) != state_cols)
        fail(op, "state must be (num_heads, d_v*d_k)");
    const int L = Q.rows;
    ensure(O, L, V.cols, Dtype::FP32);
    if (L == 0) return;

    // 32 lanes per row, or the device's narrower subgroup.
    std::uint32_t pin = 0;
    const std::uint32_t lpr = subgroup_lanes(Q.device, 32, pin);
    const std::uint32_t ne = (static_cast<std::uint32_t>(dk) + lpr - 1) / lpr;
    if (ne > 16) fail(op, "d_k is above 16 x the lanes per row (512 at subgroup 32)");
    const std::uint64_t lanes = static_cast<std::uint64_t>(H) * dv * lpr;
    const std::uint64_t groups = (lanes + 255) / 256;
    if (groups > 65535) fail(op, "too many state rows for one dispatch");
    const bool full_dk = static_cast<std::uint32_t>(dk) == ne * lpr;
    const std::uint8_t flags = static_cast<std::uint8_t>(ne | (full_dk ? 0x80u : 0u));
    Launch l = launch_1d(op, Q.device,
                         {MirKind::DeltaRule, lpr, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags},
                         static_cast<std::uint32_t>(groups));
    l.subgroup = pin;
    launch(l, {Q.data, K.data, V.data, a_raw.data, beta.data, log_A.data, state.data, O.data,
               static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(dk),
               static_cast<std::uint32_t>(dv), static_cast<std::uint32_t>(Q.cols),
               static_cast<std::uint32_t>(V.cols)});
}

void gated_delta_rule_chunked(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& a_raw,
                              const Tensor& beta, const Tensor& log_A, int num_heads, int d_k, int d_v,
                              Tensor& state, Tensor& O) {
    scan("gated_delta_rule_chunked", Q, K, V, a_raw, beta, log_A, num_heads, d_k, d_v, state, O);
}

void gated_delta_rule_step(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& a_raw,
                           const Tensor& beta, const Tensor& log_A, int num_heads, int d_k, int d_v, Tensor& state,
                           Tensor& O) {
    scan("gated_delta_rule_step", Q, K, V, a_raw, beta, log_A, num_heads, d_k, d_v, state, O);
}

}  // namespace

void fill_vtable_delta(detail::OpsVTable& v) {
    fill(v.gated_delta_rule_chunked, &gated_delta_rule_chunked);
    fill(v.gated_delta_rule_step, &gated_delta_rule_step);
}

}  // namespace brotensor::gpu
