// Hyper-connection and mixture-of-experts row ops on every GPU backend
// (MirKind::Moe, kernels/mir_moe): the grouped stream norm, the stream mix
// and injection, the PLE gate, the top-k router and the weighted combine.
// Shapes are checked by the public wrappers (src/ops_moe.cpp); the expert
// linear lives with the quantized GEMV (ops_quant.cpp). Storage FP32 / FP16 /
// BF16 where ops/moe.h allows it, FP32 arithmetic.

#include "common.h"
#include "ops.h"
#include "../kernels/mir_moe.h"

#include <algorithm>
#include <cmath>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

std::uint32_t rows_grid(long long rows) {
    return static_cast<std::uint32_t>(std::clamp<long long>(rows, 1, 65535));
}

std::uint32_t ew_grid(long long n) {
    return static_cast<std::uint32_t>(std::clamp<long long>((n + 255) / 256, 1, 65535));
}

MirKey key(std::uint32_t op, Dtype a, Dtype b = Dtype::FP32, Dtype c = Dtype::FP32) {
    return MirKey{MirKind::Moe, op, a, b, 1, c, 0};
}

std::int32_t i32(long long v, const char* op) { return static_cast<std::int32_t>(u32(v, op)); }

void hyper_norm(const Tensor& X, const Tensor& gamma, int D, float eps, Dtype out, Tensor& Y) {
    constexpr const char* op = "hyper_norm";
    Y.device = X.device;
    ensure(Y, X.rows, X.cols, out);
    const long long rg = static_cast<long long>(X.rows) * (X.cols / D);
    if (rg == 0) return;
    launch_args(launch_1d(op, X.device, key(MOE_HNORM, X.dtype, out), rows_grid(rg)),
                {X.data, gamma.data, Y.data}, {i32(rg, op), X.cols / D, D}, {eps});
}

void hyper_mix(const Tensor& U, const Tensor& Hn, int S, Tensor& Y) {
    constexpr const char* op = "hyper_mix";
    const int D = Hn.cols / S;
    Y.device = Hn.device;
    ensure(Y, Hn.rows, D, Hn.dtype);
    const long long n = static_cast<long long>(Hn.rows) * D;
    if (n == 0) return;
    launch_args(launch_1d(op, Hn.device, key(MOE_HMIX, Hn.dtype, Hn.dtype), ew_grid(n)), {U.data, Hn.data, Y.data},
                {Hn.rows, S, D});
}

void hyper_inject(Tensor& H, const Tensor& O, const Tensor& W, int S) {
    constexpr const char* op = "hyper_inject";
    const long long n = static_cast<long long>(H.rows) * H.cols;
    if (n == 0) return;
    u32(n, op);
    launch_args(launch_1d(op, H.device, key(MOE_HINJECT, H.dtype, O.dtype, W.dtype), ew_grid(n)),
                {H.data, O.data, W.data}, {H.rows, S, O.cols, W.cols});
}

void ple_gate(const Tensor& K, const Tensor& Q, const Tensor& V, int S, Tensor& Y) {
    constexpr const char* op = "ple_gate";
    const int D = V.cols;
    Y.device = K.device;
    ensure(Y, K.rows, K.cols, V.dtype);
    const long long rs = static_cast<long long>(K.rows) * S;
    if (rs == 0) return;
    launch_args(launch_1d(op, K.device, key(MOE_PLE_GATE, K.dtype, V.dtype), rows_grid(rs)),
                {K.data, Q.data, V.data, Y.data}, {i32(rs, op), S, D}, {1.0f / std::sqrt(static_cast<float>(D))});
}

void moe_route(const Tensor& logits, int E, int k, bool normalize, Tensor& Idx, Tensor& Wt) {
    constexpr const char* op = "moe_route";
    const bool shared = logits.cols == E + 1;
    const int ko = k + (shared ? 1 : 0);
    Idx.device = logits.device;
    Wt.device = logits.device;
    ensure(Idx, logits.rows, ko, Dtype::INT32);
    ensure(Wt, logits.rows, ko, Dtype::FP32);
    if (logits.rows == 0) return;
    const std::int32_t mode = (normalize ? 1 : 0) | (shared ? 2 : 0);
    launch_args(launch_1d(op, logits.device, key(MOE_ROUTE, Dtype::FP32), rows_grid(logits.rows)),
                {logits.data, Idx.data, Wt.data}, {logits.rows, logits.cols, E, k, mode});
}

void moe_combine(const Tensor& Y, const Tensor& Wt, Tensor& Out, bool accumulate) {
    constexpr const char* op = "moe_combine";
    if (!accumulate) {
        Out.device = Y.device;
        ensure(Out, Wt.rows, Y.cols, Y.dtype);
    }
    const long long n = static_cast<long long>(Wt.rows) * Y.cols;
    if (n == 0) return;
    u32(n, op);
    launch_args(launch_1d(op, Y.device, key(MOE_COMBINE, Y.dtype), ew_grid(n)), {Y.data, Wt.data, Out.data},
                {Wt.rows, Wt.cols, Y.cols, accumulate ? 1 : 0});
}

void qsa_select(const Tensor& Scores, const Tensor& Pos, int ratio, int k, Tensor& Idx) {
    constexpr const char* op = "qsa_select";
    const int ncol = k * ratio + ratio - 1;
    Idx.device = Scores.device;
    ensure(Idx, Scores.rows, ncol, Dtype::INT32);
    if (Scores.rows == 0) return;
    launch_args(launch_1d(op, Scores.device, key(MOE_QSA_SELECT, Dtype::FP32), rows_grid(Scores.rows)),
                {Scores.data, Pos.data, Idx.data}, {Scores.rows, Scores.cols, ratio, k, ncol});
}

void attention_indexed(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& Idx, int nq, int nkv,
                       Tensor& O) {
    constexpr const char* op = "attention_indexed";
    const int hd = Q.cols / nq;
    O.device = Q.device;
    ensure(O, Q.rows, Q.cols, Q.dtype);
    const long long rh = static_cast<long long>(Q.rows) * nq;
    if (rh == 0) return;
    launch_args(launch_1d(op, Q.device, key(MOE_ATTN_INDEXED, Q.dtype), rows_grid(rh)),
                {Q.data, K.data, V.data, Idx.data, O.data}, {i32(Q.rows, op), Idx.cols, nq, nkv, hd, Q.cols, K.cols},
                {1.0f / std::sqrt(static_cast<float>(hd))});
}

void quantize_gguf(const Tensor& X, Dtype q, Tensor& Y) {
    constexpr const char* op = "quantize_gguf";
    Y.device = X.device;
    ensure(Y, X.rows, X.cols, q);
    const long long blocks = static_cast<long long>(X.rows) * (X.cols / (q == Dtype::Q4_K ? 256 : 32));
    if (blocks == 0) return;
    const bool k4 = q == Dtype::Q4_K;
    const long long groups = k4 ? (blocks + kernels::kMoeBlock / 8 - 1) / (kernels::kMoeBlock / 8) : (blocks + 255) / 256;
    launch_args(launch_1d(op, X.device, key(k4 ? MOE_QUANT_Q4K : MOE_QUANT_Q8_0, X.dtype),
                          static_cast<std::uint32_t>(std::clamp<long long>(groups, 1, 65535))),
                {X.data, Y.data}, {i32(blocks, op)});
}

}  // namespace

void fill_vtable_moe(detail::OpsVTable& v) {
    fill(v.quantize_gguf, &quantize_gguf);
    fill(v.qsa_select, &qsa_select);
    fill(v.attention_indexed, &attention_indexed);
    fill(v.hyper_norm, &hyper_norm);
    fill(v.hyper_mix, &hyper_mix);
    fill(v.hyper_inject, &hyper_inject);
    fill(v.ple_gate, &ple_gate);
    fill(v.moe_route, &moe_route);
    fill(v.moe_combine, &moe_combine);
}

}  // namespace brotensor::gpu
