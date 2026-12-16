// ops/moe.h's public entry points: shapes checked once here, then the
// backend's implementation (cpu/moe.cpp, gpu/ops_moe.cpp, gpu/ops_quant.cpp).

#include "brotensor/ops/moe.h"
#include "brotensor/ops/quant.h"

#include <brotensor/detail/dispatch.h>

#include <stdexcept>
#include <string>

namespace brotensor {

namespace {

void need(bool ok, const char* op, const char* what) {
    if (!ok) throw std::runtime_error(std::string("brotensor: ") + op + ": " + what);
}

bool is_float(Dtype dt) { return dt == Dtype::FP32 || dt == Dtype::FP16 || dt == Dtype::BF16; }

}  // namespace

void hyper_norm(const Tensor& X, const Tensor& gamma, int D, float eps, Dtype out, Tensor& Y) {
    constexpr const char* op = "hyper_norm";
    need(D > 0 && X.cols % D == 0, op, "X.cols must be a multiple of D");
    need(gamma.size() == X.cols && gamma.dtype == Dtype::FP32, op, "gamma must be X.cols FP32 elements");
    need(is_float(X.dtype) && is_float(out), op, "X and out must be FP32, FP16 or BF16");
    const auto& v = detail::dispatch(X, gamma, Y);
    if (!v.hyper_norm) detail::throw_not_implemented(op, X.device);
    detail::adopt_output(Y, X.device);
    v.hyper_norm(X, gamma, D, eps, out, Y);
}

void hyper_mix(const Tensor& U, const Tensor& Hn, int S, Tensor& Y) {
    constexpr const char* op = "hyper_mix";
    need(S > 0 && Hn.cols % S == 0, op, "Hn.cols must be a multiple of S");
    need(U.rows == Hn.rows && U.cols == Hn.cols && U.dtype == Hn.dtype, op, "U must match Hn");
    need(is_float(Hn.dtype), op, "Hn must be FP32, FP16 or BF16");
    const auto& v = detail::dispatch(U, Hn, Y);
    if (!v.hyper_mix) detail::throw_not_implemented(op, U.device);
    detail::adopt_output(Y, U.device);
    v.hyper_mix(U, Hn, S, Y);
}

void hyper_inject(Tensor& H, const Tensor& O, const Tensor& W, int S) {
    constexpr const char* op = "hyper_inject";
    need(S > 0 && static_cast<int64_t>(H.cols) == static_cast<int64_t>(S) * O.cols && H.rows == O.rows, op, "H must be (R, S * O.cols)");
    need(W.rows == H.rows && W.cols >= S, op, "W must be (R, >= S)");
    need(is_float(H.dtype) && is_float(O.dtype) && is_float(W.dtype), op, "H, O, W must be FP32, FP16 or BF16");
    const auto& v = detail::dispatch(H, O, W);
    if (!v.hyper_inject) detail::throw_not_implemented(op, H.device);
    v.hyper_inject(H, O, W, S);
}

void ple_gate(const Tensor& K, const Tensor& Q, const Tensor& V, int S, Tensor& Y) {
    constexpr const char* op = "ple_gate";
    need(S > 0 && static_cast<int64_t>(K.cols) == static_cast<int64_t>(S) * V.cols && K.rows == V.rows, op, "K must be (R, S * V.cols)");
    need(Q.rows == K.rows && Q.cols == K.cols && Q.dtype == K.dtype, op, "Q must match K");
    need(is_float(K.dtype) && is_float(V.dtype), op, "K, Q, V must be FP32, FP16 or BF16");
    const auto& v = detail::dispatch(K, Q, V, Y);
    if (!v.ple_gate) detail::throw_not_implemented(op, K.device);
    detail::adopt_output(Y, K.device);
    v.ple_gate(K, Q, V, S, Y);
}

void moe_route(const Tensor& logits, int E, int k, bool normalize, Tensor& Idx, Tensor& Wt) {
    constexpr const char* op = "moe_route";
    need(logits.dtype == Dtype::FP32, op, "logits must be FP32");
    need(E > 0 && (logits.cols == E || logits.cols == E + 1), op, "logits must be (R, E) or (R, E + 1)");
    need(k >= 1 && k <= E && k <= 16, op, "k must be in [1, min(E, 16)]");
    const auto& v = detail::dispatch(logits, Idx, Wt);
    if (!v.moe_route) detail::throw_not_implemented(op, logits.device);
    detail::adopt_output(Idx, logits.device);
    detail::adopt_output(Wt, logits.device);
    v.moe_route(logits, E, k, normalize, Idx, Wt);
}

void moe_linear(const Tensor& W, int experts, const Tensor& Idx, const Tensor& X, bool swiglu, Tensor& Y) {
    constexpr const char* op = "moe_linear";
    need(experts > 0 && W.rows % experts == 0, op, "W.rows must be a multiple of experts");
    const int N = W.rows / experts;
    need(!swiglu || N % 2 == 0, op, "a SwiGLU expert needs an even number of rows");
    need(Idx.dtype == Dtype::INT32, op, "Idx must be INT32");
    const long long pairs = static_cast<long long>(Idx.rows) * Idx.cols;
    need(X.cols == W.cols, op, "X.cols must equal W.cols");
    need(X.rows == Idx.rows || X.rows == pairs, op, "X must have Idx.rows or Idx.rows * Idx.cols rows");
    const auto& v = detail::dispatch(W, Idx, X, Y);
    if (!v.moe_linear) detail::throw_not_implemented(op, X.device);
    detail::adopt_output(Y, X.device);
    v.moe_linear(W, experts, Idx, X, swiglu, Y);
}

void moe_combine(const Tensor& Y, const Tensor& Wt, Tensor& Out, bool accumulate) {
    constexpr const char* op = "moe_combine";
    need(Wt.dtype == Dtype::FP32, op, "Wt must be FP32");
    need(static_cast<long long>(Wt.rows) * Wt.cols == Y.rows, op, "Y must have Wt.rows * Wt.cols rows");
    need(is_float(Y.dtype), op, "Y must be FP32, FP16 or BF16");
    if (accumulate) need(Out.rows == Wt.rows && Out.cols == Y.cols && Out.dtype == Y.dtype, op, "Out must be (R, D)");
    const auto& v = detail::dispatch(Y, Wt, Out);
    if (!v.moe_combine) detail::throw_not_implemented(op, Y.device);
    detail::adopt_output(Out, Y.device);
    v.moe_combine(Y, Wt, Out, accumulate);
}

void quantize_gguf(const Tensor& X, Dtype q, Tensor& Y) {
    constexpr const char* op = "quantize_gguf";
    need(q == Dtype::Q4_K || q == Dtype::Q8_0, op, "q must be Q4_K or Q8_0");
    need(X.cols % (q == Dtype::Q4_K ? 256 : 32) == 0, op, "cols must be whole blocks");
    need(is_float(X.dtype), op, "X must be FP32, FP16 or BF16");
    const auto& v = detail::dispatch(X, Y);
    if (!v.quantize_gguf) detail::throw_not_implemented(op, X.device);
    detail::adopt_output(Y, X.device);
    v.quantize_gguf(X, q, Y);
}

void qsa_select(const Tensor& Scores, const Tensor& Pos, int ratio, int k, Tensor& Idx) {
    constexpr const char* op = "qsa_select";
    need(Scores.dtype == Dtype::FP32, op, "Scores must be FP32");
    need(Pos.dtype == Dtype::INT32 && Pos.size() >= 1, op, "Pos must hold an INT32 position");
    need(ratio >= 1 && k >= 1, op, "ratio and k must be positive");
    const auto& v = detail::dispatch(Scores, Pos, Idx);
    if (!v.qsa_select) detail::throw_not_implemented(op, Scores.device);
    detail::adopt_output(Idx, Scores.device);
    v.qsa_select(Scores, Pos, ratio, k, Idx);
}

void attention_indexed(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& Idx, int nq, int nkv,
                       Tensor& O) {
    constexpr const char* op = "attention_indexed";
    need(nq > 0 && nkv > 0 && nq % nkv == 0 && Q.cols % nq == 0, op, "nq must be a multiple of nkv dividing Q.cols");
    const int hd = Q.cols / nq;
    need(K.cols == nkv * hd && V.cols == K.cols && V.rows == K.rows, op, "K and V must be (rows, nkv * hd)");
    need(K.dtype == Q.dtype && V.dtype == Q.dtype && is_float(Q.dtype), op, "Q, K, V must share a float dtype");
    need(Idx.dtype == Dtype::INT32 && Idx.rows == Q.rows, op, "Idx must be (Q.rows, n) INT32");
    need(Idx.cols >= 1, op, "Idx must list a row per query");
    const auto& v = detail::dispatch(Q, K, V, Idx, O);
    if (!v.attention_indexed) detail::throw_not_implemented(op, Q.device);
    detail::adopt_output(O, Q.device);
    v.attention_indexed(Q, K, V, Idx, nq, nkv, O);
}

}  // namespace brotensor
