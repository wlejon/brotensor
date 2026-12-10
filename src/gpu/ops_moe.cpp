// Hyper-connection and mixture-of-experts row ops on every GPU backend
// (MirKind::Moe, kernels/mir_moe): the grouped stream norm, the stream mix
// and injection, the PLE gate, the top-k router and the weighted combine.
// Shapes are checked by the public wrappers (src/ops_moe.cpp); the expert
// linear lives with the quantized GEMV (ops_quant.cpp). Storage FP32 / FP16 /
// BF16 where ops/moe.h allows it, FP32 arithmetic.

#include "common.h"
#include "ops.h"
#include "quant.h"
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

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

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
    const int hd = Q.cols / nq, grp = nq / nkv;
    const int tile = hd > 0 ? static_cast<int>(kernels::kQsaTileFloats) / (hd + 8) : 0;
    need(op, grp * hd <= static_cast<int>(kernels::kQsaMaxGroupDim) && grp <= static_cast<int>(kernels::kQsaMaxGroup),
         "the query heads sharing a kv head must span at most 2048 values");
    need(op, tile >= 1 && tile <= static_cast<int>(kernels::kQsaMaxTileKeys) &&
                 grp * tile <= static_cast<int>(kernels::kQsaMaxScores),
         "head_dim must be 8 to 3192");
    O.device = Q.device;
    ensure(O, Q.rows, Q.cols, Q.dtype);
    const long long rk = static_cast<long long>(Q.rows) * nkv;
    if (rk == 0) return;
    const bool vec8 = Q.dtype != Dtype::FP32 && hd % 8 == 0 && K.cols % 8 == 0 &&
                      ((addr(K.data) | addr(V.data)) % 16u == 0u);
    launch_args(launch_1d(op, Q.device, key(MOE_ATTN_INDEXED, Q.dtype, vec8 ? Dtype::FP16 : Dtype::FP32), rows_grid(rk)),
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

bool moe_linear_grouped(QuantLinear q, int experts, const Tensor& Idx, const Tensor& X, bool swiglu, Tensor& Y) {
    constexpr const char* op = "moe_linear";
    const QuantFn grouped = quant_grouped_entry(q.dev);
    if (!grouped || experts > static_cast<int>(kernels::kMoePlanMaxExperts) || X.cols != q.k) return false;
    q.x = nullptr;
    if (!grouped(q)) return false;
    const Device dev = X.device;
    const long long pairs = static_cast<long long>(Idx.rows) * Idx.cols;
    const int N = q.rows, out = swiglu ? N / 2 : N;
    const int tiles = static_cast<int>((pairs + kGroupedTileRows - 1) / kGroupedTileRows) + experts;
    const int xdiv = X.rows == pairs ? 1 : Idx.cols;
    Tensor xrow = Tensor::empty_on(dev, i32(pairs, op), 1, Dtype::INT32);
    Tensor inv = Tensor::empty_on(dev, i32(pairs, op), 1, Dtype::INT32);
    Tensor table = Tensor::empty_on(dev, tiles, 3, Dtype::INT32);
    const int segs = static_cast<int>((pairs + kernels::kMoeBlock - 1) / kernels::kMoeBlock);
    Tensor cnt = Tensor::empty_on(dev, segs, experts, Dtype::INT32);
    launch_args(launch_1d(op, dev, key(MOE_PLAN_COUNT, Dtype::INT32), rows_grid(segs)), {Idx.data, cnt.data},
                {i32(pairs, op), experts});
    launch_args(launch_1d(op, dev, key(MOE_PLAN_SCAN, Dtype::INT32), 1), {cnt.data, table.data},
                {segs, experts, kGroupedTileRows, tiles});
    launch_args(launch_1d(op, dev, key(MOE_PLAN_PLACE, Dtype::INT32), rows_grid(segs)),
                {Idx.data, cnt.data, xrow.data, inv.data}, {i32(pairs, op), experts, xdiv});
    Tensor Xs = Tensor::empty_on(dev, i32(pairs, op), X.cols, X.dtype);
    gather_rows(X, xrow, Xs);
    Tensor Ys = Tensor::empty_on(dev, i32(pairs, op), N, X.dtype);
    q.x = Xs.data;
    q.b = i32(pairs, op);
    q.ldx = q.k;
    q.y = Ys.data;
    q.ldy = N;
    q.epi = EPI_STORE;
    q.tile_table = table.data;
    q.tiles = tiles;
    grouped(q);
    launch_args(launch_1d(op, dev, key(MOE_UNSORT, X.dtype), ew_grid(pairs * out)), {Ys.data, inv.data, Y.data},
                {i32(pairs, op), out, N, swiglu ? 1 : 0});
    return true;
}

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
