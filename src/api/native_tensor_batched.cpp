// native_tensor_batched.cpp — the "batched" group of bro.tensor, each op
// bound directly onto `bro.tensor` via bronze::embed and delegating to
// include/brotensor/ops/.

#include "api_internal.h"
#include "native_tensor_extra_util.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

int32_t argInt(ev::Value v, int32_t def = 0) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    double d = ev::toDouble(v);
    if (!std::isfinite(d) || d == 0.0) return 0;
    if (d >= -2147483648.0 && d <= 2147483647.0) {
        return static_cast<int32_t>(std::trunc(d));
    }
    double m = std::fmod(std::trunc(d), 4294967296.0);
    if (m >= 2147483648.0) m -= 4294967296.0;
    else if (m < -2147483648.0) m += 4294967296.0;
    return static_cast<int32_t>(m);
}

double argNum(ev::Value v, double def = 0.0) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

// X_BD is (B, W.cols).
void needBatchIn(const char* L, const Tensor* W, const Tensor* X) {
    if (X->cols != W->cols) {
        setError(std::string(L) + ": X_BD must be (B, " + std::to_string(W->cols) +
                 ") to match W's in-dim");
    }
}

// ---- batched forwards ------------------------------------------------------

ev::Value jsLinearForwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "linearForwardBatched";
    Tensor* w = requireTensor(arg(args, 0), L, "W");
    Tensor* b = requireTensor(arg(args, 1), L, "bias");
    Tensor* x = requireTensor(arg(args, 2), L, "X_BD");
    Tensor* y = requireTensor(arg(args, 3), L, "Y_BD");
    needBatchIn(L, w, x);
    needMask(L, b, w->rows, "bias");
    needMask(L, x, 0, "X_BD");
    BROTENSOR_API_TRY
        brotensor::linear_forward_batched(*w, *b, *x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsLinearForwardBatchedFp16(ev::Value, std::span<const ev::Value> args) {
    const char* L = "linearForwardBatchedFp16";
    Tensor* w = requireTensor(arg(args, 0), L, "W");
    Tensor* b = optionalTensor(arg(args, 1), L, "bias");
    Tensor* x = requireTensor(arg(args, 2), L, "X_BD");
    Tensor* y = requireTensor(arg(args, 3), L, "Y_BD");
    needBatchIn(L, w, x);
    needOperands(L, w, {{"X_BD", x, 0}, {"bias", b, w->rows}});
    BROTENSOR_API_TRY
        brotensor::linear_forward_batched_fp16(*w, b, *x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsReluForwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "reluForwardBatched";
    Tensor* x = requireTensor(arg(args, 0), L, "X_BD");
    Tensor* y = requireTensor(arg(args, 1), L, "Y_BD");
    BROTENSOR_API_TRY
        brotensor::relu_forward_batched(*x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsTanhForwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "tanhForwardBatched";
    Tensor* x = requireTensor(arg(args, 0), L, "X_BD");
    Tensor* y = requireTensor(arg(args, 1), L, "Y_BD");
    BROTENSOR_API_TRY
        brotensor::tanh_forward_batched(*x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsAddInplaceBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "addInplaceBatched";
    Tensor* y = requireTensor(arg(args, 0), L, "Y_BD");
    Tensor* x = requireTensor(arg(args, 1), L, "X_BD");
    needPair(L, "X_BD", x, y);
    BROTENSOR_API_TRY
        brotensor::add_inplace_batched(*y, *x);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- batched-training backwards --------------------------------------------

ev::Value jsLinearBackwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "linearBackwardBatched";
    Tensor* w = requireTensor(arg(args, 0), L, "W");
    Tensor* x = requireTensor(arg(args, 1), L, "X_BD");
    Tensor* dy = requireTensor(arg(args, 2), L, "dY_BD");
    Tensor* dx = requireTensor(arg(args, 3), L, "dX_BD");
    Tensor* dw = requireTensor(arg(args, 4), L, "dW");
    Tensor* db = requireTensor(arg(args, 5), L, "dB");
    needBatchIn(L, w, x);
    // dW / dB accumulate — "caller zeros".
    needOperands(L, w, {
        {"X_BD", x, 0},
        {"dY_BD", dy, elems({x->rows, w->rows})},
        {"dW", dw, elems({w->rows, w->cols})},
        {"dB", db, w->rows},
    });
    BROTENSOR_API_TRY
        brotensor::linear_backward_batched(*w, *x, *dy, *dx, *dw, *db);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsReluBackwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "reluBackwardBatched";
    Tensor* x = requireTensor(arg(args, 0), L, "X_BD");
    Tensor* dy = requireTensor(arg(args, 1), L, "dY_BD");
    Tensor* dx = requireTensor(arg(args, 2), L, "dX_BD");
    needPair(L, "dY_BD", dy, x);
    BROTENSOR_API_TRY
        brotensor::relu_backward_batched(*x, *dy, *dx);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsTanhBackwardBatched(ev::Value, std::span<const ev::Value> args) {
    const char* L = "tanhBackwardBatched";
    Tensor* y = requireTensor(arg(args, 0), L, "Y_BD");
    Tensor* dy = requireTensor(arg(args, 1), L, "dY_BD");
    Tensor* dx = requireTensor(arg(args, 2), L, "dX_BD");
    needPair(L, "dY_BD", dy, y);
    BROTENSOR_API_TRY
        brotensor::tanh_backward_batched(*y, *dy, *dx);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- row gather / scatter / top-k ------------------------------------------

ev::Value jsGatherRows(ev::Value, std::span<const ev::Value> args) {
    const char* L = "gatherRows";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* idx = requireTensor(arg(args, 1), L, "Idx");
    Tensor* y = requireTensor(arg(args, 2), L, "Y");
    std::vector<int32_t> vals;
    extra::hostInt32(L, "Idx", idx, idx->size(), vals);
    extra::needIndicesIn(L, "Idx", vals, idx->size(), 0, x->rows);
    BROTENSOR_API_TRY
        Tensor scratch;
        brotensor::gather_rows(*x, extra::int32Operand(*idx, vals, scratch), *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// dY is (M, C) with M = Idx's length; every index names one of dX's R rows.
ev::Value jsScatterRowsAdd(ev::Value, std::span<const ev::Value> args) {
    const char* L = "scatterRowsAdd";
    Tensor* dy = requireTensor(arg(args, 0), L, "dY");
    Tensor* idx = requireTensor(arg(args, 1), L, "Idx");
    int32_t R = argInt(arg(args, 2), 0);
    Tensor* dx = requireTensor(arg(args, 3), L, "dX");
    needNonNegative(L, {R});
    std::vector<int32_t> vals;
    extra::hostInt32(L, "Idx", idx, dy->rows, vals);
    extra::needIndicesIn(L, "Idx", vals, dy->rows, 0, R);
    BROTENSOR_API_TRY
        Tensor scratch;
        brotensor::scatter_rows_add(*dy, extra::int32Operand(*idx, vals, scratch), R, *dx);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsTopKRows(ev::Value, std::span<const ev::Value> args) {
    const char* L = "topKRows";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t k = argInt(arg(args, 1), 1);
    Tensor* vals = requireTensor(arg(args, 2), L, "Vals");
    Tensor* idx = requireTensor(arg(args, 3), L, "Idx");
    BROTENSOR_API_TRY
        brotensor::top_k_rows(*x, k, *vals, *idx);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- batched LayerNorm with training caches --------------------------------

ev::Value jsLayernormForwardBatchedWithCaches(ev::Value, std::span<const ev::Value> args) {
    const char* L = "layernormForwardBatchedWithCaches";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* gamma = requireTensor(arg(args, 1), L, "gamma");
    Tensor* beta = requireTensor(arg(args, 2), L, "beta");
    Tensor* y = requireTensor(arg(args, 3), L, "Y");
    Tensor* xhat = requireTensor(arg(args, 4), L, "Xhat");
    Tensor* mean = requireTensor(arg(args, 5), L, "Mean");
    Tensor* rstd = requireTensor(arg(args, 6), L, "Rstd");
    double eps = argNum(arg(args, 7), 0.00001);
    needOperands(L, x, {{"gamma", gamma, x->cols}, {"beta", beta, x->cols}});
    BROTENSOR_API_TRY
        brotensor::layernorm_forward_batched_with_caches(
            *x, *gamma, *beta, *y, *xhat, *mean, *rstd, static_cast<float>(eps));
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsLayernormBackwardBatchedWithCaches(ev::Value, std::span<const ev::Value> args) {
    const char* L = "layernormBackwardBatchedWithCaches";
    Tensor* dy = requireTensor(arg(args, 0), L, "dY");
    Tensor* xhat = requireTensor(arg(args, 1), L, "Xhat");
    Tensor* gamma = requireTensor(arg(args, 2), L, "gamma");
    Tensor* rstd = requireTensor(arg(args, 3), L, "Rstd");
    Tensor* dx = requireTensor(arg(args, 4), L, "dX");
    Tensor* dGamma = requireTensor(arg(args, 5), L, "dGamma");
    Tensor* dBeta = requireTensor(arg(args, 6), L, "dBeta");
    // dY/Xhat (R,D); gamma, dGamma, dBeta (D,) — the last two accumulate; Rstd (R,1) FP32.
    needPair(L, "Xhat", xhat, dy);
    needOperands(L, dy, {
        {"gamma", gamma, dy->cols},
        {"dGamma", dGamma, dy->cols},
        {"dBeta", dBeta, dy->cols},
    });
    needMask(L, rstd, dy->rows, "Rstd");
    BROTENSOR_API_TRY
        brotensor::layernorm_backward_batched_with_caches(
            *dy, *xhat, *gamma, *rstd, *dx, *dGamma, *dBeta);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

} // namespace

void installTensorBatched(bronze::Value ns) {
    ev::ObjectBuilder b(ns);
    b.def("linearForwardBatched", 4, &jsLinearForwardBatched);
    b.def("linearForwardBatchedFp16", 4, &jsLinearForwardBatchedFp16);
    b.def("reluForwardBatched", 2, &jsReluForwardBatched);
    b.def("tanhForwardBatched", 2, &jsTanhForwardBatched);
    b.def("addInplaceBatched", 2, &jsAddInplaceBatched);
    b.def("linearBackwardBatched", 6, &jsLinearBackwardBatched);
    b.def("reluBackwardBatched", 3, &jsReluBackwardBatched);
    b.def("tanhBackwardBatched", 3, &jsTanhBackwardBatched);
    b.def("gatherRows", 3, &jsGatherRows);
    b.def("scatterRowsAdd", 4, &jsScatterRowsAdd);
    b.def("topKRows", 4, &jsTopKRows);
    b.def("layernormForwardBatchedWithCaches", 8, &jsLayernormForwardBatchedWithCaches);
    b.def("layernormBackwardBatchedWithCaches", 7, &jsLayernormBackwardBatchedWithCaches);
}

} // namespace brotensor::api
