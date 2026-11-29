#include "api_internal.h"
#include "brotensor/detail/dispatch.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using Value = bronze::Value;
using brotensor::Tensor;

template <class Op>
void unary(const char* L, GpuTensorHandle* x, GpuTensorHandle* y, Op op) {
    Tensor* xt = &x->tensor;
    Tensor* yt = &y->tensor;
    BROTENSOR_API_TRY
        op(*xt, *yt);
    BROTENSOR_API_CATCH(L)
}

template <class Op>
void unaryBackward(const char* L, GpuTensorHandle* a, GpuTensorHandle* dY, GpuTensorHandle* dX, Op op) {
    Tensor* at = &a->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dxt = &dX->tensor;
    needPair(L, "dY", dyt, at);
    BROTENSOR_API_TRY
        op(*at, *dyt, *dxt);
    BROTENSOR_API_CATCH(L)
}

void needGatedInput(const char* L, const Tensor* xt) {
    if (xt->cols % 2 != 0) {
        setError(std::string(L) + ": X must be (B, 2*D) — an even column count");
    }
}

template <class Op>
void gatedForward(const char* L, GpuTensorHandle* X, GpuTensorHandle* Y, Op op) {
    Tensor* xt = &X->tensor;
    Tensor* yt = &Y->tensor;
    needGatedInput(L, xt);
    BROTENSOR_API_TRY
        op(*xt, *yt);
    BROTENSOR_API_CATCH(L)
}

template <class Op>
void gatedBackward(const char* L, GpuTensorHandle* X, GpuTensorHandle* dY, GpuTensorHandle* dX, Op op) {
    Tensor* xt = &X->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dxt = &dX->tensor;
    needGatedInput(L, xt);
    needElems(L, "dY", dyt, elems({xt->rows, xt->cols / 2}));
    needSameDtype(L, "dY", dyt, xt);
    BROTENSOR_API_TRY
        op(*xt, *dyt, *dxt);
    BROTENSOR_API_CATCH(L)
}

template <class Op>
void nchwMap(const char* L, GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W,
             GpuTensorHandle* Y, Op op) {
    Tensor* xt = &X->tensor;
    Tensor* yt = &Y->tensor;
    needElems(L, "X", xt, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        op(*xt, *yt);
    BROTENSOR_API_CATCH(L)
}

void needEvenPlane(const char* L, int32_t H, int32_t W) {
    if (H % 2 != 0 || W % 2 != 0) {
        setError(std::string(L) + ": H and W must be even");
    }
}

int32_t optIntOrDefault(std::span<const Value> args, size_t idx, int32_t def, bool zeroIsDefault) {
    if (idx >= args.size() || ev::isUndefined(arg(args, idx)) || ev::isNull(arg(args, idx))) return def;
    double d = ev::toDouble(arg(args, idx));
    int32_t v = std::isfinite(d) ? static_cast<int32_t>(static_cast<int64_t>(d)) : 0;
    return (zeroIsDefault && v == 0) ? def : v;
}

// ---- linear / activations / elementwise / matmul ---------------------------

void opLinearForward(GpuTensorHandle* W, GpuTensorHandle* b, GpuTensorHandle* x, GpuTensorHandle* y) {
    const char* L = "linearForward";
    Tensor* wt = &W->tensor;
    Tensor* bt = &b->tensor;
    Tensor* xt = &x->tensor;
    Tensor* yt = &y->tensor;
    needElems(L, "b", bt, wt->rows);
    needElems(L, "x", xt, wt->cols);
    needSameDtype(L, "b", bt, wt);
    needSameDtype(L, "x", xt, wt);
    BROTENSOR_API_TRY
        brotensor::linear_forward(*wt, *bt, *xt, *yt);
    BROTENSOR_API_CATCH(L)
}

void opLinearBackward(GpuTensorHandle* W, GpuTensorHandle* x, GpuTensorHandle* dY,
                      GpuTensorHandle* dX, GpuTensorHandle* dW, GpuTensorHandle* dB) {
    const char* L = "linearBackward";
    Tensor* wt = &W->tensor;
    Tensor* xt = &x->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dxt = &dX->tensor;
    Tensor* dwt = &dW->tensor;
    Tensor* dbt = &dB->tensor;
    needElems(L, "x", xt, wt->cols);
    needElems(L, "dY", dyt, wt->rows);
    needElems(L, "dW", dwt, elems({wt->rows, wt->cols}));
    needElems(L, "dB", dbt, wt->rows);
    for (const Tensor* t : {xt, dyt, dwt, dbt}) {
        needSameDtype(L, "every operand", t, wt);
    }
    BROTENSOR_API_TRY
        brotensor::linear_backward(*wt, *xt, *dyt, *dxt, *dwt, *dbt);
    BROTENSOR_API_CATCH(L)
}

void opReluForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("reluForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::relu_forward(a, b); });
}
void opReluBackward(GpuTensorHandle* x, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("reluBackward", x, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::relu_backward(a, g, o); });
}
void opTanhForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("tanhForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::tanh_forward(a, b); });
}
void opTanhBackward(GpuTensorHandle* y, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("tanhBackward", y, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::tanh_backward(a, g, o); });
}
void opSigmoidForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("sigmoidForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::sigmoid_forward(a, b); });
}
void opSigmoidBackward(GpuTensorHandle* y, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("sigmoidBackward", y, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::sigmoid_backward(a, g, o); });
}

void opAddInplace(GpuTensorHandle* y, GpuTensorHandle* x) {
    const char* L = "addInplace";
    needPair(L, "x", &x->tensor, &y->tensor);
    BROTENSOR_API_TRY
        brotensor::add_inplace(y->tensor, x->tensor);
    BROTENSOR_API_CATCH(L)
}

void opAddScalarInplace(GpuTensorHandle* y, double s) {
    BROTENSOR_API_TRY
        brotensor::add_scalar_inplace(y->tensor, static_cast<float>(s));
    BROTENSOR_API_CATCH("addScalarInplace")
}

void opScaleInplace(GpuTensorHandle* y, double s) {
    BROTENSOR_API_TRY
        brotensor::scale_inplace(y->tensor, static_cast<float>(s));
    BROTENSOR_API_CATCH("scaleInplace")
}

void opMulInplace(GpuTensorHandle* y, GpuTensorHandle* x) {
    const char* L = "mulInplace";
    needPair(L, "x", &x->tensor, &y->tensor);
    BROTENSOR_API_TRY
        brotensor::mul_inplace(y->tensor, x->tensor);
    BROTENSOR_API_CATCH(L)
}

void opClamp(GpuTensorHandle* y, double lo, double hi) {
    BROTENSOR_API_TRY
        brotensor::clamp(y->tensor, static_cast<float>(lo), static_cast<float>(hi));
    BROTENSOR_API_CATCH("clamp")
}

void opSiluForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("siluForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::silu_forward(a, b); });
}
void opSiluBackward(GpuTensorHandle* x, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("siluBackward", x, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::silu_backward(a, g, o); });
}
void opGeluForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("geluForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::gelu_forward(a, b); });
}
void opGeluBackward(GpuTensorHandle* x, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("geluBackward", x, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::gelu_backward(a, g, o); });
}
void opGeluExactForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("geluExactForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::gelu_exact_forward(a, b); });
}
void opGeluExactBackward(GpuTensorHandle* x, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("geluExactBackward", x, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::gelu_exact_backward(a, g, o); });
}
void opQuickGeluForward(GpuTensorHandle* x, GpuTensorHandle* y) {
    unary("quickGeluForward", x, y, [](const Tensor& a, Tensor& b) { brotensor::quick_gelu_forward(a, b); });
}
void opQuickGeluBackward(GpuTensorHandle* x, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    unaryBackward("quickGeluBackward", x, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::quick_gelu_backward(a, g, o); });
}

void opSwigluForward(GpuTensorHandle* X, GpuTensorHandle* Y) {
    gatedForward("swigluForward", X, Y, [](const Tensor& a, Tensor& b) { brotensor::swiglu_forward(a, b); });
}
void opSwigluBackward(GpuTensorHandle* X, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    gatedBackward("swigluBackward", X, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::swiglu_backward(a, g, o); });
}
void opGegluForward(GpuTensorHandle* X, GpuTensorHandle* Y) {
    gatedForward("gegluForward", X, Y, [](const Tensor& a, Tensor& b) { brotensor::geglu_forward(a, b); });
}
void opGegluBackward(GpuTensorHandle* X, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    gatedBackward("gegluBackward", X, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::geglu_backward(a, g, o); });
}
void opGegluExactForward(GpuTensorHandle* X, GpuTensorHandle* Y) {
    gatedForward("gegluExactForward", X, Y, [](const Tensor& a, Tensor& b) { brotensor::geglu_exact_forward(a, b); });
}
void opGegluExactBackward(GpuTensorHandle* X, GpuTensorHandle* dY, GpuTensorHandle* dX) {
    gatedBackward("gegluExactBackward", X, dY, dX,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::geglu_exact_backward(a, g, o); });
}

Value opSoftmaxForward(Value, std::span<const Value> args) {
    const char* L = "softmaxForward";
    if (args.size() < 2) {
        ev::throwTypeError("bro.tensor.softmaxForward: logits, probs required");
    }
    Tensor* lt = requireTensor(arg(args, 0), L, "logits");
    Tensor* pt = requireTensor(arg(args, 1), L, "probs");
    if (args.size() >= 3 && ev::isNumber(arg(args, 2))) {
        double temp = ev::toDouble(arg(args, 2));
        BROTENSOR_API_TRY
            if (temp != 1.0 && temp > 0.0) {
                auto scaled = lt->clone();
                brotensor::scale_inplace(scaled, static_cast<float>(1.0 / temp));
                brotensor::softmax_forward(scaled, *pt);
            } else {
                brotensor::softmax_forward(*lt, *pt);
            }
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    }
    Tensor* mt = nullptr;
    if (args.size() >= 3 && !ev::isUndefined(arg(args, 2)) && !ev::isNull(arg(args, 2))) {
        mt = toTensor(arg(args, 2));
        if (!mt) {
            ev::throwTypeError("softmaxForward(logits, probs, mask|null): mask must be null or a GpuTensor");
        }
        needMask(L, mt, lt->size());
    }
    BROTENSOR_API_TRY
        brotensor::softmax_forward(*lt, *pt, maskPtr(mt));
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

void opSoftmaxBackward(GpuTensorHandle* probs, GpuTensorHandle* dProbs, GpuTensorHandle* dLogits) {
    unaryBackward("softmaxBackward", probs, dProbs, dLogits,
                  [](const Tensor& a, const Tensor& g, Tensor& o) { brotensor::softmax_backward(a, g, o); });
}

void opMatmul(GpuTensorHandle* A, GpuTensorHandle* B, GpuTensorHandle* C) {
    const char* L = "matmul";
    Tensor* at = &A->tensor;
    Tensor* bt = &B->tensor;
    Tensor* ct = &C->tensor;
    if (at->cols != bt->rows) {
        setError("matmul: A is (" + std::to_string(at->rows) + "," + std::to_string(at->cols) +
                 "), B is (" + std::to_string(bt->rows) + "," + std::to_string(bt->cols) + "); A.cols must equal B.rows");
    }
    needSameDtype(L, "B", bt, at);
    BROTENSOR_API_TRY
        brotensor::matmul(*at, *bt, *ct);
    BROTENSOR_API_CATCH(L)
}

void opMatmulBackward(GpuTensorHandle* A, GpuTensorHandle* B, GpuTensorHandle* dC,
                      GpuTensorHandle* dA, GpuTensorHandle* dB) {
    const char* L = "matmulBackward";
    Tensor* at = &A->tensor;
    Tensor* bt = &B->tensor;
    Tensor* dct = &dC->tensor;
    Tensor* dat = &dA->tensor;
    Tensor* dbt = &dB->tensor;
    if (at->cols != bt->rows) {
        setError("matmulBackward: A.cols must equal B.rows");
    }
    needElems(L, "dC", dct, elems({at->rows, bt->cols}));
    needSameSize(L, "dA", dat, at);
    needSameSize(L, "dB", dbt, bt);
    for (const Tensor* t : {bt, dct, dat, dbt}) {
        needSameDtype(L, "every operand", t, at);
    }
    BROTENSOR_API_TRY
        brotensor::matmul_backward(*at, *bt, *dct, *dat, *dbt);
    BROTENSOR_API_CATCH(L)
}

// ---- conv2d & 2D spatial ops -----------------------------------------------

Value opConv2dForward(Value, std::span<const Value> args) {
    const char* L = "conv2dForward";
    if (args.size() < 18 || ev::isUndefined(arg(args, 0)) || ev::isUndefined(arg(args, 1)) || ev::isUndefined(arg(args, 17))) {
        ev::throwTypeError("bro.tensor.conv2dForward: X, Wt, Y required");
    }
    Tensor* xt = requireTensor(arg(args, 0), L, "X");
    Tensor* wt = requireTensor(arg(args, 1), L, "Wt");
    Tensor* bias_t = optionalTensor(arg(args, 2), L, "bias");
    int32_t N = optIntOrDefault(args, 3, 0, false);
    int32_t C_in = optIntOrDefault(args, 4, 0, false);
    int32_t H = optIntOrDefault(args, 5, 0, false);
    int32_t W = optIntOrDefault(args, 6, 0, false);
    int32_t C_out = optIntOrDefault(args, 7, 0, false);
    int32_t kH = optIntOrDefault(args, 8, 0, false);
    int32_t kW = optIntOrDefault(args, 9, 0, false);
    int32_t sH = optIntOrDefault(args, 10, 1, true);
    int32_t sW = optIntOrDefault(args, 11, 1, true);
    int32_t pH = optIntOrDefault(args, 12, 0, false);
    int32_t pW = optIntOrDefault(args, 13, 0, false);
    int32_t dH = optIntOrDefault(args, 14, 1, true);
    int32_t dW = optIntOrDefault(args, 15, 1, true);
    int32_t groups = optIntOrDefault(args, 16, 1, true);
    Tensor* yt = requireTensor(arg(args, 17), L, "Y");

    int64_t H_out = 0, W_out = 0;
    convGeom2d(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
    needNonNegative(L, {N});
    needElems(L, "X", xt, elems({N, C_in, H, W}));
    needElems(L, "Wt", wt, elems({C_out, C_in / groups, kH, kW}));
    needSameDtype(L, "Wt", wt, xt);
    if (bias_t) {
        needElems(L, "bias", bias_t, C_out);
        needSameDtype(L, "bias", bias_t, xt);
    }
    BROTENSOR_API_TRY
        brotensor::conv2d_forward(*xt, *wt, bias_t, N, C_in, H, W, C_out, kH, kW,
                                  sH, sW, pH, pW, dH, dW, groups, *yt);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

void opConv2dBackwardInput(GpuTensorHandle* Wt, GpuTensorHandle* dY, int32_t N, int32_t C_in, int32_t H, int32_t W,
                           int32_t C_out, int32_t kH, int32_t kW, int32_t sH, int32_t sW,
                           int32_t pH, int32_t pW, int32_t dH, int32_t dW, int32_t groups, GpuTensorHandle* dX) {
    const char* L = "conv2dBackwardInput";
    Tensor* wt = &Wt->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dxt = &dX->tensor;
    int64_t H_out = 0, W_out = 0;
    convGeom2d(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
    needNonNegative(L, {N});
    needElems(L, "Wt", wt, elems({C_out, C_in / groups, kH, kW}));
    needElems(L, "dY", dyt, elems({N, C_out, H_out, W_out}));
    needSameDtype(L, "dY", dyt, wt);
    BROTENSOR_API_TRY
        brotensor::conv2d_backward_input(*wt, *dyt, N, C_in, H, W, C_out, kH, kW,
                                         sH, sW, pH, pW, dH, dW, groups, *dxt);
    BROTENSOR_API_CATCH(L)
}

void opConv2dBackwardWeight(GpuTensorHandle* X, GpuTensorHandle* dY, int32_t N, int32_t C_in, int32_t H, int32_t W,
                            int32_t C_out, int32_t kH, int32_t kW, int32_t sH, int32_t sW,
                            int32_t pH, int32_t pW, int32_t dH, int32_t dW, int32_t groups, GpuTensorHandle* dWt) {
    const char* L = "conv2dBackwardWeight";
    Tensor* xt = &X->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dwt = &dWt->tensor;
    int64_t H_out = 0, W_out = 0;
    convGeom2d(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
    needNonNegative(L, {N});
    needElems(L, "X", xt, elems({N, C_in, H, W}));
    needElems(L, "dY", dyt, elems({N, C_out, H_out, W_out}));
    needElems(L, "dWt", dwt, elems({C_out, C_in / groups, kH, kW}));
    needSameDtype(L, "dY", dyt, xt);
    needSameDtype(L, "dWt", dwt, xt);
    BROTENSOR_API_TRY
        brotensor::conv2d_backward_weight(*xt, *dyt, N, C_in, H, W, C_out, kH, kW,
                                          sH, sW, pH, pW, dH, dW, groups, *dwt);
    BROTENSOR_API_CATCH(L)
}

void opConv2dBackwardBias(GpuTensorHandle* dY, int32_t N, int32_t C_out, int32_t H_out, int32_t W_out,
                          GpuTensorHandle* dB) {
    const char* L = "conv2dBackwardBias";
    Tensor* dyt = &dY->tensor;
    Tensor* dbt = &dB->tensor;
    needElems(L, "dY", dyt, elems({N, C_out, H_out, W_out}));
    needElems(L, "dB", dbt, C_out);
    needSameDtype(L, "dB", dbt, dyt);
    BROTENSOR_API_TRY
        brotensor::conv2d_backward_bias(*dyt, N, C_out, H_out, W_out, *dbt);
    BROTENSOR_API_CATCH(L)
}

void opUpsampleNearest2xForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* Y) {
    nchwMap("upsampleNearest2xForward", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::upsample_nearest_2x(x, N, C, H, W, y); });
}

void opUpsampleNearest2xBackward(GpuTensorHandle* dY, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* dX) {
    const char* L = "upsampleNearest2xBackward";
    needNonNegative(L, {N, C, H, W});
    needElems(L, "dY", &dY->tensor, elems({N, C, 2 * static_cast<int64_t>(H), 2 * static_cast<int64_t>(W)}));
    BROTENSOR_API_TRY
        brotensor::upsample_nearest_2x_backward(dY->tensor, N, C, H, W, dX->tensor);
    BROTENSOR_API_CATCH(L)
}

void opUpsampleBilinear2xForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* Y) {
    nchwMap("upsampleBilinear2xForward", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::upsample_bilinear_2x(x, N, C, H, W, y); });
}

void opUpsampleBilinear2xBackward(GpuTensorHandle* dY, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* dX) {
    const char* L = "upsampleBilinear2xBackward";
    needNonNegative(L, {N, C, H, W});
    needElems(L, "dY", &dY->tensor, elems({N, C, 2 * static_cast<int64_t>(H), 2 * static_cast<int64_t>(W)}));
    BROTENSOR_API_TRY
        brotensor::upsample_bilinear_2x_backward(dY->tensor, N, C, H, W, dX->tensor);
    BROTENSOR_API_CATCH(L)
}

void opDownsampleAvg2xForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* Y) {
    needEvenPlane("downsampleAvg2xForward", H, W);
    nchwMap("downsampleAvg2xForward", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::downsample_avg_2x(x, N, C, H, W, y); });
}

void opDownsampleAvg2xBackward(GpuTensorHandle* dY, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* dX) {
    const char* L = "downsampleAvg2xBackward";
    needNonNegative(L, {N, C, H, W});
    needEvenPlane(L, H, W);
    needElems(L, "dY", &dY->tensor, elems({N, C, H / 2, W / 2}));
    BROTENSOR_API_TRY
        brotensor::downsample_avg_2x_backward(dY->tensor, N, C, H, W, dX->tensor);
    BROTENSOR_API_CATCH(L)
}

void opSumRows(GpuTensorHandle* X, GpuTensorHandle* Y) {
    unary("sumRows", X, Y, [](const Tensor& a, Tensor& b) { brotensor::sum_rows(a, b); });
}
void opSumCols(GpuTensorHandle* X, GpuTensorHandle* Y) {
    unary("sumCols", X, Y, [](const Tensor& a, Tensor& b) { brotensor::sum_cols(a, b); });
}
void opArgmaxRows(GpuTensorHandle* X, GpuTensorHandle* Idx) {
    unary("argmaxRows", X, Idx, [](const Tensor& a, Tensor& b) { brotensor::argmax_rows(a, b); });
}

void opCopyD2D(GpuTensorHandle* src, int32_t srcOff, GpuTensorHandle* dst, int32_t dstOff, int32_t n) {
    const char* L = "copyD2D";
    Tensor* s = &src->tensor;
    Tensor* d = &dst->tensor;
    needNonNegative(L, {srcOff, dstOff, n});
    if (n == 0) return;
    needSameDtype(L, "dst", d, s);
    if (s->device != d->device) {
        setError("copyD2D: src and dst live on different devices");
    }
    const int64_t srcEnd = static_cast<int64_t>(srcOff) + n;
    const int64_t dstEnd = static_cast<int64_t>(dstOff) + n;
    if (srcEnd > static_cast<int64_t>(s->size()) || dstEnd > static_cast<int64_t>(d->size())) {
        setError("copyD2D: [" + std::to_string(srcOff) + ", " + std::to_string(srcEnd) + ") of a " +
                 std::to_string(s->size()) + "-element src into [" + std::to_string(dstOff) + ", " +
                 std::to_string(dstEnd) + ") of a " + std::to_string(d->size()) + "-element dst is out of range");
    }
    int elemSize = brotensor::dtype_size_bytes(s->dtype);
    if (elemSize <= 0) elemSize = 4;
    const std::size_t bytes = static_cast<std::size_t>(n) * elemSize;
    const std::size_t s_byte_offset = static_cast<std::size_t>(srcOff) * elemSize;
    const std::size_t d_byte_offset = static_cast<std::size_t>(dstOff) * elemSize;
    BROTENSOR_API_TRY
        if (s->is_host()) {
            std::memmove(reinterpret_cast<char*>(d->data) + d_byte_offset,
                         reinterpret_cast<const char*>(s->data) + s_byte_offset,
                         bytes);
        } else {
            brotensor::detail::alloc_for(d->device).memcpy_d2d(
                reinterpret_cast<char*>(d->data) + d_byte_offset,
                reinterpret_cast<const char*>(s->data) + s_byte_offset,
                bytes, d->device.index);
        }
    BROTENSOR_API_CATCH(L)
}

void opNchwToSequence(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* Y) {
    nchwMap("nchwToSequence", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::nchw_to_sequence(x, N, C, H, W, y); });
}
void opSequenceToNchw(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W, GpuTensorHandle* Y) {
    nchwMap("sequenceToNchw", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::sequence_to_nchw(x, N, C, H, W, y); });
}

void opInterp2dForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H_in, int32_t W_in,
                       int32_t H_out, int32_t W_out, int32_t mode, GpuTensorHandle* Y) {
    needNonNegative("interp2dForward", {H_out, W_out});
    nchwMap("interp2dForward", X, N, C, H_in, W_in, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::interp2d_forward(x, N, C, H_in, W_in, H_out, W_out, mode, y); });
}

void opInterp2dAlignCornersForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H_in, int32_t W_in,
                                   int32_t H_out, int32_t W_out, int32_t mode, GpuTensorHandle* Y) {
    needNonNegative("interp2dAlignCornersForward", {H_out, W_out});
    nchwMap("interp2dAlignCornersForward", X, N, C, H_in, W_in, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::interp2d_align_corners_forward(x, N, C, H_in, W_in, H_out, W_out, mode, y); });
}

void opUnfold2dForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W,
                       int32_t kH, int32_t kW, int32_t sH, int32_t sW,
                       int32_t padT, int32_t padB, int32_t padL, int32_t padR, int32_t mode, GpuTensorHandle* Y) {
    const char* L = "unfold2dForward";
    needPositive(L, {kH, kW, sH, sW});
    needNonNegative(L, {padT, padB, padL, padR});
    nchwMap(L, X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::unfold2d_forward(x, N, C, H, W, kH, kW, sH, sW, padT, padB, padL, padR, mode, y); });
}

void opL2NormalizeNchwForward(GpuTensorHandle* X, int32_t N, int32_t C, int32_t H, int32_t W,
                              double eps, GpuTensorHandle* Y) {
    nchwMap("l2NormalizeNchwForward", X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::l2_normalize_nchw_forward(x, N, C, H, W, static_cast<float>(eps), y); });
}

void opConvexUpsampleForward(GpuTensorHandle* X, GpuTensorHandle* Mask, int32_t N, int32_t C,
                             int32_t H, int32_t W, int32_t scale, GpuTensorHandle* Y) {
    const char* L = "convexUpsampleForward";
    needPositive(L, {scale});
    needElems(L, "Mask", &Mask->tensor, elems({N, 9, scale, scale, H, W}));
    needSameDtype(L, "Mask", &Mask->tensor, &X->tensor);
    nchwMap(L, X, N, C, H, W, Y,
            [&](const Tensor& x, Tensor& y) { brotensor::convex_upsample_forward(x, Mask->tensor, N, C, H, W, scale, y); });
}

double opMseVecForward(GpuTensorHandle* pred, GpuTensorHandle* target) {
    const char* L = "mseVecForward";
    needPair(L, "target", &target->tensor, &pred->tensor);
    BROTENSOR_API_TRY
        return static_cast<double>(brotensor::mse_vec_forward(pred->tensor, target->tensor));
    BROTENSOR_API_CATCH(L)
    return 0.0;
}

void opMseVecBackward(GpuTensorHandle* pred, GpuTensorHandle* target, GpuTensorHandle* dPred) {
    const char* L = "mseVecBackward";
    needPair(L, "target", &target->tensor, &pred->tensor);
    BROTENSOR_API_TRY
        brotensor::mse_vec_backward(pred->tensor, target->tensor, dPred->tensor);
    BROTENSOR_API_CATCH(L)
}

void opMseVecPerSample(GpuTensorHandle* pred, GpuTensorHandle* target,
                       GpuTensorHandle* dPred, GpuTensorHandle* lossPerSample) {
    const char* L = "mseVecPerSample";
    needPair(L, "target", &target->tensor, &pred->tensor);
    BROTENSOR_API_TRY
        brotensor::mse_vec_per_sample(pred->tensor, target->tensor, dPred->tensor, lossPerSample->tensor);
    BROTENSOR_API_CATCH(L)
}

} // namespace

void installTensorOps(bronze::Value ns) {
    ev::bindNamespace(ns, "bro.tensor")
        .requiredFn<&opLinearForward>("linearForward")
        .requiredFn<&opLinearBackward>("linearBackward")
        .requiredFn<&opReluForward>("reluForward")
        .requiredFn<&opReluBackward>("reluBackward")
        .requiredFn<&opTanhForward>("tanhForward")
        .requiredFn<&opTanhBackward>("tanhBackward")
        .requiredFn<&opSigmoidForward>("sigmoidForward")
        .requiredFn<&opSigmoidBackward>("sigmoidBackward")
        .requiredFn<&opAddInplace>("addInplace")
        .requiredFn<&opAddScalarInplace>("addScalarInplace")
        .requiredFn<&opScaleInplace>("scaleInplace")
        .requiredFn<&opMulInplace>("mulInplace")
        .requiredFn<&opClamp>("clamp")
        .requiredFn<&opSiluForward>("siluForward")
        .requiredFn<&opSiluBackward>("siluBackward")
        .requiredFn<&opGeluForward>("geluForward")
        .requiredFn<&opGeluBackward>("geluBackward")
        .requiredFn<&opGeluExactForward>("geluExactForward")
        .requiredFn<&opGeluExactBackward>("geluExactBackward")
        .requiredFn<&opQuickGeluForward>("quickGeluForward")
        .requiredFn<&opQuickGeluBackward>("quickGeluBackward")
        .requiredFn<&opSwigluForward>("swigluForward")
        .requiredFn<&opSwigluBackward>("swigluBackward")
        .requiredFn<&opGegluForward>("gegluForward")
        .requiredFn<&opGegluBackward>("gegluBackward")
        .requiredFn<&opGegluExactForward>("gegluExactForward")
        .requiredFn<&opGegluExactBackward>("gegluExactBackward")
        .rawFn("softmaxForward", 2, &opSoftmaxForward)
        .requiredFn<&opSoftmaxBackward>("softmaxBackward")
        .requiredFn<&opMatmul>("matmul")
        .requiredFn<&opMatmulBackward>("matmulBackward")
        .rawFn("conv2dForward", 18, &opConv2dForward)
        .requiredFn<&opConv2dBackwardInput>("conv2dBackwardInput")
        .requiredFn<&opConv2dBackwardWeight>("conv2dBackwardWeight")
        .requiredFn<&opConv2dBackwardBias>("conv2dBackwardBias")
        .requiredFn<&opUpsampleNearest2xForward>("upsampleNearest2xForward")
        .requiredFn<&opUpsampleNearest2xBackward>("upsampleNearest2xBackward")
        .requiredFn<&opUpsampleBilinear2xForward>("upsampleBilinear2xForward")
        .requiredFn<&opUpsampleBilinear2xBackward>("upsampleBilinear2xBackward")
        .requiredFn<&opDownsampleAvg2xForward>("downsampleAvg2xForward")
        .requiredFn<&opDownsampleAvg2xBackward>("downsampleAvg2xBackward")
        .requiredFn<&opSumRows>("sumRows")
        .requiredFn<&opSumCols>("sumCols")
        .requiredFn<&opArgmaxRows>("argmaxRows")
        .requiredFn<&opCopyD2D>("copyD2D")
        .requiredFn<&opNchwToSequence>("nchwToSequence")
        .requiredFn<&opSequenceToNchw>("sequenceToNchw")
        .requiredFn<&opInterp2dForward>("interp2dForward")
        .requiredFn<&opInterp2dAlignCornersForward>("interp2dAlignCornersForward")
        .requiredFn<&opUnfold2dForward>("unfold2dForward")
        .requiredFn<&opL2NormalizeNchwForward>("l2NormalizeNchwForward")
        .requiredFn<&opConvexUpsampleForward>("convexUpsampleForward")
        .requiredFn<&opMseVecForward>("mseVecForward")
        .requiredFn<&opMseVecBackward>("mseVecBackward")
        .requiredFn<&opMseVecPerSample>("mseVecPerSample");
}

} // namespace brotensor::api
