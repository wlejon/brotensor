// native_tensor_audio_b.cpp — the second half of the audio group (see
// native_tensor_audio.cpp for the first half): 1D padding, the conv1d /
// conv_transpose1d / causal-conv family, vocoder + codec activations, codec
// quantization, 1D resampling, log / exp / round elementwise maps and the
// autoregressive logit sampler, bound directly onto `bro.tensor`.

#include "api_internal.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>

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

// conv1d is conv2d with H = kH = 1, and conv2d's device kernels trust the
// caller's dims, so the operand extents are checked here. Computes L_out.
void conv1dGeom(const char* L, int32_t N, int32_t C_in, int32_t Lin, int32_t C_out, int32_t kL,
                int32_t stride, int32_t padding, int32_t dilation, int32_t groups, int64_t& L_out) {
    int64_t H_out = 0;
    needNonNegative(L, {N});
    convGeom2d(L, C_in, C_out, 1, Lin, 1, kL, 1, stride, 0, padding, 1, dilation, groups, H_out, L_out);
}

// The conv1d filter is OIL: (C_out, (C_in/groups)*kL).
int64_t conv1dWeightElems(int32_t C_in, int32_t C_out, int32_t kL, int32_t groups) {
    return elems({C_out, C_in / groups, kL});
}

// ─── 1D padding ────────────────────────────────────────────────────────────

ev::Value jsPad1dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "pad1dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C = argInt(arg(args, 2), 1);
    int32_t len = argInt(arg(args, 3), 0);
    int32_t padLeft = argInt(arg(args, 4), 0);
    int32_t padRight = argInt(arg(args, 5), 0);
    int32_t mode = argInt(arg(args, 6), 0);
    Tensor* y = requireTensor(arg(args, 7), L, "Y");
    BROTENSOR_API_TRY
        brotensor::pad1d_forward(*x, N, C, len, padLeft, padRight, mode, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsPad1dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "pad1dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C = argInt(arg(args, 2), 1);
    int32_t len = argInt(arg(args, 3), 0);
    int32_t padLeft = argInt(arg(args, 4), 0);
    int32_t padRight = argInt(arg(args, 5), 0);
    int32_t mode = argInt(arg(args, 6), 0);
    Tensor* dX = requireTensor(arg(args, 7), L, "dX");
    BROTENSOR_API_TRY
        brotensor::pad1d_backward(*dY, N, C, len, padLeft, padRight, mode, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ─── conv1d family (NCL) ───────────────────────────────────────────────────

ev::Value jsConv1d(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "conv1d";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* wt = requireTensor(arg(args, 1), Lb, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), Lb, "bias");
    int32_t N = argInt(arg(args, 3), 1);
    int32_t C_in = argInt(arg(args, 4), 1);
    int32_t len = argInt(arg(args, 5), 0);
    int32_t C_out = argInt(arg(args, 6), 1);
    int32_t kL = argInt(arg(args, 7), 1);
    int32_t stride = argInt(arg(args, 8), 1);
    int32_t padding = argInt(arg(args, 9), 0);
    int32_t dilation = argInt(arg(args, 10), 1);
    int32_t groups = argInt(arg(args, 11), 1);
    Tensor* y = requireTensor(arg(args, 12), Lb, "Y");
    int64_t L_out = 0;
    conv1dGeom(Lb, N, C_in, len, C_out, kL, stride, padding, dilation, groups, L_out);
    needOperands(Lb, x, {
        {"X", x, elems({N, C_in, len})},
        {"Wt", wt, conv1dWeightElems(C_in, C_out, kL, groups)},
        {"bias", bias, C_out},
    });
    BROTENSOR_API_TRY
        brotensor::conv1d(
            *x, *wt, bias, N, C_in, len, C_out, kL, stride, padding, dilation, groups, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConv1dBackwardInput(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "conv1dBackwardInput";
    Tensor* wt = requireTensor(arg(args, 0), Lb, "Wt");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t C_in = argInt(arg(args, 3), 1);
    int32_t len = argInt(arg(args, 4), 0);
    int32_t C_out = argInt(arg(args, 5), 1);
    int32_t kL = argInt(arg(args, 6), 1);
    int32_t stride = argInt(arg(args, 7), 1);
    int32_t padding = argInt(arg(args, 8), 0);
    int32_t dilation = argInt(arg(args, 9), 1);
    int32_t groups = argInt(arg(args, 10), 1);
    Tensor* dX = requireTensor(arg(args, 11), Lb, "dX");
    int64_t L_out = 0;
    conv1dGeom(Lb, N, C_in, len, C_out, kL, stride, padding, dilation, groups, L_out);
    needOperands(Lb, dY, {
        {"dY", dY, elems({N, C_out, L_out})},
        {"Wt", wt, conv1dWeightElems(C_in, C_out, kL, groups)},
    });
    BROTENSOR_API_TRY
        brotensor::conv1d_backward_input(
            *wt, *dY, N, C_in, len, C_out, kL, stride, padding, dilation, groups, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConv1dBackwardWeight(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "conv1dBackwardWeight";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t C_in = argInt(arg(args, 3), 1);
    int32_t len = argInt(arg(args, 4), 0);
    int32_t C_out = argInt(arg(args, 5), 1);
    int32_t kL = argInt(arg(args, 6), 1);
    int32_t stride = argInt(arg(args, 7), 1);
    int32_t padding = argInt(arg(args, 8), 0);
    int32_t dilation = argInt(arg(args, 9), 1);
    int32_t groups = argInt(arg(args, 10), 1);
    Tensor* dWt = requireTensor(arg(args, 11), Lb, "dWt");
    int64_t L_out = 0;
    conv1dGeom(Lb, N, C_in, len, C_out, kL, stride, padding, dilation, groups, L_out);
    // dWt accumulates — "caller zeros".
    needOperands(Lb, x, {
        {"X", x, elems({N, C_in, len})},
        {"dY", dY, elems({N, C_out, L_out})},
        {"dWt", dWt, conv1dWeightElems(C_in, C_out, kL, groups)},
    });
    BROTENSOR_API_TRY
        brotensor::conv1d_backward_weight(
            *x, *dY, N, C_in, len, C_out, kL, stride, padding, dilation, groups, *dWt);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConv1dBackwardBias(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "conv1dBackwardBias";
    Tensor* dY = requireTensor(arg(args, 0), Lb, "dY");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C_out = argInt(arg(args, 2), 1);
    int32_t L_out = argInt(arg(args, 3), 0);
    Tensor* dB = requireTensor(arg(args, 4), Lb, "dB");
    needNonNegative(Lb, {N, C_out, L_out});
    needOperands(Lb, dY, {{"dY", dY, elems({N, C_out, L_out})}, {"dB", dB, C_out}});
    BROTENSOR_API_TRY
        brotensor::conv1d_backward_bias(*dY, N, C_out, L_out, *dB);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConv1dInt8wFp16(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "conv1dInt8wFp16";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* wInt8 = requireTensor(arg(args, 1), Lb, "W_int8");
    Tensor* scales = requireTensor(arg(args, 2), Lb, "scales");
    Tensor* bias = optionalTensor(arg(args, 3), Lb, "bias");
    int32_t N = argInt(arg(args, 4), 1);
    int32_t C_in = argInt(arg(args, 5), 1);
    int32_t len = argInt(arg(args, 6), 0);
    int32_t C_out = argInt(arg(args, 7), 1);
    int32_t kL = argInt(arg(args, 8), 1);
    int32_t stride = argInt(arg(args, 9), 1);
    int32_t padding = argInt(arg(args, 10), 0);
    int32_t dilation = argInt(arg(args, 11), 1);
    int32_t groups = argInt(arg(args, 12), 1);
    Tensor* y = requireTensor(arg(args, 13), Lb, "Y");
    int64_t L_out = 0;
    conv1dGeom(Lb, N, C_in, len, C_out, kL, stride, padding, dilation, groups, L_out);
    needOperands(Lb, x, {{"X", x, elems({N, C_in, len})}, {"bias", bias, C_out}});
    BROTENSOR_API_TRY
        brotensor::conv1d_int8w_fp16(
            *x, *wInt8, *scales, bias, N, C_in, len, C_out, kL,
            stride, padding, dilation, groups, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConvTranspose1dForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "convTranspose1dForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* wt = requireTensor(arg(args, 1), Lb, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), Lb, "bias");
    int32_t N = argInt(arg(args, 3), 1);
    int32_t C_in = argInt(arg(args, 4), 1);
    int32_t len = argInt(arg(args, 5), 0);
    int32_t C_out = argInt(arg(args, 6), 1);
    int32_t kL = argInt(arg(args, 7), 1);
    int32_t stride = argInt(arg(args, 8), 1);
    int32_t padding = argInt(arg(args, 9), 0);
    int32_t outputPadding = argInt(arg(args, 10), 0);
    int32_t dilation = argInt(arg(args, 11), 1);
    int32_t groups = argInt(arg(args, 12), 1);
    Tensor* y = requireTensor(arg(args, 13), Lb, "Y");
    needNonNegative(Lb, {N, C_in, len});
    needElems(Lb, "X", x, elems({N, C_in, len}));
    BROTENSOR_API_TRY
        brotensor::conv_transpose1d_forward(
            *x, *wt, bias, N, C_in, len, C_out, kL,
            stride, padding, outputPadding, dilation, groups, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConvTranspose1dBackwardInput(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "convTranspose1dBackwardInput";
    Tensor* wt = requireTensor(arg(args, 0), Lb, "Wt");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t C_in = argInt(arg(args, 3), 1);
    int32_t len = argInt(arg(args, 4), 0);
    int32_t C_out = argInt(arg(args, 5), 1);
    int32_t kL = argInt(arg(args, 6), 1);
    int32_t stride = argInt(arg(args, 7), 1);
    int32_t padding = argInt(arg(args, 8), 0);
    int32_t outputPadding = argInt(arg(args, 9), 0);
    int32_t dilation = argInt(arg(args, 10), 1);
    int32_t groups = argInt(arg(args, 11), 1);
    Tensor* dX = requireTensor(arg(args, 12), Lb, "dX");
    BROTENSOR_API_TRY
        brotensor::conv_transpose1d_backward_input(
            *wt, *dY, N, C_in, len, C_out, kL,
            stride, padding, outputPadding, dilation, groups, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConvTranspose1dBackwardWeight(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "convTranspose1dBackwardWeight";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t C_in = argInt(arg(args, 3), 1);
    int32_t len = argInt(arg(args, 4), 0);
    int32_t C_out = argInt(arg(args, 5), 1);
    int32_t kL = argInt(arg(args, 6), 1);
    int32_t stride = argInt(arg(args, 7), 1);
    int32_t padding = argInt(arg(args, 8), 0);
    int32_t outputPadding = argInt(arg(args, 9), 0);
    int32_t dilation = argInt(arg(args, 10), 1);
    int32_t groups = argInt(arg(args, 11), 1);
    Tensor* dWt = requireTensor(arg(args, 12), Lb, "dWt");
    BROTENSOR_API_TRY
        brotensor::conv_transpose1d_backward_weight(
            *x, *dY, N, C_in, len, C_out, kL,
            stride, padding, outputPadding, dilation, groups, *dWt);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsConvTranspose1dBackwardBias(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "convTranspose1dBackwardBias";
    Tensor* dY = requireTensor(arg(args, 0), Lb, "dY");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C_out = argInt(arg(args, 2), 1);
    int32_t L_out = argInt(arg(args, 3), 0);
    Tensor* dB = requireTensor(arg(args, 4), Lb, "dB");
    BROTENSOR_API_TRY
        brotensor::conv_transpose1d_backward_bias(*dY, N, C_out, L_out, *dB);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsCausalConv1d(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "causalConv1d";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* wt = requireTensor(arg(args, 1), Lb, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), Lb, "bias");
    int32_t N = argInt(arg(args, 3), 1);
    int32_t C_in = argInt(arg(args, 4), 1);
    int32_t len = argInt(arg(args, 5), 0);
    int32_t C_out = argInt(arg(args, 6), 1);
    int32_t kL = argInt(arg(args, 7), 1);
    int32_t stride = argInt(arg(args, 8), 1);
    int32_t dilation = argInt(arg(args, 9), 1);
    int32_t groups = argInt(arg(args, 10), 1);
    Tensor* scratch = requireTensor(arg(args, 11), Lb, "scratch");
    Tensor* y = requireTensor(arg(args, 12), Lb, "Y");
    needPositive(Lb, {kL, dilation});
    const int64_t padded = static_cast<int64_t>(len) + static_cast<int64_t>(dilation) * (kL - 1);
    if (padded > INT32_MAX) {
        setError("causalConv1d: L + dilation*(kL-1) overflows");
    }
    int64_t L_out = 0;
    conv1dGeom(Lb, N, C_in, static_cast<int32_t>(padded), C_out, kL, stride, 0, dilation, groups, L_out);
    needOperands(Lb, x, {
        {"X", x, elems({N, C_in, len})},
        {"Wt", wt, conv1dWeightElems(C_in, C_out, kL, groups)},
        {"bias", bias, C_out},
    });
    BROTENSOR_API_TRY
        brotensor::causal_conv1d(
            *x, *wt, bias, N, C_in, len, C_out, kL, stride, dilation, groups, *scratch, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsCausalConv1dUpdate(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "causalConv1dUpdate";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* wt = requireTensor(arg(args, 1), Lb, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), Lb, "bias");
    int32_t N = argInt(arg(args, 3), 1);
    int32_t C = argInt(arg(args, 4), 1);
    int32_t L_step = argInt(arg(args, 5), 0);
    int32_t kL = argInt(arg(args, 6), 1);
    int32_t dilation = argInt(arg(args, 7), 1);
    Tensor* state = requireTensor(arg(args, 8), Lb, "state");
    Tensor* y = requireTensor(arg(args, 9), Lb, "Y");
    BROTENSOR_API_TRY
        brotensor::causal_conv1d_update(*x, *wt, bias, N, C, L_step, kL, dilation, *state, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

// ─── Vocoder / codec activations ───────────────────────────────────────────

ev::Value jsSnakeForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "snakeForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* alpha = requireTensor(arg(args, 1), Lb, "alpha");
    Tensor* beta = optionalTensor(arg(args, 2), Lb, "beta");
    int32_t N = argInt(arg(args, 3), 1);
    int32_t C = argInt(arg(args, 4), 1);
    int32_t len = argInt(arg(args, 5), 0);
    Tensor* y = requireTensor(arg(args, 6), Lb, "Y");
    BROTENSOR_API_TRY
        brotensor::snake_forward(*x, *alpha, beta, N, C, len, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsSnakeBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "snakeBackward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    Tensor* alpha = requireTensor(arg(args, 1), Lb, "alpha");
    Tensor* beta = optionalTensor(arg(args, 2), Lb, "beta");
    Tensor* dY = requireTensor(arg(args, 3), Lb, "dY");
    int32_t N = argInt(arg(args, 4), 1);
    int32_t C = argInt(arg(args, 5), 1);
    int32_t len = argInt(arg(args, 6), 0);
    Tensor* dX = requireTensor(arg(args, 7), Lb, "dX");
    Tensor* dAlpha = requireTensor(arg(args, 8), Lb, "dAlpha");
    Tensor* dBeta = optionalTensor(arg(args, 9), Lb, "dBeta");
    BROTENSOR_API_TRY
        brotensor::snake_backward(*x, *alpha, beta, *dY, N, C, len, *dX, *dAlpha, dBeta);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsEluForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "eluForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    double alpha = argNum(arg(args, 1), 1.0);
    Tensor* y = requireTensor(arg(args, 2), Lb, "y");
    BROTENSOR_API_TRY
        brotensor::elu_forward(*x, static_cast<float>(alpha), *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsEluBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "eluBackward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    double alpha = argNum(arg(args, 2), 1.0);
    Tensor* dX = requireTensor(arg(args, 3), Lb, "dX");
    needPair(Lb, "dY", dY, x);
    BROTENSOR_API_TRY
        brotensor::elu_backward(*x, *dY, static_cast<float>(alpha), *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsLeakyReluForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "leakyReluForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    double negativeSlope = argNum(arg(args, 1), 0.01);
    Tensor* y = requireTensor(arg(args, 2), Lb, "y");
    BROTENSOR_API_TRY
        brotensor::leaky_relu_forward(*x, static_cast<float>(negativeSlope), *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsLeakyReluBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "leakyReluBackward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    double negativeSlope = argNum(arg(args, 2), 0.01);
    Tensor* dX = requireTensor(arg(args, 3), Lb, "dX");
    needPair(Lb, "dY", dY, x);
    BROTENSOR_API_TRY
        brotensor::leaky_relu_backward(*x, *dY, static_cast<float>(negativeSlope), *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

// ─── Codec quantization ────────────────────────────────────────────────────

ev::Value jsVqEncodeForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "vqEncodeForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* codebook = requireTensor(arg(args, 1), Lb, "codebook");
    Tensor* indices = requireTensor(arg(args, 2), Lb, "indices");
    Tensor* quantized = requireTensor(arg(args, 3), Lb, "quantized");
    BROTENSOR_API_TRY
        brotensor::vq_encode_forward(*x, *codebook, *indices, *quantized);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsVqEncodeBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "vqEncodeBackward";
    Tensor* dQuantized = requireTensor(arg(args, 0), Lb, "dQuantized");
    Tensor* dX = requireTensor(arg(args, 1), Lb, "dX");
    BROTENSOR_API_TRY
        brotensor::vq_encode_backward(*dQuantized, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsFsqQuantizeForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "fsqQuantizeForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* levels = requireTensor(arg(args, 1), Lb, "levels");
    Tensor* quantized = requireTensor(arg(args, 2), Lb, "quantized");
    Tensor* packedIndices = requireTensor(arg(args, 3), Lb, "packedIndices");
    BROTENSOR_API_TRY
        brotensor::fsq_quantize_forward(*x, *levels, *quantized, *packedIndices);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsFsqQuantizeBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "fsqQuantizeBackward";
    Tensor* dQuantized = requireTensor(arg(args, 0), Lb, "dQuantized");
    Tensor* dX = requireTensor(arg(args, 1), Lb, "dX");
    BROTENSOR_API_TRY
        brotensor::fsq_quantize_backward(*dQuantized, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

// ─── 1D resampling ─────────────────────────────────────────────────────────

ev::Value jsResample1dForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "resample1dForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "X");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C = argInt(arg(args, 2), 1);
    int32_t L_in = argInt(arg(args, 3), 0);
    int32_t L_out = argInt(arg(args, 4), 0);
    int32_t mode = argInt(arg(args, 5), 0);
    Tensor* y = requireTensor(arg(args, 6), Lb, "Y");
    needNonNegative(Lb, {N, C, L_in, L_out});
    needElems(Lb, "X", x, elems({N, C, L_in}));
    BROTENSOR_API_TRY
        brotensor::resample1d_forward(*x, N, C, L_in, L_out, mode, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsResample1dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "resample1dBackward";
    Tensor* dY = requireTensor(arg(args, 0), Lb, "dY");
    int32_t N = argInt(arg(args, 1), 1);
    int32_t C = argInt(arg(args, 2), 1);
    int32_t L_in = argInt(arg(args, 3), 0);
    int32_t L_out = argInt(arg(args, 4), 0);
    int32_t mode = argInt(arg(args, 5), 0);
    Tensor* dX = requireTensor(arg(args, 6), Lb, "dX");
    needNonNegative(Lb, {N, C, L_in, L_out});
    needElems(Lb, "dY", dY, elems({N, C, L_out}));
    BROTENSOR_API_TRY
        brotensor::resample1d_backward(*dY, N, C, L_in, L_out, mode, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

// ─── log / exp / round elementwise ─────────────────────────────────────────

ev::Value jsLogForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "logForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* y = requireTensor(arg(args, 1), Lb, "y");
    BROTENSOR_API_TRY
        brotensor::log_forward(*x, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsLogBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "logBackward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    Tensor* dX = requireTensor(arg(args, 2), Lb, "dX");
    needPair(Lb, "dY", dY, x);
    BROTENSOR_API_TRY
        brotensor::log_backward(*x, *dY, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsExpForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "expForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* y = requireTensor(arg(args, 1), Lb, "y");
    BROTENSOR_API_TRY
        brotensor::exp_forward(*x, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsExpBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "expBackward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* dY = requireTensor(arg(args, 1), Lb, "dY");
    Tensor* dX = requireTensor(arg(args, 2), Lb, "dX");
    needPair(Lb, "dY", dY, x);
    BROTENSOR_API_TRY
        brotensor::exp_backward(*x, *dY, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsRoundForward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "roundForward";
    Tensor* x = requireTensor(arg(args, 0), Lb, "x");
    Tensor* y = requireTensor(arg(args, 1), Lb, "y");
    BROTENSOR_API_TRY
        brotensor::round_forward(*x, *y);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsRoundBackward(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "roundBackward";
    Tensor* dY = requireTensor(arg(args, 0), Lb, "dY");
    Tensor* dX = requireTensor(arg(args, 1), Lb, "dX");
    BROTENSOR_API_TRY
        brotensor::round_backward(*dY, *dX);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

// ─── Autoregressive logit sampling ─────────────────────────────────────────

ev::Value jsSampleLogits(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "sampleLogits";
    Tensor* logits = requireTensor(arg(args, 0), Lb, "logits");
    double temperature = argNum(arg(args, 1), 1.0);
    int32_t topK = argInt(arg(args, 2), 0);
    double topP = argNum(arg(args, 3), 1.0);
    uint64_t key = readSeedValue(arg(args, 4), 0, Lb);
    uint64_t counter = readSeedValue(arg(args, 5), 0, Lb);
    Tensor* indices = requireTensor(arg(args, 6), Lb, "indices");
    BROTENSOR_API_TRY
        brotensor::sample_logits(
            *logits, static_cast<float>(temperature), topK, static_cast<float>(topP),
            key, counter, *indices);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

ev::Value jsSampleLogitsInto(ev::Value, std::span<const ev::Value> args) {
    const char* Lb = "sampleLogitsInto";
    Tensor* logits = requireTensor(arg(args, 0), Lb, "logits");
    double temperature = argNum(arg(args, 1), 1.0);
    int32_t topK = argInt(arg(args, 2), 0);
    double topP = argNum(arg(args, 3), 1.0);
    uint64_t key = readSeedValue(arg(args, 4), 0, Lb);
    Tensor* counter = requireTensor(arg(args, 5), Lb, "counter");
    Tensor* scratch = requireTensor(arg(args, 6), Lb, "scratch");
    Tensor* indices = requireTensor(arg(args, 7), Lb, "indices");
    BROTENSOR_API_TRY
        brotensor::sample_logits_into(
            *logits, static_cast<float>(temperature), topK, static_cast<float>(topP),
            key, *counter, *scratch, *indices);
    BROTENSOR_API_CATCH(Lb)
    return ev::undefined();
}

} // namespace

void installTensorAudioB(bronze::Value ns) {
    ev::ObjectBuilder b(ns);
    b.def("pad1dForward", 8, &jsPad1dForward);
    b.def("pad1dBackward", 8, &jsPad1dBackward);
    b.def("conv1d", 13, &jsConv1d);
    b.def("conv1dBackwardInput", 12, &jsConv1dBackwardInput);
    b.def("conv1dBackwardWeight", 12, &jsConv1dBackwardWeight);
    b.def("conv1dBackwardBias", 5, &jsConv1dBackwardBias);
    b.def("conv1dInt8wFp16", 14, &jsConv1dInt8wFp16);
    b.def("convTranspose1dForward", 14, &jsConvTranspose1dForward);
    b.def("convTranspose1dBackwardInput", 13, &jsConvTranspose1dBackwardInput);
    b.def("convTranspose1dBackwardWeight", 13, &jsConvTranspose1dBackwardWeight);
    b.def("convTranspose1dBackwardBias", 5, &jsConvTranspose1dBackwardBias);
    b.def("causalConv1d", 13, &jsCausalConv1d);
    b.def("causalConv1dUpdate", 10, &jsCausalConv1dUpdate);
    b.def("snakeForward", 7, &jsSnakeForward);
    b.def("snakeBackward", 10, &jsSnakeBackward);
    b.def("eluForward", 3, &jsEluForward);
    b.def("eluBackward", 4, &jsEluBackward);
    b.def("leakyReluForward", 3, &jsLeakyReluForward);
    b.def("leakyReluBackward", 4, &jsLeakyReluBackward);
    b.def("vqEncodeForward", 4, &jsVqEncodeForward);
    b.def("vqEncodeBackward", 2, &jsVqEncodeBackward);
    b.def("fsqQuantizeForward", 4, &jsFsqQuantizeForward);
    b.def("fsqQuantizeBackward", 2, &jsFsqQuantizeBackward);
    b.def("resample1dForward", 7, &jsResample1dForward);
    b.def("resample1dBackward", 7, &jsResample1dBackward);
    b.def("logForward", 2, &jsLogForward);
    b.def("logBackward", 3, &jsLogBackward);
    b.def("expForward", 2, &jsExpForward);
    b.def("expBackward", 3, &jsExpBackward);
    b.def("roundForward", 2, &jsRoundForward);
    b.def("roundBackward", 2, &jsRoundBackward);
    b.def("sampleLogits", 7, &jsSampleLogits);
    b.def("sampleLogitsInto", 8, &jsSampleLogitsInto);
}

} // namespace brotensor::api
