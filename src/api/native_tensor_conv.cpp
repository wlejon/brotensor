// native_tensor_conv.cpp — the `conv` group of bro.tensor: the 2-D spatial
// family (interp2d backward, pad2d/slice2d, max-pool/adaptive-avg-pool,
// transposed conv2d, conv3d, window partition/reverse, spatial merge, batch
// norm, image preprocessing), bound directly onto `bro.tensor` via bronze::embed.

#include "api_internal.h"
#include "native_tensor_extra_util.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;
using brotensor::Dtype;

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

uint8_t byteFromDouble(double d) {
    if (!std::isfinite(d) || d == 0.0) return 0;
    if (d >= -2147483648.0 && d <= 2147483647.0) {
        return static_cast<uint8_t>(static_cast<int32_t>(std::trunc(d)) & 0xFF);
    }
    double m = std::fmod(std::trunc(d), 256.0);
    if (m < 0.0) m += 256.0;
    return static_cast<uint8_t>(m);
}

// Transposed-conv geometry (torch ConvTranspose2d): positive kernel, stride,
// dilation and groups dividing both channel counts; the output extent is
//   (in-1)*s - 2p + d*(k-1) + op + 1.
void convTGeom(const char* L, int64_t C_in, int64_t C_out, int64_t H, int64_t W,
               int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
               int64_t opH, int64_t opW, int64_t dH, int64_t dW, int64_t groups,
               int64_t& H_out, int64_t& W_out) {
    needPositive(L, {kH, kW, sH, sW, dH, dW, groups});
    needNonNegative(L, {C_in, C_out, H, W, pH, pW, opH, opW});
    if (C_in % groups != 0 || C_out % groups != 0) {
        setError(std::string(L) + ": groups must divide C_in and C_out");
    }
    H_out = (H - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1;
    W_out = (W - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1;
    if (H_out < 0) H_out = 0;
    if (W_out < 0) W_out = 0;
}

// Idx values address the per-channel H*W input plane on the device: read
// them back and range-check them (-1 = "all padding" is skipped by the op).
void needPoolIndices(const char* L, const Tensor* idx, int64_t n, int64_t plane) {
    if (idx->dtype != Dtype::INT32) {
        setError(std::string(L) + ": Idx must be INT32 (the forward's output)");
    }
    needElems(L, "Idx", idx, n);
    if (n == 0) return;
    Tensor host;
    BROTENSOR_API_TRY
        host = idx->to(brotensor::Device::CPU);
    BROTENSOR_API_CATCH(L)
    const auto* v = static_cast<const int32_t*>(host.host_raw());
    for (int64_t i = 0; i < n; ++i) {
        if (v[i] < -1 || v[i] >= plane) {
            setError(std::string(L) + ": Idx[" + std::to_string(i) + "] = " +
                     std::to_string(v[i]) + " is outside the " + std::to_string(plane) +
                     "-pixel input plane");
        }
    }
}

void runImageU8ToF32(const char* L, const uint8_t* src, int32_t N, int32_t H, int32_t W,
                     int32_t C, int64_t want, double scale, double bias, Tensor* yt) {
    if (want > INT_MAX) {
        setError(std::string(L) + ": N*H*W*C exceeds INT_MAX");
    }
    BROTENSOR_API_TRY
        const brotensor::Device dev = yt->data ? yt->device : brotensor::default_device();
        if (dev == brotensor::Device::CPU || want == 0) {
            brotensor::image_u8_to_f32_nhwc_to_nchw(
                src, N, H, W, C, static_cast<float>(scale), static_cast<float>(bias), *yt);
        } else {
            Tensor staged = Tensor::zeros_on(
                brotensor::Device::CPU, static_cast<int>(want), 1, Dtype::INT8);
            std::memcpy(staged.host_raw_mut(), src, static_cast<size_t>(want));
            staged = staged.to(dev);
            brotensor::image_u8_to_f32_nhwc_to_nchw(
                static_cast<const uint8_t*>(staged.data),
                N, H, W, C, static_cast<float>(scale), static_cast<float>(bias), *yt);
        }
    BROTENSOR_API_CATCH(L)
}

// ---- interp2d backward -----------------------------------------------------

ev::Value jsInterp2dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "interp2dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H_in = argInt(arg(args, 3), 0);
    int32_t W_in = argInt(arg(args, 4), 0);
    int32_t H_out = argInt(arg(args, 5), 0);
    int32_t W_out = argInt(arg(args, 6), 0);
    int32_t mode = argInt(arg(args, 7), 1);
    Tensor* dX = requireTensor(arg(args, 8), L, "dX");
    needNonNegative(L, {N, C, H_in, W_in});
    needElems(L, "dY", dY, elems({N, C, H_out, W_out}));
    BROTENSOR_API_TRY
        brotensor::interp2d_backward(*dY, N, C, H_in, W_in, H_out, W_out, mode, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- pad2d / slice2d -------------------------------------------------------

ev::Value jsPad2dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "pad2dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t padT = argInt(arg(args, 5), 0);
    int32_t padB = argInt(arg(args, 6), 0);
    int32_t padL = argInt(arg(args, 7), 0);
    int32_t padR = argInt(arg(args, 8), 0);
    int32_t mode = argInt(arg(args, 9), 0);
    Tensor* y = requireTensor(arg(args, 10), L, "Y");
    needNonNegative(L, {padT, padB, padL, padR});
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::pad2d_forward(*x, N, C, H, W, padT, padB, padL, padR, mode, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsPad2dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "pad2dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t padT = argInt(arg(args, 5), 0);
    int32_t padB = argInt(arg(args, 6), 0);
    int32_t padL = argInt(arg(args, 7), 0);
    int32_t padR = argInt(arg(args, 8), 0);
    int32_t mode = argInt(arg(args, 9), 0);
    Tensor* dX = requireTensor(arg(args, 10), L, "dX");
    needNonNegative(L, {N, C, H, W, padT, padB, padL, padR});
    needElems(L, "dY", dY, elems({N, C, static_cast<int64_t>(H) + padT + padB,
                                  static_cast<int64_t>(W) + padL + padR}));
    BROTENSOR_API_TRY
        brotensor::pad2d_backward(*dY, N, C, H, W, padT, padB, padL, padR, mode, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsSlice2dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "slice2dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t h0 = argInt(arg(args, 5), 0);
    int32_t w0 = argInt(arg(args, 6), 0);
    int32_t H_out = argInt(arg(args, 7), 0);
    int32_t W_out = argInt(arg(args, 8), 0);
    Tensor* y = requireTensor(arg(args, 9), L, "Y");
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::slice2d_forward(*x, N, C, H, W, h0, w0, H_out, W_out, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsSlice2dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "slice2dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t h0 = argInt(arg(args, 5), 0);
    int32_t w0 = argInt(arg(args, 6), 0);
    int32_t H_out = argInt(arg(args, 7), 0);
    int32_t W_out = argInt(arg(args, 8), 0);
    Tensor* dX = requireTensor(arg(args, 9), L, "dX");
    needElems(L, "dY", dY, elems({N, C, H_out, W_out}));
    BROTENSOR_API_TRY
        brotensor::slice2d_backward(*dY, N, C, H, W, h0, w0, H_out, W_out, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- max pool / adaptive average pool --------------------------------------

ev::Value jsMaxPool2dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "maxPool2dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t kH = argInt(arg(args, 5), 0);
    int32_t kW = argInt(arg(args, 6), 0);
    int32_t sH = argInt(arg(args, 7), 1);
    int32_t sW = argInt(arg(args, 8), 1);
    int32_t padH = argInt(arg(args, 9), 0);
    int32_t padW = argInt(arg(args, 10), 0);
    Tensor* y = requireTensor(arg(args, 11), L, "Y");
    Tensor* idx = requireTensor(arg(args, 12), L, "Idx");
    needPositive(L, {kH, kW, sH, sW});
    needNonNegative(L, {padH, padW});
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::max_pool2d_forward(*x, N, C, H, W, kH, kW, sH, sW, padH, padW, *y, *idx);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsMaxPool2dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "maxPool2dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    Tensor* idx = requireTensor(arg(args, 1), L, "Idx");
    int32_t N = argInt(arg(args, 2), 0);
    int32_t C = argInt(arg(args, 3), 0);
    int32_t H = argInt(arg(args, 4), 0);
    int32_t W = argInt(arg(args, 5), 0);
    int32_t H_out = argInt(arg(args, 6), 0);
    int32_t W_out = argInt(arg(args, 7), 0);
    Tensor* dX = requireTensor(arg(args, 8), L, "dX");
    needNonNegative(L, {N, C, H, W});
    const int64_t n = elems({N, C, H_out, W_out});
    needElems(L, "dY", dY, n);
    needPoolIndices(L, idx, n, elems({H, W}));
    BROTENSOR_API_TRY
        brotensor::max_pool2d_backward(*dY, *idx, N, C, H, W, H_out, W_out, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsAdaptiveAvgPool2dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "adaptiveAvgPool2dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t H_out = argInt(arg(args, 5), 0);
    int32_t W_out = argInt(arg(args, 6), 0);
    Tensor* y = requireTensor(arg(args, 7), L, "Y");
    needPositive(L, {H_out, W_out});
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::adaptive_avg_pool2d_forward(*x, N, C, H, W, H_out, W_out, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsAdaptiveAvgPool2dBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "adaptiveAvgPool2dBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t H_out = argInt(arg(args, 5), 0);
    int32_t W_out = argInt(arg(args, 6), 0);
    Tensor* dX = requireTensor(arg(args, 7), L, "dX");
    needPositive(L, {H_out, W_out});
    needNonNegative(L, {N, C, H, W});
    needElems(L, "dY", dY, elems({N, C, H_out, W_out}));
    BROTENSOR_API_TRY
        brotensor::adaptive_avg_pool2d_backward(*dY, N, C, H, W, H_out, W_out, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- transposed conv2d -----------------------------------------------------

ev::Value jsConvTranspose2dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "convTranspose2dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* wt = requireTensor(arg(args, 1), L, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), L, "bias");
    int32_t N = argInt(arg(args, 3), 0);
    int32_t C_in = argInt(arg(args, 4), 0);
    int32_t H = argInt(arg(args, 5), 0);
    int32_t W = argInt(arg(args, 6), 0);
    int32_t C_out = argInt(arg(args, 7), 0);
    int32_t kH = argInt(arg(args, 8), 0);
    int32_t kW = argInt(arg(args, 9), 0);
    int32_t sH = argInt(arg(args, 10), 1);
    int32_t sW = argInt(arg(args, 11), 1);
    int32_t pH = argInt(arg(args, 12), 0);
    int32_t pW = argInt(arg(args, 13), 0);
    int32_t opH = argInt(arg(args, 14), 0);
    int32_t opW = argInt(arg(args, 15), 0);
    int32_t dH = argInt(arg(args, 16), 1);
    int32_t dW = argInt(arg(args, 17), 1);
    int32_t groups = argInt(arg(args, 18), 1);
    Tensor* y = requireTensor(arg(args, 19), L, "Y");
    int64_t H_out = 0, W_out = 0;
    convTGeom(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, opH, opW, dH, dW, groups, H_out, W_out);
    needOperands(L, x, {
        {"X", x, elems({N, C_in, H, W})},
        {"Wt", wt, elems({C_in, C_out / groups, kH, kW})},
        {"bias", bias, C_out},
    });
    BROTENSOR_API_TRY
        brotensor::conv_transpose2d_forward(
            *x, *wt, bias, N, C_in, H, W, C_out, kH, kW,
            sH, sW, pH, pW, opH, opW, dH, dW, groups, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsConvTranspose2dBackwardInput(ev::Value, std::span<const ev::Value> args) {
    const char* L = "convTranspose2dBackwardInput";
    Tensor* wt = requireTensor(arg(args, 0), L, "Wt");
    Tensor* dY = requireTensor(arg(args, 1), L, "dY");
    int32_t N = argInt(arg(args, 2), 0);
    int32_t C_in = argInt(arg(args, 3), 0);
    int32_t H = argInt(arg(args, 4), 0);
    int32_t W = argInt(arg(args, 5), 0);
    int32_t C_out = argInt(arg(args, 6), 0);
    int32_t kH = argInt(arg(args, 7), 0);
    int32_t kW = argInt(arg(args, 8), 0);
    int32_t sH = argInt(arg(args, 9), 1);
    int32_t sW = argInt(arg(args, 10), 1);
    int32_t pH = argInt(arg(args, 11), 0);
    int32_t pW = argInt(arg(args, 12), 0);
    int32_t opH = argInt(arg(args, 13), 0);
    int32_t opW = argInt(arg(args, 14), 0);
    int32_t dH = argInt(arg(args, 15), 1);
    int32_t dW = argInt(arg(args, 16), 1);
    int32_t groups = argInt(arg(args, 17), 1);
    Tensor* dX = requireTensor(arg(args, 18), L, "dX");
    int64_t H_out = 0, W_out = 0;
    convTGeom(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, opH, opW, dH, dW, groups, H_out, W_out);
    needNonNegative(L, {N});
    needOperands(L, wt, {
        {"Wt", wt, elems({C_in, C_out / groups, kH, kW})},
        {"dY", dY, elems({N, C_out, H_out, W_out})},
    });
    BROTENSOR_API_TRY
        brotensor::conv_transpose2d_backward_input(
            *wt, *dY, N, C_in, H, W, C_out, kH, kW,
            sH, sW, pH, pW, opH, opW, dH, dW, groups, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsConvTranspose2dBackwardWeight(ev::Value, std::span<const ev::Value> args) {
    const char* L = "convTranspose2dBackwardWeight";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* dY = requireTensor(arg(args, 1), L, "dY");
    int32_t N = argInt(arg(args, 2), 0);
    int32_t C_in = argInt(arg(args, 3), 0);
    int32_t H = argInt(arg(args, 4), 0);
    int32_t W = argInt(arg(args, 5), 0);
    int32_t C_out = argInt(arg(args, 6), 0);
    int32_t kH = argInt(arg(args, 7), 0);
    int32_t kW = argInt(arg(args, 8), 0);
    int32_t sH = argInt(arg(args, 9), 1);
    int32_t sW = argInt(arg(args, 10), 1);
    int32_t pH = argInt(arg(args, 11), 0);
    int32_t pW = argInt(arg(args, 12), 0);
    int32_t opH = argInt(arg(args, 13), 0);
    int32_t opW = argInt(arg(args, 14), 0);
    int32_t dH = argInt(arg(args, 15), 1);
    int32_t dW = argInt(arg(args, 16), 1);
    int32_t groups = argInt(arg(args, 17), 1);
    Tensor* dWt = requireTensor(arg(args, 18), L, "dWt");
    int64_t H_out = 0, W_out = 0;
    convTGeom(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, opH, opW, dH, dW, groups, H_out, W_out);
    needNonNegative(L, {N});
    // dWt accumulates — "pre-zeroed by caller".
    needOperands(L, x, {
        {"X", x, elems({N, C_in, H, W})},
        {"dY", dY, elems({N, C_out, H_out, W_out})},
        {"dWt", dWt, elems({C_in, C_out / groups, kH, kW})},
    });
    BROTENSOR_API_TRY
        brotensor::conv_transpose2d_backward_weight(
            *x, *dY, N, C_in, H, W, C_out, kH, kW,
            sH, sW, pH, pW, opH, opW, dH, dW, groups, *dWt);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsConvTranspose2dBackwardBias(ev::Value, std::span<const ev::Value> args) {
    const char* L = "convTranspose2dBackwardBias";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C_out = argInt(arg(args, 2), 0);
    int32_t H_out = argInt(arg(args, 3), 0);
    int32_t W_out = argInt(arg(args, 4), 0);
    Tensor* dB = requireTensor(arg(args, 5), L, "dB");
    needOperands(L, dY, {{"dY", dY, elems({N, C_out, H_out, W_out})}, {"dB", dB, C_out}});
    BROTENSOR_API_TRY
        brotensor::conv_transpose2d_backward_bias(*dY, N, C_out, H_out, W_out, *dB);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- conv3d (NCTHW) --------------------------------------------------------

ev::Value jsConv3dForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "conv3dForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* wt = requireTensor(arg(args, 1), L, "Wt");
    Tensor* bias = optionalTensor(arg(args, 2), L, "bias");
    int32_t N = argInt(arg(args, 3), 0);
    int32_t C_in = argInt(arg(args, 4), 0);
    int32_t T_in = argInt(arg(args, 5), 0);
    int32_t H = argInt(arg(args, 6), 0);
    int32_t W = argInt(arg(args, 7), 0);
    int32_t C_out = argInt(arg(args, 8), 0);
    int32_t kT = argInt(arg(args, 9), 0);
    int32_t kH = argInt(arg(args, 10), 0);
    int32_t kW = argInt(arg(args, 11), 0);
    int32_t sT = argInt(arg(args, 12), 1);
    int32_t sH = argInt(arg(args, 13), 1);
    int32_t sW = argInt(arg(args, 14), 1);
    int32_t pT = argInt(arg(args, 15), 0);
    int32_t pH = argInt(arg(args, 16), 0);
    int32_t pW = argInt(arg(args, 17), 0);
    int32_t dT = argInt(arg(args, 18), 1);
    int32_t dH = argInt(arg(args, 19), 1);
    int32_t dW = argInt(arg(args, 20), 1);
    int32_t groups = argInt(arg(args, 21), 1);
    Tensor* y = requireTensor(arg(args, 22), L, "Y");
    // conv2d's geometry on (H, W) plus the same rules on T.
    int64_t H_out = 0, W_out = 0;
    convGeom2d(L, C_in, C_out, H, W, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
    needPositive(L, {kT, sT, dT});
    needNonNegative(L, {N, T_in, pT});
    needOperands(L, x, {
        {"X", x, elems({N, C_in, T_in, H, W})},
        {"Wt", wt, elems({C_out, C_in / groups, kT, kH, kW})},
        {"bias", bias, C_out},
    });
    BROTENSOR_API_TRY
        brotensor::conv3d_forward(
            *x, *wt, bias, N, C_in, T_in, H, W, C_out, kT, kH, kW,
            sT, sH, sW, pT, pH, pW, dT, dH, dW, groups, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- window partition / reverse / 2x2 spatial merge ------------------------

ev::Value jsWindowPartitionForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "windowPartitionForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t window = argInt(arg(args, 5), 0);
    Tensor* y = requireTensor(arg(args, 6), L, "Y");
    needPositive(L, {window});
    if (H % window != 0 || W % window != 0) {
        setError("windowPartitionForward: H and W must be multiples of window");
    }
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::window_partition_forward(*x, N, C, H, W, window, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsWindowReverseForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "windowReverseForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    int32_t window = argInt(arg(args, 5), 0);
    Tensor* y = requireTensor(arg(args, 6), L, "Y");
    needPositive(L, {window});
    if (H % window != 0 || W % window != 0) {
        setError("windowReverseForward: H and W must be multiples of window");
    }
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::window_reverse_forward(*x, N, C, H, W, window, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsSpatialMerge2x2Forward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "spatialMerge2x2Forward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    int32_t N = argInt(arg(args, 1), 0);
    int32_t C = argInt(arg(args, 2), 0);
    int32_t H = argInt(arg(args, 3), 0);
    int32_t W = argInt(arg(args, 4), 0);
    Tensor* y = requireTensor(arg(args, 5), L, "Y");
    bool channelMajor = ev::toBool(arg(args, 6));
    if (H % 2 != 0 || W % 2 != 0) {
        setError("spatialMerge2x2Forward: H and W must be even");
    }
    needElems(L, "X", x, elems({N, C, H, W}));
    BROTENSOR_API_TRY
        brotensor::spatial_merge_2x2_forward(*x, N, C, H, W, channelMajor, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- batch norm ------------------------------------------------------------

ev::Value jsBatchNormForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "batchNormForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* gamma = requireTensor(arg(args, 1), L, "gamma");
    Tensor* beta = requireTensor(arg(args, 2), L, "beta");
    Tensor* runningMean = requireTensor(arg(args, 3), L, "runningMean");
    Tensor* runningVar = requireTensor(arg(args, 4), L, "runningVar");
    int32_t N = argInt(arg(args, 5), 0);
    int32_t C = argInt(arg(args, 6), 0);
    int32_t H = argInt(arg(args, 7), 0);
    int32_t W = argInt(arg(args, 8), 0);
    double eps = argNum(arg(args, 9), 0.00001);
    double momentum = argNum(arg(args, 10), 0.1);
    Tensor* y = requireTensor(arg(args, 11), L, "Y");
    Tensor* savedMean = requireTensor(arg(args, 12), L, "savedMean");
    Tensor* savedRstd = requireTensor(arg(args, 13), L, "savedRstd");
    needOperands(L, x, {
        {"X", x, elems({N, C, H, W})},
        {"gamma", gamma, C},
        {"beta", beta, C},
        {"runningMean", runningMean, C},
        {"runningVar", runningVar, C},
    });
    BROTENSOR_API_TRY
        brotensor::batch_norm_forward(
            *x, *gamma, *beta, *runningMean, *runningVar,
            N, C, H, W, static_cast<float>(eps), static_cast<float>(momentum),
            *y, *savedMean, *savedRstd);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsBatchNormBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "batchNormBackward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* gamma = requireTensor(arg(args, 1), L, "gamma");
    Tensor* savedMean = requireTensor(arg(args, 2), L, "savedMean");
    Tensor* savedRstd = requireTensor(arg(args, 3), L, "savedRstd");
    Tensor* dY = requireTensor(arg(args, 4), L, "dY");
    int32_t N = argInt(arg(args, 5), 0);
    int32_t C = argInt(arg(args, 6), 0);
    int32_t H = argInt(arg(args, 7), 0);
    int32_t W = argInt(arg(args, 8), 0);
    Tensor* dX = requireTensor(arg(args, 9), L, "dX");
    Tensor* dGamma = requireTensor(arg(args, 10), L, "dGamma");
    Tensor* dBeta = requireTensor(arg(args, 11), L, "dBeta");
    const int64_t n = elems({N, C, H, W});
    // savedMean/savedRstd are the forward's FP32 caches; dGamma/dBeta accumulate.
    needOperands(L, x, {
        {"X", x, n},
        {"dY", dY, n},
        {"gamma", gamma, C},
        {"dGamma", dGamma, C},
        {"dBeta", dBeta, C},
    });
    needMask(L, savedMean, C, "savedMean");
    needMask(L, savedRstd, C, "savedRstd");
    BROTENSOR_API_TRY
        brotensor::batch_norm_backward(
            *x, *gamma, *savedMean, *savedRstd, *dY, N, C, H, W, *dX, *dGamma, *dBeta);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsBatchNormInference(ev::Value, std::span<const ev::Value> args) {
    const char* L = "batchNormInference";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* gamma = requireTensor(arg(args, 1), L, "gamma");
    Tensor* beta = requireTensor(arg(args, 2), L, "beta");
    Tensor* runningMean = requireTensor(arg(args, 3), L, "runningMean");
    Tensor* runningVar = requireTensor(arg(args, 4), L, "runningVar");
    int32_t N = argInt(arg(args, 5), 0);
    int32_t C = argInt(arg(args, 6), 0);
    int32_t H = argInt(arg(args, 7), 0);
    int32_t W = argInt(arg(args, 8), 0);
    double eps = argNum(arg(args, 9), 0.00001);
    Tensor* y = requireTensor(arg(args, 10), L, "Y");
    needOperands(L, x, {
        {"X", x, elems({N, C, H, W})},
        {"gamma", gamma, C},
        {"beta", beta, C},
        {"runningMean", runningMean, C},
        {"runningVar", runningVar, C},
    });
    BROTENSOR_API_TRY
        brotensor::batch_norm_inference(
            *x, *gamma, *beta, *runningMean, *runningVar,
            N, C, H, W, static_cast<float>(eps), *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- image preprocessing ---------------------------------------------------

ev::Value jsImageNormalize(ev::Value, std::span<const ev::Value> args) {
    const char* L = "imageNormalize";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* mean = requireTensor(arg(args, 1), L, "mean");
    Tensor* std_ = requireTensor(arg(args, 2), L, "std");
    int32_t N = argInt(arg(args, 3), 0);
    int32_t C = argInt(arg(args, 4), 0);
    int32_t H = argInt(arg(args, 5), 0);
    int32_t W = argInt(arg(args, 6), 0);
    Tensor* y = requireTensor(arg(args, 7), L, "Y");
    needOperands(L, x, {
        {"X", x, elems({N, C, H, W})},
        {"mean", mean, C},
        {"std", std_, C},
    });
    BROTENSOR_API_TRY
        brotensor::image_normalize(*x, *mean, *std_, N, C, H, W, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsImageU8ToF32NhwcToNchw(ev::Value, std::span<const ev::Value> args) {
    const char* L = "imageU8ToF32NhwcToNchw";
    ev::Persistent srcPin(arg(args, 0));
    ev::Persistent yPin(arg(args, 7));
    int32_t N = argInt(arg(args, 1), 0);
    int32_t H = argInt(arg(args, 2), 0);
    int32_t W = argInt(arg(args, 3), 0);
    int32_t C = argInt(arg(args, 4), 0);
    double scale = argNum(arg(args, 5), 1.0);
    double bias = argNum(arg(args, 6), 0.0);
    Tensor* yt = requireTensor(yPin.get(), L, "Y");
    if (N < 0 || H < 0 || W < 0 || C < 0) {
        setError(std::string(L) + ": negative dimension");
    }
    const int64_t want = extra::prod({N, H, W, C});

    if (ev::isTypedArray(srcPin.get())) {
        ev::TypedArrayInfo ta = ev::typedArrayInfo(srcPin.get());
        if (ta.elementKind != ev::elements::Uint8) {
            ev::throwTypeError(std::string(L) + ": src must be a Uint8Array");
        }
        if (static_cast<int64_t>(ta.byteLength) < want) {
            setError(std::string(L) + ": src holds " + std::to_string(ta.byteLength) +
                     " bytes, need " + std::to_string(want));
        }
        runImageU8ToF32(L, reinterpret_cast<const uint8_t*>(ta.data), N, H, W, C, want, scale, bias, yt);
        return ev::undefined();
    }

    if (ev::isObject(srcPin.get())) {
        ev::Value lenVal = ev::getProperty(srcPin.get(), "length");
        if (!ev::isNumber(lenVal)) {
            ev::throwTypeError(std::string(L) + ": src must be a Uint8Array");
        }
        double lenD = ev::toDouble(lenVal);
        if (!std::isfinite(lenD) || lenD < 0.0 || lenD > 4294967295.0) {
            ev::throwRangeError(std::string(L) + ": invalid array length");
        }
        uint32_t len = static_cast<uint32_t>(lenD);
        if (static_cast<int64_t>(len) < want) {
            setError(std::string(L) + ": src holds " + std::to_string(len) +
                     " bytes, need " + std::to_string(want));
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(want));
        for (int64_t i = 0; i < want; ++i) {
            bytes[static_cast<size_t>(i)] =
                byteFromDouble(ev::toDouble(ev::getElement(srcPin.get(), static_cast<uint32_t>(i))));
        }
        yt = requireTensor(yPin.get(), L, "Y");
        runImageU8ToF32(L, bytes.data(), N, H, W, C, want, scale, bias, yt);
        return ev::undefined();
    }

    ev::throwTypeError(std::string(L) + ": src must be a Uint8Array");
}

} // namespace

void installTensorConv(bronze::Value ns) {
    ev::ObjectBuilder b(ns);
    b.def("interp2dBackward", 9, &jsInterp2dBackward);
    b.def("pad2dForward", 11, &jsPad2dForward);
    b.def("pad2dBackward", 11, &jsPad2dBackward);
    b.def("slice2dForward", 10, &jsSlice2dForward);
    b.def("slice2dBackward", 10, &jsSlice2dBackward);
    b.def("maxPool2dForward", 13, &jsMaxPool2dForward);
    b.def("maxPool2dBackward", 9, &jsMaxPool2dBackward);
    b.def("adaptiveAvgPool2dForward", 8, &jsAdaptiveAvgPool2dForward);
    b.def("adaptiveAvgPool2dBackward", 8, &jsAdaptiveAvgPool2dBackward);
    b.def("convTranspose2dForward", 20, &jsConvTranspose2dForward);
    b.def("convTranspose2dBackwardInput", 19, &jsConvTranspose2dBackwardInput);
    b.def("convTranspose2dBackwardWeight", 19, &jsConvTranspose2dBackwardWeight);
    b.def("convTranspose2dBackwardBias", 6, &jsConvTranspose2dBackwardBias);
    b.def("conv3dForward", 23, &jsConv3dForward);
    b.def("windowPartitionForward", 7, &jsWindowPartitionForward);
    b.def("windowReverseForward", 7, &jsWindowReverseForward);
    b.def("spatialMerge2x2Forward", 7, &jsSpatialMerge2x2Forward);
    b.def("batchNormForward", 14, &jsBatchNormForward);
    b.def("batchNormBackward", 12, &jsBatchNormBackward);
    b.def("batchNormInference", 11, &jsBatchNormInference);
    b.def("imageNormalize", 8, &jsImageNormalize);
    b.def("imageU8ToF32NhwcToNchw", 8, &jsImageU8ToF32NhwcToNchw);
}

} // namespace brotensor::api
