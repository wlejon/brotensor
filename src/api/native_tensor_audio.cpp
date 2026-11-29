// native_tensor_audio.cpp — the first half of bro.tensor's audio group: the
// spectral / FFT core, the complex helpers and STFT / iSTFT, bound directly
// onto `bro.tensor` via bronze::embed. The rest of the group lives in
// native_tensor_audio_b.cpp (`installTensorAudioB`).
//
// Complex tensors are FP32 with the bin axis interleaved [re,im,...] — an
// (R, 2*C) tensor.

#include "api_internal.h"

#include <cmath>
#include <cstdint>
#include <span>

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

// ─── Spectral / FFT core ───────────────────────────────────────────────────

ev::Value jsFft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "fft";
    Tensor* x = requireTensor(arg(args, 0), L, "x");
    Tensor* y = requireTensor(arg(args, 1), L, "y");
    BROTENSOR_API_TRY
        brotensor::fft(*x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsIfft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "ifft";
    Tensor* x = requireTensor(arg(args, 0), L, "x");
    Tensor* y = requireTensor(arg(args, 1), L, "y");
    BROTENSOR_API_TRY
        brotensor::ifft(*x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsRfft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "rfft";
    Tensor* x = requireTensor(arg(args, 0), L, "x");
    Tensor* y = requireTensor(arg(args, 1), L, "y");
    BROTENSOR_API_TRY
        brotensor::rfft(*x, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsIrfft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "irfft";
    Tensor* x = requireTensor(arg(args, 0), L, "x");
    int32_t len = argInt(arg(args, 1), 0);
    Tensor* y = requireTensor(arg(args, 2), L, "y");
    BROTENSOR_API_TRY
        brotensor::irfft(*x, len, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsRfftBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "rfftBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    int32_t len = argInt(arg(args, 1), 0);
    Tensor* dX = requireTensor(arg(args, 2), L, "dX");
    BROTENSOR_API_TRY
        brotensor::rfft_backward(*dY, len, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsIrfftBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "irfftBackward";
    Tensor* dY = requireTensor(arg(args, 0), L, "dY");
    Tensor* dX = requireTensor(arg(args, 1), L, "dX");
    BROTENSOR_API_TRY
        brotensor::irfft_backward(*dY, *dX);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexMul(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexMul";
    Tensor* a = requireTensor(arg(args, 0), L, "a");
    Tensor* b = requireTensor(arg(args, 1), L, "b");
    Tensor* y = requireTensor(arg(args, 2), L, "y");
    BROTENSOR_API_TRY
        brotensor::complex_mul(*a, *b, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexMulBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexMulBackward";
    Tensor* a = requireTensor(arg(args, 0), L, "a");
    Tensor* b = requireTensor(arg(args, 1), L, "b");
    Tensor* dY = requireTensor(arg(args, 2), L, "dY");
    Tensor* dA = requireTensor(arg(args, 3), L, "dA");
    Tensor* dB = requireTensor(arg(args, 4), L, "dB");
    BROTENSOR_API_TRY
        brotensor::complex_mul_backward(*a, *b, *dY, *dA, *dB);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexAbs(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexAbs";
    Tensor* z = requireTensor(arg(args, 0), L, "z");
    Tensor* y = requireTensor(arg(args, 1), L, "y");
    BROTENSOR_API_TRY
        brotensor::complex_abs(*z, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexAbsBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexAbsBackward";
    Tensor* z = requireTensor(arg(args, 0), L, "z");
    Tensor* dY = requireTensor(arg(args, 1), L, "dY");
    Tensor* dZ = requireTensor(arg(args, 2), L, "dZ");
    BROTENSOR_API_TRY
        brotensor::complex_abs_backward(*z, *dY, *dZ);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexAngle(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexAngle";
    Tensor* z = requireTensor(arg(args, 0), L, "z");
    Tensor* y = requireTensor(arg(args, 1), L, "y");
    BROTENSOR_API_TRY
        brotensor::complex_angle(*z, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsComplexFromPolar(ev::Value, std::span<const ev::Value> args) {
    const char* L = "complexFromPolar";
    Tensor* mag = requireTensor(arg(args, 0), L, "mag");
    Tensor* phase = requireTensor(arg(args, 1), L, "phase");
    Tensor* y = requireTensor(arg(args, 2), L, "y");
    BROTENSOR_API_TRY
        brotensor::complex_from_polar(*mag, *phase, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ─── STFT / iSTFT ──────────────────────────────────────────────────────────

ev::Value jsStft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "stft";
    Tensor* signal = requireTensor(arg(args, 0), L, "signal");
    Tensor* window = requireTensor(arg(args, 1), L, "window");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t nFft = argInt(arg(args, 3), 0);
    int32_t hopLength = argInt(arg(args, 4), 0);
    int32_t winLength = argInt(arg(args, 5), 0);
    bool center = ev::toBool(arg(args, 6));
    bool normalized = ev::toBool(arg(args, 7));
    Tensor* spec = requireTensor(arg(args, 8), L, "spec");
    BROTENSOR_API_TRY
        brotensor::stft(*signal, *window, N, nFft, hopLength, winLength, center, normalized, *spec);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsStftBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "stftBackward";
    Tensor* dSpec = requireTensor(arg(args, 0), L, "dSpec");
    Tensor* window = requireTensor(arg(args, 1), L, "window");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t signalLen = argInt(arg(args, 3), 0);
    int32_t nFft = argInt(arg(args, 4), 0);
    int32_t hopLength = argInt(arg(args, 5), 0);
    int32_t winLength = argInt(arg(args, 6), 0);
    bool center = ev::toBool(arg(args, 7));
    bool normalized = ev::toBool(arg(args, 8));
    Tensor* dSignal = requireTensor(arg(args, 9), L, "dSignal");
    BROTENSOR_API_TRY
        brotensor::stft_backward(
            *dSpec, *window, N, signalLen, nFft, hopLength, winLength, center, normalized, *dSignal);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsIstft(ev::Value, std::span<const ev::Value> args) {
    const char* L = "istft";
    Tensor* spec = requireTensor(arg(args, 0), L, "spec");
    Tensor* window = requireTensor(arg(args, 1), L, "window");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t signalLen = argInt(arg(args, 3), 0);
    int32_t nFft = argInt(arg(args, 4), 0);
    int32_t hopLength = argInt(arg(args, 5), 0);
    int32_t winLength = argInt(arg(args, 6), 0);
    bool center = ev::toBool(arg(args, 7));
    bool normalized = ev::toBool(arg(args, 8));
    Tensor* signal = requireTensor(arg(args, 9), L, "signal");
    BROTENSOR_API_TRY
        brotensor::istft(
            *spec, *window, N, signalLen, nFft, hopLength, winLength, center, normalized, *signal);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsIstftBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "istftBackward";
    Tensor* dSignal = requireTensor(arg(args, 0), L, "dSignal");
    Tensor* window = requireTensor(arg(args, 1), L, "window");
    int32_t N = argInt(arg(args, 2), 1);
    int32_t signalLen = argInt(arg(args, 3), 0);
    int32_t nFft = argInt(arg(args, 4), 0);
    int32_t hopLength = argInt(arg(args, 5), 0);
    int32_t winLength = argInt(arg(args, 6), 0);
    bool center = ev::toBool(arg(args, 7));
    bool normalized = ev::toBool(arg(args, 8));
    Tensor* dSpec = requireTensor(arg(args, 9), L, "dSpec");
    BROTENSOR_API_TRY
        brotensor::istft_backward(
            *dSignal, *window, N, signalLen, nFft, hopLength, winLength, center, normalized, *dSpec);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

} // namespace

void installTensorAudio(bronze::Value ns) {
    ev::ObjectBuilder b(ns);
    b.def("fft", 2, &jsFft);
    b.def("ifft", 2, &jsIfft);
    b.def("rfft", 2, &jsRfft);
    b.def("irfft", 3, &jsIrfft);
    b.def("rfftBackward", 3, &jsRfftBackward);
    b.def("irfftBackward", 2, &jsIrfftBackward);
    b.def("complexMul", 3, &jsComplexMul);
    b.def("complexMulBackward", 5, &jsComplexMulBackward);
    b.def("complexAbs", 2, &jsComplexAbs);
    b.def("complexAbsBackward", 3, &jsComplexAbsBackward);
    b.def("complexAngle", 2, &jsComplexAngle);
    b.def("complexFromPolar", 3, &jsComplexFromPolar);
    b.def("stft", 9, &jsStft);
    b.def("stftBackward", 10, &jsStftBackward);
    b.def("istft", 10, &jsIstft);
    b.def("istftBackward", 10, &jsIstftBackward);
}

} // namespace brotensor::api
