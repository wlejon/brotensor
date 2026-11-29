// native_tensor_int8.cpp — INT8 / GGUF-quant bindings for bro.tensor.
//
// Every op except quantizeInt8PerRowHost is GPU-only: on a CPU-only build the
// dispatcher throws "not implemented on CPU", which BROTENSOR_API_CATCH surfaces
// as a JS Error.

#include "api_internal.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

inline bronze::Value argAt(std::span<const bronze::Value> a, size_t i) {
    return i < a.size() ? a[i] : ev::undefined();
}

inline int32_t toInt32Js(double d) {
    if (!std::isfinite(d) || d == 0.0) return 0;
    double t = std::trunc(d);
    double rem = std::fmod(t, 4294967296.0);
    if (rem < 0.0) rem += 4294967296.0;
    return static_cast<int32_t>(static_cast<uint32_t>(rem));
}

inline int32_t intArg(bronze::Value v, int32_t def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return toInt32Js(ev::toDouble(v));
}

inline double numArg(bronze::Value v, double def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

inline bool boolArg(bronze::Value v, bool def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toBool(v);
}

inline void needBias(const char* L, const char* name, const Tensor* b, int64_t out) {
    if (b) needElems(L, name, b, out);
}

template <void (*Op)(const Tensor&, Tensor&)>
void defDequant(ev::ObjectBuilder& b, const char* name, const char* label, const char* wName) {
    b.def(name, 2, [name, label, wName](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        Tensor* wq = requireTensor(argAt(a, 0), label, wName);
        Tensor* wfp16 = requireTensor(argAt(a, 1), label, "W_fp16");
        BROTENSOR_API_TRY
            Op(*wq, *wfp16);
        BROTENSOR_API_CATCH(name)
        return ev::undefined();
    });
}

template <void (*Op)(const Tensor&, const Tensor*, const Tensor&, Tensor&)>
void defLinearQuant(ev::ObjectBuilder& b, const char* name, const char* label,
                    const char* wName, const char* xName, const char* yName) {
    b.def(name, 4, [name, label, wName, xName, yName](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        Tensor* wq = requireTensor(argAt(a, 0), label, wName);
        Tensor* bias = optionalTensor(argAt(a, 1), label, "bias");
        Tensor* x = requireTensor(argAt(a, 2), label, xName);
        Tensor* y = requireTensor(argAt(a, 3), label, yName);
        BROTENSOR_API_TRY
            Op(*wq, bias, *x, *y);
        BROTENSOR_API_CATCH(name)
        return ev::undefined();
    });
}

} // namespace

void installTensorInt8(bronze::Value ns) {
    ev::ObjectBuilder b(ns);

    // ---- GGUF k-quant dequant ----------------------------------------------
    defDequant<brotensor::dequant_q4k_to_fp16>(
        b, "dequantQ4kToFp16", "dequantQ4kToFp16(W_q4k, W_fp16)", "W_q4k");
    defDequant<brotensor::dequant_q6k_to_fp16>(
        b, "dequantQ6kToFp16", "dequantQ6kToFp16(W_q6k, W_fp16)", "W_q6k");
    defDequant<brotensor::dequant_q8_0_to_fp16>(
        b, "dequantQ8_0ToFp16", "dequantQ8_0ToFp16(W_q8_0, W_fp16)", "W_q8_0");

    // ---- GGUF k-quant weight-only linear -----------------------------------
    defLinearQuant<brotensor::linear_forward_q4k_fp16>(
        b, "linearForwardQ4kFp16", "linearForwardQ4kFp16(W_q4k,bias|null,x,y)", "W_q4k", "x", "y");
    defLinearQuant<brotensor::linear_forward_q6k_fp16>(
        b, "linearForwardQ6kFp16", "linearForwardQ6kFp16(W_q6k,bias|null,x,y)", "W_q6k", "x", "y");
    defLinearQuant<brotensor::linear_forward_q8_0_fp16>(
        b, "linearForwardQ8_0Fp16", "linearForwardQ8_0Fp16(W_q8_0,bias|null,x,y)", "W_q8_0", "x", "y");
    defLinearQuant<brotensor::linear_forward_batched_q4k_fp16>(
        b, "linearForwardBatchedQ4kFp16", "linearForwardBatchedQ4kFp16(W_q4k,bias|null,X_BD,Y_BD)",
        "W_q4k", "X_BD", "Y_BD");
    defLinearQuant<brotensor::linear_forward_batched_q6k_fp16>(
        b, "linearForwardBatchedQ6kFp16", "linearForwardBatchedQ6kFp16(W_q6k,bias|null,X_BD,Y_BD)",
        "W_q6k", "X_BD", "Y_BD");
    defLinearQuant<brotensor::linear_forward_batched_q8_0_fp16>(
        b, "linearForwardBatchedQ8_0Fp16", "linearForwardBatchedQ8_0Fp16(W_q8_0,bias|null,X_BD,Y_BD)",
        "W_q8_0", "X_BD", "Y_BD");

    // ---- W8A16 host quantiser ----------------------------------------------
    b.def("quantizeInt8PerRowHost", 3, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "quantizeInt8PerRowHost(W_fp16:Uint16Array, out, in)";
        bronze::Value wVal = argAt(a, 0);
        ev::TypedArrayInfo ta = ev::typedArrayInfo(wVal);
        if (!ta || ta.elementKind != ev::elements::Uint16) {
            ev::throwTypeError(std::string(L) + ": W_fp16 must be a Uint16Array (binary16 bit pattern)");
        }
        const int32_t out = intArg(argAt(a, 1), 0);
        const int32_t in = intArg(argAt(a, 2), 0);
        if (out <= 0 || in <= 0) {
            ev::throwRangeError(std::string(L) + ": out, in must be > 0");
        }
        const uint64_t count = static_cast<uint64_t>(out) * static_cast<uint64_t>(in);
        if (static_cast<uint64_t>(ta.elementCount) < count || count > UINT32_MAX) {
            ev::throwRangeError(std::string(L) + ": W_fp16 view too small for (out, in)");
        }

        // Consume ta.data BEFORE any allocating bronze::embed call.
        std::vector<int8_t> weights(static_cast<size_t>(count));
        std::vector<float> scales(static_cast<size_t>(out));
        BROTENSOR_API_TRY
            brotensor::quantize_int8_per_row_host(reinterpret_cast<const uint16_t*>(ta.data), out, in,
                                                  weights.data(), scales.data());
        BROTENSOR_API_CATCH("quantizeInt8PerRowHost")

        ev::Persistent weightsArr(ev::createTypedArray(ev::elements::Int8, static_cast<uint32_t>(count)));
        ev::fillTypedArray(weightsArr.get(),
                           std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()), weights.size()));
        ev::Persistent scalesArr(ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(out)));
        ev::fillTypedArray(scalesArr.get(),
                           std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(scales.data()),
                                                    scales.size() * sizeof(float)));
        ev::ObjectBuilder res;
        res.set("weights", weightsArr.get());
        res.set("scales", scalesArr.get());
        return res.build();
    });

    // ---- W8A16 dense -------------------------------------------------------
    b.def("matmulInt8wFp16", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "matmulInt8wFp16(W_int8,scales,X,Y)";
        Tensor* W = requireTensor(argAt(a, 0), L, "W_int8");
        Tensor* scales = requireTensor(argAt(a, 1), L, "scales");
        Tensor* X = requireTensor(argAt(a, 2), L, "X");
        Tensor* Y = requireTensor(argAt(a, 3), L, "Y");
        BROTENSOR_API_TRY
            brotensor::matmul_int8w_fp16(*W, *scales, *X, *Y);
        BROTENSOR_API_CATCH("matmulInt8wFp16")
        return ev::undefined();
    });

    b.def("linearForwardBatchedInt8wFp16", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "linearForwardBatchedInt8wFp16(W_int8,scales,bias|null,X_BD,Y_BD)";
        Tensor* W = requireTensor(argAt(a, 0), L, "W_int8");
        Tensor* scales = requireTensor(argAt(a, 1), L, "scales");
        Tensor* bias = optionalTensor(argAt(a, 2), L, "bias");
        Tensor* X = requireTensor(argAt(a, 3), L, "X_BD");
        Tensor* Y = requireTensor(argAt(a, 4), L, "Y_BD");
        needBias("linearForwardBatchedInt8wFp16", "bias", bias, W->rows);
        BROTENSOR_API_TRY
            brotensor::linear_forward_batched_int8w_fp16(*W, *scales, bias, *X, *Y);
        BROTENSOR_API_CATCH("linearForwardBatchedInt8wFp16")
        return ev::undefined();
    });

    // ---- W8A16 convolution -------------------------------------------------
    b.def("conv2dInt8wFp16Forward", 19, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "conv2dInt8wFp16Forward";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* W_int8 = requireTensor(argAt(a, 1), L, "W_int8");
        Tensor* scales = requireTensor(argAt(a, 2), L, "scales");
        Tensor* bias = optionalTensor(argAt(a, 3), L, "bias");
        const int32_t N = intArg(argAt(a, 4), 0);
        const int32_t C_in = intArg(argAt(a, 5), 0);
        const int32_t H = intArg(argAt(a, 6), 0);
        const int32_t Win = intArg(argAt(a, 7), 0);
        const int32_t C_out = intArg(argAt(a, 8), 0);
        const int32_t kH = intArg(argAt(a, 9), 0);
        const int32_t kW = intArg(argAt(a, 10), 0);
        const int32_t sH = intArg(argAt(a, 11), 1);
        const int32_t sW = intArg(argAt(a, 12), 1);
        const int32_t pH = intArg(argAt(a, 13), 0);
        const int32_t pW = intArg(argAt(a, 14), 0);
        const int32_t dH = intArg(argAt(a, 15), 1);
        const int32_t dW = intArg(argAt(a, 16), 1);
        const int32_t groups = intArg(argAt(a, 17), 1);
        Tensor* Y = requireTensor(argAt(a, 18), L, "Y");
        int64_t H_out = 0, W_out = 0;
        convGeom2d(L, C_in, C_out, H, Win, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
        needNonNegative(L, {N});
        needElems(L, "X", X, elems({N, C_in, H, Win}));
        needBias(L, "bias", bias, C_out);
        BROTENSOR_API_TRY
            brotensor::conv2d_int8w_fp16_forward(*X, *W_int8, *scales, bias,
                                                 N, C_in, H, Win, C_out, kH, kW,
                                                 sH, sW, pH, pW, dH, dW, groups, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("conv3dInt8wFp16Forward", 24, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "conv3dInt8wFp16Forward";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* W_int8 = requireTensor(argAt(a, 1), L, "W_int8");
        Tensor* scales = requireTensor(argAt(a, 2), L, "scales");
        Tensor* bias = optionalTensor(argAt(a, 3), L, "bias");
        const int32_t N = intArg(argAt(a, 4), 0);
        const int32_t C_in = intArg(argAt(a, 5), 0);
        const int32_t T = intArg(argAt(a, 6), 0);
        const int32_t H = intArg(argAt(a, 7), 0);
        const int32_t Win = intArg(argAt(a, 8), 0);
        const int32_t C_out = intArg(argAt(a, 9), 0);
        const int32_t kT = intArg(argAt(a, 10), 0);
        const int32_t kH = intArg(argAt(a, 11), 0);
        const int32_t kW = intArg(argAt(a, 12), 0);
        const int32_t sT = intArg(argAt(a, 13), 1);
        const int32_t sH = intArg(argAt(a, 14), 1);
        const int32_t sW = intArg(argAt(a, 15), 1);
        const int32_t pT = intArg(argAt(a, 16), 0);
        const int32_t pH = intArg(argAt(a, 17), 0);
        const int32_t pW = intArg(argAt(a, 18), 0);
        const int32_t dT = intArg(argAt(a, 19), 1);
        const int32_t dH = intArg(argAt(a, 20), 1);
        const int32_t dW = intArg(argAt(a, 21), 1);
        const int32_t groups = intArg(argAt(a, 22), 1);
        Tensor* Y = requireTensor(argAt(a, 23), L, "Y");
        int64_t H_out = 0, W_out = 0;
        convGeom2d(L, C_in, C_out, H, Win, kH, kW, sH, sW, pH, pW, dH, dW, groups, H_out, W_out);
        needPositive(L, {kT, sT, dT});
        needNonNegative(L, {N, T, pT});
        needElems(L, "X", X, elems({N, C_in, T, H, Win}));
        needBias(L, "bias", bias, C_out);
        BROTENSOR_API_TRY
            brotensor::conv3d_int8w_fp16_forward(*X, *W_int8, *scales, bias,
                                                 N, C_in, T, H, Win, C_out, kT, kH, kW,
                                                 sT, sH, sW, pT, pH, pW, dT, dH, dW, groups, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ---- W8A16 diffusion resblock (options object) -------------------------
    b.def("resblockForwardInt8wFp16", 1, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "resblockForwardInt8wFp16";
        bronze::Value oVal = argAt(a, 0);
        if (!ev::isObject(oVal) || ev::isFunction(oVal)) {
            ev::throwTypeError("resblockForwardInt8wFp16(opts) — see docs");
        }
        ev::Persistent o(oVal);
        Tensor* X = requireTensor(ev::getProperty(o.get(), "X"), L, "X");
        Tensor* gamma1 = requireTensor(ev::getProperty(o.get(), "gamma1"), L, "gamma1");
        Tensor* beta1 = requireTensor(ev::getProperty(o.get(), "beta1"), L, "beta1");
        Tensor* W1_int8 = requireTensor(ev::getProperty(o.get(), "W1_int8"), L, "W1_int8");
        Tensor* s1 = requireTensor(ev::getProperty(o.get(), "s1"), L, "s1");
        Tensor* b1 = optionalTensor(ev::getProperty(o.get(), "b1"), L, "b1");
        Tensor* t_emb_shift = optionalTensor(ev::getProperty(o.get(), "t_emb_shift"), L, "t_emb_shift");
        Tensor* gamma2 = requireTensor(ev::getProperty(o.get(), "gamma2"), L, "gamma2");
        Tensor* beta2 = requireTensor(ev::getProperty(o.get(), "beta2"), L, "beta2");
        Tensor* W2_int8 = requireTensor(ev::getProperty(o.get(), "W2_int8"), L, "W2_int8");
        Tensor* s2 = requireTensor(ev::getProperty(o.get(), "s2"), L, "s2");
        Tensor* b2 = optionalTensor(ev::getProperty(o.get(), "b2"), L, "b2");
        Tensor* Wskip = optionalTensor(ev::getProperty(o.get(), "Wskip_int8"), L, "Wskip_int8");
        Tensor* sskip = optionalTensor(ev::getProperty(o.get(), "sskip"), L, "sskip");
        Tensor* bskip = optionalTensor(ev::getProperty(o.get(), "bskip"), L, "bskip");
        const int32_t N = intArg(ev::getProperty(o.get(), "N"), 0);
        const int32_t C_in = intArg(ev::getProperty(o.get(), "C_in"), 0);
        const int32_t C_out = intArg(ev::getProperty(o.get(), "C_out"), 0);
        const int32_t H = intArg(ev::getProperty(o.get(), "H"), 0);
        const int32_t Win = intArg(ev::getProperty(o.get(), "W"), 0);
        const int32_t numGroups = intArg(ev::getProperty(o.get(), "numGroups"), 32);
        const double eps = numArg(ev::getProperty(o.get(), "eps"), 0.00001);
        Tensor* Y = requireTensor(ev::getProperty(o.get(), "Y"), L, "Y");

        needPositive(L, {numGroups});
        needNonNegative(L, {N, C_in, C_out, H, Win});
        if (C_in != C_out && !Wskip) {
            setError(std::string(L) + ": C_in != C_out needs a Wskip projection");
        }
        needOperands(L, X, {{"X", X, elems({N, C_in, H, Win})},
                            {"gamma1", gamma1, C_in}, {"beta1", beta1, C_in},
                            {"b1", b1, C_out}, {"t_emb_shift", t_emb_shift, C_out},
                            {"gamma2", gamma2, C_out}, {"beta2", beta2, C_out},
                            {"b2", b2, C_out}, {"bskip", bskip, C_out}});
        needMask(L, s1, C_out, "s1");
        needMask(L, s2, C_out, "s2");
        if (Wskip) {
            if (!sskip) setError(std::string(L) + ": Wskip_int8 needs sskip scales");
            needElems(L, "Wskip_int8", Wskip, elems({C_out, C_in}));
            needMask(L, sskip, C_out, "sskip");
        }
        BROTENSOR_API_TRY
            brotensor::resblock_forward_int8w_fp16(*X, *gamma1, *beta1, *W1_int8, *s1, b1, t_emb_shift,
                                                   *gamma2, *beta2, *W2_int8, *s2, b2, Wskip, sskip, bskip,
                                                   N, C_in, C_out, H, Win, numGroups,
                                                   static_cast<float>(eps), *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ---- W8A16 flash-attention triplet -------------------------------------
    b.def("flashAttentionProjectKvInt8wFp16", 9, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "flashAttentionProjectKvInt8wFp16";
        Tensor* ctx = requireTensor(argAt(a, 0), L, "ctx");
        Tensor* Wk_int8 = requireTensor(argAt(a, 1), L, "Wk_int8");
        Tensor* sk = requireTensor(argAt(a, 2), L, "sk");
        Tensor* bk = optionalTensor(argAt(a, 3), L, "bk");
        Tensor* Wv_int8 = requireTensor(argAt(a, 4), L, "Wv_int8");
        Tensor* sv = requireTensor(argAt(a, 5), L, "sv");
        Tensor* bv = optionalTensor(argAt(a, 6), L, "bv");
        Tensor* K_out = requireTensor(argAt(a, 7), L, "K_out");
        Tensor* V_out = requireTensor(argAt(a, 8), L, "V_out");
        needBias(L, "bk", bk, Wk_int8->rows);
        needBias(L, "bv", bv, Wv_int8->rows);
        BROTENSOR_API_TRY
            brotensor::flash_attention_project_kv_int8w_fp16(*ctx, *Wk_int8, *sk, bk,
                                                             *Wv_int8, *sv, bv, *K_out, *V_out);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("flashAttentionQWithKvCachedInt8wFp16", 13, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "flashAttentionQWithKvCachedInt8wFp16";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* K = requireTensor(argAt(a, 1), L, "K");
        Tensor* V = requireTensor(argAt(a, 2), L, "V");
        Tensor* Wq_int8 = requireTensor(argAt(a, 3), L, "Wq_int8");
        Tensor* sq = requireTensor(argAt(a, 4), L, "sq");
        Tensor* bq = optionalTensor(argAt(a, 5), L, "bq");
        Tensor* Wo_int8 = requireTensor(argAt(a, 6), L, "Wo_int8");
        Tensor* so = requireTensor(argAt(a, 7), L, "so");
        Tensor* bo = optionalTensor(argAt(a, 8), L, "bo");
        Tensor* mask = optionalTensor(argAt(a, 9), L, "mask");
        const int32_t numHeads = intArg(argAt(a, 10), 1);
        const bool causal = boolArg(argAt(a, 11), false);
        Tensor* O = requireTensor(argAt(a, 12), L, "O");
        needBias(L, "bq", bq, Wq_int8->rows);
        needBias(L, "bo", bo, Wo_int8->rows);
        needMask(L, mask, K->rows);
        BROTENSOR_API_TRY
            brotensor::flash_attention_q_with_kv_cached_int8w_fp16(*X, *K, *V, *Wq_int8, *sq, bq,
                                                                   *Wo_int8, *so, bo,
                                                                   maskPtr(mask), numHeads, causal, *O);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("flashAttentionQkvoInt8wFp16", 1, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "flashAttentionQkvoInt8wFp16";
        bronze::Value oVal = argAt(a, 0);
        if (!ev::isObject(oVal) || ev::isFunction(oVal)) {
            ev::throwTypeError("flashAttentionQkvoInt8wFp16(opts) — see docs");
        }
        ev::Persistent o(oVal);
        Tensor* X = requireTensor(ev::getProperty(o.get(), "X"), L, "X");
        Tensor* Ctx = optionalTensor(ev::getProperty(o.get(), "Ctx"), L, "Ctx");
        Tensor* Wq_int8 = requireTensor(ev::getProperty(o.get(), "Wq_int8"), L, "Wq_int8");
        Tensor* sq = requireTensor(ev::getProperty(o.get(), "sq"), L, "sq");
        Tensor* bq = optionalTensor(ev::getProperty(o.get(), "bq"), L, "bq");
        Tensor* Wk_int8 = requireTensor(ev::getProperty(o.get(), "Wk_int8"), L, "Wk_int8");
        Tensor* sk = requireTensor(ev::getProperty(o.get(), "sk"), L, "sk");
        Tensor* bk = optionalTensor(ev::getProperty(o.get(), "bk"), L, "bk");
        Tensor* Wv_int8 = requireTensor(ev::getProperty(o.get(), "Wv_int8"), L, "Wv_int8");
        Tensor* sv = requireTensor(ev::getProperty(o.get(), "sv"), L, "sv");
        Tensor* bv = optionalTensor(ev::getProperty(o.get(), "bv"), L, "bv");
        Tensor* Wo_int8 = requireTensor(ev::getProperty(o.get(), "Wo_int8"), L, "Wo_int8");
        Tensor* so = requireTensor(ev::getProperty(o.get(), "so"), L, "so");
        Tensor* bo = optionalTensor(ev::getProperty(o.get(), "bo"), L, "bo");
        Tensor* mask = optionalTensor(ev::getProperty(o.get(), "mask"), L, "mask");
        const int32_t numHeads = intArg(ev::getProperty(o.get(), "numHeads"), 1);
        const bool causal = boolArg(ev::getProperty(o.get(), "causal"), false);
        Tensor* O = requireTensor(ev::getProperty(o.get(), "O"), L, "O");

        const Tensor* kvSrc = Ctx ? Ctx : X;
        needBias(L, "bq", bq, Wq_int8->rows);
        needBias(L, "bk", bk, Wk_int8->rows);
        needBias(L, "bv", bv, Wv_int8->rows);
        needBias(L, "bo", bo, Wo_int8->rows);
        needMask(L, mask, kvSrc->rows);
        BROTENSOR_API_TRY
            brotensor::flash_attention_qkvo_int8w_fp16(*X, Ctx, *Wq_int8, *sq, bq,
                                                       *Wk_int8, *sk, bk,
                                                       *Wv_int8, *sv, bv,
                                                       *Wo_int8, *so, bo,
                                                       maskPtr(mask), numHeads, causal, *O);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ---- W8A16 T5-style bias self-attention --------------------------------
    b.def("selfAttentionBiasInt8wFp16", 14, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "selfAttentionBiasInt8wFp16";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* Wq_int8 = requireTensor(argAt(a, 1), L, "Wq_int8");
        Tensor* sq = requireTensor(argAt(a, 2), L, "sq");
        Tensor* Wk_int8 = requireTensor(argAt(a, 3), L, "Wk_int8");
        Tensor* sk = requireTensor(argAt(a, 4), L, "sk");
        Tensor* Wv_int8 = requireTensor(argAt(a, 5), L, "Wv_int8");
        Tensor* sv = requireTensor(argAt(a, 6), L, "sv");
        Tensor* Wo_int8 = requireTensor(argAt(a, 7), L, "Wo_int8");
        Tensor* so = requireTensor(argAt(a, 8), L, "so");
        Tensor* mask = optionalTensor(argAt(a, 9), L, "mask");
        Tensor* attnBias = optionalTensor(argAt(a, 10), L, "attnBias");
        const int32_t numHeads = intArg(argAt(a, 11), 1);
        const double scale = numArg(argAt(a, 12), 1.0);
        Tensor* O = requireTensor(argAt(a, 13), L, "O");
        needMask(L, mask, X->rows);
        BROTENSOR_API_TRY
            brotensor::self_attention_bias_int8w_fp16(*X, *Wq_int8, *sq, *Wk_int8, *sk,
                                                      *Wv_int8, *sv, *Wo_int8, *so,
                                                      maskPtr(mask), attnBias, numHeads,
                                                      static_cast<float>(scale), *O);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });
}

} // namespace brotensor::api
