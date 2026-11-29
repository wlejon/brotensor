// native_tensor_misc.cpp — gated-deltanet L2 norm, remaining losses,
// diffusion sampler steps, timestep embedding, kernel cache, warmup & bundles.

#include "api_internal.h"
#include <brotensor/kernel_cache.h>

#include <cmath>
#include <cstdint>
#include <string>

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

// X is (L, numHeads*headDim), both positive.
inline void needHeadCols(const char* L, const Tensor* x, int32_t headDim, int32_t numHeads) {
    needPositive(L, {headDim, numHeads});
    if (static_cast<int64_t>(x->cols) != static_cast<int64_t>(numHeads) * headDim) {
        setError(std::string(L) + ": X must have numHeads*headDim columns");
    }
}

inline ev::TypedArrayInfo requireF32Array(bronze::Value v, const char* L, const char* name) {
    ev::TypedArrayInfo info = ev::typedArrayInfo(v);
    if (!info || info.elementKind != ev::elements::Float32) {
        ev::throwTypeError(std::string(L) + ": " + name + " must be a Float32Array");
    }
    return info;
}

inline ev::TypedArrayInfo optionalF32Array(bronze::Value v, const char* L, const char* name) {
    if (ev::isUndefined(v) || ev::isNull(v)) return ev::TypedArrayInfo{};
    ev::TypedArrayInfo info = ev::typedArrayInfo(v);
    if (!info || info.elementKind != ev::elements::Float32) {
        ev::throwTypeError(std::string(L) + ": " + name + " must be null or a Float32Array");
    }
    return info;
}

} // namespace

void installTensorMisc(bronze::Value ns) {
    ev::ObjectBuilder b(ns);

    // ---- L2 norm -----------------------------------------------------------
    b.def("l2NormForward", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "l2NormForward";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int32_t headDim = intArg(argAt(a, 1), 0);
        const int32_t numHeads = intArg(argAt(a, 2), 1);
        const double eps = numArg(argAt(a, 3), 0.000001);
        Tensor* Y = requireTensor(argAt(a, 4), L, "Y");
        needHeadCols(L, X, headDim, numHeads);
        BROTENSOR_API_TRY
            brotensor::l2_norm_forward(*X, headDim, numHeads, static_cast<float>(eps), *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("l2NormBackward", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "l2NormBackward";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int32_t headDim = intArg(argAt(a, 1), 0);
        const int32_t numHeads = intArg(argAt(a, 2), 1);
        const double eps = numArg(argAt(a, 3), 0.000001);
        Tensor* dY = requireTensor(argAt(a, 4), L, "dY");
        Tensor* dX = requireTensor(argAt(a, 5), L, "dX");
        needHeadCols(L, X, headDim, numHeads);
        needPair(L, "dY", dY, X);
        BROTENSOR_API_TRY
            brotensor::l2_norm_backward(*X, headDim, numHeads, static_cast<float>(eps), *dY, *dX);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ---- losses ------------------------------------------------------------
    b.def("bceWithLogitsFusedBatched", 7, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "bceWithLogitsFusedBatched";
        Tensor* logits = requireTensor(argAt(a, 0), L, "logits");
        Tensor* target = requireTensor(argAt(a, 1), L, "target");
        Tensor* mask = optionalTensor(argAt(a, 2), L, "mask");
        const double posWeight = numArg(argAt(a, 3), 1.0);
        Tensor* probs = requireTensor(argAt(a, 4), L, "probs");
        Tensor* dLogits = requireTensor(argAt(a, 5), L, "dLogits");
        Tensor* lossPerSample = requireTensor(argAt(a, 6), L, "lossPerSample");
        needPair(L, "target_BL", target, logits);
        needMask(L, mask, logits->size());
        BROTENSOR_API_TRY
            brotensor::bce_with_logits_fused_batched(*logits, *target, maskPtr(mask),
                                                     static_cast<float>(posWeight),
                                                     *probs, *dLogits, *lossPerSample);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("softmaxXentSegment", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "softmaxXentSegment(logits,target,probs,dLogits,n,mask|null)";
        const ev::TypedArrayInfo logits = requireF32Array(argAt(a, 0), L, "logits");
        const ev::TypedArrayInfo target = requireF32Array(argAt(a, 1), L, "target");
        const ev::TypedArrayInfo probs = requireF32Array(argAt(a, 2), L, "probs");
        const ev::TypedArrayInfo dLogits = requireF32Array(argAt(a, 3), L, "dLogits");
        const int32_t n = intArg(argAt(a, 4), 0);
        const ev::TypedArrayInfo mask = optionalF32Array(argAt(a, 5), L, "mask");

        if (n <= 0) {
            setError("softmaxXentSegment: n must be positive");
        }
        const uint32_t un = static_cast<uint32_t>(n);
        if (logits.elementCount < un || target.elementCount < un ||
            probs.elementCount < un || dLogits.elementCount < un) {
            setError("softmaxXentSegment: a buffer holds fewer than n=" + std::to_string(n) + " elements");
        }
        const float* maskPtrVal = (mask.data && mask.elementCount > 0)
            ? reinterpret_cast<const float*>(mask.data)
            : nullptr;
        if (maskPtrVal && mask.elementCount < un) {
            setError("softmaxXentSegment: mask holds fewer than n=" + std::to_string(n) + " elements");
        }

        // No allocating bronze::embed calls while raw typed-array pointers are live.
        double loss = 0.0;
        BROTENSOR_API_TRY
            loss = brotensor::softmax_xent_segment(
                reinterpret_cast<const float*>(logits.data),
                reinterpret_cast<const float*>(target.data),
                reinterpret_cast<float*>(probs.data),
                reinterpret_cast<float*>(dLogits.data),
                n, maskPtrVal);
        BROTENSOR_API_CATCH("softmaxXentSegment")
        return ev::fromDouble(loss);
    });

    b.def("mseScalar", 2, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        const double pred = numArg(argAt(a, 0), 0.0);
        const double target = numArg(argAt(a, 1), 0.0);
        float dPred = 0.0f;
        float loss = 0.0f;
        BROTENSOR_API_TRY
            loss = brotensor::mse_scalar(static_cast<float>(pred), static_cast<float>(target), dPred);
        BROTENSOR_API_CATCH("mseScalar")
        ev::ArrayBuilder out(2);
        out.set(0, static_cast<double>(loss));
        out.set(1, static_cast<double>(dPred));
        return out.build();
    });

    // ---- diffusion sampler steps + timestep embedding ----------------------
    b.def("ddimStep", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "ddimStep";
        Tensor* x_t = requireTensor(argAt(a, 0), L, "x_t");
        Tensor* eps_pred = requireTensor(argAt(a, 1), L, "eps_pred");
        const double alphaT = numArg(argAt(a, 2), 0.0);
        const double alphaPrev = numArg(argAt(a, 3), 0.0);
        const double sigmaT = numArg(argAt(a, 4), 0.0);
        Tensor* x_prev = requireTensor(argAt(a, 5), L, "x_prev");
        needPair(L, "eps_pred", eps_pred, x_t);
        BROTENSOR_API_TRY
            brotensor::ddim_step(*x_t, *eps_pred, static_cast<float>(alphaT),
                                 static_cast<float>(alphaPrev), static_cast<float>(sigmaT), *x_prev);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("eulerStep", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "eulerStep";
        Tensor* x_t = requireTensor(argAt(a, 0), L, "x_t");
        Tensor* eps_pred = requireTensor(argAt(a, 1), L, "eps_pred");
        const double sigmaT = numArg(argAt(a, 2), 0.0);
        const double sigmaPrev = numArg(argAt(a, 3), 0.0);
        Tensor* x_prev = requireTensor(argAt(a, 4), L, "x_prev");
        needPair(L, "eps_pred", eps_pred, x_t);
        BROTENSOR_API_TRY
            brotensor::euler_step(*x_t, *eps_pred, static_cast<float>(sigmaT),
                                  static_cast<float>(sigmaPrev), *x_prev);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("dpmpp2mStep", 9, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "dpmpp2mStep";
        Tensor* x_t = requireTensor(argAt(a, 0), L, "x_t");
        Tensor* eps_pred = requireTensor(argAt(a, 1), L, "eps_pred");
        Tensor* x0_prev = requireTensor(argAt(a, 2), L, "x0_prev");
        const double sigmaT = numArg(argAt(a, 3), 0.0);
        const double c_xt = numArg(argAt(a, 4), 0.0);
        const double c_x0t = numArg(argAt(a, 5), 0.0);
        const double c_x0prev = numArg(argAt(a, 6), 0.0);
        Tensor* x_prev = requireTensor(argAt(a, 7), L, "x_prev");
        Tensor* x0_out = requireTensor(argAt(a, 8), L, "x0_out");
        needPair(L, "eps_pred", eps_pred, x_t);
        needPair(L, "x0_prev", x0_prev, x_t);
        BROTENSOR_API_TRY
            brotensor::dpmpp_2m_step(*x_t, *eps_pred, *x0_prev, static_cast<float>(sigmaT),
                                     static_cast<float>(c_xt), static_cast<float>(c_x0t),
                                     static_cast<float>(c_x0prev), *x_prev, *x0_out);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("timestepEmbedding", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* L = "timestepEmbedding";
        Tensor* timesteps = requireTensor(argAt(a, 0), L, "timesteps");
        const int32_t dim = intArg(argAt(a, 1), 0);
        const double maxPeriod = numArg(argAt(a, 2), 10000.0);
        Tensor* Y = requireTensor(argAt(a, 3), L, "Y");
        needNonNegative(L, {dim});
        BROTENSOR_API_TRY
            brotensor::timestep_embedding(*timesteps, dim, static_cast<float>(maxPeriod), *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ---- kernel disk cache, warmup & bundles -------------------------------
    b.def("cacheStats", 0, [](bronze::Value, std::span<const bronze::Value>) -> bronze::Value {
        std::string dir;
        brotensor::KernelCacheStats s{};
        BROTENSOR_API_TRY
            dir = brotensor::kernel_cache_dir();
            s = brotensor::kernel_cache_stats();
        BROTENSOR_API_CATCH("cacheStats")
        ev::ObjectBuilder obj;
        obj.set("dir", dir);
        obj.set("hits", static_cast<double>(s.hits));
        obj.set("misses", static_cast<double>(s.misses));
        obj.set("writes", static_cast<double>(s.writes));
        obj.set("corruptions", static_cast<double>(s.corruptions));
        obj.set("entries", static_cast<double>(s.entries));
        return obj.build();
    });

    b.def("setAutotune", 1, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        brotensor::set_autotune_enabled(boolArg(argAt(a, 0), false));
        return ev::undefined();
    });

    b.def("autotuneEnabled", 0, [](bronze::Value, std::span<const bronze::Value>) -> bronze::Value {
        return ev::fromBool(brotensor::autotune_enabled());
    });

    b.def("warmupKernels", 2, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        bronze::Value pVal = argAt(a, 0);
        std::string profile = (ev::isUndefined(pVal) || ev::isNull(pVal))
            ? std::string("default")
            : ev::toUtf8(pVal);
        const bool autotune = boolArg(argAt(a, 1), false);
        brotensor::WarmupStats w{};
        BROTENSOR_API_TRY
            brotensor::WarmupOptions opts;
            if (!profile.empty()) opts.profile = profile;
            opts.autotune = autotune;
            w = brotensor::warmup_kernels(brotensor::default_device(), opts);
        BROTENSOR_API_CATCH("warmupKernels")
        ev::ObjectBuilder obj;
        obj.set("kernelsCompiled", static_cast<double>(w.kernels_compiled));
        obj.set("autotuneEntries", static_cast<double>(w.autotune_entries));
        obj.set("elapsedMs", w.elapsed_ms);
        return obj.build();
    });

    b.def("exportKernelBundle", 1, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        bronze::Value pVal = argAt(a, 0);
        if (!ev::isString(pVal)) {
            ev::throwTypeError("exportKernelBundle(path): expected string path");
        }
        std::string path = ev::toUtf8(pVal);
        std::string resolved = gatedPath(path.c_str(), /*write=*/true);
        bool ok = false;
        std::string err;
        BROTENSOR_API_TRY
            ok = brotensor::export_kernel_bundle(resolved, brotensor::default_device(), &err);
        BROTENSOR_API_CATCH("exportKernelBundle")
        if (!ok) {
            setError("exportKernelBundle: " + (err.empty() ? "failed" : err));
        }
        return ev::undefined();
    });

    b.def("importKernelBundle", 1, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        bronze::Value pVal = argAt(a, 0);
        if (!ev::isString(pVal)) {
            ev::throwTypeError("importKernelBundle(path): expected string path");
        }
        std::string path = ev::toUtf8(pVal);
        std::string resolved = gatedPath(path.c_str(), /*write=*/false);
        brotensor::BundleImportReport rep{};
        bool ok = false;
        std::string err;
        BROTENSOR_API_TRY
            ok = brotensor::import_kernel_bundle(resolved, &rep, &err);
        BROTENSOR_API_CATCH("importKernelBundle")
        if (!ok) {
            setError("importKernelBundle: " + (err.empty() ? "failed" : err));
        }
        ev::ObjectBuilder obj;
        obj.set("entriesImported", static_cast<double>(rep.entries_imported));
        obj.set("entriesSkipped", static_cast<double>(rep.entries_skipped));
        obj.set("bytes", static_cast<double>(rep.bytes));
        return obj.build();
    });
}

} // namespace brotensor::api
