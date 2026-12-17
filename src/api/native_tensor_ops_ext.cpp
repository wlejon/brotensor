// Extended JS tensor bindings:
//   - Multi-GPU / DeviceScope / exact memory telemetry / P2P collectives
//   - PyTorch-compatible MT19937 Box-Muller RNG (randnTorch)
//   - Unified GGUF dequant + batched linear (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
//   - Extended elementwise math (sub, div, max, min, sqrt, abs, neg, pow, broadcast, where)
//   - Extended reductions (meanRows, meanCols, maxRows, minRows)
//   - N-D permute (up to 5D) & 3D causal video VAE ops (pad3d, upsampleNearest3d, downsampleAvg3d)

#include "api.h"
#include "api_internal.h"
#include "brotensor/multi_gpu.h"

#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using Value = bronze::Value;
using Tensor = brotensor::Tensor;

inline Value argAt(std::span<const Value> a, size_t i) {
    return i < a.size() ? a[i] : ev::undefined();
}

inline int intArg(Value v, int def) {
    return ev::isNumber(v) ? static_cast<int>(ev::toDouble(v)) : def;
}

inline double numArg(Value v, double def) {
    return ev::isNumber(v) ? ev::toDouble(v) : def;
}

inline uint64_t u64Arg(Value v, uint64_t def) {
    if (ev::isNumber(v)) {
        const double d = ev::toDouble(v);
        return d < 0.0 ? static_cast<uint64_t>(static_cast<int64_t>(d)) : static_cast<uint64_t>(d);
    }
    return def;
}

inline std::vector<int> intArrayArg(Value v, const char* label, const char* name) {
    if (!ev::isObject(v)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array");
    ev::Persistent arr(v);
    Value lenV = ev::getProperty(arr.get(), "length");
    if (!ev::isNumber(lenV)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array");
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(lenV));
    std::vector<int> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Value iv = ev::getProperty(arr.get(), std::to_string(i));
        if (!ev::isNumber(iv)) ev::throwTypeError(std::string(label) + ": " + name + " elements must be numbers");
        out.push_back(static_cast<int>(ev::toDouble(iv)));
    }
    return out;
}

inline std::vector<Tensor*> tensorArrayArg(Value v, const char* label, const char* name) {
    if (!ev::isObject(v)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array of GpuTensor");
    ev::Persistent arr(v);
    Value lenV = ev::getProperty(arr.get(), "length");
    if (!ev::isNumber(lenV)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array");
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(lenV));
    std::vector<Tensor*> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Value tv = ev::getProperty(arr.get(), std::to_string(i));
        out.push_back(requireTensor(tv, label, name));
    }
    return out;
}

inline std::vector<std::vector<Tensor*>> tensorArray2DArg(Value v, const char* label, const char* name) {
    if (!ev::isObject(v)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array of tensor arrays");
    ev::Persistent arr(v);
    Value lenV = ev::getProperty(arr.get(), "length");
    if (!ev::isNumber(lenV)) ev::throwTypeError(std::string(label) + ": " + name + " must be an array");
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(lenV));
    std::vector<std::vector<Tensor*>> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Value row = ev::getProperty(arr.get(), std::to_string(i));
        out.push_back(tensorArrayArg(row, label, name));
    }
    return out;
}

}  // namespace

void installTensorOpsExt(bronze::Value ns) {
    ev::Persistent nsP(ns);
    ev::ObjectBuilder b(nsP.get());

    // ─── Multi-GPU / DeviceScope / exact memory telemetry ────────────────────
    b.def("defaultDevice", 0, [](Value, std::span<const Value>) -> Value {
        brotensor::init();
        return ev::fromUtf8(brotensor::to_string(brotensor::default_device()));
    });

    b.def("setDefaultDevice", 1, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "setDefaultDevice(device)";
        brotensor::init();
        brotensor::Device d = parseDeviceValue(argAt(a, 0), brotensor::default_device(), L);
        BROTENSOR_API_TRY
            brotensor::set_default_device(d);
        BROTENSOR_API_CATCH(L)
        return ev::fromUtf8(brotensor::to_string(brotensor::default_device()));
    });

    b.def("withDevice", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "withDevice(device, fn)";
        if (a.size() < 2 || !ev::isFunction(a[1])) {
            ev::throwTypeError("withDevice(device, fn): second argument must be a function");
        }
        brotensor::init();
        brotensor::Device d = parseDeviceValue(a[0], brotensor::default_device(), L);
        ev::Persistent fnP(a[1]);
        ev::CallResult r;
        try {
            brotensor::DeviceScope scope(d);
            r = ev::call(fnP.get(), ev::undefined(), {});
        } catch (const std::exception& e) {
            ev::throwError(std::string(L) + ": " + e.what());
        }
        if (r.thrown) ev::throwValue(r.value);
        return r.value;
    });

    b.def("memoryStats", 1, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "memoryStats(device?)";
        brotensor::init();
        brotensor::Device d = parseDeviceValue(argAt(a, 0), brotensor::default_device(), L);
        brotensor::MemoryStats s{};
        BROTENSOR_API_TRY
            s = brotensor::memory_stats(d);
        BROTENSOR_API_CATCH(L)
        ev::ObjectBuilder o;
        o.set("device", brotensor::to_string(d));
        o.set("liveBytes", static_cast<double>(s.live_bytes));
        o.set("peakBytes", static_cast<double>(s.peak_bytes));
        o.set("liveCount", static_cast<double>(s.live_count));
        o.set("totalAllocs", static_cast<double>(s.total_allocs));
        return o.build();
    });

    b.def("resetPeakMemoryStats", 1, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "resetPeakMemoryStats(device?)";
        brotensor::init();
        brotensor::Device d = parseDeviceValue(argAt(a, 0), brotensor::default_device(), L);
        BROTENSOR_API_TRY
            brotensor::reset_peak_memory_stats(d);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("reduceToMasterP2P", 3, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "reduceToMasterP2P(masterTensors, workerTensors, scale?)";
        auto master = tensorArrayArg(argAt(a, 0), L, "masterTensors");
        auto workers = tensorArray2DArg(argAt(a, 1), L, "workerTensors");
        const float scale = static_cast<float>(numArg(argAt(a, 2), 1.0));
        BROTENSOR_API_TRY
            brotensor::reduce_to_master_p2p(master, workers, scale);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("broadcastFromMasterP2P", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "broadcastFromMasterP2P(masterTensors, workerTensors)";
        auto master = tensorArrayArg(argAt(a, 0), L, "masterTensors");
        auto workers = tensorArray2DArg(argAt(a, 1), L, "workerTensors");
        BROTENSOR_API_TRY
            brotensor::broadcast_from_master_p2p(master, workers);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("allReduceSumP2P", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "allReduceSumP2P(replicaTensors, scale?)";
        auto replicas = tensorArray2DArg(argAt(a, 0), L, "replicaTensors");
        const float scale = static_cast<float>(numArg(argAt(a, 1), 1.0));
        BROTENSOR_API_TRY
            brotensor::all_reduce_sum_p2p(replicas, scale);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ─── PyTorch-compatible MT19937 Box-Muller RNG ───────────────────────────
    b.def("randnTorch", 5, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "randnTorch(rows, cols, seed, dtype?, device?)";
        const int rows = intArg(argAt(a, 0), -1);
        const int cols = intArg(argAt(a, 1), -1);
        if (rows < 0 || cols < 0) ev::throwRangeError("randnTorch: rows and cols must be non-negative");
        const uint64_t seed = u64Arg(argAt(a, 2), 0);
        brotensor::init();
        const brotensor::Dtype dt = parseDtypeValue(argAt(a, 3), brotensor::Dtype::FP32, L);
        const brotensor::Device dev = parseDeviceValue(argAt(a, 4), brotensor::default_device(), L);
        Tensor t;
        BROTENSOR_API_TRY
            t = Tensor::empty_on(dev, rows, cols, dt);
            brotensor::randn_torch(seed, t);
        BROTENSOR_API_CATCH(L)
        return createGpuTensorValue(std::move(t));
    });

    // ─── Unified GGUF dequantization & batched linear (Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K) ─
    b.def("dequantizeGguf", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "dequantizeGguf(Wq, out?)";
        Tensor* Wq = requireTensor(argAt(a, 0), L, "Wq");
        Tensor* out = optionalTensor(argAt(a, 1), L, "out");
        if (out) {
            BROTENSOR_API_TRY
                brotensor::dequant_gguf_to_fp16(*Wq, *out);
            BROTENSOR_API_CATCH(L)
            return argAt(a, 1);
        }
        Tensor dst;
        BROTENSOR_API_TRY
            brotensor::dequant_gguf_to_fp16(*Wq, dst);
        BROTENSOR_API_CATCH(L)
        return createGpuTensorValue(std::move(dst));
    });

    b.def("linearForwardBatchedGguf", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "linearForwardBatchedGguf(Wq, bias|null, X_BD, Y_BD)";
        Tensor* Wq = requireTensor(argAt(a, 0), L, "Wq");
        Tensor* bias = optionalTensor(argAt(a, 1), L, "bias");
        Tensor* X = requireTensor(argAt(a, 2), L, "X_BD");
        Tensor* Y = requireTensor(argAt(a, 3), L, "Y_BD");
        BROTENSOR_API_TRY
            brotensor::linear_forward_batched_gguf_fp16(*Wq, bias, *X, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ─── Extended elementwise binary / unary / broadcast / where ─────────────
    b.def("subInplace", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "subInplace(y, x)";
        Tensor* y = requireTensor(argAt(a, 0), L, "y");
        Tensor* x = requireTensor(argAt(a, 1), L, "x");
        BROTENSOR_API_TRY brotensor::sub_inplace(*y, *x); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("divInplace", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "divInplace(y, x)";
        Tensor* y = requireTensor(argAt(a, 0), L, "y");
        Tensor* x = requireTensor(argAt(a, 1), L, "x");
        BROTENSOR_API_TRY brotensor::div_inplace(*y, *x); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("maxInplace", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "maxInplace(y, x)";
        Tensor* y = requireTensor(argAt(a, 0), L, "y");
        Tensor* x = requireTensor(argAt(a, 1), L, "x");
        BROTENSOR_API_TRY brotensor::max_inplace(*y, *x); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("minInplace", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "minInplace(y, x)";
        Tensor* y = requireTensor(argAt(a, 0), L, "y");
        Tensor* x = requireTensor(argAt(a, 1), L, "x");
        BROTENSOR_API_TRY brotensor::min_inplace(*y, *x); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("sqrtForward", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "sqrtForward(x, y)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        Tensor* y = requireTensor(argAt(a, 1), L, "y");
        BROTENSOR_API_TRY brotensor::sqrt_forward(*x, *y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("absForward", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "absForward(x, y)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        Tensor* y = requireTensor(argAt(a, 1), L, "y");
        BROTENSOR_API_TRY brotensor::abs_forward(*x, *y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("negForward", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "negForward(x, y)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        Tensor* y = requireTensor(argAt(a, 1), L, "y");
        BROTENSOR_API_TRY brotensor::neg_forward(*x, *y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("powScalarForward", 3, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "powScalarForward(x, exponent, y)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        const float expv = static_cast<float>(numArg(argAt(a, 1), 1.0));
        Tensor* y = requireTensor(argAt(a, 2), L, "y");
        BROTENSOR_API_TRY brotensor::pow_scalar_forward(*x, expv, *y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("broadcastBinary", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "broadcastBinary(A, B, op, Y)";
        Tensor* A = requireTensor(argAt(a, 0), L, "A");
        Tensor* B = requireTensor(argAt(a, 1), L, "B");
        int op = 0;
        Value opV = argAt(a, 2);
        if (ev::isString(opV)) {
            const std::string s = ev::toUtf8(opV);
            if (s == "add" || s == "+") op = 0;
            else if (s == "sub" || s == "-") op = 1;
            else if (s == "mul" || s == "*") op = 2;
            else if (s == "div" || s == "/") op = 3;
            else ev::throwTypeError("broadcastBinary: unknown op '" + s + "'");
        } else {
            op = intArg(opV, 0);
        }
        Tensor* Y = requireTensor(argAt(a, 3), L, "Y");
        BROTENSOR_API_TRY brotensor::broadcast_binary(*A, *B, op, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("whereForward", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "whereForward(cond, A, B, Y)";
        Tensor* Cond = requireTensor(argAt(a, 0), L, "cond");
        Tensor* A = requireTensor(argAt(a, 1), L, "A");
        Tensor* B = requireTensor(argAt(a, 2), L, "B");
        Tensor* Y = requireTensor(argAt(a, 3), L, "Y");
        BROTENSOR_API_TRY brotensor::where_forward(*Cond, *A, *B, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ─── Extended reductions ─────────────────────────────────────────────────
    b.def("meanRows", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "meanRows(X, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* Y = requireTensor(argAt(a, 1), L, "Y");
        BROTENSOR_API_TRY brotensor::mean_rows(*X, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("meanCols", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "meanCols(X, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* Y = requireTensor(argAt(a, 1), L, "Y");
        BROTENSOR_API_TRY brotensor::mean_cols(*X, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("maxRows", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "maxRows(X, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* Y = requireTensor(argAt(a, 1), L, "Y");
        BROTENSOR_API_TRY brotensor::max_rows(*X, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("minRows", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "minRows(X, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        Tensor* Y = requireTensor(argAt(a, 1), L, "Y");
        BROTENSOR_API_TRY brotensor::min_rows(*X, *Y); BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // ─── Arbitrary up-to-5D permute & 3D causal video VAE ops ────────────────
    b.def("permute", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "permute(X, dims, perm, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        std::vector<int> dims = intArrayArg(argAt(a, 1), L, "dims");
        std::vector<int> perm = intArrayArg(argAt(a, 2), L, "perm");
        if (dims.size() != perm.size() || dims.empty() || dims.size() > 5) {
            ev::throwRangeError("permute: dims and perm must have equal length in [1, 5]");
        }
        GpuTensorHandle* Yh = requireHandle(argAt(a, 3), L, "Y");
        BROTENSOR_API_TRY
            brotensor::permute_forward(*X, dims.data(), perm.data(), static_cast<int>(dims.size()), Yh->tensor);
            Yh->shape.clear();
            for (int ax : perm) Yh->shape.push_back(dims[static_cast<size_t>(ax)]);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("pad3dForward", 14, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "pad3dForward(X, N, C, T, H, W, pt0, pt1, ph0, ph1, pw0, pw1, mode, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int N = intArg(argAt(a, 1), 0), C = intArg(argAt(a, 2), 0);
        const int T = intArg(argAt(a, 3), 0), H = intArg(argAt(a, 4), 0), W = intArg(argAt(a, 5), 0);
        const int pt0 = intArg(argAt(a, 6), 0), pt1 = intArg(argAt(a, 7), 0);
        const int ph0 = intArg(argAt(a, 8), 0), ph1 = intArg(argAt(a, 9), 0);
        const int pw0 = intArg(argAt(a, 10), 0), pw1 = intArg(argAt(a, 11), 0);
        int mode = 0;
        Value mV = argAt(a, 12);
        if (ev::isString(mV)) {
            const std::string ms = ev::toUtf8(mV);
            if (ms == "zero" || ms == "constant") mode = 0;
            else if (ms == "reflect") mode = 1;
            else if (ms == "replicate") mode = 2;
            else ev::throwTypeError("pad3dForward: unknown mode '" + ms + "'");
        } else {
            mode = intArg(mV, 0);
        }
        Tensor* Y = requireTensor(argAt(a, 13), L, "Y");
        BROTENSOR_API_TRY
            brotensor::pad3d_forward(*X, N, C, T, H, W, pt0, pt1, ph0, ph1, pw0, pw1, mode, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("upsampleNearest3d", 10, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "upsampleNearest3d(X, N, C, T, H, W, st, sh, sw, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int N = intArg(argAt(a, 1), 0), C = intArg(argAt(a, 2), 0);
        const int T = intArg(argAt(a, 3), 0), H = intArg(argAt(a, 4), 0), W = intArg(argAt(a, 5), 0);
        const int st = intArg(argAt(a, 6), 1), sh = intArg(argAt(a, 7), 1), sw = intArg(argAt(a, 8), 1);
        Tensor* Y = requireTensor(argAt(a, 9), L, "Y");
        BROTENSOR_API_TRY
            brotensor::upsample_nearest_3d(*X, N, C, T, H, W, st, sh, sw, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("downsampleAvg3d", 10, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "downsampleAvg3d(X, N, C, T, H, W, st, sh, sw, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int N = intArg(argAt(a, 1), 0), C = intArg(argAt(a, 2), 0);
        const int T = intArg(argAt(a, 3), 0), H = intArg(argAt(a, 4), 0), W = intArg(argAt(a, 5), 0);
        const int st = intArg(argAt(a, 6), 1), sh = intArg(argAt(a, 7), 1), sw = intArg(argAt(a, 8), 1);
        Tensor* Y = requireTensor(argAt(a, 9), L, "Y");
        BROTENSOR_API_TRY
            brotensor::downsample_avg_3d(*X, N, C, T, H, W, st, sh, sw, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });
}

}  // namespace brotensor::api
