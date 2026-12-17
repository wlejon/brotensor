// native_tensor_gguf.cpp — GGUF reader, FP8/INT8 row-quantised linear,
// hardware-tiled transposes, fused norms, and GPU graph capture for bro.tensor.

#include "api_internal.h"

#include <brotensor/ops/fused.h>
#include <brotensor/ops/quant.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
namespace gguf = brotensor::gguf;
using Value = bronze::Value;
using brotensor::Tensor;

inline Value argAt(std::span<const Value> a, size_t i) {
    return i < a.size() ? a[i] : ev::undefined();
}

inline int32_t toInt32Js(double d) {
    if (!std::isfinite(d) || d == 0.0) return 0;
    double t = std::trunc(d);
    double rem = std::fmod(t, 4294967296.0);
    if (rem < 0.0) rem += 4294967296.0;
    return static_cast<int32_t>(static_cast<uint32_t>(rem));
}

inline int32_t intArg(Value v, int32_t def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return toInt32Js(ev::toDouble(v));
}

inline double numArg(Value v, double def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

// ---- GgufFile --------------------------------------------------------------

GgufHandle* unwrapGguf(Value self, const char* label) {
    auto* h = static_cast<GgufHandle*>(g_ggufClass.unwrap(self));
    if (!h) {
        ev::throwTypeError(std::string(label) + ": Illegal invocation on GgufFile");
    }
    return h;
}

Value ggufValueToJs(const gguf::Value& v, int depth = 0) {
    if (depth > 8) return ev::null();
    switch (v.type) {
        case gguf::ValueType::U8:     return ev::fromDouble(static_cast<double>(v.scalar.u8));
        case gguf::ValueType::I8:     return ev::fromDouble(static_cast<double>(v.scalar.i8));
        case gguf::ValueType::U16:    return ev::fromDouble(static_cast<double>(v.scalar.u16));
        case gguf::ValueType::I16:    return ev::fromDouble(static_cast<double>(v.scalar.i16));
        case gguf::ValueType::U32:    return ev::fromDouble(static_cast<double>(v.scalar.u32));
        case gguf::ValueType::I32:    return ev::fromDouble(static_cast<double>(v.scalar.i32));
        case gguf::ValueType::U64:    return ev::fromDouble(static_cast<double>(v.scalar.u64));
        case gguf::ValueType::I64:    return ev::fromDouble(static_cast<double>(v.scalar.i64));
        case gguf::ValueType::F32:    return ev::fromDouble(static_cast<double>(v.scalar.f32));
        case gguf::ValueType::F64:    return ev::fromDouble(v.scalar.f64);
        case gguf::ValueType::Bool:   return ev::fromBool(v.scalar.b);
        case gguf::ValueType::String: return ev::fromUtf8(v.str);
        case gguf::ValueType::Array: {
            ev::ArrayBuilder arr;
            const size_t limit = std::min<size_t>(v.array.size(), 65536u);
            for (size_t i = 0; i < limit; ++i) {
                arr.push(ggufValueToJs(v.array[i], depth + 1));
            }
            return arr.build();
        }
    }
    return ev::null();
}

Value ggufCountGet(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "count");
    return ev::fromDouble(h->file ? static_cast<double>(h->file->tensor_count()) : 0.0);
}

Value ggufVersionGet(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "version");
    return ev::fromDouble(h->file ? static_cast<double>(h->file->version()) : 0.0);
}

Value ggufNames(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "names");
    if (!h->file) ev::throwError("names() on a closed GgufFile");
    ev::ArrayBuilder arr;
    for (const auto& ti : h->file->tensors()) {
        arr.push(ti.name);
    }
    return arr.build();
}

Value ggufHeader(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "header");
    if (!h->file) ev::throwError("header() on a closed GgufFile");
    ev::ObjectBuilder out;
    for (const auto& ti : h->file->tensors()) {
        ev::ArrayBuilder shapeArr;
        for (int64_t d : ti.shape) shapeArr.push(static_cast<double>(d));
        ev::ObjectBuilder entry;
        entry.set("dtype", ti.dtype_supported ? dtypeToString(ti.dtype) : "unsupported");
        entry.set("ggmlType", static_cast<double>(ti.ggml_type));
        entry.set("supported", ti.dtype_supported);
        entry.set("shape", shapeArr.build());
        entry.set("nbytes", static_cast<double>(ti.nbytes));
        out.set(ti.name, entry.build());
    }
    return out.build();
}

Value ggufMetadata(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "metadata");
    if (!h->file) ev::throwError("metadata() on a closed GgufFile");
    ev::ObjectBuilder out;
    for (const auto& kv : h->file->metadata()) {
        out.set(kv.first, ggufValueToJs(kv.second));
    }
    return out.build();
}

Value ggufGet(Value self, std::span<const Value> args) {
    auto* h = unwrapGguf(self, "get");
    if (!h->file) ev::throwError("get() on a closed GgufFile");
    if (args.empty() || !ev::isString(argAt(args, 0))) {
        ev::throwTypeError("get(name, rows?, cols?, device?) or get(name, opts)");
    }
    const std::string key = ev::toUtf8(argAt(args, 0));
    int32_t rows = 0, cols = 0;
    brotensor::Device target = brotensor::default_device();

    if (args.size() >= 2 && ev::isObject(argAt(args, 1)) && !ev::isFunction(argAt(args, 1))) {
        ev::Persistent optsP(argAt(args, 1));
        Value rV = ev::getProperty(optsP.get(), "rows");
        Value cV = ev::getProperty(optsP.get(), "cols");
        Value devV = ev::getProperty(optsP.get(), "device");
        if (ev::isNumber(rV) && ev::isNumber(cV)) {
            rows = intArg(rV, 0);
            cols = intArg(cV, 0);
        }
        if (!ev::isUndefined(devV) && !ev::isNull(devV)) {
            target = parseDeviceValue(devV, target, "get");
        }
    } else if (args.size() >= 3 && ev::isNumber(argAt(args, 1)) && ev::isNumber(argAt(args, 2))) {
        rows = intArg(argAt(args, 1), 0);
        cols = intArg(argAt(args, 2), 0);
        if (args.size() >= 4 && !ev::isUndefined(argAt(args, 3)) && !ev::isNull(argAt(args, 3))) {
            target = parseDeviceValue(argAt(args, 3), target, "get");
        }
    } else if (args.size() >= 2 && ev::isString(argAt(args, 1))) {
        target = parseDeviceValue(argAt(args, 1), target, "get");
    }

    const gguf::TensorInfo* ti = h->file->find_tensor(key);
    if (!ti) ev::throwRangeError("get: no tensor named '" + key + "'");

    auto gt = std::make_unique<GpuTensorHandle>();
    BROTENSOR_API_TRY
        if (rows <= 0 || cols <= 0) {
            auto [r2, c2] = gguf::shape_to_2d(ti->shape);
            rows = r2;
            cols = c2;
        }
        gguf::upload_raw_on(*ti, rows, cols, target, gt->tensor);
        gt->shape = {rows, cols};
    BROTENSOR_API_CATCH("GgufFile.get")
    return g_gpuTensorClass.createInstance(std::move(gt));
}

Value ggufClose(Value self, std::span<const Value>) {
    auto* h = unwrapGguf(self, "close");
    h->file.reset();
    return ev::undefined();
}

Value jsOpenGguf(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isString(argAt(args, 0))) {
        ev::throwTypeError("openGguf(path) — expected a string path");
    }
    const std::string pathStr = ev::toUtf8(argAt(args, 0));
    const std::string resolved = gatedPath(pathStr.c_str(), false);
    auto h = std::make_unique<GgufHandle>();
    BROTENSOR_API_TRY
        h->file = std::make_unique<gguf::File>(gguf::File::open(resolved));
    BROTENSOR_API_CATCH("openGguf")
    return g_ggufClass.createInstance(std::move(h));
}

// ---- GpuGraph --------------------------------------------------------------

GraphHandle* unwrapGraph(Value self, const char* label) {
    auto* h = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
    if (!h) ev::throwTypeError(std::string(label) + ": Illegal invocation on GpuGraph");
    return h;
}

Value graphReplay(Value self, std::span<const Value>) {
    auto* h = unwrapGraph(self, "replay");
    if (h->disposed || !h->graph || !h->graph->valid()) {
        ev::throwError("GpuGraph.replay: graph is disposed or not valid");
    }
    BROTENSOR_API_TRY
        h->graph->launch();
    BROTENSOR_API_CATCH("GpuGraph.replay")
    return ev::undefined();
}

Value graphDispose(Value self, std::span<const Value>) {
    auto* h = unwrapGraph(self, "dispose");
    if (h->graph) h->graph->reset();
    h->graph.reset();
    h->disposed = true;
    return ev::undefined();
}

Value graphReadyGet(Value self, std::span<const Value>) {
    auto* h = unwrapGraph(self, "ready");
    return ev::fromBool(!h->disposed && h->graph && h->graph->valid());
}

Value jsGraphCaptureAvailable(Value, std::span<const Value> args) {
    brotensor::Device dev = brotensor::default_device();
    if (!args.empty() && !ev::isUndefined(argAt(args, 0)) && !ev::isNull(argAt(args, 0))) {
        dev = parseDeviceValue(argAt(args, 0), dev, "graphCaptureAvailable");
    }
    bool ok = false;
    BROTENSOR_API_TRY
        ok = brotensor::graph_capture_available(dev);
    BROTENSOR_API_CATCH("graphCaptureAvailable")
    return ev::fromBool(ok);
}

Value jsCaptureGraph(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isFunction(argAt(args, 0))) {
        ev::throwTypeError("captureGraph(fn, device?) — expected a callback function");
    }
    ev::Persistent fnP(argAt(args, 0));
    brotensor::Device dev = brotensor::default_device();
    if (args.size() >= 2 && !ev::isUndefined(argAt(args, 1)) && !ev::isNull(argAt(args, 1))) {
        dev = parseDeviceValue(argAt(args, 1), dev, "captureGraph");
    }

    auto h = std::make_unique<GraphHandle>();
    h->graph = std::make_unique<brotensor::CudaGraph>();
    std::string capErr;
    bool jsThrew = false;
    ev::Persistent thrownVal;
    try {
        brotensor::CudaGraphCapture cap(dev);
        ev::CallResult r = ev::call(fnP.get(), ev::undefined(), std::span<const Value>{});
        if (r.thrown) {
            jsThrew = true;
            thrownVal.set(r.value);
            // Let `cap` abort cleanly on scope exit without ending into h->graph.
        } else {
            *h->graph = cap.finish();
        }
    } catch (const std::exception& e) {
        capErr = std::string("captureGraph: ") + e.what();
    }
    if (jsThrew) ev::throwValue(thrownVal.get());
    if (!capErr.empty()) ev::throwError(capErr);
    return g_graphClass.createInstance(std::move(h));
}

} // namespace

void installTensorGguf(bronze::Value ns) {
    ev::Persistent nsP(ns);

    ev::bindClass<GgufHandle>(false)
        .rawCtor(0, [](Value, std::span<const Value>) -> Value {
            return ev::throwTypeError("bro.tensor.GgufFile is not constructible: bro.tensor.openGguf returns one");
        })
        .rawProp("count", &ggufCountGet)
        .rawProp("version", &ggufVersionGet)
        .rawMethod("names", 0, &ggufNames)
        .rawMethod("header", 0, &ggufHeader)
        .rawMethod("metadata", 0, &ggufMetadata)
        .rawMethod("get", 1, &ggufGet)
        .rawMethod("close", 0, &ggufClose)
        .install();

    ev::bindClass<GraphHandle>(false)
        .rawCtor(0, [](Value, std::span<const Value>) -> Value {
            return ev::throwTypeError("bro.tensor.GpuGraph is not constructible: bro.tensor.captureGraph returns one");
        })
        .rawProp("ready", &graphReadyGet)
        .rawMethod("replay", 0, &graphReplay)
        .rawMethod("dispose", 0, &graphDispose)
        .install();

    {
        ev::ObjectBuilder nsB(nsP.get());
        nsB.set("GgufFile", g_ggufClass.constructor());
        nsB.set("GpuGraph", g_graphClass.constructor());
    }

    ev::ObjectBuilder b(nsP.get());

    // GGUF file loader + device-side GGUF quantizer
    b.def("openGguf", 1, &jsOpenGguf);
    b.def("quantizeGguf", 3, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "quantizeGguf(X, qDtype, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        brotensor::Dtype q = parseDtypeValue(argAt(a, 1), brotensor::Dtype::Q4_K, L);
        Tensor* Y = requireTensor(argAt(a, 2), L, "Y");
        BROTENSOR_API_TRY
            brotensor::quantize_gguf(*X, q, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // FP8 E4M3 & INT8 per-row quantization + fused batched linear
    b.def("quantizeRows", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "quantizeRows(W, fmt, Wq, scales)";
        Tensor* W = requireTensor(argAt(a, 0), L, "W");
        brotensor::Dtype fmt = parseDtypeValue(argAt(a, 1), brotensor::Dtype::FP8_E4M3, L);
        Tensor* Wq = requireTensor(argAt(a, 2), L, "Wq");
        Tensor* scales = requireTensor(argAt(a, 3), L, "scales");
        BROTENSOR_API_TRY
            brotensor::quantize_rows(*W, fmt, *Wq, *scales);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("dequantizeRows", 4, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "dequantizeRows(Wq, scales, outDtype, W)";
        Tensor* Wq = requireTensor(argAt(a, 0), L, "Wq");
        Tensor* scales = requireTensor(argAt(a, 1), L, "scales");
        brotensor::Dtype outDt = parseDtypeValue(argAt(a, 2), brotensor::Dtype::FP16, L);
        Tensor* W = requireTensor(argAt(a, 3), L, "W");
        BROTENSOR_API_TRY
            brotensor::dequantize_rows(*Wq, *scales, outDt, *W);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("linearForwardBatchedWqEx", 7, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "linearForwardBatchedWqEx(Wq, scales, bias|null, X_BD, act, epilogue, Y_BD)";
        Tensor* Wq = requireTensor(argAt(a, 0), L, "Wq");
        Tensor* scales = requireTensor(argAt(a, 1), L, "scales");
        Tensor* bias = optionalTensor(argAt(a, 2), L, "bias");
        Tensor* X = requireTensor(argAt(a, 3), L, "X_BD");
        const int act = intArg(argAt(a, 4), 0);
        const int epilogue = intArg(argAt(a, 5), 0);
        Tensor* Y = requireTensor(argAt(a, 6), L, "Y_BD");
        BROTENSOR_API_TRY
            brotensor::linear_forward_batched_wq_ex(*Wq, *scales, bias, *X, act, epilogue, *Y);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // Hardware-tiled 2D & batched matrix transposes (via MirKind::Transpose)
    b.def("transpose2d", 2, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "transpose2d(X, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        GpuTensorHandle* Yh = requireHandle(argAt(a, 1), L, "Y");
        const int rows = X->rows;
        const int cols = X->cols;
        BROTENSOR_API_TRY
            brotensor::nchw_to_sequence(*X, 1, rows, cols, 1, Yh->tensor);
            Yh->tensor.rows = cols;
            Yh->tensor.cols = rows;
            Yh->shape = {cols, rows};
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("transposeBatched", 5, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "transposeBatched(X, batch, rows, cols, Y)";
        Tensor* X = requireTensor(argAt(a, 0), L, "X");
        const int batch = intArg(argAt(a, 1), 1);
        const int rows = intArg(argAt(a, 2), 0);
        const int cols = intArg(argAt(a, 3), 0);
        GpuTensorHandle* Yh = requireHandle(argAt(a, 4), L, "Y");
        needNonNegative(L, {batch, rows, cols});
        needElems(L, "X", X, elems({batch, rows, cols}));
        BROTENSOR_API_TRY
            brotensor::nchw_to_sequence(*X, batch, rows, cols, 1, Yh->tensor);
            Yh->tensor.rows = batch * cols;
            Yh->tensor.cols = rows;
            Yh->shape = {batch, cols, rows};
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // Fused DiT / Transformer norms
    b.def("fusedResidualRmsNorm", 5, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "fusedResidualRmsNorm(h, proj, gamma, eps, out)";
        Tensor* h = requireTensor(argAt(a, 0), L, "h");
        Tensor* proj = requireTensor(argAt(a, 1), L, "proj");
        Tensor* gamma = requireTensor(argAt(a, 2), L, "gamma");
        const float eps = static_cast<float>(numArg(argAt(a, 3), 1e-5));
        Tensor* out = requireTensor(argAt(a, 4), L, "out");
        BROTENSOR_API_TRY
            brotensor::fused_residual_rmsnorm(*h, *proj, *gamma, eps, *out);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("fusedResidualLayernorm", 6, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "fusedResidualLayernorm(x, res, gamma, beta, eps, out)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        Tensor* res = requireTensor(argAt(a, 1), L, "res");
        Tensor* gamma = requireTensor(argAt(a, 2), L, "gamma");
        Tensor* beta = requireTensor(argAt(a, 3), L, "beta");
        const float eps = static_cast<float>(numArg(argAt(a, 4), 1e-5));
        Tensor* out = requireTensor(argAt(a, 5), L, "out");
        BROTENSOR_API_TRY
            brotensor::fused_residual_layernorm(*x, *res, *gamma, *beta, eps, *out);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    b.def("fusedLayernormModulate", 7, [](Value, std::span<const Value> a) -> Value {
        constexpr const char* L = "fusedLayernormModulate(x, gamma|null, beta|null, scale, shift, eps, out)";
        Tensor* x = requireTensor(argAt(a, 0), L, "x");
        Tensor* gamma = optionalTensor(argAt(a, 1), L, "gamma");
        Tensor* beta = optionalTensor(argAt(a, 2), L, "beta");
        Tensor* scale = requireTensor(argAt(a, 3), L, "scale");
        Tensor* shift = requireTensor(argAt(a, 4), L, "shift");
        const float eps = static_cast<float>(numArg(argAt(a, 5), 1e-5));
        Tensor* out = requireTensor(argAt(a, 6), L, "out");
        Tensor emptyG, emptyB;
        BROTENSOR_API_TRY
            brotensor::fused_layernorm_modulate(*x, gamma ? *gamma : emptyG, beta ? *beta : emptyB,
                                                *scale, *shift, eps, *out);
        BROTENSOR_API_CATCH(L)
        return ev::undefined();
    });

    // GPU Graph capture/replay
    b.def("graphCaptureAvailable", 0, &jsGraphCaptureAvailable);
    b.def("captureGraph", 1, &jsCaptureGraph);
}

} // namespace brotensor::api
