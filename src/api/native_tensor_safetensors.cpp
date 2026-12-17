#include "api_internal.h"

#include <brotensor/safetensors.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace stns = brotensor::safetensors;
namespace ev = bronze::embed;
using Value = bronze::Value;

SafetensorsHandle* unwrapSafetensors(Value self, const char* label) {
    auto* h = static_cast<SafetensorsHandle*>(g_safetensorsClass.unwrap(self));
    if (!h) {
        ev::throwTypeError(std::string(label) + ": Illegal invocation on SafetensorsFile");
    }
    return h;
}

std::vector<std::string> objectKeys(Value obj) {
    ev::Persistent o(obj);
    ev::GlobalValue g = ev::globalValue("Object");
    if (!g.found || !ev::isObject(g.value)) {
        ev::throwError("Object is missing from this realm");
    }
    ev::Persistent objCtor(g.value);
    ev::Persistent keysFn(ev::getProperty(objCtor.get(), "keys"));
    const Value a[1] = {o.get()};
    ev::CallResult r = ev::call(keysFn.get(), objCtor.get(), std::span<const Value>(a, 1));
    if (r.thrown) ev::throwValue(r.value);
    ev::Persistent keysArr(r.value);
    Value lenV = ev::getProperty(keysArr.get(), "length");
    uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
    std::vector<std::string> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        out.push_back(ev::toUtf8(ev::getElement(keysArr.get(), i)));
    }
    return out;
}

// ---- SafetensorsFile methods / accessors -----------------------------------

Value stCountGet(Value self, std::span<const Value>) {
    auto* h = unwrapSafetensors(self, "count");
    return ev::fromDouble(h->file ? static_cast<double>(h->file->size()) : 0.0);
}

Value stNames(Value self, std::span<const Value>) {
    auto* h = unwrapSafetensors(self, "names");
    if (!h->file) {
        ev::throwError("names() on a closed safetensors file");
    }
    ev::ArrayBuilder arr;
    for (const auto& tv : h->file->tensors()) {
        arr.push(tv.name);
    }
    return arr.build();
}

Value stHeader(Value self, std::span<const Value>) {
    auto* h = unwrapSafetensors(self, "header");
    if (!h->file) {
        ev::throwError("header() on a closed safetensors file");
    }
    ev::ObjectBuilder out;
    for (const auto& tv : h->file->tensors()) {
        ev::ArrayBuilder shapeArr;
        for (int64_t d : tv.shape) {
            shapeArr.push(static_cast<double>(d));
        }
        ev::ObjectBuilder entry;
        entry.set("dtype", stns::dtype_name(tv.dtype));
        entry.set("shape", shapeArr.build());
        entry.set("nbytes", static_cast<double>(tv.nbytes));
        out.set(tv.name, entry.build());
    }
    return out.build();
}

Value stMetadata(Value self, std::span<const Value>) {
    auto* h = unwrapSafetensors(self, "metadata");
    if (!h->file) {
        ev::throwError("metadata() on a closed safetensors file");
    }
    ev::ObjectBuilder out;
    for (const auto& kv : h->file->metadata()) {
        out.set(kv.first, kv.second);
    }
    return out.build();
}

Value stGet(Value self, std::span<const Value> args) {
    auto* h = unwrapSafetensors(self, "get");
    if (!h->file) {
        ev::throwError("get() on a closed safetensors file");
    }
    if (args.empty() || !ev::isString(arg(args, 0))) {
        ev::throwTypeError("get(name, rows?, cols?, dtype?, device?) or get(name, opts)");
    }
    const std::string key = ev::toUtf8(arg(args, 0));
    std::string mode = "native";
    int32_t rows = 0, cols = 0;
    brotensor::Device target = brotensor::default_device();

    if (args.size() >= 2 && ev::isObject(arg(args, 1)) && !ev::isFunction(arg(args, 1))) {
        ev::Persistent optsP(arg(args, 1));
        Value rV = ev::getProperty(optsP.get(), "rows");
        Value cV = ev::getProperty(optsP.get(), "cols");
        Value dtV = ev::getProperty(optsP.get(), "dtype");
        Value devV = ev::getProperty(optsP.get(), "device");
        if (ev::isNumber(rV) && ev::isNumber(cV)) {
            double rd = ev::toDouble(rV), cd = ev::toDouble(cV);
            rows = std::isfinite(rd) ? static_cast<int32_t>(static_cast<int64_t>(rd)) : 0;
            cols = std::isfinite(cd) ? static_cast<int32_t>(static_cast<int64_t>(cd)) : 0;
        }
        if (ev::isString(dtV)) mode = ev::toUtf8(dtV);
        if (!ev::isUndefined(devV) && !ev::isNull(devV)) {
            target = parseDeviceValue(devV, target, "get");
        }
    } else {
        if (args.size() >= 3 && ev::isNumber(arg(args, 1)) && ev::isNumber(arg(args, 2))) {
            double rd = ev::toDouble(arg(args, 1));
            double cd = ev::toDouble(arg(args, 2));
            rows = std::isfinite(rd) ? static_cast<int32_t>(static_cast<int64_t>(rd)) : 0;
            cols = std::isfinite(cd) ? static_cast<int32_t>(static_cast<int64_t>(cd)) : 0;
            if (args.size() >= 4 && ev::isString(arg(args, 3))) mode = ev::toUtf8(arg(args, 3));
            if (args.size() >= 5 && !ev::isUndefined(arg(args, 4)) && !ev::isNull(arg(args, 4))) {
                target = parseDeviceValue(arg(args, 4), target, "get");
            }
        } else {
            if (args.size() >= 2 && ev::isString(arg(args, 1))) mode = ev::toUtf8(arg(args, 1));
            if (args.size() >= 3 && !ev::isUndefined(arg(args, 2)) && !ev::isNull(arg(args, 2))) {
                target = parseDeviceValue(arg(args, 2), target, "get");
            }
        }
    }

    const stns::TensorView* tv = h->file->find(key);
    if (!tv) {
        ev::throwRangeError("get: no tensor named '" + key + "'");
    }

    int r = rows;
    int c = cols;
    std::string errMsg;
    auto gt = std::make_unique<GpuTensorHandle>();
    gt->shape = (rows <= 0 || cols <= 0) ? tv->shape : std::vector<int64_t>{rows, cols};

    try {
        if (r <= 0 || c <= 0) {
            const int64_t numel = tv->numel();
            r = tv->shape.empty() ? 1 : static_cast<int>(tv->shape[0]);
            c = r > 0 ? static_cast<int>(numel / r) : 0;
        }
        if (mode == "compute") {
            const brotensor::Dtype want = target.is_cpu() ? brotensor::Dtype::FP32 : brotensor::Dtype::FP16;
            stns::upload_as_on(*tv, r, c, want, target, gt->tensor);
        } else if (mode == "fp16" || mode == "f16") {
            stns::upload_as_on(*tv, r, c, brotensor::Dtype::FP16, target, gt->tensor);
        } else if (mode == "fp32" || mode == "f32") {
            stns::upload_as_on(*tv, r, c, brotensor::Dtype::FP32, target, gt->tensor);
        } else if (mode == "bf16") {
            stns::upload_as_on(*tv, r, c, brotensor::Dtype::BF16, target, gt->tensor);
        } else {
            stns::upload_on(*tv, r, c, target, gt->tensor);
        }
    } catch (const std::exception& e) {
        errMsg = std::string("get: ") + e.what();
    }
    if (!errMsg.empty()) {
        ev::throwTypeError(errMsg);
    }
    return g_gpuTensorClass.createInstance(std::move(gt));
}

Value stClose(Value self, std::span<const Value>) {
    auto* h = unwrapSafetensors(self, "close");
    h->file.reset();
    return ev::undefined();
}

// ---- namespace functions ---------------------------------------------------

Value stOpenSafetensors(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isString(arg(args, 0))) {
        ev::throwTypeError("openSafetensors(path) — expected a string path");
    }
    std::string pathStr = ev::toUtf8(arg(args, 0));
    std::string resolved = gatedPath(pathStr.c_str(), false);

    auto h = std::make_unique<SafetensorsHandle>();
    std::string errMsg;
    try {
        h->file = std::make_unique<stns::File>(stns::File::open(resolved));
    } catch (const std::exception& e) {
        errMsg = std::string("openSafetensors: ") + e.what();
    }
    if (!errMsg.empty()) {
        ev::throwTypeError(errMsg);
    }
    return g_safetensorsClass.createInstance(std::move(h));
}

Value stSaveSafetensors(Value, std::span<const Value> args) {
    if (args.size() < 2 || !ev::isString(arg(args, 0)) || !ev::isObject(arg(args, 1))) {
        ev::throwTypeError("saveSafetensors(path, {name: tensor, ...})");
    }
    ev::Persistent tensorsObj(arg(args, 1));
    std::string pathStr = ev::toUtf8(arg(args, 0));
    std::vector<std::string> names = objectKeys(tensorsObj.get());

    struct NamedHandle {
        std::string key;
        ev::Persistent pin;
        GpuTensorHandle* gh;
    };
    std::vector<NamedHandle> items;
    items.reserve(names.size());
    for (const std::string& key : names) {
        Value tVal = ev::getProperty(tensorsObj.get(), key);
        ev::Persistent tPin(tVal);
        auto* gh = toHandle(tPin.get());
        if (!gh) {
            ev::throwTypeError("saveSafetensors: value for '" + key + "' is not a tensor");
        }
        items.push_back({key, std::move(tPin), gh});
    }

    std::vector<std::pair<std::string, std::string>> meta;
    if (args.size() >= 3 && ev::isObject(arg(args, 2)) && !ev::isFunction(arg(args, 2))) {
        ev::Persistent metaP(arg(args, 2));
        std::vector<std::string> mkeys = objectKeys(metaP.get());
        meta.reserve(mkeys.size());
        for (const std::string& mk : mkeys) {
            Value mv = ev::getProperty(metaP.get(), mk);
            meta.emplace_back(mk, ev::toUtf8(mv));
        }
    }

    std::string resolved = gatedPath(pathStr.c_str(), true);

    std::vector<stns::WriteEntry> entries;
    std::vector<std::vector<uint8_t>> rawStore;
    entries.reserve(items.size());
    rawStore.reserve(items.size());

    std::string typeErr;
    std::string ioErr;
    try {
        brotensor::sync_all();
        for (const auto& item : items) {
            const brotensor::Tensor* gt = &item.gh->tensor;
            stns::WriteEntry e;
            e.name = item.key;

            bool shapeSet = false;
            if (!item.gh->shape.empty()) {
                int64_t numel = 1;
                for (int64_t dim : item.gh->shape) {
                    if (dim < 0 || (dim > 0 && numel > INT64_MAX / dim)) {
                        numel = -1;
                        break;
                    }
                    numel *= dim;
                }
                if (numel == static_cast<int64_t>(gt->rows) * gt->cols) {
                    e.shape = item.gh->shape;
                    shapeSet = true;
                }
            }
            if (!shapeSet) {
                e.shape = {gt->rows, gt->cols};
            }

            brotensor::Tensor host = gt->to(brotensor::Device::CPU);
            switch (host.dtype) {
                case brotensor::Dtype::FP32:     e.dtype = stns::Dtype::F32; break;
                case brotensor::Dtype::FP16:     e.dtype = stns::Dtype::F16; break;
                case brotensor::Dtype::BF16:     e.dtype = stns::Dtype::BF16; break;
                case brotensor::Dtype::INT8:     e.dtype = stns::Dtype::I8; break;
                case brotensor::Dtype::INT32:    e.dtype = stns::Dtype::I32; break;
                case brotensor::Dtype::FP8_E4M3: e.dtype = stns::Dtype::F8_E4M3; break;
                case brotensor::Dtype::FP8_E5M2: e.dtype = stns::Dtype::F8_E5M2; break;
                default:
                    typeErr = "saveSafetensors: '" + item.key + "' has an unsupported dtype";
                    break;
            }
            if (!typeErr.empty()) break;
            rawStore.emplace_back(host.bytes());
            if (host.bytes() > 0) {
                std::memcpy(rawStore.back().data(), host.host_raw(), host.bytes());
            }
            e.host_data = rawStore.back().data();
            e.bytes = rawStore.back().size();
            entries.push_back(std::move(e));
        }
        if (typeErr.empty()) {
            stns::write_file(resolved, entries, meta);
        }
    } catch (const std::exception& e) {
        ioErr = std::string("saveSafetensors: ") + e.what();
    }
    if (!typeErr.empty()) ev::throwTypeError(typeErr);
    if (!ioErr.empty()) ev::throwTypeError(ioErr);
    return ev::undefined();
}

} // namespace

void installTensorSafetensors(bronze::Value ns) {
    ev::Persistent nsP(ns);

    ev::bindClass<SafetensorsHandle>(false)
        .rawCtor(0, [](Value, std::span<const Value>) -> Value {
            return ev::throwTypeError(
                "bro.tensor.SafetensorsFile is not constructible: bro.tensor.openSafetensors returns one");
        })
        .rawProp("count", &stCountGet)
        .rawMethod("names", 0, &stNames)
        .rawMethod("header", 0, &stHeader)
        .rawMethod("metadata", 0, &stMetadata)
        .rawMethod("get", 1, &stGet)
        .rawMethod("close", 0, &stClose)
        .install();

    {
        ev::ObjectBuilder nsB(nsP.get());
        nsB.set("SafetensorsFile", g_safetensorsClass.constructor());
    }

    ev::bindNamespace(nsP.get(), "bro.tensor")
        .rawFn("openSafetensors", 1, &stOpenSafetensors)
        .rawFn("saveSafetensors", 2, &stSaveSafetensors);
}

} // namespace brotensor::api
